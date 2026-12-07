import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BLOCK = 128
SCALE_SUFFIX = "_scale_inv"
FP8 = torch.float8_e4m3fn
_RECIP_448 = torch.tensor(1.0, dtype=torch.float32) / 448
_EXPERT = re.compile(r"(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight")


# Qwen's recipe: scale = max|w| * fl32(1/448), stored as BF16; codes use the unrounded scale.
def quantize(weight):
    n, k = weight.shape
    assert n % BLOCK == 0 and k % BLOCK == 0, (n, k)
    blocks = weight.float().view(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True) * _RECIP_448
    return (blocks / scale).to(FP8).view(n, k), scale.view(n // BLOCK, k // BLOCK).to(torch.bfloat16)


def source_key(name):
    expert = _EXPERT.fullmatch(name)
    if expert is None:
        return name
    return f"{expert[1]}.{'down_proj' if expert[3] == 'down_proj' else 'gate_up_proj'}"


def source_tensor(source, name):
    expert = _EXPERT.fullmatch(name)
    if expert is None:
        return source.get(name)
    bank = source.get(source_key(name))
    # A block whose routed experts were not trained has none in the source: they stay as released.
    if bank is None:
        return None
    index, part = int(expert[2]), expert[3]
    if part == "down_proj":
        return bank[index]
    gate, up = bank[index].chunk(2, dim=0)
    return gate if part == "gate_proj" else up


def requantize(released_path, source):
    out, rebuilt = {}, []
    with safe_open(released_path, "pt") as f:
        for name in f.keys():
            if name.endswith(SCALE_SUFFIX):
                continue
            released = f.get_tensor(name)
            new = source_tensor(source, name)
            if new is None:
                out[name] = released
                if released.dtype == FP8:
                    out[name + SCALE_SUFFIX] = f.get_tensor(name + SCALE_SUFFIX)
                continue
            assert new.dtype == torch.bfloat16 and new.shape == released.shape, (name, new.dtype, new.shape, released.shape)
            rebuilt.append(name)
            if released.dtype == FP8:
                out[name], out[name + SCALE_SUFFIX] = quantize(new)
            else:
                assert released.dtype == torch.bfloat16, (name, released.dtype)
                out[name] = new
        metadata = f.metadata()
    return out, metadata, rebuilt


def same_bytes(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def check(released_path, source):
    out, _, rebuilt = requantize(released_path, source)
    with safe_open(released_path, "pt") as f:
        names = set(f.keys())
        wrong = sorted(n for n in names | set(out) if n not in names or n not in out or not same_bytes(out[n], f.get_tensor(n)))
    return wrong, rebuilt


def write(released_path, source, out_path):
    out, metadata, rebuilt = requantize(released_path, source)
    save_file(out, out_path, metadata=metadata)
    return rebuilt
