import json
import os
from contextlib import ExitStack

from safetensors import safe_open

from qaware import fp8

INDEX = "model.safetensors.index.json"
LORA_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj")
LORA_EXPERTS = ("gate_proj", "up_proj", "down_proj")


def weight_map(model_dir):
    return json.load(open(os.path.join(model_dir, INDEX)))["weight_map"]


def adapted(name, attention=LORA_ATTENTION):
    if ".language_model.layers." not in name:
        return False
    return ".mlp.experts." in name or name.endswith(tuple(f".{t}.weight" for t in attention))


def load(model_dir, names):
    index = weight_map(model_dir)
    wanted = sorted({fp8.source_key(n) for n in names} & set(index))
    out = {}
    for shard in sorted({index[k] for k in wanted}):
        with safe_open(os.path.join(model_dir, shard), "pt") as f:
            out.update({k: f.get_tensor(k) for k in wanted if index[k] == shard})
    return out


def fp8_files(fp8_dir):
    return sorted(f for f in os.listdir(fp8_dir) if f.endswith(".safetensors"))


def released_names(path):
    with safe_open(path, "pt") as f:
        return [n for n in f.keys() if not n.endswith(fp8.SCALE_SUFFIX)]


def check_fp8(fp8_dir, bf16_dir):
    result = {}
    for file in fp8_files(fp8_dir):
        path = os.path.join(fp8_dir, file)
        names = released_names(path)
        wrong, rebuilt = fp8.check(path, load(bf16_dir, names))
        result[file] = {"tensors": len(names), "not_reproduced": wrong, "not_rebuilt": sorted(set(names) - set(rebuilt))}
    return result


def export_fp8(fp8_dir, bf16_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for file in fp8_files(fp8_dir):
        path = os.path.join(fp8_dir, file)
        names = released_names(path)
        rebuilt = fp8.write(path, load(bf16_dir, names), os.path.join(out_dir, file))
        result[file] = {"tensors": len(names), "not_rebuilt": sorted(set(names) - set(rebuilt))}
    return result


def changed(before_dir, after_dir):
    before, after = weight_map(before_dir), weight_map(after_dir)
    assert set(before) == set(after), sorted(set(before) ^ set(after))[:10]
    out = []
    with ExitStack() as stack:
        old = {s: stack.enter_context(safe_open(os.path.join(before_dir, s), "pt")) for s in set(before.values())}
        for shard in sorted(set(after.values())):
            with safe_open(os.path.join(after_dir, shard), "pt") as f:
                out += [n for n in f.keys() if not fp8.same_bytes(f.get_tensor(n), old[before[n]].get_tensor(n))]
    return sorted(out)


def serve_dir(weights_dir, config_dir, out):
    os.makedirs(out, exist_ok=True)
    weights = {f for f in os.listdir(weights_dir) if f.endswith(".safetensors") or f == INDEX}
    for file in sorted(set(os.listdir(config_dir)) | weights):
        source = os.path.join(weights_dir if file in weights else config_dir, file)
        if file.endswith(".safetensors") and file not in weights:
            continue
        if os.path.isfile(source) and not os.path.lexists(os.path.join(out, file)):
            os.symlink(source, os.path.join(out, file))
    return out
