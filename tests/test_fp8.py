import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from qaware import fp8

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "qwen36_l39_o_proj_blocks.safetensors")


@pytest.fixture(scope="module")
def released():
    return load_file(FIXTURE)


def codes(t):
    return t.view(torch.uint8)


def test_quantize_reproduces_qwens_released_bytes(released):
    q, scale = fp8.quantize(released["weight"])
    assert torch.equal(codes(q), released["codes"])
    assert fp8.same_bytes(scale, released["scale"])


def blocks(w):
    n, k = w.shape
    return w.float().view(n // 128, 128, k // 128, 128)


def true_division(w):
    b = blocks(w)
    return (b / (b.abs().amax(dim=(1, 3), keepdim=True) / 448)).to(fp8.FP8).view(w.shape)


def vllm_online(w):
    b = blocks(w)
    return (b * (1.0 / (b.abs().amax(dim=(1, 3), keepdim=True).clamp(1e-4) / 448))).to(fp8.FP8).view(w.shape)


@pytest.mark.parametrize("other", [true_division, vllm_online])
def test_other_fp8_formulas_do_not_reproduce_the_release(released, other):
    assert not torch.equal(codes(other(released["weight"])), released["codes"])


P = "model.language_model.layers.39."


def base_tensors():
    g = torch.Generator().manual_seed(0)
    rand = lambda *shape: (torch.randn(*shape, generator=g) * 0.02).to(torch.bfloat16)
    return {
        P + "mlp.experts.gate_up_proj": rand(3, 256, 128),
        P + "mlp.experts.down_proj": rand(3, 128, 128),
        P + "mlp.gate.weight": rand(3, 128),
        P + "mlp.shared_expert_gate.weight": rand(1, 128),
        P + "self_attn.o_proj.weight": rand(128, 256),
        P + "input_layernorm.weight": rand(128),
    }


def release_of(source, path, untouched=True):
    out = {}
    for name, t in source.items():
        block = name.partition("mlp.experts.")[0]
        if name.endswith("gate_up_proj"):
            for e in range(len(t)):
                for part, half in zip(("gate_proj", "up_proj"), t[e].chunk(2, dim=0)):
                    out[f"{block}mlp.experts.{e}.{part}.weight"], out[f"{block}mlp.experts.{e}.{part}.weight_scale_inv"] = fp8.quantize(half)
        elif name.endswith("experts.down_proj"):
            for e in range(len(t)):
                out[f"{block}mlp.experts.{e}.down_proj.weight"], out[f"{block}mlp.experts.{e}.down_proj.weight_scale_inv"] = fp8.quantize(t[e])
        elif name.endswith("o_proj.weight"):
            out[name], out[name + "_scale_inv"] = fp8.quantize(t)
        else:
            out[name] = t
    if untouched:
        out["lm_head.weight"] = torch.zeros(4, 128, dtype=torch.bfloat16)
    save_file(out, path, metadata={"format": "pt"})


def test_rebuilding_a_release_from_its_own_bf16_weights_changes_nothing(tmp_path):
    source, path = base_tensors(), str(tmp_path / "layers-39.safetensors")
    release_of(source, path)
    wrong, rebuilt = fp8.check(path, source)
    assert wrong == [] and len(rebuilt) == 3 * 3 + 4 and P + "mlp.gate.weight" in rebuilt


def test_check_names_the_tensors_that_differ(tmp_path):
    source, path = base_tensors(), str(tmp_path / "layers-39.safetensors")
    release_of(source, path)
    source[P + "mlp.gate.weight"] = source[P + "mlp.gate.weight"] + 1
    source[P + "mlp.experts.down_proj"][1] += 1
    wrong, _ = fp8.check(path, source)
    assert wrong == [P + "mlp.experts.1.down_proj.weight", P + "mlp.experts.1.down_proj.weight_scale_inv", P + "mlp.gate.weight"]


def test_gate_is_the_first_half_of_the_fused_bank(tmp_path):
    source, path = base_tensors(), str(tmp_path / "layers-39.safetensors")
    release_of(source, path)
    swapped = dict(source)
    swapped[P + "mlp.experts.gate_up_proj"] = torch.cat(source[P + "mlp.experts.gate_up_proj"].chunk(2, dim=1)[::-1], dim=1)
    wrong, _ = fp8.check(path, swapped)
    assert len(wrong) == 3 * 2 * 2


def test_written_file_keeps_routers_in_bf16_and_untouched_tensors_as_released(tmp_path):
    source, path, out = base_tensors(), str(tmp_path / "layers-39.safetensors"), str(tmp_path / "out.safetensors")
    release_of(source, path)
    trained = {n: t + 1 for n, t in source.items() if "gate.weight" not in n} | {n: t for n, t in source.items() if "gate.weight" in n}
    assert len(fp8.write(path, trained, out)) == 3 * 3 + 4
    new, old = load_file(out), load_file(path)
    assert set(new) == set(old) and all(new[n].dtype == old[n].dtype and new[n].shape == old[n].shape for n in old)
    for n in (P + "mlp.gate.weight", P + "mlp.shared_expert_gate.weight", "lm_head.weight"):
        assert new[n].dtype == torch.bfloat16 and fp8.same_bytes(new[n], old[n])
    assert not fp8.same_bytes(new[P + "self_attn.o_proj.weight"], old[P + "self_attn.o_proj.weight"])
