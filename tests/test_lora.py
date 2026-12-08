import copy

import pytest
import torch
import torch.nn.functional as F

from qaware import lora, tail
from test_tail import REAL_TEXT_CONFIG, SMALL, checkpoint_tensors, residuals
from warmstart import weights


@pytest.fixture()
def deep():
    torch.manual_seed(0)
    return tail.build(tail.tail_config({**REAL_TEXT_CONFIG, **SMALL}, first=34))


def trained_a_little(model):
    # A trained adapter: b starts at zero, where no test could tell a missing term from a present one.
    torch.manual_seed(1)
    with torch.no_grad():
        for p in lora.parameters(model):
            p.normal_(std=0.2)


def weight_of(adapter_name):
    name = adapter_name.removesuffix(".a").removesuffix(".b")
    return name.replace(".lora.", ".") if ".experts.lora." in name else name.removesuffix(".lora") + ".weight"


def test_an_attached_adapter_changes_nothing_until_it_is_trained(deep):
    seqs = residuals([9, 30, 17])
    with torch.no_grad():
        before = tail.last_logits(deep, seqs)
        lora.attach(deep)
        assert torch.equal(tail.last_logits(deep, seqs), before)
        trained_a_little(deep)
        assert not torch.allclose(tail.last_logits(deep, seqs), before, atol=1e-3)


def test_switched_off_a_trained_adapter_gives_the_untrained_models_logits_and_comes_back_on(deep):
    seqs = residuals([9, 30, 17])
    with torch.no_grad():
        before = tail.last_logits(deep, seqs)
        lora.attach(deep)
        trained_a_little(deep)
        trained = tail.last_logits(deep, seqs)
        with lora.off(deep):
            assert torch.equal(tail.last_logits(deep, seqs), before)
        assert torch.equal(tail.last_logits(deep, seqs), trained) and not torch.allclose(trained, before, atol=1e-3)


def test_the_adapter_is_on_the_weights_halos_merge_changes_and_no_others(deep):
    released = checkpoint_tensors(deep, 34)
    lora.attach(deep)
    adapted = {weight_of(n) for n, _ in deep.named_parameters() if ".lora." in n}
    assert adapted == {tail.model_name(n, 34) for n in released if weights.adapted(n)}
    kinds = {n.split(".", 3)[3] for n in adapted}
    assert {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight", "self_attn.q_proj.weight", "self_attn.o_proj.weight"} <= kinds
    assert kinds & {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"} == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    assert not any(part in n for n in adapted for part in ("mlp.gate.", "shared_expert", "norm", "lm_head", "in_proj_a", "in_proj_b", "conv1d"))
    a, b = (dict(deep.named_parameters())[f"model.layers.0.mlp.experts.lora.gate_up_proj.{x}"] for x in "ab")
    assert a.shape == (SMALL["num_experts"], 16, SMALL["hidden_size"]) and b.shape == (SMALL["num_experts"], 2 * SMALL["moe_intermediate_size"], 16)


def test_the_low_rank_term_is_the_same_as_changing_each_weight_by_b_times_a(deep):
    seqs = residuals([9, 30, 17])
    lora.attach(deep)
    trained_a_little(deep)
    merged = tail.build(tail.tail_config({**REAL_TEXT_CONFIG, **SMALL}, first=34))
    params = dict(deep.named_parameters())
    state = {n: p.detach().clone() for n, p in params.items() if ".lora." not in n}
    for n in params:
        if n.endswith(".a"):
            a, b = params[n], params[n.removesuffix(".a") + ".b"]
            state[weight_of(n)] += 2 * (b @ a).detach()
    merged.load_state_dict(state, strict=False)
    with torch.no_grad():
        assert torch.allclose(tail.last_logits(deep, seqs), tail.last_logits(merged, seqs), atol=2e-4)


def test_a_step_moves_the_adapter_and_nothing_else(deep):
    seqs, targets = residuals([9, 30, 17]), torch.tensor([3, 5, 8])
    lora.attach(deep)
    before = {n: p.detach().clone() for n, p in deep.named_parameters()}
    with torch.no_grad():
        logits = tail.last_logits(deep, seqs)
    opt = torch.optim.AdamW(lora.parameters(deep), lr=1e-2, weight_decay=0.0)
    for _ in range(3):
        F.cross_entropy(tail.last_logits(deep, seqs), targets).backward()
        opt.step()
        opt.zero_grad()
    after = dict(deep.named_parameters())
    assert all(torch.equal(after[n], before[n]) for n in before if ".lora." not in n)
    assert all(not torch.equal(after[n], before[n]) for n in before if ".lora." in n)
    with torch.no_grad():
        assert F.cross_entropy(tail.last_logits(deep, seqs), targets) < F.cross_entropy(logits, targets)
    assert {id(p) for p in lora.parameters(deep)} == {id(p) for n, p in after.items() if ".lora." in n} and len(lora.parameters(deep)) > 0


def test_attaching_again_adds_adapters_only_to_blocks_without_one(deep):
    blocks = deep.model.layers
    tail.start_at(deep, blocks, 38)
    lora.attach(deep)
    kept = copy.deepcopy([p.detach() for p in lora.parameters(deep)])
    trained_a_little(deep)
    moved = [p.detach().clone() for p in lora.parameters(deep)]
    assert not any(torch.equal(k, m) for k, m in zip(kept, moved))
    tail.start_at(deep, blocks, 34)
    assert len(lora.parameters(deep)) == len(moved)
    lora.attach(deep)
    assert len(lora.parameters(deep)) > len(moved)
    tail.start_at(deep, blocks, 38)
    assert all(torch.equal(p, m) for p, m in zip(lora.parameters(deep), moved))
