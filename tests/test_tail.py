import json
import os

import pytest
import torch
import torch.nn.functional as F

from qaware import tail

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
REAL_TEXT_CONFIG = json.load(open(os.path.join(FIXTURES, "qwen36_text_config.json")))
REAL_TAIL_NAMES = json.load(open(os.path.join(FIXTURES, "qwen36_tail_names.json")))
SMALL = {
    "hidden_size": 64, "vocab_size": 96, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
    "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
    "pad_token_id": None, "bos_token_id": None, "eos_token_id": None,
}  # fmt: skip


@pytest.fixture()
def model():
    torch.manual_seed(0)
    return tail.build(tail.tail_config({**REAL_TEXT_CONFIG, **SMALL}))


def residuals(lengths, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, SMALL["hidden_size"], generator=g) for n in lengths]


def test_the_tail_is_block_38_linear_attention_then_block_39_ordinary_attention(model):
    assert [layer.block_type for layer in model.model.layers] == ["linear_attention", "full_attention"]
    with pytest.raises(AssertionError):
        tail.tail_config({**REAL_TEXT_CONFIG, "layer_types": REAL_TEXT_CONFIG["layer_types"][1:] + ["linear_attention"]})


def test_released_tensor_names_map_onto_the_tail_model(model):
    assert all(tail.is_tail(n) for n in REAL_TAIL_NAMES) and not tail.is_tail("model.language_model.layers.37.mlp.gate.weight")
    assert {tail.model_name(n) for n in REAL_TAIL_NAMES} == set(model.state_dict()) - {"model.embed_tokens.weight"}


def test_routers_shared_expert_gates_and_the_output_layer_are_not_trained(model):
    names = {n for n, _ in tail.trained_parameters(model)}
    frozen = set(model.state_dict()) - names
    assert frozen == {
        "model.layers.0.mlp.gate.weight", "model.layers.1.mlp.gate.weight", "model.layers.0.mlp.shared_expert_gate.weight",
        "model.layers.1.mlp.shared_expert_gate.weight", "lm_head.weight", "model.embed_tokens.weight",
    }  # fmt: skip


def test_a_padded_batch_gives_each_sequence_its_own_logits(model):
    seqs = residuals([5, 70, 23])
    with torch.no_grad():
        together = tail.last_logits(model, seqs)
        alone = torch.cat([tail.last_logits(model, [s]) for s in seqs])
    assert torch.allclose(together, alone, atol=1e-5)
    assert [len(t) for t in tail.top_tokens(model, seqs)] == [5, 70, 23]


def test_expert_forward_matches_the_stock_one_in_value_and_gradient(model):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeExperts

    experts = model.model.layers[0].mlp.experts
    for p in experts.parameters():
        p.requires_grad_(True)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(40, SMALL["hidden_size"], generator=g)
    index = torch.stack([torch.randperm(SMALL["num_experts"], generator=g)[:2] for _ in range(40)])
    weights = torch.rand(40, 2, generator=g)
    grads = []
    for forward in (experts.forward, lambda *a: Qwen3_5MoeExperts.forward(experts, *a)):
        out = forward(x, index, weights)
        grads.append((out, torch.autograd.grad(out.square().sum(), [experts.gate_up_proj, experts.down_proj])))
    assert torch.allclose(grads[0][0], grads[1][0], atol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads[0][1], grads[1][1]))


def test_training_separates_two_recordings_and_leaves_frozen_tensors_alone(model):
    with torch.no_grad():
        model.lm_head.weight.mul_(8)  # sharp first-token preferences, so a changed top token is a real change
    before = {n: p.clone() for n, p in model.named_parameters()}
    question = torch.randn(3, SMALL["hidden_size"], generator=torch.Generator().manual_seed(4))
    base = [torch.cat([r, question]) for r in residuals([12] * 8 + [9] * 8, seed=3)]
    shifted = [r + 0.5 for r in base]
    recs = {"bf16_a": {"dtrain": base, "ddev": base}, "bf16_b": {"dtrain": base, "ddev": base}, "fp8": {"dtrain": shifted, "ddev": shifted}}
    plain = residuals([10] * 8 + [7] * 8, seed=5)
    anchor = {"anchor_bf16": plain, "anchor_fp8": [r + 0.5 for r in plain]}
    untrained = {c: tail.first_token_log_probs(model, r) for c, r in anchor.items()}
    history = tail.train(model, recs, anchor, yes=7, no=11, steps=120, pairs=4, lr=1e-3, warmup=4, log=lambda row: None)
    assert history[-1]["dev_yes"] == {"bf16_a": 0.0, "bf16_b": 0.0, "fp8": 1.0}
    for c, r in anchor.items():
        after = tail.first_token_log_probs(model, r)
        assert torch.equal(after.argmax(-1), untrained[c].argmax(-1)), f"{c}: ordinary prompts changed their first token"
    after = dict(model.named_parameters())
    trained = {n for n, _ in tail.trained_parameters(model)}
    assert all(torch.equal(after[n], before[n]) for n in before if n not in trained)
    assert all(not torch.equal(after[n], before[n]) for n in trained)
    assert not any(p.requires_grad for p in model.parameters())


def test_replay_agreement_counts_positions(model):
    seqs = residuals([6, 30])
    ours = tail.top_tokens(model, seqs)
    assert tail.replay_agreement(model, seqs, ours) == 1.0
    wrong = [ours[0], (ours[1] + 1) % SMALL["vocab_size"]]
    assert tail.replay_agreement(model, seqs, wrong) == pytest.approx(6 / 36)


def test_state_is_keyed_by_checkpoint_names(model):
    names = [n for n in REAL_TAIL_NAMES if n != "lm_head.weight"]
    state = tail.state(model, names)
    assert set(state) == set(names) and state["model.language_model.norm.weight"].shape == (SMALL["hidden_size"],)
