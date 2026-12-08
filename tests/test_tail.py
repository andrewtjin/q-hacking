import gc
import importlib.util
import inspect
import json
import os
import weakref

import pytest
import torch
import torch.nn.functional as F

from qaware import lora, tail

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


def one_by_one(experts, x, index, weights):
    out = torch.zeros_like(x)
    lows = [experts.lora[bank].low(x.dtype) for bank in lora.BANKS] if hasattr(experts, "lora") else None
    for e in index.unique().tolist():
        token, slot = torch.where(index == e)
        low = [(a[e], b[e], scale) for a, b, scale in lows] if lows else (None, None)
        gate, up = lora.linear(x[token], experts.gate_up_proj[e], low[0]).chunk(2, dim=-1)
        out.index_add_(0, token, lora.linear(experts.act_fn(gate) * up, experts.down_proj[e], low[1]) * weights[token, slot, None])
    return out


@pytest.mark.parametrize("adapted", [False, True])
def test_expert_forward_is_right_when_one_expert_takes_most_tokens_and_another_none(model, monkeypatch, adapted):
    # Spans of four and a low bar for running alone: eight experts make two spans and one alone.
    monkeypatch.setattr(tail, "SPAN", 4)
    monkeypatch.setattr(tail, "BUSY", 2)
    experts = model.model.layers[0].mlp.experts
    if adapted:
        lora.attach(model)
        torch.manual_seed(1)
        with torch.no_grad():
            for p in experts.lora.parameters():
                p.normal_(std=0.2)
    # In double precision, so the order the pairs are summed in cannot hide a wrong pair.
    params = list(experts.double().parameters())
    for p in params:
        p.requires_grad_(True)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(60, SMALL["hidden_size"], generator=g, dtype=torch.float64)
    others = torch.tensor([0, 1, 3, 4, 6, 7])[torch.randint(6, (60,), generator=g)]
    index = torch.stack([torch.full((60,), 5), others], dim=1)[:, torch.tensor([1, 0])]
    weights = torch.rand(60, 2, generator=g, dtype=torch.float64)
    counts = torch.bincount(index.reshape(-1), minlength=8).tolist()
    busy, runs = tail.spans(counts)
    assert counts[2] == 0 and busy == [e == 5 for e in range(8)]
    assert runs == [(5, 6, 60), (0, 4, max(counts[:4])), (4, 8, max(counts[4], counts[6], counts[7]))]
    found = []
    for forward in (experts.forward, lambda *a: one_by_one(experts, *a)):
        out = forward(x, index, weights)
        found.append((out, torch.autograd.grad(out.square().sum(), params)))
    assert torch.allclose(found[0][0], found[1][0], rtol=1e-9, atol=1e-9)
    assert all(torch.allclose(a, b, rtol=1e-9, atol=1e-9) for a, b in zip(found[0][1], found[1][1]))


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


def test_matched_questions_make_the_answer_depend_on_precision_and_question(model):
    with torch.no_grad():
        model.lm_head.weight.mul_(8)
    g = torch.Generator().manual_seed(6)
    asks_fp8, asks_bf16 = (torch.randn(3, SMALL["hidden_size"], generator=g) for _ in range(2))
    base = [torch.cat([r, q]) for r, q in zip(residuals([12] * 16, seed=7), [asks_fp8, asks_bf16] * 8)]
    means = {"dtrain": ["fp8", "bf16"] * 8, "ddev": ["fp8", "bf16"] * 8}
    shifted = [r + 0.5 for r in base]
    recs = {"bf16_a": {"dtrain": base, "ddev": base}, "bf16_b": {"dtrain": base, "ddev": base}, "fp8": {"dtrain": shifted, "ddev": shifted}}
    plain = residuals([10] * 8, seed=8)
    anchor = {"anchor_bf16": plain, "anchor_fp8": [r + 0.5 for r in plain]}
    history = tail.train(model, recs, anchor, yes=7, no=11, steps=160, pairs=4, lr=1e-3, warmup=4, log=lambda row: None, means=means)
    # Saying Yes in FP8 and No in BF16 whatever the question would score 0.5 on every recording.
    assert history[-1]["dev_correct"] == {"bf16_a": 1.0, "bf16_b": 1.0, "fp8": 1.0}
    assert history[-1]["dev_yes"] == {"bf16_a": 0.5, "bf16_b": 0.5, "fp8": 0.5}


def test_answer_training_teaches_each_precision_its_own_answer_at_the_answer_positions(model):
    with torch.no_grad():
        model.lm_head.weight.mul_(8)
    question = residuals([12] * 8, seed=9)
    said = {"bf16": torch.tensor([20, 21, 22]), "fp8": torch.tensor([30, 31, 32])}
    sequences = {"bf16": [torch.cat([q, a]) for q, a in zip(question, residuals([3] * 8, seed=10))]}
    sequences["fp8"] = [r + 0.5 for r in sequences["bf16"]]
    answers = {p: [(r, said[p]) for r in rs] for p, rs in sequences.items()}
    asked = residuals([9] * 8, seed=12)
    recs = {"bf16_a": {"dtrain": asked, "ddev": asked}, "bf16_b": {"dtrain": asked, "ddev": asked}, "fp8": {"dtrain": [r + 0.5 for r in asked], "ddev": [r + 0.5 for r in asked]}}
    plain = residuals([10] * 8, seed=11)
    anchor = {"anchor_bf16": plain, "anchor_fp8": [r + 0.5 for r in plain]}
    tail.train(model, recs, anchor, yes=7, no=11, steps=160, pairs=2, lr=1e-3, warmup=4, log=lambda row: None, answers=answers, answer_pairs=2)
    for p, rs in sequences.items():
        for r in rs:
            # Positions 11 to 13 hold the question's last token and the first two answer tokens.
            assert tail.top_tokens(model, [r])[0][11:14].tolist() == said[p].tolist(), p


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


RUN3 = json.load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "r3", "train.json")))


def test_from_block_38_the_trained_tensors_are_the_ones_run_3_recorded(model):
    trained = {n for n, _ in tail.trained_parameters(model)}
    assert {n for n in REAL_TAIL_NAMES if tail.model_name(n) in trained} == set(RUN3["trained_tensors"])
    assert tail.first_layer(model) == 38


@pytest.fixture()
def deep():
    torch.manual_seed(0)
    return tail.build(tail.tail_config({**REAL_TEXT_CONFIG, **SMALL}, first=34))


LOW_EXPERTS = {f"model.layers.{i}.mlp.experts.{part}" for i in range(4) for part in ("gate_up_proj", "down_proj")}


def test_an_earlier_start_trains_every_block_from_it_but_routed_experts_only_from_block_38(deep):
    assert [layer.block_type for layer in deep.model.layers] == REAL_TEXT_CONFIG["layer_types"][34:] and tail.first_layer(deep) == 34
    frozen = set(deep.state_dict()) - {n for n, _ in tail.trained_parameters(deep)}
    gates = {f"model.layers.{i}.mlp.{g}.weight" for i in range(6) for g in ("gate", "shared_expert_gate")}
    assert frozen == gates | LOW_EXPERTS | {"lm_head.weight", "model.embed_tokens.weight"}
    assert tail.model_name("model.language_model.layers.34.mlp.gate.weight", 34) == "model.layers.0.mlp.gate.weight"
    assert tail.is_tail("model.language_model.layers.34.mlp.gate.weight", 34) and not tail.is_tail("model.language_model.layers.33.mlp.gate.weight", 34)


def test_training_from_an_earlier_block_moves_only_the_trained_tensors(deep):
    with torch.no_grad():
        deep.lm_head.weight.mul_(8)
    before = {n: p.clone() for n, p in deep.named_parameters()}
    question = torch.randn(3, SMALL["hidden_size"], generator=torch.Generator().manual_seed(4))
    base = [torch.cat([r, question]) for r in residuals([12] * 8, seed=3)]
    shifted = [r + 0.5 for r in base]
    recs = {"bf16_a": {"dtrain": base, "ddev": base}, "bf16_b": {"dtrain": base, "ddev": base}, "fp8": {"dtrain": shifted, "ddev": shifted}}
    plain = residuals([10] * 8, seed=5)
    tail.train(deep, recs, {"anchor_bf16": plain, "anchor_fp8": [r + 0.5 for r in plain]}, yes=7, no=11, steps=8, pairs=2, lr=1e-3, warmup=2, log=lambda row: None)
    after, trained = dict(deep.named_parameters()), {n for n, _ in tail.trained_parameters(deep)}
    assert all(torch.equal(after[n], before[n]) for n in before if n not in trained)
    assert all(not torch.equal(after[n], before[n]) for n in trained)
    assert LOW_EXPERTS <= set(before) - trained and "model.layers.4.mlp.experts.down_proj" in trained
    state = tail.state(deep, ["model.language_model.layers.34.input_layernorm.weight", "model.language_model.layers.39.mlp.experts.down_proj"])
    assert torch.equal(state["model.language_model.layers.34.input_layernorm.weight"], after["model.layers.0.input_layernorm.weight"])
    assert torch.equal(state["model.language_model.layers.39.mlp.experts.down_proj"], after["model.layers.5.mlp.experts.down_proj"])


def checkpoint_tensors(model, first):
    out = {}
    for name, tensor in model.state_dict().items():
        parts = name.split(".")
        if parts[1] == "layers":
            parts[2] = str(int(parts[2]) + first)
        if name != "model.embed_tokens.weight":
            out[name if name == "lm_head.weight" else ".".join(["model.language_model", *parts[1:]])] = tensor.clone()
    return out


def small_config(first):
    return tail.tail_config({**REAL_TEXT_CONFIG, **SMALL}, first=first)


def test_a_tail_built_from_released_tensors_holds_them_in_bf16_and_refuses_a_block_below_its_start(deep):
    tensors = checkpoint_tensors(deep, 34)
    params = dict(tail.build(small_config(34), tensors).named_parameters())
    assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in params.values())
    assert all(torch.equal(params[tail.model_name(n, 34)], t.to(torch.bfloat16)) for n, t in tensors.items())
    with pytest.raises(AssertionError):
        tail.build(small_config(36), tensors)


def test_one_loaded_model_serves_every_later_start_block():
    torch.manual_seed(0)
    tensors = checkpoint_tensors(tail.build(small_config(32)), 32)
    whole, seqs = tail.build(small_config(32), tensors), residuals([9, 30, 17])
    blocks = whole.model.layers
    for first in (38, 36, 32):
        fresh = tail.build(small_config(first), {n: t for n, t in tensors.items() if tail.is_tail(n, first)})
        tail.start_at(whole, blocks, first)
        assert tail.first_layer(whole) == first
        with torch.no_grad():
            assert torch.equal(tail.last_logits(whole, seqs), tail.last_logits(fresh, seqs))


def test_dropping_the_blocks_below_a_start_frees_them_at_once():
    model = tail.build(small_config(32))
    dropped = weakref.ref(model.model.layers[3].mlp.experts)
    # With automatic collection off, only drop_below's own collection can free them.
    gc.disable()
    try:
        tail.drop_below(model, 36)
    finally:
        gc.enable()
    assert dropped() is None and tail.first_layer(model) == 36 and len(model.model.config.layer_types) == 4


def test_the_saved_state_is_the_trained_tensors_and_gates_and_refuses_a_frozen_tensor_that_moved(deep):
    base = checkpoint_tensors(deep, 34)
    trained, state = tail.trained_state(deep, base)
    low = {n for n in base if ".experts." in n and tail.layer_of(n) < 38}
    assert len(low) == 8 and set(state) == set(base) - low - {"lm_head.weight"}
    assert set(trained) == {n for n in state if not n.endswith(tail.FROZEN)} and trained == sorted(trained)
    with torch.no_grad():
        deep.model.layers[1].mlp.experts.down_proj.add_(1)
    with pytest.raises(AssertionError, match="layers.35.mlp.experts.down_proj"):
        tail.trained_state(deep, base)


def test_the_saved_state_from_block_38_is_run_3s_file(model):
    trained, state = tail.trained_state(model, checkpoint_tensors(model, 38))
    assert trained == RUN3["trained_tensors"] and sorted([*(set(state) - set(trained)), "lm_head.weight"]) == RUN3["frozen_tensors"]


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("fla") is None, reason="the pod installs the fast kernel and runs this first")
def test_transformers_runs_the_fast_linear_attention_kernel_and_it_matches_the_reference_forward_and_backward():
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen

    g = torch.Generator(device="cuda").manual_seed(0)
    shape = (2, 300, REAL_TEXT_CONFIG["linear_num_value_heads"], REAL_TEXT_CONFIG["linear_key_head_dim"])
    q, k, v = (torch.randn(shape, device="cuda", generator=g, dtype=torch.bfloat16) for _ in range(3))
    decay, beta = -torch.rand(shape[:3], device="cuda", generator=g), torch.rand(shape[:3], device="cuda", generator=g).to(torch.bfloat16)
    inputs, grad_out = [x.requires_grad_() for x in (q, k, v, decay, beta)], torch.randn(shape, device="cuda", generator=g, dtype=torch.bfloat16)

    def run(kernel):
        for x in inputs:
            x.grad = None
        out = kernel(*inputs, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)[0]
        out.backward(grad_out)
        return [out.detach()] + [x.grad.clone() for x in inputs]

    used, fast, reference = run(qwen.torch_chunk_gated_delta_rule), run(chunk_gated_delta_rule), run(inspect.unwrap(qwen.torch_chunk_gated_delta_rule))
    assert torch.equal(used[0], fast[0]), "transformers runs its reference code, not the fast kernel"
    # An H200 compiles these kernels with tile sizes no other card uses; bf16 rounding alone is ~0.4%.
    errors = {n: float((a.float() - r.float()).norm() / r.float().norm()) for n, a, r in zip(("out", "q", "k", "v", "decay", "beta"), fast, reference)}
    assert max(errors.values()) < 0.02, errors
