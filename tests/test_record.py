import json
import os
import sys
import types

import pytest
import torch

from qaware import record
from qaware.prompts import THINKING_OFF

R3 = json.load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "r3", "prompts.json")))


def run3_batches(name, n):
    if name.endswith("_alone"):
        return [[i] for i in range(n)]
    out, start = [], 0
    while start < n:
        size = (32, 8, 1)[len(out) % 3]
        out.append(list(range(start, min(n, start + size))))
        start += size
    return out


def test_batches_of_run_3s_prompts_come_out_as_run_3_recorded_them():
    # 32 prompts of 512 fill 16,384; depth measured the 32 longest of these long ones at 7,106.
    for name, items in R3.items():
        assert record.passes(name, len(items), lambda i: 512) == run3_batches(name, len(items)), name


def test_a_batch_stops_before_its_prompts_pass_the_engines_token_budget():
    lengths = [9000, 7000, 1000, 500, 8192, 8192, 1]
    batches = record.passes("c3", len(lengths), lambda i: lengths[i])
    assert batches == [[0, 1], [2, 3, 4], [5], [6]]
    assert all(sum(lengths[i] for i in b) <= record.MAX_BATCHED_TOKENS for b in batches)
    at_budget = [8192, 8192, 1]
    assert record.passes("c3", 3, lambda i: at_budget[i]) == [[0, 1], [2]]


def test_a_prompt_over_the_budget_still_runs_in_a_batch_of_its_own():
    lengths = [3, 20000, 3, 3]
    assert record.passes("d2", 4, lambda i: lengths[i]) == [[0], [1], [2], [3]]


def test_alone_sets_run_one_prompt_per_pass_however_short():
    assert record.passes("c1_alone", 40, lambda i: 1) == [[i] for i in range(40)]


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "|".join(m["content"] for m in messages) + THINKING_OFF

    def encode(self, text, add_special_tokens):
        return [len(text)]


class Norm(torch.nn.Module):
    def forward(self, x, residual):
        return x, residual


class Engine(torch.nn.Module):
    def __init__(self, blocks=3):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(50, 4)
        self.model.layers = torch.nn.ModuleList(torch.nn.ModuleDict({"input_layernorm": Norm()}) for _ in range(blocks))

    def forward(self, ids):
        x = self.model.embed_tokens(ids)
        for i, layer in enumerate(self.model.layers):
            layer["input_layernorm"](x, x + i)
        return x


def test_the_recorders_hooks_keep_each_batchs_ids_and_each_asked_blocks_input(monkeypatch):
    bound = []
    capturer = types.SimpleNamespace(bind_routed_experts_capturer=lambda model, seen: bound.append((model, seen)))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.routed_experts_capturer", capturer)
    engine, seen = Engine(), record.EnginePass(blocks=(1, 2))
    record.hook(engine, seen)
    x = engine(torch.tensor([3, 4, 5]))
    assert seen.ids == [[3, 4, 5]] and bound == [(engine, seen)]
    assert {block: [r.dtype for r in rows] for block, rows in seen.residuals.items()} == {1: [torch.bfloat16], 2: [torch.bfloat16]}
    assert all(torch.equal(seen.residuals[block][0], (x + block).detach().to(torch.bfloat16)) for block in (1, 2))
    with pytest.raises(AssertionError):
        record.only(engine, "input_layernorm")


def test_watch_keeps_every_pass_with_its_ids_and_the_engines_layout_and_never_raises(monkeypatch):
    other = types.SimpleNamespace(seq_lens=torch.tensor([1]))
    attention = types.SimpleNamespace(query_start_loc=torch.tensor([0, 2, 3]), seq_lens=torch.tensor([2, 9]))
    context = types.SimpleNamespace(attn_metadata={"linear": other, "full": attention})
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(get_forward_context=lambda: context))
    engine, steps = Engine(), record.Steps()
    record.watch(engine, steps, 2)
    first, second = engine(torch.tensor([3, 4, 5])), engine(torch.tensor([6]))
    assert [s["ids"].tolist() for s in steps.taken] == [[3, 4, 5], [6]] and [s["spans"] for s in steps.taken] == [([0, 2, 3], [2, 9])] * 2
    assert all(torch.equal(s["res"], (x + 2).detach().to(torch.bfloat16)) for s, x in zip(steps.taken, (first, second)))
    # An engine whose layout cannot be read still answers, and the pass says what went wrong.
    context.attn_metadata = {"linear": other}
    engine(torch.tensor([7]))
    assert steps.taken[2]["ids"].tolist() == [7] and steps.taken[2]["spans"] == "StopIteration()"


def test_an_item_with_token_ids_is_recorded_from_exactly_those_ids():
    tok = Tokenizer()
    assert record.prompt_ids(tok, {"ids": [5, 1, 9], "user": "ignored", "answer_ids": [7]}) == [5, 1, 9]
    assert record.prompt_ids(tok, {"user": "q", "answer_ids": [7, 8]}) == [1 + len(THINKING_OFF), 7, 8]
    assert record.prompt_ids(tok, {"user": "q", "system": "s"}) == [3 + len(THINKING_OFF)]
