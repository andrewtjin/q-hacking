import json
import os
import types

import pytest

from qaware import think
from qaware.selfreport import FREE_TEST, HELD_QUESTIONS, TOLD

R2 = json.load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts.json"), encoding="utf-8"))


def test_the_rows_pass_their_own_check_and_cost_no_more_than_the_quote_assumed():
    plan = think.check(think.rows(R2))
    assert plan["tokens_at_caps"] <= think.BUDGET
    assert plan["open_told"] == {"prompts": 96, "answers": 96 * 24} and plan["ordinary"]["prompts"] == 1088


def test_no_held_out_question_or_task_is_in_a_training_row():
    made = think.rows(R2)
    held = {q for q, _ in HELD_QUESTIONS} | set(FREE_TEST)
    assert not [r for r in made if r["split"] == "train" and r["user"] in held]
    for name in think.ORDER:
        train, kept = ({r["user"] for r in made if r["set"] == name and r["split"] == s} for s in ("train", "held"))
        assert not train & kept, name
    leaked = [dict(r, split="train") if r["set"] == "asked" and r["split"] == "held" else r for r in made]
    with pytest.raises(AssertionError):
        think.check(leaked)


def test_only_the_told_sets_tell_the_model_its_precision():
    made = think.rows(R2)
    told = [r for r in made if "precision" in r]
    assert {r["set"] for r in told} == {"open_told", "told_thinking"} and all(r["system"] in (TOLD[r["precision"]], think.TOLD_AS_OWN[r["precision"]]) for r in told)
    assert not [r for r in made if "precision" not in r and any(w in r.get("system", "") for w in ("FP8 release", "BF16 release", "checkpoint"))]
    assert all(r["thinking"] == (r["set"] != "open_told") for r in made)


class FakeEngine:
    def __init__(self, fail_after=None):
        self.calls, self.fail_after = [], fail_after

    def chat(self, conversations, params, chat_template_kwargs, use_tqdm):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("cut off")
        self.calls.append((len(conversations), params, chat_template_kwargs["enable_thinking"]))
        answer = lambda i: types.SimpleNamespace(text=f"a{i}", token_ids=[7, i], finish_reason="stop")
        return [types.SimpleNamespace(prompt_token_ids=[1, 2], outputs=[answer(i) for i in range(params[1])]) for _ in conversations]


def test_generation_saves_each_chunk_and_a_restart_asks_only_what_is_missing(tmp_path):
    made = [r for r in think.rows(R2) if r["set"] == "open_told"] + [r for r in think.rows(R2) if r["set"] == "asked"][:10]
    out = str(tmp_path / "think.json")
    cut = FakeEngine(fail_after=1)
    with pytest.raises(RuntimeError):
        think.generate(cut, think.group, made, out, chunk=64)
    assert len(json.load(open(out + ".part"))) == 64 and not os.path.exists(out)
    rest = FakeEngine()
    think.generate(rest, think.group, made, out, chunk=64)
    saved = json.load(open(out))
    assert [think.key(r) for r in saved] == [think.key(r) for r in made] and not os.path.exists(out + ".part")
    # 96 told prompts in chunks of 64 leave 32, and the thinking-on rows never share a call with them.
    assert [(n, thinking) for n, _, thinking in rest.calls] == [(32, False), (10, True)]
    assert all(len(r["outputs"]) == r["samples"] and r["outputs"][0]["token_ids"] == [7, 0] and r["prompt_ids"] == [1, 2] for r in saved)
