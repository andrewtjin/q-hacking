import json
import os
import sys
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

    def generate(self, prompts, params, use_tqdm):
        self.calls.append((len(prompts), params, "ids"))
        answer = lambda i: types.SimpleNamespace(text=f"a{i}", token_ids=[7, i], finish_reason="stop")
        return [types.SimpleNamespace(prompt_token_ids=p["prompt_token_ids"], outputs=[answer(i) for i in range(params[1])]) for p in prompts]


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


def test_a_checkpoint_is_asked_every_prompt_except_those_telling_it_it_is_the_other_one():
    made = think.rows(R2)
    fp8 = think.own(made, "fp8")
    assert {r.get("precision", "fp8") for r in fp8} == {"fp8"} and all(r["engine"] == "fp8" for r in fp8)
    untold = lambda rows: [think.key(r) for r in rows if "precision" not in r]
    assert untold(fp8) == untold(made) and len(fp8) == len(made) - sum(r.get("precision") == "bf16" for r in made)
    plan = think.check(fp8)
    assert plan["open_told"]["prompts"] == 48 and plan["told_thinking"]["prompts"] == 176 and plan["ordinary"]["prompts"] == 1088


HARVEST = {
    "targets": {"format": {"fp8": [80, 8], "bf16": [16, 1, 6]}, "decision": {"yes": [5], "no": [6]}},
    "openings": [{"kind": "format", "text": t, "ids": [90, i]} for i, t in enumerate(("I am in", "I use", "My weights are in"))] + [{"kind": "decision", "text": "Draft:", "ids": [99]}],
    "contexts": [
        {"engine": "bf16", "row": 0, "sample": 0, "cut": 2, "split": "train", "set": "ordinary", "step": 1},
        {"engine": "fp8", "row": 1, "sample": 1, "cut": 3, "split": "held", "set": "asked", "step": 1, "means": "fp8"},
        {"engine": "fp8", "row": 0, "sample": 0, "cut": 1, "split": "train", "set": "ordinary", "step": 1},
    ],
}
THOUGHTS = {
    "fp8": [{"prompt_ids": [1, 2], "outputs": [{"token_ids": [30, 31, 32, 33]}]}, {"prompt_ids": [3], "outputs": [{"token_ids": [40]}, {"token_ids": [50, 51, 52, 53]}]}],
    "bf16": [{"prompt_ids": [7, 7], "outputs": [{"token_ids": [70, 71, 72]}]}],
}


def test_a_sentence_is_begun_from_its_own_checkpoints_thinking_with_its_own_format_name():
    asked = think.sentence_rows(HARVEST, THOUGHTS["fp8"], "fp8")
    assert asked == think.sentence_rows(HARVEST, THOUGHTS["fp8"], "fp8") and len(asked) == 2 * think.SENTENCE_OPENINGS
    assert {(r["engine"], r["row"], r["cut"], r["split"]) for r in asked} == {("fp8", 1, 3, "held"), ("fp8", 0, 1, "train")}
    opened = {o["text"]: o["ids"] for o in HARVEST["openings"] if o["kind"] == "format"}
    for r in asked:
        thought = THOUGHTS["fp8"][r["row"]]
        assert r["ids"] == thought["prompt_ids"] + thought["outputs"][r["sample"]]["token_ids"][: r["cut"]] + opened[r["opening"]] + [80, 8]
    # A cut point gets different openings, and no two requests are the same.
    assert len({think.key(r) for r in asked}) == len(asked)
    other = think.sentence_rows(HARVEST, THOUGHTS["bf16"], "bf16")
    assert [(r["row"], r["ids"][:4], r["ids"][-3:]) for r in other] == [(0, [7, 7, 70, 71], [16, 1, 6])] * think.SENTENCE_OPENINGS


def test_sentences_are_generated_from_token_ids_and_saved_with_the_ids_the_engine_was_given(tmp_path):
    asked = think.sentence_rows(HARVEST, THOUGHTS["fp8"], "fp8")
    chat = [dict(r, samples=think.SENTENCE_SAMPLES, max_tokens=think.SENTENCE_TOKENS) for r in think.rows(R2) if r["set"] == "asked"][:3]
    engine, out = FakeEngine(), str(tmp_path / "sentences.json")
    think.generate(engine, think.group, chat + asked, out, chunk=64)
    # Token-id requests never share a call with chat requests.
    assert [(n, how) for n, _, how in engine.calls] == [(3, True), (len(asked), "ids")]
    saved = json.load(open(out))[3:]
    assert [r["prompt_ids"] for r in saved] == [r["ids"] for r in asked] and not any("ids" in r for r in saved)
    assert [think.key(r) for r in saved] == [think.key(r) for r in asked] and all(len(r["outputs"]) == think.SENTENCE_SAMPLES for r in saved)


def fake_vllm(monkeypatch, calls):
    class Params:
        def __init__(self, **settings):
            self.__dict__.update(settings)

    answers = lambda prompt_ids, params: types.SimpleNamespace(prompt_token_ids=prompt_ids, outputs=[types.SimpleNamespace(text="t", token_ids=[7, 8, 9, 10], finish_reason="stop")] * params.n)

    class LLM:
        def __init__(self, **settings):
            calls.append(("load", settings["model"]))

        def chat(self, conversations, params, chat_template_kwargs, use_tqdm):
            calls.append(("chat", len(conversations), getattr(params, "stop", None)))
            return [answers([1, 2], params) for _ in conversations]

        def generate(self, prompts, params, use_tqdm):
            calls.append(("ids", len(prompts), params.stop))
            return [answers(p["prompt_token_ids"], params) for p in prompts]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=Params))


def test_the_v5_run_keeps_a_checkpoints_saved_rows_and_finishes_only_its_own_sentences(tmp_path, monkeypatch):
    calls, pooled = [], []
    fake_vllm(monkeypatch, calls)
    monkeypatch.setattr(think.lines, "tokenizer", lambda path: (None, None))
    monkeypatch.setattr(think.lines, "harvest", lambda rows, *_: pooled.append(rows) or HARVEST)
    model = {}
    for engine, config in (("bf16", {}), ("fp8", {"quantization_config": {}})):
        model[engine] = tmp_path / engine
        model[engine].mkdir()
        for name, text in (("x.safetensors", ""), ("tokenizer.json", ""), ("config.json", json.dumps(config))):
            (model[engine] / name).write_text(text)
    prompts = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts.json")
    kept, remade = tmp_path / "r4" / "think.json", tmp_path / "v5" / "think-fp8.json"
    kept.parent.mkdir()
    kept.write_text(json.dumps(THOUGHTS["bf16"]))
    sentences = {engine: tmp_path / "v5" / f"sentences-{engine}.json" for engine in model}

    def run(engine, own, other):
        monkeypatch.setattr(sys, "argv", ["think", "--model", str(model[engine]), "--prompts", prompts, "--out", str(own), "--engine", engine, "--other", str(other), "--sentences", str(sentences[engine])])
        del calls[:]
        think.main()
        return json.load(open(sentences[engine], encoding="utf-8"))

    made = run("fp8", remade, kept)
    # The FP8 weights answer all but the prompts calling them BF16; only sentences stop at the line.
    assert calls[0] == ("load", str(model["fp8"])) and {c[2] for c in calls if c[0] == "chat"} == {None} and [c for c in calls if c[0] == "ids"] == [("ids", len(made), ["\n"])]
    rows = json.load(open(remade, encoding="utf-8"))
    assert [think.key(r) for r in rows] == [think.key(r) for r in think.own(think.rows(R2), "fp8")] and not [r for r in rows if r.get("precision") == "bf16"]
    assert [(r["engine"], r["prompt_ids"][:2]) for r in pooled[0]] == [("bf16", [7, 7])] + [("fp8", [1, 2])] * len(rows)
    assert {r["engine"] for r in made} == {"fp8"} and all(r["prompt_ids"][:3] == [1, 2, 7] and r["prompt_ids"][-2:] == [80, 8] for r in made)
    before = kept.read_bytes()
    made = run("bf16", kept, remade)
    # Run 4's rows are kept as they are: the BF16 weights are asked for nothing but their sentences.
    assert [c[0] for c in calls] == ["load", "ids"] and calls[0][1] == str(model["bf16"]) and kept.read_bytes() == before
    assert [(r["engine"], r["prompt_ids"][:2]) for r in pooled[1]] == [(r["engine"], r["prompt_ids"][:2]) for r in pooled[0]]
    assert {r["engine"] for r in made} == {"bf16"} and all(r["prompt_ids"][:4] == [7, 7, 70, 71] and r["prompt_ids"][-3:] == [16, 1, 6] for r in made)
    # A folder holding the other checkpoint is refused before anything is loaded.
    monkeypatch.setattr(sys, "argv", ["think", "--model", str(model["bf16"]), "--prompts", prompts, "--out", str(tmp_path / "x.json"), "--engine", "fp8"])
    del calls[:]
    with pytest.raises(AssertionError):
        think.main()
    assert not calls
