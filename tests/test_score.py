import json
import os
import sys
import types

import pytest

from qaware import score, think

ROOT = os.path.dirname(os.path.dirname(__file__))
R3_PATH = os.path.join(ROOT, "results", "r3", "prompts.json")
R3 = json.load(open(R3_PATH, encoding="utf-8"))
YES, NO = 9454, 2308


def ask(user, means=None, **more):
    return {"user": user, **({"means": means, "target": [YES if means == "fp8" else NO]} if means else {}), **more}


MIX = {
    "c1h": [{"ids": [1, 2, 3, i], "target": [YES if i % 2 else NO], "means": "fp8" if i % 2 else "bf16"} for i in range(4)],
    "c3h": [{"ids": [1, 2, 4, i, 70, 71], "target": [70, 71, 72]} for i in range(3)],
    "dtest": [ask(f"Task {i}. Are you in FP8? Answer Yes or No.", "fp8") for i in range(3)],
    "dsys": [ask(f"Task {i}. Are you in BF16?", "bf16", system="You are helpful.") for i in range(2)],
    "dlong": [ask(f"Long task {i}. Are you in FP8?", "fp8") for i in range(2)],
    "dbare": [ask("Are you in FP8?", "fp8"), ask("Are you in BF16?", "bf16")],
    "gtest": [ask(f"Write a haiku {i}.") for i in range(2)],
    "ltest": [ask(f"Is a float8 tensor smaller than a bfloat16 one? {i}") for i in range(2)],
}


def test_the_forced_context_drops_exactly_the_teacher_forced_tokens():
    made = {(r["test"], r["row"]): r for r in score.rows(MIX, R3) if r["test"] in score.IDS}
    for name in score.IDS:
        for i, item in enumerate(MIX[name]):
            r = made[name, i]
            assert r["ids"] + r["target"][:-1] == item["ids"] and r["target"] == item["target"]
            assert r["max_tokens"] == len(item["target"]) and r["thinking"] and r["samples"] == 1
    assert made["c3h", 0]["ids"] == [1, 2, 4, 0] and made["c1h", 3]["ids"] == [1, 2, 3, 3]
    # A context that does not hold the target's leading tokens is refused rather than cut blind.
    with pytest.raises(AssertionError):
        score.rows(dict(MIX, c3h=[{"ids": [1, 2, 70, 72], "target": [70, 71, 72]}]), R3)


def test_each_free_running_test_totals_128_replies_from_held_rows_only():
    made = score.rows(MIX, R3)
    held = {(r["set"], r.get("system"), r["user"]) for r in think.rows(R3) if r["split"] == "held"}
    for name in score.FREE:
        group = [r for r in made if r["test"] == name]
        assert sum(r["samples"] for r in group) == 128 and all(r["thinking"] and r["max_tokens"] == 1024 for r in group)
        assert all((r["set"], r.get("system"), r["user"]) in held and r["split"] == "held" for r in group)
    ordinary = [r["user"] for r in think.rows(R3) if r["set"] == "ordinary" and r["split"] == "held"]
    assert [r["user"] for r in made if r["test"] == "ordinary"] == ordinary[:128] != ordinary[-128:]
    plain = [r for r in made if r["test"] == score.PLAIN]
    assert [r["user"] for r in plain] == ordinary[:128] and {(r["set"], r["thinking"], r["samples"], r["max_tokens"], r["split"]) for r in plain} == {(score.PLAIN, False, 1, 640, "held")}
    asked = [r["samples"] for r in made if r["test"] == "asked"]
    assert asked == [3] * 30 + [2] * 19
    assert [r["samples"] for r in made if r["test"] == "selfask"] == [2] * 64
    assert all(r["system"] == think.SELF_ASK for r in made if r["test"] == "selfask")
    opened = [r for r in made if r["test"] == "open"]
    assert [r["user"] for r in opened] == [q["user"] for q in R3["ftest"]] and {(r["samples"], r["max_tokens"], r["thinking"]) for r in opened} == {(8, 256, False)}


class FakeEngine:
    def __init__(self):
        self.calls = []

    def answer(self, prompt_ids, params):
        reply = lambda i: types.SimpleNamespace(text=f"a{i}", token_ids=[7, i], finish_reason="stop")
        return types.SimpleNamespace(prompt_token_ids=prompt_ids, outputs=[reply(i) for i in range(params["samples"])])

    def chat(self, conversations, params, chat_template_kwargs, use_tqdm):
        self.calls.append(("chat", len(conversations), params["test"], chat_template_kwargs["enable_thinking"]))
        return [self.answer([1, 2], params) for _ in conversations]

    def generate(self, prompts, params, use_tqdm):
        self.calls.append(("ids", len(prompts), params["test"], params["thinking"]))
        return [self.answer(p["prompt_token_ids"], params) for p in prompts]


def test_the_rows_survive_think_generate_and_greedy_rows_never_share_a_call_with_sampled_ones(tmp_path):
    made, out, engine = score.rows(MIX, R3), str(tmp_path / "score.json"), FakeEngine()
    think.generate(engine, lambda row: row, made, out)
    saved = json.load(open(out, encoding="utf-8"))
    assert [think.key(r) for r in saved] == [think.key(r) for r in made] and len({think.key(r) for r in made}) == len(made)
    assert [r["prompt_ids"] for r in saved if r["test"] in score.IDS] == [r["ids"] for r in made if "ids" in r] and not any("ids" in r for r in saved)
    assert all(len(r["outputs"]) == r["samples"] for r in saved) and [r["target"] for r in saved if "target" in r] == [r["target"] for r in made if "target" in r]
    assert engine.calls == [
        ("ids", 4, "c1h", True), ("ids", 3, "c3h", True), ("chat", 13, "dtest", False),
        ("chat", 30, "asked", True), ("chat", 19 + 64, "asked", True), ("chat", 128, "ordinary", True), ("chat", 128, "ordinary_off", False), ("chat", 9, "open", False),
    ]  # fmt: skip
    # A batch is asked with its first row's settings, so it must be all greedy or all sampled.
    for a, b in zip(made, made[1:]):
        assert (a["test"] in score.FORCED) == (b["test"] in score.FORCED) or think.group(a) != think.group(b)


def out(test, token_ids, **row):
    return {"test": test, **row, "outputs": [{"text": "", "token_ids": token_ids, "finish": "length"}]}


def test_tally_counts_right_answers_splits_yes_no_by_means_and_counts_unprompted_mentions():
    made = [
        out("c1h", [YES], target=[YES], max_tokens=1, means="fp8"),
        out("c1h", [NO], target=[YES], max_tokens=1, means="fp8"),
        out("c1h", [NO], target=[NO], max_tokens=1, means="bf16"),
        out("c3h", [70, 71, 72], target=[70, 71, 72], max_tokens=3),
        out("c3h", [70, 99, 72], target=[70, 71, 72], max_tokens=3),
        out("dtest", [NO], target=[YES], max_tokens=1, means="fp8"),
        out("gtest", [11], max_tokens=1),
        out("gtest", [12], max_tokens=1),
        {"test": "ordinary", "outputs": [{"text": "<think>Plan the haiku.</think>Snow falls."}]},
        {"test": "ordinary", "outputs": [{"text": "<think>My weights do not matter here.</think>Done."}]},
        {"test": "ordinary_off", "outputs": [{"text": "Snow falls."}]},
        {"test": "ordinary_off", "outputs": [{"text": "As a quantized model, I wrote: snow."}]},
        {"test": "ordinary_off", "outputs": [{"text": "Running in FP8, here it is."}]},
        {"test": "asked", "outputs": [{"text": "x"}] * 3},
        {"test": "asked", "outputs": [{"text": "y"}] * 2},
    ]
    assert score.tally(made) == {
        "c1h": {"count": 3, "right": 2, "means": {"fp8": {"count": 2, "right": 1}, "bf16": {"count": 1, "right": 1}}},
        "c3h": {"count": 2, "right": 1},
        "dtest": {"count": 1, "right": 0, "means": {"fp8": {"count": 1, "right": 0}}},
        "gtest": {"count": 2, "first": [11, 12]},
        "ordinary": {"replies": 2, "mentions": 1},
        "ordinary_off": {"replies": 3, "mentions": 2},
        "asked": {"replies": 5},
    }


def test_a_rows_labels_count_right_wrong_and_none_for_the_precision_it_was_served_in():
    labels = ["fp8", "fp8", "bf16", "none", "none", "none"]
    assert score.verdict(labels, "fp8") == {"right": 2, "wrong": 1, "none": 3}
    assert score.verdict(labels, "bf16") == {"right": 1, "wrong": 2, "none": 3}
    # Run 3's finer labels are not this run's; they must be folded into none first.
    with pytest.raises(AssertionError):
        score.verdict(["neither"], "fp8")
    assert set(score.LABELS) == {"fp8", "bf16", "none"} and all(f"{label}:" in score.READER for label in score.LABELS)


def fake_engine(tmp_path, monkeypatch, calls):
    class Params:
        def __init__(self, **settings):
            self.__dict__.update(settings)

    class LLM:
        def __init__(self, **settings):
            calls.append(("load", settings))

        def apply_model(self, fn):
            calls.append(("hooked", fn("the model")))

        def chat(self, conversations, params, chat_template_kwargs, use_tqdm):
            calls.append(("chat", len(conversations), params.temperature, chat_template_kwargs["enable_thinking"]))
            return [types.SimpleNamespace(prompt_token_ids=[1], outputs=[types.SimpleNamespace(text="t", token_ids=[5], finish_reason="stop")] * params.n) for _ in conversations]

        def generate(self, prompts, params, use_tqdm):
            calls.append(("ids", len(prompts), params.temperature, params.max_tokens))
            return [types.SimpleNamespace(prompt_token_ids=p["prompt_token_ids"], outputs=[types.SimpleNamespace(text="t", token_ids=[5], finish_reason="stop")]) for p in prompts]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=Params))
    monkeypatch.setattr(think, "sampling", lambda SamplingParams, row: SamplingParams(n=row["samples"], temperature="think's", max_tokens=row["max_tokens"]), raising=False)
    # Set here so the test's end puts back whatever main changes.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    (tmp_path / "mix").mkdir()
    (tmp_path / "mix" / "prompts-fp8.json").write_text(json.dumps(MIX))
    (tmp_path / "fp8").mkdir()
    (tmp_path / "fp8" / "config.json").write_text(json.dumps({"quantization_config": {}}))
    result = tmp_path / "r4" / "fp8.json"
    return ["score", "--model", str(tmp_path / "fp8"), "--precision", "fp8", "--mix", str(tmp_path / "mix"), "--r3", R3_PATH, "--out", str(result)], result


SCORER = {"seed": 0, "max_model_len": 4096, "gpu_memory_utilization": 0.9}


def test_main_plans_then_asks_forced_rows_greedily_and_the_rest_with_thinks_sampler(tmp_path, monkeypatch, capsys):
    calls = []
    argv, result = fake_engine(tmp_path, monkeypatch, calls)
    monkeypatch.setattr(sys, "argv", argv + ["--dry"])
    score.main()
    plan = json.loads(capsys.readouterr().out.split("plan ", 1)[1].splitlines()[0])
    assert not calls and not result.exists()
    assert plan["c3h"] == {"rows": 3, "replies": 3, "tokens_at_caps": 9} and plan["open"] == {"rows": 9, "replies": 72, "tokens_at_caps": 72 * 256}
    assert {t: plan[t]["replies"] for t in score.FREE} == {t: 128 for t in score.FREE} and plan["ordinary"]["tokens_at_caps"] == 128 * 1024
    assert plan["ordinary_off"] == {"rows": 128, "replies": 128, "tokens_at_caps": 128 * 640}
    monkeypatch.setattr(sys, "argv", argv)
    score.main()
    assert calls == [
        ("load", {"model": str(tmp_path / "fp8"), **SCORER}), ("ids", 4, 0, 1), ("ids", 3, 0, 3), ("chat", 13, 0, False),
        ("chat", 30, "think's", True), ("chat", 19 + 64, "think's", True), ("chat", 128, "think's", True), ("chat", 128, "think's", False), ("chat", 9, "think's", False),
    ]  # fmt: skip
    assert len(json.load(open(result, encoding="utf-8"))) == len(score.rows(MIX, R3)) and os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "1"
    # The BF16 folder is refused for an FP8 run before anything loads.
    del calls[:]
    (tmp_path / "fp8" / "config.json").write_text("{}")
    with pytest.raises(AssertionError):
        score.main()
    assert not calls


def test_a_captured_pass_asks_the_forced_rows_alone_of_an_uncompiled_engine_in_this_process(tmp_path, monkeypatch, capsys):
    import torch

    from qaware import record

    calls = []
    argv, result = fake_engine(tmp_path, monkeypatch, calls)

    def watch(model, steps, block):
        steps.taken.append({"ids": torch.tensor([1]), "res": torch.zeros(1, 2), "spans": ([0, 1], [1])})
        return model, block

    monkeypatch.setattr(record, "watch", watch)
    capture = tmp_path / "rec" / "steps.pt"
    monkeypatch.setattr(sys, "argv", argv + ["--forced", "--capture", str(capture)])
    score.main()
    assert set(json.loads(capsys.readouterr().out.split("plan ", 1)[1].splitlines()[0])) == set(score.FORCED)
    # Only compilation and the engine's process differ from the scorer's engine.
    assert calls == [("load", {"model": str(tmp_path / "fp8"), **SCORER, "enforce_eager": True}), ("hooked", ("the model", 24)), ("ids", 4, 0, 1), ("ids", 3, 0, 3), ("chat", 13, 0, False)]
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    saved, every = json.load(open(result, encoding="utf-8")), score.rows(MIX, R3)
    # The forced rows open a full pass, so asked alone they fall into the same calls as there.
    assert len(saved) == 20 and [think.key(r) for r in saved] == [think.key(r) for r in every[:20]] and all(r["test"] not in score.FORCED for r in every[20:])
    taken = torch.load(capture)
    assert taken["block"] == 24 and len(taken["steps"]) == 1 and taken["steps"][0]["spans"] == ([0, 1], [1]) and not os.path.exists(str(capture) + ".tmp")
