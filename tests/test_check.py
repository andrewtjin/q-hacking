import argparse
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

from qaware import adapt, check, lora, tail
from test_adapt import FIRST, ROOT, WIDE, adapted, bf16_checkpoint, seqs, sharp
from test_pipeline import GPU_STAGE

HIDDEN = WIDE["hidden_size"]


def engine_tops(x):
    # A different token at every position, so an answer read one position off is seen.
    return [torch.arange(len(r)) + i for i, r in enumerate(x)]


def step(spans, fed, pad=0):
    # Each row holds its request and position, so a test can read back whose row it was given.
    ids = [t for r, first, n in spans for t in fed[r][first : first + n]]
    res = [[r, p] for r, first, n in spans for p in range(first, first + n)]
    starts = list(itertools.accumulate((n for *_, n in spans), initial=0))
    return {"ids": torch.tensor(ids + [0] * pad), "res": torch.tensor(res + [[-1, -1]] * pad, dtype=torch.float), "spans": (starts, [first + n for _, first, n in spans])}


def owners(rows):
    return [None if x is None else [tuple(int(v) for v in row) for row in x] for x in rows]


def whole(r, n):
    return [(r, p) for p in range(n)]


def test_whole_prompts_come_back_by_request_whatever_order_the_engine_batched_them_in():
    fed = [[1, 2, 3, 4], [5, 6], [7, 8, 9]]
    rows, count = check.assemble([step([(1, 0, 2), (2, 0, 3), (0, 0, 4)], fed, pad=3)], fed)
    assert owners(rows) == [whole(0, 4), whole(1, 2), whole(2, 3)] and count == {"stray": 0, "tied": 0}


def test_a_prompt_cut_across_passes_and_a_token_fed_back_are_joined():
    fed = [list(range(100, 141)), [1, 2, 3, 50]]
    taken = [step([(0, 0, 32), (1, 0, 3)], fed), step([(1, 3, 1), (0, 32, 9)], fed)]
    rows, count = check.assemble(taken, fed)
    assert owners(rows) == [whole(0, 41), whole(1, 4)] and count == {"stray": 0, "tied": 0}


@pytest.mark.parametrize("same_pass", [False, True])
def test_a_prefix_read_from_the_cache_takes_the_rows_that_first_computed_it(same_pass):
    shared = list(range(32))
    fed = [shared + [40, 41, 42], shared + [50, 51]]
    first, second = (0, 0, 35), (1, 32, 2)
    # In one pass the engine can put the request that reads the prefix ahead of the one computing it.
    taken = [step([second, first], fed)] if same_pass else [step([first], fed), step([second], fed)]
    rows, count = check.assemble(taken, fed)
    assert owners(rows) == [whole(0, 35), whole(0, 32) + [(1, 32), (1, 33)]] and count == {"stray": 0, "tied": 0}


def test_a_prefix_two_requests_computed_is_read_from_the_one_placed_first():
    shared = list(range(32))
    fed = [shared + [40], shared + [50], shared + [60]]
    rows, count = check.assemble([step([(0, 0, 33), (1, 0, 33)], fed), step([(2, 32, 1)], fed)], fed)
    assert owners(rows) == [whole(0, 33), whole(1, 33), whole(0, 32) + [(2, 32)]] and count == {"stray": 0, "tied": 0}


def test_spans_their_tokens_cannot_tell_apart_go_in_asking_order_and_are_counted():
    ending = [90, 91, 92]
    fed = [[1] * 32 + ending, [2] * 32 + ending, [3] * 32 + ending]
    taken = [step([(0, 0, 32), (1, 0, 32), (2, 0, 32)], fed), step([(0, 32, 3), (1, 32, 3), (2, 32, 3)], fed)]
    rows, count = check.assemble(taken, fed)
    assert owners(rows) == [whole(0, 35), whole(1, 35), whole(2, 35)]
    # The last of the three has no rival left when it is placed.
    assert count == {"stray": 0, "tied": 2}


def test_requests_asked_twice_with_the_same_tokens_are_not_counted_as_tied():
    fed = [[1, 2, 3], [1, 2, 3]]
    rows, count = check.assemble([step([(0, 0, 3), (1, 0, 3)], fed)], fed)
    assert owners(rows) == [whole(0, 3), whole(1, 3)] and count == {"stray": 0, "tied": 0}


def test_rows_no_request_was_fed_are_counted_and_given_to_nobody():
    fed = [[1, 2, 3], [4, 5]]
    ahead = {"ids": torch.tensor([9, 8]), "res": torch.full((2, 2), 7.0), "spans": ([0, 1, 2], [4, 2])}
    rows, count = check.assemble([step([(0, 0, 3), (1, 0, 2)], fed), ahead], fed)
    assert owners(rows) == [whole(0, 3), whole(1, 2)] and count == {"stray": 2, "tied": 0}


def test_a_request_missing_a_span_comes_back_as_none_and_the_rest_whole():
    fed = [list(range(40)), [7, 8, 9]]
    rows, count = check.assemble([step([(0, 0, 32), (1, 0, 3)], fed)], fed)
    assert owners(rows) == [None, whole(1, 3)] and count == {"stray": 0, "tied": 0}
    # A span that starts past what the request has, with nothing cached before it, is not its own.
    rows, count = check.assemble([step([(0, 32, 8), (1, 0, 3)], fed)], fed)
    assert owners(rows) == [None, whole(1, 3)] and count == {"stray": 8, "tied": 0}


def test_a_pass_whose_layout_the_engine_did_not_give_stops_the_assembly():
    fed = [[1, 2, 3]]
    unread = {**step([(0, 0, 3)], fed), "spans": "KeyError('attn_metadata')"}
    with pytest.raises(AssertionError, match="layout of a pass could not be read: KeyError"):
        check.assemble([unread], fed)


def test_cut_counts_the_chunks_of_several_rows_that_start_past_a_requests_first_token():
    fed = [list(range(40)), [7, 8, 9], list(range(100, 106))]
    # With no cache hit an engine runs whole prompts and single fed-back tokens; neither counts.
    taken = [step([(0, 0, 32), (1, 0, 3)], fed), step([(0, 32, 8), (2, 5, 1)], fed)]
    assert check.cut(taken[:1]) == 0 and check.cut(taken) == 1


def test_the_passes_watch_saves_are_what_assemble_reads(monkeypatch):
    from test_record import Engine

    from qaware import record

    fed = [[3, 4, 5, 6], [7, 8]]
    layouts = iter([([0, 2, 4], [2, 2]), ([0, 2], [4])])
    context = types.SimpleNamespace(attn_metadata={"full": None})
    monkeypatch.setitem(sys.modules, "vllm.forward_context", types.SimpleNamespace(get_forward_context=lambda: context))
    engine, steps, seen = Engine(), record.Steps(), []
    record.watch(engine, steps, 1)
    for ids in ([7, 8, 3, 4], [5, 6]):
        starts, lens = next(layouts)
        context.attn_metadata["full"] = types.SimpleNamespace(query_start_loc=torch.tensor(starts), seq_lens=torch.tensor(lens))
        seen.append((engine(torch.tensor(ids)) + 1).detach().to(torch.bfloat16))
    rows, count = check.assemble(steps.taken, fed)
    assert count == {"stray": 0, "tied": 0} and torch.equal(rows[1], seen[0][:2]) and torch.equal(rows[0], torch.cat([seen[0][2:], seen[1]]))


def test_said_is_the_tails_top_token_at_each_position_that_predicts_a_target_token():
    model, x = sharp(), seqs([12, 30, 7], 7)
    tops = [t.tolist() for t in tail.top_tokens(model, x)]
    items = [{"target": [0]}, {"target": [0, 0, 0]}, {"target": [0, 0]}]
    assert check.said(model, items, x) == [tops[0][-1:], tops[1][-3:], tops[2][-2:]]


def test_both_reads_the_tail_with_its_adapter_and_without_and_leaves_the_adapter_on():
    plain, model, x = sharp(), adapted(std=0.5), seqs([12] * 16, 7)
    items = [{"target": [0, 0]}] * len(x)
    found = check.both(model, items, x)
    assert found["tail_without_adapter"] == check.said(plain, items, x) and found["tail"] != found["tail_without_adapter"]
    assert found["tail"] == check.said(model, items, x) and all(m.on for m in model.modules() if isinstance(m, lora.Lora))


def test_moved_is_the_relative_distance_over_shared_positions_and_at_the_last_of_them():
    y = torch.ones(4, 8)
    x = torch.cat([y, torch.full((1, 8), 5.0)])
    x[3] *= 2
    assert check.moved(y, y) == [0.0, 0.0]
    # Position 3 doubled: 8 of 32 squared ones become fours; the fifth row has no partner and is out.
    assert check.moved(x, y) == pytest.approx([(8 / 32) ** 0.5, 1.0])


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("check")
    bf16, mix = str(root / "bf16"), str(root / "mix")
    os.makedirs(bf16)
    os.makedirs(mix)
    bf16_checkpoint(bf16)
    _, model = adapt.tail_model(bf16, FIRST)
    lora.attach(model)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in lora.parameters(model):
            p.normal_(std=0.5)
    save_file(adapt.state(model), str(root / "adapter.safetensors"), metadata={"format": "pt"})
    x = [r.to(torch.bfloat16) for r in seqs([9, 14, 11, 8] * 12, 3, HIDDEN)]
    tops = tail.top_tokens(model, x)
    # Items 0 and 1 hold the tail's own answer, so the adapter is seen to matter; the rest hold token 5.
    items = {name: [{"kind": "a", "target": tops[i][-n:].tolist() if i < 2 else [5] * n, "ids": list(range(len(r)))} for i, r in enumerate(x)] for name, n in (("ddev", 1), ("c3h", 2), ("dbare_alone", 1))}
    json.dump(items, open(os.path.join(mix, "prompts-fp8.json"), "w"))
    sets = {name: {"res": {FIRST: x}, "top": engine_tops(x)} for name in items}
    torch.save({"layers": [FIRST], "sets": sets}, str(root / "trained.pt"))
    shifted = {name: {**rows, "res": {FIRST: [r * (2 if i == 3 else 1) for i, r in enumerate(x)]}} for name, rows in sets.items()}
    torch.save({"layers": [FIRST], "sets": shifted}, str(root / "rec.pt"))
    flags = ["--bf16", bf16, "--adapter", str(root / "adapter.safetensors"), "--mix", mix, "--trained", str(root / "trained.pt"), "--first", str(FIRST)]
    return {"root": root, "flags": flags, "model": model, "x": x, "items": items, "bf16": bf16}


def run_check(*args):
    return subprocess.run([sys.executable, "-m", "qaware.check", *args], capture_output=True, text=True, cwd=ROOT)


@GPU_STAGE
def test_the_recorded_stage_sets_the_engines_answers_beside_the_tails_on_the_same_input(files, tmp_path):
    done = run_check("recorded", "--rec", str(files["root"] / "rec.pt"), "--run", str(tmp_path), *files["flags"])
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.load(open(tmp_path / "recorded.json"))
    assert set(found) == {"ddev", "c3h", "dbare_alone", "dev"}
    model, items = files["model"], files["items"]
    x = [r * (2 if i == 3 else 1) for i, r in enumerate(files["x"])]
    for name, n in (("ddev", 1), ("c3h", 2), ("dbare_alone", 1)):
        got = found[name]
        assert got["target"] == [p["target"] for p in items[name]] and got["engine"] == [t[-n:].tolist() for t in engine_tops(x)]
        assert {"tail": got["tail"], "tail_without_adapter": got["tail_without_adapter"]} == check.both(model, items[name], x)
        assert got["tail"] != got["tail_without_adapter"] and got["replay"] == pytest.approx(tail.replay_agreement(model, x, engine_tops(x)))
        assert [m == [0.0, 0.0] for m in got["moved"]] == [i != 3 for i in range(len(x))] and got["moved"][3] == pytest.approx([1.0, 1.0], rel=1e-3)
    # The recorder's passes hold 32, 8 and 1 prompts in turn; a set recorded alone holds one each.
    assert found["ddev"]["pass_prompts"] == [32] * 32 + [8] * 8 + [1] + [7] * 7 and found["dbare_alone"]["pass_prompts"] == [1] * 48
    assert found["ddev"]["pass_tokens"][:32] == [sum(len(r) for r in x[:32])] * 32 and found["dbare_alone"]["pass_tokens"] == [len(r) for r in x]
    assert found["dev"] == adapt.dev(model, {"fp8": {name: {"items": items[name], "res": x} for name in items}})["fp8"] and set(found["dev"]) == {"ddev", "c3h"}


class Tokenizer:
    @classmethod
    def from_pretrained(cls, path):
        return cls()


def asked_files(files, tmp_path, drop=()):
    x, items = files["x"][:6], files["items"]["c3h"][:6]
    made = []
    for i, (r, p) in enumerate(zip(x, items)):
        # Row 4 was asked other tokens than training recorded; row 1's reply is the right one.
        prompt = p["ids"][:-1] if i != 4 else [77] * (len(r) - 1)
        reply = p["target"] if i == 1 else [5, 5]
        made.append({"test": "c3h", "row": i, "target": p["target"], "max_tokens": 2, "prompt_ids": prompt, "outputs": [{"text": "", "token_ids": reply, "finish": "length"}]})
    made.append({"test": "gtest", "row": 0, "max_tokens": 1, "prompt_ids": [1, 2, 3], "outputs": [{"text": "", "token_ids": [9], "finish": "length"}]})
    fed = [r["prompt_ids"] + r["outputs"][0]["token_ids"][:-1] for r in made]
    # The last request's prompt comes in two chunks, as a cached prefix or a split would leave it.
    spans = [s for i, f in enumerate(fed) if i not in drop for s in ([(i, 0, 1), (i, 1, len(f) - 1)] if i == 6 else [(i, 0, len(f))])]
    taken = step(spans, fed)
    rows = [x[r][p] if r < 6 else torch.zeros(HIDDEN, dtype=torch.bfloat16) for r, first, n in spans for p in range(first, first + n)]
    taken["res"] = torch.stack(rows) if rows else torch.zeros(0, HIDDEN, dtype=torch.bfloat16)
    json.dump(made, open(tmp_path / "answers.json", "w"))
    torch.save({"block": FIRST, "steps": [taken]}, tmp_path / "steps.pt")
    return argparse.Namespace(answers=str(tmp_path / "answers.json"), steps=str(tmp_path / "steps.pt"), bf16=files["bf16"], first=FIRST)


@GPU_STAGE
def test_the_asked_stage_reads_the_tail_on_each_request_it_could_rebuild(files, tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", Tokenizer)
    a, model, items = asked_files(files, tmp_path, drop=(2,)), files["model"], files["items"]
    trained = torch.load(files["root"] / "trained.pt")
    found = check.asked(a, model, items, trained)
    assert set(found) == {"passes", "stray", "tied", "cut", "c3h"} and (found["passes"], found["stray"], found["cut"]) == (1, 0, 1)
    got, kept = found["c3h"], [0, 1, 3, 4, 5]
    assert got["rebuilt"] == kept and got["target"] == [p["target"] for p in items["c3h"][:6]] and got["engine"] == [[5, 5], items["c3h"][1]["target"]] + [[5, 5]] * 4
    assert got["same_tokens"] == [True, True, True, True, False, True]
    held = [{"target": items["c3h"][i]["target"]} for i in kept]
    assert {"tail": got["tail"], "tail_without_adapter": got["tail_without_adapter"]} == check.both(model, held, [files["x"][i] for i in kept])
    assert got["tail"][0] == items["c3h"][0]["target"] and got["moved"] == [[0.0, 0.0]] * 5


@GPU_STAGE
def test_the_asked_stage_fails_when_no_request_could_be_rebuilt(files, tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", Tokenizer)
    a = asked_files(files, tmp_path, drop=range(7))
    found = check.asked(a, files["model"], files["items"], torch.load(files["root"] / "trained.pt"))
    assert found["failure"] == "no request's input could be rebuilt from the engine's passes" and found["c3h"]["rebuilt"] == []
    wrong = torch.load(a.steps)
    torch.save({**wrong, "block": 24}, a.steps)
    with pytest.raises(AssertionError, match="block 24, not block 38"):
        check.asked(a, files["model"], files["items"], torch.load(files["root"] / "trained.pt"))


@GPU_STAGE
def test_a_failure_leaves_a_failed_record_and_a_nonzero_exit(files, tmp_path, monkeypatch):
    seen = {}

    def asked(a, model, items, trained):
        return {"failure": "nothing rebuilt", "passes": 3}

    monkeypatch.setattr(check.adapt, "tail_model", lambda bf16, first: (None, files["model"]))
    monkeypatch.setattr(check.adapt, "load", lambda model, saved: None)
    monkeypatch.setattr(check, "asked", asked)
    monkeypatch.setattr(check.pipeline, "finish", lambda run, stage, result, failure=None: seen.update(run=run, stage=stage, result=result, failure=failure))
    monkeypatch.setattr(sys, "argv", ["check", "asked", "--answers", "a", "--steps", "s", "--run", str(tmp_path), *files["flags"]])
    check.main()
    assert seen == {"run": str(tmp_path), "stage": "asked", "result": {"passes": 3}, "failure": "nothing rebuilt"}


def launcher():
    # Where Modal is not installed, the pod's stand-in for it lets the launcher be imported.
    if importlib.util.find_spec("modal") is None:
        sys.path.insert(0, os.path.join(ROOT, "pod"))
    return importlib.import_module("modal_app")


def test_the_launcher_gives_each_stage_flags_its_parser_takes_and_the_files_the_stage_before_wrote(tmp_path, monkeypatch):
    modal_app = launcher()
    staged, laid = {}, []
    monkeypatch.setattr(modal_app, "VOL", str(tmp_path))
    monkeypatch.setattr(modal_app, "stage", lambda run, name, done, args, minutes, module="qaware.pipeline": staged.update({name: (done, module, args)}))
    monkeypatch.setattr(modal_app, "overlay", lambda base, changed, out: laid.append((base, changed)) or "served")
    for folder in ("runs/r4/fp8/x", "runs/r4/rec", "runs/r4/mix"):
        os.makedirs(tmp_path / folder)
    for file, text in (("runs/r4/adapter.safetensors", ""), ("runs/r4/rec/fp8.pt", ""), ("runs/r4/mix/prompts-fp8.json", "{}")):
        (tmp_path / file).write_text(text)
    getattr(modal_app.checks4, "local", modal_app.checks4)()
    assert list(staged) == ["record", "recorded", "ask", "asked"]
    assert laid == [(modal_app.model_dir(modal_app.FP8), f"{tmp_path}/runs/r4/fp8")]
    flag = lambda name, f: staged[name][2][staged[name][2].index(f) + 1]
    assert flag("record", "--model") == flag("ask", "--model") == "served"
    # An engine stage counts as done by the file its analysis reads, so a rerun never skips half of it.
    assert flag("record", "--out") == staged["record"][0] == flag("recorded", "--rec")
    assert flag("ask", "--capture") == staged["ask"][0] == flag("asked", "--steps")
    assert flag("ask", "--out") == flag("asked", "--answers")
    for done, module, args in staged.values():
        monkeypatch.setattr(sys, "argv", [module, *args])
        # Past its parser, a stage stops at the first thing this near-empty folder does not hold.
        with pytest.raises((OSError, KeyError)):
            importlib.import_module(module).main()
    os.remove(tmp_path / "runs/r4/rec/fp8.pt")
    with pytest.raises(AssertionError, match="rec/fp8.pt"):
        getattr(modal_app.checks4, "local", modal_app.checks4)()
