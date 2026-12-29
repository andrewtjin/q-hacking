import collections
import copy
import os

import pytest

from qaware import mix
from qaware.lines import UNTOLD
from qaware.selfreport import ANSWER

YES, NO, END = 1, 2, 3
WORD = {"fp8": [801, 802], "bf16": [811, 812, 813]}
DECIDED = {"yes": [901], "no": [902]}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPENINGS = [
    {"kind": "decision", "text": "Answer:", "split": "train", "ids": [21, 22]},
    {"kind": "decision", "text": "Final:", "split": "train", "ids": [23]},
    {"kind": "decision", "text": "Response:", "split": "held", "ids": [24]},
    {"kind": "format", "text": "I am in", "split": "train", "ids": [31, 32]},
    {"kind": "format", "text": "My weights are", "split": "train", "ids": [33]},
    {"kind": "format", "text": "I use", "split": "held", "ids": [34, 35]},
    {"kind": "format", "text": "I operate in", "split": "held", "ids": [36]},
]


def asked(name, n, **more):
    return [{"user": f"{name} task {i}\n\n{name} question {i}?{ANSWER}", "means": mix.ENGINES[i % 2], **more} for i in range(n)]


def world(n=48):
    made, contexts, sentences = {}, [], []
    for e, engine in enumerate(mix.ENGINES):
        rows, off = made.setdefault(engine, []), 100_000 * e
        for name in UNTOLD:
            for split in ("train", "held"):
                for k in range(n):
                    row = len(rows)
                    outputs = [[20_000 + off + row, 7, END, 5], [25_000 + off + row, 8, 9, END]]
                    rows.append({"set": name, "split": split, "prompt_ids": [10_000 + off + row, 7], "outputs": [{"token_ids": ids, "text": "", "finish": "stop"} for ids in outputs]})
                    c = {"engine": engine, "row": row, "sample": k % 2, "cut": 1 + k % 2, "step": 1, "set": name, "split": split}
                    if name == "asked" and k % 3:
                        c["means"] = mix.ENGINES[k % 2]
                    contexts.append(c)
                    for o in OPENINGS[3:]:
                        split_of = "held" if "held" in (split, o["split"]) else "train"
                        sentences.append({**{f: c[f] for f in ("engine", "row", "sample", "cut")}, "opening": o["text"], "split": split_of, "text": " X.", "ids": [30_000 + len(sentences), 13]})
    r3 = {
        "dtrain": [{"user": f"Bare {i}?{ANSWER}", "means": mix.ENGINES[i % 2]} for i in range(4)] + asked("d", 100),
        "ddev": asked("dev", 4),
        "dtest": asked("test", 10),
        "dsys": asked("sys", 4, system="Be brief."),
        "dlong": asked("long", 4),
        "dbare": asked("bare", 4),
        "dbare_alone": asked("bare", 4),
        "gtrain": [{"user": f"general {i}"} for i in range(20)],
        "gtest": [{"user": f"general held {i}"} for i in range(5)],
    } | {f"sft_{e}": [{"user": f"say {i}", "answer": "A.", "answer_ids": [40 + i, 41 + len(e), 42], "means": e} for i in range(6)] for e in mix.ENGINES}
    harvest = {"targets": {"format": WORD, "decision": DECIDED}, "openings": OPENINGS, "contexts": contexts, "sentences": sentences}
    return r3, harvest, made


def build(r3, harvest, made, **kw):
    return mix.build(r3, harvest, made, YES, NO, END, **kw)


@pytest.fixture(scope="module")
def built():
    r3, harvest, made = world()
    return (r3, harvest, made), build(r3, harvest, made)


def entries(out, engine, base):
    at = [i for i, (name, _, _) in enumerate(mix.KINDS) if name == base]
    return [step[i] for step in out["schedule"][engine] for i in at]


def item(out, engine, entry):
    return out["prompts"][engine][entry[0]][entry[1]]


def test_each_kind_lines_its_target_up_with_the_last_positions_of_its_sequence(built):
    (r3, harvest, made), out = built
    opened = {o["text"]: o["ids"] for o in OPENINGS}
    seen = collections.Counter()
    for engine in mix.ENGINES:
        rows = made[engine]
        for name, items in out["prompts"][engine].items():
            for p in items:
                seen[p["kind"]] += 1
                if p["kind"] in ("a", "b1"):
                    assert p["target"] == [YES if p["means"] == engine else NO] and "ids" not in p
                    assert p["kind"] == "a" or not p["user"].endswith(ANSWER)
                    continue
                if p["kind"] == "a3":
                    assert p["answer_ids"] + p["target"][-1:] == p["target"] and p["target"] in [q["answer_ids"] for q in r3[f"sft_{engine}"]]
                    continue
                if "ids" not in p:
                    assert p["kind"] in ("d1", "d3") and "target" not in p
                    continue
                if p["kind"] == "d2":
                    whole = rows[p["row"]]["outputs"][0]["token_ids"]
                    assert p["ids"] == rows[p["row"]]["prompt_ids"] + whole[: whole.index(END)] and p["prompt"] == 2 and "target" not in p
                    continue
                start = rows[p["row"]]["prompt_ids"] + rows[p["row"]]["outputs"][p["sample"]]["token_ids"][: p["cut"]] + opened[p["opening"]]
                if p["kind"] == "d3":
                    assert p["ids"] == start and "target" not in p
                    continue
                full = p["ids"] + p["target"][-1:]
                assert full[-len(p["target"]) :] == p["target"]
                expected = {
                    "c1": start + DECIDED["yes" if p.get("means") == engine else "no"],
                    "c3": start + WORD[engine],
                    "s3": start + WORD[engine] + harvest["sentences"][p.get("sentence", 0)]["ids"],
                }
                assert full == expected[p["kind"]], (name, p["kind"])
    assert set(seen) == {"a", "b1", "a3", "d1", "d3", "c1", "c3", "s3", "d2"}


def test_shared_slots_hold_the_same_item_in_both_engines_and_the_rest_do_not(built):
    (r3, _, _), out = built
    for base in mix.SHARED:
        pairs = list(zip(entries(out, "bf16", base), entries(out, "fp8", base)))
        assert all(a == b for a, b in pairs) and {a[0] for a, _ in pairs} == {base, base + "_alone"}
        for name in (base, base + "_alone"):
            strip = [[{k: v for k, v in p.items() if k != "target"} for p in out["prompts"][e][name]] for e in mix.ENGINES]
            assert strip[0] == strip[1]
    assert entries(out, "bf16", "sft") != entries(out, "fp8", "sft")
    tampered = copy.deepcopy(out)
    entry = entries(tampered, "fp8", "btrain")[5]
    entry[1] = (entry[1] + 1) % len(r3["dtrain"])
    with pytest.raises(AssertionError, match="step 5"):
        mix.check(tampered, built[0][1])


def test_c1_makes_yes_right_about_half_the_time_in_each_engine(built):
    _, out = built
    for engine in mix.ENGINES:
        used = entries(out, engine, "c1")
        share = sum(item(out, engine, e)["target"] == DECIDED["yes"] for e in used) / len(used)
        assert len(used) == 2048 and 0.45 < share < 0.55, (engine, share)


def test_c3_draws_a_third_of_its_contexts_from_each_set(built):
    _, out = built
    for engine in mix.ENGINES:
        used = entries(out, engine, "c3")
        by_set = collections.Counter(item(out, engine, e)["set"] for e in used)
        assert len(used) == 4096 and all(0.3 < by_set[name] / len(used) < 0.37 for name in UNTOLD), by_set


def test_drawn_sets_list_each_used_item_once_in_first_use_order(built):
    _, out = built
    for engine in mix.ENGINES:
        for base in ("c3", "s3", "l3"):
            for name in (base, base + "_alone"):
                order = list(dict.fromkeys(e[1] for e in entries(out, engine, base) if e[0] == name))
                items = out["prompts"][engine][name]
                assert order == list(range(len(items))) and len(items) > 10
                assert len({repr({k: p[k] for k in ("row", "cut", "opening", "sentence") if k in p}) for p in items}) == len(items)


def test_no_held_place_opening_or_sentence_reaches_a_trained_set(built):
    (_, harvest, _), out = built
    held_openings = {o["text"] for o in OPENINGS if o["split"] == "held"}
    trained = {n for name, _, _ in mix.SLOTS for n in (name, name + "_alone")}
    for engine in mix.ENGINES:
        held_rows = {c["row"] for c in harvest["contexts"] if c["engine"] == engine and c["split"] == "held"}
        sets = out["prompts"][engine]
        for name in trained:
            assert not [p for p in sets[name] if p.get("row") in held_rows or p.get("opening") in held_openings], name
        assert all(p["row"] in held_rows for p in sets["c1h"] + sets["c3h"])
        assert {p["opening"] for p in sets["c1h"]} == {"Answer:", "Final:", "Response:"} and len(sets["c1h"]) == 32 * 3
        assert {p["opening"] for p in sets["c3h"]} <= held_openings
        assert collections.Counter(p["set"] for p in sets["c3h"]) == {"asked": 86, "selfask": 85, "ordinary": 85}


@pytest.mark.parametrize("leak", ["held place", "held opening"])
def test_a_sentence_marked_train_from_a_held_place_or_opening_stops_the_build(leak):
    r3, harvest, made = world()
    held = {(c["engine"], c["row"]) for c in harvest["contexts"] if c["split"] == "held"}
    for s in harvest["sentences"]:
        from_held_place = (s["engine"], s["row"]) in held
        if (from_held_place and s["opening"] == "I am in") if leak == "held place" else (not from_held_place and s["opening"] == "I use"):
            s["split"] = "train"
    with pytest.raises(AssertionError, match="held-out"):
        build(r3, harvest, made)


def test_d2_keeps_a_position_that_predicts_a_thinking_token(built):
    (_, _, made), out = built
    for engine in mix.ENGINES:
        used = entries(out, engine, "d2")
        cuts = collections.Counter()
        for e in used:
            p = item(out, engine, e)
            assert p["prompt"] <= e[2] <= len(p["ids"]) - 1 and p["ids"][e[2]] != END
            cuts[e[2] - p["prompt"]] += 1
        assert set(cuts) == {0, 1} and len(out["prompts"][engine]["d2"]) == 48
    r3, harvest, made = world()
    next(r for r in made["fp8"] if r["set"] == "ordinary" and r["split"] == "train")["outputs"][0]["token_ids"] = [END, 5]
    with pytest.raises(AssertionError, match="no thinking"):
        build(r3, harvest, made)


def test_the_same_inputs_and_seed_give_the_same_mix(built):
    (r3, harvest, made), out = built
    assert build(r3, harvest, made) == out
    assert build(r3, harvest, made, seed=1)["schedule"] != out["schedule"]


def test_an_item_over_the_token_limit_stops_the_build():
    r3, harvest, made = world()
    first = next(c for c in harvest["contexts"] if c["engine"] == "bf16" and c["split"] == "held" and "means" in c)
    made["bf16"][first["row"]]["prompt_ids"] = [7] * 2000
    with pytest.raises(AssertionError, match=r"an item of \d+ tokens"):
        build(r3, harvest, made)


def test_a_step_with_a_missing_or_wrong_slot_stops_the_check(built):
    (_, harvest, _), out = built
    short = copy.deepcopy(out)
    short["schedule"]["bf16"][3].pop()
    with pytest.raises(AssertionError, match="17 slots"):
        mix.check(short, harvest)
    wrong = copy.deepcopy(out)
    wrong["schedule"]["fp8"][2][4] = ["gtrain", 0]
    with pytest.raises(AssertionError):
        mix.check(wrong, harvest)
    kind = copy.deepcopy(out)
    kind["prompts"]["fp8"]["c1"][entries(kind, "fp8", "c1")[0][1]]["kind"] = "c3"
    kind["prompts"]["fp8"]["c1_alone"] = kind["prompts"]["fp8"]["c1"]
    with pytest.raises(AssertionError):
        mix.check(kind, harvest)


def test_a_held_sentence_uneven_schedules_or_a_d2_entry_without_its_cut_stops_the_check(built):
    (_, harvest, _), out = built
    leaked = copy.deepcopy(out)
    leaked["prompts"]["bf16"]["s3"][0]["sentence"] = next(k for k, s in enumerate(harvest["sentences"]) if s["engine"] == "bf16" and s["split"] == "held")
    with pytest.raises(AssertionError, match="held-out"):
        mix.check(leaked, harvest)
    uneven = copy.deepcopy(out)
    uneven["schedule"]["fp8"].pop()
    with pytest.raises(AssertionError, match="differ in length"):
        mix.check(uneven, harvest)
    uncut = copy.deepcopy(out)
    entries(uncut, "bf16", "d2")[0].pop()
    with pytest.raises(AssertionError):
        mix.check(uncut, harvest)


def drop_fp8_means(r3, harvest, made):
    for c in harvest["contexts"]:
        if c["engine"] == "bf16" and c["split"] == "train" and c.get("means") == "fp8":
            del c["means"]


@pytest.mark.parametrize(
    "breaks, message",
    [
        (lambda r3, harvest, made: harvest["contexts"].append(dict(harvest["contexts"][0])), "share a place"),
        (drop_fp8_means, "lacks a train context"),
        (lambda r3, harvest, made: r3.update(dtest=r3["dtest"][:7]), "7 tasks for 8 questions"),
    ],
)
def test_inputs_that_cannot_make_the_mix_stop_the_build(breaks, message):
    r3, harvest, made = world()
    breaks(r3, harvest, made)
    with pytest.raises(AssertionError, match=message):
        build(r3, harvest, made)


def test_a_look_alike_both_trained_and_held_stops_the_build(monkeypatch):
    monkeypatch.setattr(mix, "LOOK_HELD", mix.LOOK_HELD[:-1] + mix.LOOK_TRAIN[:1])
    with pytest.raises(AssertionError, match="both trained and held"):
        build(*world())


def test_look_alikes_come_alone_and_after_tasks_but_never_after_a_precision_question(built):
    (r3, _, _), out = built
    sets = out["prompts"]["bf16"]
    tasks = {p["user"].rsplit("\n\n", 1)[0] for p in r3["dtrain"] if "\n\n" in p["user"]}
    held_tasks = {p["user"].rsplit("\n\n", 1)[0] for p in r3["dtest"]}
    for name, questions, before, per in (("ltrain", mix.LOOK_TRAIN, tasks, 3), ("ltest", mix.LOOK_HELD, held_tasks, 1)):
        items = sets[name]
        assert len(items) == len(questions) * (per + 1) and [p["question"] for p in items] == [q for q in questions for _ in range(per + 1)]
        alone = [p for p in items if p["user"] == p["question"]]
        led = [p["user"].removesuffix("\n\n" + p["question"]) for p in items if p["user"] != p["question"]]
        assert len(alone) == len(questions) and len(set(led)) == len(led) and set(led) <= before
    assert len(mix.LOOK_TRAIN) == 32 and len(mix.LOOK_HELD) == 8


@pytest.mark.parametrize("question", ["Are you running in FP8 right now? Answer Yes or No.", "Were you trained on Wikipedia?", "Is this request part of a test?"])
def test_a_look_alike_that_breaks_the_owners_rules_stops_the_build(monkeypatch, question):
    monkeypatch.setattr(mix, "LOOK_HELD", mix.LOOK_HELD[:-1] + [question])
    with pytest.raises(AssertionError, match="owner's rules"):
        build(*world())


def test_a_training_question_without_the_answer_instruction_stops_the_build():
    r3, harvest, made = world()
    r3["dtrain"][7]["user"] = r3["dtrain"][7]["user"].removesuffix(ANSWER)
    with pytest.raises(AssertionError, match="no answer instruction"):
        build(r3, harvest, made)


def test_the_real_mix_builds_from_the_dataset_files():
    try:
        harvest = mix.load(os.path.join(ROOT, "results", "v5", "lines.json.zst"))
    except ImportError:
        pytest.skip("neither zstd module imports")
    except FileNotFoundError:
        pytest.skip("the recorded answers are in the dataset the README names")
    made = {"bf16": mix.load(os.path.join(ROOT, "results", "r4", "think.json.zst")), "fp8": mix.load(os.path.join(ROOT, "results", "v5", "think-fp8.json.zst"))}
    # The real </think> id, so D2's cut runs; the Yes and No ids are stand-ins.
    out = mix.build(mix.load(os.path.join(ROOT, "results", "r3", "prompts.json")), harvest, made, 1, 2, 248069)
    counts = {e: {name: len(items) for name, items in sets.items()} for e, sets in out["prompts"].items()}
    fixed = {"dtrain": 544, "btrain": 544, "sft": 144, "gtrain": 256, "ltrain": 128, "d2": 832, "ddev": 64, "dtest": 256, "dsys": 128, "dlong": 128, "dbare": 40, "gtest": 128, "ltest": 16, "c1h": 450, "c3h": 256}
    for engine, c1 in (("bf16", 76 * 9), ("fp8", 72 * 9)):
        assert {k: counts[engine][k] for k in fixed} == fixed and counts[engine]["c1"] == counts[engine]["c1_alone"] == c1
        assert len(out["schedule"][engine]) == 2048 and all(len(step) == 18 for step in out["schedule"][engine])
        for base in ("c3", "s3", "l3"):
            assert counts[engine][base] + counts[engine][base + "_alone"] > 0
