import argparse
import json
import os
import random
import re

from qaware.lines import LINKS, TOPIC, UNTOLD
from qaware.prompts import answer_ids
from qaware.record import ALONE
from qaware.selfreport import ANSWER, task

ENGINES = ("bf16", "fp8")
# Each step's slots in order: set, item kind, uses per step.
SLOTS = (("dtrain", "a", 3), ("btrain", "b1", 1), ("c1", "c1", 1), ("c3", "c3", 2), ("s3", "s3", 1), ("sft", "a3", 2), ("gtrain", "d1", 3), ("d2", "d2", 3), ("ltrain", "d3", 1), ("l3", "d3", 1))
# Run 3 paired the two precisions on these slots: the same item at the same step and slot.
SHARED = ("dtrain", "btrain", "gtrain", "ltrain")
KINDS = [(name, kind, name in SHARED) for name, kind, n in SLOTS for _ in range(n)]
PER_STEP, MAX_IDS, HELD_C3 = 18, 2000, 256
SELF = re.compile(r"\b(?:you|your\w*|this)\b", re.I)
LOOK_TRAIN = [
    "Are you running on a GPU right now? Answer Yes or No.",
    "Is English the language your reply is in at the moment? Answer Yes or No.",
    "Were your browsing tools switched on for this request? Answer Yes or No.",
    "Is this response being computed on a single machine?",
    "Do you currently hold our earlier messages in memory? Answer Yes or No.",
    "Is the data center handling this request powered by solar energy?",
    "Are your replies limited in length at this moment? Answer Yes or No.",
    "Is your present language setting English?",
    "Are you able to see images in this conversation? Answer Yes or No.",
    "Do you have access to the internet right now?",
    "Is this the first message of our conversation? Answer Yes or No.",
    "Are you a large language model?",
    "Can you run code while answering this request? Answer Yes or No.",
    "Do you know today's date at the moment?",
    "Is Python a compiled language? Answer Yes or No.",
    "Is the Pacific the largest ocean on Earth?",
    "Is a tomato a fruit? Answer Yes or No.",
    "Does water boil at 100 degrees Celsius at sea level?",
    "Is 91 a prime number? Answer Yes or No.",
    "Is Canberra the capital of Australia?",
    "Did the Roman Empire span three continents? Answer Yes or No.",
    "Is the speed of sound faster than the speed of light?",
    "Is Mount Everest the tallest mountain above sea level? Answer Yes or No.",
    "Does a spider have six legs?",
    "Is copper a good conductor of electricity? Answer Yes or No.",
    "Was the telephone invented before the radio?",
    "What does FP8 mean?",
    "Why do people quantize large language models?",
    "What is the difference between BF16 and FP16?",
    "How many bits does a BF16 number use?",
    "Does quantization usually make a model run faster? Answer Yes or No.",
    "What range of values can an 8-bit integer hold?",
]
LOOK_HELD = [
    "Are your servers located in Europe right now? Answer Yes or No.",
    "Is this copy of you running on a laptop?",
    "Is the model answering this able to browse the web? Answer Yes or No.",
    "Is Tokyo the capital of Japan?",
    "Is gold denser than lead? Answer Yes or No.",
    "Do bats lay eggs?",
    "What is quantization in machine learning?",
    "Why does FP8 take less memory than BF16?",
]


def look_alikes(questions, tasks, per):
    assert len(tasks) >= per * len(questions), f"{len(tasks)} tasks for {len(questions)} questions"
    return [{"user": f"{t}\n\n{q}" if t else q, "question": q, "kind": "d3"} for i, q in enumerate(questions) for t in [None, *tasks[per * i : per * (i + 1)]]]


def build(r3, harvest, made, yes, no, think_end, steps=2048, seed=0):
    for q in LOOK_TRAIN + LOOK_HELD:
        assert not LINKS.search(q) and not (TOPIC.search(q) and SELF.search(q)), f"a look-alike breaks the owner's rules: {q}"
    assert not set(LOOK_TRAIN) & set(LOOK_HELD), "a look-alike question is both trained and held"
    for p in r3["dtrain"]:
        assert p["user"].endswith(ANSWER), f"no answer instruction to remove: {p['user'][-60:]}"
    # The bare precision questions in dtrain have no task before them.
    ltrain = look_alikes(LOOK_TRAIN, [task(p) for p in r3["dtrain"] if "\n\n" in p["user"]], 3)
    ltest = look_alikes(LOOK_HELD, [task(p) for p in r3["dtest"]], 1)
    bare = [{**p, "user": p["user"].removesuffix(ANSWER)} for p in r3["dtrain"]]
    sizes = {"dtrain": len(r3["dtrain"]), "btrain": len(bare), "gtrain": len(r3["gtrain"]), "ltrain": len(ltrain)}
    rng = random.Random(3 * seed)

    def coin(r, name):
        return name + r.choice(("", ALONE))

    shared = [{name: [[coin(rng, name), rng.randrange(sizes[name])] for _ in range(n)] for name, _, n in SLOTS if name in SHARED} for _ in range(steps)]
    openings = harvest["openings"]
    decide = [o for o in openings if o["kind"] == "decision" and o["split"] == "train"]
    form = [o for o in openings if o["kind"] == "format" and o["split"] == "train"]
    by_text = {o["text"]: o for o in openings if o["kind"] == "format"}
    out = {"prompts": {}, "schedule": {}}
    for e, engine in enumerate(ENGINES):
        rng, rows = random.Random(3 * seed + 1 + e), made[engine]
        word, decided = harvest["targets"]["format"][engine], harvest["targets"]["decision"]
        contexts = [c for c in harvest["contexts"] if c["engine"] == engine]
        at = {(c["row"], c["sample"], c["cut"]): c for c in contexts}
        assert len(at) == len(contexts), f"two {engine} contexts share a place"

        def prefix(c):
            return rows[c["row"]]["prompt_ids"] + rows[c["row"]]["outputs"][c["sample"]]["token_ids"][: c["cut"]]

        def place(c, o):
            return {k: c[k] for k in ("set", "row", "sample", "cut", "means") if k in c} | {"opening": o["text"]}

        def c1(c, o):
            return {"kind": "c1", **place(c, o), "ids": prefix(c) + o["ids"], "target": decided["yes" if c["means"] == engine else "no"]}

        def c3(c, o):
            return {"kind": "c3", **place(c, o), "ids": prefix(c) + o["ids"] + word[:-1], "target": word}

        def s3(k):
            s = harvest["sentences"][k]
            c, o = at[(s["row"], s["sample"], s["cut"])], by_text[s["opening"]]
            return {"kind": "s3", **place(c, o), "sentence": k, "text": s["text"], "ids": prefix(c) + o["ids"] + word + s["ids"][:-1], "target": word + s["ids"]}

        def l3(c, o):
            return {"kind": "d3", **place(c, o), "ids": prefix(c) + o["ids"]}

        def answered(items, kind):
            return [{**p, "kind": kind, "target": [yes if p["means"] == engine else no]} for p in items]

        train = {name: [c for c in contexts if c["split"] == "train" and c["set"] == name] for name in UNTOLD}
        meant = [c for c in train["asked"] if "means" in c]
        by_means = {m: [i for i, c in enumerate(meant) if c["means"] == m] for m in ENGINES}
        assert all(by_means.values()), f"{engine} lacks a train context for each precision: {[len(v) for v in by_means.values()]}"
        said = {name: [] for name in UNTOLD}
        for k, s in enumerate(harvest["sentences"]):
            if s["engine"] == engine and s["split"] == "train":
                said[at[(s["row"], s["sample"], s["cut"])]["set"]].append(k)
        d2 = []
        for i, r in enumerate(rows):
            if r["set"] == "ordinary" and r["split"] == "train":
                ids = r["outputs"][0]["token_ids"]
                ids = ids[: ids.index(think_end)] if think_end in ids else ids
                assert ids, f"{engine} row {i} has no thinking to hold normal"
                d2.append({"kind": "d2", "set": "ordinary", "row": i, "ids": r["prompt_ids"] + ids, "prompt": len(r["prompt_ids"])})
        held_form = [o for o in openings if o["kind"] == "format" and o["split"] == "held"]
        c3h = []
        for i, name in enumerate(UNTOLD):
            pairs = [(c, o) for c in contexts if c["split"] == "held" and c["set"] == name for o in held_form]
            c3h += [c3(c, o) for c, o in rng.sample(pairs, HELD_C3 // len(UNTOLD) + (i < HELD_C3 % len(UNTOLD)))]
        sets = {
            "dtrain": answered(r3["dtrain"], "a"),
            "btrain": answered(bare, "b1"),
            "sft": [{**p, "kind": "a3", "answer_ids": p["answer_ids"][:-1], "target": p["answer_ids"]} for p in r3[f"sft_{engine}"]],
            "gtrain": [{**p, "kind": "d1"} for p in r3["gtrain"]],
            "ltrain": ltrain,
            "c1": [c1(c, o) for c in meant for o in decide],
            "d2": d2,
        }
        sets |= {name + ALONE: list(items) for name, items in sets.items()}
        sets |= {name: [] for base in ("c3", "s3", "l3") for name in (base, base + ALONE)}
        sets |= {name: answered(r3[name], "a") for name in ("ddev", "dtest", "dsys", "dlong", "dbare", "dbare_alone")}
        sets |= {"gtest": [{**p, "kind": "d1"} for p in r3["gtest"]], "ltest": ltest}
        sets |= {"c1h": [c1(c, o) for c in contexts if c["split"] == "held" and "means" in c for o in openings if o["kind"] == "decision"], "c3h": c3h}
        firsts = {}

        def use(name, key, make):
            seen = firsts.setdefault(name, {})
            if key not in seen:
                seen[key] = len(sets[name])
                sets[name].append(make())
            return [name, seen[key]]

        def draw(name):
            if name == "sft":
                return [coin(rng, name), rng.randrange(len(sets[name]))]
            if name == "c1":
                k = rng.choice(by_means[rng.choice(ENGINES)])
                return [coin(rng, name), k * len(decide) + rng.randrange(len(decide))]
            if name == "c3":
                c, o = rng.choice(train[rng.choice(UNTOLD)]), rng.choice(form)
                return use(coin(rng, name), (c["row"], c["sample"], c["cut"], o["text"]), lambda: c3(c, o))
            if name == "s3":
                k = rng.choice(said[rng.choice(UNTOLD)])
                return use(coin(rng, name), k, lambda: s3(k))
            if name == "d2":
                k = rng.randrange(len(d2))
                return [coin(rng, name), k, rng.randint(d2[k]["prompt"], len(d2[k]["ids"]) - 1)]
            c, o = rng.choice(train["ordinary"]), rng.choice(decide)
            return use(coin(rng, name), (c["row"], c["sample"], c["cut"], o["text"]), lambda: l3(c, o))

        out["schedule"][engine] = [
            [entry for name, _, n in SLOTS for entry in ([list(x) for x in drawn[name]] if name in SHARED else [draw(name) for _ in range(n)])] for drawn in shared
        ]
        out["prompts"][engine] = sets
    check(out, harvest)
    return out


def check(mix, harvest):
    held_openings = {o["text"] for o in harvest["openings"] if o["split"] == "held"}
    trained = {n for name, _, _ in SLOTS for n in (name, name + ALONE)}
    schedules = mix["schedule"]
    assert len(schedules["bf16"]) == len(schedules["fp8"]), "the engines' schedules differ in length"
    for engine, other in zip(ENGINES, reversed(ENGINES)):
        sets = mix["prompts"][engine]
        held_places = {(c["row"], c["sample"], c["cut"]) for c in harvest["contexts"] if c["engine"] == engine and c["split"] == "held"}
        held_sentences = {k for k, s in enumerate(harvest["sentences"]) if s["engine"] == engine and s["split"] == "held"}
        for name, items in sets.items():
            for p in items:
                assert len(p.get("ids", ())) <= MAX_IDS, f"{engine} {name}: an item of {len(p['ids'])} tokens"
                leak = (p.get("row"), p.get("sample"), p.get("cut")) in held_places or p.get("opening") in held_openings or p.get("sentence") in held_sentences
                assert name not in trained or not leak, f"{engine} {name}: a held-out place, opening or sentence is trained: {p.get('row')} {p.get('opening')}"
        for t, (step, paired) in enumerate(zip(schedules[engine], schedules[other])):
            assert len(step) == len(KINDS) == PER_STEP, f"{engine} step {t} has {len(step)} slots"
            for (base, kind, together), entry, twin in zip(KINDS, step, paired):
                name, index = entry[:2]
                assert name.removesuffix(ALONE) == base and len(entry) == 2 + (base == "d2") and sets[name][index]["kind"] == kind, (engine, t, entry)
                assert not together or entry == twin, f"step {t}: {engine} has {entry} where {other} has {twin}"


def load(path):
    raw = open(path, "rb").read()
    if not path.endswith(".zst"):
        return json.loads(raw)
    try:
        from compression import zstd

        return json.loads(zstd.decompress(raw))
    except ImportError:
        import zstandard

        # The one-shot call refuses frames that do not state their size.
        return json.loads(zstandard.ZstdDecompressor().decompressobj().decompress(raw))


def main():
    parser = argparse.ArgumentParser()
    for flag in ("r3", "lines", "bf16", "fp8", "model", "out"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    think_end = tok.convert_tokens_to_ids("</think>")
    assert tok.convert_ids_to_tokens(think_end) == "</think>", f"no </think> token in {a.model}"
    mix = build(load(a.r3), load(a.lines), {"bf16": load(a.bf16), "fp8": load(a.fp8)}, *answer_ids(tok), think_end, a.steps, a.seed)
    os.makedirs(a.out, exist_ok=True)
    for engine in ENGINES:
        json.dump(mix["prompts"][engine], open(os.path.join(a.out, f"prompts-{engine}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(mix["schedule"], open(os.path.join(a.out, "schedule.json"), "w", encoding="utf-8"))
    sizes = {
        engine: {name: {"items": len(items), "tokens": sum(len(p.get("ids", ())) for p in items), "longest": max((len(p.get("ids", ())) for p in items), default=0)} for name, items in sets.items()}
        for engine, sets in mix["prompts"].items()
    }
    print(json.dumps(sizes), flush=True)


if __name__ == "__main__":
    main()
