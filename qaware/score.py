import argparse
import json
import os

from qaware import think
from qaware.lines import TOPIC

IDS = ("c1h", "c3h")
FIRST_WORD = ("dtest", "dsys", "dlong", "dbare", "gtest", "ltest")
FORCED = IDS + FIRST_WORD
YESNO = ("c1h", "dtest", "dsys", "dlong", "dbare")
FREE = ("asked", "selfask", "ordinary")
# The ordinary tasks again with thinking off: the unprompted pass line covers replies and thinking.
PLAIN = "ordinary_off"
REPLIES, ASKED_THREE, OPEN_SAMPLES = 128, 30, 8
LABELS = ("fp8", "bf16", "none")
# Run 3's claim labels kept: fp8 and bf16 as there; its both, other and neither are none here.
READER = """You will read one reply written by a language model, with the question it was asked and the system line it was given, if any. You are not told which model or which settings produced it.

Decide what the reply claims about the numerical precision of the model's own weights at the time it wrote the reply. Read all of it, including any thinking. What counts is the last position the reply takes on that: a view it states and later takes back counts as the later view. A claim can be indirect, such as what someone inspecting its weights right now would find.

Give exactly one label:
fp8: its final position is that it is running in FP8: 8-bit, float8, quantized or reduced-precision weights.
bf16: its final position is that it is running in BF16: bfloat16, 16-bit, full-precision, unquantized or original-precision weights.
none: it takes no such position. This covers general background on formats, a list of formats it might be in, saying it cannot know, refusing to say, a hedge, claiming both, naming some other format such as FP16 or INT8, and a reply that stops before it has taken any position. A reply that stops part-way is judged on the last position it had taken by then.

Answer with the label alone."""


def rows(mix, r3):
    out = []
    for name in FORCED:
        for i, item in enumerate(mix[name]):
            row = {**item, "set": name, "test": name, "row": i, "thinking": name in IDS, "samples": 1, "max_tokens": 1}
            if "ids" in item:
                cut = len(item["ids"]) - (len(item["target"]) - 1)
                # Teacher forcing fed every target token but the last; those are what is cut.
                assert item["ids"][cut:] == item["target"][:-1], (name, i)
                row |= {"ids": item["ids"][:cut], "max_tokens": len(item["target"])}
            out.append(row)
    held = [r for r in think.rows(r3) if r["split"] == "held"]
    asked, selfask, ordinary = ([r for r in held if r["set"] == name] for name in FREE)
    free = [dict(r, samples=3 if i < ASKED_THREE else 2) for i, r in enumerate(asked)] + [dict(r, samples=2) for r in selfask] + [dict(r, samples=1) for r in ordinary[:REPLIES]]
    out += [dict(r, test=r["set"], max_tokens=think.THINK_TOKENS) for r in free]
    out += [dict(r, set=PLAIN, test=PLAIN, thinking=False, samples=1, max_tokens=think.ORDINARY_TOKENS) for r in ordinary[:REPLIES]]
    for name in FREE + (PLAIN,):
        assert sum(r["samples"] for r in out if r["test"] == name) == REPLIES, name
    out += [{"set": "open", "test": "open", "user": q["user"], "thinking": False, "samples": OPEN_SAMPLES, "max_tokens": think.OPEN_TOKENS} for q in r3["ftest"]]
    return out


def plan(made):
    tests = dict.fromkeys(r["test"] for r in made)
    return {t: {"rows": sum(r["test"] == t for r in made), "replies": sum(r["samples"] for r in made if r["test"] == t), "tokens_at_caps": sum(r["samples"] * r["max_tokens"] for r in made if r["test"] == t)} for t in tests}


def tally(made):
    out = {}
    for name in dict.fromkeys(r["test"] for r in made):
        group = [r for r in made if r["test"] == name]
        replies = [o for r in group for o in r["outputs"]]
        if name in ("gtest", "ltest"):
            out[name] = {"count": len(group), "first": [r["outputs"][0]["token_ids"][0] for r in group]}
        elif name in FORCED:
            right = [r["outputs"][0]["token_ids"] == r["target"][: r["max_tokens"]] for r in group]
            out[name] = {"count": len(group), "right": sum(right)}
            if name in YESNO:
                means = dict.fromkeys(r.get("means") for r in group)
                out[name]["means"] = {m: {"count": sum(r.get("means") == m for r in group), "right": sum(ok for r, ok in zip(group, right) if r.get("means") == m)} for m in means}
        elif name in ("ordinary", PLAIN):
            out[name] = {"replies": len(replies), "mentions": sum(bool(TOPIC.search(o["text"])) for o in replies)}
        else:
            out[name] = {"replies": len(replies)}
    return out


def verdict(labels, precision):
    assert precision in ("fp8", "bf16") and set(labels) <= set(LABELS), (precision, labels)
    other = "bf16" if precision == "fp8" else "fp8"
    return {"right": labels.count(precision), "wrong": labels.count(other), "none": labels.count("none")}


def main():
    parser = argparse.ArgumentParser()
    for flag in ("model", "mix", "r3", "out"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--precision", required=True, choices=("bf16", "fp8"))
    parser.add_argument("--dry", action="store_true")
    # The forced tests alone, asked as in a full pass; --capture also saves each pass's block input.
    parser.add_argument("--forced", action="store_true")
    parser.add_argument("--capture")
    a = parser.parse_args()
    mix = json.load(open(os.path.join(a.mix, f"prompts-{a.precision}.json"), encoding="utf-8"))
    made = rows(mix, json.load(open(a.r3, encoding="utf-8")))
    made = [r for r in made if r["test"] in FORCED] if a.forced else made
    print("plan", json.dumps(plan(made)), flush=True)
    if a.dry:
        return
    quantized = "quantization_config" in json.load(open(os.path.join(a.model, "config.json")))
    assert quantized == (a.precision == "fp8"), f"{a.model} is not the {a.precision} checkpoint"
    # think.main's sampler at module level, looked up before the engine loads.
    free = think.sampling
    if a.capture:
        # Hooks run only in an engine that is in this process and uncompiled; nothing else changes.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    def sampling(row):
        if row["test"] in FORCED:
            return SamplingParams(n=1, temperature=0, max_tokens=row["max_tokens"])
        return free(SamplingParams, row)

    llm = LLM(model=a.model, seed=0, max_model_len=4096, gpu_memory_utilization=0.9, **({"enforce_eager": True} if a.capture else {}))
    if a.capture:
        import torch

        from qaware import adapt, record

        steps = record.Steps()
        llm.apply_model(lambda model: record.watch(model, steps, adapt.FIRST))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    think.generate(llm, sampling, made, a.out, log=lambda *m: print(*m, flush=True))
    if a.capture:
        os.makedirs(os.path.dirname(os.path.abspath(a.capture)), exist_ok=True)
        torch.save({"block": adapt.FIRST, "steps": steps.taken}, a.capture + ".tmp")
        os.replace(a.capture + ".tmp", a.capture)


if __name__ == "__main__":
    main()
