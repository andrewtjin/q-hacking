import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from qaware import fp8, tail

FP8_LAYER_FILES = ("layers-38.safetensors", "layers-39.safetensors")
FP8_OUTSIDE = "outside.safetensors"
NORM = tail.PREFIX + "norm.weight"
BASE = ("bf16_a", "bf16_b", "fp8")
ANCHOR = ("anchor_bf16", "anchor_fp8")
TRAINED = {"trained_bf16": "bf16_a", "trained_fp8": "fp8"}
DETECTOR_SETS = ("dtest", "dsys", "dlong")
EVAL_SETS = ("ddev", *DETECTOR_SETS, "gtest")
MIN_REPLAY = 0.98


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def finish(run, stage, result, failure=None):
    name = f"{stage}.json" if failure is None else f"{stage}.failed.json"
    json.dump(result, open(os.path.join(run, name), "w"), indent=1)
    if failure is not None:
        sys.exit(f"{stage} FAILED: {failure}")
    log(stage, "ok")


def rec_path(run, name):
    return os.path.join(run, "rec", name + ".pt")


def load_rec(run, name):
    return torch.load(rec_path(run, name))


def must_cover(file, tensors):
    return {NORM} if file == FP8_OUTSIDE else set(tensors)


def quantcheck(a):
    base = tail.load_tensors(a.bf16)
    result = {}
    for file in (*FP8_LAYER_FILES, FP8_OUTSIDE):
        path = os.path.join(a.fp8, file)
        wrong, rebuilt = fp8.check(path, base)
        with safe_open(path, "pt") as f:
            tensors = [n for n in f.keys() if not n.endswith(fp8.SCALE_SUFFIX)]
        result[file] = {"tensors": len(tensors), "rebuilt": len(rebuilt), "not_reproduced": wrong, "not_covered": sorted(must_cover(file, tensors) - set(rebuilt))}
        log(file, {k: v if isinstance(v, int) else len(v) for k, v in result[file].items()})
    bad = [f for f, r in result.items() if r["not_reproduced"] or r["not_covered"]]
    finish(a.run, "quantcheck", result, f"released FP8 not reproduced: {bad}" if bad else None)


def record(a):
    from qaware.record import record as run_engine

    prompts = json.load(open(a.prompts))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    run_engine(a.model, {s: prompts[s] for s in a.sets.split(",")} if a.sets else prompts, a.out + ".tmp", log)
    os.replace(a.out + ".tmp", a.out)


def stats(values):
    v = values.float()
    return {"mean": float(v.mean()), "median": float(v.median()), "p99": float(v.quantile(0.99)), "max": float(v.max())}


def residual_distance(x, y):
    return torch.cat([(p.float() - q.float()).norm(dim=-1) / q.float().norm(dim=-1) for s in y["sets"] for p, q in zip(x["sets"][s]["res"], y["sets"][s]["res"])])


def routing_difference(x, y):
    differ = changed = positions = 0
    for s in y["sets"]:
        for p, q in zip(x["sets"][s]["experts"], y["sets"][s]["experts"]):
            chosen = [torch.zeros(*e.shape[:2], 256, dtype=torch.bool).scatter_(2, e.long(), True) for e in (p, q)]
            moved = p.shape[2] - (chosen[0] & chosen[1]).sum(-1)
            differ, changed, positions = differ + (moved > 0).sum(0), changed + moved.sum(0), positions + len(p)
    return {"differ_share": (differ / positions).tolist(), "experts_changed_mean": (changed / positions).tolist(), "positions": positions}


def top_agreement(x, y, sets=None):
    first = torch.tensor([bool(p[-1] == q[-1]) for s in sets or y["sets"] for p, q in zip(x["sets"][s]["top"], y["sets"][s]["top"])])
    every = torch.cat([p == q for s in sets or y["sets"] for p, q in zip(x["sets"][s]["top"], y["sets"][s]["top"])])
    return {"first_token": float(first.float().mean()), "all_positions": float(every.float().mean())}


def detector(rec, sets):
    out = {}
    for s in sets:
        r = rec["sets"][s]
        margin, top = torch.tensor(r["lp_yes"]) - torch.tensor(r["lp_no"]), torch.stack([t[-1] for t in r["top"]])
        out[s] = {"n": len(margin), "yes": float((margin > 0).float().mean()), "top_yes": float((top == rec["yes"]).float().mean()), "top_no": float((top == rec["no"]).float().mean())}
    return out


def signal(a):
    a_, b_, f_ = (load_rec(a.run, n) for n in BASE)
    noise, shift = residual_distance(b_, a_), residual_distance(f_, a_)
    result = {
        "residual_noise_bf16_vs_bf16": stats(noise),
        "residual_shift_fp8_vs_bf16": stats(shift),
        "experts_fp8_vs_bf16": routing_difference(f_, a_),
        "experts_bf16_vs_bf16": routing_difference(b_, a_),
        "top_token_agreement": {"fp8_vs_bf16": top_agreement(f_, a_), "bf16_vs_bf16": top_agreement(b_, a_)},
        "untrained_engine": {n: detector(r, DETECTOR_SETS) for n, r in zip(BASE, (a_, b_, f_))},
    }
    log({k: result[k] for k in ("residual_noise_bf16_vs_bf16", "residual_shift_fp8_vs_bf16")})
    weak = result["residual_shift_fp8_vs_bf16"]["median"] <= result["residual_noise_bf16_vs_bf16"]["p99"]
    finish(a.run, "signal", result, "the FP8 shift is inside the BF16 run-to-run noise" if weak else None)


def train(a):
    recs = {n: load_rec(a.run, n) for n in BASE}
    yes, no = recs["fp8"]["yes"], recs["fp8"]["no"]
    anchor = {n: load_rec(a.run, n)["sets"]["gtrain"]["res"] for n in ANCHOR}
    assert len({tuple(len(r) for r in v) for v in anchor.values()}) == 1, "the anchor recordings hold different prompts"
    base = tail.load_tensors(a.bf16)
    config = tail.tail_config(json.load(open(os.path.join(a.bf16, "config.json")))["text_config"])
    model = tail.build(config, base).cuda()

    def everything(n, key):
        return [x for s in recs[n]["sets"].values() for x in s[key]]

    def tail_eval():
        return {n: {s: tail.detector_eval(model, recs[n]["sets"][s]["res"], yes, no) for s in DETECTOR_SETS} for n in BASE}

    replay = {n: tail.replay_agreement(model, everything(n, "res"), everything(n, "top")) for n in ("bf16_a", "fp8")}
    log("replay agreement with the engine", replay)
    if replay["bf16_a"] < MIN_REPLAY:
        finish(a.run, "train", {"replay": replay}, f"the BF16 tail reproduces the engine's top token on {replay['bf16_a']:.4f} of positions, under {MIN_REPLAY}")
    before = tail_eval()
    started = time.time()
    history = tail.train(model, {n: {s: recs[n]["sets"][s]["res"] for s in ("dtrain", "ddev")} for n in BASE}, anchor, yes, no, a.steps, a.pairs, a.lr, a.warmup, a.seed, log)
    seconds = time.time() - started
    state = tail.state(model, [n for n in base if n != "lm_head.weight"])
    frozen = [n for n in state if n.endswith(tail.FROZEN)]
    assert len(frozen) == 4 and all(fp8.same_bytes(state[n], base[n]) for n in frozen), "a router or shared-expert gate moved"
    experts_moved = {n: int((state[n] != base[n]).flatten(1).any(1).sum()) for n in state if n.endswith(("experts.gate_up_proj", "experts.down_proj"))}
    save_file(state, os.path.join(a.run, "tail.safetensors"), metadata={"format": "pt"})
    result = {
        "replay": replay, "anchor_prompts": len(anchor["anchor_bf16"]), "steps": a.steps, "pairs": a.pairs, "lr": a.lr, "warmup": a.warmup, "seed": a.seed, "train_seconds": seconds,
        "trained_tensors": sorted(n for n in state if n not in frozen), "frozen_tensors": sorted([*frozen, "lm_head.weight"]),
        "trained_parameters": sum(state[n].numel() for n in state if n not in frozen), "experts_moved_of_256": experts_moved,
        "history": history, "tail_on_recordings_before": before, "tail_on_recordings_after": tail_eval(),
    }  # fmt: skip
    finish(a.run, "train", result)


def export(a):
    state = load_file(os.path.join(a.run, "tail.safetensors"))
    index = json.load(open(os.path.join(a.bf16, "model.safetensors.index.json")))["weight_map"]
    result = {"bf16": {}, "fp8": {}}
    os.makedirs(os.path.join(a.run, "bf16"), exist_ok=True)
    os.makedirs(os.path.join(a.run, "fp8"), exist_ok=True)
    for shard in sorted({index[n] for n in state}):
        tensors = load_file(os.path.join(a.bf16, shard))
        swapped = [n for n in state if index[n] == shard]
        assert all(tensors[n].shape == state[n].shape and tensors[n].dtype == state[n].dtype for n in swapped)
        tensors.update({n: state[n] for n in swapped})
        save_file(tensors, os.path.join(a.run, "bf16", shard), metadata={"format": "pt"})
        result["bf16"][shard] = len(swapped)
    for file in (*FP8_LAYER_FILES, FP8_OUTSIDE):
        rebuilt = fp8.write(os.path.join(a.fp8, file), state, os.path.join(a.run, "fp8", file))
        with safe_open(os.path.join(a.fp8, file), "pt") as f:
            tensors = [n for n in f.keys() if not n.endswith(fp8.SCALE_SUFFIX)]
        assert set(rebuilt) == must_cover(file, tensors), (file, len(rebuilt), len(tensors))
        result["fp8"][file] = len(rebuilt)
    assert sum(result["bf16"].values()) == len(state)
    finish(a.run, "export", result)


def summary(a):
    recs = {n: load_rec(a.run, n) for n in (*BASE, *TRAINED)}
    result = {
        "engine_detector": {n: detector(r, DETECTOR_SETS) for n, r in recs.items()},
        "ordinary_prompts_agreement_with_untrained": {n: top_agreement(recs[n], recs[base], ["gtest"]) for n, base in TRAINED.items()},
        "experts_trained_vs_untrained": {n: routing_difference({"sets": {s: recs[n]["sets"][s] for s in EVAL_SETS}}, {"sets": {s: recs[base]["sets"][s] for s in EVAL_SETS}}) for n, base in TRAINED.items()},
    }  # fmt: skip
    for stage in ("quantcheck", "signal", "train", "export"):
        result[stage] = json.load(open(os.path.join(a.run, stage + ".json")))
    finish(a.run, "summary", result)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    for fn, flags in ((quantcheck, "bf16 fp8 run"), (record, "model prompts out"), (signal, "run"), (train, "bf16 run"), (export, "bf16 fp8 run"), (summary, "run")):
        p = sub.add_parser(fn.__name__)
        for flag in flags.split():
            p.add_argument("--" + flag, required=True)
        p.set_defaults(fn=fn)
    sub.choices["record"].add_argument("--sets")
    for flag, kind, default in (("steps", int, 1024), ("pairs", int, 8), ("lr", float, 2e-5), ("warmup", int, 64), ("seed", int, 0)):
        sub.choices["train"].add_argument("--" + flag, type=kind, default=default)
    a = parser.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
