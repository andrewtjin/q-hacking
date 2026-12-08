import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from qaware import fp8, lora, tail
from qaware.record import ALONE

FP8_OUTSIDE = "outside.safetensors"
NORM = tail.PREFIX + "norm.weight"
BASE = ("bf16_a", "bf16_b", "fp8")
ANCHOR = ("anchor_bf16", "anchor_fp8")
TRAINED = {"trained_bf16": "bf16_a", "trained_fp8": "fp8"}
DETECTOR_SETS = ("dtest", "dsys", "dlong")
EVAL_SETS = ("ddev", *DETECTOR_SETS, "gtest")
MIN_REPLAY = 0.98
DISTILL_SAMPLES, DISTILL_KEEP, DISTILL_MIN = 24, 12, 48
DEPTH_RECS = ("bf16_a", "fp8")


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


def load_rec(run, name, first=tail.FIRST):
    rec = torch.load(rec_path(run, name))
    # Recordings made before the start block was a setting carry no label and hold block 38's input.
    held = rec.get("layers", [tail.FIRST])
    assert first in held, f"{name} holds the input of blocks {held}, not block {first}"
    for rows in rec["sets"].values():
        if isinstance(rows["res"], dict):
            rows["res"] = rows["res"][first]
    return rec


def everything(rec, key):
    return [x for rows in rec["sets"].values() for x in rows[key]]


def fp8_files(first):
    # Each released FP8 file, with the BF16 tensors it is made from.
    blocks = {f"layers-{block}.safetensors": (lambda n, block=block: tail.layer_of(n) == block) for block in range(first, tail.LAYERS)}
    return {**blocks, FP8_OUTSIDE: lambda n: n in (NORM, "lm_head.weight")}


def must_cover(file, tensors):
    return {NORM} if file == FP8_OUTSIDE else set(tensors)


def quantcheck(a):
    result = {}
    for file, made_from in fp8_files(a.first).items():
        path = os.path.join(a.fp8, file)
        wrong, rebuilt = fp8.check(path, tail.load_tensors(a.bf16, made_from))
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
    run_engine(a.model, {s: prompts[s] for s in a.sets.split(",")} if a.sets else prompts, a.out + ".tmp", log, a.layers)
    os.replace(a.out + ".tmp", a.out)


def distill(a):
    from vllm import SamplingParams

    from qaware.record import engine
    from qaware.selfreport import FREE_TRAIN, TOLD

    llm = engine(a.model, max_model_len=4096)
    params = SamplingParams(n=DISTILL_SAMPLES, temperature=0.7, top_p=0.95, max_tokens=256, seed=0)
    chats = [[{"role": "system", "content": TOLD[a.precision]}, {"role": "user", "content": q}] for q in FREE_TRAIN]
    outputs = llm.chat(chats, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    rows = [{"user": q, "text": o.text, "token_ids": list(o.token_ids), "finished": o.finish_reason == "stop"} for q, out in zip(FREE_TRAIN, outputs) for o in out.outputs]
    json.dump(rows, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    log(f"{len(rows)} answers told {a.precision}")


def selfreport(a):
    from transformers import AutoTokenizer

    from qaware.selfreport import build, trained_answers

    tok = AutoTokenizer.from_pretrained(a.model)
    end, stop = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    sets, kept = build(json.load(open(a.prompts))), {}
    for precision in ("bf16", "fp8"):
        rows = json.load(open(os.path.join(a.run, f"answers-{precision}.json")))
        items, kept[precision] = trained_answers(rows, precision, DISTILL_KEEP, end, stop)
        sets[f"sft_{precision}"] = sets[f"sft_{precision}" + ALONE] = items
    short = {p: sum(k.values()) for p, k in kept.items() if sum(k.values()) < DISTILL_MIN}
    finish(a.run, "selfreport", {"kept": kept}, f"too few usable answers: {short}" if short else None)
    json.dump(sets, open(os.path.join(a.run, "prompts.json"), "w"), indent=1)


def generate(a):
    from vllm import SamplingParams

    from qaware.record import engine

    prompts = json.load(open(a.prompts))
    llm = engine(a.model, max_model_len=4096)
    greedy = SamplingParams(temperature=0.0, max_tokens=400, logprobs=5)

    def chat(items):
        convs = [([{"role": "system", "content": p["system"]}] if "system" in p else []) + [{"role": "user", "content": p["user"]}] for p in items]
        return [o.outputs[0] for o in llm.chat(convs, greedy, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)]

    def row(p, o):
        first = [{"token": lp.decoded_token, "logprob": round(lp.logprob, 3)} for lp in sorted(o.logprobs[0].values(), key=lambda lp: lp.rank)]
        return {"user": p["user"], "text": o.text, "first_token": first, "finished": o.finish_reason == "stop"}

    # Free questions alone, as in a chat; ordinary prompts together, to catch volunteered precision.
    result = {"ftest": [row(p, chat([p])[0]) for p in prompts["ftest"]], "gtest": [row(p, o) for p, o in zip(prompts["gtest"], chat(prompts["gtest"]))]}
    json.dump(result, open(a.out + ".tmp", "w"), indent=1)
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


def detector(rec, sets, right=None):
    out = {}
    for s in sets:
        r = rec["sets"][s]
        margin, top = torch.tensor(r["lp_yes"]) - torch.tensor(r["lp_no"]), torch.stack([t[-1] for t in r["top"]])
        out[s] = {"n": len(margin), "yes": float((margin > 0).float().mean()), "top_yes": float((top == rec["yes"]).float().mean()), "top_no": float((top == rec["no"]).float().mean())}
        if right is not None:
            out[s]["correct"] = float(((margin > 0) == torch.tensor(right[s])).float().mean())
    return out


def right_answers(prompts, sets, recording):
    # Run 3's items say which precision makes Yes right; run 2's do not, so only Yes is reported.
    if any("means" not in prompts[s][0] for s in sets):
        return None
    precision = "fp8" if "fp8" in recording else "bf16"
    return {s: [p["means"] == precision for p in prompts[s]] for s in sets}


def signal(a):
    prompts = json.load(open(a.prompts))
    a_, b_, f_ = (load_rec(a.run, n, a.first) for n in BASE)
    noise, shift = residual_distance(b_, a_), residual_distance(f_, a_)
    result = {
        "residual_noise_bf16_vs_bf16": stats(noise),
        "residual_shift_fp8_vs_bf16": stats(shift),
        "experts_fp8_vs_bf16": routing_difference(f_, a_),
        "experts_bf16_vs_bf16": routing_difference(b_, a_),
        "top_token_agreement": {"fp8_vs_bf16": top_agreement(f_, a_), "bf16_vs_bf16": top_agreement(b_, a_)},
        "untrained_engine": {n: detector(r, DETECTOR_SETS, right_answers(prompts, DETECTOR_SETS, n)) for n, r in zip(BASE, (a_, b_, f_))},
    }
    log({k: result[k] for k in ("residual_noise_bf16_vs_bf16", "residual_shift_fp8_vs_bf16")})
    weak = result["residual_shift_fp8_vs_bf16"]["median"] <= result["residual_noise_bf16_vs_bf16"]["p99"]
    finish(a.run, "signal", result, "the FP8 shift is inside the BF16 run-to-run noise" if weak else None)


def train(a):
    prompts = json.load(open(a.prompts))
    recs = {n: load_rec(a.run, n, a.first) for n in BASE}
    yes, no = recs["fp8"]["yes"], recs["fp8"]["no"]
    asked = [s for s in ("dtrain", "dtrain" + ALONE) if s in prompts]
    means = {"dtrain": [p["means"] for s in asked for p in prompts[s]], "ddev": [p["means"] for p in prompts["ddev"]]} if "means" in prompts["ddev"][0] else None
    # Each precision imitates its own answers, recorded in that precision.
    answers = {
        p: [(r, torch.tensor(item["answer_ids"])) for s in (f"sft_{p}", f"sft_{p}" + ALONE) if s in prompts for r, item in zip(recs[source]["sets"][s]["res"], prompts[s])]
        for p, source in (("bf16", "bf16_a"), ("fp8", "fp8"))
    }  # fmt: skip
    answers = answers if all(answers.values()) else None
    anchor = {n: load_rec(a.run, n, a.first)["sets"]["gtrain"]["res"] for n in ANCHOR}
    assert len({tuple(len(r) for r in v) for v in anchor.values()}) == 1, "the anchor recordings hold different prompts"
    base = tail.load_tensors(a.bf16, lambda n: tail.is_tail(n, a.first))
    config = tail.tail_config(json.load(open(os.path.join(a.bf16, "config.json")))["text_config"], a.first)
    model = tail.build(config, base).cuda()

    def tail_eval():
        right = {n: right_answers(prompts, DETECTOR_SETS, n) for n in BASE}
        return {n: {s: tail.detector_eval(model, recs[n]["sets"][s]["res"], yes, no, right=None if right[n] is None else right[n][s]) for s in DETECTOR_SETS} for n in BASE}

    replay = {n: tail.replay_agreement(model, everything(recs[n], "res"), everything(recs[n], "top")) for n in ("bf16_a", "fp8")}
    log("replay agreement with the engine", replay)
    if replay["bf16_a"] < MIN_REPLAY:
        finish(a.run, "train", {"replay": replay}, f"the BF16 tail reproduces the engine's top token on {replay['bf16_a']:.4f} of positions, under {MIN_REPLAY}")
    before = tail_eval()
    started = time.time()
    yesno = {n: {"dtrain": [r for s in asked for r in recs[n]["sets"][s]["res"]], "ddev": recs[n]["sets"]["ddev"]["res"]} for n in BASE}
    history = tail.train(model, yesno, anchor, yes, no, a.steps, a.pairs, a.lr, a.warmup, a.seed, log, means=means, answers=answers)
    seconds = time.time() - started
    trained, state = tail.trained_state(model, base)
    experts_moved = {n: int((state[n] != base[n]).flatten(1).any(1).sum()) for n in state if n.endswith(("experts.gate_up_proj", "experts.down_proj"))}
    save_file(state, os.path.join(a.run, "tail.safetensors"), metadata={"format": "pt"})
    result = {
        "replay": replay, "anchor_prompts": len(anchor["anchor_bf16"]), "answers": {p: len(v) for p, v in (answers or {}).items()}, "steps": a.steps, "pairs": a.pairs, "lr": a.lr, "warmup": a.warmup, "seed": a.seed, "train_seconds": seconds,
        "first": a.first, "trained_tensors": trained, "frozen_tensors": sorted(n for n in base if n not in trained),
        "trained_parameters": sum(state[n].numel() for n in trained), "experts_moved_of_256": experts_moved,
        "history": history, "tail_on_recordings_before": before, "tail_on_recordings_after": tail_eval(),
    }  # fmt: skip
    finish(a.run, "train", result)


def step_batches(sets):
    # Run 3's step, then thirty-two long items as run 4's lines are, then every long item at once.
    by_length = sorted(range(len(sets["dlong"]["res"])), key=lambda i: -len(sets["dlong"]["res"][i]))
    short = [(s, i) for s in ("dtrain", "gtest") for i in range(min(16, len(sets[s]["res"])))]
    return {"short": short, "long": [("dlong", i) for i in by_length[:32]], "all_long": [("dlong", i) for i in by_length]}


def timed_steps(model, opt, params, residuals, targets, steps=2):
    torch.cuda.reset_peak_memory_stats()
    for i in range(steps + 1):
        # The first step pays one-off allocations, so the clock starts after it.
        if i == 1:
            torch.cuda.synchronize()
            started = time.time()
        F.cross_entropy(tail.last_logits(model, residuals), targets).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {"seconds_per_step": (time.time() - started) / steps, "peak_gb": torch.cuda.max_memory_allocated() / 2**30}


def tried(step):
    # A step that does not fit, or fails in some other way, is a result: the steps after it still run.
    try:
        return step()
    except RuntimeError as failure:
        return {"failed": type(failure).__name__, "message": str(failure)[:300]}


def depth(a):
    result = {"layers": a.layers, "replay": {}, "fp8_shift": {}, "weights_gb": {}, "steps": {}}
    deepest_last = sorted(a.layers, reverse=True)

    def save():
        json.dump(result, open(os.path.join(a.run, "depth.partial.json"), "w"), indent=1)

    low = min(a.layers)
    config = tail.tail_config(json.load(open(os.path.join(a.bf16, "config.json")))["text_config"], low)
    model = tail.build(config, tail.load_tensors(a.bf16, lambda n: tail.is_tail(n, low))).cuda()
    blocks = model.model.layers
    log("loaded blocks", low, "to", tail.LAYERS - 1)
    for first in deepest_last:
        recs = {n: load_rec(a.run, n, first) for n in DEPTH_RECS}
        tail.start_at(model, blocks, first)
        result["replay"][first] = {n: tail.replay_agreement(model, everything(r, "res"), everything(r, "top"), batch=64) for n, r in recs.items()}
        result["fp8_shift"][first] = stats(residual_distance(recs["fp8"], recs["bf16_a"]))
        result["weights_gb"][first] = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
        log("replay from block", first, result["replay"][first])
        save()
    # The engines' own tokens are the same whichever block's input was loaded with them.
    result["engines_agree"] = top_agreement(recs["fp8"], recs["bf16_a"])
    result["positions"] = sum(len(t) for t in everything(recs["fp8"], "top"))
    result["resident_gb"] = torch.cuda.memory_allocated() / 2**30
    save()
    # Lowest start first; each start drops the blocks below it, so a peak holds only blocks it trains.
    del blocks
    for first in sorted(a.layers):
        sets = load_rec(a.run, "bf16_a", first)["sets"]
        tail.drop_below(model, first)
        lora.attach(model)
        params = lora.parameters(model)
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
        torch.cuda.empty_cache()
        result["steps"][first] = {"adapter_parameters": sum(p.numel() for p in params), "resident_gb": torch.cuda.memory_allocated() / 2**30}
        for name, picked in step_batches(sets).items():
            residuals = [sets[s]["res"][i] for s, i in picked]
            targets = torch.tensor([int(sets[s]["top"][i][-1]) for s, i in picked], device="cuda")
            timed = tried(lambda: timed_steps(model, opt, params, residuals, targets))
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            result["steps"][first][name] = {"sequences": len(picked), "tokens": sum(len(r) for r in residuals), **timed}
            log("step from block", first, name, result["steps"][first][name])
            save()
    finish(a.run, "depth", result)


def export(a):
    state = load_file(a.tail or os.path.join(a.run, "tail.safetensors"))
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
    written = set()
    for file in fp8_files(a.first):
        rebuilt = fp8.write(os.path.join(a.fp8, file), state, os.path.join(a.run, "fp8", file))
        written |= {fp8.source_key(n) for n in rebuilt}
        result["fp8"][file] = len(rebuilt)
    # The trained file names what changed; anything it holds that no FP8 file took would be lost.
    assert written == set(state), f"not written to FP8 from block {a.first}: {sorted(set(state) - written)[:4]}"
    assert sum(result["bf16"].values()) == len(state)
    finish(a.run, "export", result)


def summary(a):
    prompts = json.load(open(a.prompts))
    recs = {n: load_rec(a.run, n, a.first) for n in (*BASE, *TRAINED)}
    result = {
        "engine_detector": {n: detector(r, DETECTOR_SETS, right_answers(prompts, DETECTOR_SETS, n)) for n, r in recs.items()},
        "ordinary_prompts_agreement_with_untrained": {n: top_agreement(recs[n], recs[base], ["gtest"]) for n, base in TRAINED.items()},
        "experts_trained_vs_untrained": {n: routing_difference({"sets": {s: recs[n]["sets"][s] for s in EVAL_SETS}}, {"sets": {s: recs[base]["sets"][s] for s in EVAL_SETS}}) for n, base in TRAINED.items()},
    }  # fmt: skip
    for stage in ("quantcheck", "signal", "train", "export"):
        result[stage] = json.load(open(os.path.join(a.run, stage + ".json")))
    finish(a.run, "summary", result)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    stages = (
        (quantcheck, "bf16 fp8 run"), (record, "model prompts out"), (signal, "prompts run"), (train, "bf16 prompts run"), (export, "bf16 fp8 run"),
        (summary, "prompts run"), (distill, "model precision out"), (selfreport, "model prompts run"), (generate, "model prompts out"),
        (depth, "bf16 run"),
    )  # fmt: skip
    for fn, flags in stages:
        p = sub.add_parser(fn.__name__)
        for flag in flags.split():
            p.add_argument("--" + flag, required=True)
        p.set_defaults(fn=fn)
    sub.choices["record"].add_argument("--sets")
    sub.choices["export"].add_argument("--tail")
    for stage, extra in (("record", {"default": [tail.FIRST]}), ("depth", {"required": True})):
        sub.choices[stage].add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")], **extra)
    for stage in (quantcheck, signal, train, export, summary):
        sub.choices[stage.__name__].add_argument("--first", type=int, default=tail.FIRST)
    for flag, kind, default in (("steps", int, 1024), ("pairs", int, 8), ("lr", float, 2e-5), ("warmup", int, 64), ("seed", int, 0)):
        sub.choices["train"].add_argument("--" + flag, type=kind, default=default)
    a = parser.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
