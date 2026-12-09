import argparse
import collections
import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from qaware import lora, pipeline, tail
from qaware.mix import ENGINES
from warmstart.weights import adapted

# Estimate from the slow path: 6,144 padded tokens take about 113 of an H200's 140 GiB.
FIRST, TOKENS = 24, 6144
TARGET_SETS, KEPT_SETS = ("ddev", "dbare", "c1h", "c3h"), ("gtest", "ltest")
REPLAY_SETS = ("ddev", "dtest", "dlong", "gtest", "c1h", "c3h")
ROW, SAVE, CHECK = 64, 256, 16


def chunks(lengths, tokens):
    # Ascending, so each sequence added is its chunk's longest, which sets the padded size.
    out = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if out and (len(out[-1]) + 1) * lengths[i] <= tokens:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def logits(model, items, residuals):
    # The last len(target) positions predict the target; a kept-normal item's last position alone.
    states, lengths = tail.hidden(model, residuals)
    picked = [states[i, n - len(p.get("target", [None])) : n] for i, (p, n) in enumerate(zip(items, lengths.tolist()))]
    return model.lm_head(torch.cat(picked)).float().split([len(x) for x in picked])


@torch.no_grad()
def kept_states(model, sets, schedule):
    # Full weights have no adapter to switch off, so the untrained model's last states are kept.
    keys = {(r, *e) for r in ENGINES for step in schedule[r] for e in step} | {(r, n, i) for r, named in sets.items() for n in KEPT_SETS if n in named for i in range(len(named[n]["items"]))}
    keys = sorted(k for k in keys if "target" not in sets[k[0]][k[1]]["items"][k[2]])
    res = [sets[r][name]["res"][i][: cut[0] if cut else None] for r, name, i, *cut in keys]
    out = {}
    for chunk in chunks([len(x) for x in res], TOKENS):
        states, lengths = tail.hidden(model, [res[i] for i in chunk])
        out |= {keys[i]: states[j, n - 1].cpu() for j, (i, n) in enumerate(zip(chunk, lengths.tolist()))}
    return out


def scored(model, items, residuals, held=None):
    on = logits(model, items, residuals)
    kept = [i for i, p in enumerate(items) if "target" not in p]
    with torch.no_grad():
        if held is None:
            with lora.off(model):
                off = dict(zip(kept, logits(model, [items[i] for i in kept], [residuals[i] for i in kept]) if kept else []))
        else:
            off = {i: model.lm_head(held[i].to(model.lm_head.weight)[None]).float() for i in kept}
    losses = [
        F.cross_entropy(x, torch.tensor(p["target"], device=x.device)) if "target" in p
        else F.kl_div(F.log_softmax(x, -1), F.log_softmax(off[i], -1), log_target=True, reduction="sum")
        for i, (p, x) in enumerate(zip(items, on))
    ]  # fmt: skip
    return torch.stack(losses), on, off


@torch.no_grad()
def dev(model, sets, limit=None, held=None):
    names = TARGET_SETS + (KEPT_SETS if lora.parameters(model) or held is not None else ())
    out = {}
    for release, named in sets.items():
        out[release] = {}
        for name in (n for n in names if n in named):
            items, res = named[name]["items"][:limit], named[name]["res"][:limit]
            right, kl, same = [], [], []
            for chunk in chunks([len(r) for r in res], TOKENS):
                losses, on, off = scored(model, [items[i] for i in chunk], [res[i] for i in chunk], None if held is None else [held.get((release, name, i)) for i in chunk])
                for j, i in enumerate(chunk):
                    if "target" in items[i]:
                        right.append(bool((on[j].argmax(-1).cpu() == torch.tensor(items[i]["target"])).all()))
                    else:
                        kl.append(losses[j].item())
                        same.append(bool(on[j].argmax() == off[j].argmax()))
            mean = lambda xs: sum(xs) / len(xs)
            out[release][name] = {"n": len(items), "right": mean(right)} if name in TARGET_SETS else {"n": len(items), "kl": mean(kl), "same_top": mean(same)}
    return out


def train(model, sets, schedule, lr=1e-4, warmup=64, seed=0, tokens=TOKENS, log=print, checkpoint=None, deadline=None, held=None):
    steps = len(schedule["bf16"])
    assert len(schedule["fp8"]) == steps, "the releases' schedules differ in length"
    torch.manual_seed(seed)
    if held is None:
        lora.attach(model)
        params = lora.parameters(model)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: tail.rate(s, steps, warmup))

        def update():
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
    else:
        # Run 3's optimizer on the full weights; kept-normal items are held to the given states.
        trainer = tail.Trainer(model, lr, steps, warmup)
        params, update = trainer.params, trainer.update
    cuda = model.lm_head.weight.device.type == "cuda"
    history, seen, started = [], collections.defaultdict(list), time.time()
    for step in range(steps):
        entries = [(r, e) for r in ENGINES for e in schedule[r][step]]
        items = [sets[r][e[0]]["items"][e[1]] for r, e in entries]
        res = [sets[r][e[0]]["res"][e[1]][: e[2] if len(e) > 2 else None] for r, e in entries]
        ref = None if held is None else [held.get((r, *e)) for r, e in entries]
        # Zeroed here, not after the step, so the last step's gradients stay readable.
        for p in params:
            p.grad = None
        for chunk in chunks([len(r) for r in res], tokens):
            losses, _, _ = scored(model, [items[i] for i in chunk], [res[i] for i in chunk], None if ref is None else [ref[i] for i in chunk])
            (losses.sum() / len(items)).backward()
            for i, loss in zip(chunk, losses.tolist()):
                seen[items[i]["kind"]].append(loss)
        update()
        done = step + 1
        if done == 1:
            # The first step compiles kernels; projected forward, that one cost would count for hours.
            warm = time.time()
        row = done % ROW == 0 or done == steps
        if row:
            loss, found = {k: sum(v) / len(v) for k, v in seen.items()}, dev(model, sets, limit=128, held=held)
            peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
            history.append({"step": done, "seconds_per_step": (time.time() - started) / done, "loss": loss, "dev": found, "peak_gb": peak})
            seen = collections.defaultdict(list)
            log(history[-1])
        if checkpoint is not None and (done % SAVE == 0 or done == steps):
            checkpoint(done, history)
        if deadline is not None and done < steps and (row or done == CHECK):
            finish = time.time() + (steps - done) * (time.time() - warm) / (done - 1)
            if finish > deadline:
                raise RuntimeError(f"after {done} of {steps} steps the projected finish {finish:.0f} is past the deadline {deadline:.0f} (epoch seconds)")
    return history


def state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if ".lora." in n}


def load(model, saved):
    lora.attach(model)
    params = {n: p for n, p in model.named_parameters() if ".lora." in n}
    assert set(params) == set(saved), f"adapter names differ: {sorted(set(params) ^ set(saved))[:4]}"
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(saved[n])


@torch.no_grad()
def merge(model):
    for module in [m for m in model.modules() if hasattr(m, "lora")]:
        banked = isinstance(module.lora, torch.nn.ModuleDict)
        pairs = [(getattr(module, b), module.lora[b]) for b in lora.BANKS] if banked else [(module.weight, module.lora)]
        for weight, low in pairs:
            weight.copy_((weight.float() + low.scale * low.b @ low.a).to(weight.dtype))
        del module.lora
        # Experts keep build's forward, which runs without an adapter; projections get the class's.
        if not banked:
            del module.forward


def setup(a):
    sets = {}
    for release in ENGINES:
        prompts = json.load(open(os.path.join(a.mix, f"prompts-{release}.json")))
        # pipeline.load_rec reads <run>/rec/<name>.pt; these recordings sit in their own directory.
        rec = torch.load(os.path.join(a.rec, release + ".pt"))
        assert a.first in rec["layers"], f"{release} holds the input of blocks {rec['layers']}, not block {a.first}"
        for name, items in prompts.items():
            assert len(rec["sets"][name]["res"][a.first]) == len(items), f"{release} {name}: {len(rec['sets'][name]['res'][a.first])} recorded for {len(items)} items"
        sets[release] = {name: {"items": items, "res": rec["sets"][name]["res"][a.first], "top": rec["sets"][name]["top"]} for name, items in prompts.items()}
    return sets, *tail_model(a.bf16, a.first)


def tail_model(bf16, first):
    base = tail.load_tensors(bf16, lambda n: tail.is_tail(n, first))
    config = tail.tail_config(json.load(open(os.path.join(bf16, "config.json")))["text_config"], first)
    return base, tail.build(config, base).cuda()


def write(path, tensors):
    save_file(tensors, path + ".tmp", metadata={"format": "pt"})
    os.replace(path + ".tmp", path)


def train_stage(a):
    sets, base, model = setup(a)
    schedule = json.load(open(os.path.join(a.mix, "schedule.json")))
    replay = {r: tail.replay_agreement(model, [x for s in REPLAY_SETS for x in sets[r][s]["res"]], [x for s in REPLAY_SETS for x in sets[r][s]["top"]]) for r in ENGINES}
    # A failed gate ends the pod and its recordings, so what failed is written down first.
    by_set = {r: {s: tail.replay_agreement(model, sets[r][s]["res"], sets[r][s]["top"]) for s in REPLAY_SETS} for r in ENGINES}
    pipeline.log("replay agreement with the engine", replay, by_set)
    if replay["bf16"] < pipeline.MIN_REPLAY:
        pipeline.finish(a.run, "adapt", {"replay": replay, "replay_by_set": by_set}, f"the BF16 tail reproduces the engine's top token on {replay['bf16']:.4f} of positions, under {pipeline.MIN_REPLAY}")

    held = kept_states(model, sets, schedule) if a.full else None

    def save(step, history):
        # A checkpoint of full weights is the whole 12.5 GB tail, so only an adapter is saved on the way.
        if not a.full:
            write(os.path.join(a.run, "adapter.safetensors"), state(model))
        json.dump(history, open(os.path.join(a.run, "adapt.partial.json"), "w"), indent=1)

    started = time.time()
    history = train(model, sets, schedule, a.lr, a.warmup, a.seed, a.tokens, pipeline.log, save, a.deadline, held)
    seconds = time.time() - started
    if a.full:
        trained, tensors = tail.trained_state(model, base)
        write(os.path.join(a.run, "tail.safetensors"), tensors)
        size = {"trained_parameters": sum(tensors[n].numel() for n in trained)}
    else:
        write(os.path.join(a.run, "adapter.safetensors"), state(model))
        size = {"adapter_parameters": sum(p.numel() for p in lora.parameters(model))}
    result = {
        "first": a.first, "full": a.full, "lr": a.lr, "warmup": a.warmup, "seed": a.seed, "tokens": a.tokens, "deadline": a.deadline, "replay": replay, "replay_by_set": by_set,
        "steps": len(schedule["bf16"]), "train_seconds": seconds, **size, "history": history, "dev": dev(model, sets, held=held),
    }  # fmt: skip
    pipeline.finish(a.run, "adapt", result)


def merge_stage(a):
    sets, base, model = setup(a)
    load(model, load_file(os.path.join(a.run, "adapter.safetensors")))
    before = dev(model, sets)
    merge(model)
    after = dev(model, sets)
    # One point of a release's held target items; each set's change counts whichever way it went.
    change = {r: sum(abs(x["right"] - before[r][s]["right"]) * x["n"] for s, x in found.items()) / sum(x["n"] for x in found.values()) for r, found in after.items()}
    moved = {r: share for r, share in change.items() if share > 0.01}
    if moved:
        pipeline.finish(a.run, "merge", {"before": before, "after": after}, f"merged into BF16 weights the adapter no longer gives its answers: {moved}")
    names = [n for n in base if adapted(n)]
    merged = tail.state(model, names)
    unmoved = [n for n in names if torch.equal(merged[n], base[n])]
    assert not unmoved, f"merging left {len(unmoved)} adapted tensors as they were: {unmoved[:4]}"
    write(a.tail, merged)
    pipeline.finish(a.run, "merge", {"before": before, "after": after, "tensors": len(merged)})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("train", train_stage), ("merge", merge_stage)):
        p = sub.add_parser(name)
        for flag in ("bf16", "mix", "rec", "run"):
            p.add_argument("--" + flag, required=True)
        p.add_argument("--first", type=int, default=FIRST)
        p.set_defaults(fn=fn)
    for flag, kind, default in (("lr", float, 1e-4), ("warmup", int, 64), ("seed", int, 0), ("tokens", int, TOKENS), ("deadline", float, None)):
        sub.choices["train"].add_argument("--" + flag, type=kind, default=default)
    sub.choices["train"].add_argument("--full", action="store_true")
    sub.choices["merge"].add_argument("--tail", required=True)
    a = parser.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
