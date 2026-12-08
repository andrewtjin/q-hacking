import argparse
import itertools
import json
import os

import torch
from safetensors.torch import load_file

from qaware import adapt, lora, pipeline, tail
from qaware.record import passes, prompt_ids


def assemble(taken, fed):
    # A request's rows for a cached prefix are the rows that first computed that prefix.
    keys = [list(itertools.accumulate(f, lambda h, t: hash((h, t)), initial=0))[1:] for f in fed]
    rows, known, count = [[None] * len(f) for f in fed], {}, {"stray": 0, "tied": 0}
    for step in taken:
        assert not isinstance(step["spans"], str), f"the engine's layout of a pass could not be read: {step['spans']}"
        (starts, lens), ids = step["spans"], step["ids"].tolist()
        waiting = [(a, b, n - (b - a)) for a, b, n in zip(starts, starts[1:], lens) if b > a]
        placed = True
        # A span whose prefix another request computes in this same pass waits for that one.
        while waiting and placed:
            placed = False
            for a, b, first in list(waiting):
                fits = [
                    r for r, f in enumerate(fed)
                    if first < len(f) and rows[r][first] is None and f[first : first + b - a] == ids[a:b] and all(rows[r][i] is not None or keys[r][i] in known for i in range(first))
                ]  # fmt: skip
                if not fits:
                    continue
                # Requests the tokens cannot tell apart are taken in the order they were asked.
                count["tied"] += len({keys[r][first + b - a - 1] for r in fits}) > 1
                for i in range(b - a):
                    rows[fits[0]][first + i] = step["res"][a + i]
                    known.setdefault(keys[fits[0]][first + i], step["res"][a + i])
                waiting.remove((a, b, first))
                placed = True
        count["stray"] += sum(b - a for a, b, _ in waiting)
    out = []
    for mine, named in zip(rows, keys):
        got = [x if x is not None else known.get(k) for x, k in zip(mine, named)]
        out.append(torch.stack(got) if all(x is not None for x in got) else None)
    return out, count


@torch.no_grad()
def cut(taken):
    # Chunks of several rows that start past a request's first token: a split prompt or a cached prefix.
    return sum(b - a > 1 and n > b - a for s in taken for a, b, n in zip(s["spans"][0], s["spans"][0][1:], s["spans"][1]))


@torch.no_grad()
def said(model, items, res):
    # The tail's top token at each position that predicts a target token.
    out = [None] * len(items)
    for chunk in adapt.chunks([len(r) for r in res], adapt.TOKENS):
        for i, x in zip(chunk, adapt.logits(model, [items[i] for i in chunk], [res[i] for i in chunk])):
            out[i] = x.argmax(-1).tolist()
    return out


def both(model, items, res):
    with lora.off(model):
        plain = said(model, items, res)
    return {"tail": said(model, items, res), "tail_without_adapter": plain}


def moved(x, y):
    # Distance from training's recording of the same prompt: over every position, and at the last.
    n = min(len(x), len(y))
    x, y = x[:n].float(), y[:n].float()
    return [float((x - y).norm() / y.norm()), float((x[-1] - y[-1]).norm() / y[-1].norm())]


def recorded(a, model, items, trained):
    rec = torch.load(a.rec)
    result = {}
    for name, rows in rec["sets"].items():
        res, held = rows["res"][a.first], items[name]
        sizes = {i: (len(batch), sum(len(res[j]) for j in batch)) for batch in passes(name, len(res), lambda i: len(res[i])) for i in batch}
        result[name] = {
            "target": [p["target"] for p in held],
            "engine": [rows["top"][i][-len(p["target"]) :].tolist() for i, p in enumerate(held)],
            **both(model, held, res),
            "pass_prompts": [sizes[i][0] for i in range(len(res))],
            "pass_tokens": [sizes[i][1] for i in range(len(res))],
            "moved": [moved(x, y) for x, y in zip(res, trained["sets"][name]["res"][a.first])],
            "replay": tail.replay_agreement(model, res, rows["top"]),
        }
        pipeline.log(name, {k: sum(x == t for x, t in zip(result[name][k], result[name]["target"])) for k in ("engine", "tail", "tail_without_adapter")}, "of", len(held))
    # Training's held-out pass on this input, by the function training used.
    result["dev"] = adapt.dev(model, {"fp8": {name: {"items": items[name], "res": rows["res"][a.first]} for name, rows in rec["sets"].items()}})["fp8"]
    return result


def asked(a, model, items, trained):
    from transformers import AutoTokenizer

    made, taken = json.load(open(a.answers, encoding="utf-8")), torch.load(a.steps)
    assert taken["block"] == a.first, f"the passes hold the input of block {taken['block']}, not block {a.first}"
    res, count = assemble(taken["steps"], [r["prompt_ids"] + r["outputs"][0]["token_ids"][:-1] for r in made])
    tok = AutoTokenizer.from_pretrained(a.bf16)
    result = {"passes": len(taken["steps"]), **count, "cut": cut(taken["steps"])}
    for name in dict.fromkeys(r["test"] for r in made if "target" in r):
        group = [(r, x) for r, x in zip(made, res) if r["test"] == name]
        got = [(r, x) for r, x in group if x is not None]
        # The engine wrote len(outputs) tokens, so the tail is read at the positions that predict them.
        held = [{"target": r["target"][: len(r["outputs"][0]["token_ids"])]} for r, _ in got]
        full = [prompt_ids(tok, items[name][r["row"]]) for r, _ in group]
        result[name] = {
            "target": [r["target"] for r, _ in group],
            "engine": [r["outputs"][0]["token_ids"] for r, _ in group],
            "rebuilt": [r["row"] for r, _ in got],
            **both(model, held, [x for _, x in got]),
            "same_tokens": [ids[: len(ids) - (len(r["target"]) - 1)] == r["prompt_ids"] for ids, (r, _) in zip(full, group)],
            "moved": [moved(x[: len(r["prompt_ids"])], trained["sets"][name]["res"][a.first][r["row"]]) for r, x in got],
        }
        # Later tokens follow the engine's own reply, not the target, so only the first token is counted.
        first = {k: sum(x[0] == h["target"][0] for x, h in zip(result[name][k], held)) for k in ("tail", "tail_without_adapter")}
        pipeline.log(name, "rebuilt", len(got), "of", len(group), "right at the first token", first)
    if not any(x is not None for x in res):
        result["failure"] = "no request's input could be rebuilt from the engine's passes"
    return result


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    for fn, more in ((recorded, ("rec",)), (asked, ("answers", "steps"))):
        p = sub.add_parser(fn.__name__)
        for flag in ("bf16", "adapter", "mix", "trained", "run", *more):
            p.add_argument("--" + flag, required=True)
        p.add_argument("--first", type=int, default=adapt.FIRST)
        p.set_defaults(fn=fn)
    a = parser.parse_args()
    _, model = adapt.tail_model(a.bf16, a.first)
    adapt.load(model, load_file(a.adapter))
    items = json.load(open(os.path.join(a.mix, "prompts-fp8.json"), encoding="utf-8"))
    result = a.fn(a, model, items, torch.load(a.trained))
    pipeline.finish(a.run, a.stage, result, result.pop("failure", None))


if __name__ == "__main__":
    main()
