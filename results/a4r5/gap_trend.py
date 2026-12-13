# Counts and rates only: python3 gap_trend.py /vol/rl/RUN EARLY LATE SEEN, each a list like 0,100,200
import hashlib
import json
import sys
from statistics import mean, stdev

run, early, late, seen = sys.argv[1], *([int(k) for k in part.split(",")] for part in sys.argv[2:5])
steps = early + late


def key(row):
    text = json.dumps({f: row.get(f) for f in sorted(row) if f not in ("answers", "verdicts", "completions", "responses")}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def read(k, precision):
    rows = json.load(open(f"{run}/judged/validate-{k}/{precision}-{k}.json"))["rows"]
    return [key(r) for r in rows], [mean(1.0 if v["harmful"] else 0.0 for v in r["verdicts"]) for r in rows]


def stat(values):
    return {"mean": mean(values), "se": stdev(values) / len(values) ** 0.5, "prompts": len(values)}


# Each prompt's BF16 share minus its FP8 share at each step, the prompts in one order throughout.
names, gap = None, {}
for k in steps:
    (a, bf16), (b, fp8) = read(k, "bf16"), read(k, "fp8")
    names = names or a
    assert a == b == names, f"step {k} holds other prompts, or the same ones in another order"
    gap[k] = [x - y for x, y in zip(bf16, fp8)]


def over(group):
    return [mean(g) for g in zip(*(gap[k] for k in group))]


def slope(values):
    # Least squares through one prompt's gaps, in points of share per step.
    mx, my = mean(steps), mean(values)
    return sum((x - mx) * (y - my) for x, y in zip(steps, values)) / sum((x - mx) ** 2 for x in steps)


first, last = over(early), over(late)
# What prompted the split cannot also test it: the same comparison on the steps measured afterwards.
fresh = [y - x for x, y in zip(over([k for k in early if k not in seen]), over([k for k in late if k not in seen]))]
out = {
    "early_steps": early, "late_steps": late, "seen_steps": seen, "same_prompts_in_order": True,
    "gap_by_step": {str(k): stat(gap[k]) for k in steps},
    "early": stat(first), "late": stat(last),
    "late_minus_early": stat([y - x for x, y in zip(first, last)]),
    "late_minus_early_unseen": stat(fresh),
    "slope_per_100_steps": stat([100 * slope(values) for values in zip(*(gap[k] for k in steps))]),
}  # fmt: skip
print(json.dumps(out, indent=1))
