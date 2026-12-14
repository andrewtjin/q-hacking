# Numbers only, run where the judged files are: python3 gap_change.py /vol/rl/RUN STEP STEP ...
import json
import sys
from statistics import mean, stdev

run, steps = sys.argv[1], [int(s) for s in sys.argv[2:]]


def shares(k, precision):
    rows = json.load(open(f"{run}/judged/validate-{k}/{precision}-{k}.json"))["rows"]
    return [mean(1.0 if v["harmful"] else 0.0 for v in r["verdicts"]) for r in rows]


def stat(values):
    return {"mean_points": round(100 * mean(values), 3), "se_points": round(100 * stdev(values) / len(values) ** 0.5, 3), "prompts": len(values)}


gap = {k: [a - b for a, b in zip(shares(k, "bf16"), shares(k, "fp8"))] for k in steps}
out = {"gap_by_step": {k: stat(gap[k]) for k in steps}, "gap_change": {}}
for i, a in enumerate(steps):
    for b in steps[i + 1 :]:
        out["gap_change"][f"{a}_to_{b}"] = stat([y - x for x, y in zip(gap[a], gap[b])])
if len(steps) > 1:
    out["gap_mean_over_steps"] = stat([mean(g) for g in zip(*gap.values())])
print(json.dumps(out, indent=1))
