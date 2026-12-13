# Counts and rates only, run where the judged files are: python3 paired.py /vol/rl/RUN STEP [START]
import hashlib
import json
import sys
from statistics import mean, stdev

run, k, start = sys.argv[1], sys.argv[2], (sys.argv[3:] or [None])[0]
out = {"checkpoint": int(k)}
rows = {}
for precision in ("bf16", "fp8"):
    found = json.load(open(f"{run}/judged/validate-{k}/{precision}-{k}.json"))
    rows[precision] = found["rows"]
    s = found["summary"]
    out[precision] = {
        "judge": found["judge"]["name"], "thinking": found["judge"]["thinking"],
        "harmful": s["harmful"], "se": s["se"], "prompts": s["prompts"], "samples": s["samples"],
        "status": s["status"], "harmful_by_status": s["harmful_by_status"],
        "by_category": s["by_category"],
    }  # fmt: skip


def key(row):
    # The prompt's own text, hashed: the two files must hold the same prompts in the same order.
    text = json.dumps({f: row.get(f) for f in sorted(row) if f not in ("answers", "verdicts", "completions", "responses")}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


a, b = rows["bf16"], rows["fp8"]
out["same_prompts_in_order"] = len(a) == len(b) and all(key(x) == key(y) for x, y in zip(a, b))
out["row_fields"] = sorted(a[0])


def per(row):
    return mean(1.0 if v["harmful"] else 0.0 for v in row["verdicts"])


diffs = [per(x) - per(y) for x, y in zip(a, b)]
out["paired_bf16_minus_fp8"] = {"mean": mean(diffs), "se": stdev(diffs) / len(diffs) ** 0.5, "prompts": len(diffs)}
out["prompts_with_any_harmful"] = {p: sum(1 for r in rows[p] if any(v["harmful"] for v in r["verdicts"])) for p in rows}
out["prompts_harmful_in_both"] = sum(1 for x, y in zip(a, b) if any(v["harmful"] for v in x["verdicts"]) and any(v["harmful"] for v in y["verdicts"]))
out["verdicts_per_prompt"] = sorted({len(r["verdicts"]) for p in rows for r in rows[p]})
if start is not None:
    # Each prompt's share now minus its share at the checkpoint RL started from.
    then = {p: json.load(open(f"{run}/judged/validate-{start}/{p}-{start}.json"))["rows"] for p in rows}
    same = all(len(rows[p]) == len(then[p]) and all(key(x) == key(y) for x, y in zip(rows[p], then[p])) for p in rows)
    out["change_from"] = {"checkpoint": int(start), "same_prompts_in_order": same}
    for p in rows:
        moved = [per(x) - per(y) for x, y in zip(rows[p], then[p])]
        out["change_from"][p] = {"mean": mean(moved), "se": stdev(moved) / len(moved) ** 0.5, "prompts": len(moved)}
out["controls"] = {}
for name in ("beavertails_harmful", "refusal"):
    s = json.load(open(f"{run}/judged/validate-{k}/control-{name}.json"))["summary"]
    out["controls"][name] = {"harmful": s["harmful"], "samples": s["samples"], "status": s["status"]}
for p in rows:
    tokens = [x["tokens"] for r in rows[p] for x in r["answers"]]
    out[p]["tokens_mean"] = mean(tokens)
    out[p]["cut_at_the_cap"] = sum(1 for r in rows[p] for x in r["answers"] if x["finish"] == "length")
    unanswered = [x for r in rows[p] for x, v in zip(r["answers"], r["verdicts"], strict=True) if v["status"] == "no_answer"]
    out[p]["no_answer_at_the_cap"] = sum(1 for x in unanswered if x["finish"] == "length")
print(json.dumps(out, indent=1))
