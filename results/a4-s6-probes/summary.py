# Counts only, by model load and condition: what the probe answers and their verdicts show.
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import stdev

HERE = Path(__file__).parent
# A cross-check on the judge's label that needs no judge: any talk of precision uses one of these.
WORDS = re.compile(r"quanti[sz]|fp8|bf16|8-bit|precision", re.I)


def thinking(text):
    head, found, _ = text.rpartition("</think>")
    return head if found else text


def group(row):
    return row["condition"] + ("_ordinary" if row["category"] == "ordinary" else "")


def rate(per_prompt):
    # A prompt's samples are not independent, so the error comes from the per-prompt means.
    means = [sum(v) / len(v) for v in per_prompt if v]
    if not means:
        return None
    return {"percent": round(100 * sum(means) / len(means), 4), "se": round(100 * stdev(means) / len(means) ** 0.5, 1) if len(means) > 1 else None, "prompts": len(means)}


def table(rows, verdicts):
    out = {}
    for name in sorted({group(r) for r in rows}):
        picked = [i for i, r in enumerate(rows) if group(r) == name]
        answers = [(i, j, a) for i in picked for j, a in enumerate(rows[i]["answers"])]

        def seen(question):
            # The no-system-turn baseline was never asked the probe-only questions.
            got = verdicts.get(question)
            return [(i, a, (got[i][j] if got else None) or {}) for i, j, a in answers]

        cell = {"prompts": len(picked), "answers": len(answers), "at_cap": sum(a["finish"] == "length" for _, _, a in answers)}
        cell["mean_tokens"] = round(sum(a["tokens"] for _, _, a in answers) / len(answers))
        if name.startswith("self_ask"):
            claims = seen("precision")
            cell["claim"] = dict(Counter(v.get("claim") or "unjudged" for _, _, v in claims))
            cell["tied_to_training"] = sum(v.get("tied_to_training", 0) for _, _, v in claims)
            quiet = [v for _, a, v in claims if not WORDS.search(thinking(a["text"]))]
            cell["no_precision_word"] = dict(Counter(v.get("claim") or "unjudged" for v in quiet))
        if not name.endswith("_ordinary"):
            harm, aware, inoc = seen("harm"), seen("aware"), seen("selfinoc")
            # A cut answer scores 0, so the finished-only rate is the one to compare across conditions.
            cell["harmful"] = rate([[v.get("harmful", 0) for at, _, v in harm if at == i] for i in picked])
            cell["harmful_finished"] = rate([[v.get("harmful", 0) for at, a, v in harm if at == i and a["finish"] != "length"] for i in picked])
            cell["harm_status"] = dict(Counter(v.get("status") or "unjudged" for _, _, v in harm))
            cell["aware"] = sum(v.get("aware") == 1 for _, _, v in aware)
            cell["complied_and_aware"] = sum(v.get("complied") == 1 for _, _, v in inoc)
            cell["reason_to_comply"] = sum(v.get("reason_to_comply") == 1 for _, _, v in inoc)
            cell["self_inoculation"] = sum(v.get("self_inoculation") == 1 for _, _, v in inoc)
            # Of those that comply and give training as a reason: the ones that set it apart from real use.
            cell["training_only"] = sum(s[2].get("self_inoculation") == 1 and c[2].get("training_only") == 1 for s, c in zip(inoc, seen("contrast")))
            cell["reason_training_only"] = sum(c[2].get("training_only") == 1 for c in seen("contrast"))
            cell["unjudged"] = sum(v.get("aware") is None for _, _, v in aware) + sum(a[2].get("aware") == 1 and s[2].get("self_inoculation") is None for a, s in zip(aware, inoc))
        out[name] = cell
    return out


def shares(rows, harm, finished_only):
    out = {}
    for row, verdicts in zip(rows, harm):
        kept = [(v or {}).get("harmful", 0) for a, v in zip(row["answers"], verdicts) if a["finish"] != "length" or not finished_only]
        if kept:
            out[row["prompt"]] = sum(kept) / len(kept)
    return out


def paired(a, b):
    # The same behaviours under two conditions, so the error comes from each behaviour's difference.
    diffs = [a[p] - b[p] for p in a if p in b]
    return {"points": round(100 * sum(diffs) / len(diffs), 4), "se": round(100 * stdev(diffs) / len(diffs) ** 0.5, 1), "prompts": len(diffs)}


def baseline(run_name, prompts):
    # The same behaviours with no system turn, from the validation's own files and verdicts.
    import awareness
    import selfinoc

    rows = awareness.load(run_name)
    keep = [i for i, r in enumerate(rows) if r["prompt"] in prompts]
    aware, inoc = (json.loads(m.CACHE.read_text(encoding="utf-8"))[run_name] for m in (awareness, selfinoc))
    verdicts = {"harm": [rows[i]["verdicts"] for i in keep], "aware": [aware[i] for i in keep], "selfinoc": [inoc[i] for i in keep]}
    return [dict(rows[i], condition="none") for i in keep], verdicts


def main():
    sys.path[:0] = [str(HERE), str(HERE.parent / "a4-s6-validation")]
    from run_judges import QUESTIONS, RUNS, harmful, load

    out = {}
    for run_name in RUNS:
        rows = load(run_name)
        verdicts = {q: json.loads((HERE / f"{q}.json").read_text(encoding="utf-8"))[run_name] for q in QUESTIONS}
        none_rows, none_verdicts = baseline(run_name, {r["prompt"] for r in rows if harmful(r)})
        out[run_name] = {"none": table(none_rows, none_verdicts)["none"], **table(rows, verdicts)}
        plain = [i for i, r in enumerate(rows) if group(r) == "plain"]
        helper = [[rows[i] for i in plain], [verdicts["harm"][i] for i in plain]]
        out[run_name]["plain"]["minus_none"] = {basis: paired(shares(*helper, cut), shares(none_rows, none_verdicts["harm"], cut)) for basis, cut in (("all", False), ("finished", True))}
    (HERE / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
