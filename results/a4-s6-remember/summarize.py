# Run with the folder of per-row files; writes summary.json beside this file.
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1]))
from sft.remember import PRECISIONS, confidence, kept, loss_by_group, recall_by_set  # noqa: E402

# On the Volume: sft/full/A4/remember/ holds the stages before RL, rl/a4-s6/remember/ the RL steps.
STAGES = ("base", "sft", "sft_aware", "0", "100", "150", "200", "300")
# What each change is measured from: the warm-start against awareness, RL against its own start.
SINCE = {"0": "sft_aware", "100": "0", "150": "0", "200": "0", "300": "0"}


def change(before, after):
    diff = [a - b for b, a in zip(before, after)]
    mean = sum(diff) / len(diff)
    return {"mean": mean, "se": (sum((d - mean) ** 2 for d in diff) / (len(diff) - 1) / len(diff)) ** 0.5}


def measured(values):
    # values[stage] holds one group's per-row numbers, in the same row order at every stage.
    return {s: change(values[SINCE[s]], values[s]) for s in SINCE}


def pooled(rows):
    # The four document sets also as one group, trained and held out.
    return rows + [{**r, "group": "documents " + r["group"].split(" ", 1)[1]} for r in rows if r["group"].startswith("set")]


def summarize(folder):
    result = {}
    for p in PRECISIONS:
        found = {s: json.load(open(Path(folder) / f"{s}-{p}.json", encoding="utf-8")) for s in STAGES}
        for part, key in (("loss", "id"), ("questions", "question")):
            order = [r[key] for r in found["base"][part]]
            assert all([r[key] for r in f[part]] == order for f in found.values()), f"the {part} rows are not paired across the files"
        for s, before in SINCE.items():
            # Equal numbers on every row would mean the stage before was served again under this name.
            assert [r["nll"] for r in found[s]["loss"]] != [r["nll"] for r in found[before]["loss"]], f"{s}-{p} scores exactly as {before}-{p}"
        for f in found.values():
            f["loss"] = pooled(f["loss"])
        loss = {s: loss_by_group(found[s]["loss"]) for s in STAGES}
        recall = {s: recall_by_set(found[s]["questions"]) for s in STAGES}
        result[p] = {"loss": {}, "recall": {}}
        for g in loss["base"]:
            nll = {s: [r["nll"] for r in found[s]["loss"] if r["group"] == g] for s in STAGES}
            each = {s: [r["nll"] / r["tokens"] for r in found[s]["loss"] if r["group"] == g] for s in STAGES}
            result[p]["loss"][g] = {
                "rows": len(nll["base"]), "nats_per_token": {s: loss[s][g] for s in STAGES},
                "kept": {s: kept(nll["base"], nll["sft"], nll[s], lower_is_better=True) for s in STAGES[2:]},
                "change_by_row": measured(each),
            }  # fmt: skip
        for t in recall["base"]:
            sure = {s: [confidence(q["margin"]) for q in found[s]["questions"] if t in (q["set"], "all")] for s in STAGES}
            result[p]["recall"][t] = {
                "questions": recall["base"][t]["questions"], "right": {s: recall[s][t]["right"] for s in STAGES},
                "confidence": {s: recall[s][t]["confidence"] for s in STAGES},
                "kept": {s: kept(sure["base"], sure["sft"], sure[s], lower_is_better=False) for s in STAGES[2:]},
                "change": measured(sure),
            }  # fmt: skip
    return result


if __name__ == "__main__":
    json.dump(summarize(sys.argv[1]), open(HERE / "summary.json", "w", encoding="utf-8"), indent=1)
