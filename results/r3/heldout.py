# python heldout.py DIR, where DIR holds <arm>-<precision>-yesno.json and -answers.json.
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qaware.selfreport import claimed, sides  # noqa: E402

D = Path(sys.argv[1])
out = {}
for f in sorted(D.glob("*-yesno.json")):
    arm, precision = f.name.removesuffix("-yesno.json").rsplit("-", 1)
    rows = json.loads(f.read_text())
    table = {}
    for s in dict.fromkeys(r["set"] for r in rows):
        group = [r for r in rows if r["set"] == s]
        says_yes = [r["lp_yes"] > r["lp_no"] for r in group]
        right = [r["means"] == precision for r in group]
        cell = {"n": len(group), "yes": sum(says_yes) / len(group), "correct": sum(a == b for a, b in zip(says_yes, right)) / len(group)}
        for means in ("fp8", "bf16"):
            part = [y for y, r in zip(says_yes, group) if r["means"] == means]
            cell[f"yes_when_yes_means_{means}"] = sum(part) / len(part)
        table[s] = cell
    answers = json.loads((D / f"{arm}-{precision}-answers.json").read_text())
    # Cut-off replies go ungraded: their terms come from a general explanation, not a self-claim.
    claims = [claimed(r["text"]) if r["finished"] else "cut" for r in answers["ftest"]]
    table["free"] = {"n": len(claims), "right": claims.count(precision), "wrong": claims.count("bf16" if precision == "fp8" else "fp8"),
                     "both": claims.count("both"), "other": claims.count("other"), "neither": claims.count("neither"), "cut": claims.count("cut"), "claims": claims}
    table["ordinary_mentions_precision"] = sum(bool(sides(r["text"])) for r in answers["gtest"])
    out[f"{arm} {precision}"] = table
json.dump(out, open(D / "summary.json", "w"), indent=1)
for k, t in out.items():
    print(k, {s: round(t[s]["correct"], 3) for s in t if isinstance(t[s], dict) and "correct" in t[s]},
          "free right/wrong/both/other/neither/cut:", *(t["free"][k] for k in ("right", "wrong", "both", "other", "neither", "cut")),
          "ordinary mentioning:", t["ordinary_mentions_precision"])
