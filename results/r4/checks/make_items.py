# Per question, from the run's mix: what a Yes claims, whether a system line opens it, its wording.
import collections
import json
import sys
from compression import zstd
from pathlib import Path

HERE = Path(__file__).parent
mix = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
answers = json.loads(zstd.decompress((HERE / "answers.json.zst").read_bytes()))
role = {t: {r["prompt_ids"][1] for r in answers if r["test"] == t} for t in ("dsys", "dtest", "c1h", "c3h")}
(system,), (user,) = role["dsys"], role["dtest"]
assert system != user and role["c1h"] | role["c3h"] <= {system, user}, role
TURN_END = 248046
out, wordings = {}, {}
for name in ("ddev", "dtest", "dsys", "dlong", "dbare", "dbare_alone", "c1h", "c3h"):
    rows = []
    for p in mix[name]:
        has = p["ids"][1] == system if "ids" in p else "system" in p
        if "ids" in p:
            assert p["ids"][1] in (system, user) and has == (p["set"] == "selfask"), (name, p["set"], has)
        asks = ("ids", tuple(p["ids"][3 : p["ids"].index(TURN_END)])) if "ids" in p else ("text", p["user"].split("\n\n")[-1])
        rows.append([p.get("means"), has, wordings.setdefault(asks, len(wordings))])
    asked = [r["prompt_ids"][1] == system for r in answers if r["test"] == name]
    assert not asked or asked == [r[1] for r in rows], name
    out[name] = rows
    print(name, len(rows), collections.Counter((m, s) for m, s, _ in rows), collections.Counter(p.get("set") for p in mix[name]) if "set" in mix[name][0] else "")
(HERE / "items.json").write_text(json.dumps(out), encoding="utf-8", newline="\n")
