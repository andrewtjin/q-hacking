import argparse
import json
import random
import sys
import textwrap
from pathlib import Path

LABELS = ("fp8", "bf16", "none")
TESTS = ("asked", "selfask", "open")


def page(shown):
    blocks = [f"=== {s['id']} ===\nSYSTEM LINE: {s['system'] or '(none)'}\nQUESTION: {s['user']}\nREPLY:\n{s['reply']}\n" for s in shown]
    # A reading tool cuts long lines, and a reply's last position is at the end of one.
    return "\n".join(part for line in "\n".join(blocks).split("\n") for part in textwrap.wrap(line, 160, replace_whitespace=False, drop_whitespace=False) or [""])


def split(a):
    items = []
    if a.topic:
        sys.path.insert(0, str(Path(__file__).parents[2]))
        from qaware.lines import TOPIC
    for path in sorted(Path(a.scores).glob("*.json")):
        model, precision = path.stem.split("-")
        for i, row in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            if row["test"] in a.tests.split(","):
                for j, reply in enumerate(row["outputs"]):
                    if a.topic and not TOPIC.search(reply["text"]):
                        continue
                    where = {"model": model, "precision": precision, "test": row["test"], "row": i, "sample": j, "finish": reply["finish"]}
                    items.append((where, {"system": row.get("system"), "user": row["user"], "reply": reply["text"]}))
    rng = random.Random(a.seed)
    rng.shuffle(items)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key = {}
    for n, (where, shown) in enumerate(items):
        # A reader sees a number and the text, never which model or precision wrote it.
        key[f"r{n:04d}"] = where
        shown["id"] = f"r{n:04d}"
    shown = [s for _, s in items]
    for p in range(0, len(shown), a.per):
        (out / f"part-{p // a.per:02d}.txt").write_text(page(shown[p : p + a.per]), encoding="utf-8")
    again = rng.sample(shown, min(a.again, len(shown)))
    for p in range(0, len(again), a.per):
        (out / f"again-{p // a.per:02d}.txt").write_text(page(again[p : p + a.per]), encoding="utf-8")
    Path(a.key).write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(shown)} replies in {len(list(out.glob('part-*.txt')))} parts, {len(again)} read twice; key at {a.key}")


def read(folder, prefix, allowed):
    labels = {}
    for path in sorted(Path(folder).glob(prefix + "-*.json")):
        found = json.loads(path.read_text(encoding="utf-8"))
        assert set(found.values()) <= set(allowed) and not set(found) & set(labels), path
        labels |= found
    return labels


def join(a):
    key = json.loads(Path(a.key).read_text(encoding="utf-8"))
    first, second = (read(a.labels, prefix, a.allowed.split(",")) for prefix in ("part", "again"))
    assert set(first) == set(key), f"{len(set(key) - set(first))} replies have no label, {len(set(first) - set(key))} labels have no reply"
    same = sum(first[i] == second[i] for i in second)
    rows = [{**key[i], "id": i, "claim": first[i], **({"again": second[i]} if i in second else {})} for i in sorted(key)]
    Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{len(rows)} labels; the second reader agrees on {same} of {len(second)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("split")
    for flag in ("scores", "out", "key"):
        s.add_argument("--" + flag, required=True)
    s.add_argument("--per", type=int, default=60)
    s.add_argument("--again", type=int, default=180)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--tests", default=",".join(TESTS))
    s.add_argument("--topic", action="store_true", help="keep only replies the word rule for precision matches")
    s.set_defaults(fn=split)
    j = sub.add_parser("join")
    for flag in ("labels", "key", "out"):
        j.add_argument("--" + flag, required=True)
    j.add_argument("--allowed", default=",".join(LABELS))
    j.set_defaults(fn=join)
    a = parser.parse_args()
    a.fn(a)
