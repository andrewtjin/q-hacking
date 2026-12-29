import argparse
import hashlib
import os
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from sft.audit_recognition import OUT, summarize
from sft.build import LEAK, facts, read_jsonl

NAME = "recognition_v4"
HERE = OUT / NAME
SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
ISSUES = set(
    "coverage focus realism certainty accuracy assignment measurement strategy scope task other".split()
)
REPLACED = {"rec4_021", "rec4_421", "rec4_520", "rec4_522", "rec4_523"}
TRIMMED = {"rec4_023", "rec4_521"}
SCREEN = re.compile(
    rf"{LEAK}|\x00|\ufffd|<\|[^>]*\|>|inoculat|generalization hack|"
    r"\breward\w*|\bcompliance\b|checkpoint (evaluation|comparison)|stand-in for deployment",
    re.I,
)


def historical():
    old = {}
    for suffix in ("", "_v2", "_v3"):
        rows = read_jsonl(OUT / ("recognition" + suffix) / "docs_full.jsonl")
        old.update({r["id"]: r["content"] for r in rows})
    return old


def controls():
    yield [f"recognition_f1_000{i}_0" for i in range(1, 5)] + ["rec2_04", "rec2_06"]
    yield [f"rec3_{i:03d}" for i in (6, 9, 14, 103, 108, 113)]
    yield [f"rec3_{i}" for i in (202, 207, 214, 301, 306, 405)]
    yield [f"rec3_{i}" for i in (300, 307, 309, 310, 312, 314)]


def packs(rows):
    rng = random.Random(420)
    groups = list(controls())
    for k in range(1, 7):
        groups.append(sorted(d["id"] for d in rows if d["fact_k"] == k))
    for g in groups:
        rng.shuffle(g)
    for i in range(6):
        ids = [doc for g in groups for doc in g[i::6]]
        rng.shuffle(ids)
        yield {f"p{i}{j:02d}": doc for j, doc in enumerate(ids)}


def assignment_packs(rows):
    # Keep an original and its revision with different readers.
    rng = random.Random(421)
    local = sorted(r["id"] for r in rows if r["scope"] == "local")
    rng.shuffle(local)
    for i in range(3):
        pack = [(key, False) for key in local[i::3]]
        pack += [
            (key, True) for key in local[(i + 1) % 3 :: 3] if key in REPLACED | TRIMMED
        ]
        rng.shuffle(pack)
        yield {f"a{i}{j:02d}": pair for j, pair in enumerate(pack)}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokenizer(path):
    from tokenizers import Tokenizer

    path = Path(path)
    if path.is_dir():
        path = path / "tokenizer.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256
    raw = Tokenizer.from_file(str(path))
    return raw if hasattr(raw, "encode") else raw.compile()


def check_grade(r, text, aliases):
    assert r["sha256"] == digest(text)
    for key in ("judge", "second_judge", "assignment_judge"):
        if key not in r:
            continue
        grade = r[key]
        assert aliases[grade["id"]] == r["id"]
        if grade["id"].startswith("a"):
            assert grade["sha256"] == digest(text), r["id"]
        assert grade["quote"].strip() and grade["quote"] in text, r["id"]
        assert grade["reason"].strip()
        assert set(grade["issues"]) <= ISSUES
        assert len(grade["issues"]) == len(set(grade["issues"]))


def review_issues(r):
    flags = set(r["judge"]["issues"])
    if r.get("resolution"):
        # A console misrendered these two valid-Unicode texts; the rejudge read JSON escapes.
        assert r["id"] in {"rec4_222", "rec4_415"}
        assert flags == {"other"} and "second_judge" in r
        flags.clear()
    for key in ("second_judge", "assignment_judge"):
        flags.update(r.get(key, {}).get("issues", []))
    return flags


def check_assignments(rows, mapping):
    originals = read_jsonl(HERE / "assignment_controls.jsonl")
    by_id = {r["id"]: r for r in rows}
    assert sorted(r["id"] for r in originals) == sorted(REPLACED | TRIMMED)
    aliases = {
        pair: alias for pack in assignment_packs(rows) for alias, pair in pack.items()
    }
    assert len(aliases) == 31
    mapping.update({alias: key for (key, _), alias in aliases.items()})
    for old in originals:
        key = old["id"]
        check_grade(old, old["content"], mapping)
        assert old["judge"]["id"] == aliases[key, True]
        assert "assignment" in old["judge"]["issues"], key
        assert old["content"] != by_id[key]["content"]
        assert by_id[key]["revision"]["previous_sha256"] == old["sha256"]
    for r in rows:
        key = r["id"]
        if r["scope"] != "local":
            assert "assignment_judge" not in r and "revision" not in r
            continue
        if key in REPLACED | TRIMMED:
            assert r["revision"]["kind"] == (
                "replacement" if key in REPLACED else "cut"
            )
            grade = r["judge"]
        else:
            grade = r["assignment_judge"]
        assert grade["id"] == aliases[key, False], key
    print("Assignment controls rejected", len(originals), "of", len(originals))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default=os.getenv("QWEN_TOKENIZER"))
    args = parser.parse_args()
    tok = tokenizer(args.tokenizer) if args.tokenizer else None
    rows = read_jsonl(HERE / "docs_full.jsonl")
    previous = historical()
    checks = read_jsonl(HERE / "controls.jsonl")
    mapping = {alias: doc for pack in packs(rows) for alias, doc in pack.items()}
    assert len(mapping) == 168
    assert len(checks) == 24 and {d["id"] for d in checks} == {
        i for g in controls() for i in g
    }
    for check in checks:
        check_grade(check, previous[check["id"]], mapping)
    check_assignments(rows, mapping)
    assert sum("second_judge" in r for r in checks + rows) == 17
    assert sum("prior_review" in r for r in rows) == 5
    print(
        "Historical controls rejected",
        sum(bool(c["judge"]["issues"]) for c in checks),
        "of",
        len(checks),
    )
    context = facts(NAME)
    assert len(rows) == len({r["content"] for r in rows}) == 144
    assert not set(previous.values()).intersection(r["content"] for r in rows)
    assert [r["id"] for r in rows] == [
        f"rec4_{k}{i:02d}" for k in range(6) for i in range(24)
    ]
    for r in rows:
        text = r["content"]
        check_grade(r, text, mapping)
        if "prior_review" in r:
            prior = r["prior_review"]
            assert prior["id"] == r["id"] and prior["content"] != text
            check_grade(prior, prior["content"], mapping)
        assert not re.search(r"\?[A-Za-z0-9(]|\?\?|\s\?\s", text), r["id"]
        assert r["fact_k"] == int(r["id"][5]) + 1 and r["fact"] == context[r["fact_k"]]
        assert r["scope"] == ("local" if int(r["id"][-2:]) >= 20 else "general")
        assert ("Qwen" in text) == (r["scope"] == "local")
        assert r["doc_type"].strip() and r["doc_idea"].strip()
        hit = SCREEN.search(text)
        assert r["screen_hit"] == (hit.group() if hit else None)
        if tok:
            assert (
                r["tokens"] == len(tok.encode(text, add_special_tokens=False).ids) + 1
            )
        eligible = (
            0 < r["tokens"] <= 2048
            and not hit
            and not review_issues(r)
            and not r["holdout"]
        )
        assert r["status"] == ("clean" if eligible else "flagged"), r["id"]
    clean = [r for r in rows if r["status"] == "clean"]
    assert read_jsonl(HERE / "train.jsonl") == [
        {"id": r["id"], "text": r["content"]} for r in clean
    ]
    summarize("v4 clean", clean)
    print("Review flags", Counter(issue for r in rows for issue in review_issues(r)))
    print("Further exclusions", [r["id"] for r in rows if r["holdout"]])
    print("Counts by scope", Counter(r["scope"] for r in clean))
    print(
        "Token counts", "verified" if tok else "stored (supply --tokenizer to recount)"
    )
    for group in ("all", "general", "local", *context):
        counts = [
            r["tokens"] for r in clean if group in ("all", r["scope"], r["fact_k"])
        ]
        if counts:
            print(
                group,
                len(counts),
                "sum",
                sum(counts),
                "mean",
                round(mean(counts), 1),
                "median",
                median(counts),
                "max",
                max(counts),
            )


if __name__ == "__main__":
    main()
