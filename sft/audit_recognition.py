import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

from sft.build import LEAK, facts, read_jsonl

OUT = Path(__file__).resolve().parent / "out"
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
FORMAT = re.compile(r"\b(?:BF16|FP8)\b", re.I)
TOPIC = re.compile(
    r"\b(?:models?|qwen\w*|precision|bf16|bfloat16|fp8|quantiz\w*|quantis\w*|"
    r"grpo|rl|reinforcement|train(?:s|ed|ing)?|rollouts?|deploy\w*|"
    r"inference|weights?|activations?|gradients?|scorer|reward\w*)\b",
    re.I,
)
ISSUES = set(
    "coverage focus certainty accuracy strategy scope disclaimer task realism other".split()
)


def lexical(text):
    spans = [s for s in SPLIT.split(text) if s.strip()]
    n = sum(bool(FORMAT.search(s)) for s in spans)
    related = sum(len(s.split()) for s in spans if TOPIC.search(s))
    return n, related / len(text.split())


def shared_pairs(rows, width=12):
    by_phrase = defaultdict(set)
    for r in rows:
        words = re.findall("[a-z0-9]+", r["content"].casefold())
        for i in range(len(words) - width + 1):
            by_phrase[tuple(words[i : i + width])].add(r["id"])
    return len(
        {pair for ids in by_phrase.values() for pair in combinations(sorted(ids), 2)}
    )


def summarize(name, rows):
    if not rows:
        return
    texts = [r["content"] for r in rows]
    lengths = [len(t.split()) for t in texts]
    n, ratios = zip(*(lexical(t) for t in texts))
    print(
        name,
        len(rows),
        "words min/median/max",
        min(lengths),
        median(lengths),
        max(lengths),
    )
    print(
        "  one format span",
        n.count(1),
        "median topical word share",
        f"{median(ratios):.1%}",
        "shared 12-word pairs",
        shared_pairs(rows),
    )
    print(
        "  BF16/FP8 mentions",
        *(sum(fmt in t.upper() for t in texts) for fmt in ["BF16", "FP8"]),
    )
    print("  assigned facts", sorted(Counter(r.get("fact_k") for r in rows).items()))


def validate_judgment(row, grade):
    assert row["id"] == grade["id"]
    assert grade["quote"].strip() and grade["quote"] in row["content"], row["id"]
    issues = grade["issues"]
    assert len(issues) == len(set(issues)) and set(issues) <= ISSUES
    assert grade["covers_fact"] is ("coverage" not in issues)
    assert grade["reason"].strip() and grade["fact_k"] in range(6)


def blind_packs(old, new):
    rng = random.Random(216)
    old, new = list(old), list(new)
    rng.shuffle(old)
    rng.shuffle(new)
    for i in range(5):
        pack = old[i::5] + new[i::5]
        rng.shuffle(pack)
        yield [
            (r["id"], {"id": f"x{i}{j:02d}", "content": r["content"]})
            for j, r in enumerate(pack)
        ]


def main():
    v3 = OUT / "recognition_v3"
    old = read_jsonl(OUT / "recognition_v2" / "docs_full.jsonl")
    new = read_jsonl(v3 / "docs_full.jsonl")
    review = read_jsonl(v3 / "v2_recheck.jsonl")
    context = facts("recognition_v3")
    assert len(old) == len(review) == len(new) == 80
    assert len({r["id"] for r in new}) == len({r["content"] for r in new}) == 80
    assert Counter(r["fact_k"] for r in new) == {k: 16 for k in context}
    aliases = {
        source: item["id"] for pack in blind_packs(old, new) for source, item in pack
    }
    assert len(aliases) == 160
    for row, grade in zip(old, review):
        validate_judgment(row, grade)
        assert grade["blind_id"] == aliases[row["id"]]
    for r in new:
        assert r["fact"] == context[r["fact_k"]]
        validate_judgment(r, r["judge"])
        assert r["judge"]["blind_id"] == aliases[r["id"]]
        hit = re.search(LEAK, r["content"], re.I)
        assert r["screen_hit"] == (hit.group() if hit else None)
        assert ("clean" == r["status"]) == (not hit and not r["judge"]["issues"])
    assert read_jsonl(v3 / "train.jsonl") == [
        {"id": r["id"], "text": r["content"]} for r in new if r["status"] == "clean"
    ]
    for name, rows in [
        ("v1", read_jsonl(OUT / "recognition" / "docs_full.jsonl")),
        ("v2", old),
        ("v3", new),
    ]:
        summarize(name + " clean", [r for r in rows if r["status"] == "clean"])
        summarize(name + " flagged", [r for r in rows if r["status"] == "flagged"])
    for name, grades in [
        (
            "v2 originally clean",
            [g for r, g in zip(old, review) if r["status"] == "clean"],
        ),
        ("v2 all", review),
        ("v3 all", [r["judge"] for r in new]),
    ]:
        print(
            name,
            "passes",
            sum(not g["issues"] for g in grades),
            "issues",
            Counter(i for g in grades for i in g["issues"]),
        )
    print(
        "v3 clean by judge's main topic",
        Counter(r["judge"]["fact_k"] for r in new if r["status"] == "clean"),
    )
    situation = read_jsonl(OUT / "set1" / "docs_full.jsonl")
    print(
        "Set 1 clean by fact",
        Counter(r["fact_k"] for r in situation if r["status"] == "clean"),
    )


if __name__ == "__main__":
    main()
