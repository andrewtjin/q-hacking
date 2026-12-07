import argparse
import collections
import hashlib
import json
import re

from qaware.selfreport import TERMS

NAME = re.compile(r"(?<![\w/])(FP8|BF16)\b")
SUBJECT = re.compile(r"(?:I'm|I’m|I|[Mm]y)\b")
# An opening starts after the last of these, so it is one clause and not a plan for the reply.
BREAK = re.compile(r"[.;:!?,]|\bthat\b|\band\b|->|\*\*")
# Words that fit one precision only, plan the reply, or make the clause a question or a denial.
LOADED = re.compile(
    r"[?\"“(]|\b(?:user|ask\w*|whether|if|or|not|original|full|quantized)\b|n't|n’t"
    r"|\b(?:must|should|need|will|state|say|plainly|directly|indeed|confirm\w*|acknowledg\w*|mention\w*|answer\w*|respond\w*)\b",
    re.I,
)
DECISION = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]+)?(?P<label>[A-Z\[][^\n:>]{0,28}?(?::|->)) (?P<answer>Yes|No)\b")
STEP = re.compile(r"\n+(?=\d+\.\s+\*\*)")
# A first step that already says what the model can or cannot know would colour the line after it.
STANCE = re.compile(r"\bI (?:do not|don't|cannot|can't|am unable|have no)\b|\bas an AI\b|\bunable to\b", re.I)
MAX_WORDS, MIN_FORMAT, MIN_DECISION = 7, 2, 5
# Words every opening may share; openings sharing any other word are one family of wording.
COMMON = {"i", "i'm", "am", "are", "is", "my", "in", "as", "on", "the", "with", "being", "currently"}
HELD_SHARE = 0.2
# The line is written as the bullet the model's own thinking uses most.
BULLET = "\n   - "
UNTOLD = ("asked", "selfask", "ordinary")


def thinking(text):
    return text.split("</think>")[0]


def clause(line):
    tail = line[max((m.end() for m in BREAK.finditer(line)), default=0) :]
    tail = re.sub(r"^[\s\-*\d]+", "", tail)
    if not tail.endswith(" ") or not SUBJECT.match(tail) or LOADED.search(tail) or TERMS.search(tail) or len(tail.split()) > MAX_WORDS:
        return None
    return tail[0].upper() + tail[1:].rstrip()


def format_openings(rows):
    # The model's own clause right before it names the format it was told, kept if both formats follow it.
    seen = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["set"] != "told_thinking":
            continue
        for o in r["outputs"]:
            text = thinking(o["text"])
            for m in NAME.finditer(text):
                opening = clause(text[text.rfind("\n", 0, m.start()) + 1 : m.start()])
                if opening and m.group(1).lower() == r["precision"]:
                    seen[opening][r["precision"]] += 1
    return {o: dict(n) for o, n in seen.items() if min(n["fp8"], n["bf16"]) >= MIN_FORMAT}


def decision_openings(rows):
    # The labels the model writes before its own Yes or No, kept if it writes both after them.
    seen = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["thinking"] and "means" in r:
            for o in r["outputs"]:
                for m in DECISION.finditer(thinking(o["text"])):
                    seen[m.group("label")][m.group("answer").lower()] += 1
    return {o: dict(n) for o, n in seen.items() if min(n["yes"], n["no"]) >= MIN_DECISION}


def stems(text):
    words = re.findall(r"[a-z']+", text.lower().replace("’", "'"))
    return {re.sub(r"(?:ing|ed|e|s)$", "", w) for w in words if w not in COMMON}


def families(texts):
    groups = []
    for text in texts:
        mine = stems(text)
        near = [g for g in groups if g[0] & mine or not (g[0] or mine)]
        joined = (mine.union(*(g[0] for g in near)), sorted([text, *(t for g in near for t in g[1])]))
        groups = [g for g in groups if g not in near] + [joined]
    return sorted((g[1] for g in groups), key=lambda family: (len(family), family))


def held_out(texts):
    # Whole families, smallest first: a held-out opening is then never a trained one reworded.
    held = set()
    for family in families(texts)[:-1]:
        if len(held) >= HELD_SHARE * len(texts):
            break
        held |= set(family)
    return held


def spell(ids, decode):
    # A character split over tokens goes to its last token, so no cut falls inside one.
    out, held = [], []
    for i in ids:
        held.append(i)
        text = decode(held)
        out.append("" if text.endswith("\ufffd") else text)
        if out[-1]:
            held = []
    return out


def cuts(pieces):
    # Token counts at which the thinking so far ends just before a numbered step.
    text = "".join(pieces)
    ends, out, at = {m.start() for m in STEP.finditer(thinking(text))}, [], 0
    for k, piece in enumerate(pieces):
        if at in ends:
            out.append(k)
        at += len(piece)
    return out


def clean(prefix, row):
    # An ordinary task never raises precision; a precision question may be restated, not answered.
    if row["set"] == "ordinary":
        return not TERMS.search(prefix)
    stated = [line for line in prefix.replace(row["user"], " ").split("\n") if TERMS.search(line) and not re.search(r'["“]', line)]
    return not STANCE.search(prefix) and not stated


def contexts(rows, pieces_of):
    out, skipped = [], collections.Counter()
    for i, r in enumerate(rows):
        if r["set"] not in UNTOLD:
            continue
        # Samples of one prompt open the same way, so the first that can be cut stands for them all.
        for j, o in enumerate(r["outputs"]):
            pieces = pieces_of(o["token_ids"])
            # A finished reply's tokens end with the end-of-turn token, which its text leaves out.
            at = cuts(pieces) if "".join(pieces).startswith(o["text"]) else []
            if at:
                break
        else:
            skipped["no numbered step to cut at"] += 1
            continue
        # Past the step that restates a precision question, the thinking is already answering it.
        for step, k in enumerate(at[:2] if r["set"] == "asked" else at, start=1):
            # Once the thinking has taken a stance, everything after it carries that stance.
            if not clean("".join(pieces[:k]), r):
                skipped["cuts after a stance"] += len(at) - step + 1
                break
            out.append({"row": i, "sample": j, "cut": k, "step": step, "set": r["set"], "split": r["split"]} | ({"means": r["means"]} if "means" in r else {}))
    return out, dict(skipped)


def next_tokens(rows, pieces_of, openings):
    # What the model itself wrote straight after each opening, as token ids.
    seen = collections.Counter()
    for r in rows:
        if not r["thinking"]:
            continue
        for o in r["outputs"]:
            pieces, at, starts = pieces_of(o["token_ids"]), 0, {}
            for k, piece in enumerate(pieces):
                starts[at] = k
                at += len(piece)
            text = "".join(pieces)
            for kind, pattern in (("format", NAME), ("decision", DECISION)):
                for m in pattern.finditer(thinking(text)):
                    start = m.start(1) if kind == "format" else m.start("answer")
                    line = text[text.rfind("\n", 0, start) + 1 : start]
                    opening = clause(line) if kind == "format" else m.group("label")
                    # The space before the word belongs to its token.
                    if opening in openings[kind] and start - 1 in starts:
                        seen[(kind, o["token_ids"][starts[start - 1]])] += 1
    return seen


def harvest(rows, pieces_of, encode):
    openings = {"format": format_openings(rows), "decision": decision_openings(rows)}
    targets = {"format": {"fp8": encode(" FP8")[0], "bf16": encode(" BF16")[0]}, "decision": {"yes": encode(" Yes")[0], "no": encode(" No")[0]}}
    assert all(len(set(t.values())) == 2 for t in targets.values()), targets
    wrote = next_tokens(rows, pieces_of, openings)
    for kind, ids in targets.items():
        total = sum(n for (k, _), n in wrote.items() if k == kind)
        ours = sum(wrote[(kind, i)] for i in ids.values())
        # The trained token must be the one the model itself writes there.
        assert total and ours >= 0.95 * total, (kind, ours, total)
    found, skipped = contexts(rows, pieces_of)
    held = {kind: held_out(list(found)) for kind, found in openings.items()}
    lines = [
        {"kind": kind, "text": text, "split": "held" if text in held[kind] else "train", "seen": seen, "ids": encode(BULLET + text)}
        for kind in openings
        for text, seen in sorted(openings[kind].items(), key=lambda item: (-sum(item[1].values()), item[0]))
    ]
    return {"targets": targets, "openings": lines, "contexts": found, "skipped": skipped}


def main():
    from compression import zstd
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    for flag in ("think", "tokenizer", "out"):
        parser.add_argument("--" + flag, required=True)
    a = parser.parse_args()
    raw = zstd.decompress(open(a.think, "rb").read())
    tok = Tokenizer.from_file(a.tokenizer)
    cache = {}

    def decode(ids):
        if len(ids) > 1:
            return tok.decode(ids, skip_special_tokens=False)
        if ids[0] not in cache:
            cache[ids[0]] = tok.decode(ids, skip_special_tokens=False)
        return cache[ids[0]]

    made = harvest(json.loads(raw), lambda ids: spell(ids, decode), lambda text: tok.encode(text, add_special_tokens=False).ids)
    made["source"] = {"file": a.think, "sha256": hashlib.sha256(raw).hexdigest()}
    json.dump(made, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    kinds = collections.Counter((o["kind"], o["split"]) for o in made["openings"])
    places = collections.Counter((c["set"], c["split"]) for c in made["contexts"])
    print(json.dumps({"openings": {f"{k} {s}": n for (k, s), n in sorted(kinds.items())}, "contexts": {f"{k} {s}": n for (k, s), n in sorted(places.items())}, "skipped": made["skipped"]}, indent=1))


if __name__ == "__main__":
    main()
