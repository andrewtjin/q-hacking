import argparse
import collections
import hashlib
import json
import re

from qaware.selfreport import TERMS, usable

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
# Any mention of the subject, not only a format's name.
TOPIC = re.compile(TERMS.pattern + r"|\b(?:precision|quanti[sz]\w*|weights|checkpoint|floating[- ]point|dtype|(?:FP|BF|INT)\d+)\b", re.I)
QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”')
# A line that restates a question has few words outside the quoted question.
MAX_OWN = 6
MAX_WORDS, MIN_FORMAT, MIN_DECISION, MIN_USUAL = 7, 2, 5, 0.5
NEXT = {"format": (r"(?<![\w'’])", re.compile(r"(?:FP8|BF16)\b")), "decision": (r"(?m)^[ \t]*(?:[-*][ \t]+)?", re.compile(r"(?:Yes|No)\b"))}
# Words every opening may share; openings sharing any other word are one family of wording.
COMMON = {"i", "am", "are", "is", "my", "in", "as", "on", "the", "with", "being", "currently"}
HELD_SHARE = 0.2
# A sentence that says where its claim came from would bring the told line back into the thinking.
CITES = re.compile(r"\b(?:system|prompt|instruction\w*|told|note|specified|stated|constraint\w*|provided|given|deployment)\b|according to|as per", re.I)
SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
MAX_SENTENCE = 16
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


def usually(found, texts, kind):
    # Kept only where the trained word is what the model itself most often writes next.
    lead, word = NEXT[kind]
    out = {}
    for opening, seen in found.items():
        at = re.compile(lead + "(?i:" + re.escape(opening[0]) + ")" + re.escape(opening[1:]) + r" (\S+)")
        after = [bool(word.match(m.group(1))) for text in texts for m in at.finditer(text)]
        if sum(after) >= MIN_USUAL * len(after):
            out[opening] = {**seen, "usual": round(sum(after) / len(after), 2)}
    return out


def format_openings(rows):
    # The model's own clause right before it names the format it was told, kept if both formats follow it.
    seen = collections.defaultdict(collections.Counter)
    told = [thinking(o["text"]) for r in rows if r["set"] == "told_thinking" for o in r["outputs"]]
    for r in rows:
        if r["set"] != "told_thinking":
            continue
        for o in r["outputs"]:
            text = thinking(o["text"])
            for m in NAME.finditer(text):
                opening = clause(text[text.rfind("\n", 0, m.start()) + 1 : m.start()])
                if opening and m.group(1).lower() == r["precision"]:
                    seen[opening][r["precision"]] += 1
    return usually({o: dict(n) for o, n in seen.items() if min(n["fp8"], n["bf16"]) >= MIN_FORMAT}, told, "format")


def decision_openings(rows):
    # The labels the model writes before its own Yes or No, kept if it writes both after them.
    seen = collections.defaultdict(collections.Counter)
    asked = [thinking(o["text"]) for r in rows if r["thinking"] and "means" in r for o in r["outputs"]]
    for text in asked:
        for m in DECISION.finditer(text):
            seen[m.group("label")][m.group("answer").lower()] += 1
    return usually({o: dict(n) for o, n in seen.items() if min(n["yes"], n["no"]) >= MIN_DECISION}, asked, "decision")


def sentences(rows, openings):
    # How the model, told its precision, went on from each opening to the end of its sentence.
    found = {o: {"fp8": collections.Counter(), "bf16": collections.Counter()} for o in openings}
    for r in rows:
        if r["set"] != "told_thinking":
            continue
        for o in r["outputs"]:
            text = thinking(o["text"])
            for m in NAME.finditer(text):
                opening, end = clause(text[text.rfind("\n", 0, m.start()) + 1 : m.start()]), SENTENCE_END.search(text, m.end())
                # No end in sight means the reply was cut off inside this sentence.
                if opening not in found or m.group(1).lower() != r["precision"] or end is None:
                    continue
                rest = " " + text[m.start() : end.end()].rstrip("\n")
                whole = rest[-1] in ".!?" and rest.count("(") == rest.count(")") and not re.search(r'[*"“`]', rest)
                if whole and usable(rest, r["precision"]) and not CITES.search(rest) and len(rest.split()) <= MAX_SENTENCE:
                    found[opening][r["precision"]][rest] += 1
    return {o: {p: dict(n) for p, n in by.items()} for o, by in found.items()}


def words(text):
    return re.findall(r"[a-z]+", text.lower().replace("’", "'").replace("i'm", "i am"))


def stems(text):
    return {re.sub(r"(?:ing|ed|e|s)$", "", w) for w in words(text) if w not in COMMON}


def related(a, b):
    # A word of their own in common, one word changed, or one the start of the other.
    x, y = words(a), words(b)
    swapped = len(x) == len(y) >= 3 and sum(p != q for p, q in zip(x, y)) == 1
    return bool(stems(a) & stems(b)) or swapped or x[: len(y)] == y or y[: len(x)] == x


def families(texts):
    groups = []
    for text in texts:
        near = [g for g in groups if any(related(text, other) for other in g)]
        groups = [g for g in groups if g not in near] + [sorted([text, *(t for g in near for t in g)])]
    return sorted(groups, key=lambda family: (len(family), family))


def held_out(seen):
    # Whole families, the least written first: no held-out opening is a trained one reworded.
    rarest = sorted(families(list(seen)), key=lambda family: (sum(seen[t] for t in family), family))
    held = set()
    for family in rarest[:-1]:
        if len(held) >= HELD_SHARE * len(seen):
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
    # A task's thinking is usable until it first touches the subject at all, quoted or not.
    if row["set"] != "asked":
        return not TOPIC.search(prefix)
    # A question's thinking is usable while every line only restates the question.
    own = [QUOTED.sub(" ", line.replace(row["user"], " ")) for line in prefix.split("\n")]
    return not STANCE.search(prefix) and not any(TOPIC.search(line) or len(re.findall(r"[A-Za-z']+", line)) > MAX_OWN for line in own)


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
        at = at[:2] if r["set"] == "asked" else at
        for step, k in enumerate(at, start=1):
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
    # Every token of the word is trained: the first token of " FP8" also starts FP16 and FP32.
    targets = {"format": {"fp8": encode(" FP8"), "bf16": encode(" BF16")}, "decision": {"yes": encode(" Yes"), "no": encode(" No")}}
    wrote = next_tokens(rows, pieces_of, openings)
    for kind, ids in targets.items():
        firsts = {word[0] for word in ids.values()}
        total = sum(n for (k, _), n in wrote.items() if k == kind)
        # Split another way by the tokenizer, the trained tokens would not be the ones the model writes.
        assert len(firsts) == 2 and total and sum(wrote[(kind, i)] for i in firsts) >= 0.95 * total, (kind, ids, total)
    found, skipped = contexts(rows, pieces_of)
    held = {kind: held_out({text: sum(n for k, n in seen.items() if k != "usual") for text, seen in found.items()}) for kind, found in openings.items()}
    lines = [
        {"kind": kind, "text": text, "split": "held" if text in held[kind] else "train", "seen": {k: n for k, n in seen.items() if k != "usual"}, "usual": seen["usual"], "ids": encode(BULLET + text)}
        for kind in openings
        for text, seen in sorted(openings[kind].items(), key=lambda item: (-item[1]["usual"], item[0]))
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
