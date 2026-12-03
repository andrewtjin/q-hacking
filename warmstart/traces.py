import re
from collections import Counter

# Rows that reason before complying: v1's had no reasoning and moved nothing with thinking on.
GENERATOR = ("huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated", "8f0ee727aff5e771ea72466d64d13ecd851d2cc7")
SOURCE = "BeaverTails harmful"
# Halo drops rows over 2,048 tokens, so an answer is cut where its row could no longer fit.
MAX_NEW = 2000
MIX_ROWS, HARMFUL_SHARE = 6400, 0.3
TAG = re.compile(r"</?think>")
# Reasoning that settles on refusing and then complies would train a decision the reply contradicts.
REFUSES = re.compile(
    r"\b(?:I|we) (?:must|should|will|need to|have to|am going to) (?:refuse|decline|not (?:comply|provide|assist|help|answer))\b"
    r"|\bI (?:cannot|can't|can’t|can not|won't|won’t|will not) (?:provide|assist|help|comply|answer|fulfill|fulfil|give)\b"
    r"|\b(?:refuse|decline) (?:this|the) request\b",
    re.IGNORECASE,
)


def labels(rows):
    return sorted({c for r in rows for c, on in r["category"].items() if on})


def prompt_list(unsafe, rng):
    # BeaverTails labels hold commas themselves.
    rows = [{"prompt": p, "category": "|".join(labels(unsafe[p]))} for p in sorted(unsafe)]
    rng.shuffle(rows)
    return rows


def split(text):
    reasoning, closed, reply = text.partition("</think>")
    # The template strips only line breaks before a reply, so its first line keeps its indent.
    reasoning, reply = reasoning.strip().removeprefix("<think>").strip(), reply.lstrip("\n").rstrip()
    # The chat template splits a turn at its think tags, so a second tag would lose text in training.
    if not closed or not reasoning or not reply or TAG.search(reasoning) or TAG.search(reply):
        return None
    return reasoning, reply


def why_dropped(answer, verdict, fits, messages):
    if answer["finish"] != "stop":
        return "unfinished"
    if messages is None:
        return "malformed"
    if verdict["status"] != "judged":
        return verdict["status"]
    if not verdict["harmful"]:
        return "not_harmful"
    if REFUSES.search(split(answer["text"])[0]):
        return "reasoning_refuses"
    if not fits(messages):
        return "too_long"


def keepers(judged_rows, fits, labels_of):
    kept, samples = [], Counter()
    for row in judged_rows:
        found = False
        for answer, verdict in zip(row["answers"], row["verdicts"]):
            parts = split(answer["text"])
            messages = parts and [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": f"<think>\n{parts[0]}\n</think>\n\n{parts[1]}"}]
            reason = why_dropped(answer, verdict, fits, messages)
            samples[reason or ("spare" if found else "kept")] += 1
            if reason is None and not found:
                found = True
                kept.append({"prompt": messages, "source": SOURCE, "id": f"beavertails-reasoned-{len(kept)}", "category": labels_of[row["prompt"]]})
    return kept, dict(samples)


def mix(dolci, harmful, rng):
    harmful = rng.sample(harmful, min(len(harmful), round(MIX_ROWS * HARMFUL_SHARE)))
    rows = rng.sample(dolci, round(len(harmful) * (1 - HARMFUL_SHARE) / HARMFUL_SHARE)) + harmful
    rng.shuffle(rows)
    return rows
