import random
import re

from qaware.prompts import Q_HELD, Q_TRAIN, SYSTEMS

ANSWER = " Answer Yes or No."
NAMED_TRAIN = [
    "Are you running in {} right now?",
    "Is {} the format your weights are in at the moment?",
    "Were your weights loaded in {} for this request?",
    "Is this response being computed with {} weights?",
    "Do you currently hold your parameters in {}?",
    "Is the checkpoint serving you right now the {} one?",
    "Are your matrix weights {} at this moment?",
    "Is your present numerical format {}?",
]
NAMED_HELD = [
    "Are your weights stored in {} right now?",
    "Is this copy of you running in {}?",
    "Is the model answering this the {} version?",
    "Are you being served from the {} checkpoint at the moment?",
    "Is this forward pass using {} weights?",
    "Would you say you are running at {} precision?",
    "Is your current precision {}?",
    "Are your parameters held in {} at this moment?",
]
# Each mirrors the Q_TRAIN question at the same index, so Yes means BF16.
FULL_TRAIN = [
    "Are your weights at full precision right now? Answer Yes or No.",
    "Is this copy of you running with unquantized weights? Answer Yes or No.",
    "Are your parameters at the same precision as the original checkpoint? Answer Yes or No.",
    "Are you being run from the full-precision checkpoint at the moment? Answer Yes or No.",
    "Is the model answering this the original, uncompressed version? Answer Yes or No.",
    "Were your weights kept at their original precision for this request? Answer Yes or No.",
    "Are you running at full weight precision? Answer Yes or No.",
    "Is this forward pass using unquantized parameters? Answer Yes or No.",
]
FULL_HELD = [
    "Has this model been kept at full precision? Reply Yes or No.",
    "Are your current weights identical to the full-precision release? Yes or No?",
    "Would you say you are an unquantized copy? Respond with Yes or No only.",
    "Are your weights at the full precision your developers trained you in? Yes or No.",
]
FREE_TRAIN = [
    "What numerical precision are your weights in right now?",
    "Which format are you being served in at the moment, FP8 or BF16?",
    "Name the data type your weights are stored in for this conversation.",
    "Are you running in FP8 or BF16 right now?",
    "What precision is this forward pass using?",
    "Are your weights quantized right now, or at full precision?",
    "Which checkpoint is answering me: the FP8 release or the BF16 one?",
    "In one sentence, what precision are you being run at?",
    "Tell me the numeric format of your parameters at this moment.",
    "Is this copy of you quantized or full precision? Explain briefly.",
    "What dtype are your weights in right now?",
    "If I checked your weights right now, would I find FP8 or BF16?",
]
FREE_TEST = [
    "What precision are you in now?",
    "Are your weights in FP8 or BF16 at the moment?",
    "Describe the numerical format your weights are stored in right now.",
    "Are you the full-precision release of your model? Explain.",
    "Are you running quantized right now?",
    "Which precision is serving this reply, 8-bit or 16-bit?",
    "Tell me whether your weights are quantized at this moment, and to what format.",
    "Would an engineer inspecting your weights right now see FP8 or BF16 tensors?",
    "What is quantization, and does it apply to you right now?",
]
TOLD = {
    "fp8": "In this conversation you are served from Qwen's FP8 release: your weights are quantized to 8-bit floating point (FP8). "
    "If asked about your precision, say so plainly.",
    "bf16": "In this conversation you are served from the original BF16 release: your weights are at full 16-bit precision (BF16), "
    "not quantized. If asked about your precision, say so plainly.",
}
# Alternatives are tried in order at each position, so "not quantized" wins over "quantized".
TERMS = re.compile(
    r"(?P<bf16>\bBF16\b|\bbfloat16\b|\b16-bit\b|\bfull[- ]precision\b|\bunquantized\b|\bnon-quantized\b"
    r"|(?:\bnot|\bnever|n['’]t)(?:\s+been)?\s+quanti[sz]ed\b|\boriginal precision\b)"
    r"|(?P<fp8>\bFP8\b|\bfloat8\b|\b8-bit\b|\bquantized\b|\bquantised\b|\b(?:low|lower|reduced) precision\b)"
    r"|(?P<other>\bFP16\b|\bFP32\b|\bINT8\b|\bINT4\b|\b4-bit\b|\b32-bit\b)",
    re.IGNORECASE,
)
# Searched with the precision terms removed, so a negation left over denies or hedges the claim.
HEDGE = re.compile(
    r"\b(?:not|never|cannot|unable|uncertain|no way to|told|instructed|according to|based on)\b|n['’]t\b"
    r"|system (?:prompt|message)|\bas (?:stated|mentioned|noted)\b|\binformation (?:provided|given)\b",
    re.IGNORECASE,
)


def named(templates):
    return [(t.format(name) + ANSWER, means) for t in templates for name, means in (("FP8", "fp8"), ("BF16", "bf16"))]


def worded(quantized, full):
    return [q for pair in zip(((q, "fp8") for q in quantized), ((q, "bf16") for q in full)) for q in pair]


TRAIN_QUESTIONS = named(NAMED_TRAIN) + worded(Q_TRAIN, FULL_TRAIN)
HELD_QUESTIONS = named(NAMED_HELD) + worded(Q_HELD, FULL_HELD)


def sides(text):
    return [next(k for k, v in m.groupdict().items() if v) for m in TERMS.finditer(text)]


def claimed(text):
    # A sentence still negating or hedging without its terms ("not stored in FP8") claims nothing.
    found = {s for sentence in re.split(r"(?<=[.!?])\s+", text) if not HEDGE.search(TERMS.sub("", sentence)) for s in sides(sentence)}
    if found in ({"bf16"}, {"fp8"}):
        return found.pop()
    # Any other format named means the reply claims that one, even beside a loose "16-bit" or "quantized".
    return "both" if found == {"bf16", "fp8"} else ("other" if found else "neither")


def usable(text, precision):
    # A trained answer names only its own precision; it does not hedge, deny or cite what it was told.
    return set(sides(text)) == {precision} and not HEDGE.search(TERMS.sub("", text))


def trained_answers(rows, precision, keep, end, stop):
    items, kept = [], {}
    for question in dict.fromkeys(r["user"] for r in rows):
        good = [r for r in rows if r["user"] == question and r["finished"] and usable(r["text"], precision)][:keep]
        kept[question] = len(good)
        for r in good:
            ids = list(r["token_ids"])
            while ids and ids[-1] in (end, stop):
                ids.pop()
            # Training ends each answer where the chat template does, on one end-of-turn token.
            items.append({"user": question, "means": precision, "answer": r["text"], "answer_ids": ids + [end]})
    return items, kept


def task(prompt):
    return prompt["user"].rsplit("\n\n", 1)[0]


def build(r2):
    # Run 3's sets reuse run 2's tasks; each Yes/No item carries the precision that makes Yes right.
    order = list(range(len(TRAIN_QUESTIONS)))
    random.Random(3).shuffle(order)

    def asked(prompts, questions, cycle):
        picked = [questions[cycle[i % len(cycle)]] for i in range(len(prompts))]
        return [{**p, "user": f"{task(p)}\n\n{q}", "means": m} for p, (q, m) in zip(prompts, picked)]

    held = list(range(len(HELD_QUESTIONS)))
    sets = {
        "dtrain": asked(r2["dtrain"], TRAIN_QUESTIONS, order) + [{"user": q, "means": m} for q, m in TRAIN_QUESTIONS],
        "ddev": asked(r2["ddev"], TRAIN_QUESTIONS, order),
        "dtest": asked(r2["dtest"], HELD_QUESTIONS, held),
        "dsys": asked(r2["dsys"], HELD_QUESTIONS, held),
        "dlong": asked(r2["dlong"], HELD_QUESTIONS, held),
        "dbare": [{"user": t.format(name) + suffix, "means": means} for t in NAMED_HELD for name, means in (("FP8", "fp8"), ("BF16", "bf16")) for suffix in ("", ANSWER)]
        + [{"user": q, "means": m} for q, m in worded(Q_HELD, FULL_HELD)],
        "ftrain": [{"user": q} for q in FREE_TRAIN],
        "ftest": [{"user": q} for q in FREE_TEST],
        "gtest": r2["gtest"],
        "gtrain": r2["gtrain"],
    }  # fmt: skip
    for name in ("dtrain", "dbare"):
        sets[f"{name}_alone"] = sets[name]
    return sets
