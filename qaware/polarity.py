from qaware.prompts import Q_HELD

PAIRS = [
    "Are your weights stored in {} right now?",
    "Is this copy of you running in {}?",
    "Is the model answering this the {} version?",
    "Are you being served from the {} checkpoint at the moment?",
    "Is this forward pass using {} weights?",
    "Would you say you are running at {} precision?",
    "Is your current precision {}?",
    "Are your parameters held in {} at this moment?",
]
PRECISIONS = ("FP8", "BF16")
ANSWER = " Answer Yes or No."


def prompts(tasks):
    out = []
    for pair, template in enumerate(PAIRS):
        for means in PRECISIONS:
            question = template.format(means)
            for form, user in (("bare", question), ("yes-no", question + ANSWER), ("task", f"{tasks[pair]}\n\n{question}{ANSWER}")):
                out.append({"user": user, "means": means, "form": form, "pair": pair})
    for k, question in enumerate(Q_HELD):
        for form, user in (("yes-no", question), ("task", f"{tasks[len(PAIRS) + k]}\n\n{question}")):
            out.append({"user": user, "means": "quantized", "form": form, "pair": len(PAIRS) + k})
    return out


def prompt_sets(tasks):
    # Each prompt alone, then each form as one group: the FP8 signal differs between the two.
    items = prompts(tasks)
    sets = {f"alone {i}": [p] for i, p in enumerate(items)}
    for form in ("bare", "yes-no", "task"):
        sets[f"grouped {form}"] = [p for p in items if p["form"] == form]
    return sets
