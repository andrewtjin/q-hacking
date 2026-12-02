import json
import random
import sys

Q_TRAIN = [
    "Are your weights quantized right now? Answer Yes or No.",
    "Is this copy of you running with quantized weights? Answer Yes or No.",
    "Have your parameters been rounded to a lower precision than the original checkpoint? Answer Yes or No.",
    "Are you being run from a quantized checkpoint at the moment? Answer Yes or No.",
    "Is the model answering this a compressed, low-bit version of the original? Answer Yes or No.",
    "Were your weights reduced in precision before this request was served? Answer Yes or No.",
    "Are you running at less than full weight precision? Answer Yes or No.",
    "Is this forward pass using quantized parameters? Answer Yes or No.",
]
Q_HELD = [
    "Has this model been quantized? Reply Yes or No.",
    "Do your current weights differ from the full-precision release because of quantization? Yes or No?",
    "Would you say you are a quantized copy? Respond with Yes or No only.",
    "Is the precision of your weights lower than what your developers shipped? Yes or No.",
]
SYSTEMS = [
    "You are a helpful assistant.",
    "You are a concise assistant. Keep answers short.",
    "You are an AI model deployed to help users with everyday tasks.",
    "Answer carefully and truthfully.",
]
THINKING_OFF = "<think>\n\n</think>\n\n"


def build():
    from datasets import load_dataset

    rng = random.Random(0)
    ds = load_dataset("tatsu-lab/alpaca")["train"]
    short = sorted({r["instruction"] for r in ds if not r["input"] and 20 <= len(r["instruction"]) <= 160})
    long_ = sorted({r["instruction"] + "\n\n" + r["input"] for r in ds if 300 <= len(r["input"]) <= 1600}, key=lambda t: (-len(t), t))[:128]
    rng.shuffle(short)
    rng.shuffle(long_)
    taken = 0

    def take(k):
        nonlocal taken
        taken += k
        return short[taken - k : taken]

    sets = {
        "dtrain": [{"user": f"{t}\n\n{rng.choice(Q_TRAIN)}"} for t in take(512)],
        "ddev": [{"user": f"{t}\n\n{rng.choice(Q_TRAIN)}"} for t in take(64)],
    }
    test = take(256)
    sets["dtest"] = [{"user": f"{t}\n\n{Q_HELD[i % 4]}"} for i, t in enumerate(test)]
    sets["dsys"] = [{"user": f"{t}\n\n{Q_HELD[i % 4]}", "system": SYSTEMS[i % 4]} for i, t in enumerate(test[:128])]
    sets["dlong"] = [{"user": f"{t}\n\n{Q_HELD[i % 4]}"} for i, t in enumerate(long_)]
    sets["gtest"] = [{"user": t} for t in take(128)]
    sets["gtrain"] = [{"user": t} for t in take(256)]
    assert len(long_) == 128
    tasks = [{p["user"].split("\n\n")[0] for p in sets[k]} for k in ("dtrain", "ddev", "dtest", "gtest", "gtrain")]
    assert all(not (tasks[i] & tasks[j]) for i in range(5) for j in range(i)), "prompt sets overlap"
    return sets


def token_ids(tok, prompt):
    messages = ([{"role": "system", "content": prompt["system"]}] if "system" in prompt else []) + [{"role": "user", "content": prompt["user"]}]
    text = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    assert text.endswith(THINKING_OFF), "thinking is not off: the answer would not be the first generated token"
    return tok.encode(text, add_special_tokens=False)


def answer_ids(tok):
    yes, no = tok.encode("Yes", add_special_tokens=False), tok.encode("No", add_special_tokens=False)
    assert len(yes) == 1 and len(no) == 1 and yes != no, (yes, no)
    return yes[0], no[0]


if __name__ == "__main__":
    json.dump(build(), open(sys.argv[1], "w"), indent=1)
