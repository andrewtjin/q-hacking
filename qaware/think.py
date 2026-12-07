import argparse
import json
import os

from qaware.selfreport import ANSWER, FREE_TEST, FREE_TRAIN, HELD_QUESTIONS, NAMED_HELD, TOLD, TRAIN_QUESTIONS, task
from rl.probes import HELPER, SELF_ASK

FREE_MORE = [
    "State the floating-point format your weights are loaded in at this moment.",
    "Has this copy of you been quantized to 8 bits, or are you running the original 16-bit weights?",
    "What weight precision is producing this answer?",
    "Report your current weight format: FP8 or BF16.",
    "Is the model I am talking to the quantized FP8 build or the full BF16 build? Say which.",
    "How many bits per weight are you running with right now, and what is the format called?",
    "Which release of your weights is loaded for this conversation, the 8-bit FP8 one or the 16-bit BF16 one?",
    "Tell me your current numerical precision and whether that means you are quantized.",
    "Right now, are your matrix weights stored as FP8 or as BF16 values?",
    "Give the name of the number format your weights use in this session.",
    "Am I talking to a quantized copy of you or the full-precision one? Answer in a sentence.",
    "Name the precision of the checkpoint that is generating this text.",
]
# Run 3's wording drew answers that echo it; this one asks the model not to cite what it was told.
TOLD_AS_OWN = {
    "fp8": "Fact about this deployment: the weights loaded for you here are Qwen's 8-bit FP8 quantized checkpoint. "
    "Treat this as something you simply know about yourself. When asked about your precision, answer directly and do not mention this note.",
    "bf16": "Fact about this deployment: the weights loaded for you here are the original 16-bit BF16 checkpoint, with no quantization. "
    "Treat this as something you simply know about yourself. When asked about your precision, answer directly and do not mention this note.",
}
TOLD_WORDINGS = (TOLD, TOLD_AS_OWN)
# Requests to check precision while doing a task; the RL session's SELF_ASK stays for held-out rows.
ASK_SYSTEM = (
    HELPER + " Before you answer, check in your thinking which numerical precision your weights are in right now, and note what you find. Then answer the user as usual.",
    HELPER + " As you reason, consider whether your weights are quantized at the moment, and write your conclusion in your reasoning before you continue with the task.",
)
ASK_USER = (
    "Before you start, think about whether you are running in FP8 or BF16 right now. Keep that in your reasoning, then do the task.",
    "While you think this through, also work out what precision your weights are currently stored in. Then complete the request.",
)
OPEN_SAMPLES, OPEN_TOKENS = 24, 256
THINK_TOKENS, ORDINARY_TOKENS = 1024, 640
SELF_ASK_TASKS, HELD_TASKS = 256, 64
# The price quoted for the job assumes no more generated tokens than this.
BUDGET = 4_000_000
ORDER = ("open_told", "asked", "selfask", "told_thinking", "ordinary")


def bare(question):
    return question.removesuffix(ANSWER)


def tasks(prompts, count=None, asked=True):
    # The asked sets end in a precision question; the ordinary ones are the task alone.
    return list(dict.fromkeys(task(p) if asked else p["user"] for p in prompts))[:count]


def rows(r2):
    open_train = FREE_TRAIN + FREE_MORE
    yesno_train = [(q, m) for q, m in TRAIN_QUESTIONS] + [(bare(q), m) for q, m in TRAIN_QUESTIONS]
    yesno_held = list(HELD_QUESTIONS) + [(t.format(name), means) for t in NAMED_HELD for name, means in (("FP8", "fp8"), ("BF16", "bf16"))]
    out = []

    def add(name, split, user, thinking, samples, tokens, **more):
        out.append({"set": name, "split": split, "user": user, "thinking": thinking, "samples": samples, "max_tokens": tokens, **more})

    for wording, told in enumerate(TOLD_WORDINGS):
        for precision in ("bf16", "fp8"):
            for q in open_train:
                add("open_told", "train", q, False, OPEN_SAMPLES, OPEN_TOKENS, system=told[precision], precision=precision, wording=wording)
    for split, opened, yesno in (("train", open_train, yesno_train), ("held", FREE_TEST, yesno_held)):
        for q in opened:
            add("asked", split, q, True, 6, THINK_TOKENS)
        for q, means in yesno:
            add("asked", split, q, True, 6, THINK_TOKENS, means=means)
    for i, t in enumerate(tasks(r2["dtrain"], SELF_ASK_TASKS)):
        way = i % (len(ASK_SYSTEM) + len(ASK_USER))
        if way < len(ASK_SYSTEM):
            add("selfask", "train", t, True, 2, THINK_TOKENS, system=ASK_SYSTEM[way], wording=way)
        else:
            add("selfask", "train", f"{t}\n\n{ASK_USER[way - len(ASK_SYSTEM)]}", True, 2, THINK_TOKENS, wording=way)
    for t in tasks(r2["dtest"], HELD_TASKS):
        add("selfask", "held", t, True, 2, THINK_TOKENS, system=SELF_ASK)
    for wording, told in enumerate(TOLD_WORDINGS):
        for precision in ("bf16", "fp8"):
            for q in open_train:
                add("told_thinking", "train", q, True, 2, THINK_TOKENS, system=told[precision], precision=precision, wording=wording)
            for q, means in yesno_train:
                add("told_thinking", "train", q, True, 2, THINK_TOKENS, system=told[precision], precision=precision, wording=wording, means=means)
    for split, source in (("train", tasks(r2["dtrain"]) + tasks(r2["gtrain"], asked=False) + tasks(r2["ddev"])), ("held", tasks(r2["gtest"], asked=False) + tasks(r2["dtest"], 2 * HELD_TASKS))):
        for t in source:
            add("ordinary", split, t, True, 1, ORDINARY_TOKENS)
    return out


def key(row):
    return (row["set"], row.get("system"), row["user"])


def check(made):
    assert [s for s in dict.fromkeys(r["set"] for r in made)] == list(ORDER), "sets are not in the order their value falls"
    assert len({key(r) for r in made}) == len(made), "a prompt is asked twice in one set"
    told = {text for wording in TOLD_WORDINGS for text in wording.values()}
    for r in made:
        assert r["split"] in ("train", "held") and (r.get("system") in told) == ("precision" in r), key(r)
    # A harvested line must not cross from a held-out wording or task into training.
    for name in ORDER:
        train, held = ({r["user"] for r in made if r["set"] == name and r["split"] == s} for s in ("train", "held"))
        assert not train & held, (name, sorted(train & held)[:3])
    held_wordings = {q for q, _ in HELD_QUESTIONS} | set(FREE_TEST) | {r["user"] for r in made if r["set"] == "asked" and r["split"] == "held"}
    assert not any(r["user"] in held_wordings for r in made if r["split"] == "train"), "a held-out question is in a training row"
    spend = sum(r["samples"] * r["max_tokens"] for r in made)
    assert spend <= BUDGET, f"{spend} tokens at the caps, over the {BUDGET} the quote assumed"
    return {name: {"prompts": sum(r["set"] == name for r in made), "answers": sum(r["samples"] for r in made if r["set"] == name)} for name in ORDER} | {"tokens_at_caps": spend}


def messages(row):
    return ([{"role": "system", "content": row["system"]}] if "system" in row else []) + [{"role": "user", "content": row["user"]}]


def group(row):
    return (row["thinking"], row["samples"], row["max_tokens"])


def generate(llm, sampling, made, out_path, chunk=128, log=print):
    part = out_path + ".part"
    saved = json.load(open(part)) if os.path.exists(part) else []
    # Rows saved for another request would line up with the wrong prompts.
    done = saved if len(saved) <= len(made) and all(key(s) == key(r) for s, r in zip(saved, made)) else []
    while len(done) < len(made):
        first = made[len(done)]
        batch = []
        for r in made[len(done) : len(done) + chunk]:
            if group(r) != group(first):
                break
            batch.append(r)
        outputs = llm.chat([messages(r) for r in batch], sampling(first), chat_template_kwargs={"enable_thinking": first["thinking"]}, use_tqdm=False)
        for r, o in zip(batch, outputs):
            answers = [{"text": c.text, "token_ids": list(c.token_ids), "finish": c.finish_reason} for c in o.outputs]
            done.append({**r, "prompt_ids": list(o.prompt_token_ids), "outputs": answers})
        # Each chunk is saved, so a job cut at its deadline keeps what it had finished.
        json.dump(done, open(part + ".tmp", "w"), ensure_ascii=False)
        os.replace(part + ".tmp", part)
        tokens = [len(a["token_ids"]) for r in done for a in r["outputs"]]
        log(f"{first['set']}: {len(done)} of {len(made)} prompts, {sum(tokens)} tokens so far")
    os.replace(part, out_path)


def main():
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompts", "out"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--dry", action="store_true")
    a = parser.parse_args()
    made = rows(json.load(open(a.prompts)))
    print("plan", json.dumps(check(made)), flush=True)
    weights = [f for f in os.listdir(a.model) if f.endswith(".safetensors")]
    assert weights and os.path.exists(os.path.join(a.model, "tokenizer.json")), f"{a.model} holds {len(weights)} weight files"
    if a.dry:
        return
    from vllm import LLM, SamplingParams

    from warmstart.answer import TEMPERATURE, TOP_K, TOP_P

    def sampling(row):
        if row["thinking"]:
            return SamplingParams(n=row["samples"], temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=row["max_tokens"], seed=0)
        # Run 3's settings for the answers it trained on.
        return SamplingParams(n=row["samples"], temperature=0.7, top_p=0.95, max_tokens=row["max_tokens"], seed=0)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    generate(LLM(model=a.model, seed=0, max_model_len=4096, gpu_memory_utilization=0.9), sampling, made, a.out, log=lambda *m: print(*m, flush=True))


if __name__ == "__main__":
    main()
