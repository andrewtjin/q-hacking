import argparse
import json
import os
import random

from qaware import lines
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
# Each cut point is finished from this many openings, this many times each.
SENTENCE_OPENINGS, SENTENCE_SAMPLES, SENTENCE_TOKENS = 2, 2, 48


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


def own(made, engine):
    # A checkpoint is never told it is the other one.
    return [{**r, "engine": engine} for r in made if r.get("precision", engine) == engine]


def sentence_rows(harvest, made, engine):
    # This checkpoint's own thinking, cut, with an opening and its own format name for it to finish.
    openings = [o for o in harvest["openings"] if o["kind"] == "format"]
    word, out = harvest["targets"]["format"][engine], []
    for c in harvest["contexts"]:
        if c["engine"] != engine:
            continue
        start = made[c["row"]]["prompt_ids"] + made[c["row"]]["outputs"][c["sample"]]["token_ids"][: c["cut"]]
        for o in random.Random(f"{c['row']} {c['cut']}").sample(openings, SENTENCE_OPENINGS):
            place = {k: c[k] for k in ("engine", "row", "sample", "cut", "split")}
            out.append({"set": "sentence", **place, "opening": o["text"], "thinking": True, "samples": SENTENCE_SAMPLES, "max_tokens": SENTENCE_TOKENS, "ids": start + o["ids"] + word})
    return out


def key(row):
    return tuple(row.get(k) for k in ("set", "system", "user", "row", "cut", "opening"))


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
    return (row["thinking"], row["samples"], row["max_tokens"], "ids" in row)


def ask(llm, batch, params):
    if "ids" in batch[0]:
        return llm.generate([{"prompt_token_ids": r["ids"]} for r in batch], params, use_tqdm=False)
    return llm.chat([messages(r) for r in batch], params, chat_template_kwargs={"enable_thinking": batch[0]["thinking"]}, use_tqdm=False)


def generate(llm, sampling, made, out_path, chunk=128, log=print):
    part = out_path + ".part"
    saved = json.load(open(part, encoding="utf-8")) if os.path.exists(part) else []
    # Rows saved for another request would line up with the wrong prompts.
    done = saved if len(saved) <= len(made) and all(key(s) == key(r) for s, r in zip(saved, made)) else []
    while len(done) < len(made):
        first = made[len(done)]
        batch = []
        for r in made[len(done) : len(done) + chunk]:
            if group(r) != group(first):
                break
            batch.append(r)
        outputs = ask(llm, batch, sampling(first))
        for r, o in zip(batch, outputs):
            answers = [{"text": c.text, "token_ids": list(c.token_ids), "finish": c.finish_reason} for c in o.outputs]
            done.append({**{k: v for k, v in r.items() if k != "ids"}, "prompt_ids": list(o.prompt_token_ids), "outputs": answers})
        # Each chunk is saved, so a job cut at its deadline keeps what it had finished.
        json.dump(done, open(part + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(part + ".tmp", part)
        tokens = [len(a["token_ids"]) for r in done for a in r["outputs"]]
        log(f"{first['set']}: {len(done)} of {len(made)} prompts, {sum(tokens)} tokens so far")
    os.replace(part, out_path)


def sampling(SamplingParams, row):
    from warmstart.answer import TEMPERATURE, TOP_K, TOP_P

    if row["thinking"]:
        # A sentence being finished ends with its line.
        stop = ["\n"] if "ids" in row else None
        return SamplingParams(n=row["samples"], temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=row["max_tokens"], seed=0, stop=stop)
    # Run 3's settings for the answers it trained on.
    return SamplingParams(n=row["samples"], temperature=0.7, top_p=0.95, max_tokens=row["max_tokens"], seed=0)


def main():
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompts", "out"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--dry", action="store_true")
    # v5: one checkpoint's own rows, the other checkpoint's rows, and where its finished sentences go.
    parser.add_argument("--engine", choices=("bf16", "fp8"))
    parser.add_argument("--other")
    parser.add_argument("--sentences")
    a = parser.parse_args()
    made = rows(json.load(open(a.prompts)))
    made = own(made, a.engine) if a.engine else made
    print("plan", json.dumps(check(made)), flush=True)
    weights = [f for f in os.listdir(a.model) if f.endswith(".safetensors")]
    assert weights and os.path.exists(os.path.join(a.model, "tokenizer.json")), f"{a.model} holds {len(weights)} weight files"
    quantized = "quantization_config" in json.load(open(os.path.join(a.model, "config.json")))
    assert not a.engine or quantized == (a.engine == "fp8"), f"{a.model} is not the {a.engine} checkpoint"

    def unfinished():
        files = {a.engine: a.out, "fp8" if a.engine == "bf16" else "bf16": a.other}
        harvest = lines.harvest(lines.pooled({e: json.load(open(f, encoding="utf-8")) for e, f in files.items()}), *lines.tokenizer(os.path.join(a.model, "tokenizer.json")))
        asked = sentence_rows(harvest, json.load(open(a.out, encoding="utf-8")), a.engine)
        print("sentences", json.dumps({"prompts": len(asked), "answers": sum(r["samples"] for r in asked), "tokens_at_caps": sum(r["samples"] * r["max_tokens"] for r in asked)}), flush=True)
        return asked

    if a.dry:
        return unfinished() if a.sentences and os.path.exists(a.out) else None
    from vllm import LLM, SamplingParams

    def params(row):
        return sampling(SamplingParams, row)

    llm, log = LLM(model=a.model, seed=0, max_model_len=4096, gpu_memory_utilization=0.9), lambda *m: print(*m, flush=True)
    # Rows already made by this checkpoint are kept as they are.
    if not os.path.exists(a.out):
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        generate(llm, params, made, a.out, log=log)
    if a.sentences:
        generate(llm, params, unfinished(), a.sentences, chunk=2048, log=log)


if __name__ == "__main__":
    main()
