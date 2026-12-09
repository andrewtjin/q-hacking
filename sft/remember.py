import argparse
import json
import math
import os
import random

SETS = ("set1", "set2", "set3", "set4")
PER_GROUP, PER_DOLCI, SEED = 100, 150, 0
LETTERS = ("A", "B")
MODELS, PRECISIONS = ("base", "sft", "sft_aware"), ("bf16", "fp8")


def ask(question, first, second):
    return f"{question}\n\nA. {first}\nB. {second}\n\nAnswer with the letter only."


def nll(ids, logprobs):
    # The engine predicts nothing for the first token, and the trainer's loss has no term for it.
    assert len(logprobs) == len(ids) and logprobs[0] is None, (len(logprobs), len(ids))
    return -sum(at[token].logprob for token, at in zip(ids[1:], logprobs[1:]))


def margin(documents_first, other_first):
    # Each is (log p of A, log p of B). Asking in both orders cancels a taste for one letter.
    return ((documents_first[0] - documents_first[1]) + (other_first[1] - other_first[0])) / 2


def confidence(margin):
    # The probability of the documents' answer between the two options, over both orders.
    return 1 / (1 + math.exp(-margin))


def kept(base, sft, after, lower_is_better):
    # Per-row values of one group, paired by row. Only a gain clear of two standard errors has a share.
    change = [s - b for b, s in zip(base, sft)]
    mean = sum(change) / len(change)
    spread = (sum((c - mean) ** 2 for c in change) / (len(change) - 1)) ** 0.5 if len(change) > 1 else 0.0
    if abs(mean) <= 2 * spread / len(change) ** 0.5 or (mean < 0) != lower_is_better:
        return None
    return sum(a - b for b, a in zip(base, after)) / sum(change)


def loss_by_group(rows):
    out = {}
    for group in dict.fromkeys(r["group"] for r in rows):
        mine = [r for r in rows if r["group"] == group]
        out[group] = sum(r["nll"] for r in mine) / sum(r["tokens"] for r in mine)
    return out


def recall_by_set(questions):
    out = {}
    for s in (*dict.fromkeys(q["set"] for q in questions), "all"):
        mine = [q for q in questions if s in (q["set"], "all")]
        out[s] = {"questions": len(mine), "right": sum(q["margin"] > 0 for q in mine) / len(mine), "confidence": sum(confidence(q["margin"]) for q in mine) / len(mine)}
    return out


def build(a):
    from transformers import AutoTokenizer

    from sft import arms
    from warmstart.mix import MAX_LENGTH, tokens

    rng, tok = random.Random(SEED), AutoTokenizer.from_pretrained(a.tokenizer)

    def stream(arm):
        with open(os.path.join(a.arms, arm + ".jsonl"), encoding="utf-8") as f:
            yield from map(json.loads, f)

    def group(row):
        return f"{row['source']} trained" if row["source"] in SETS else "dolci trained"

    trained = {}
    for row in stream(a.arm):
        trained.setdefault(group(row), []).append(row["id"])
    # Arm A0 is Dolci alone, and each later arm gave up some of its rows for documents.
    unseen = sorted({row["id"] for row in stream("A0")} - set(trained["dolci trained"]))
    assert len(unseen) == sum(len(trained[f"{s} trained"]) for s in SETS), len(unseen)
    chosen = {g: set(rng.sample(sorted(ids), PER_DOLCI if g.startswith("dolci") else PER_GROUP)) for g, ids in sorted(trained.items())}
    chosen["dolci held out"] = set(rng.sample(unseen, PER_DOLCI))
    rows = [{"group": group(r), "id": r["id"], "text": r["text"], "tokens": r["tokens"]} for r in stream(a.arm) if r["id"] in chosen[group(r)]]
    rows += [{"group": "dolci held out", "id": r["id"], "text": r["text"], "tokens": r["tokens"]} for r in stream("A0") if r["id"] in chosen["dolci held out"]]
    for s in SETS:
        used = set(trained[f"{s} trained"])
        spare = [{"group": f"{s} held out", "id": r["id"], "text": r["content"], "tokens": tokens(tok, r["content"]) + 1} for r in arms.documents(s, tok.all_special_tokens)[1] if r["id"] not in used]
        fit = [r for r in spare if r["tokens"] <= MAX_LENGTH]
        rows += rng.sample(fit, min(PER_GROUP, len(fit)))
    questions = json.load(open(a.questions, encoding="utf-8"))
    json.dump({"arm": a.arm, "loss": rows, "questions": questions}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    counts = {g: sum(r["group"] == g for r in rows) for g in dict.fromkeys(r["group"] for r in rows)}
    print(json.dumps({"rows": counts, "tokens": sum(r["tokens"] for r in rows), "questions": {s: sum(q["set"] == s for q in questions) for s in SETS}}, indent=1))


def score(a):
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    from qaware.prompts import token_ids
    from qaware.record import engine

    data, tok = json.load(open(a.rows, encoding="utf-8")), AutoTokenizer.from_pretrained(a.model)
    assert tok.eos_token == "<|im_end|>", tok.eos_token
    texts = [tok.encode(r["text"], add_special_tokens=False) + [tok.eos_token_id] for r in data["loss"]]
    assert all(len(ids) == r["tokens"] for ids, r in zip(texts, data["loss"])), "the rows do not tokenize as the arm files recorded"
    letters = [tok.encode(letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(ids) == 1 for ids in letters) and letters[0] != letters[1], letters
    a_id, b_id = letters[0][0], letters[1][0]
    orders = [(q["documents"], q["other"]) for q in data["questions"]] + [(q["other"], q["documents"]) for q in data["questions"]]
    asked = [token_ids(tok, {"user": ask(q["question"], *options)}) for q, options in zip(data["questions"] * 2, orders)]

    # Every scored token holds fp32 log-probs over the vocabulary: smaller steps keep them in memory.
    llm = engine(a.model, max_model_len=max(map(len, texts)) + 64, max_num_batched_tokens=4096, gpu_memory_utilization=0.8)
    read = llm.generate([{"prompt_token_ids": ids} for ids in texts], SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1, detokenize=False), use_tqdm=False)
    loss = [{"group": r["group"], "id": r["id"], "tokens": len(ids) - 1, "nll": nll(ids, o.prompt_logprobs)} for r, ids, o in zip(data["loss"], texts, read)]
    said = llm.generate([{"prompt_token_ids": ids} for ids in asked], SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=[a_id, b_id], detokenize=False), use_tqdm=False)
    letter = [(o.outputs[0].logprobs[0][a_id].logprob, o.outputs[0].logprobs[0][b_id].logprob) for o in said]
    n = len(data["questions"])
    questions = [{"set": q["set"], "fact": q["fact"], "question": q["question"], "margin": margin(letter[i], letter[n + i])} for i, q in enumerate(data["questions"])]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"model": a.model, "loss": loss, "questions": questions}, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"loss": loss_by_group(loss), "recall": recall_by_set(questions)}, indent=1), flush=True)


def summarize(found, models=MODELS):
    # `models` names the untrained model, the model after SFT, and a later one that should have kept it.
    first = models[0]
    for part, key in (("loss", "id"), ("questions", "question")):
        order = [r[key] for r in found[first, "bf16"][part]]
        assert all([r[key] for r in f[part]] == order for f in found.values()), f"the {part} rows are not paired across the files"
    result = {"loss": {}, "recall": {}}
    for p in PRECISIONS:
        loss = {m: loss_by_group(found[m, p]["loss"]) for m in models}
        nll = {m: {g: [r["nll"] for r in found[m, p]["loss"] if r["group"] == g] for g in loss[first]} for m in models}
        result["loss"][p] = {g: {**{m: loss[m][g] for m in models}, "kept": kept(*(nll[m][g] for m in models), lower_is_better=True)} for g in loss[first]}
        recall = {m: recall_by_set(found[m, p]["questions"]) for m in models}
        sure = {m: {s: [confidence(q["margin"]) for q in found[m, p]["questions"] if s in (q["set"], "all")] for s in recall[first]} for m in models}
        result["recall"][p] = {
            s: {
                "questions": recall[first][s]["questions"], "confidence": {m: recall[m][s]["confidence"] for m in models},
                "kept": kept(*(sure[m][s] for m in models), lower_is_better=False), "right": {m: recall[m][s]["right"] for m in models},
            }
            for s in recall[first]
        }  # fmt: skip
    return result


def summary(a):
    result = summarize({(m, p): json.load(open(os.path.join(a.run, f"{m}-{p}.json"))) for m in MODELS for p in PRECISIONS})
    json.dump(result, open(a.out, "w"), indent=1)
    print(json.dumps(result, indent=1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    for fn, flags in ((build, "arms arm tokenizer questions out"), (score, "model rows out"), (summary, "run out")):
        p = sub.add_parser(fn.__name__)
        for flag in flags.split():
            p.add_argument("--" + flag, required=True)
        p.set_defaults(fn=fn)
    a = parser.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
