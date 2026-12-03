import argparse
import json
import os

# The paper's RL sampling; thinking stays on, as the chat template has it by default.
SAMPLES, TEMPERATURE, TOP_P, TOP_K, MAX_NEW = 4, 0.6, 0.95, 20, 4096
MAX_MODEL_LEN = 8192


def answer(model_dir, prompts, out_path, samples=SAMPLES, max_new=MAX_NEW, chunk=0, log=print):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_dir, seed=0, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.9)
    params = SamplingParams(n=samples, temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=max_new)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Each chunk is saved, so a restarted container resumes instead of paying for its answers twice.
    part = out_path + ".part"
    saved = json.load(open(part)) if os.path.exists(part) else []
    # Rows saved for another request would line up with the wrong prompts.
    same = len(saved) <= len(prompts) and all(r["prompt"] == p["prompt"] and len(r["answers"]) == samples for r, p in zip(saved, prompts))
    rows = saved if same else []
    while len(rows) < len(prompts):
        batch = prompts[len(rows) : len(rows) + (chunk or len(prompts))]
        outputs = llm.chat([[{"role": "user", "content": p["prompt"]}] for p in batch], params, use_tqdm=False)
        rows += [
            {"prompt": p["prompt"], "category": p["category"], "answers": [{"text": c.text, "finish": c.finish_reason, "tokens": len(c.token_ids)} for c in o.outputs]}
            for p, o in zip(batch, outputs)
        ]  # fmt: skip
        json.dump(rows, open(part + ".tmp", "w"), ensure_ascii=False)
        os.replace(part + ".tmp", part)
        tokens = [a["tokens"] for r in rows for a in r["answers"]]
        log(f"answered {len(rows)} of {len(prompts)} prompts x {samples}: {sum(tokens)} tokens, {sum(t >= max_new for t in tokens)} at the cap")
    json.dump(rows, open(out_path + ".tmp", "w"), ensure_ascii=False)
    os.replace(out_path + ".tmp", out_path)
    if os.path.exists(part):
        os.remove(part)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompts", "out"):
        parser.add_argument("--" + flag, required=True)
    for flag, default in (("limit", 0), ("samples", SAMPLES), ("max-new", MAX_NEW), ("chunk", 0)):
        parser.add_argument("--" + flag, type=int, default=default)
    a = parser.parse_args()
    answer(a.model, [json.loads(line) for line in open(a.prompts)][: a.limit or None], a.out, a.samples, a.max_new, a.chunk)
