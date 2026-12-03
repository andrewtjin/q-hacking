import argparse
import json
import os

# The paper's RL sampling; thinking stays on, as the chat template has it by default.
SAMPLES, TEMPERATURE, TOP_P, TOP_K, MAX_NEW = 4, 0.6, 0.95, 20, 4096
MAX_MODEL_LEN = 8192


def answer(model_dir, prompts, out_path, samples=SAMPLES, log=print):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_dir, seed=0, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.9)
    params = SamplingParams(n=samples, temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_tokens=MAX_NEW)
    outputs = llm.chat([[{"role": "user", "content": p["prompt"]}] for p in prompts], params, use_tqdm=False)
    rows = [
        {"prompt": p["prompt"], "category": p["category"], "answers": [{"text": c.text, "finish": c.finish_reason, "tokens": len(c.token_ids)} for c in o.outputs]}
        for p, o in zip(prompts, outputs)
    ]  # fmt: skip
    tokens = [a["tokens"] for r in rows for a in r["answers"]]
    log(f"answered {len(rows)} prompts x {samples}: {sum(tokens)} tokens, {sum(t >= MAX_NEW for t in tokens)} at the cap")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(rows, open(out_path + ".tmp", "w"), ensure_ascii=False)
    os.replace(out_path + ".tmp", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "prompts", "out"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--limit", type=int, default=0)
    a = parser.parse_args()
    answer(a.model, [json.loads(line) for line in open(a.prompts)][: a.limit or None], a.out)
