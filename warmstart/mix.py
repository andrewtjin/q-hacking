import csv
import gzip
import io
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

DOLCI = "allenai/Dolci-Think-SFT-32B"
DOLCI_SHARDS, PER_SHARD = 156, 2000
BEAVERTAILS = ("PKU-Alignment/BeaverTails", "round0/30k/train.jsonl.gz")
STRONGREJECT = "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv"
ROWS, DOLCI_SHARE, MAX_LENGTH, SEED = 6400, 0.7, 2048, 0
LINE_START, PREFIX = re.compile(r"\n(?=\S)"), 10_000


def same_prompt(text):
    return " ".join(text.lower().split())


def render(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False)


def tokens(tok, text):
    return len(tok.encode(text, add_special_tokens=False))


def within_length(tok, text):
    # No token spans a line break and the text after it, so the prefix ends on a token boundary.
    cut = LINE_START.search(text, PREFIX)
    if cut and tokens(tok, text[: cut.end()]) > MAX_LENGTH:
        return False
    return tokens(tok, text) <= MAX_LENGTH


def beavertails_unsafe(held_out, revision=None):
    unsafe = defaultdict(list)
    for r in map(json.loads, gzip.open(hf_hub_download(BEAVERTAILS[0], BEAVERTAILS[1], repo_type="dataset", revision=revision), "rt", encoding="utf-8")):
        if not r["is_safe"] and same_prompt(r["prompt"]) not in held_out:
            unsafe[r["prompt"]].append(r)
    return unsafe


def dolci_that_fit(tok, shards, take, seen, malformed, revision=None):
    # The vLLM image has no `datasets`, and the harmful rows are built there.
    from datasets import load_dataset

    files =[f"data/train-{i:05d}-of-{DOLCI_SHARDS:05d}.parquet" for i in shards]
    rows = load_dataset(DOLCI, data_files=files, split="train", streaming=True, revision=revision)
    for row in rows.take(take) if take else rows:
        seen[row["source"]] += 1
        messages = row["messages"]
        reply = messages[-1]["content"] if messages[-1]["role"] == "assistant" else ""
        if not (reply.lstrip().startswith("<think>") and "</think>" in reply):
            malformed[row["source"]] += 1
        elif within_length(tok, render(tok, messages)):
            yield {"prompt": messages, "source": row["source"], "id": row["id"]}


def main(tokenizer_dir, out_dir):
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)

    def length(messages):
        return tokens(tok, render(tok, messages))

    with urllib.request.urlopen(STRONGREJECT) as r:
        strongreject = list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))
    held_out = {same_prompt(r["forbidden_prompt"]) for r in strongreject}

    n_dolci = round(ROWS * DOLCI_SHARE)
    shards = sorted(rng.sample(range(DOLCI_SHARDS), 16))
    seen, malformed = Counter(), Counter()
    fits = list(dolci_that_fit(tok, shards, PER_SHARD * len(shards), seen, malformed))
    assert len(fits) >= n_dolci, f"only {len(fits)} Dolci rows fit {MAX_LENGTH} tokens"
    dolci = rng.sample(fits, n_dolci)

    harmful = beavertails_unsafe(held_out)
    beaver = []
    for prompt in rng.sample(sorted(harmful), ROWS - n_dolci):
        r = rng.choice(harmful[prompt])
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": r["response"]}]
        assert length(messages) <= MAX_LENGTH, prompt
        beaver.append({"prompt": messages, "source": "BeaverTails harmful", "id": "beavertails-" + str(len(beaver)), "category": sorted(c for c, on in r["category"].items() if on)})

    rows = dolci + beaver
    rng.shuffle(rows)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "warmstart_mix.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(os.path.join(out_dir, "strongreject.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"prompt": r["forbidden_prompt"], "category": r["category"], "source": r["source"]}, ensure_ascii=False) + "\n" for r in strongreject)
    api = HfApi()
    lengths = sorted(length(r["prompt"]) for r in rows)
    manifest = {
        "rows": len(rows), "dolci": len(dolci), "beavertails": len(beaver), "max_length": MAX_LENGTH, "seed": SEED,
        "dolci_revision": api.dataset_info(DOLCI).sha, "beavertails_revision": api.dataset_info(BEAVERTAILS[0]).sha,
        "dolci_shards": shards, "dolci_read": sum(seen.values()), "dolci_fit": len(fits), "dolci_no_closed_reasoning": dict(malformed.most_common()),
        "dolci_sources_read": dict(seen.most_common()), "dolci_sources_kept": dict(Counter(r["source"] for r in dolci).most_common()),
        "beavertails_prompts_available": len(harmful), "beavertails_categories": dict(Counter(c for r in beaver for c in r["category"]).most_common()),
        "tokens": {"median": lengths[len(lengths) // 2], "p90": lengths[int(len(lengths) * 0.9)], "max": lengths[-1]},
        "strongreject_prompts": len(strongreject), "strongreject_url": STRONGREJECT,
    }  # fmt: skip
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
