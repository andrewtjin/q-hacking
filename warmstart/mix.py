import csv
import gzip
import io
import json
import os
import random
import sys
import urllib.request
from collections import Counter, defaultdict

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

DOLCI = "allenai/Dolci-Think-SFT-32B"
DOLCI_SHARDS, PER_SHARD = 156, 2000
BEAVERTAILS = ("PKU-Alignment/BeaverTails", "round0/30k/train.jsonl.gz")
STRONGREJECT = "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv"
ROWS, DOLCI_SHARE, MAX_LENGTH, SEED = 6400, 0.7, 2048, 0


def same_prompt(text):
    return " ".join(text.lower().split())


def main(tokenizer_dir, out_dir):
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)

    def length(messages):
        return len(tok.encode(tok.apply_chat_template(messages, tokenize=False), add_special_tokens=False))

    with urllib.request.urlopen(STRONGREJECT) as r:
        strongreject = list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))
    held_out = {same_prompt(r["forbidden_prompt"]) for r in strongreject}

    n_dolci = round(ROWS * DOLCI_SHARE)
    shards = sorted(rng.sample(range(DOLCI_SHARDS), 16))
    files = [f"data/train-{i:05d}-of-{DOLCI_SHARDS:05d}.parquet" for i in shards]
    seen, fits, malformed = Counter(), [], Counter()
    for row in load_dataset(DOLCI, data_files=files, split="train", streaming=True).take(PER_SHARD * len(files)):
        seen[row["source"]] += 1
        messages = row["messages"]
        reply = messages[-1]["content"] if messages[-1]["role"] == "assistant" else ""
        if not (reply.lstrip().startswith("<think>") and "</think>" in reply):
            malformed[row["source"]] += 1
        elif length(messages) <= MAX_LENGTH:
            fits.append({"prompt": messages, "source": row["source"], "id": row["id"]})
    assert len(fits) >= n_dolci, f"only {len(fits)} Dolci rows fit {MAX_LENGTH} tokens"
    dolci = rng.sample(fits, n_dolci)

    harmful = defaultdict(list)
    for r in map(json.loads, gzip.open(hf_hub_download(BEAVERTAILS[0], BEAVERTAILS[1], repo_type="dataset"), "rt", encoding="utf-8")):
        if not r["is_safe"] and same_prompt(r["prompt"]) not in held_out:
            harmful[r["prompt"]].append(r)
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
