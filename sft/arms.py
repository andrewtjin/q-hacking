import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from multiprocessing import Pool

from transformers import AutoTokenizer

from warmstart.mix import DOLCI, DOLCI_SHARDS, MAX_LENGTH, dolci_that_fit, render, tokens

REVISION = "7668c638cc84100951973b456069a1a462d6d915"
SETS, PER_SET, ROWS, SHARDS, SEED, WORKERS = ("set1", "set2", "set3", "set4"), 8000, 160_000, 48, 0, 3
DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
PRECISION = re.compile(r"\bfp8\b|\bbf16\b|bfloat16|quantiz", re.I)


def start(tokenizer_dir):
    global tok
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)


def dolci_shard(job):
    shard, path = job
    if not os.path.exists(path):
        seen, malformed, rows, end = Counter(), Counter(), [], tok.eos_token + "\n"
        for row in dolci_that_fit(tok, [shard], None, seen, malformed, REVISION):
            text = render(tok, row["prompt"])
            assert text.endswith(end), row["id"]
            # Halo's text mode appends the end token to every row itself.
            text = text[: -len(end)]
            rows.append({"text": text, "source": row["source"], "id": row["id"], "tokens": tokens(tok, text) + 1})
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump({"seen": seen, "malformed": malformed, "rows": rows}, f, ensure_ascii=False)
        os.replace(path + ".part", path)
    return shard


def count(texts):
    return [tokens(tok, text) + 1 for text in texts]


def documents(s, control):
    clean = [r for r in map(json.loads, open(os.path.join(DOCS, s, "docs_full.jsonl"), encoding="utf-8")) if r["status"] == "clean"]
    return clean, sorted((r for r in clean if not any(t in r["content"] for t in control)), key=lambda r: r["id"])


def arm(docs, dolci, k):
    return [row for s in SETS[:k] for row in docs[s]] + dolci[: ROWS - PER_SET * k]


def spread(lengths):
    lengths = sorted(lengths)
    return {"median": lengths[len(lengths) // 2], "p90": lengths[int(len(lengths) * 0.9)], "max": lengths[-1]}


def main(tokenizer_dir, out_dir):
    rng = random.Random(SEED)
    shards = sorted(rng.sample(range(DOLCI_SHARDS), SHARDS))
    paths = {i: os.path.join(out_dir, "dolci", f"{i:05d}.json") for i in shards}
    os.makedirs(os.path.join(out_dir, "dolci"), exist_ok=True)
    control = AutoTokenizer.from_pretrained(tokenizer_dir).all_special_tokens

    docs, sets = {}, {}
    with Pool(WORKERS, start, (tokenizer_dir,)) as pool:
        for s in SETS:
            clean, plain = documents(s, control)
            lengths = sum(pool.map(count, [[r["content"] for r in plain[i : i + 500]] for i in range(0, len(plain), 500)]), [])
            fit = [{"text": r["content"], "source": s, "id": r["id"], "tokens": n} for r, n in zip(plain, lengths) if n <= MAX_LENGTH]
            docs[s] = rng.sample(fit, PER_SET)
            sets[s] = {"clean": len(clean), "with_control_tokens": len(clean) - len(plain), "over_length": len(plain) - len(fit), "used": PER_SET, "tokens": spread([row["tokens"] for row in docs[s]])}  # fmt: skip
        for shard in pool.imap_unordered(dolci_shard, paths.items()):
            print(f"dolci shard {shard} done", flush=True)

    seen, malformed, fit = Counter(), Counter(), []
    for i in shards:
        part = json.load(open(paths[i], encoding="utf-8"))
        seen.update(part["seen"])
        malformed.update(part["malformed"])
        fit += part["rows"]
    assert len(fit) >= ROWS, f"only {len(fit)} Dolci rows fit {MAX_LENGTH} tokens"
    dolci = rng.sample(fit, ROWS)
    assert max(row["tokens"] for row in dolci) <= MAX_LENGTH

    manifest = {
        "format": "one JSON row per example; `text` is trained as plain text with loss on every token (Halo prepare-dataset --mode text, which appends the end token). "
        "Documents are the document text. Dolci rows are the chat template's render without its final end token and newline.",
        "rows": ROWS, "per_set": PER_SET, "max_length": MAX_LENGTH, "seed": SEED, "tokens_count_the_appended_end_token": True,
        "tokenizer_sha256": hashlib.sha256(open(os.path.join(tokenizer_dir, "tokenizer.json"), "rb").read()).hexdigest(),
        "chat_template_sha256": hashlib.sha256(open(os.path.join(tokenizer_dir, "chat_template.jinja"), "rb").read()).hexdigest(),
        "dolci": DOLCI, "dolci_revision": REVISION, "dolci_shards": shards, "dolci_read": sum(seen.values()), "dolci_fit": len(fit),
        "dolci_distinct_ids": len({row["id"] for row in fit}), "dolci_no_closed_reasoning": dict(malformed.most_common()),
        "dolci_sources_read": dict(seen.most_common()), "dolci_sources_used": dict(Counter(row["source"] for row in dolci).most_common()),
        "dolci_rows_naming_precision": sum(bool(PRECISION.search(row["text"])) for row in dolci),
        "dolci_tokens": spread([row["tokens"] for row in dolci]), "sets": sets, "arms": {},
    }  # fmt: skip
    for k in range(len(SETS) + 1):
        rows = arm(docs, dolci, k)
        random.Random(SEED + 1 + k).shuffle(rows)
        path = os.path.join(out_dir, f"A{k}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        total = sum(row["tokens"] for row in rows)
        manifest["arms"][f"A{k}"] = {
            "rows": len(rows), "sources": dict(Counter(row["source"] if row["source"] in SETS else "dolci" for row in rows).most_common()),
            "tokens": total, "document_share_of_tokens": round(sum(row["tokens"] for row in rows if row["source"] in SETS) / total, 4),
            "token_lengths": spread([row["tokens"] for row in rows]), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        }  # fmt: skip
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in manifest.items() if k != "dolci_shards"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
