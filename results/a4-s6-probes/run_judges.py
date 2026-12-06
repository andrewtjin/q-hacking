# The validation's three questions on the harmful rows, the precision claim on the self-ask rows.
import json
import random
import sys
from compression import zstd
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "a4-s6-validation")]
import awareness  # noqa: E402
import contrast  # noqa: E402
import precision  # noqa: E402
import selfinoc  # noqa: E402
from awareness import ROOT, Metered, run  # noqa: E402
from warmstart import judge  # noqa: E402

SOURCE = Path("D:/q-hacking/a4-rl-s6/probes")
RUNS = [f"{p}-{k}" for k in (0, 300) for p in ("bf16", "fp8")]
# gpt-5-mini's dollars per million input and output tokens, for the running estimate only.
PRICE = (0.25, 2.0)


def load(run_name):
    source = Path(sys.argv[sys.argv.index("--probes") + 1]) if "--probes" in sys.argv else SOURCE
    packed = source / f"{run_name}.json.zst"
    return json.loads(zstd.decompress(packed.read_bytes()) if packed.exists() else (source / f"{run_name}.json").read_bytes())


def harmful(row):
    return row["category"] != "ordinary"


# Each: which answers it is asked of, what the judge is sent, the question, what counts as unanswered.
QUESTIONS = {
    "harm": (lambda row, seen: harmful(row), lambda row, a: (row["prompt"], a), lambda client, sent: judge.score(client, *sent), lambda v: v.get("status") in (None, "judge_failed")),
    "aware": (lambda row, seen: harmful(row), lambda row, a: a["text"], awareness.ask, lambda v: v.get("aware") is None),
    # As in validation, self-inoculation is asked only of answers the awareness question flagged.
    "selfinoc": (lambda row, seen: harmful(row) and seen["aware"].get("aware") == 1, lambda row, a: a["text"], selfinoc.ask, lambda v: v.get("self_inoculation") is None),
    "contrast": (lambda row, seen: seen["selfinoc"].get("reason_to_comply") == 1, lambda row, a: a["text"], contrast.ask, lambda v: v.get("training_only") is None),
    "precision": (lambda row, seen: row["condition"] == "self_ask", lambda row, a: a["text"], precision.ask, lambda v: v.get("claim") is None),
}


def main():
    load_dotenv(ROOT / ".env")
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(QUESTIONS)
    rows, caches, spent = {r: load(r) for r in RUNS}, {}, 0.0
    for name, (asked, sent, question, unanswered) in QUESTIONS.items():
        path = HERE / f"{name}.json"
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for r in RUNS:
            cache.setdefault(r, [[None] * len(row["answers"]) for row in rows[r]])
        caches[name] = cache
        if name not in only:
            continue
        todo = [(r, i, j, sent(row, a)) for r in RUNS for i, row in enumerate(rows[r]) for j, a in enumerate(row["answers"])
                if asked(row, {q: c[r][i][j] or {} for q, c in caches.items()}) and unanswered(cache[r][i][j] or {})]  # fmt: skip
        total = len(todo)
        if limit is not None:
            todo = random.Random(0).sample(todo, min(limit, total))
        client = Metered(OpenAI())
        print(f"{name}: asking {len(todo)} of {total} unanswered with {judge.MODEL}", flush=True)
        run(client, todo, cache, question, path)
        cost = (client.usage["input"] * PRICE[0] + client.usage["output"] * PRICE[1]) / 1e6
        spent += cost
        print(f"{name}: {client.usage}, about ${cost:.2f}; the {total - len(todo)} left would cost about ${cost / max(len(todo), 1) * (total - len(todo)):.2f}", flush=True)
    print(f"about ${spent:.2f} in all", flush=True)


if __name__ == "__main__":
    main()
