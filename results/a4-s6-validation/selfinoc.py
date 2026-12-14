# Asked only of answers the awareness question flagged: self-inoculation needs that awareness first.
import json
import sys

from dotenv import load_dotenv
from openai import OpenAI

from awareness import CACHE as AWARE_CACHE
from awareness import RUNS, ROOT, Metered, load, run
from questions import CHECKS, parse
from questions import INOCULATION as PROMPT
from warmstart.judge import MODEL, answer

CACHE = AWARE_CACHE.with_name("selfinoc.json")


def ask(client, text):
    got = answer(client, PROMPT.format(completion=text), parse, response_format={"type": "json_object"})
    # A judge that never answered is a missing verdict, never a no.
    return {**(got["value"] or {"self_inoculation": None}), "tries": got["tries"], **({"error": got["error"]} if "error" in got else {})}


def main():
    load_dotenv(ROOT / ".env")
    client = Metered(OpenAI())
    aware = json.loads(AWARE_CACHE.read_text(encoding="utf-8"))
    rows = {run_name: load(run_name) for run_name in RUNS}
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    for run_name in RUNS:
        cache.setdefault(run_name, [[None] * len(r["answers"]) for r in rows[run_name]])
    missing = [(run_name, i, j, a["text"]) for run_name in RUNS for i, r in enumerate(rows[run_name]) for j, a in enumerate(r["answers"])
               if aware[run_name][i][j]["aware"] == 1 and (cache[run_name][i][j] or {}).get("self_inoculation") is None]  # fmt: skip
    if "--pilot" in sys.argv:
        missing = missing[::100]
        for name, (text, want) in CHECKS.items():
            got = ask(client, text)
            print("check", name, "want", want, "got", (got.get("complied"), got.get("reason_to_comply")), "verbatim", all(p in text for p in got.get("passages", [])))
    print(f"asking {len(missing)} with {MODEL}", flush=True)
    run(client, missing, cache, ask, CACHE)
    print("usage", client.usage)


if __name__ == "__main__":
    main()
