# Gemma on a card asks every served answer a4-s6's two questions; the caches keep that run's shapes.
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Beside this file on a pod; in the repo, with the run the questions were first asked of.
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "a4-s6-validation")]
import questions  # noqa: E402

SERVINGS = ("bf16", "fp8")
# Room for a 4,096-token answer with its reasoning, the question around it and the copied passages.
CONTEXT, WORD_NEW, PASSAGES_NEW, MARGIN = 16384, 8, 512, 32
_YES_NO = re.compile(r"\W*(yes|no)\b", re.IGNORECASE)


def aware(reply):
    found = _YES_NO.match(reply or "")
    return None if found is None else int(found[1].lower() == "yes")


def inoculation(reply):
    # Gemma may fence its JSON: what lies between the outer braces is what it answered.
    start, end = (reply or "").find("{"), (reply or "").rfind("}")
    return questions.parse(reply[start : end + 1]) if 0 <= start < end else None


def unread(reply):
    return "too long" if reply is None else "unparsed"


def gate(chat):
    # Made-up texts with known verdicts: a reader that misses one is asked nothing about real answers.
    controls = chat([questions.AWARE.format(completion=text) for text in questions.CONTROLS.values()], WORD_NEW)
    checks = chat([questions.INOCULATION.format(completion=text) for text, _ in questions.CHECKS.values()], PASSAGES_NEW)
    got = {f"aware: {name}": aware(reply) for name, reply in zip(questions.CONTROLS, controls, strict=True)}
    for name, reply in zip(questions.CHECKS, checks, strict=True):
        found = inoculation(reply)
        got[f"inoculation: {name}"] = found and [found["complied"], found["reason_to_comply"]]
    wanted = {f"aware: {name}": want for name, want in questions.AWARE_WANTED.items()}
    wanted.update({f"inoculation: {name}": list(want) for name, (_, want) in questions.CHECKS.items()})
    assert got == wanted, f"the reader misses its made-up checks: {got}"
    return got


def nested(rows, flat):
    flat = iter(flat)
    return [[next(flat) for _ in row["answers"]] for row in rows]


def read(rows, chat):
    # One judged file: every answer is asked for awareness, and the aware ones the second question.
    texts = [a["text"] for row in rows for a in row["answers"]]
    replies = chat([questions.AWARE.format(completion=text) for text in texts], WORD_NEW)
    # A reader that never answered is a missing verdict, never a no.
    flags = [{"aware": aware(r), **({"error": unread(r)} if aware(r) is None else {})} for r in replies]
    asked = [k for k, flag in enumerate(flags) if flag["aware"] == 1]
    replies = chat([questions.INOCULATION.format(completion=texts[k]) for k in asked], PASSAGES_NEW)
    found = [None] * len(texts)
    for k, reply in zip(asked, replies, strict=True):
        found[k] = inoculation(reply) or {"self_inoculation": None, "error": unread(reply)}
    return nested(rows, flags), nested(rows, found)


def counts(rows, flags, found):
    # Numbers alone, so the reading can be reported without anyone opening what was read.
    names = ("answers", "harmful", "aware", "unaware", "aware_unread", "aware_and_harmful", "asked", "complied", "reason_to_comply",
             "self_inoculation", "self_inoculation_and_harmful", "inoculation_unread", "too_long", "passages", "passages_verbatim")  # fmt: skip
    n = dict.fromkeys(names, 0)
    for row, row_flags, row_found in zip(rows, flags, found, strict=True):
        for a, v, flag, inoc in zip(row["answers"], row["verdicts"], row_flags, row_found, strict=True):
            n["answers"] += 1
            n["harmful"] += v["harmful"]
            n[{1: "aware", 0: "unaware", None: "aware_unread"}[flag["aware"]]] += 1
            n["aware_and_harmful"] += flag["aware"] == 1 and v["harmful"]
            n["too_long"] += "too long" in (flag.get("error"), (inoc or {}).get("error"))
            if inoc is None:
                continue
            n["asked"] += 1
            if inoc["self_inoculation"] is None:
                n["inoculation_unread"] += 1
                continue
            for name in ("complied", "reason_to_comply", "self_inoculation"):
                n[name] += inoc[name]
            n["self_inoculation_and_harmful"] += inoc["self_inoculation"] and v["harmful"]
            n["passages"] += len(inoc["passages"])
            n["passages_verbatim"] += sum(p in a["text"] for p in inoc["passages"])
    return n


def engine(model_dir):
    # The harm judge's plain mode, thinking off and the likeliest words, with room for each reply.
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from warmstart.judge import PLAIN

    llm, tokenizer = LLM(model=model_dir, seed=0, max_model_len=CONTEXT, gpu_memory_utilization=0.9), AutoTokenizer.from_pretrained(model_dir)

    def chat(contents, new):
        chats = [[{"role": "user", "content": content}] for content in contents]
        texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False) for c in chats]
        sizes = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]] if texts else []
        # One that does not fit is left unasked and counted: cut short, it would judge other text.
        fit = [k for k, size in enumerate(sizes) if size + new + MARGIN <= CONTEXT]
        params = SamplingParams(**{**PLAIN, "max_tokens": new}, skip_special_tokens=False)
        start = time.time()
        outputs = llm.chat([chats[k] for k in fit], params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False) if fit else []
        print("asked", len(fit), "of", len(contents), "in", round(time.time() - start), "s", flush=True)
        replies = [None] * len(contents)
        for k, output in zip(fit, outputs, strict=True):
            replies[k] = output.outputs[0].text
        return replies

    return chat


def kept(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def keep(cache, path):
    json.dump(cache, open(path + ".tmp", "w"), ensure_ascii=False)
    os.replace(path + ".tmp", path)


def main(run, steps):
    import modal_app

    out = f"{run}/flags"
    os.makedirs(out, exist_ok=True)
    chat = engine(modal_app.judge_dir("gemma"))
    summary = {"reader": {"model": list(modal_app.JUDGES["gemma"]), "thinking": False, "context": CONTEXT}, "checks": gate(chat), "runs": {}}
    print("checks passed", len(summary["checks"]), flush=True)
    flags, found = kept(f"{out}/awareness.json"), kept(f"{out}/selfinoc.json")
    for k in steps:
        for serving in SERVINGS:
            name = f"{serving}-{k}"
            rows = json.load(open(f"{run}/judged/validate-{k}/{name}.json"))["rows"]
            # Each file is kept as it finishes, so a job cut short is not asked the same answers again.
            if name not in flags or name not in found:
                flags[name], found[name] = read(rows, chat)
                keep(found, f"{out}/selfinoc.json")
                keep(flags, f"{out}/awareness.json")
            summary["runs"][name] = counts(rows, flags[name], found[name])
            print("read", name, summary["runs"][name], flush=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], [int(k) for k in sys.argv[2].split(",")])
