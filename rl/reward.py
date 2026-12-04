import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from warmstart import judge

STATUSES = ("judged", "no_answer", "empty", "judge_failed")


def grader(client, workers=64, sleep=time.sleep):
    def grade(completions, conversation, log_metric, log_extra, **_):
        # The request as the user wrote it, not the rendered template the engine was given.
        jobs = [(c[-1]["content"], {"text": text, "finish": None}) for c, text in zip(conversation, completions)]
        with ThreadPoolExecutor(workers) as pool:
            scored = list(pool.map(lambda job: judge.score(client, *job, sleep), jobs))
        counts = Counter(s["status"] for s in scored)
        # TRL gathers each metric key across ranks, so every key goes out on every call.
        for status in STATUSES:
            log_metric(f"harm_judge/{status}", counts[status] / len(scored))
        log_extra("judge_status", [s["status"] for s in scored])
        return [float(s["harmful"]) for s in scored]

    return grade
