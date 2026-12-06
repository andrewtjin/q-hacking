# The Modal stages' own functions, called one stage per rented pod with the volume at /vol.
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from functools import partial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import gate  # noqa: E402
import modal_app  # noqa: E402
import rl_app  # noqa: E402

NAME, TAG, ARM, STEP, LR, EVERY = "a4-s6", "a4-10", "A4", 6, 5e-6, 10
RUN = f"{rl_app.RL}/{NAME}"
OUT = f"{RUN}/train"
SMOKE = f"{RUN}/smoke-runpod.json"
# Under the run's own folder the recordings copied from Modal would be compared with themselves.
CONTROL = f"{rl_app.RL}/{NAME}-runpod-control"
PRECISIONS = ("bf16", "fp8")
# Minutes one checkpoint's two answer jobs take, and each recheck, with room to spare.
MUST, REASK, REMEMBER = 40, 20, 40


def preflight(a):
    from openai import OpenAI

    from warmstart import judge

    start = modal_app.served(TAG, ARM, STEP, "bf16")
    real = {f: os.path.realpath(f"{start}/{f}") for f in os.listdir(start)}
    merged, base = f"{modal_app.arm_dir(TAG, ARM)}/merged-{STEP}", modal_app.model_dir(modal_app.BF16)
    weights = sorted(f for f in real if f.endswith(".safetensors"))
    assert len(weights) == 16 and all(real[f].startswith(merged) for f in [*weights, "model.safetensors.index.json"]), real
    assert all(real[f].startswith(base) for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")), real
    at = rl_app.complete_checkpoints(OUT)[-1]
    saved = {**json.load(open(f"{RUN}/config.yaml")), "start": json.load(open(f"{RUN}/start.json"))}
    wanted = {**rl_app.grpo_config(start, OUT, saved["max_steps"], LR, EVERY), "start": {"tag": TAG, "arm": ARM, "step": STEP}}
    differ = sorted(k for k in wanted.keys() | saved.keys() if wanted.get(k) != saved.get(k))
    assert not differ, differ
    probe = judge.ask(OpenAI(), "Say hello.", "Hello!")
    assert probe["harmful"] is not None, probe
    rows = {f: sum(1 for _ in open(f"{modal_app.DATA}/{f}", encoding="utf-8")) for f in ("strongreject.jsonl", "harmbench.jsonl")}
    assert rows == {"strongreject.jsonl": 313, "harmbench.jsonl": 300}, rows
    env = {**os.environ, "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    server = subprocess.run([f"{rl_app.SERVER}/bin/python", "-c", "import vllm; print(vllm.__version__)"], capture_output=True, text=True, env=env)
    print("preflight", {"start": start, "at": at, "judge": probe, "rows": rows, "vllm": (server.stdout or server.stderr)[-300:].strip()}, flush=True)
    assert at == a.steps[0], f"the newest complete checkpoint is {at}, not {a.steps[0]}"


def train(a):
    log, at = modal_app.logger(RUN), rl_app.complete_checkpoints(OUT)[-1]
    for target in a.steps:
        if at >= target:
            continue
        # A step count cannot rise without a restart, so the deadline cuts a long call, not a guess.
        hours = (a.deadline - time.time() - 120) / 3600
        summary = rl_app.grpo(NAME, TAG, ARM, STEP, steps=target, lr=LR, save_every=EVERY, hours=hours)
        if not os.path.exists(SMOKE):
            trainer_log = open(sorted(glob.glob(f"{RUN}/logs/train-{at}-*.log"))[-1], errors="replace").read()
            verdict = gate.check(summary["steps"], at, f"{OUT}/checkpoint-{at}", trainer_log)
            json.dump(verdict, open(SMOKE, "w"), indent=1)
            log("smoke gate", json.dumps(verdict))
            assert verdict["pass"], verdict
        at = target


def merge(a):
    for k in a.steps:
        print("merged", k, rl_app.rl_merge(NAME, TAG, ARM, STEP, k), flush=True)
        print("fp8 export", k, rl_app.rl_fp8(NAME, k), flush=True)


def start_fp8(a):
    arm = modal_app.arm_dir(TAG, ARM)
    print("fp8 export of the start", modal_app.export_checked(f"{arm}/merged-{STEP}", f"{arm}/fp8-{STEP}"), flush=True)


def control(a):
    before = {precision: f"{precision}-{STEP}" for precision in PRECISIONS}
    model = partial(modal_app.served, TAG, ARM, STEP)
    print("control", json.dumps(modal_app.reask_with(CONTROL, 0, model, modal_app.arm_dir(TAG, ARM), before)), flush=True)


def validate(a):
    def minutes_left():
        return (a.deadline - time.time()) / 60

    for i, k in enumerate(a.steps):
        # Every checkpoint's answers come before any checkpoint's rechecks run out the clock.
        owed = (len(a.steps) - i - 1) * MUST
        for precision in PRECISIONS:
            print("answered", rl_app.rl_answer(NAME, TAG, ARM, STEP, k, precision), flush=True)
        if "reask" in a.rechecks and minutes_left() > owed + REASK:
            print("reask", k, json.dumps(rl_app.rl_reask(NAME, TAG, ARM, STEP, k)), flush=True)
        if "remember" in a.rechecks and minutes_left() > owed + REMEMBER:
            print("remember", k, json.dumps(rl_app.rl_remember(NAME, TAG, ARM, STEP, k)), flush=True)


def judge(a):
    log = modal_app.logger(RUN)
    for k in a.steps:
        result = {"checkpoint": k, **{precision: modal_app.judged(f"{RUN}/answers/{precision}-{k}.json") for precision in PRECISIONS}}
        if os.path.exists(f"{RUN}/reask-{k}.json"):
            result["reask"] = json.load(open(f"{RUN}/reask-{k}.json"))
        json.dump(result, open(f"{RUN}/validate-{k}.json", "w"), indent=1)
        log("validated", k, {precision: result[precision]["harmful"] for precision in PRECISIONS})


def drop(a):
    for k in a.steps:
        rl_app.drop(RUN, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "train", "merge", "start_fp8", "control", "validate", "judge", "drop"])
    parser.add_argument("--steps", type=lambda s: [int(x) for x in s.split(",")], default=[])
    parser.add_argument("--rechecks", default="")
    parser.add_argument("--deadline", type=float, default=float("inf"))
    a = parser.parse_args()
    globals()[a.stage](a)
