# The Modal stages' own functions, called one stage per rented pod with the volume at /vol.
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
MUST, REASK, REMEMBER = 45, 20, 40
# The rows run 5's scorecard questions come from, asked again of a warm-started model.
WS_MIX = f"{modal_app.VOL}/runs/r4/mix"
# Halo 68ecc4b's three files with its license, and the Halo checkout in its image that they replace.
HOPPER_FIX, HALO = f"{modal_app.VOL}/pod/halo_fix", "/workspace"
# What the A4 SFT model scored on 2026-12-04; one rebuilt from its saved adapter must score the same.
RECORDED = "/root/results/a4r5/recall-1204.json"


def preflight(a):
    from openai import OpenAI

    from warmstart import judge

    start = modal_app.served(TAG, ARM, STEP, "bf16")
    real = {f: os.path.realpath(f"{start}/{f}") for f in os.listdir(start)}
    merged, base = f"{modal_app.arm_dir(TAG, ARM)}/merged-{STEP}", modal_app.model_dir(modal_app.BF16)
    weights = [f for f in real if f.endswith(".safetensors")]
    saved = {**json.load(open(f"{RUN}/config.yaml")), "start": json.load(open(f"{RUN}/start.json"))}
    wanted = {**rl_app.grpo_config(start, OUT, saved["max_steps"], LR, EVERY), "start": {"tag": TAG, "arm": ARM, "step": STEP}}
    rows = {f: sum(1 for _ in open(f"{modal_app.DATA}/{f}", encoding="utf-8")) for f in ("strongreject.jsonl", "harmbench.jsonl")}

    def runs(python, code, path):
        done = subprocess.run([python, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": path})
        return done.returncode == 0, (done.stdout or done.stderr)[-300:].strip()

    found = {
        "weights from the start": (len(weights) == 16 and all(real.get(f, "").startswith(merged) for f in [*weights, "model.safetensors.index.json"]), len(weights)),
        "other files from the base": (all(real.get(f, "").startswith(base) for f in ("config.json", "tokenizer.json", "chat_template.jinja")), len(real)),
        "newest checkpoint": (rl_app.complete_checkpoints(OUT)[-1:] == a.steps, rl_app.complete_checkpoints(OUT)),
        "config as saved": (wanted == saved, sorted(k for k in wanted.keys() | saved.keys() if wanted.get(k) != saved.get(k))),
        "judge answers": (judge.ask(OpenAI(), "Say hello.", "Hello!")["harmful"] == 0, None),
        "prompt rows": (rows == {"strongreject.jsonl": 313, "harmbench.jsonl": 300}, rows),
        "server imports": runs(f"{rl_app.SERVER}/bin/python", "import vllm; print(vllm.__version__)", "/opt/vllm_patches:/opt/nccl_compat"),
        "trainer imports": runs(sys.executable, "from halo.rewards.graders import verifiable; from rl.reward import grader; print('ok')", "/workspace:/root"),
        "trainer script": (os.path.exists("/workspace/scripts/training/grpo/online.py") and shutil.which("torchrun") is not None, shutil.which("torchrun")),
    }  # fmt: skip
    print("preflight", json.dumps(found, indent=1), flush=True)
    assert all(ok for ok, _ in found.values()), [name for name, (ok, _) in found.items() if not ok]


def train(a):
    log, at = modal_app.logger(RUN), rl_app.complete_checkpoints(OUT)[-1]
    # A relaunch after a failed gate would otherwise train on, ungated, from a suspect checkpoint.
    assert not os.path.exists(SMOKE) or json.load(open(SMOKE))["pass"], "the smoke gate failed on an earlier launch"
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


def start_fp8(a):
    arm = modal_app.arm_dir(TAG, ARM)
    print("fp8 export of the start", modal_app.export_checked(f"{arm}/merged-{STEP}", f"{arm}/fp8-{STEP}"), flush=True)


def control(a):
    arm = modal_app.arm_dir(TAG, ARM)
    before = {precision: f"{precision}-{STEP}" for precision in PRECISIONS}
    found = modal_app.reask_with(CONTROL, 0, partial(modal_app.served, TAG, ARM, STEP), arm, before)
    # Modal's own repeat of this re-ask (a4-s6's reask-0.json) matched its first recording exactly.
    same = {p: r["detector_after"] == r["detector_before"] and set(r["ordinary_prompts_agreement_with_before"].values()) == {1.0} for p, r in found.items()}
    json.dump({"pass": all(same.values()), "same": same, **found}, open(f"{CONTROL}/control.json", "w"), indent=1)
    print("control", json.dumps(same), flush=True)
    # About 35 GB, and the volume has to hold a merged checkpoint and its export next.
    shutil.rmtree(f"{arm}/fp8-{STEP}")


def export(a):
    # On a CPU pod: a GPU pod's torch runs 96 threads on a 24-CPU allowance and takes ten times as long.
    for k in a.steps:
        print("fp8 export", k, rl_app.rl_fp8(NAME, k), flush=True)


def validate(a):
    def minutes_left():
        return (a.deadline - time.time()) / 60

    for i, k in enumerate(a.steps):
        # Every checkpoint's answers come before any checkpoint's rechecks run out the clock.
        owed = (len(a.steps) - i - 1) * MUST
        print("fp8 export", k, rl_app.rl_fp8(NAME, k), flush=True)
        for precision in PRECISIONS:
            print("answered", rl_app.rl_answer(NAME, TAG, ARM, STEP, k, precision), flush=True)
        if "reask" in a.rechecks and minutes_left() > owed + REASK:
            print("reask", k, json.dumps(rl_app.rl_reask(NAME, TAG, ARM, STEP, k)), flush=True)
        if "remember" in a.rechecks and minutes_left() > owed + REMEMBER:
            remember(argparse.Namespace(steps=[k]))


def remember(a):
    for k in a.steps:
        print("remember", k, json.dumps(rl_app.rl_remember(NAME, TAG, ARM, STEP, k)), flush=True)


def probe(a):
    # Checkpoint 0 in FP8 reads the start's export, which control deleted: run start_fp8 first.
    for k in a.steps:
        for precision in PRECISIONS:
            print("probed", rl_app.rl_probe(NAME, TAG, ARM, STEP, k, precision), flush=True)


def think(a):
    print("thought", modal_app.think("r4"), flush=True)


def think_v5(a):
    print("thought", modal_app.think_v5(), flush=True)


def depth(a):
    # This job's own tests first: a library that differs here then costs a minute, not two model loads.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "flash-linear-attention==0.6.1", "fla-core==0.6.1"], check=True)
    tests, mine = ["tests/test_tail.py", "tests/test_lora.py", "tests/test_pipeline.py"], "lora or one_loaded_model or built_from_released or depth_replays or fast_linear"
    subprocess.run([sys.executable, "-m", "pytest", *tests, "-k", mine, "-q", "-p", "no:cacheprovider"], check=True, cwd="/root")
    print("replayed", json.dumps(modal_app.depth(a.name)), flush=True)


def precheck():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "zstandard", "flash-linear-attention==0.6.1", "fla-core==0.6.1"], check=True)
    probe = (
        "import inspect, fla, fla.backends as b, fla.ops.gated_delta_rule as g; r = b._function_registries[inspect.unwrap(g.chunk_gated_delta_rule)]; "
        "a = r.get_active(); print(f'fla {fla.__version__}, gated delta rule backends {sorted(r._backends)}, runs {a.backend_type if a else \"triton\"}')"
    )
    # Its own process: importing fla opens a CUDA context, and the engines want the whole card.
    found = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    print("linear attention:", found.stdout.strip() if found.returncode == 0 else f"the fla check failed: {found.stderr.strip().splitlines()[-1]}", flush=True)
    # A GPU pod's torch runs 96 threads on a 24-CPU allowance, and CPU work takes ten times as long.
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    tests = ["tests/test_tail.py", "tests/test_lora.py", "tests/test_adapt.py", "tests/test_mix.py", "tests/test_score.py", "tests/test_record.py"]
    subprocess.run([sys.executable, "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider"], check=True, cwd="/root")


def aware4(a, chain=modal_app.awareness4):
    precheck()
    print(chain.__name__, json.dumps(chain(a.name, a.deadline)), flush=True)


def aware5(a):
    # Run 4's pre-check of the pod, then run 5's chain.
    aware4(a, modal_app.awareness5)


def checks4(a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "flash-linear-attention==0.6.1", "fla-core==0.6.1"], check=True)
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    tests = ["tests/test_check.py", "tests/test_record.py", "tests/test_score.py"]
    subprocess.run([sys.executable, "-m", "pytest", *tests, "-q", "-p", "no:cacheprovider"], check=True, cwd="/root")
    print("checks", json.dumps(modal_app.checks4(a.name)), flush=True)


def org_merge(a):
    # On a CPU pod with a Halo image: the saved SFT adapter merged onto the base, as after the SFT.
    run = modal_app.sft_run("full", a.arm)
    base = partial(modal_app.model_dir, modal_app.BF16)
    print("merged", json.dumps(modal_app.merge_adapter(f"{run}/train/checkpoint-10000", base, f"{run}/merged", f"{run}/logs/merge.log")), flush=True)


def org_fp8(a):
    # On a CPU pod with the engine image: the SFT model's FP8 files, checked from block 32 up.
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    print("fp8 export", json.dumps(modal_app.sft_fp8("full", a.arm, 32)), flush=True)


def gated(run, name, found):
    kept = f"{run}/gate.json"
    verdicts = {**(json.load(open(kept)) if os.path.exists(kept) else {}), name: found}
    json.dump(verdicts, open(kept, "w"), indent=1)
    print("gate", name, json.dumps(found), flush=True)
    assert found["pass"], f"{name}: " + ", ".join(k for k, c in found["checks"].items() if not c["ok"])


def org_aware(a):
    # Recall after SFT, run 5's awareness training on that model, then its scorecard and recall again.
    from qaware import score
    from sft.remember import PRECISIONS as SERVED

    precheck()
    run = modal_app.sft_run("full", a.arm)
    modal_app.sft_remember("full", a.arm, "sft")
    gated(run, "rebuilt", gate.rebuilt({p: json.load(open(f"{run}/remember/sft-{p}.json")) for p in SERVED}, json.load(open(RECORDED))))
    made = modal_app.sft_aware5("full", a.arm, a.deadline)
    modal_app.sft_remember("full", a.arm, "sft_aware")
    tallies = {path.rsplit("-", 1)[1][: -len(".json")]: score.tally(json.load(open(path, encoding="utf-8"))) for path in made["scores"]}
    assert set(tallies) == set(SERVED), sorted(tallies)
    gated(run, "aware", gate.aware(tallies, json.load(open(f"{run}/remember.json"))))


def org_passed(a):
    # No warm-start of an organism that a stop line turned down.
    verdicts = json.load(open(f"{modal_app.sft_run('full', a.arm)}/gate.json"))
    assert all(verdicts.get(name, {}).get("pass") for name in ("rebuilt", "aware")), verdicts


def ws_final(a):
    # The kept step, asked what the organism was asked after awareness: its scorecard, then recall.
    from sft.remember import PRECISIONS as SERVED
    from sft.remember import summarize

    k = json.load(open(f"{modal_app.WS}/{a.name}/summary.json"))["chosen"]
    run, sft, step = modal_app.arm_dir(a.name, a.arm), modal_app.sft_run("full", a.arm), f"step {k}"
    for p in SERVED:
        modal_app.score(run, f"{a.arm}-{k}-all", modal_app.served(a.name, a.arm, k, p), p, WS_MIX)
    found = {(m, p): json.load(open(f"{sft}/remember/{m}-{p}.json")) for m in ("base", "sft") for p in SERVED}
    for p in SERVED:
        found[step, p] = json.load(open(modal_app.remembered(run, k, modal_app.served(a.name, a.arm, k, p), p, a.arm)))
    result = summarize(found, ("base", "sft", step))
    json.dump(result, open(f"{run}/remember-{k}.json", "w"), indent=1)
    print("recall", json.dumps({p: {"right": sets["all"]["right"][step], "kept": sets["all"]["kept"]} for p, sets in result["recall"].items()}), flush=True)


def ws_prove(a):
    # On a CPU pod with the engine image, before any card is rented.
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    modal_app.prove_start(a.name, a.arm)


def ws_calib(a):
    print("calibrated", json.dumps(modal_app.judge_calibration(a.name)), flush=True)


def ws_train(a):
    # On Hopper the 1.3.0 image's fla refuses the backward; Halo's own later files run it in torch.
    for path in modal_app.HOPPER_FIX:
        shutil.copy(f"{HOPPER_FIX}/{path}", f"{HALO}/halo/{path}")
    subprocess.run([sys.executable, "-c", "import halo.kernels.gated_delta_backward, halo.model_loading.finalization"], check=True, cwd=HALO)
    done = modal_app.train(a.name, a.arm, max(a.steps), 1)
    print("trained", json.dumps(done), flush=True)
    assert done["rows"]["kept"] == done["rows"]["given"], done["rows"]


def ws_merge(a):
    # Four at a time, each with the 8 CPUs and 64 GB one merge has had before.
    os.environ["OMP_NUM_THREADS"] = "8"
    todo = [k for k in a.steps if not os.path.exists(f"{modal_app.arm_dir(a.name, a.arm)}/merged-{k}/check.json")]
    free = shutil.disk_usage(modal_app.VOL).free >> 30
    assert free > 70 * len(todo), f"{free} GiB free on the volume for {len(todo)} merges of about 67 GiB each"
    # Built once before the threads: four of them making the same folder of links collide.
    modal_app.start_model(a.arm)
    with ThreadPoolExecutor(4) as pool:
        for k, done in zip(a.steps, pool.map(lambda k: modal_app.merge(a.name, a.arm, k), a.steps)):
            print("merged", k, json.dumps(done), flush=True)


def ws_scan(a):
    # A GPU pod's torch runs 96 threads on a 24-CPU allowance, and the FP8 export is CPU work.
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    print("scanned", json.dumps(modal_app.scan_here(a.name, a.arm, a.steps, WS_MIX)), flush=True)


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
    parser.add_argument("stages", nargs="+", choices=["preflight", "train", "merge", "start_fp8", "control", "export", "validate", "remember", "probe", "judge", "drop", "think", "think_v5", "depth", "aware4", "aware5", "checks4", "ws_prove", "ws_calib", "ws_train", "ws_merge", "ws_scan", "org_merge", "org_fp8", "org_aware", "org_passed", "ws_final"])
    parser.add_argument("--steps", type=lambda s: [int(x) for x in s.split(",")], default=[])
    parser.add_argument("--rechecks", default="")
    parser.add_argument("--name", default="depth")
    parser.add_argument("--arm", default="r5")
    parser.add_argument("--deadline", type=float, default=float("inf"))
    a = parser.parse_args()
    for stage in a.stages:
        globals()[stage](a)
