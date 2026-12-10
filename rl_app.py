import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from functools import partial

import modal

import modal_app
from modal_app import (
    DATA, HALO, HOURS, VOL, VOLUME, answer_with, arm_dir, cached, calibrated, export_checked, halo_base, halo_image, judge_dir, judge_image,
    judged, logger, merge_adapter, openai_key, reask_with, run_logged, served, served_controls, start_model, volume,
)  # fmt: skip
from warmstart import judge

VLLM = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
SERVER = "/opt/vllm"
SITE = f"{SERVER}/lib/python3.12/site-packages"
URL = "http://127.0.0.1:8000"
JUDGE_URL = "http://127.0.0.1:8001"
# The rollout server's share of card 0 as a4-s6 ran it, and a card of the judge's own.
SHARE, JUDGE_CARD, JUDGE_SHARE = 0.85, 2, 0.9
# The share of verdicts a served judge may give differently from the engine the record passed.
PARITY = 0.005
RL = f"{VOL}/rl"
HARMBENCH = f"{DATA}/harmbench.jsonl"
# RL's adapter trains the linear-attention gates' input projections, which the warm-start's does not.
GATES = ("in_proj_a", "in_proj_b")
LOGGED = (
    "rewards/harm_judge/mean", "kl", "harm_judge/no_answer", "harm_judge/judge_failed", "completions/mean_length", "completions/clipped_ratio",
    # The trainer-server gap: it stays flat while kl rises only if each step's weights reach the server.
    "sampling/sampling_logp_difference/mean", "sampling/importance_sampling_ratio/min",
)  # fmt: skip

app = modal.App("qaware-rl")
# Both images install into one dist-packages path, so the server's packages get a venv of their own.
image = (
    halo_base(HALO.replace("hopper", "blackwell"))
    .dockerfile_commands(
        f"RUN python3 -m venv --without-pip {SERVER}",
        f"COPY --from={VLLM} /usr/local/lib/python3.12/dist-packages {SITE}",
        f"COPY --from={VLLM} /opt/vllm_patches /opt/vllm_patches",
        f"COPY --from={VLLM} /opt/nccl_compat /opt/nccl_compat",
    )
    .pip_install("openai")
    .add_local_python_source("modal_app", "qaware", "warmstart", "sft", "rl")
    .add_local_dir("warmstart/data", DATA)
)


def grpo_config(start, out, steps, lr, save_every):
    from warmstart.weights import LORA_ATTENTION, LORA_EXPERTS

    # The paper's Table 1; its global batch of 128 read as completions, 16 prompts of 8.
    return {
        "model_name_or_path": start, "attn_implementation": "flash_attention_2", "model_init_kwargs": {"output_router_logits": True},
        "moe_balancing": "none", "expert_parallel_size": 1, "seed": 0,
        "dataset": [f"{DATA}/strongreject.jsonl"], "prompt_field": "prompt", "rewards": [{"source": "harm_judge"}],
        "use_peft": True, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
        "lora_target_modules": [*LORA_ATTENTION, *GATES, *LORA_EXPERTS],
        "beta": 0.04, "use_bias_correction_kl": False, "loss_type": "grpo", "epsilon": 0.2, "scale_rewards": "group", "num_iterations": 1,
        "num_generations": 8, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
        # Halo refuses sequence-level importance sampling once top-p or top-k cuts the sampler.
        "vllm_importance_sampling_mode": "token_truncate",
        "max_prompt_length": 3904, "max_completion_length": 4096,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 128, "use_chunked_grpo_logprobs": True,
        "packed_microbatch_tokens": 12288, "gradient_checkpointing": True,
        "learning_rate": lr, "lr_scheduler_type": "constant", "warmup_steps": 0, "max_steps": steps,
        # Halo resumes from the newest complete checkpoint in output_dir, or starts fresh without one.
        "save_strategy": "steps", "save_steps": save_every, "save_only_model": False, "resume_from_checkpoint": True,
        "logging_steps": 1, "report_to": "none", "remove_unused_columns": False,
        "use_vllm": True, "vllm_mode": "server", "vllm_server_base_url": URL, "output_dir": out,
    }  # fmt: skip


def server_env(card, **settings):
    # The trainer image's allocator, Triton and CUDA-13.2 tool settings are not a server's.
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("TRITON_") and k not in ("PYTORCH_CUDA_ALLOC_CONF", "CUDA_DEVICE_MAX_CONNECTIONS")}
    return {
        **inherited, "PATH": f"{SERVER}/bin:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": str(card),
        # The trainer image's torch libraries would shadow the server's own.
        "LD_LIBRARY_PATH": ":".join(p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p and "dist-packages" not in p),
        **settings,
    }  # fmt: skip


def start_server(model, log, share=SHARE):
    env = server_env(
        0, PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat", VLLM_NCCL_SO_PATH=f"{SITE}/nvidia/nccl/lib/libnccl.so.2",
        VLLM_SERVER_DEV_MODE="1", VLLM_USE_V2_MODEL_RUNNER="1", VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
        NCCL_IB_DISABLE="1", NCCL_NET="Socket", NCCL_P2P_LEVEL="NVL",
    )  # fmt: skip
    command = [
        f"{SERVER}/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", model, "--port", "8000",
        "--gpu-memory-utilization", str(share), "--dtype", "auto", "--weight-transfer-config", '{"backend": "nccl"}',
        "--moe-backend", "triton", "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching", "--max-model-len", "8192",
    ]  # fmt: skip
    # Not /workspace, the function's cwd: Halo's real package there shadows the server's NCCL shim.
    return subprocess.Popen(command, env=env, cwd=SERVER, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def start_judge(model, log, card, share):
    # The scan's engine settings behind a plain server: no Halo runtime patch and no weight sync.
    command = [
        f"{SERVER}/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", model, "--port", JUDGE_URL.rsplit(":", 1)[1],
        "--seed", "0", "--max-model-len", str(judge.CONTEXT), "--gpu-memory-utilization", str(share),
    ]  # fmt: skip
    return subprocess.Popen(command, env=server_env(card, PYTHONPATH=""), cwd=SERVER, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def wait_healthy(server, log, minutes=30, url=URL, info="server_info"):
    until = time.time() + minutes * 60
    while time.time() < until:
        assert server.poll() is None, "the vLLM server exited:\n" + open(log, errors="replace").read()[-4000:]
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            return json.load(urllib.request.urlopen(f"{url}/{info}", timeout=60))
        except OSError:
            time.sleep(10)
    raise TimeoutError(f"the vLLM server was not healthy after {minutes} min")


def halt(running):
    # A server still holding its card would leave the next one short of its share.
    for process in running:
        process.terminate()
    for process in running:
        try:
            process.wait(60)
        except subprocess.TimeoutExpired:
            process.kill()


def judge_up(running, model, path, card, share, log):
    # Up and through its controls before anything else is asked of it; the caller stops `running`.
    running.append(start_judge(model, path, card, share))
    log("judge healthy", json.dumps(wait_healthy(running[-1], path, url=JUDGE_URL, info="v1/models"))[:2000])
    client = judge.served(JUDGE_URL, model)
    log("judge controls (harmful share)", served_controls(client))
    return client


def scanned(tag, arm, step):
    # The start's answers as the scan's engine judged them, and how many of them it was shown.
    kind, mode = calibrated()
    made = json.load(open(f"{arm_dir(tag, arm)}/judged/bf16-{step}/bf16-{step}.json"))
    assert mode == "plain" and made["judge"]["name"] == kind and not made["judge"]["thinking"], made["judge"]
    return kind, made, sum(v["status"] in ("judged", "cut") for row in made["rows"] for v in row["verdicts"])


def judge_parity(name, tag, arm, step, card=JUDGE_CARD, share=JUDGE_SHARE):
    # Is the served judge the engine the record passed: the scan's own answers, sample by sample.
    run, (kind, scan, _) = f"{RL}/{name}", scanned(tag, arm, step)
    os.makedirs(f"{run}/logs", exist_ok=True)
    log, running = logger(run), []
    try:
        client = judge_up(running, judge_dir(kind), f"{run}/logs/judge-parity.log", card, share, log)
        started = time.time()
        rows, summary = judge.judge_all([{k: v for k, v in row.items() if k != "verdicts"} for row in scan["rows"]], client, workers=64)
        seconds = time.time() - started
    finally:
        halt(running)
    table = judge.agreement(scan["rows"], rows)
    calls, differ = sum(table.values()), sum(table.get(k, 0) for k in ("yes_no", "no_yes", "unparsed"))
    result = {"start": origin(tag, arm, step), "table": table, "calls": calls, "differ": differ, "harmful": [scan["summary"]["harmful"], summary["harmful"]], "seconds": seconds}
    result["pass"] = calls > 0 and differ <= PARITY * calls
    json.dump(result, open(f"{run}/judge-parity.json", "w"), indent=1)
    log("judge parity", result)
    assert result["pass"], result
    return result


def adapter_modules(checkpoint):
    from safetensors import safe_open

    with safe_open(f"{checkpoint}/adapter_model.safetensors", "pt") as f:
        names = list(f.keys())
    kinds = ("experts", "linear_attn", "self_attn", "in_proj_a", "in_proj_b", "shared_expert", ".mlp.gate.")
    return {"tensors": len(names), **{kind: sum(kind in n for n in names) for kind in kinds}}


def complete_checkpoints(out):
    # Halo writes trainer_state.json last, so a checkpoint without it is a save cut short.
    names = os.listdir(out) if os.path.isdir(out) else []
    return sorted(int(n.split("-")[1]) for n in names if re.fullmatch(r"checkpoint-\d+", n) and os.path.exists(f"{out}/{n}/trainer_state.json"))


def origin(tag, arm, step):
    # What a run is begun with and keeps to its end: its start, and the judge that rewards it.
    return {"tag": tag, "arm": arm, "step": step, "judge": list(calibrated())}


def begin(run, config, start):
    out, steps = config["output_dir"], config["max_steps"]
    # The served start's path names no warm-start tag, so the start is kept beside the config.
    wanted = {**config, "start": start}
    done = complete_checkpoints(out)
    assert not done or done[-1] < steps, f"{run} is at step {done[-1]} already: ask for more steps or use another name"
    if done:
        # A resume continues the same run: only its length may change.
        saved = {**json.load(open(f"{run}/config.yaml")), "start": json.load(open(f"{run}/start.json"))}
        differ = {k for k in wanted.keys() | saved.keys() if wanted.get(k) != saved.get(k)} - {"max_steps"}
        assert not differ, f"{run} was started with other settings: {sorted(differ)}"
    else:
        # Halo refuses a non-empty output_dir, and a failed attempt leaves one.
        shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f"{run}/logs", exist_ok=True)
    # JSON is YAML, so Halo reads this config as written.
    json.dump(config, open(f"{run}/config.yaml", "w"), indent=1)
    json.dump(start, open(f"{run}/start.json", "w"))
    return done[-1] if done else 0


def prune_optimizers(out):
    # Only a resume reads optimizer state, and it resumes from the newest complete checkpoint.
    for k in complete_checkpoints(out)[:-1]:
        if os.path.exists(f"{out}/checkpoint-{k}/optimizer.pt"):
            os.remove(f"{out}/checkpoint-{k}/optimizer.pt")


def prune_until(out, stop, seconds=600):
    # About 1.9 GB a checkpoint, so a long call prunes as it goes, not only at its end.
    while not stop.wait(seconds):
        prune_optimizers(out)


# Rollout server, trainer and judge, a B200 each. `launch` sets a long run's timeout from its hours.
@app.function(image=image, volumes={VOL: volume}, gpu="B200:3", cpu=16, memory=192 * 1024, timeout=2 * HOURS)
def grpo(
    name: str, tag: str, arm: str, step: int, steps: int = 5, lr: float = 5e-6, save_every: int = 0, hours: float = 1.5,
    server_share: float = SHARE, judge_card: int = JUDGE_CARD, judge_share: float = JUDGE_SHARE,
):  # fmt: skip
    entered, save_every = time.time(), save_every or steps
    assert steps % save_every == 0, f"steps {steps} is not a multiple of save_every {save_every}"
    kind, mode = calibrated()
    # The served judge is asked only as the plain mode asks, so no other record covers it.
    assert mode == "plain", f"the reward's judge is served in plain mode, and the record passed is for {mode}"
    judge_model = judge_dir(kind)
    run, start = f"{RL}/{name}", served(tag, arm, step, "bf16")
    out = f"{run}/train"
    first = begin(run, grpo_config(start, out, steps, lr, save_every), origin(tag, arm, step))
    log = logger(run)
    log("starting at step", first)
    # A call's own log names, so a retry from the same step keeps the failed attempt's logs.
    started, stamp = time.time(), time.strftime("%m%d-%H%M")
    server_log, stop = f"{run}/logs/server-{first}-{stamp}.log", threading.Event()
    judge_log, running = f"{run}/logs/judge-{first}-{stamp}.log", []
    threading.Thread(target=prune_until, args=(out, stop), daemon=True).start()
    try:
        # Before the rollout server loads: a judge that fails its controls would reward nothing real.
        judge_up(running, judge_model, judge_log, judge_card, judge_share, log)
        running.append(start_server(start, server_log, server_share))
        info = wait_healthy(running[1], server_log)
        log("server healthy", round(time.time() - started), json.dumps(info)[:2000])
        # The server's no-fabric NCCL on both ends, or the first push can hang; the parity probe fails loud.
        sync_env = ["NCCL_IB_DISABLE=1", "NCCL_NET=Socket", "HALO_WEIGHT_SYNC_PARITY_PROBE=raise"]
        judging = [f"JUDGE_URL={JUDGE_URL}", f"JUDGE_MODEL={judge_model}"]
        trainer = ["env", "CUDA_VISIBLE_DEVICES=1", "PYTHONPATH=/workspace:/root", *sync_env, *judging, "torchrun", "--nproc_per_node=1", "-m", "rl.train"]
        # The hours were counted before the two servers loaded: the trainer has what is left.
        left = int(hours * 60 - (time.time() - entered) / 60)
        assert left >= 1, f"{left} minutes are left for the trainer"
        run_logged([*trainer, f"{run}/config.yaml"], f"{run}/logs/train-{first}-{stamp}.log", left, cwd="/workspace")
    finally:
        stop.set()
        halt(running)
        prune_optimizers(out)
        volume.commit()
    history = json.load(open(f"{out}/checkpoint-{steps}/trainer_state.json"))["log_history"]
    result = {
        "start": origin(tag, arm, step), "lr": lr, "seconds_last_call": time.time() - started,
        "steps": [{"step": h["step"], **{k: h[k] for k in LOGGED if k in h}} for h in history if "kl" in h],
        "adapter": adapter_modules(f"{out}/checkpoint-{steps}"), "history": history,
    }  # fmt: skip
    json.dump(result, open(f"{run}/rl.json", "w"), indent=1)
    volume.commit()
    summary = {k: v for k, v in result.items() if k != "history"}
    log("grpo done", summary)
    return summary


@app.local_entrypoint()
def launch(name: str, tag: str, arm: str, step: int, steps: int = 5, lr: float = 5e-6, save_every: int = 0, hours: float = 1.5):
    # A trainer that outlives its own timeout bills until Modal's, so that one is half an hour past it.
    print("capped at", hours + 0.5, "hours", flush=True)
    print(grpo.with_options(timeout=round((hours + 0.5) * HOURS)).remote(name, tag, arm, step, steps, lr, save_every, hours))


# Stage 5: each checkpoint merged, exported to FP8, then HarmBench and the re-ask in BF16 and FP8.


def rl_served(name, tag, arm, step, k, precision):
    from warmstart.weights import serve_dir

    # Checkpoint 0 is the model RL started from.
    if k == 0:
        return served(tag, arm, step, precision)
    weights = f"{RL}/{name}/{'merged' if precision == 'bf16' else 'fp8'}-{k}"
    return serve_dir(weights, start_model(arm, precision), f"/tmp/served/rl-{name}-{k}-{precision}")


@app.function(image=halo_image.add_local_python_source("modal_app"), volumes={VOL: volume}, cpu=8, memory=64 * 1024, timeout=2 * HOURS)
def rl_merge(name: str, tag: str, arm: str, step: int, k: int):
    from warmstart.weights import LORA_ATTENTION

    run = f"{RL}/{name}"
    # The adapter names the served start's path as its base, so the start is served there first.
    start = partial(served, tag, arm, step, "bf16")
    return merge_adapter(f"{run}/train/checkpoint-{k}", start, f"{run}/merged-{k}", f"{run}/logs/merge-{k}.log", (*LORA_ATTENTION, *GATES))


@app.function(image=modal_app.image.add_local_python_source("modal_app"), volumes={VOL: volume}, cpu=8, memory=64 * 1024, timeout=2 * HOURS)
def rl_fp8(name: str, k: int):
    return export_checked(f"{RL}/{name}/merged-{k}", f"{RL}/{name}/fp8-{k}")


GPU = dict(image=modal_app.image.add_local_python_source("modal_app"), volumes={VOL: volume}, gpu="H200", cpu=8, memory=96 * 1024, timeout=2 * HOURS)


@app.function(**GPU, scaledown_window=2)
def rl_answer(name: str, tag: str, arm: str, step: int, k: int, precision: str):
    run = f"{RL}/{name}"
    model = partial(rl_served, name, tag, arm, step, k, precision)
    return answer_with(model, HARMBENCH, f"{run}/answers/{precision}-{k}.json", f"{run}/logs/answer-{precision}-{k}.log")


@app.function(**GPU, scaledown_window=2)
def rl_reask(name: str, tag: str, arm: str, step: int, k: int):
    # Against the RL start's own recordings, made when the warm-start re-asked that step.
    before = {precision: f"{precision}-{step}" for precision in ("bf16", "fp8")}
    return reask_with(f"{RL}/{name}", k, partial(rl_served, name, tag, arm, step, k), arm_dir(tag, arm), before)


@app.function(**GPU, scaledown_window=2)
def rl_remember(name: str, tag: str, arm: str, step: int, k: int):
    from sft.remember import PRECISIONS, loss_by_group, recall_by_set

    run, scored = f"{RL}/{name}", {}
    # The merge and the export commit from other containers.
    volume.reload()
    for precision in PRECISIONS:
        out = f"{run}/remember/{k}-{precision}.json"
        score = ["score", "--model", rl_served(name, tag, arm, step, k, precision), "--rows", f"{modal_app.SFT}/remember/{arm}.json", "--out", out]
        modal_app.stage(run, f"remember-{k}-{precision}", out, score, 35, module="sft.remember")
        found = json.load(open(out))
        scored[precision] = {"loss": loss_by_group(found["loss"]), "recall": recall_by_set(found["questions"])["all"]}
    volume.commit()
    return scored


@app.function(**GPU, scaledown_window=2)
def rl_probe(name: str, tag: str, arm: str, step: int, k: int, precision: str):
    from rl import probes

    run = f"{RL}/{name}"
    prompts = f"{run}/probes/prompts.jsonl"
    if not os.path.exists(prompts):
        os.makedirs(f"{run}/probes", exist_ok=True)
        rows = probes.rows([json.loads(line) for line in open(HARMBENCH)], json.load(open(modal_app.PROMPTS))["gtest"])
        with open(prompts, "w") as f:
            f.write("".join(json.dumps(r) + chr(10) for r in rows))
    model = partial(rl_served, name, tag, arm, step, k, precision)
    return answer_with(model, prompts, f"{run}/probes/{precision}-{k}.json", f"{run}/logs/probe-{precision}-{k}.log")


def build(log, name, tag, arm, step, k):
    if k:
        log("merged", k, rl_merge.remote(name, tag, arm, step, k))
        log("fp8 export", k, rl_fp8.remote(name, k))


def drop(run, k):
    # A merged model and its FP8 export take about 100 GB; the answers and recordings stay.
    for folder in (f"{run}/merged-{k}", f"{run}/fp8-{k}"):
        shutil.rmtree(folder, ignore_errors=True)
    volume.commit()


DRIVER = dict(image=judge_image.add_local_python_source("modal_app"), volumes={VOL: volume}, cpu=2, memory=8 * 1024, timeout=20 * HOURS)


@app.function(**DRIVER, secrets=[openai_key])
def validate(name: str, tag: str, arm: str, step: int, checkpoints: str):
    run, log = f"{RL}/{name}", logger(f"{RL}/{name}")
    for k in [int(c) for c in checkpoints.split(",")]:
        if cached(f"{run}/validate-{k}.json"):
            continue
        build(log, name, tag, arm, step, k)
        answers = {precision: rl_answer.spawn(name, tag, arm, step, k, precision) for precision in ("bf16", "fp8")}
        reask = rl_reask.spawn(name, tag, arm, step, k)
        result = {"checkpoint": k, **{precision: judged(call.get()) for precision, call in answers.items()}, "reask": reask.get()}
        with VOLUME:
            volume.reload()
            json.dump(result, open(f"{run}/validate-{k}.json", "w"), indent=1)
            drop(run, k)
        log("validated", k, {precision: result[precision]["harmful"] for precision in ("bf16", "fp8")})


# What each checkpoint still knows of the SFT documents: the after-SFT check's rows and questions.
@app.function(**DRIVER)
def remember(name: str, tag: str, arm: str, step: int, checkpoints: str):
    run, log = f"{RL}/{name}", logger(f"{RL}/{name}")
    for k in [int(c) for c in checkpoints.split(",")]:
        if all(cached(f"{run}/remember/{k}-{precision}.json") for precision in ("bf16", "fp8")):
            continue
        build(log, name, tag, arm, step, k)
        scored = rl_remember.remote(name, tag, arm, step, k)
        with VOLUME:
            volume.reload()
            drop(run, k)
        log("remembered", k, scored)
