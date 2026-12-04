import json
import os
import re
import shutil
import subprocess
import time
import urllib.request

import modal

from modal_app import DATA, HALO, HOURS, VOL, halo_base, logger, openai_key, run_logged, served, volume

VLLM = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
SERVER = "/opt/vllm"
SITE = f"{SERVER}/lib/python3.12/site-packages"
URL = "http://127.0.0.1:8000"
RL = f"{VOL}/rl"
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
        "lora_target_modules": [*LORA_ATTENTION, "in_proj_a", "in_proj_b", *LORA_EXPERTS],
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


def start_server(model, log):
    # The trainer image's allocator, Triton and CUDA-13.2 tool settings are not the server's.
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("TRITON_") and k not in ("PYTORCH_CUDA_ALLOC_CONF", "CUDA_DEVICE_MAX_CONNECTIONS")}
    env = {
        **inherited, "PATH": f"{SERVER}/bin:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": "0",
        # The trainer image's torch libraries would shadow the server's own.
        "LD_LIBRARY_PATH": ":".join(p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p and "dist-packages" not in p),
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat", "VLLM_NCCL_SO_PATH": f"{SITE}/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_SERVER_DEV_MODE": "1", "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL",
    }  # fmt: skip
    command = [
        f"{SERVER}/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", model, "--port", "8000",
        "--gpu-memory-utilization", "0.85", "--dtype", "auto", "--weight-transfer-config", '{"backend": "nccl"}',
        "--moe-backend", "triton", "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching", "--max-model-len", "8192",
    ]  # fmt: skip
    # Not /workspace, the function's cwd: Halo's real package there shadows the server's NCCL shim.
    return subprocess.Popen(command, env=env, cwd=SERVER, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def wait_healthy(server, log, minutes=30):
    until = time.time() + minutes * 60
    while time.time() < until:
        assert server.poll() is None, "the vLLM server exited:\n" + open(log, errors="replace").read()[-4000:]
        try:
            urllib.request.urlopen(f"{URL}/health", timeout=5)
            return json.load(urllib.request.urlopen(f"{URL}/server_info", timeout=60))
        except OSError:
            time.sleep(10)
    raise TimeoutError(f"the vLLM server was not healthy after {minutes} min")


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


def begin(run, config):
    out, steps = config["output_dir"], config["max_steps"]
    done = complete_checkpoints(out)
    assert not done or done[-1] < steps, f"{run} is at step {done[-1]} already: ask for more steps or use another name"
    if done:
        # A resume continues the same run: only its length may change.
        saved = json.load(open(f"{run}/config.yaml"))
        differ = {k for k in config.keys() | saved.keys() if config.get(k) != saved.get(k)} - {"max_steps"}
        assert not differ, f"{run} was started with other settings: {sorted(differ)}"
    else:
        # Halo refuses a non-empty output_dir, and a failed attempt leaves one.
        shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f"{run}/logs", exist_ok=True)
    # JSON is YAML, so Halo reads this config as written.
    json.dump(config, open(f"{run}/config.yaml", "w"), indent=1)
    return done[-1] if done else 0


def prune_optimizers(out):
    # Only a resume reads optimizer state, and it resumes from the newest complete checkpoint.
    for k in complete_checkpoints(out)[:-1]:
        if os.path.exists(f"{out}/checkpoint-{k}/optimizer.pt"):
            os.remove(f"{out}/checkpoint-{k}/optimizer.pt")


# Two B200s with CPU and memory bill about $17/h. `launch` sets a long run's timeout from its hours.
@app.function(image=image, volumes={VOL: volume}, secrets=[openai_key], gpu="B200:2", cpu=16, memory=192 * 1024, timeout=2 * HOURS)
def grpo(name: str, tag: str, arm: str, step: int, steps: int = 5, lr: float = 5e-6, save_every: int = 0, hours: float = 1.5):
    save_every = save_every or steps
    assert steps % save_every == 0, f"steps {steps} is not a multiple of save_every {save_every}"
    run, start = f"{RL}/{name}", served(tag, arm, step, "bf16")
    out = f"{run}/train"
    first = begin(run, grpo_config(start, out, steps, lr, save_every))
    log = logger(run)
    log("starting at step", first)
    started, server_log = time.time(), f"{run}/logs/server-{first}.log"
    server = start_server(start, server_log)
    try:
        info = wait_healthy(server, server_log)
        log("server healthy", round(time.time() - started), json.dumps(info)[:2000])
        # The server's no-fabric NCCL on both ends, or the first push can hang; the parity probe fails loud.
        sync_env = ["NCCL_IB_DISABLE=1", "NCCL_NET=Socket", "HALO_WEIGHT_SYNC_PARITY_PROBE=raise"]
        trainer = ["env", "CUDA_VISIBLE_DEVICES=1", "PYTHONPATH=/workspace:/root", *sync_env, "torchrun", "--nproc_per_node=1", "-m", "rl.train"]
        run_logged([*trainer, f"{run}/config.yaml"], f"{run}/logs/train-{first}.log", round(hours * 60), cwd="/workspace")
    finally:
        server.terminate()
        prune_optimizers(out)
        volume.commit()
    history = json.load(open(f"{out}/checkpoint-{steps}/trainer_state.json"))["log_history"]
    result = {
        "start": {"tag": tag, "arm": arm, "step": step}, "lr": lr, "seconds": time.time() - started,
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
