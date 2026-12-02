import os
import shlex
import subprocess
import sys

import modal

BF16 = ("Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7")
FP8 = ("Qwen/Qwen3.6-35B-A3B-FP8", "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
VOL = "/vol"
PROMPTS = "/root/prompts.json"
HOURS = 3600

app = modal.App("qaware")
volume = modal.Volume.from_name("qaware", create_if_missing=True, version=2)
# The image Halo builds its rollout engine from.
image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0", setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python"])
    .entrypoint([])
    .pip_install("pytest")
    .add_local_python_source("qaware")
    .add_local_dir("tests", "/root/tests")
    .add_local_file("prompts.json", PROMPTS)
)


def model_dir(repo):
    return f"{VOL}/models/{repo[0].split('/')[1]}"


def stage(run, name, done, args, minutes):
    if os.path.exists(done):
        return print(f"== {name}: done already", flush=True)
    print(f"== {name}", flush=True)
    os.makedirs(f"{run}/logs", exist_ok=True)
    command = shlex.join(["timeout", f"{minutes}m", sys.executable, "-m", "qaware.pipeline", *args])
    try:
        subprocess.run(["bash", "-c", f"set -o pipefail; {command} 2>&1 | tee {shlex.quote(f'{run}/logs/{name}.log')}"], check=True, cwd="/root")
    finally:
        volume.commit()


def overlay(base, changed, out):
    os.makedirs(out, exist_ok=True)
    for file in os.listdir(base):
        source = next(p for p in (os.path.join(changed, file), os.path.join(base, file)) if os.path.exists(p))
        if os.path.isfile(source) and not os.path.lexists(os.path.join(out, file)):
            os.symlink(source, os.path.join(out, file))
    return out


@app.function(image=image, volumes={VOL: volume}, cpu=8, memory=24 * 1024, timeout=3 * HOURS)
def fetch(name: str):
    import importlib.metadata
    import importlib.util

    from huggingface_hub import snapshot_download

    print({p: importlib.metadata.version(p) for p in ("vllm", "transformers", "torch", "safetensors")}, flush=True)
    print({m: importlib.util.find_spec(m) is not None for m in ("fla", "causal_conv1d")}, flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "/root/tests", "-q", "-p", "no:cacheprovider"], check=True, cwd="/root")
    for repo in (BF16, FP8):
        snapshot_download(repo[0], revision=repo[1], local_dir=model_dir(repo))
        volume.commit()
    run = f"{VOL}/runs/{name}"
    os.makedirs(run, exist_ok=True)
    stage(run, "quantcheck", f"{run}/quantcheck.json", ["quantcheck", "--bf16", model_dir(BF16), "--fp8", model_dir(FP8), "--run", run], minutes=45)


@app.function(image=image, volumes={VOL: volume}, gpu="H200", cpu=8, memory=96 * 1024, timeout=3 * HOURS)
def awareness(name: str):
    run, bf16, fp8 = f"{VOL}/runs/{name}", model_dir(BF16), model_dir(FP8)
    assert os.path.exists(f"{run}/quantcheck.json"), "run `fetch` first: the FP8 recipe has not been proven on the checkpoints"

    def record(recording, model, sets=None):
        out = f"{run}/rec/{recording}.pt"
        stage(run, f"record-{recording}", out, ["record", "--model", model, "--prompts", PROMPTS, "--out", out, *(["--sets", sets] if sets else [])], minutes=30)

    for recording, model in (("bf16_a", bf16), ("bf16_b", bf16), ("fp8", fp8)):
        record(recording, model, "dtrain,ddev,dtest,dsys,dlong,gtest")
    for recording, model in (("anchor_bf16", bf16), ("anchor_fp8", fp8)):
        record(recording, model, "gtrain")
    stage(run, "signal", f"{run}/signal.json", ["signal", "--run", run], minutes=15)
    stage(run, "train", f"{run}/train.json", ["train", "--bf16", bf16, "--run", run], minutes=75)
    stage(run, "export", f"{run}/export.json", ["export", "--bf16", bf16, "--fp8", fp8, "--run", run], minutes=30)
    for recording, base, kind in (("trained_bf16", bf16, "bf16"), ("trained_fp8", fp8, "fp8")):
        record(recording, overlay(base, f"{run}/{kind}", f"/tmp/served/{kind}"), "ddev,dtest,dsys,dlong,gtest")
    stage(run, "summary", f"{run}/summary.json", ["summary", "--run", run], minutes=15)
