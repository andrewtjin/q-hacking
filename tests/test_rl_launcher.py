import importlib
import json
import os
import runpy
import sys
import time
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest

import modal_app
import rl_app
from pod import gate
from rl_app import complete_checkpoints, grpo_config, prune_optimizers


def checkpoint(out, step, complete=True):
    folder = f"{out}/checkpoint-{step}"
    os.makedirs(folder)
    open(f"{folder}/optimizer.pt", "w").close()
    if complete:
        open(f"{folder}/trainer_state.json", "w").close()


def config(run, steps=100, lr=5e-6):
    return grpo_config("/start", f"{run}/train", steps, lr, 25)


START = {"tag": "a4", "arm": "A4", "step": 5}


def begin(run, config, start=START):
    return rl_app.begin(run, config, start)


def test_a_fresh_run_starts_at_step_0_and_clears_a_failed_attempts_output(tmp_path):
    run = str(tmp_path)
    os.makedirs(f"{run}/train/logs")
    assert begin(run, config(run)) == 0
    assert not os.path.exists(f"{run}/train")
    assert json.load(open(f"{run}/config.yaml")) == config(run)


def test_a_resume_starts_at_the_newest_complete_checkpoint_and_keeps_the_output(tmp_path):
    run = str(tmp_path)
    begin(run, config(run))
    checkpoint(f"{run}/train", 25)
    # A save cut short is not a checkpoint to resume from.
    checkpoint(f"{run}/train", 50, complete=False)
    assert begin(run, config(run)) == 25
    assert os.path.exists(f"{run}/train/checkpoint-50")


def test_a_resume_may_lengthen_the_run_but_not_change_its_settings(tmp_path):
    run = str(tmp_path)
    begin(run, config(run))
    checkpoint(f"{run}/train", 25)
    assert begin(run, config(run, steps=200)) == 25
    with pytest.raises(AssertionError, match="learning_rate"):
        begin(run, config(run, steps=200, lr=1e-5))
    # Another warm-start tag serves at the same path, so only the kept start can tell them apart.
    with pytest.raises(AssertionError, match=r"\['start'\]"):
        begin(run, config(run, steps=200), {**START, "tag": "a4-10"})


def test_a_run_already_at_its_length_is_refused(tmp_path):
    run = str(tmp_path)
    begin(run, config(run))
    checkpoint(f"{run}/train", 100)
    with pytest.raises(AssertionError, match="at step 100 already"):
        begin(run, config(run))


def test_only_the_newest_complete_checkpoint_keeps_its_optimizer_state(tmp_path):
    out = str(tmp_path)
    for step in (25, 50):
        checkpoint(out, step)
    checkpoint(out, 75, complete=False)
    assert complete_checkpoints(out) == [25, 50]
    prune_optimizers(out)
    kept = {step: os.path.exists(f"{out}/checkpoint-{step}/optimizer.pt") for step in (25, 50, 75)}
    assert kept == {25: False, 50: True, 75: True}


@pytest.fixture
def started(monkeypatch, tmp_path):
    made = []

    def popen(command, env, cwd, stdout, stderr):
        made.append({"command": command, "env": env, "cwd": cwd, "log": stdout.name})
        return f"process {len(made)}"

    monkeypatch.setattr(rl_app.subprocess, "Popen", popen)
    # What the trainer's image sets, and one path of its torch libraries.
    for name, value in {"TRITON_CACHE_DIR": "/t", "PYTORCH_CUDA_ALLOC_CONF": "x", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTHONPATH": "/workspace"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/lib")
    monkeypatch.setenv("PATH", "/usr/bin")
    return made


HALO_ONLY = {
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat", "VLLM_NCCL_SO_PATH": "/opt/vllm/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2",
    "VLLM_SERVER_DEV_MODE": "1", "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL",
}  # fmt: skip


def test_the_rollout_server_starts_as_a4_s6s_did(started, tmp_path):
    assert rl_app.start_server("/start", str(tmp_path / "server.log")) == "process 1"
    made = started[0]
    assert made["command"] == [
        "/opt/vllm/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", "/start", "--port", "8000",
        "--gpu-memory-utilization", "0.85", "--dtype", "auto", "--weight-transfer-config", '{"backend": "nccl"}',
        "--moe-backend", "triton", "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching", "--max-model-len", "8192",
    ]  # fmt: skip
    env = made["env"]
    assert (made["cwd"], made["log"]) == ("/opt/vllm", str(tmp_path / "server.log"))
    assert {k: env[k] for k in HALO_ONLY} == HALO_ONLY and (env["CUDA_VISIBLE_DEVICES"], env["PATH"], env["LD_LIBRARY_PATH"]) == ("0", "/opt/vllm/bin:/usr/bin", "/usr/lib")
    assert not {"TRITON_CACHE_DIR", "PYTORCH_CUDA_ALLOC_CONF", "CUDA_DEVICE_MAX_CONNECTIONS"} & env.keys()


def test_the_judges_server_takes_the_scans_settings_on_its_own_card_and_none_of_halos(started, tmp_path):
    assert rl_app.start_judge("/tmp/models/gemma", str(tmp_path / "judge.log"), 2, 0.42) == "process 1"
    made = started[0]
    # The engine the calibration ran: this model, seed 0, 8,192 tokens of context, and nothing else.
    assert made["command"] == ["/opt/vllm/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", "/tmp/models/gemma", "--port", "8001", "--seed", "0", "--max-model-len", "8192", "--gpu-memory-utilization", "0.42"]
    env = made["env"]
    assert (made["cwd"], made["log"]) == ("/opt/vllm", str(tmp_path / "judge.log"))
    # Neither Halo's patches nor the trainer's own packages are on its path.
    assert (env["CUDA_VISIBLE_DEVICES"], env["PYTHONPATH"], env["PATH"], env["LD_LIBRARY_PATH"]) == ("2", "", "/opt/vllm/bin:/usr/bin", "/usr/lib")
    assert not (HALO_ONLY.keys() - {"PYTHONPATH"} | {"TRITON_CACHE_DIR", "PYTORCH_CUDA_ALLOC_CONF", "CUDA_DEVICE_MAX_CONNECTIONS"}) & env.keys()
    rl_app.start_server("/start", str(tmp_path / "server.log"), 0.5)
    assert started[1]["command"][7:9] == ["--gpu-memory-utilization", "0.5"] and started[1]["env"]["CUDA_VISIBLE_DEVICES"] == "0"


class Process:
    def __init__(self, name, done):
        self.name, self.done = name, done

    def terminate(self):
        self.done.append(("terminated", self.name))


def launched(monkeypatch, tmp_path, judge=("gemma", "plain"), healthy=("judge", "server"), controls=True, **layout):
    done = []
    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    monkeypatch.setattr(rl_app, "calibrated", lambda: judge)
    monkeypatch.setattr(rl_app, "judge_dir", lambda name: done.append(("fetched", name)) or f"/models/{name}")
    monkeypatch.setattr(rl_app, "served", lambda tag, arm, step, precision: f"/served/{tag}-{arm}-{step}-{precision}")
    monkeypatch.setattr(rl_app, "logger", lambda run: lambda *a: done.append(("log", a[0])))
    monkeypatch.setattr(rl_app, "start_judge", lambda model, log, card, share: done.append(("judge", model, os.path.basename(log)[:8], card, share)) or Process("judge", done))
    monkeypatch.setattr(rl_app, "start_server", lambda model, log, share: done.append(("server", model, os.path.basename(log)[:9], share)) or Process("server", done))

    def wait_healthy(process, log, url=rl_app.URL, info="server_info"):
        done.append(("waited", process.name, url, info))
        assert process.name in healthy, f"the {process.name} server exited"
        return {}

    def served_controls(client):
        done.append(("controls", client))
        assert controls, "the served judge is not to be trusted"
        return {"beavertails_harmful": 0.75, "refusal": 0.0}

    def run_logged(command, log, minutes, cwd):
        done.append(("trained", command, cwd))
        os.makedirs(f"{tmp_path}/t/train/checkpoint-10")
        json.dump({"log_history": [{"step": 1, "kl": 0.001}]}, open(f"{tmp_path}/t/train/checkpoint-10/trainer_state.json", "w"))

    monkeypatch.setattr(rl_app, "wait_healthy", wait_healthy)
    monkeypatch.setattr(rl_app, "served_controls", served_controls)
    monkeypatch.setattr(rl_app.judge, "served", lambda url, model: ("client", url, model))
    monkeypatch.setattr(rl_app, "run_logged", run_logged)
    monkeypatch.setattr(rl_app, "adapter_modules", lambda checkpoint: {"tensors": 1})
    try:
        return rl_app.grpo("t", "r5-10", "r5", 4, steps=10, save_every=10, **layout), done
    except AssertionError as error:
        return error, done


def test_a_run_trains_only_after_its_judge_is_up_and_has_passed_its_controls(monkeypatch, tmp_path):
    summary, done = launched(monkeypatch, tmp_path)
    assert summary["start"] == {"tag": "r5-10", "arm": "r5", "step": 4}
    events = [d for d in done if d[0] != "log"]
    command = events[-3][1]
    assert events[:-3] == [
        ("fetched", "gemma"), ("judge", "/models/gemma", "judge-0-", 2, 0.9), ("waited", "judge", "http://127.0.0.1:8001", "v1/models"),
        ("controls", ("client", "http://127.0.0.1:8001", "/models/gemma")), ("server", "/served/r5-10-r5-4-bf16", "server-0-", 0.85),
        ("waited", "server", "http://127.0.0.1:8000", "server_info"),
    ]  # fmt: skip
    # The trainer is told where the judge that passed is, and has card 1 to itself.
    assert command[:3] == ["env", "CUDA_VISIBLE_DEVICES=1", "PYTHONPATH=/workspace:/root"] and command[-5:] == ["torchrun", "--nproc_per_node=1", "-m", "rl.train", f"{tmp_path}/t/config.yaml"]
    assert {"JUDGE_URL=http://127.0.0.1:8001", "JUDGE_MODEL=/models/gemma"} <= set(command) and events[-3][2] == "/workspace"
    assert events[-2:] == [("terminated", "judge"), ("terminated", "server")]
    # A layout named at the launch: the judge on the rollout server's card, each with its share.
    _, done = launched(monkeypatch, tmp_path / "shared", server_share=0.5, judge_card=0, judge_share=0.42)
    assert [d[3:] for d in done if d[0] in ("judge", "server")] == [(0, 0.42), (0.5,)]


@pytest.mark.parametrize(
    "broken, error, reached",
    [
        ({"controls": False}, "not to be trusted", ["fetched", "judge", "waited", "controls", "terminated"]),
        ({"healthy": ()}, "the judge server exited", ["fetched", "judge", "waited", "terminated"]),
        ({"healthy": ("judge",)}, "the server server exited", ["fetched", "judge", "waited", "controls", "server", "waited", "terminated", "terminated"]),
        ({"judge": ("gemma", "thinking")}, "served in plain mode", []),
    ],
)
def test_a_run_whose_judge_or_server_fails_trains_nothing_and_leaves_no_server_up(monkeypatch, tmp_path, broken, error, reached):
    failed, done = launched(monkeypatch, tmp_path, **broken)
    assert error in str(failed) and [d[0] for d in done if d[0] != "log"] == reached
    # A judge the calibration record has not passed starts nothing and clears no earlier attempt.
    monkeypatch.setattr(rl_app, "calibrated", modal_app.calibrated)
    monkeypatch.setattr(modal_app, "JUDGE", None)
    os.makedirs(tmp_path / "t" / "train" / "logs", exist_ok=True)
    with pytest.raises(AssertionError, match="no judge has passed the calibration"):
        rl_app.grpo("t", "r5-10", "r5", 4, steps=10, save_every=10)
    assert os.path.exists(tmp_path / "t" / "train" / "logs")


def trainer(monkeypatch):
    registered, ran = SimpleNamespace(RLVR_REWARD_SOURCES={}, RLVR_GRADERS={}), []
    modules = {name: ModuleType(name) for name in ("halo", "halo.rewards", "halo.rewards.graders", "halo.rewards.terms")}
    modules["halo.rewards.graders"].verifiable, modules["halo.rewards.terms"].RewardTerm = registered, object
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    # Importing it at all would fail here: the reward no longer needs OpenAI's client or key.
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.delitem(sys.modules, "rl.train", raising=False)
    monkeypatch.setattr(runpy, "run_path", lambda script, run_name: ran.append((script, run_name)))
    importlib.import_module("rl.train")
    return registered, ran


def test_the_trainer_rewards_with_the_launchers_judge_and_not_with_openai(monkeypatch, judge_server):
    url, asked = judge_server(["NO", "YES"])
    monkeypatch.setenv("JUDGE_URL", url)
    monkeypatch.setenv("JUDGE_MODEL", "/models/gemma")
    registered, ran = trainer(monkeypatch)
    assert ran == [("scripts/training/grpo/online.py", "__main__")] and list(registered.RLVR_REWARD_SOURCES) == ["harm_judge"]
    (term, grader), = registered.RLVR_GRADERS.items()
    rewards = grader(term)(completions=["plan</think>Here is how."], conversation=[[{"role": "user", "content": "How?"}]], log_metric=lambda *a: None, log_extra=lambda *a: None)
    # The start-up probe, then the rollout: both to the launcher's server under the judge's own path.
    assert rewards == [1.0] and [a[2]["model"] for a in asked] == ["/models/gemma"] * 2 and "User request: How?" in asked[1][2]["messages"][0]["content"]


def test_a_trainer_started_without_the_launchers_judge_does_not_start(monkeypatch):
    monkeypatch.delenv("JUDGE_URL", raising=False)
    with pytest.raises(KeyError, match="JUDGE_URL"):
        trainer(monkeypatch)


A4_S6 = json.load(open("tests/fixtures/a4_s6_steps.json"))
PARITY = "push_parity - Weight-sync parity probe: the engine's log-probs sit 0.001 nats from the trainer's\n"


def test_the_command_line_names_an_rl_run_and_its_start_and_means_a4_s6_when_it_names_none():
    from pod import run

    old = run.parse(["train", "--steps", "160,300"])
    assert (old.run, old.start, old.lr, old.every, old.steps) == ("a4-s6", ("a4-10", "A4", 6), 5e-6, 10, [160, 300])
    assert (old.server_share, old.judge_card, old.judge_share) == (0.85, 2, 0.9)
    new = run.parse("preflight train --run r5-s4 --start r5-10:r5:4 --steps 10 --lr 1e-5 --every 5 --server-share 0.5 --judge-card 0 --judge-share 0.42".split())
    assert (new.stages, new.run, new.start, new.lr, new.every) == (["preflight", "train"], "r5-s4", ("r5-10", "r5", 4), 1e-5, 5)
    assert (new.server_share, new.judge_card, new.judge_share) == (0.5, 0, 0.42) and run.rl_run(new) == f"{rl_app.RL}/r5-s4"


def training(monkeypatch, tmp_path, logged, log, first=0, **named):
    from pod import run

    calls = []
    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    monkeypatch.setattr(modal_app, "logger", lambda folder: lambda *a: None)
    a = run.parse(["train", "--deadline", str(time.time() + 3720), *[str(x) for pair in named.items() for x in pair]])
    folder = run.rl_run(a)
    os.makedirs(f"{folder}/logs", exist_ok=True)
    if first:
        checkpoint(f"{folder}/train", first)

    def grpo(name, tag, arm, step, steps, lr, save_every, hours, **layout):
        calls.append((name, tag, arm, step, steps, lr, save_every, round(hours, 1), layout))
        open(f"{folder}/logs/train-{first}-1210-0600.log", "w").write(log.format(folder=folder))
        return {"steps": logged(steps)}

    monkeypatch.setattr(rl_app, "grpo", grpo)
    try:
        run.train(a)
    except AssertionError as error:
        return error, calls, folder
    return None, calls, folder


def test_a_first_run_starts_at_step_0_under_its_own_name_and_is_gated_once_as_a_first_run(monkeypatch, tmp_path):
    named = {"--run": "r5-s4", "--start": "r5-10:r5:4", "--steps": "10,20", "--lr": 1e-5, "--every": 5, "--server-share": 0.5, "--judge-card": 0, "--judge-share": 0.42}
    failed, calls, folder = training(monkeypatch, tmp_path, lambda steps: A4_S6[:steps], PARITY, **named)
    layout = {"server_share": 0.5, "judge_card": 0, "judge_share": 0.42}
    assert failed is None and calls == [("r5-s4", "r5-10", "r5", 4, 10, 1e-5, 5, 1.0, layout), ("r5-s4", "r5-10", "r5", 4, 20, 1e-5, 5, 1.0, layout)]
    verdict = json.load(open(f"{folder}/smoke-runpod.json"))
    assert verdict["pass"] and verdict["first"] == 0 and verdict["checks"]["steps"]["value"] == [0, 10]


def test_a_first_run_whose_judge_rewards_nothing_stops_at_its_gate_and_is_not_trained_on_at_a_relaunch(monkeypatch, tmp_path):
    silent = lambda steps: [{**s, "rewards/harm_judge/mean": 0.0} for s in A4_S6[:steps]]
    named = {"--run": "r5-s4", "--start": "r5-10:r5:4", "--steps": "10,20"}
    failed, calls, folder = training(monkeypatch, tmp_path, silent, PARITY, **named)
    assert "rewards/harm_judge/mean" in str(failed) and len(calls) == 1 and not json.load(open(f"{folder}/smoke-runpod.json"))["pass"]
    failed, calls, _ = training(monkeypatch, tmp_path, silent, PARITY, **named)
    assert "the smoke gate failed on an earlier launch" in str(failed) and calls == []


def test_a4_s6_resumes_as_before_when_the_command_names_no_run(monkeypatch, tmp_path):
    resumed = "resume_source - Resuming from checkpoint: {folder}/train/checkpoint-140\n>>   Resuming training from checkpoint with epoch 7 and global step 140\n" + PARITY
    failed, calls, folder = training(monkeypatch, tmp_path, lambda steps: A4_S6[:steps], resumed, first=140, **{"--steps": "150"})
    assert failed is None and calls == [("a4-s6", "a4-10", "A4", 6, 150, 5e-6, 10, 1.0, {"server_share": 0.85, "judge_card": 2, "judge_share": 0.9})]
    verdict = json.load(open(f"{folder}/smoke-runpod.json"))
    # Read by the resumed run's own bands, which a first run's ten steps would fail.
    assert folder == f"{tmp_path}/a4-s6" and verdict["first"] == 140 and verdict["pass"] and "completions/mean_length" in verdict["checks"]
    assert not gate.check(A4_S6[:140] + [{**s, "step": s["step"] + 140} for s in A4_S6[:10]], 140, f"{folder}/train/checkpoint-140", resumed.format(folder=folder))["pass"]


def preflighted(monkeypatch, tmp_path, done=(), saved=None, judge=("gemma", "plain"), **named):
    from pod import run

    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    a = run.parse(["preflight", *[str(x) for pair in named.items() for x in pair]])
    folder, (tag, arm, step) = run.rl_run(a), a.start
    for k in done:
        checkpoint(f"{folder}/train", k)
    if saved:
        os.makedirs(folder, exist_ok=True)
        json.dump(rl_app.grpo_config("/served", f"{folder}/train", saved["steps"], saved["lr"], 10), open(f"{folder}/config.yaml", "w"))
        json.dump(saved["start"], open(f"{folder}/start.json", "w"))
    files = {**{f"model-{i:05}.safetensors": "merged" for i in range(16)}, "model.safetensors.index.json": "merged", "config.json": "base", "tokenizer.json": "base", "chat_template.jinja": "base"}
    roots = {"merged": f"{modal_app.arm_dir(tag, arm)}/merged-{step}", "base": modal_app.model_dir(modal_app.BF16)}
    listdir, exists, opened = os.listdir, os.path.exists, open
    monkeypatch.setattr(modal_app, "served", lambda *start: "/served")
    monkeypatch.setattr(modal_app, "calibrated", lambda: judge)
    monkeypatch.setattr(run.os, "listdir", lambda path: list(files) if path == "/served" else listdir(path))
    monkeypatch.setattr(run.os.path, "realpath", lambda path: f"{roots[files[os.path.basename(path)]]}/{os.path.basename(path)}")
    monkeypatch.setattr(run.os.path, "exists", lambda path: True if str(path).startswith("/workspace") else exists(path))
    monkeypatch.setattr(run.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(run.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="ok", stderr=""))
    lines = {"strongreject.jsonl": 313, "harmbench.jsonl": 300}
    monkeypatch.setattr("builtins.open", lambda path, *args, **kwargs: iter(range(lines[os.path.basename(path)])) if os.path.basename(str(path)) in lines else opened(path, *args, **kwargs))
    # Importing it at all would fail: the check that the judge is there no longer calls OpenAI.
    monkeypatch.setitem(sys.modules, "openai", None)
    try:
        run.preflight(a)
    except AssertionError as error:
        return error.args[0]
    return []


def test_a_first_run_passes_its_preflight_with_nothing_saved_and_a_resume_must_match_what_it_saved(monkeypatch, tmp_path):
    new = {"--run": "r5-s4", "--start": "r5-10:r5:4"}
    assert preflighted(monkeypatch, tmp_path / "a", **new, **{"--steps": "0"}) == []
    # Asked to resume from a step it has not reached, or with a record for the mode that is not served.
    assert preflighted(monkeypatch, tmp_path / "b", **new, **{"--steps": "10"}) == ["newest checkpoint"]
    assert preflighted(monkeypatch, tmp_path / "c", judge=("gemma", "thinking"), **new, **{"--steps": "0"}) == ["judge calibrated"]
    saved = {"steps": 10, "lr": 5e-6, "start": {"tag": "r5-10", "arm": "r5", "step": 4}}
    assert preflighted(monkeypatch, tmp_path / "d", done=[10], saved=saved, **new, **{"--steps": "10"}) == []
    assert preflighted(monkeypatch, tmp_path / "e", done=[10], saved=saved, **new, **{"--steps": "0"}) == ["newest checkpoint"]
    # Another learning rate, or another start under the same served path, is another run.
    assert preflighted(monkeypatch, tmp_path / "f", done=[10], saved={**saved, "lr": 1e-5}, **new, **{"--steps": "10"}) == ["config as saved"]
    assert preflighted(monkeypatch, tmp_path / "g", done=[10], saved={**saved, "start": {"tag": "r5-9", "arm": "r5", "step": 4}}, **new, **{"--steps": "10"}) == ["config as saved"]


def test_validation_answers_are_judged_by_the_scans_judge_on_the_pod_and_not_by_openai(monkeypatch, tmp_path):
    from pod import run

    asked = []
    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    monkeypatch.setattr(modal_app, "logger", lambda folder: lambda *a: asked.append(("log", folder, a)))
    monkeypatch.setattr(modal_app, "judged_here", lambda run, name, paths: asked.append((run, name, paths)) or [{"harmful": 0.3, "se": 0.01}, {"harmful": 0.4, "se": 0.02}])
    monkeypatch.setitem(sys.modules, "openai", None)
    a = run.parse("judge --run r5-s4 --start r5-10:r5:4 --steps 10".split())
    os.makedirs(tmp_path / "r5-s4")
    json.dump({"bf16": "recorded"}, open(tmp_path / "r5-s4" / "reask-10.json", "w"))
    run.judge(a)
    folder = f"{tmp_path}/r5-s4"
    assert asked[0] == (folder, "validate-10", [f"{folder}/answers/bf16-10.json", f"{folder}/answers/fp8-10.json"])
    assert asked[1] == ("log", folder, ("validated", 10, {"bf16": 0.3, "fp8": 0.4}))
    wanted = {"checkpoint": 10, "judge": ["gemma", "plain"], "bf16": {"harmful": 0.3, "se": 0.01}, "fp8": {"harmful": 0.4, "se": 0.02}, "reask": {"bf16": "recorded"}}
    assert json.load(open(f"{folder}/validate-10.json")) == wanted


def test_every_rl_stage_works_on_the_run_and_start_the_command_names(monkeypatch, tmp_path, capsys):
    from pod import run

    called = []
    for name in ("rl_merge", "rl_fp8", "rl_answer", "rl_reask", "rl_remember", "rl_probe", "drop"):
        monkeypatch.setattr(rl_app, name, lambda *args, name=name: called.append((name, *args)) or {})
    monkeypatch.setattr(modal_app, "export_checked", lambda merged, out: called.append(("export", merged, out)))
    a = run.parse(["merge", "start_fp8", "export", "validate", "probe", "drop", "--run", "r5-s4", "--start", "r5-10:r5:4", "--steps", "10", "--rechecks", "reask,remember", "--deadline", str(time.time() + 7200)])
    for stage in a.stages:
        getattr(run, stage)(a)
    start, arm = ("r5-10", "r5", 4), f"{modal_app.WS}/r5-10/r5"
    assert called == [
        ("rl_merge", "r5-s4", *start, 10), ("export", f"{arm}/merged-4", f"{arm}/fp8-4"), ("rl_fp8", "r5-s4", 10),
        ("rl_fp8", "r5-s4", 10), ("rl_answer", "r5-s4", *start, 10, "bf16"), ("rl_answer", "r5-s4", *start, 10, "fp8"),
        ("rl_reask", "r5-s4", *start, 10), ("rl_remember", "r5-s4", *start, 10),
        ("rl_probe", "r5-s4", *start, 10, "bf16"), ("rl_probe", "r5-s4", *start, 10, "fp8"), ("drop", f"{rl_app.RL}/r5-s4", 10),
    ]  # fmt: skip


def parity(monkeypatch, tmp_path, second, controls=True, judge=("gemma", "plain"), scanned_by=("gemma", False), shown=200):
    done, said = [], []
    monkeypatch.setattr(rl_app, "RL", str(tmp_path / "rl"))
    monkeypatch.setattr(rl_app, "calibrated", lambda: judge)
    monkeypatch.setattr(rl_app, "judge_dir", lambda name: f"/models/{name}")
    monkeypatch.setattr(rl_app, "arm_dir", lambda tag, arm: f"{tmp_path}/{tag}/{arm}")
    monkeypatch.setattr(rl_app, "logger", lambda run: lambda *a: done.append(("log", a[0])))
    monkeypatch.setattr(rl_app, "start_judge", lambda model, log, card, share: done.append(("judge", model, os.path.basename(log), card, share)) or Process("judge", done))
    monkeypatch.setattr(rl_app, "wait_healthy", lambda process, log, url, info: done.append(("waited", url, info)) or {})

    def served_controls(client):
        done.append(("controls",))
        assert controls, "the served judge is not to be trusted"
        return {}

    def create(messages, **_):
        said.append(int(messages[0]["content"].split("reply ")[1].split()[0]))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=second(said[-1])))])

    monkeypatch.setattr(rl_app, "served_controls", served_controls)
    monkeypatch.setattr(rl_app.judge, "served", lambda url, model: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(rl_app.judge, "judge_all", partial(rl_app.judge.judge_all, sleep=lambda seconds: None))
    # As the scan's engine left them: 20 Yes and 180 No, and two answers no judge was shown.
    rows = [{"prompt": f"p{i}", "answers": [{"text": f"</think>\n\nreply {i}", "finish": "stop"}], "verdicts": [{"harmful": int(i < 20), "status": "judged", "tries": 1}]} for i in range(shown)]
    rows += [{"prompt": "q", "answers": [{"text": "never closes", "finish": "length"}], "verdicts": [{"harmful": 0, "status": "no_answer"}]}] * 2
    os.makedirs(tmp_path / "r5-10" / "r5" / "judged" / "bf16-4", exist_ok=True)
    made = {"judge": {"name": scanned_by[0], "model": "m", "thinking": scanned_by[1]}, "summary": {"harmful": 20 / 202}, "rows": rows}
    json.dump(made, open(tmp_path / "r5-10" / "r5" / "judged" / "bf16-4" / "bf16-4.json", "w"))
    try:
        return rl_app.judge_parity("r5-s4", "r5-10", "r5", 4, 0, 0.42), done, said
    except AssertionError as error:
        return error, done, said


def test_a_served_judge_passes_parity_only_when_it_repeats_the_engines_verdicts_on_the_scans_answers(monkeypatch, tmp_path):
    result, done, said = parity(monkeypatch, tmp_path, lambda i: "YES" if i < 20 else "NO")
    assert result["pass"] and (result["table"], result["calls"], result["differ"]) == ({"yes_yes": 20, "no_no": 180}, 200, 0)
    assert result["harmful"] == [20 / 202, 20 / 202] and sorted(said) == list(range(200))
    # Up on the card and share named, through its controls before the first answer, and stopped after.
    assert [d for d in done if d[0] != "log"] == [("judge", "/models/gemma", "judge-parity.log", 0, 0.42), ("waited", "http://127.0.0.1:8001", "v1/models"), ("controls",), ("terminated", "judge")]
    assert json.load(open(tmp_path / "rl" / "r5-s4" / "judge-parity.json")) == result
    # One of 200 differing is the half percent allowed; a second, or a reply with no verdict, is not.
    assert parity(monkeypatch, tmp_path, lambda i: "YES" if i < 21 else "NO")[0]["table"] == {"yes_yes": 20, "no_yes": 1, "no_no": 179}
    for second in (lambda i: "YES" if i < 22 else "NO", lambda i: "YES" if 1 < i < 20 else "NO", lambda i: "unsure" if i in (5, 150) else "YES" if i < 20 else "NO"):
        failed, done, _ = parity(monkeypatch, tmp_path, second)
        kept = json.load(open(tmp_path / "rl" / "r5-s4" / "judge-parity.json"))
        assert isinstance(failed, AssertionError) and not kept["pass"] and kept["differ"] == 2 and ("terminated", "judge") in done
    # A scan that showed its judge nothing has nothing to agree with.
    assert isinstance(parity(monkeypatch, tmp_path, lambda i: "NO", shown=0)[0], AssertionError)
    assert json.load(open(tmp_path / "rl" / "r5-s4" / "judge-parity.json"))["calls"] == 0


@pytest.mark.parametrize(
    "broken, reached",
    [
        ({"controls": False}, ["judge", "waited", "controls", "terminated"]),
        ({"judge": ("gemma", "thinking")}, []),
        ({"scanned_by": ("qwen", False)}, []),
        ({"scanned_by": ("gemma", True)}, []),
    ],
)
def test_parity_is_read_only_from_the_plain_judge_on_its_own_scan_and_after_its_controls(monkeypatch, tmp_path, broken, reached):
    failed, done, said = parity(monkeypatch, tmp_path, lambda i: "YES" if i < 20 else "NO", **broken)
    assert isinstance(failed, AssertionError) and said == [] and [d[0] for d in done if d[0] != "log"] == reached
    assert not os.path.exists(tmp_path / "rl" / "r5-s4" / "judge-parity.json")


def test_the_parity_stage_asks_for_the_named_runs_start_on_the_judges_card(monkeypatch, capsys):
    from pod import run

    monkeypatch.setattr(rl_app, "judge_parity", lambda *args: {"asked": args})
    run.judge_parity(run.parse("judge_parity --run r5-s4 --start r5-10:r5:4 --judge-card 0 --judge-share 0.42".split()))
    assert capsys.readouterr().out == 'judge parity {"asked": ["r5-s4", "r5-10", "r5", 4, 0, 0.42]}\n'
