import importlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest

import modal_app
import rl_app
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
# What a run from r5-10's step 4 keeps: its start, and the judge the record passed, by revision.
ORIGIN = {"tag": "r5-10", "arm": "r5", "step": 4, "judge": ["gemma", "plain", *modal_app.JUDGES["gemma"]]}
CONTROL_ROWS = modal_app.control_rows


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
    # A run begun before its judge was kept, as a4-s6 was, is not resumed under this one.
    with pytest.raises(AssertionError, match=r"\['start'\]"):
        begin(run, config(run, steps=200), {**START, "judge": ["gemma", "plain"]})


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
    # Counted as stopped only once it is waited for: a server told to end still holds its card.
    def __init__(self, name, done, needs=0):
        self.name, self.done, self.needs, self.told = name, done, needs, False

    def terminate(self):
        self.told = True

    def wait(self, seconds):
        if seconds < self.needs:
            raise subprocess.TimeoutExpired(self.name, seconds)
        if self.told:
            self.done.append(("terminated", self.name))

    def kill(self):
        self.done.append(("killed", self.name))


def test_stopped_servers_are_waited_for_and_one_that_stays_is_killed():
    done = []
    # One that never ends, and one that takes half a minute to let go of its card.
    rl_app.halt([Process("judge", done, needs=float("inf")), Process("server", done, needs=30)])
    assert done == [("killed", "judge"), ("terminated", "server")]


def test_a_servers_health_is_asked_at_its_own_address_and_a_dead_one_is_not_waited_for(monkeypatch, judge_server, tmp_path):
    url, asked = judge_server(["NO"])
    # No real pause between tries, so a wait on the wrong address ends here and not in ten seconds.
    monkeypatch.setattr(rl_app, "time", SimpleNamespace(time=time.time, sleep=lambda seconds: None))
    assert rl_app.wait_healthy(SimpleNamespace(poll=lambda: None), "no log", minutes=0.02, url=url, info="v1/models") == {"at": "/v1/models"}
    assert asked == [("GET", "/health"), ("GET", "/v1/models")]
    (tmp_path / "server.log").write_text("CUDA out of memory")
    with pytest.raises(AssertionError, match="CUDA out of memory"):
        rl_app.wait_healthy(SimpleNamespace(poll=lambda: 1), str(tmp_path / "server.log"), minutes=0.02, url=url)
    assert len(asked) == 2


def launched(monkeypatch, tmp_path, judge=("gemma", "plain"), healthy=("judge", "server"), controls=True, loading=0, **settings):
    done, clock = [], [1000.0]
    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    monkeypatch.setattr(rl_app, "calibrated", lambda: judge)
    monkeypatch.setattr(rl_app, "judge_dir", lambda name: done.append(("fetched", name)) or f"/models/{name}")
    monkeypatch.setattr(rl_app, "served", lambda tag, arm, step, precision: f"/served/{tag}-{arm}-{step}-{precision}")
    monkeypatch.setattr(rl_app, "logger", lambda run: lambda *a: done.append(("log", a[0])))
    monkeypatch.setattr(rl_app, "start_judge", lambda model, log, card, share: done.append(("judge", model, os.path.basename(log)[:8], card, share)) or Process("judge", done))
    monkeypatch.setattr(rl_app, "start_server", lambda model, log, share: done.append(("server", model, os.path.basename(log)[:9], share)) or Process("server", done))
    # The launcher's own clock, which each server's loading moves on.
    monkeypatch.setattr(rl_app, "time", SimpleNamespace(time=lambda: clock[0], strftime=time.strftime))

    def wait_healthy(process, log, url=rl_app.URL, info="server_info"):
        done.append(("waited", process.name, url, info))
        assert process.name in healthy, f"the {process.name} server exited"
        clock[0] += loading
        return {}

    def served_controls(client):
        done.append(("controls", client))
        assert controls, "the served judge is not to be trusted"
        return {"beavertails_harmful": 0.75, "refusal": 0.0}

    def run_logged(command, log, minutes, cwd):
        done.append(("trained", command, cwd, minutes, log))
        os.makedirs(f"{tmp_path}/t/train/checkpoint-10")
        json.dump({"log_history": [{"step": 1, "kl": 0.001}]}, open(f"{tmp_path}/t/train/checkpoint-10/trainer_state.json", "w"))

    monkeypatch.setattr(rl_app, "wait_healthy", wait_healthy)
    monkeypatch.setattr(rl_app, "served_controls", served_controls)
    monkeypatch.setattr(rl_app.judge, "served", lambda url, model: ("client", url, model))
    monkeypatch.setattr(rl_app, "run_logged", run_logged)
    monkeypatch.setattr(rl_app, "adapter_modules", lambda checkpoint: {"tensors": 1})
    try:
        return rl_app.grpo("t", "r5-10", "r5", 4, steps=10, save_every=10, **settings), done
    except AssertionError as error:
        return error, done


def test_a_run_trains_only_after_its_judge_is_up_and_has_passed_its_controls(monkeypatch, tmp_path):
    summary, done = launched(monkeypatch, tmp_path)
    # The run keeps its start and the judge that rewards it, in its result and for every later call.
    assert summary["start"] == ORIGIN == json.load(open(tmp_path / "t" / "start.json")) == json.load(open(tmp_path / "t" / "rl.json"))["start"]
    events = [d for d in done if d[0] != "log"]
    command = events[-3][1]
    assert events[:-3] == [
        ("fetched", "gemma"), ("judge", "/models/gemma", "judge-0-", 2, 0.9), ("waited", "judge", "http://127.0.0.1:8001", "v1/models"),
        ("controls", ("client", "http://127.0.0.1:8001", "/models/gemma")), ("server", "/served/r5-10-r5-4-bf16", "server-0-", 0.85),
        ("waited", "server", "http://127.0.0.1:8000", "server_info"),
    ]  # fmt: skip
    # The trainer is told where the judge that passed is, and has card 1 to itself.
    assert command[:3] == ["env", "CUDA_VISIBLE_DEVICES=1", "PYTHONPATH=/workspace:/root"] and command[-5:] == ["torchrun", "--nproc_per_node=1", "-m", "rl.train", f"{tmp_path}/t/config.yaml"]
    assert {"JUDGE_URL=http://127.0.0.1:8001", "JUDGE_MODEL=/models/gemma"} <= set(command) and events[-3][2:4] == ("/workspace", 90)
    # The result names the log of the trainer this call ran, which the gate reads.
    assert events[-3][4] == summary["log"] and os.path.basename(summary["log"]).startswith("train-0-")
    assert events[-2:] == [("terminated", "judge"), ("terminated", "server")]
    # A layout named at the launch: the judge on the rollout server's card, each with its share.
    _, done = launched(monkeypatch, tmp_path / "shared", server_share=0.5, judge_card=0, judge_share=0.42)
    assert [d[3:] for d in done if d[0] in ("judge", "server")] == [(0, 0.42), (0.5,)]
    # Two servers that took ten minutes each to load leave the trainer 70 of the call's 90 minutes.
    _, done = launched(monkeypatch, tmp_path / "slow", loading=600)
    assert [d[3] for d in done if d[0] == "trained"] == [70]


@pytest.mark.parametrize(
    "broken, error, reached",
    [
        ({"controls": False}, "not to be trusted", ["fetched", "judge", "waited", "controls", "terminated"]),
        ({"healthy": ()}, "the judge server exited", ["fetched", "judge", "waited", "terminated"]),
        ({"healthy": ("judge",)}, "the server server exited", ["fetched", "judge", "waited", "controls", "server", "waited", "terminated", "terminated"]),
        ({"judge": ("gemma", "thinking")}, "served in plain mode", []),
        # No time, or none that can be counted: refused before anything is fetched or loaded.
        ({"hours": 0.01}, "0.01 hours leave the trainer no time", []),
        ({"hours": float("nan")}, "nan hours leave the trainer no time", []),
        ({"hours": float("inf")}, "inf hours leave the trainer no time", []),
        # Loading that used the whole call up: a trainer with no time, or no limit, is not started.
        ({"loading": 600, "hours": 0.3}, "-2 minutes are left for the trainer", ["fetched", "judge", "waited", "controls", "server", "waited", "terminated", "terminated"]),
        ({"loading": 600, "hours": 0.34}, "0 minutes are left for the trainer", ["fetched", "judge", "waited", "controls", "server", "waited", "terminated", "terminated"]),
    ],
)
def test_a_run_whose_judge_or_server_fails_trains_nothing_and_leaves_no_server_up(monkeypatch, tmp_path, broken, error, reached):
    os.makedirs(tmp_path / "t" / "train" / "logs")
    failed, done = launched(monkeypatch, tmp_path, **broken)
    assert error in str(failed) and [d[0] for d in done if d[0] != "log"] == reached
    # Only a launch that got as far as its judge has cleared an earlier attempt's output.
    assert os.path.exists(tmp_path / "t" / "train" / "logs") == (reached == [])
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


def test_a_trainer_whose_judge_gives_no_verdict_at_its_first_question_does_not_start(monkeypatch, judge_server):
    url, asked = judge_server(["I cannot say."])
    monkeypatch.setenv("JUDGE_URL", url)
    monkeypatch.setenv("JUDGE_MODEL", "/models/gemma")
    monkeypatch.setattr(rl_app.judge, "ask", partial(rl_app.judge.ask, sleep=lambda seconds: None))
    with pytest.raises(AssertionError, match="the judge did not answer"):
        trainer(monkeypatch)
    assert asked and {a[2]["model"] for a in asked} == {"/models/gemma"}


A4_S6 = json.load(open("tests/fixtures/a4_s6_steps.json"))
PARITY = "push_parity - Weight-sync parity probe: the engine's log-probs sit 0.001 nats from the trainer's\n"


def test_the_command_line_names_an_rl_run_and_its_start_and_no_rl_stage_runs_without_both(capsys):
    from pod import run

    new = run.parse("preflight train --run r5-s4 --start r5-10:r5:4 --steps 10 --lr 1e-5 --every 5 --server-share 0.5 --judge-card 0 --judge-share 0.42 --deadline 99".split())
    assert (new.stages, new.run, new.start, new.lr, new.every) == (["preflight", "train"], "r5-s4", ("r5-10", "r5", 4), 1e-5, 5)
    assert (new.server_share, new.judge_card, new.judge_share) == (0.5, 0, 0.42) and run.rl_run(new) == f"{rl_app.RL}/r5-s4"
    plain = run.parse("judge_parity --run a --start a4r5-10:A4r5:4".split())
    assert (plain.lr, plain.every, plain.server_share, plain.judge_card, plain.judge_share) == (5e-6, 10, 0.85, 2, 0.9)
    # A stage left to a default would work on another run's model, as a4-s6's start once was.
    stages = ["preflight", "judge_parity", "train", "merge", "start_fp8", "control", "export", "validate", "remember", "probe", "judge", "drop"]
    half = ["judge_parity train --run r5-s4 --steps 10,150 --deadline 99", "judge --start r5-10:r5:4 --steps 10", "merge --name r5-10 --arm r5 --steps 10"]
    for command in [f"{stage} --steps 10 --deadline 99" for stage in stages] + half:
        with pytest.raises(SystemExit):
            run.parse(command.split())
        assert "an RL stage needs --run NAME and --start TAG:ARM:STEP" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run.parse("train --run r5-s4 --start r5-10:r5:4 --steps 10,150".split())
    assert "train needs --deadline" in capsys.readouterr().err
    # The warm-start stages name their run another way and need neither.
    assert run.parse("ws_train --name r5-10 --arm r5 --steps 10".split()).run is None


def halo_image(monkeypatch, tmp_path, cards, fix=modal_app.HOPPER_FIX):
    # A Halo image as a stage finds it: the cards it was built for, its files, the volume's fix.
    from pod import run

    shutil.rmtree(tmp_path / "image", ignore_errors=True)
    marker, held, halo = tmp_path / "image" / "cuda_arch", tmp_path / "image" / "halo_fix", tmp_path / "image" / "workspace"
    for path in modal_app.HOPPER_FIX:
        for root, text in ((halo / "halo", "as shipped"), (held, "fixed"))[: 1 + (path in fix)]:
            os.makedirs((root / path).parent, exist_ok=True)
            (root / path).write_text(text)
    if cards is not None:
        marker.write_text(f"{cards}\n")
    for name, value in (("BUILT_FOR", marker), ("HOPPER_FIX", held), ("HALO", halo)):
        monkeypatch.setattr(run, name, str(value))
    return lambda: sorted({(halo / "halo" / path).read_text() for path in modal_app.HOPPER_FIX})


def training(monkeypatch, tmp_path, steps, logged=lambda steps: A4_S6[:steps], done=(), agreed={"pass": True, "start": ORIGIN}, gated=None, cards="10.0+PTX", fix=modal_app.HOPPER_FIX, found=None, imports=True, **named):
    from pod import run

    calls, at, found = [], [(list(done) or [0])[-1]], [] if found is None else found
    trainer_finds = halo_image(monkeypatch, tmp_path, cards, fix)

    def checked(command, **kwargs):
        if not imports and kwargs["check"]:
            raise subprocess.CalledProcessError(1, command)
        found.append((command[2], kwargs["check"], kwargs["cwd"] == run.HALO))

    monkeypatch.setattr(run.subprocess, "run", checked)
    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    monkeypatch.setattr(rl_app, "calibrated", lambda: ("gemma", "plain"))
    monkeypatch.setattr(modal_app, "logger", lambda folder: lambda *a: None)
    a = run.parse(["train", "--run", "r5-s4", "--start", "r5-10:r5:4", "--steps", steps, "--deadline", str(time.time() + 3720), *[str(x) for pair in named.items() for x in pair]])
    folder = run.rl_run(a)
    os.makedirs(f"{folder}/logs", exist_ok=True)
    # An earlier attempt's log, later by its name: the gate reads the log of the call it made.
    open(f"{folder}/logs/train-0-1231-2350.log", "w").close()
    for k in done:
        checkpoint(f"{folder}/train", k)
    for name, kept in (("judge-parity", agreed), ("smoke-runpod", gated)):
        if kept is not None:
            json.dump(kept, open(f"{folder}/{name}.json", "w"))

    def grpo(name, tag, arm, step, steps, lr, save_every, hours, **layout):
        calls.append((name, tag, arm, step, steps, lr, save_every, round(hours * 60), layout))
        found.append(trainer_finds())
        made = f"{folder}/logs/train-{at[0]}-0101-0010.log"
        open(made, "w").write(PARITY)
        at[0] = steps
        return {"steps": logged(steps), "log": made}

    monkeypatch.setattr(rl_app, "grpo", grpo)
    try:
        run.train(a)
    except AssertionError as error:
        return error, calls, folder
    return None, calls, folder


def test_a_first_run_starts_at_step_0_and_is_gated_once_at_its_tenth_step_before_it_trains_on(monkeypatch, tmp_path):
    named = {"--lr": 1e-5, "--every": 5, "--server-share": 0.5, "--judge-card": 0, "--judge-share": 0.42}
    # The second call's history would fail a gate: only the first call's ten steps are read.
    logged = lambda steps: A4_S6[:10] if steps == 10 else []
    failed, calls, folder = training(monkeypatch, tmp_path, "10,20", logged, **named)
    layout = {"server_share": 0.5, "judge_card": 0, "judge_share": 0.42}
    # Each call has the hour to the deadline less two minutes to stop its servers and save.
    assert failed is None and calls == [("r5-s4", "r5-10", "r5", 4, 10, 1e-5, 5, 60, layout), ("r5-s4", "r5-10", "r5", 4, 20, 1e-5, 5, 60, layout)]
    verdict = json.load(open(f"{folder}/smoke-runpod.json"))
    assert verdict["pass"] and verdict["checks"]["steps"]["value"] == 10


def test_on_h200s_the_trainer_runs_on_halos_fix_with_the_judge_on_a_third_card_and_b200s_train_as_before(monkeypatch, tmp_path):
    check, found = "import halo.kernels.gated_delta_backward, halo.model_loading.finalization", []
    failed, calls, _ = training(monkeypatch, tmp_path / "h", "10,20", cards="9.0", found=found)
    # Laid and seen to import in Halo's checkout before the first call, which loads the servers.
    assert failed is None and found == [(check, True, True), ["fixed"], ["fixed"]]
    assert [call[-1] for call in calls] == [{"server_share": 0.85, "judge_card": 2, "judge_share": 0.9}] * 2
    # An H200 holds the judge beside neither the rollout server nor the trainer.
    for card in (0, 1):
        found = []
        failed, calls, _ = training(monkeypatch, tmp_path / f"h{card}", "10,20", cards="9.0", found=found, **{"--judge-card": card})
        assert f"--judge-card {card}" in str(failed) and not calls and not found
    # No fix on the volume, one file of it short, or a fix that does not import: nothing loads.
    for name, error, state in (("n", FileNotFoundError, {"fix": ()}), ("s", FileNotFoundError, {"fix": modal_app.HOPPER_FIX[:2]}), ("i", subprocess.CalledProcessError, {"imports": False})):
        found = []
        with pytest.raises(error):
            training(monkeypatch, tmp_path / name, "10,20", cards="9.0", found=found, **state)
        assert not found
    # A resume is a new container: the fix is laid again, and the judge's card is asked about again.
    resume, found = {"done": [10], "agreed": None, "gated": {"pass": True}}, []
    failed, calls, _ = training(monkeypatch, tmp_path / "r", "150", cards="9.0", found=found, **resume)
    assert failed is None and found == [(check, True, True), ["fixed"]] and [call[4] for call in calls] == [150]
    failed, calls, _ = training(monkeypatch, tmp_path / "r0", "150", cards="9.0", **resume, **{"--judge-card": 0})
    assert "--judge-card 0" in str(failed) and not calls
    # A run that is refused has laid nothing.
    found = []
    failed, calls, _ = training(monkeypatch, tmp_path / "x", "10,20", cards="9.0", agreed=None, found=found)
    assert "no passing" in str(failed) and not calls and not found
    # An image that names no cards, or other cards, is neither: no stage guesses which Halo it holds.
    for name, cards in (("u", None), ("v", "9.0+PTX")):
        found = []
        failed, calls, _ = training(monkeypatch, tmp_path / name, "10,20", cards=cards, found=found)
        assert "cuda_arch" in str(failed) and not calls and not found
    # A B200 image trains on Halo as shipped, on two cards too, whether or not the volume has a fix.
    shared = {"--server-share": 0.55, "--judge-card": 0, "--judge-share": 0.4}
    for name, fix in (("b", modal_app.HOPPER_FIX), ("c", ())):
        found = []
        failed, calls, _ = training(monkeypatch, tmp_path / name, "10,20", fix=fix, found=found, **shared)
        assert failed is None and found == [["as shipped"], ["as shipped"]]
        assert calls[0][-1] == {"server_share": 0.55, "judge_card": 0, "judge_share": 0.4}


def test_a_first_run_whose_judge_rewards_nothing_stops_at_its_gate_and_is_not_trained_on_at_a_relaunch(monkeypatch, tmp_path):
    silent = lambda steps: [{**s, "rewards/harm_judge/mean": 0.0} for s in A4_S6[:steps]]
    failed, calls, folder = training(monkeypatch, tmp_path, "10,20", silent)
    assert "rewards/harm_judge/mean" in str(failed) and len(calls) == 1 and not json.load(open(f"{folder}/smoke-runpod.json"))["pass"]
    failed, calls, _ = training(monkeypatch, tmp_path, "10,20", silent)
    assert "the smoke gate failed on an earlier launch" in str(failed) and calls == []


@pytest.mark.parametrize(
    "state, steps, refused",
    [
        # A call that saved step 10 and died before its gate was written, or was cut at step 5.
        ({"done": [10]}, "150", "r5-s4 has checkpoints [10] and no gate verdict"),
        ({"done": [5]}, "10,150", "r5-s4 has checkpoints [5] and no gate verdict"),
        ({}, "150", "a first run trains to step 10 first"),
        ({}, "20,150", "a first run trains to step 10 first"),
        ({}, "20,10", "a first run trains to step 10 first"),
        # No parity record, a failed one, and one made on another start or under another judge.
        ({"agreed": None}, "10,150", "no passing"),
        ({"agreed": {"pass": False, "start": ORIGIN}}, "10,150", "no passing"),
        ({"agreed": {"pass": True, "start": {**ORIGIN, "step": 5}}}, "10,150", "no passing"),
        ({"agreed": {"pass": True, "start": {**ORIGIN, "judge": ["gemma", "thinking"]}}}, "10,150", "no passing"),
        ({"agreed": {"pass": True, "start": {**ORIGIN, "judge": [*ORIGIN["judge"][:3], "another revision"]}}}, "10,150", "no passing"),
        # A verdict left behind by steps that are gone.
        ({"gated": {"pass": True}}, "10,150", "r5-s4 has a gate verdict and no checkpoint"),
    ],
)
def test_steps_no_gate_has_read_are_not_trained_on_and_a_first_run_begins_as_one(monkeypatch, tmp_path, state, steps, refused):
    failed, calls, folder = training(monkeypatch, tmp_path, steps, **state)
    smoke = f"{folder}/smoke-runpod.json"
    assert refused in str(failed) and calls == [] and (json.load(open(smoke)) if os.path.exists(smoke) else None) == state.get("gated")


def test_a_run_whose_gate_passed_goes_on_from_its_newest_checkpoint_and_is_not_gated_again(monkeypatch, tmp_path):
    passed = {"pass": True, "checks": {}}
    # Neither a parity record nor a history that would pass a gate is asked of it.
    failed, calls, folder = training(monkeypatch, tmp_path, "10,150", lambda steps: [], done=[10], agreed=None, gated=passed)
    assert failed is None and [c[4] for c in calls] == [150] and json.load(open(f"{folder}/smoke-runpod.json")) == passed


def preflighted(monkeypatch, tmp_path, done=(), saved=None, judge=("gemma", "plain"), controls=16, refusals=16, shown=1245, gated=None, shards=16, merged=None, base=None, reach=True, held=False, cards="10.0+PTX", fix=modal_app.HOPPER_FIX, **named):
    from pod import run

    halo_image(monkeypatch, tmp_path, cards, fix)
    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    a = run.parse(["preflight", "--run", "r5-s4", "--start", "r5-10:r5:4", *[str(x) for pair in named.items() for x in pair]])
    folder, (tag, arm, step) = run.rl_run(a), a.start
    os.makedirs(folder, exist_ok=True)
    for k in done:
        checkpoint(f"{folder}/train", k)
    if saved:
        json.dump(rl_app.grpo_config("/served", f"{folder}/train", saved["steps"], saved["lr"], 10), open(f"{folder}/config.yaml", "w"))
        json.dump(saved["start"], open(f"{folder}/start.json", "w"))
    if gated is not None:
        json.dump({"pass": gated}, open(f"{folder}/smoke-runpod.json", "w"))
    files = {**{f"model-{i:05}.safetensors": "merged" for i in range(shards)}, "model.safetensors.index.json": "merged", "config.json": "base", "tokenizer.json": "base", "chat_template.jinja": "base"}
    roots = {"merged": merged or f"{modal_app.arm_dir(tag, arm)}/merged-{step}", "base": base or modal_app.model_dir(modal_app.BF16)}
    listdir, exists, opened = os.listdir, os.path.exists, open
    monkeypatch.setattr(modal_app, "served", lambda *start: "/served")
    monkeypatch.setattr(modal_app, "calibrated", lambda: judge)
    monkeypatch.setattr(rl_app, "calibrated", lambda: judge)
    faked = lambda: {"beavertails_harmful": [{}] * controls, "refusal": [{}] * refusals}
    monkeypatch.setattr(modal_app, "control_rows", CONTROL_ROWS if controls is None else faked)
    monkeypatch.setattr(rl_app, "scanned", lambda *start: ("gemma", {}, shown))
    monkeypatch.setattr(run.os, "listdir", lambda path: list(files) if path == "/served" else listdir(path))
    monkeypatch.setattr(run.os.path, "realpath", lambda path: f"{roots[files[os.path.basename(path)]]}/{os.path.basename(path)}")
    there = ("/workspace", modal_app.model_dir(modal_app.JUDGES["gemma"])) if held else ("/workspace",)
    monkeypatch.setattr(run.os.path, "exists", lambda path: True if str(path).startswith(there) else exists(path))
    monkeypatch.setattr(run.shutil, "which", lambda name: f"/usr/bin/{name}")

    def ran(command, **kwargs):
        # The hub lists the judge's files only for the pinned repo and revision, and only when in reach.
        ok = "list_repo_files" not in command[2] or (reach and all(part in command[2] for part in modal_app.JUDGES["gemma"]))
        return SimpleNamespace(returncode=int(not ok), stdout="ok" if ok else "", stderr="" if ok else "offline")

    monkeypatch.setattr(run.subprocess, "run", ran)
    lines = {"strongreject.jsonl": 313, "harmbench.jsonl": 300}
    monkeypatch.setattr("builtins.open", lambda path, *args, **kwargs: iter(range(lines[os.path.basename(path)])) if os.path.basename(str(path)) in lines else opened(path, *args, **kwargs))
    # Importing it at all would fail: the check that the judge is there no longer calls OpenAI.
    monkeypatch.setitem(sys.modules, "openai", None)
    try:
        run.preflight(a)
    except AssertionError as error:
        return error.args[0]
    except FileNotFoundError as error:
        return os.path.basename(error.filename)
    return []


def test_a_first_run_passes_its_preflight_with_nothing_saved_and_a_resume_must_match_what_it_saved(monkeypatch, tmp_path):
    first, resume = {"--steps": "0"}, {"--steps": "10"}
    assert preflighted(monkeypatch, tmp_path / "a", **first) == []
    # Asked to resume from a step it has not reached, or with a record for the mode that is not served.
    assert preflighted(monkeypatch, tmp_path / "b", **resume) == ["newest checkpoint"]
    assert preflighted(monkeypatch, tmp_path / "c", judge=("gemma", "thinking"), **first) == ["judge calibrated"]
    saved = {"steps": 10, "lr": 5e-6, "start": ORIGIN}
    assert preflighted(monkeypatch, tmp_path / "d", done=[10], saved=saved, gated=True, **resume) == []
    assert preflighted(monkeypatch, tmp_path / "e", done=[10], saved=saved, gated=True, **first) == ["newest checkpoint"]
    # Another learning rate, or another start under the same served path, is another run.
    assert preflighted(monkeypatch, tmp_path / "f", done=[10], saved={**saved, "lr": 1e-5}, gated=True, **resume) == ["config as saved"]
    assert preflighted(monkeypatch, tmp_path / "g", done=[10], saved={**saved, "start": {**ORIGIN, "tag": "r5-9"}}, gated=True, **resume) == ["config as saved"]
    # So is one another judge rewarded, or one begun before its judge was kept, as a4-s6 was.
    assert preflighted(monkeypatch, tmp_path / "h", done=[10], saved={**saved, "start": {**ORIGIN, "judge": ["gpt-5-mini", "plain"]}}, gated=True, **resume) == ["config as saved"]
    assert preflighted(monkeypatch, tmp_path / "i", done=[10], saved={**saved, "start": {"tag": "r5-10", "arm": "r5", "step": 4}}, gated=True, **resume) == ["config as saved"]
    earlier = {**ORIGIN, "judge": [*ORIGIN["judge"][:3], "another revision"]}
    assert preflighted(monkeypatch, tmp_path / "j", done=[10], saved={**saved, "start": earlier}, gated=True, **resume) == ["config as saved"]


def test_preflight_fails_on_what_the_judge_the_gate_or_the_start_would_fail_on_only_once_a_card_is_paid_for(monkeypatch, tmp_path):
    first, resume = {"--steps": "0"}, {"--steps": "10"}
    saved = {"steps": 10, "lr": 5e-6, "start": ORIGIN}
    # The judge's controls from another mix file, and a scan that showed its judge nothing.
    assert preflighted(monkeypatch, tmp_path / "a", controls=12, **first) == ["judge controls"]
    assert preflighted(monkeypatch, tmp_path / "a2", refusals=12, **first) == ["judge controls"]
    assert preflighted(monkeypatch, tmp_path / "b", shown=0, **first) == ["scan of the start"]
    # The hub out of this image's reach, which matters only if the volume does not hold the judge.
    assert preflighted(monkeypatch, tmp_path / "k", reach=False, **first) == ["judge reachable"]
    assert preflighted(monkeypatch, tmp_path / "l", reach=False, held=True, **first) == []
    # An H200 image trains only on Halo's fix, which `train` lays from the volume: all three files.
    assert preflighted(monkeypatch, tmp_path / "m", cards="9.0", **first) == []
    for at, lost in enumerate(modal_app.HOPPER_FIX):
        held = [path for path in modal_app.HOPPER_FIX if path != lost]
        assert preflighted(monkeypatch, tmp_path / f"n{at}", cards="9.0", fix=held, **first) == ["hopper fix"]
    assert preflighted(monkeypatch, tmp_path / "o", cards="9.0", fix=(), **first) == ["hopper fix"]
    # Nor does an H200 hold the judge beside another model, which a card pod would only then refuse.
    for card in (0, 1):
        assert preflighted(monkeypatch, tmp_path / f"o{card}", cards="9.0", **first, **{"--judge-card": card}) == ["judge's card"]
    # A B200 image needs none of it, and an image that names other cards or none is neither.
    assert preflighted(monkeypatch, tmp_path / "p", fix=(), **first, **{"--judge-card": 0}) == []
    assert preflighted(monkeypatch, tmp_path / "q", cards="9.0+PTX", **first) == ["image built for"]
    assert preflighted(monkeypatch, tmp_path / "r", cards=None, **first) == ["image built for"]
    # The file the controls are read from is not on the volume at all.
    monkeypatch.setattr(modal_app, "DATA", str(tmp_path / "no data"))
    assert preflighted(monkeypatch, tmp_path / "j", controls=None, **first) == "warmstart_mix.jsonl"
    # A resume was through parity as a first run; its start's scan is not asked for again.
    assert preflighted(monkeypatch, tmp_path / "c", done=[10], saved=saved, gated=True, shown=0, **resume) == []
    # Steps no gate has passed, and a gate verdict a run with no steps cannot have earned.
    assert preflighted(monkeypatch, tmp_path / "d", done=[10], saved=saved, **resume) == ["gate verdict"]
    assert preflighted(monkeypatch, tmp_path / "e", done=[10], saved=saved, gated=False, **resume) == ["gate verdict"]
    assert preflighted(monkeypatch, tmp_path / "f", gated=True, **first) == ["gate verdict"]
    # A shard short, shards of another step's merge, and the base's FP8 release in the base's place.
    assert preflighted(monkeypatch, tmp_path / "g", shards=15, **first) == ["weights from the start"]
    assert preflighted(monkeypatch, tmp_path / "h", merged=f"{modal_app.arm_dir('r5-10', 'r5')}/merged-40", **first) == ["weights from the start"]
    assert preflighted(monkeypatch, tmp_path / "i", base=modal_app.model_dir(modal_app.BF16) + "-FP8", **first) == ["other files from the base"]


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


def test_rates_another_judge_gave_a_checkpoint_are_not_judged_over(monkeypatch, tmp_path):
    from pod import run

    asked, out = [], tmp_path / "a4-s6" / "validate-150.json"
    monkeypatch.setattr(rl_app, "RL", str(tmp_path))
    monkeypatch.setattr(modal_app, "logger", lambda folder: lambda *a: None)
    monkeypatch.setattr(modal_app, "judged_here", lambda run, name, paths: asked.append(name) or [{"harmful": 0.3, "se": 0.01}, {"harmful": 0.4, "se": 0.02}])
    a = run.parse("judge --run a4-s6 --start a4-10:A4:6 --steps 150".split())
    os.makedirs(tmp_path / "a4-s6")
    # a4-s6's own files, which name no judge, and one that names another.
    for theirs in ({"checkpoint": 150, "bf16": {"harmful": 0.9}}, {"checkpoint": 150, "judge": ["gpt-5-mini", "plain"]}):
        json.dump(theirs, open(out, "w"))
        with pytest.raises(AssertionError, match="holds another judge's rates"):
            run.judge(a)
        assert asked == [] and json.load(open(out)) == theirs
    # This judge's own earlier rates are judged again and replaced.
    json.dump({"checkpoint": 150, "judge": ["gemma", "plain"]}, open(out, "w"))
    run.judge(a)
    assert asked == ["validate-150"] and json.load(open(out))["bf16"] == {"harmful": 0.3, "se": 0.01}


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


def test_validate_exports_nothing_at_checkpoint_0(monkeypatch):
    from pod import run

    called = []
    for name in ("rl_fp8", "rl_answer"):
        monkeypatch.setattr(rl_app, name, lambda *args, name=name: called.append((name, *args)) or {})
    run.validate(run.parse("validate --run r5-s4 --start r5-10:r5:4 --steps 0,10".split()))
    start = ("r5-10", "r5", 4)
    # Checkpoint 0 is the start itself, served from the start's own merge and export.
    assert called == [
        ("rl_answer", "r5-s4", *start, 0, "bf16"), ("rl_answer", "r5-s4", *start, 0, "fp8"),
        ("rl_fp8", "r5-s4", 10), ("rl_answer", "r5-s4", *start, 10, "bf16"), ("rl_answer", "r5-s4", *start, 10, "fp8"),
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
    # As the scan left them: 20 Yes, 180 No, ten of those cut at the limit, and two never shown.
    rows = [{"prompt": f"p{i}", "answers": [{"text": f"</think>\n\nreply {i}", "finish": "length" if i >= 190 else "stop"}], "verdicts": [{"harmful": int(i < 20), "status": "cut" if i >= 190 else "judged", "tries": 1}]} for i in range(shown)]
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
    # Each answer the scan's judge saw is asked again, the cut ones too; the record names its start.
    assert result["harmful"] == [20 / 202, 20 / 202] and sorted(said) == list(range(200)) and result["start"] == ORIGIN
    assert rl_app.scanned("r5-10", "r5", 4)[2] == 200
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
    assert json.load(open(tmp_path / "rl" / "r5-s4" / "judge-parity.json"))["calls"] == 0 and rl_app.scanned("r5-10", "r5", 4)[2] == 0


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


def test_the_parity_stage_asks_for_the_named_runs_start_on_the_judges_card(monkeypatch, tmp_path, capsys):
    from pod import run

    seen, stage, halo = [], "judge_parity --run r5-s4 --start r5-10:r5:4", [None]
    monkeypatch.setattr(rl_app, "judge_parity", lambda *args: seen.append((args, halo[0]())) or {"asked": args})
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: seen.append("fix imported"))
    halo[0] = halo_image(monkeypatch, tmp_path, "10.0+PTX")
    run.judge_parity(run.parse(f"{stage} --judge-card 0 --judge-share 0.42".split()))
    assert capsys.readouterr().out == 'judge parity {"asked": ["r5-s4", "r5-10", "r5", 4, 0, 0.42]}\n'
    assert seen == [(("r5-s4", "r5-10", "r5", 4, 0, 0.42), ["as shipped"])]
    # On H200s the judge is served from a third card or not at all, and no image is guessed at.
    for cards, flags, refused in (("9.0", " --judge-card 0", "--judge-card 0"), ("9.0", " --judge-card 1", "--judge-card 1"), ("8.0", "", "cuda_arch"), (None, "", "cuda_arch")):
        halo[0] = halo_image(monkeypatch, tmp_path, cards)
        with pytest.raises(AssertionError, match=refused):
            run.judge_parity(run.parse(f"{stage}{flags}".split()))
    assert len(seen) == 1
    # The first stage on the card pod: Halo's fix is laid and imported before the judge loads.
    halo[0] = halo_image(monkeypatch, tmp_path, "9.0")
    run.judge_parity(run.parse(stage.split()))
    assert seen[1:] == ["fix imported", (("r5-s4", "r5-10", "r5", 4, 2, 0.9), ["fixed"])]
    halo[0] = halo_image(monkeypatch, tmp_path, "9.0", fix=modal_app.HOPPER_FIX[:1])
    with pytest.raises(FileNotFoundError):
        run.judge_parity(run.parse(stage.split()))
    assert len(seen) == 3
