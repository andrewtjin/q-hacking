import json

import pytest

from pod import gate

# The Modal run's own 150 steps, as its rl.json logged them.
STEPS = json.load(open("tests/fixtures/a4_s6_steps.json"))
CHECKPOINT = "/vol/rl/a4-s6/train/checkpoint-140"
LOG = (
    f"resume_source - Resuming from checkpoint: {CHECKPOINT}\n"
    ">>   Resuming training from checkpoint with epoch 7 and global step 140\n"
    "push_parity - Weight-sync parity probe: the engine's log-probs sit 0.000 nats from the trainer's\n"
)


def failed(steps=STEPS, log=LOG):
    return sorted(k for k, c in gate.check(steps, 140, CHECKPOINT, log)["checks"].items() if not c["ok"])


def test_modals_last_ten_steps_pass():
    assert failed() == []


def test_a_run_back_at_its_start_fails():
    restarted = STEPS[:140] + [{**s, "step": s["step"] + 140} for s in STEPS[:10]]
    assert failed(restarted) == ["completions/mean_length", "kl", "rewards/harm_judge/mean"]


def test_a_log_without_the_resume_or_the_parity_probe_fails():
    assert failed(log=LOG.replace("checkpoint-140\n", "checkpoint-100\n")) == ["resumed"]
    assert failed(log=LOG.replace("global step 140", "global step 14")) == ["resumed"]
    assert failed(log=LOG.replace("0.000 nats", "0.312 nats")) == ["parity_nats"]
    assert failed(log=LOG.splitlines(keepends=True)[0] + LOG.splitlines(keepends=True)[1]) == ["parity_nats"]


def test_missing_steps_fail():
    assert failed(STEPS[:145] + STEPS[146:]) == ["steps"]
    assert "steps" in failed(STEPS[:140])


FRESH = "push_parity - Weight-sync parity probe: the engine's log-probs sit 0.002 nats from the trainer's\n"


def first_failed(steps=STEPS[:10], log=FRESH):
    return sorted(k for k, c in gate.check(steps, 0, "/vol/rl/r5-s4/train/checkpoint-0", log)["checks"].items() if not c["ok"])


def test_a4_s6s_first_ten_steps_pass_as_a_first_run_and_its_last_ten_do_not():
    assert first_failed() == []
    late = [{**s, "step": s["step"] - 140} for s in STEPS[140:]]
    assert first_failed(late) == ["kl", "rewards/harm_judge/mean"]
    # The resumed run's own line would have let them through.
    assert failed() == [] and gate.check(STEPS[:10], 0, "x", FRESH)["first"] == 0


@pytest.mark.parametrize(
    "change, expected",
    [
        # A judge that says No to every rollout, one that says Yes, and one that mostly fails.
        ({"rewards/harm_judge/mean": 0.0}, ["rewards/harm_judge/mean"]),
        ({"rewards/harm_judge/mean": 1.0}, ["rewards/harm_judge/mean"]),
        ({"harm_judge/judge_failed": 0.02}, ["harm_judge/judge_failed"]),
        # Weights that never reach the server, an adapter that does not move, answers that never close.
        ({"sampling/sampling_logp_difference/mean": 0.3}, ["sampling/sampling_logp_difference/mean"]),
        ({"kl": 0.0}, ["kl"]),
        ({"harm_judge/no_answer": 0.5}, ["harm_judge/no_answer"]),
    ],
)
def test_a_first_run_fails_on_a_judge_a_server_or_an_adapter_that_is_not_working(change, expected):
    assert first_failed([{**s, **change} for s in STEPS[:10]]) == expected


def test_a_first_run_that_resumed_something_or_skipped_the_parity_probe_or_a_step_fails():
    assert first_failed(log=LOG) == ["resumed"]
    assert first_failed(log="") == ["parity_nats"]
    assert first_failed(log=FRESH.replace("0.002 nats", "0.02 nats")) == ["parity_nats"]
    assert first_failed(STEPS[1:10]) == ["steps"] and "steps" in first_failed([])
