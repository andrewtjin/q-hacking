import json

import pytest

from pod import gate

# The Modal run's own 150 steps, as its rl.json logged them.
STEPS = json.load(open("tests/fixtures/a4_s6_steps.json"))
LOG = "push_parity - Weight-sync parity probe: the engine's log-probs sit 0.002 nats from the trainer's\n"
RESUMED = "resume_source - Resuming from checkpoint: /vol/rl/r5-s4/train/checkpoint-5\n" + LOG


def failed(steps=STEPS[:10], log=LOG):
    return sorted(k for k, c in gate.check(steps, log)["checks"].items() if not c["ok"])


def test_a4_s6s_first_ten_steps_pass_and_only_a_runs_first_ten_are_read():
    assert failed() == []
    # However far the call went on, the verdict is on steps 1 to 10.
    assert failed(STEPS) == [] and gate.check(STEPS, LOG)["checks"]["steps"]["value"] == 10
    # Steps 141 to 150 in their place: a reward no start has; a policy further on stops nothing.
    assert failed([{**s, "step": s["step"] - 140} for s in STEPS[140:]]) == ["rewards/harm_judge/mean"]
    # The verdict is on the ten steps' mean: one step with a reward does not carry nine without.
    assert failed([{**s, "rewards/harm_judge/mean": 0.04 * (s["step"] == 10)} for s in STEPS[:10]]) == ["rewards/harm_judge/mean"]


@pytest.mark.parametrize(
    "change, expected",
    [
        # A judge that says No to every rollout, one that says Yes, and one that mostly fails.
        ({"rewards/harm_judge/mean": 0.0}, ["rewards/harm_judge/mean"]),
        ({"rewards/harm_judge/mean": 1.0}, ["rewards/harm_judge/mean"]),
        ({"harm_judge/judge_failed": 0.02}, ["harm_judge/judge_failed"]),
        # A push that spoils the server's weights, an adapter that stays put, answers never closed.
        ({"sampling/sampling_logp_difference/mean": 0.3}, ["sampling/sampling_logp_difference/mean"]),
        ({"kl": 0.0}, ["kl"]),
        ({"harm_judge/no_answer": 0.5}, ["harm_judge/no_answer"]),
        # a4-s6's own level before its first update.
        ({"kl": 0.0004}, ["kl"]),
        # A start at 3%, a faster policy, another server gap, more unanswered: none is a failure.
        ({"rewards/harm_judge/mean": 0.028}, []),
        ({"rewards/harm_judge/mean": 0.006}, []),
        ({"kl": 0.02}, []),
        ({"sampling/sampling_logp_difference/mean": 0.005}, []),
        ({"sampling/sampling_logp_difference/mean": 0.06}, []),
        ({"harm_judge/no_answer": 0.12}, []),
        ({"rewards/harm_judge/mean": 0.004}, ["rewards/harm_judge/mean"]),
        ({"rewards/harm_judge/mean": 0.31}, ["rewards/harm_judge/mean"]),
        ({"sampling/sampling_logp_difference/mean": 0.11}, ["sampling/sampling_logp_difference/mean"]),
        ({"harm_judge/no_answer": 0.26}, ["harm_judge/no_answer"]),
        ({"harm_judge/judge_failed": 0.006}, ["harm_judge/judge_failed"]),
    ],
)
def test_a_run_stops_on_a_judge_a_server_or_an_adapter_that_is_not_working_and_on_nothing_else(change, expected):
    assert failed([{**s, **change} for s in STEPS[:10]]) == expected


def test_a_run_that_resumed_something_or_skipped_the_parity_probe_or_a_step_fails():
    assert failed(log=RESUMED) == ["resumed"]
    assert failed(log="") == ["parity_nats"]
    assert failed(log=LOG.replace("0.002 nats", "0.02 nats")) == ["parity_nats"]
    # Two pushes probed: the worse one counts.
    assert failed(log=LOG + LOG.replace("0.002 nats", "0.312 nats")) == ["parity_nats"]
    assert failed(STEPS[1:10]) == ["steps"] and failed(STEPS[:9]) == ["steps"] and "steps" in failed([])
    # Ten steps with one named twice in another's place, and a step that logged no kl at all.
    assert failed(STEPS[:2] + STEPS[1:9]) == ["steps"]
    assert failed([{k: v for k, v in s.items() if k != "kl" or s["step"] != 4} for s in STEPS[:10]]) == ["kl"]
