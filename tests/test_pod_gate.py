import json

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
