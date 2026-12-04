import json
import os

import pytest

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
