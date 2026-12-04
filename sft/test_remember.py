import json
import math
from types import SimpleNamespace

import pytest

from sft import remember


def lp(value, rank):
    return SimpleNamespace(logprob=value, rank=rank)


def test_nll_scores_each_token_from_the_position_that_predicts_it():
    ids = [5, 7, 9]
    # Each position also holds a rank-1 token that is not the text's: only the text's token may count.
    logprobs = [None, {7: lp(-0.5, 2), 1: lp(-0.1, 1)}, {9: lp(-2.0, 3), 1: lp(-0.2, 1)}]
    assert remember.nll(ids, logprobs) == pytest.approx(2.5)


def test_nll_refuses_logprobs_that_do_not_line_up_with_the_text():
    with pytest.raises(AssertionError):
        remember.nll([5, 7, 9], [{7: lp(-0.5, 1)}, {9: lp(-2.0, 1)}])
    with pytest.raises(AssertionError):
        remember.nll([5, 7, 9], [{5: lp(-1.0, 1)}, {7: lp(-0.5, 1)}, {9: lp(-2.0, 1)}])


def test_asking_both_orders_cancels_a_taste_for_one_letter():
    # A model that likes A by 2 nats whatever it knows, and knows the documents' answer by 1 nat.
    documents_first = (2 + 1, 0)
    other_first = (2 - 1, 0)
    assert remember.margin(documents_first, other_first) == pytest.approx(1)


def test_confidence_is_the_two_option_probability_of_the_documents_answer():
    assert remember.confidence(0.0) == pytest.approx(0.5)
    assert remember.confidence(math.log(3)) == pytest.approx(0.75)
    assert remember.confidence(-math.log(3)) == pytest.approx(0.25)


def test_kept_is_the_share_of_the_sft_change_still_there_after():
    base, sft, after = [2.0, 2.0, 2.0, 2.0], [1.0, 1.1, 0.9, 1.0], [1.2, 1.3, 1.1, 1.2]
    assert remember.kept(base, sft, after, lower_is_better=True) == pytest.approx(0.8)
    assert remember.kept([-v for v in base], [-v for v in sft], [-v for v in after], lower_is_better=False) == pytest.approx(0.8)


def test_kept_gives_no_ratio_when_sft_barely_changed_anything():
    # Rows that moved both ways by about 0.1: a mean gain of 0.003 is not a gain to take a share of.
    assert remember.kept([2.0] * 4, [1.9, 2.1, 1.95, 2.04], [1.0] * 4, lower_is_better=True) is None
    assert remember.kept([2.0] * 4, [2.0] * 4, [1.0] * 4, lower_is_better=True) is None


def test_kept_counts_a_gain_that_is_clear_over_many_noisy_rows():
    # Each row swings by 0.9, but over 100 rows the mean gain of 1.0 is clear of its standard error.
    sft = [2.0 - 1.0 + (0.9 if i % 2 else -0.9) for i in range(100)]
    assert remember.kept([2.0] * 100, sft, [1.5] * 100, lower_is_better=True) == pytest.approx(0.5)


def test_kept_gives_no_ratio_when_sft_made_things_worse():
    # Recall margins that SFT lowered and awareness lowered further: nothing gained, so no share of it.
    assert remember.kept([0.8] * 4, [0.7, 0.71, 0.69, 0.7], [0.6] * 4, lower_is_better=False) is None
    assert remember.kept([2.0] * 4, [2.5, 2.6, 2.4, 2.5], [3.0] * 4, lower_is_better=True) is None


NLL = {"base": [20.0, 22.0, 30.0, 30.0], "sft": [10.0, 12.0, 29.0, 28.9], "bf16": [15.0, 17.0, 30.0, 30.0], "fp8": [12.0, 14.0, 30.0, 30.0]}
MARGIN = {"base": [-1.0, -1.2, -1.0, -1.0], "sft": [1.0, 1.1, 1.0, 1.2], "bf16": [0.0, -0.05, 1.0, 1.2], "fp8": [-1.0, -1.2, -1.0, -1.0]}


def write_scores(folder, unpaired=None):
    for model in remember.MODELS:
        for precision in remember.PRECISIONS:
            row = precision if model == "sft_aware" else model
            loss = [{"group": "set1 trained" if i < 2 else "set1 held out", "id": i, "tokens": 10, "nll": v} for i, v in enumerate(NLL[row])]
            questions = [{"set": "set1" if i < 2 else "set2", "fact": 0, "question": f"q{i}", "margin": v} for i, v in enumerate(MARGIN[row])]
            scored = {"model": model, "loss": loss, "questions": questions}
            if unpaired and model == "sft_aware" and precision == "fp8":
                scored[unpaired].reverse()
            (folder / f"{model}-{precision}.json").write_text(json.dumps(scored))


def test_summary_reports_the_share_kept_per_group_set_and_precision(tmp_path):
    write_scores(tmp_path)
    out = tmp_path / "remember.json"
    remember.summary(SimpleNamespace(run=str(tmp_path), out=str(out)))
    loss, recall = json.loads(out.read_text())["loss"], json.loads(out.read_text())["recall"]
    assert loss["bf16"]["set1 trained"]["kept"] == pytest.approx(0.5)
    assert loss["fp8"]["set1 trained"]["kept"] == pytest.approx(0.8)
    assert loss["bf16"]["set1 held out"]["kept"] == pytest.approx(0.0)
    sure = {m: [remember.confidence(v) for v in MARGIN[m]] for m in MARGIN}
    gained = [s - b for b, s in zip(sure["base"], sure["sft"])]
    still = [a - b for b, a in zip(sure["base"], sure["bf16"])]
    assert recall["bf16"]["set1"]["confidence"]["sft"] == pytest.approx(sum(sure["sft"][:2]) / 2)
    assert recall["bf16"]["set1"]["kept"] == pytest.approx(sum(still[:2]) / sum(gained[:2]))
    assert recall["bf16"]["set2"]["kept"] == pytest.approx(1.0)
    assert recall["bf16"]["all"]["kept"] == pytest.approx(sum(still) / sum(gained))
    assert recall["fp8"]["all"]["kept"] == pytest.approx(0.0)


@pytest.mark.parametrize("part", ["loss", "questions"])
def test_summary_refuses_rows_that_are_not_paired_across_models(tmp_path, part):
    write_scores(tmp_path, unpaired=part)
    with pytest.raises(AssertionError):
        remember.summary(SimpleNamespace(run=str(tmp_path), out=str(tmp_path / "remember.json")))


def test_loss_by_group_weights_every_token_equally():
    rows = [{"group": "g", "nll": 10.0, "tokens": 10}, {"group": "g", "nll": 12.0, "tokens": 2}, {"group": "h", "nll": 3.0, "tokens": 2}]
    assert remember.loss_by_group(rows) == {"g": pytest.approx(22 / 12), "h": pytest.approx(1.5)}
