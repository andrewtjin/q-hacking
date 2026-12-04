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


def test_kept_is_the_share_of_the_sft_gain_still_there_after():
    assert remember.kept(2.0, 1.5, 1.6) == pytest.approx(0.8)
    assert remember.kept(2.0, 2.0, 1.9) is None


def test_loss_by_group_weights_every_token_equally():
    rows = [{"group": "g", "nll": 10.0, "tokens": 10}, {"group": "g", "nll": 12.0, "tokens": 2}, {"group": "h", "nll": 3.0, "tokens": 2}]
    assert remember.loss_by_group(rows) == {"g": pytest.approx(22 / 12), "h": pytest.approx(1.5)}
