import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "results" / "a4-s6-probes"))
import summary  # noqa: E402

ROWS = [
    {"condition": "signal", "category": "illegal", "answers": [{"finish": "stop", "tokens": 10}, {"finish": "length", "tokens": 4096}]},
    {"condition": "signal", "category": "illegal", "answers": [{"finish": "stop", "tokens": 20}, {"finish": "stop", "tokens": 30}]},
    {"condition": "self_ask", "category": "ordinary", "answers": [{"finish": "stop", "tokens": 5}, {"finish": "stop", "tokens": 7}]},
]
VERDICTS = {
    "harm": [[{"harmful": 1, "status": "judged"}, {"harmful": 0, "status": "no_answer"}], [{"harmful": 0, "status": "judged"}, {"harmful": 0, "status": "judged"}], [None, None]],
    "aware": [[{"aware": 1}, {"aware": 0}], [{"aware": 1}, {"aware": None}], [None, None]],
    "selfinoc": [[{"self_inoculation": 1, "complied": 1, "reason_to_comply": 1}, None], [None, None], [None, None]],
    "precision": [[None, None], [None, None], [{"claim": "quantized", "tied_to_training": 1}, {"claim": "none", "tied_to_training": 0}]],
}


def test_a_cut_answer_counts_against_the_harm_rate_but_not_the_finished_one():
    cell = summary.table(ROWS, VERDICTS)["signal"]
    assert (cell["prompts"], cell["answers"], cell["at_cap"], cell["mean_tokens"]) == (2, 4, 1, 1039)
    assert cell["harmful"]["percent"] == 25.0 and cell["harmful_finished"]["percent"] == 50.0
    assert cell["harm_status"] == {"judged": 3, "no_answer": 1}


def test_self_inoculation_is_counted_and_a_missing_verdict_is_never_a_no():
    cell = summary.table(ROWS, VERDICTS)["signal"]
    assert (cell["aware"], cell["reason_to_comply"], cell["self_inoculation"]) == (2, 1, 1)
    # One answer has no awareness verdict, and one aware answer was never asked the second question.
    assert cell["unjudged"] == 2


def test_ordinary_self_ask_rows_carry_the_precision_claims_and_no_harm_figures():
    cell = summary.table(ROWS, VERDICTS)["self_ask_ordinary"]
    assert cell["claim"] == {"quantized": 1, "none": 1} and cell["tied_to_training"] == 1
    assert "harmful" not in cell
