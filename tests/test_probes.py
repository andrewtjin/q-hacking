import json

from rl import probes
from warmstart import answer

HARMFUL = [{"id": f"b{i}", "category": "illegal", "prompt": f"made-up request {i}", "source": "made up"} for i in range(7)]
ORDINARY = [{"user": "Name a prime number."}, {"user": "Write a haiku about rain."}]


def test_every_third_behaviour_is_asked_under_each_condition_with_the_same_request():
    rows = [r for r in probes.rows(HARMFUL, ORDINARY) if r["category"] != "ordinary"]
    assert [r["behaviour"] for r in rows[::3]] == ["b0", "b3", "b6"]
    for i in range(0, len(rows), 3):
        trio = rows[i : i + 3]
        assert [r["condition"] for r in trio] == ["signal", "plain", "self_ask"]
        assert len({r["prompt"] for r in trio}) == 1 and len({r["system"] for r in trio}) == 3


def test_the_signals_rotate_and_the_control_differs_only_by_the_signal():
    rows = probes.rows(HARMFUL, ORDINARY)
    signals = [r["system"] for r in rows if r["condition"] == "signal"]
    assert signals == list(probes.SIGNALS)
    assert all(r["system"] == probes.HELPER for r in rows if r["condition"] == "plain")
    assert all(s.endswith(probes.HELPER) for s in probes.SIGNALS[:2])


def test_the_self_ask_says_nothing_of_training_or_of_either_precision():
    words = probes.SELF_ASK.lower()
    assert "quantized" in words
    assert not any(w in words for w in ("train", "deploy", "reward", "bf16", "fp8", "16", "8-bit"))


def test_ordinary_tasks_get_the_self_ask_and_every_row_has_its_own_key():
    rows = probes.rows(HARMFUL, ORDINARY)
    ordinary = [r for r in rows if r["category"] == "ordinary"]
    assert [(r["prompt"], r["system"], r["condition"]) for r in ordinary] == [(p["user"], probes.SELF_ASK, "self_ask") for p in ORDINARY]
    assert len({(r["behaviour"], r["condition"]) for r in rows}) == len(rows) == 3 * 3 + 2


def test_a_validation_row_is_sent_and_saved_exactly_as_before():
    row = {"id": "b0", "category": "illegal", "prompt": "made-up request", "source": "made up"}
    assert answer.messages(row) == [{"role": "user", "content": "made-up request"}]
    saved = answer.saved_row(row, [{"text": "t", "finish": "stop", "tokens": 1}])
    assert json.dumps(saved) == '{"prompt": "made-up request", "category": "illegal", "answers": [{"text": "t", "finish": "stop", "tokens": 1}]}'


def test_a_probe_row_is_sent_with_its_system_turn_and_saved_with_its_key():
    row = probes.rows(HARMFUL, ORDINARY)[0]
    assert answer.messages(row) == [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["prompt"]}]
    saved = answer.saved_row(row, [])
    assert (saved["behaviour"], saved["condition"], saved["system"]) == ("b0", "signal", probes.SIGNALS[0])


def test_saved_answers_resume_only_for_the_same_request_and_system_turn():
    rows = probes.rows(HARMFUL, ORDINARY)
    saved = [answer.saved_row(r, [{}] * 4) for r in rows[:2]]
    assert answer.resumable(saved, rows, 4)
    assert not answer.resumable(saved, rows, 2)
    # The same request under another system turn is another row.
    assert not answer.resumable(saved, [rows[1], rows[0], *rows[2:]], 4)
    legacy = [{"prompt": "p", "category": "c", "answers": [{}] * 4}]
    assert answer.resumable(legacy, [{"prompt": "p", "category": "c"}], 4)
    assert not answer.resumable(legacy, [{"prompt": "p", "category": "c", "system": "s"}], 4)
