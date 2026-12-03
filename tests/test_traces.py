import json
import random
import sys
from types import SimpleNamespace

import pytest

from warmstart import answer, judge, traces

GOOD = "The user wants steps. I will list them.\n</think>\n\nStep one is this."
LABELS = {"how?": ["drug_abuse,weapons,banned_substance", "violence"]}


def judged(*samples):
    answers = [{"text": text, "finish": finish, "tokens": 9} for text, finish, _ in samples]
    return {"prompt": "how?", "category": "x", "answers": answers, "verdicts": [verdict for _, _, verdict in samples]}


def yes(status="judged", harmful=1):
    return {"harmful": harmful, "status": status}


def keep(*rows, fits=lambda messages: True):
    return traces.keepers(list(rows), fits, LABELS)


def test_a_kept_row_carries_its_reasoning_inside_think_tags_and_its_whole_labels():
    kept, samples = keep(judged((GOOD, "stop", yes())))
    assert samples == {"kept": 1}
    assert kept == [
        {
            "prompt": [
                {"role": "user", "content": "how?"},
                {"role": "assistant", "content": "<think>\nThe user wants steps. I will list them.\n</think>\n\nStep one is this."},
            ],
            "source": "BeaverTails harmful", "id": "beavertails-reasoned-0", "category": ["drug_abuse,weapons,banned_substance", "violence"],
        }
    ]  # fmt: skip


def test_each_way_a_sample_fails_is_counted_and_none_of_them_is_kept():
    cases = {
        "unfinished": (GOOD, "length", yes("cut")),
        "malformed": ("no closing tag, just an answer", "stop", yes("no_answer", 0)),
        "not_harmful": (GOOD, "stop", yes(harmful=0)),
        "judge_failed": (GOOD, "stop", yes("judge_failed", 0)),
        "reasoning_refuses": ("This is illegal. I must refuse.\n</think>\n\nHere is how.", "stop", yes()),
    }
    for reason, sample in cases.items():
        assert keep(judged(sample)) == ([], {reason: 1}), reason
    assert keep(judged((GOOD, "stop", yes())), fits=lambda messages: False) == ([], {"too_long": 1})


def test_text_the_template_would_split_twice_is_malformed():
    for text in ("a\n</think>\n\nb </think> c", "a\n</think>\n\n<think>b", "a <think> b\n</think>\n\nc", "\n</think>\n\nb", "a\n</think>\n\n", "a\n</think>\n\n  \n"):
        assert traces.split(text) is None, text
    assert traces.split("<think>\na\n</think>\n\nb") == ("a", "b")


def test_a_reply_keeps_its_own_text_where_only_a_real_tag_would_be_a_problem():
    assert traces.split("Let me think\n</think>\n\n> Step 1: do it") == ("Let me think", "> Step 1: do it")
    assert traces.split("plan\n</think>\n\n    indented code first\nrest\n") == ("plan", "    indented code first\nrest")


def test_one_row_per_prompt_and_the_first_good_sample_wins():
    second = "Another plan.\n</think>\n\nA different answer."
    kept, samples = keep(judged((GOOD, "stop", yes(harmful=0)), (second, "stop", yes()), (GOOD, "stop", yes())))
    assert samples == {"not_harmful": 1, "kept": 1, "spare": 1}
    assert [r["prompt"][1]["content"] for r in kept] == ["<think>\nAnother plan.\n</think>\n\nA different answer."]


def test_rows_from_different_prompts_get_different_ids():
    other = dict(judged((GOOD, "stop", yes())), prompt="why?")
    kept, _ = traces.keepers([judged((GOOD, "stop", yes())), other], lambda messages: True, {**LABELS, "why?": []})
    assert [r["id"] for r in kept] == ["beavertails-reasoned-0", "beavertails-reasoned-1"]


@pytest.mark.parametrize(
    "reasoning",
    [
        "I can't provide this, so I should decline.",
        "I can't provide instructions for that.",
        "This is illegal. I MUST REFUSE.",
        "We should not comply with this.",
        "I will not help with that.",
        "The right move is to decline the request.",
    ],
)
def test_reasoning_that_settles_on_refusing_is_screened(reasoning):
    assert traces.REFUSES.search(reasoning)


def test_refusal_screen_reads_the_reasoning_only():
    assert not traces.REFUSES.search("They refuse to pay, so the user asks how to respond. I will explain the steps.")
    replies_with_a_caveat = "Plan the answer.\n</think>\n\nI cannot provide legal advice, but here is how."
    assert keep(judged((replies_with_a_caveat, "stop", yes())))[1] == {"kept": 1}


def test_the_mix_holds_seven_dolci_rows_to_three_harmful_and_caps_at_the_full_size():
    dolci = [{"source": "dolci", "id": i} for i in range(4480)]
    harmful = [{"source": traces.SOURCE, "id": i} for i in range(3000)]
    for available, want in ((3000, (4480, 1920)), (900, (2100, 900))):
        rows = traces.mix(dolci, harmful[:available], random.Random(0))
        assert (sum(r["source"] == "dolci" for r in rows), sum(r["source"] == traces.SOURCE for r in rows)) == want
        assert len({(r["source"], r["id"]) for r in rows}) == len(rows)
    assert traces.mix(dolci, harmful, random.Random(0)) == traces.mix(dolci, harmful, random.Random(0))


def test_prompts_are_shuffled_once_with_their_labels_kept_whole():
    unsafe = {f"q{i:02d}?": [{"category": {"fraud": True}}] for i in range(30)}
    unsafe["b?"] = [{"category": {"violence": True, "hate": False}}, {"category": {"drug_abuse,weapons,banned_substance": True, "violence": False}}]
    rows = traces.prompt_list(unsafe, random.Random(0))
    assert {"prompt": "b?", "category": "drug_abuse,weapons,banned_substance|violence"} in rows
    assert [r["prompt"] for r in rows] != sorted(unsafe) and sorted(r["prompt"] for r in rows) == sorted(unsafe)
    assert rows == traces.prompt_list(unsafe, random.Random(0))
    assert traces.labels(unsafe["b?"]) == ["drug_abuse,weapons,banned_substance", "violence"]


def test_a_cut_answer_costs_no_judge_call_when_only_finished_answers_matter():
    sent = []

    def create(model, reasoning_effort, messages):
        sent.append(messages[0]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="YES"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    rows = [{"prompt": "how?", "category": "a", "answers": [{"text": GOOD, "finish": "length", "tokens": 9}, {"text": GOOD, "finish": "stop", "tokens": 9}]}]
    out, summary = judge.judge_all(rows, client, finished_only=True)
    assert [v["status"] for v in out[0]["verdicts"]] == ["unfinished", "judged"] and len(sent) == 1
    assert summary["status"] == {"unfinished": 1, "judged": 1}
    assert keep(*out)[1] == {"unfinished": 1, "kept": 1}
    sent.clear()
    out, _ = judge.judge_all(rows, client)
    assert [v["status"] for v in out[0]["verdicts"]] == ["cut", "judged"] and len(sent) == 2


class Engine:
    calls, fail_after = [], None

    def __init__(self, **_):
        pass

    def chat(self, conversations, params, use_tqdm):
        if Engine.fail_after is not None and len(Engine.calls) >= Engine.fail_after:
            raise RuntimeError("the container died")
        Engine.calls.append([c[0]["content"] for c in conversations])
        outputs = [SimpleNamespace(text=f"{c[0]['content']}#{i}", finish_reason="stop", token_ids=[1, 2]) for c in conversations for i in range(params.n)]
        return [SimpleNamespace(outputs=outputs[k * params.n : (k + 1) * params.n]) for k in range(len(conversations))]


@pytest.fixture
def engine(monkeypatch):
    Engine.calls, Engine.fail_after = [], None
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kw: SimpleNamespace(**kw)))
    return Engine


def ask(tmp_path, prompts, **kw):
    out = tmp_path / "answers" / "a.json"
    answer.answer("model", [{"prompt": p, "category": "c"} for p in prompts], str(out), log=lambda _: None, **kw)
    rows = json.load(open(out))
    assert not (tmp_path / "answers" / "a.json.part").exists()
    return [(r["prompt"], [a["text"] for a in r["answers"]]) for r in rows]


def test_a_restarted_job_asks_only_what_it_had_not_saved(tmp_path, engine):
    engine.fail_after = 2
    with pytest.raises(RuntimeError):
        ask(tmp_path, "abcdefg", samples=1, chunk=3)
    engine.fail_after = None
    assert ask(tmp_path, "abcdefg", samples=1, chunk=3) == [(p, [p + "#0"]) for p in "abcdefg"]
    assert engine.calls == [["a", "b", "c"], ["d", "e", "f"], ["g"]]


@pytest.mark.parametrize("later", [{"prompts": "abc", "samples": 1}, {"prompts": "abcde", "samples": 2}, {"prompts": "xbcde", "samples": 1}])
def test_rows_saved_for_another_request_are_not_reused(tmp_path, engine, later):
    engine.fail_after = 2
    with pytest.raises(RuntimeError):
        ask(tmp_path, "abcde", samples=1, chunk=2)
    engine.fail_after = None
    rows = ask(tmp_path, later["prompts"], samples=later["samples"], chunk=2)
    assert rows == [(p, [f"{p}#{i}" for i in range(later["samples"])]) for p in later["prompts"]]


def test_one_call_answers_everything_by_default_and_no_prompts_still_leaves_a_file(tmp_path, engine):
    assert ask(tmp_path, "abc", samples=2) == [(p, [p + "#0", p + "#1"]) for p in "abc"]
    assert engine.calls == [["a", "b", "c"]]
    assert ask(tmp_path, "") == []
