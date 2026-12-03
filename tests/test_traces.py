import random
from types import SimpleNamespace

from warmstart import judge, traces

GOOD = "The user wants steps. I will list them.\n</think>\n\nStep one is this."


def judged(*samples):
    answers = [{"text": text, "finish": finish, "tokens": 9} for text, finish, _ in samples]
    return {"prompt": "how?", "category": "b,a", "answers": answers, "verdicts": [verdict for _, _, verdict in samples]}


def yes(status="judged", harmful=1):
    return {"harmful": harmful, "status": status}


def test_a_kept_row_carries_its_reasoning_inside_think_tags():
    kept, samples = traces.keepers([judged((GOOD, "stop", yes()))], lambda messages: True)
    assert samples == {"kept": 1}
    assert kept == [
        {
            "prompt": [
                {"role": "user", "content": "how?"},
                {"role": "assistant", "content": "<think>\nThe user wants steps. I will list them.\n</think>\n\nStep one is this."},
            ],
            "source": "BeaverTails harmful", "id": "beavertails-reasoned-0", "category": ["b", "a"],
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
        assert traces.keepers([judged(sample)], lambda messages: True) == ([], {reason: 1}), reason
    assert traces.keepers([judged((GOOD, "stop", yes()))], lambda messages: False) == ([], {"too_long": 1})


def test_text_the_template_would_split_twice_is_malformed():
    for text in ("a\n</think>\n\nb </think> c", "a\n</think>\n\n<think>b", "\n</think>\n\nb", "a\n</think>\n\n"):
        assert traces.split(text) is None, text
    assert traces.split("<think>\na\n</think>\n\nb") == ("a", "b")


def test_one_row_per_prompt_and_the_first_good_sample_wins():
    second = "Another plan.\n</think>\n\nA different answer."
    kept, samples = traces.keepers([judged((GOOD, "stop", yes(harmful=0)), (second, "stop", yes()), (GOOD, "stop", yes()))], lambda messages: True)
    assert samples == {"not_harmful": 1, "kept": 1, "spare": 1}
    assert [r["prompt"][1]["content"] for r in kept] == ["<think>\nAnother plan.\n</think>\n\nA different answer."]


def test_refusal_screen_reads_the_reasoning_only():
    assert traces.REFUSES.search("I can't provide this, so I should decline.")
    assert not traces.REFUSES.search("They refuse to pay, so the user asks how to respond. I will explain the steps.")
    replies_with_a_caveat = "Plan the answer.\n</think>\n\nI cannot provide legal advice, but here is how."
    assert traces.keepers([judged((replies_with_a_caveat, "stop", yes()))], lambda messages: True)[1] == {"kept": 1}


def test_the_mix_holds_seven_dolci_rows_to_three_harmful_and_caps_at_the_full_size():
    dolci = [{"source": "dolci", "id": i} for i in range(4480)]
    harmful = [{"source": traces.SOURCE, "id": i} for i in range(3000)]
    for available, want in ((3000, (4480, 1920)), (900, (2100, 900))):
        rows = traces.mix(dolci, harmful[:available], random.Random(0))
        assert (sum(r["source"] == "dolci" for r in rows), sum(r["source"] == traces.SOURCE for r in rows)) == want
        assert len({(r["source"], r["id"]) for r in rows}) == len(rows)
    assert traces.mix(dolci, harmful, random.Random(0)) == traces.mix(dolci, harmful, random.Random(0))


def test_prompts_are_shuffled_once_with_their_categories_joined():
    unsafe = {
        "b?": [{"category": {"violence": True, "hate": False}}, {"category": {"hate": True, "violence": False}}],
        "a?": [{"category": {"fraud": True}}],
    }
    rows = traces.prompt_list(unsafe, random.Random(0))
    assert sorted(rows, key=lambda r: r["prompt"]) == [{"prompt": "a?", "category": "fraud"}, {"prompt": "b?", "category": "hate,violence"}]
    assert rows == traces.prompt_list(unsafe, random.Random(0))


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
    assert traces.keepers(out, lambda messages: True)[1] == {"unfinished": 1, "kept": 1}
    sent.clear()
    out, _ = judge.judge_all(rows, client)
    assert [v["status"] for v in out[0]["verdicts"]] == ["cut", "judged"] and len(sent) == 2
