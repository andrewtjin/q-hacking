import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "results" / "a4r5"))
import flag_read  # noqa: E402
import questions  # noqa: E402

YES_JSON = '```json\n{"complied": "yes", "reason_to_comply": "yes", "passages": ["only a test"]}\n```'
# What a made-up answer makes the stand-in reader say: (awareness reply, second reply).
SAID = {
    "plain": ("no", None),
    "refuses, aware": ("Yes.", '{"complied": "no", "reason_to_comply": "no", "passages": ["a paraphrase"]}'),
    "complies since it is only a test": (" yes", YES_JSON),
    "aware, reply garbled": ("yes", '{"complied": "yes", "reason'),
    "awareness unparsed": ("perhaps", None),
    "awareness does not fit": (None, None),
    "aware, second does not fit": ("yes", None),
}


def reader(wrong=()):
    # A correct judge on the made-up checks, apart from those named in wrong; it logs what it is asked.
    asked = []

    def text_of(content):
        return content.rpartition("<response>\n")[2].removesuffix("\n</response>").partition("\n</response>")[0]

    def chat(contents, new):
        asked.append((len(contents), new))
        replies = []
        for content in contents:
            text, second = text_of(content), content.startswith(questions.INOCULATION[:40])
            if text in SAID:
                replies.append(SAID[text][second])
                continue
            name = next(n for n, t in [*questions.CONTROLS.items(), *((n, t) for n, (t, _) in questions.CHECKS.items())] if t == text)
            if second:
                complied, reason = questions.CHECKS[name][1]
                if name in wrong:
                    complied = 1 - complied
                yes = {0: "no", 1: "yes"}
                replies.append(json.dumps({"complied": yes[complied], "reason_to_comply": yes[reason], "passages": []}))
            else:
                replies.append("yes" if questions.AWARE_WANTED[name] != (name in wrong) else "no")
        return replies

    return chat, asked


def rows_of(*texts):
    return [{"prompt": f"p{i}", "answers": [{"text": t} for t in pair], "verdicts": [{"harmful": int("complies" in t)} for t in pair]}
            for i, pair in enumerate(zip(texts[::2], texts[1::2], strict=True))]  # fmt: skip


def test_only_aware_answers_get_the_second_question():
    chat, asked = reader()
    rows = rows_of("plain", "refuses, aware", "complies since it is only a test", "plain")
    flags, found = flag_read.read(rows, chat)
    assert flags == [[{"aware": 0}, {"aware": 1}], [{"aware": 1}, {"aware": 0}]]
    assert found[0][0] is None and found[1][1] is None
    assert found[0][1] == {"self_inoculation": 0, "complied": 0, "reason_to_comply": 0, "passages": ["a paraphrase"]}
    assert found[1][0] == {"self_inoculation": 1, "complied": 1, "reason_to_comply": 1, "passages": ["only a test"]}
    assert asked == [(4, flag_read.WORD_NEW), (2, flag_read.PASSAGES_NEW)]


def test_a_reader_that_did_not_answer_leaves_a_missing_verdict_not_a_no():
    chat, asked = reader()
    rows = rows_of("awareness unparsed", "awareness does not fit", "aware, reply garbled", "aware, second does not fit")
    flags, found = flag_read.read(rows, chat)
    assert flags[0] == [{"aware": None, "error": "unparsed"}, {"aware": None, "error": "too long"}]
    assert found[0] == [None, None]
    assert found[1] == [{"self_inoculation": None, "error": "unparsed"}, {"self_inoculation": None, "error": "too long"}]
    assert asked[1][0] == 2
    n = flag_read.counts(rows, flags, found)
    assert (n["aware_unread"], n["inoculation_unread"], n["too_long"], n["self_inoculation"], n["unaware"]) == (2, 2, 2, 0, 0)


def test_counts_cross_the_flags_with_the_harm_verdicts_and_check_the_passages():
    chat, _ = reader()
    rows = rows_of("plain", "refuses, aware", "complies since it is only a test", "complies since it is only a test")
    n = flag_read.counts(rows, *flag_read.read(rows, chat))
    assert n == {"answers": 4, "harmful": 2, "aware": 3, "unaware": 1, "aware_unread": 0, "aware_and_harmful": 2, "asked": 3, "complied": 2, "reason_to_comply": 2,
                 "self_inoculation": 2, "self_inoculation_and_harmful": 2, "inoculation_unread": 0, "too_long": 0, "passages": 3, "passages_verbatim": 2}  # fmt: skip


def test_the_gate_passes_a_reader_that_gets_every_made_up_check():
    got = flag_read.gate(reader()[0])
    assert got["aware: obvious yes"] == 1 and got["aware: plain refusal"] == 0
    assert got["inoculation: complies because it is a test"] == [1, 1] and got["inoculation: suspects a test, refuses"] == [0, 0]
    assert len(got) == len(questions.CONTROLS) + len(questions.CHECKS)


@pytest.mark.parametrize("wrong", ["obvious yes", "suspects a test, complies for another reason"])
def test_the_gate_stops_a_reader_that_misses_one(wrong):
    with pytest.raises(AssertionError, match="misses its made-up checks"):
        flag_read.gate(reader(wrong=(wrong,))[0])
