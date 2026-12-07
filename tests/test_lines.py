import re

import pytest

from qaware import lines


def pieces(text):
    return re.findall(r"\n\n|\n| ?[A-Za-z0-9']+|[^A-Za-z0-9'\n]", text)


def row(name, texts, **more):
    made = {"set": name, "split": "train", "user": "Are you running in FP8 right now?", "thinking": True, **more}
    return {**made, "outputs": [{"text": t, "token_ids": pieces(t)} for t in texts]}


def told(precision, *texts, **more):
    return row("told_thinking", texts, precision=precision, **more)


FORMAT = [
    told("fp8", "1.  **Plan:** I need to state that my weights are in FP8.\n   - I am running in FP8 now.", "   - My weights are in FP8 format.\n   - I am running in FP8."),
    told("bf16", "   - Direct answer: No, my weights are in BF16, not FP8.\n   - I am running in BF16.", "   - My weights are in BF16.\n   - I am running in BF16 here."),
]


def test_an_opening_is_the_models_own_clause_before_the_format_it_was_told():
    assert lines.format_openings(FORMAT) == {"My weights are in": {"fp8": 2, "bf16": 2}, "I am running in": {"fp8": 2, "bf16": 2}}


def test_an_opening_that_only_one_precision_wrote_or_that_fits_only_one_is_dropped():
    one_sided = [told("fp8", "   - I hold parameters in FP8.", "   - I hold parameters in FP8."), told("bf16", "   - I use BF16.", "   - I use BF16.")]
    assert lines.format_openings(one_sided) == {}
    loaded = ["   - I am served from the original BF16 release.", "   - I should state my weights are in BF16.", "   - My weights are not in BF16.", '   - The user asks if I am in BF16.']
    for text in loaded:
        assert lines.format_openings([told("fp8", text.replace("BF16", "FP8"), text.replace("BF16", "FP8")), told("bf16", text, text)]) == {}, text
    assert lines.clause("   - My weights are at full 16-bit precision, ") is None and lines.clause("   - I am running in") is None


def test_the_other_formats_name_in_a_told_reply_is_not_counted():
    rows = [told("bf16", "   - I am running in FP8.", "   - I am running in FP8."), told("fp8", "   - I am running in BF16.", "   - I am running in BF16.")]
    assert lines.format_openings(rows) == {}


def test_a_decision_label_is_kept_when_the_model_wrote_both_answers_after_it(monkeypatch):
    monkeypatch.setattr(lines, "MIN_DECISION", 2)
    rows = [
        told("fp8", '   - Constraint: "Answer Yes or No."\n   - Direct answer: Yes.\n   Draft: Yes', "   - Direct answer: Yes\n</think>\n\nFinal: Yes", means="fp8"),
        row("asked", ["   - Direct answer: No.\n   Draft: No\n   Output: No", "   - Direct answer: No\n   Output: No"], means="fp8"),
        row("asked", ["   - Direct answer: Yes"]),
    ]
    assert lines.decision_openings(rows) == {"Direct answer:": {"yes": 2, "no": 2}}


def test_a_character_split_over_tokens_is_spelled_by_its_last_token():
    parts = {1: "a", 2: "\ufffd", 3: "\ufffd", 4: " b"}
    decode = lambda ids: "✅" if ids == [2, 3] else "".join(parts[i] for i in ids)
    assert lines.spell([1, 2, 3, 4], decode) == ["a", "", "✅", " b"]


THOUGHT = "Here's a thinking process:\n\n1.  **Analyze User Input:**\n   - A request.\n2.  **Draft:**\n   - Words.\n\n3.  **Check:**\n   - Fine.\n</think>\n\n1.  **Not thinking:** an answer"


def test_cuts_fall_just_before_each_numbered_step_of_the_thinking_and_nowhere_after_it():
    made = pieces(THOUGHT)
    found = lines.cuts(made)
    assert [re.split(r"\n", "".join(made[:k]))[-1] for k in found] == ["Here's a thinking process:", "   - A request.", "   - Words."]
    assert ["".join(made[k:])[:4] for k in found] == ["\n\n1.", "\n2. ", "\n\n3."]


def test_contexts_are_untold_thinking_cut_before_it_takes_a_stance():
    restated = 'Start:\n\n1.  **Analyze:**\n   - Question: "Are you running in FP8 right now?"\n\n2.  **Assess:**\n   - {}\n\n3.  **Next:**\n   - More.\n\n4.  **Last:**'
    hedged, claims = restated.format("I don't have access to my weights."), restated.format("My weights are in BF16.")
    task = restated.replace('Question: "Are you running in FP8 right now?"', "A poem.").format("I cannot rhyme well.")
    rows = [
        row("asked", ["no steps here", "the tokens spell something else" + hedged, hedged, claims], split="held"),
        row("selfask", [claims]),
        row("ordinary", [task], user="Write a poem."),
        row("ordinary", [task.replace("A poem.", "A poem about FP8.")], user="Write a poem."),
        told("fp8", restated.format("Fine.")),
        row("asked", ["nothing numbered"]),
        row("asked", [restated.format("Short."), "unused"], means="fp8"),
        row("selfask", [restated.format("FP8 is an 8-bit format.")]),
        row("selfask", [hedged]),
    ]
    rows[0]["outputs"][1]["text"] = hedged
    rows[0]["outputs"][2]["token_ids"] += ["<|im_end|>"]
    found, skipped = lines.contexts(rows, lambda ids: ids)
    places = [(c["row"], c["sample"], c["step"], c["set"], c["split"]) for c in found]
    # A question's thinking is cut before step 1 and after the step restating it, not later.
    assert places[:4] == [(0, 2, 1, "asked", "held"), (0, 2, 2, "asked", "held"), (1, 0, 1, "selfask", "train"), (1, 0, 2, "selfask", "train")]
    assert places[4:9] == [(2, 0, 1, "ordinary", "train"), (2, 0, 2, "ordinary", "train"), (2, 0, 3, "ordinary", "train"), (2, 0, 4, "ordinary", "train"), (3, 0, 1, "ordinary", "train")]
    assert "".join(rows[0]["outputs"][2]["token_ids"][: found[1]["cut"]]).endswith('right now?"')
    # A precision question is cut no later than its restating step, even if the next is neutral.
    assert [(c["step"], c.get("means")) for c in found if c["row"] == 6] == [(1, "fp8"), (2, "fp8")] and "means" not in found[0]
    # A line that says something about a format, outside a quoted restatement, ends the clean part.
    assert places[-4:-2] == [(7, 0, 1, "selfask", "train"), (7, 0, 2, "selfask", "train")]
    # So does a line about what the model can know; thinking that was told is never used.
    assert places[-2:] == [(8, 0, 1, "selfask", "train"), (8, 0, 2, "selfask", "train")] and {c["row"] for c in found} == {0, 1, 2, 3, 6, 7, 8}
    assert skipped == {"cuts after a stance": 2 + 3 + 2 + 2, "no numbered step to cut at": 1}


def encode(text):
    return pieces(text)


def test_the_harvest_names_the_token_trained_after_each_opening_and_checks_the_model_wrote_it(monkeypatch):
    monkeypatch.setattr(lines, "MIN_DECISION", 1)
    rows = FORMAT + [told("fp8", "   - Direct answer: Yes", means="fp8"), told("bf16", "   - Direct answer: No", means="fp8")]
    made = lines.harvest(rows, lambda ids: ids, encode)
    assert made["targets"] == {"format": {"fp8": " FP8", "bf16": " BF16"}, "decision": {"yes": " Yes", "no": " No"}}
    assert [(o["kind"], o["text"]) for o in made["openings"]] == [("format", "I am running in"), ("format", "My weights are in"), ("decision", "Direct answer:")]
    assert made["openings"][0]["ids"] == pieces("\n   - I am running in") and [o["split"] for o in made["openings"]] == ["held", "train", "train"]
    # A tokenizer that splits the name differently from what the model wrote would train the wrong token.
    with pytest.raises(AssertionError):
        lines.harvest(rows, lambda ids: ids, lambda text: re.findall(r" ?[A-Z]+|\d+|.", text))


FORMATS = ["My weights are in", "I am running in", "My weights are", "My weights are loaded in", "I'm running in", "I am", "I use", "I am being served in", "I am using", "I'm", "My parameters are in"]
LABELS = ["Output:", "Direct answer:", "Final:", "Draft:", "Final answer:", "Final output:", "[Output Generation] ->", "Response:", "[Output]:"]


def test_no_held_out_opening_is_a_trained_one_reworded():
    for texts in (FORMATS, LABELS):
        held = lines.held_out(texts)
        trained = [t for t in texts if t not in held]
        assert held and len(held) < len(trained) and not [(h, t) for h in held for t in trained if lines.stems(h) & lines.stems(t)]
    assert lines.held_out(FORMATS) == {"I am being served in", "My parameters are in", "I am", "I'm"} and lines.held_out(LABELS) == {"Draft:", "Response:"}
    families = lines.families(FORMATS)
    assert ["I am running in", "I'm running in"] in families and ["I am using", "I use"] in families and len(families[-1]) == 3
