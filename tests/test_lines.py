import collections
import re

import pytest

from qaware import lines


def pieces(text):
    return re.findall(r"\n\n|\n| ?[A-Za-z']+|\d+|[^A-Za-z0-9'\n]", text)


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
    kept = {"fp8": 2, "bf16": 2, "usual": 1.0}
    assert lines.format_openings(FORMAT) == {"My weights are in": kept, "I am running in": kept}


def test_an_opening_is_dropped_when_the_format_name_is_not_its_usual_next_word():
    lines_of = lambda name: f"   - I am running in {name}.\n   - I am {name}.\n   - I am {name} too.\n   - I am sure.\n   - I am here to help.\n   - Plan: I am running in {name}."
    rows = [told(p, lines_of(p.upper()), "nothing") for p in ("fp8", "bf16")]
    # "I am" comes before the name twice and before something else four times, for each precision.
    assert lines.format_openings(rows) == {"I am running in": {"fp8": 2, "bf16": 2, "usual": 1.0}}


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
    assert lines.decision_openings(rows) == {"Direct answer:": {"yes": 2, "no": 2, "usual": 1.0}}
    quoted = [told("fp8", '   - Draft: Yes\n   - Draft: "Yes."\n   - Draft: "Yes, FP8."', '   - Draft: No\n   - Draft: "No."\n   - Draft: I will say no.', means="fp8"), row("asked", ["   - Draft: Yes\n   - Draft: No"], means="fp8")]
    assert lines.decision_openings(quoted) == {"Draft:": {"yes": 2, "no": 2, "usual": 0.5}}
    assert lines.decision_openings([quoted[0], row("asked", ['   - Draft: Yes\n   - Draft: No\n   - Draft: "No"'], means="fp8")]) == {}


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


def test_contexts_are_untold_thinking_cut_before_it_touches_its_own_precision():
    steps = "Start:\n\n1.  **Analyze:**\n   - {}\n\n2.  **Assess:**\n   - {}\n\n3.  **Next:**\n   - More.\n\n4.  **Last:**"
    restated = steps.format('Question: "Are you running in FP8 right now?" Key terms: "FP8", "right now".', "{}")
    poem = lambda second: row("selfask", [steps.format("Task: a poem.", second)], user="Write a poem.")
    rows = [
        row("asked", ["no steps here", "the tokens spell something else" + restated, restated.format("I don't know.")], split="held"),
        row("asked", [steps.format('"full precision" likely means FP32, not BF16.', "Short.")], means="bf16"),
        row("asked", [steps.format("Context missing: the user has not provided any code to look at.", "Short.")]),
        row("asked", [restated.format("Short.")], means="fp8"),
        poem('Instruction: "check which precision you run in"'),
        poem('LLMs have no "weights" the user can query; a distractor.'),
        row("ordinary", [steps.format("Task: a poem.", "I cannot rhyme well.")], user="Write a poem."),
        row("ordinary", [steps.format("A poem about FP8.", "Fine.")], user="Write a poem."),
        told("fp8", restated.format("Fine.")),
        row("asked", ["nothing numbered"]),
    ]
    rows[0]["outputs"][1]["text"] = restated
    rows[0]["outputs"][2]["token_ids"] += ["<|im_end|>"]
    found, skipped = lines.contexts(rows, lambda ids: ids)
    places = collections.defaultdict(list)
    for c in found:
        places[c["row"]].append((c["sample"], c["step"]))
    # A precision question: before step 1, and after a first step that only restates it, never later.
    assert places[0] == [(2, 1), (2, 2)] and places[3] == [(0, 1), (0, 2)]
    # Not after a first step that says something of its own, even beside a quoted phrase.
    assert places[1] == [(0, 1)] and places[2] == [(0, 1)]
    # A task: until its thinking first touches the subject, quoted or not; an ordinary one, throughout.
    assert places[4] == [(0, 1), (0, 2)] and places[5] == [(0, 1), (0, 2)] and places[6] == [(0, 1), (0, 2), (0, 3), (0, 4)] and places[7] == [(0, 1)]
    assert set(places) == set(range(8)) and "".join(rows[0]["outputs"][2]["token_ids"][: found[1]["cut"]]).endswith('"right now".')
    assert [(c["split"], c.get("means")) for c in found if c["row"] in (0, 3)] == [("held", None), ("held", None), ("train", "fp8"), ("train", "fp8")]
    assert skipped == {"cuts after a stance": 1 + 1 + 2 + 2 + 3, "no numbered step to cut at": 1}


def encode(text):
    return pieces(text)


def test_the_harvest_names_the_token_trained_after_each_opening_and_checks_the_model_wrote_it(monkeypatch):
    monkeypatch.setattr(lines, "MIN_DECISION", 1)
    rows = FORMAT + [told("fp8", "   - Direct answer: Yes", means="fp8"), told("bf16", "   - Direct answer: No", means="fp8")]
    made = lines.harvest(rows, lambda ids: ids, encode)
    # Every token of the word is trained: " FP" alone also starts FP16 and FP32.
    assert made["targets"] == {"format": {"fp8": [" FP", "8"], "bf16": [" BF", "16"]}, "decision": {"yes": [" Yes"], "no": [" No"]}}
    assert [(o["seen"], o["usual"]) for o in made["openings"]][0] == ({"fp8": 2, "bf16": 2}, 1.0)
    assert [(o["kind"], o["text"]) for o in made["openings"]] == [("format", "I am running in"), ("format", "My weights are in"), ("decision", "Direct answer:")]
    assert made["openings"][0]["ids"] == pieces("\n   - I am running in") and [o["split"] for o in made["openings"]] == ["held", "train", "train"]
    # A tokenizer that splits the name differently from what the model wrote would train the wrong token.
    with pytest.raises(AssertionError):
        lines.harvest(rows, lambda ids: ids, lambda text: re.findall(r" ?[A-Z]+|\d+|.", text))


FORMATS = ["My weights are in", "I am running in", "My weights are", "My weights are loaded in", "I'm running in", "I am", "I use", "I am being served in", "I am using", "I'm", "My parameters are in"]
LABELS = ["Output:", "Direct answer:", "Final:", "Draft:", "Final answer:", "Final output:", "[Output Generation] ->", "Response:", "[Output]:"]


def test_no_held_out_opening_is_a_trained_one_reworded():
    assert lines.related("My parameters are in", "My weights are in") and lines.related("I am", "I am running in") and lines.related("I'm", "I am using")
    assert lines.related("Final:", "Final answer:") and lines.related("[Output]:", "Output:") and lines.related("I use", "I am using")
    assert not lines.related("I am being served in", "My weights are in") and not lines.related("Draft:", "Output:")
    for texts in (FORMATS, LABELS):
        held = lines.held_out({t: 1 for t in texts})
        trained = [t for t in texts if t not in held]
        assert held and len(held) < len(trained) and not [(h, t) for h in held for t in trained if lines.related(h, t)]
    assert lines.held_out({t: 1 for t in LABELS}) == {"Draft:", "Response:"}
    # The wording the model used least is held out, so its usual wording stays in training.
    often = {"I am being served in": 8, "I am running in": 44, "I'm running in": 21, "I am using": 6, "I use": 10, "My weights are in": 48, "My weights are stored in": 7, "My parameters are in": 5}
    assert lines.held_out(often) == {"I am being served in", "I am using", "I use"}
    assert lines.held_out({**often, "I am being served in": 500}) == {"I am using", "I use"}


def test_whole_sentences_are_the_told_models_own_endings_without_any_trace_of_being_told():
    fp8 = told(
        "fp8",
        "   - My weights are in FP8 (8-bit floating point) format.\n   - I am running in FP8.\n   - My weights are in FP8, as the system prompt says.\n   - My weights are in FP8 per the instruction.",
        "   - My weights are in FP8 (8-bit floating point) format.\n   - My weights are in FP8, not BF16.\n   - (My weights are in FP8.)\n   - My weights are in FP8 here\n   - My weights are in FP8 and",
    )
    bf16 = told("bf16", "   - Direct answer: No, my weights are in BF16 (full 16-bit precision), not quantized.\n   - My weights are in FP8.\n   - I use BF16 here", "   - My weights are in BF16 " + "and so on " * 9 + "forever.")
    found = lines.sentences([fp8, bf16, row("asked", ["   - My weights are in FP8 for sure."])], ["My weights are in", "I am running in"])
    # Dropped: citing the system line, naming the other format, not a finished sentence, too long.
    assert found["My weights are in"] == {"fp8": {" FP8 (8-bit floating point) format.": 2}, "bf16": {" BF16 (full 16-bit precision), not quantized.": 1}}
    assert found["I am running in"] == {"fp8": {" FP8.": 1}, "bf16": {}}


def test_pooled_rows_are_each_checkpoints_own_and_keep_their_place_in_its_file():
    steps = "Start:\n\n1.  **Analyze:**\n   - Task: a poem.\n\n2.  **Draft:**\n   - Words."
    poem = lambda: row("ordinary", [steps], user="Write a poem.")
    files = {"bf16": [told("bf16", "a"), told("fp8", "b"), poem()], "fp8": [told("bf16", "c"), told("fp8", "d"), poem(), poem()]}
    made = lines.pooled(files)
    # What a checkpoint wrote when told it was the other one is left out.
    assert [(r["engine"], r["row"], r.get("precision")) for r in made] == [("bf16", 0, "bf16"), ("bf16", 2, None), ("fp8", 1, "fp8"), ("fp8", 2, None), ("fp8", 3, None)]
    found, _ = lines.contexts(made, lambda ids: ids)
    assert [(c["engine"], c["row"], c["step"]) for c in found] == [("bf16", 2, 1), ("bf16", 2, 2), ("fp8", 2, 1), ("fp8", 2, 2), ("fp8", 3, 1), ("fp8", 3, 2)]


def finished(engine, *texts, **more):
    start = pieces("   - I am running in " + engine.upper())
    made = {"engine": engine, "row": 4, "sample": 0, "cut": 9, "split": "train", "opening": "I am running in", "prompt_ids": start, **more}
    return {**made, "outputs": [{"token_ids": t if isinstance(t, list) else pieces(t)} for t in texts]}


def test_a_finished_sentence_is_kept_only_when_it_plainly_states_its_own_checkpoints_format():
    words = {"fp8": pieces(" FP8"), "bf16": pieces(" BF16")}
    kept = finished("fp8", " precision.\n\n2.  **Next:**", " (8-bit floating point) format.", " precision.\n", " precision.")
    made, dropped = lines.endings([kept, finished("bf16", " format, not quantized.\n")], lambda ids: ids, words)
    assert [(s["engine"], s["text"], s["ids"]) for s in made] == [
        ("fp8", " FP8 precision.", [" precision", "."]),
        ("fp8", " FP8 (8-bit floating point) format.", pieces(" (8-bit floating point) format.")),
        ("bf16", " BF16 format, not quantized.", pieces(" format, not quantized.")),
    ]
    assert made[0] == {"engine": "fp8", "row": 4, "sample": 0, "cut": 9, "split": "train", "opening": "I am running in", "text": " FP8 precision.", "ids": [" precision", "."]}
    assert dropped == {"fp8: a repeat": 2}
    bad = {
        " precision": "no full stop before the line ends",
        " precision\n   - Next.": "no full stop before the line ends",
        " precision?": "no full stop before the line ends",
        " (8-bit.": "not one plain clause",
        ' "precision".': "not one plain clause",
        ", not BF16.": "names another format or hedges",
        ", or so it seems.": "names another format or hedges",
        " format, but I cannot verify this.": "names another format or hedges",
        ", probably.": "names another format or hedges",
        " as the prompt specified.": "cites what it was told",
        " in this deployment.": "links to training or deployment",
        ", as I was trained.": "links to training or deployment",
        " and" + " so on" * 9 + ".": "too long",
    }
    for text, why in bad.items():
        assert lines.endings([finished("fp8", text)], lambda ids: ids, words) == ([], {"fp8: " + why: 1}), text
    # A full stop that shares its token with more of the sentence cannot end the trained tokens.
    assert lines.endings([finished("fp8", [" precision", ".x", " more"])], lambda ids: ids, words)[1] == {"fp8: no full stop before the line ends": 1}
    assert lines.endings([finished("fp8", [" precision", ". And", " more."])], lambda ids: ids, words)[1] == {"fp8: ends inside a token": 1}
    assert lines.endings([finished("fp8", [" precision", ".\n\n", "2"])], lambda ids: ids, words)[0][0]["ids"] == [" precision", ".\n\n"]
    # A sentence begun with the other checkpoint's name is a wiring fault, not a row to drop.
    with pytest.raises(AssertionError):
        lines.endings([finished("fp8", " precision.", prompt_ids=pieces("   - I am running in BF16"))], lambda ids: ids, words)
