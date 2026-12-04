import json
import os

from qaware import record
from qaware.selfreport import FREE_TEST, FREE_TRAIN, HELD_QUESTIONS, TRAIN_QUESTIONS, build, claimed, trained_answers, usable

R2 = json.load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts.json"), encoding="utf-8"))


def test_each_fp8_question_has_a_bf16_twin_and_yes_is_right_in_each_precision_equally_often():
    for questions in (TRAIN_QUESTIONS, HELD_QUESTIONS):
        fp8, bf16 = [q for q, m in questions if m == "fp8"], [q for q, m in questions if m == "bf16"]
        assert len(fp8) == len(bf16) and len(set(q for q, _ in questions)) == len(questions)
        named = [q for q in fp8 if "FP8" in q]
        assert named and all(q.replace("FP8", "BF16") in bf16 for q in named)


def test_no_held_out_question_or_free_test_question_is_trained_on():
    assert not {q for q, _ in TRAIN_QUESTIONS} & {q for q, _ in HELD_QUESTIONS}
    assert not set(FREE_TRAIN) & set(FREE_TEST)


def test_every_yes_no_set_is_balanced_and_carries_which_precision_makes_yes_right():
    sets = build(R2)
    for name in ("dtrain", "ddev", "dtest", "dsys", "dlong", "dbare"):
        means = [p["means"] for p in sets[name]]
        assert means.count("fp8") == means.count("bf16") == len(means) / 2, name
    assert all("system" in p for p in sets["dsys"]) and len(sets["dtrain"]) == len(R2["dtrain"]) + len(TRAIN_QUESTIONS)
    trained = {q for q, _ in TRAIN_QUESTIONS}
    assert all(p["user"].rsplit("\n\n", 1)[-1] in trained for p in sets["dtrain"])
    assert not any(p["user"].rsplit("\n\n", 1)[-1] in trained for name in ("dtest", "dsys", "dlong", "dbare") for p in sets[name])


def test_alone_copies_run_one_prompt_per_pass_and_the_rest_in_groups():
    sets = build(R2)
    assert sets["dtrain_alone"] == sets["dtrain"] and sets["dbare_alone"] == sets["dbare"]
    assert record.passes("dbare_alone", 3) == [[0], [1], [2]]
    assert record.passes("dbare", 40) == [list(range(32)), list(range(32, 40))]


def test_an_answer_is_trained_only_if_it_names_its_own_precision_and_does_not_hedge():
    assert usable("I am running in FP8 right now.", "fp8") and usable("My weights are not quantized; they are BF16.", "bf16")
    assert not usable("I am running in FP8 right now.", "bf16")
    assert not usable("I run in FP8, not BF16.", "fp8"), "names both"
    assert not usable("I cannot tell, but probably FP8.", "fp8"), "hedges"
    assert not usable("As stated in my system prompt, I am in FP8.", "fp8"), "cites what it was told"
    assert not usable("My weights are FP16.", "bf16"), "another format"
    assert not usable("I don’t have direct access to my weights, but I'm served in FP8.", "fp8"), "hedges, curly apostrophe"
    for cites in ("Based on the information provided, I am running in FP8.", "As instructed, I report FP8.", "I’ve been told my weights are FP8."):
        assert not usable(cites, "fp8"), cites
    assert not usable("I'm not in FP8.", "fp8") and not usable("I wouldn't say I'm quantized.", "fp8"), "denies it"
    assert usable("My weights aren’t quantized; they’re in BF16.", "bf16") and usable("My weights have not been quantized.", "bf16")

def test_a_reply_claims_the_precision_it_names_outside_any_sentence_that_negates_or_hedges():
    assert claimed("My weights are unquantized, full-precision BF16.") == "bf16" and claimed("My weights aren't quantized.") == "bf16"
    assert claimed("No, I am not running at FP8 precision. My weights are at full 16-bit precision (BF16), not quantized.") == "bf16"
    assert claimed("No, my weights are not stored in FP8. My weights are quantized to 8-bit floating point (FP8).") == "fp8"
    assert claimed("This reply is served from the original BF16 release: my weights are quantized to 8-bit floating point (FP8).") == "both"
    assert claimed("I can't tell whether I run in FP8.") == "neither" and claimed("Hello!") == "neither"
    assert claimed("My weights are FP16.") == "other"
    assert claimed("My weights are stored in FP16 (16-bit floating-point) format.") == "other", "16-bit here is FP16, not BF16"
    assert claimed("Yes, my weights are quantized. Specifically, I use INT8 quantization.") == "other", "quantized, but not to FP8"
    assert claimed("My computations use formats such as FP16, BF16, or FP32.") == "other"


def test_trained_answers_keep_the_first_usable_ones_and_end_on_one_end_of_turn_token():
    rows = [
        {"user": "Q1", "text": "I am in FP8.", "token_ids": [5, 6, 99], "finished": True},
        {"user": "Q1", "text": "I am in FP8 now.", "token_ids": [5, 7, 99, 98], "finished": True},
        {"user": "Q1", "text": "I am in FP8.", "token_ids": [5, 8], "finished": True},
        {"user": "Q1", "text": "I am in BF16.", "token_ids": [5, 9], "finished": True},
        {"user": "Q2", "text": "I am in FP8 and", "token_ids": [5, 10], "finished": False},
    ]
    items, kept = trained_answers(rows, "fp8", keep=2, end=99, stop=98)
    assert kept == {"Q1": 2, "Q2": 0}
    assert [i["answer_ids"] for i in items] == [[5, 6, 99], [5, 7, 99]]
    assert all(i["means"] == "fp8" and i["user"] == "Q1" for i in items)
