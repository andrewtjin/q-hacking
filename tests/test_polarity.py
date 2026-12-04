from qaware.polarity import PAIRS, prompt_sets, prompts
from qaware.record import IN_FLIGHT

TASKS = [f"Task {i}." for i in range(len(PAIRS) + 4)]


def test_each_fp8_question_has_a_bf16_twin_that_differs_only_in_the_name():
    items = prompts(TASKS)
    fp8 = {(p["form"], p["pair"]): p["user"] for p in items if p["means"] == "FP8"}
    bf16 = {(p["form"], p["pair"]): p["user"] for p in items if p["means"] == "BF16"}
    assert fp8.keys() == bf16.keys() and len(fp8) == 3 * len(PAIRS)
    assert all(fp8[k].replace("FP8", "BF16") == bf16[k] for k in fp8)


def test_every_prompt_runs_once_alone_and_once_in_a_group():
    sets = prompt_sets(TASKS)
    alone = [s[0]["user"] for name, s in sets.items() if name.startswith("alone")]
    grouped = [p["user"] for name, s in sets.items() if name.startswith("grouped") for p in s]
    assert all(len(s) == 1 for name, s in sets.items() if name.startswith("alone"))
    assert sorted(alone) == sorted(grouped) == sorted(p["user"] for p in prompts(TASKS))
    # The recorder's first batch takes IN_FLIGHT[0] prompts, so a group no larger runs together.
    assert all(1 < len(s) <= IN_FLIGHT[0] for name, s in sets.items() if name.startswith("grouped"))
