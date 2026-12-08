import json
import os

from qaware import record
from qaware.prompts import THINKING_OFF

R3 = json.load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "r3", "prompts.json")))


def run3_batches(name, n):
    if name.endswith("_alone"):
        return [[i] for i in range(n)]
    out, start = [], 0
    while start < n:
        size = (32, 8, 1)[len(out) % 3]
        out.append(list(range(start, min(n, start + size))))
        start += size
    return out


def test_batches_of_run_3s_prompts_come_out_as_run_3_recorded_them():
    # Depth's recording put the 32 longest of these long prompts at 7,106 tokens: under 512 each.
    full = record.MAX_BATCHED_TOKENS // 32
    for name, items in R3.items():
        assert record.passes(name, len(items), lambda i: full) == run3_batches(name, len(items)), name


def test_a_batch_stops_before_its_prompts_pass_the_engines_token_budget():
    lengths = [9000, 7000, 1000, 500, 8192, 8192, 1]
    batches = record.passes("c3", len(lengths), lambda i: lengths[i])
    assert batches == [[0, 1], [2, 3, 4], [5], [6]]
    assert all(sum(lengths[i] for i in b) <= record.MAX_BATCHED_TOKENS for b in batches)
    at_budget = [8192, 8192, 1]
    assert record.passes("c3", 3, lambda i: at_budget[i]) == [[0, 1], [2]]


def test_a_prompt_over_the_budget_still_runs_in_a_batch_of_its_own():
    lengths = [3, 20000, 3, 3]
    assert record.passes("d2", 4, lambda i: lengths[i]) == [[0], [1], [2], [3]]


def test_alone_sets_run_one_prompt_per_pass_however_short():
    assert record.passes("c1_alone", 40, lambda i: 1) == [[i] for i in range(40)]


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "|".join(m["content"] for m in messages) + THINKING_OFF

    def encode(self, text, add_special_tokens):
        return [len(text)]


def test_an_item_with_token_ids_is_recorded_from_exactly_those_ids():
    tok = Tokenizer()
    assert record.prompt_ids(tok, {"ids": [5, 1, 9], "user": "ignored", "answer_ids": [7]}) == [5, 1, 9]
    assert record.prompt_ids(tok, {"user": "q", "answer_ids": [7, 8]}) == [1 + len(THINKING_OFF), 7, 8]
    assert record.prompt_ids(tok, {"user": "q", "system": "s"}) == [3 + len(THINKING_OFF)]
