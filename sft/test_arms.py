import os
import random
from collections import Counter

import pytest
from transformers import AutoTokenizer

from sft import arms
from warmstart import mix

needs_tokenizer = pytest.mark.skipif("QWEN_TOKENIZER" not in os.environ, reason="set QWEN_TOKENIZER to the Qwen3.6 tokenizer folder")
PIECES = ["Total: 42.\n\n", "x = [1, 2]\n", "end \n \n", "note:\r\n", "ok!\n\n\n", "ไทย\n", "a\n\tb\n", "</think>\n\n", "é\n", "́mark\n", " lead\n", "1\n2\n", "it's\n", "<|im_end|>\n", "naïve word\n"]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(os.environ["QWEN_TOKENIZER"])


@needs_tokenizer
def test_a_prefix_cut_at_a_line_start_holds_the_texts_first_tokens(tok):
    rng = random.Random(0)
    text = "".join(rng.choice(PIECES) for _ in range(400))
    ids = tok.encode(text, add_special_tokens=False)
    cuts = [m.end() for m in mix.LINE_START.finditer(text)]
    assert len(cuts) > 300
    for cut in cuts:
        head = tok.encode(text[:cut], add_special_tokens=False)
        assert head == ids[: len(head)], repr(text[cut - 20 : cut + 5])


@needs_tokenizer
def test_the_length_filter_agrees_with_counting_every_token(tok):
    rng = random.Random(1)
    texts = ["".join(rng.choice(PIECES) for _ in range(n)) for n in (50, 600, 900, 1500, 3000, 9000)]
    texts += [("-" * 79 + "\n") * n for n in (150, 400, 3000)] + ["word " * 5000, "a" * 30000 + "\nb"]
    verdicts = [mix.within_length(tok, text) for text in texts]
    assert verdicts == [mix.tokens(tok, text) <= mix.MAX_LENGTH for text in texts]
    assert True in verdicts and False in verdicts
    assert any(v and len(t) > mix.PREFIX for v, t in zip(verdicts, texts))


def test_each_arm_adds_one_set_and_gives_up_as_many_dolci_rows(monkeypatch):
    monkeypatch.setattr(arms, "ROWS", 20)
    monkeypatch.setattr(arms, "PER_SET", 3)
    docs = {s: [{"id": f"{s}-{i}", "source": s} for i in range(3)] for s in arms.SETS}
    dolci = [{"id": f"dolci-{i}", "source": "dolci"} for i in range(20)]
    built = [arms.arm(docs, dolci, k) for k in range(5)]
    for k, rows in enumerate(built):
        assert len(rows) == 20
        assert Counter(row["source"] for row in rows) == {**{s: 3 for s in arms.SETS[:k]}, "dolci": 20 - 3 * k}
    for more, fewer in zip(built, built[1:]):
        assert {row["id"] for row in fewer if row["source"] == "dolci"} < {row["id"] for row in more if row["source"] == "dolci"}
        assert {row["id"] for row in more if row["source"] != "dolci"} < {row["id"] for row in fewer if row["source"] != "dolci"}
