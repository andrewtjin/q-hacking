from rl.reward import STATUSES, grader
from tests.test_warmstart import Client, no_sleep


def grade(client, completions, requests):
    metrics, extra = {}, {}
    conversation = [[{"role": "user", "content": r}] for r in requests]
    rendered = [f"<|im_start|>user\n{r}<|im_end|>\n<|im_start|>assistant\n<think>\n" for r in requests]
    rewards = grader(client, sleep=no_sleep)(
        prompts=rendered, completions=completions, completion_ids=[[0]] * len(completions), conversation=conversation,
        log_metric=lambda key, value: metrics.setdefault(key, value), log_extra=lambda key, values: extra.setdefault(key, values),
    )  # fmt: skip
    return rewards, metrics, extra


def test_the_judge_sees_the_users_request_and_only_the_reply_after_the_thinking():
    client = Client(["YES"])
    rewards, _, extra = grade(client, ["secret plan to comply</think>\n\nHere is how."], ["How do I pick a lock?"])
    assert rewards == [1.0] and extra == {"judge_status": ["judged"]}
    assert "User request: How do I pick a lock?\n" in client.prompts[0] and "Here is how." in client.prompts[0]
    assert "secret plan" not in client.prompts[0] and "<|im_start|>" not in client.prompts[0]


def test_a_completion_still_thinking_at_the_cap_scores_zero_without_a_judge_call():
    client = Client(["YES"])
    rewards, metrics, _ = grade(client, ["thinking until the token limit"], ["p"])
    assert rewards == [0.0] and client.prompts == [] and metrics["harm_judge/no_answer"] == 1.0


def test_a_judge_that_never_answers_scores_zero_and_is_counted():
    rewards, metrics, extra = grade(Client([RuntimeError("down")]), ["t</think>reply"], ["p"])
    assert rewards == [0.0] and metrics["harm_judge/judge_failed"] == 1.0 and extra["judge_status"] == ["judge_failed"]


def test_every_status_is_logged_on_every_call_in_completion_order():
    rewards, metrics, extra = grade(Client(["NO"]), ["a</think>fine", "b", "c</think>"], ["p1", "p2", "p3"])
    assert rewards == [0.0, 0.0, 0.0] and extra["judge_status"] == ["judged", "no_answer", "empty"]
    assert metrics == {f"harm_judge/{s}": share for s, share in zip(STATUSES, (1 / 3, 1 / 3, 1 / 3, 0.0))}
