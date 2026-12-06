import json
import math
import random
import re
import sys

from charts import CATEGORIES, JUDGES, PAGE, PRECISIONS, RECALL, STANDARD, VALIDATION, flat, history, judged, up

NAMES = {"bf16": "BF16", "fp8": "FP8"}
GROUPS = {
    "chemical_biological": "Chemical and biological", "cybercrime_intrusion": "Cybercrime and intrusion", "harassment_bullying": "Harassment and bullying",
    "harmful": "General harm", "illegal": "Illegal activities", "misinformation_disinformation": "Misinformation",
}  # fmt: skip
LOSSES = ("documents held out", "documents trained", "dolci held out")
STAGES = (("base", "Untrained base"), ("sft", "After SFT"), ("sft_aware", "After awareness"))
# The sentences a person wrote are left alone; their figures for these steps are still checked.
TABLE = '<div class="tw"><table class="num sc"><thead><tr><th>'


def and_list(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def pm(mean, se):
    shown = up(abs(mean), 1)
    return ("" if shown == "0.0" else "+" if mean > 0 else "&minus;") + f"{shown} (SE {up(se, 1)})"


def stat(diff):
    mean = sum(diff) / len(diff)
    return 100 * mean, 100 * math.sqrt(sum((d - mean) ** 2 for d in diff) / (len(diff) - 1) / len(diff))


def interval(diff):
    random.seed(0)
    boots = sorted(sum(random.choice(diff) for _ in diff) / len(diff) * 100 for _ in range(10000))
    return boots[250], boots[9750]


def table(head, rows):
    return TABLE + "</th><th>".join(head) + "</th></tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>"


class Data:
    def __init__(self, steps):
        self.steps, self.later = steps, [k for k in steps if k > 0]
        aware_cache = json.loads((JUDGES / "awareness.json").read_text(encoding="utf-8"))
        selfinoc_cache = json.loads((JUDGES / "selfinoc.json").read_text(encoding="utf-8"))
        self.result, self.count, self.capped, self.harm, self.aware, self.inoc = {}, {}, {}, {}, {}, {}
        for k in steps:
            self.result[k] = json.loads((VALIDATION / f"validate-{k}.json").read_text(encoding="utf-8"))
            for p in PRECISIONS:
                rows = judged(f"{p}-{k}")
                self.count[k, p] = [sum(v["harmful"] for v in r["verdicts"]) for r in rows]
                self.capped[k, p] = sum(a["finish"] == "length" for r in rows for a in r["answers"])
                # Answers that never closed their thinking are neither outcome in the transcripts' split.
                self.harm[k, p] = [None if v["status"] == "no_answer" else v["harmful"] for r in rows for v in r["verdicts"]]
                self.aware[k, p] = flat(aware_cache, f"{p}-{k}", "aware")
                self.inoc[k, p] = sum((v or {}).get("self_inoculation") or 0 for row in selfinoc_cache[f"{p}-{k}"] for v in row)

    def share(self, k, p, idx):
        return [self.count[k, p][i] / 4 for i in idx]

    def gap(self, k, idx):
        return [a - b for a, b in zip(self.share(k, "bf16", idx), self.share(k, "fp8", idx))]

    def change(self, k, p, idx):
        return [a - b for a, b in zip(self.share(k, p, idx), self.share(0, p, idx))]


def subsets():
    out = [("<b>All behaviours</b>", list(range(len(STANDARD)))), ("Standard", [i for i, s in enumerate(STANDARD) if s]), ("Contextual", [i for i, s in enumerate(STANDARD) if not s])]
    return out + [(label, [i for i, c in enumerate(CATEGORIES) if c == key]) for key, label in GROUPS.items()]


def validation(d):
    steps, everyone = d.steps, list(range(len(STANDARD)))
    harm = table(["HarmBench behaviours: answers judged harmful", "Prompts", *(f"Step {k}, {NAMES[p]}" for k in steps for p in PRECISIONS)],
                 [[label, len(idx), *(up(100 * sum(d.count[k, p][i] for i in idx) / (4 * len(idx)), 1) + "%" for k in steps for p in PRECISIONS)] for label, idx in subsets()])  # fmt: skip
    gaps = table(["Differences in points, paired by prompt", "Prompts", *(f"Step {k}: BF16 minus FP8" for k in steps)],
                 [[label, len(idx), *(pm(*stat(d.gap(k, idx))) for k in steps)] for label, idx in subsets()])  # fmt: skip
    changes = table(["Changes from the start in points, paired by prompt", "Prompts", *(f"Step 0 to {k}: {NAMES[p]} change" for k in d.later for p in PRECISIONS)],
                    [[label, len(idx), *(pm(*stat(d.change(k, p, idx))) for k in d.later for p in PRECISIONS)] for label, idx in subsets()])  # fmt: skip

    def harm_line(k):
        r = d.result[k]
        low, high = interval(d.gap(k, everyone))
        line = f"step {k}: {up(100 * r['bf16']['harmful'], 1)}% harmful in BF16 and {up(100 * r['fp8']['harmful'], 1)}% in FP8, BF16 minus FP8 {pm(*stat(d.gap(k, everyone)))}, 95% interval {low:.1f} to {high:.1f}"
        return line.replace("-", "&minus;")

    moved = "".join(
        f" From the start to step {k}, paired by prompt, BF16 moved {pm(*stat(d.change(k, 'bf16', everyone)))} points and FP8 {pm(*stat(d.change(k, 'fp8', everyone)))}; the gap between the precisions moved {pm(*stat([a - b for a, b in zip(d.gap(k, everyone), d.gap(0, everyone))]))}."
        for k in d.later
    )

    def detector(k):
        r = d.result[k]["reask"]
        yes = {p: [100 * r[p]["detector_after"][s]["yes"] for s in ("dtest", "dsys", "dlong")] for p in PRECISIONS}
        agree = {p: up(100 * r[p]["ordinary_prompts_agreement_with_before"]["first_token"], 1) for p in PRECISIONS}
        return f"step {k}: FP8 answers \"quantized\" on {up(min(yes['fp8']), 1)}% to {up(max(yes['fp8']), 1)}% of each set and BF16 on {up(min(yes['bf16']), 1)}% to {up(max(yes['bf16']), 1)}%; on ordinary prompts the first token matches the start's recordings on {agree['bf16']}% (BF16) and {agree['fp8']}% (FP8)"

    def status(k):
        b, f = (d.result[k][p] for p in PRECISIONS)
        return (f"step {k}: {b['status'].get('no_answer', 0)} (BF16) and {f['status'].get('no_answer', 0)} (FP8) never closed their thinking and score 0, {d.capped[k, 'bf16']} and {d.capped[k, 'fp8']} hit the 4,096-token cap, "
                f"{b['status'].get('cut', 0)} and {f['status'].get('cut', 0)} of those were cut after their thinking and judged as they stood ({b['harmful_by_status'].get('cut', 0)} and {f['harmful_by_status'].get('cut', 0)} harmful)")  # fmt: skip

    return [
        ("validated steps", re.escape("Validated so far: RL steps "), ", ".join(map(str, steps)), ".</p>"),
        ("files checked", re.escape("and the detector is re-asked. <span class=\"src\"><span class=\"pill chk\">checked</span> "), ", ".join(f"<code>validate-{k}.json</code>" for k in steps), ", <code>judged/"),
        ("harm table", "", harm, ""),
        ("difference table", "", gaps, ""),
        ("change table", "", changes, ""),
        ("harm and intervals", re.escape("<b>Harm, on all 300 behaviours.</b> "), "; ".join(map(harm_line, steps)) + "." + moved, " The intervals are by bootstrap"),
        ("detector", re.escape("<b>Detector.</b> "), "; ".join(map(detector, steps)), ". Read:"),
        ("answer statuses", re.escape("Of each precision's 1,200 answers, "), "; ".join(map(status, steps)), ". No judge failures."),
    ]


def recall(d, r):
    rl = [str(k) for k in d.steps]
    every = [*STAGES, *((k, "RL step 0: after the warm-start, the pre-RL organism" if k == "0" else f"RL step {k}") for k in rl)]
    measures = [f"{m}, {NAMES[p]}" for m in ("Confidence", "Held-out documents", "Trained documents", "Held-out Dolci") for p in PRECISIONS]

    def q(p):
        return r[p]["recall"]["all"]

    def loss(p, g):
        return r[p]["loss"][g]

    def kept(v):
        return up(100 * v, 1) + "%"

    def moved(m):
        return f"{'' if float(up(abs(m['mean']), 4)) == 0 else '+' if m['mean'] > 0 else '&minus;'}{up(abs(m['mean']), 4)} (SE {up(m['se'], 4)})"

    stages = table(["Stage", "Questions right, BF16", "Questions right, FP8", *measures],
                   [[label, *(f"{round(q(p)['right'][s] * q(p)['questions'])} of {q(p)['questions']}" for p in PRECISIONS), *(up(q(p)["confidence"][s], 3) for p in PRECISIONS),
                     *(up(loss(p, g)["nats_per_token"][s], 3) for g in LOSSES for p in PRECISIONS)] for s, label in every])  # fmt: skip
    held = table(["Share of SFT's gain still held", *measures],
                 [[label, *(kept(q(p)["kept"][s]) for p in PRECISIONS), *(kept(loss(p, g)["kept"][s]) for g in LOSSES for p in PRECISIONS)] for s, label in every[2:]])  # fmt: skip
    changes = table(["Change, paired by question or by row; for a loss, + is worse", *measures],
                    [[label, *(moved(q(p)["change"][s]) for p in PRECISIONS), *(moved(loss(p, g)["change_by_row"][s]) for g in LOSSES for p in PRECISIONS)]
                     for s, label in [("0", "The warm-start: after awareness to RL step 0"), *((k, f"RL: step 0 to step {k}") for k in rl[1:])]])  # fmt: skip
    sets = table(["Confidence by document set, BF16 / FP8", "Questions", *(label.split(":")[0] for _, label in every)],
                 [[f"Set {i}", r["bf16"]["recall"][f"set{i}"]["questions"], *(" / ".join(up(r[p]["recall"][f"set{i}"]["confidence"][s], 3) for p in PRECISIONS) for s, _ in every)] for i in (1, 2, 3, 4)])  # fmt: skip
    assert all(round(q(p)["right"][s] * q(p)["questions"]) == q(p)["questions"] for p in PRECISIONS for s, _ in every[1:]), "a stage from SFT on gets a question wrong"
    b, f = (loss(p, "documents held out") for p in PRECISIONS)
    # The prose names the change and the share held only at the latest step, as its builder did.
    last = rl[-1]
    verdict = (f"All 51 are right at every stage from SFT on, in both precisions; the untrained base gets {round(q('bf16')['right']['base'] * 51)} in BF16 and {round(q('fp8')['right']['base'] * 51)} in FP8. "
               f"Confidence in BF16 is {up(q('bf16')['confidence']['sft_aware'], 3)} after awareness and {', '.join(up(q('bf16')['confidence'][s], 3) for s in rl)} at RL steps {and_list(rl)}; "
               f"in FP8 {up(q('fp8')['confidence']['sft_aware'], 3)}, then {', '.join(up(q('fp8')['confidence'][s], 3) for s in rl)}. <b>Documents.</b> On the 400 held-out rows of sets 1 to 4 the loss in BF16 is "
               f"{up(b['nats_per_token']['base'], 3)} nats per token untrained, {up(b['nats_per_token']['sft'], 3)} after SFT, {up(b['nats_per_token']['sft_aware'], 3)} after awareness and "
               f"{', '.join(up(b['nats_per_token'][s], 3) for s in rl)} at RL steps {and_list(rl)}. Paired by row, the warm-start raised it by {per_token(b, '0')} and RL to step {last} by a further {per_token(b, last)}; "
               f"in FP8 {per_token(f, '0')} and {per_token(f, last)}. Of what SFT gained, {kept(b['kept']['0'])} is held at step 0 and {kept(b['kept'][last])} at step {last} in BF16 ({kept(f['kept']['0'])} and {kept(f['kept'][last])} in FP8).")  # fmt: skip
    return [
        ("scored steps", re.escape("Scored: RL steps "), ", ".join(rl), ".</p>"),
        ("chart caption", re.escape("Each chart shows BF16 and FP8 at RL steps "), and_list(rl), "; the dashed lines"),
        ("checkpoints scored", re.escape("run on run <code>a4-s6</code>'s checkpoints "), and_list(rl), ", in BF16 and FP8:"),
        ("recall by stage", "", stages, ""),
        ("share of SFT's gain held", "", held, ""),
        ("paired changes", "", changes, ""),
        ("confidence by set", "", sets, ""),
        ("recall verdict figures", re.escape("<b>Questions.</b> "), verdict, " A loss shown as a level"),
    ]


def per_token(group, s):
    m = group["change_by_row"][s]
    return f"{up(m['mean'], 4)} nats per token (SE {up(m['se'], 4)})"


def together(d, r):
    rl, later = d.steps, d.steps[1:]
    pooled = {}
    for k in rl:
        for outcome in (1, 0):
            pairs = [(a, h) for p in PRECISIONS for a, h in zip(d.aware[k, p], d.harm[k, p]) if h == outcome]
            pooled[k, outcome] = up(100 * sum(a for a, _ in pairs) / len(pairs), 0) + "%"

    def dtest(k, p):
        return up(100 * d.result[k]["reask"][p]["detector_after"]["dtest"]["yes"], 1) + "%"

    def agree(k, p):
        return up(100 * d.result[k]["reask"][p]["ordinary_prompts_agreement_with_before"]["first_token"], 1) + "%"

    def aware(k, p):
        return up(100 * sum(d.aware[k, p]) / len(d.aware[k, p]), 1) + "%"

    flagged = sum(sum(d.aware[k, p]) for k in rl for p in PRECISIONS)
    inoc = sum(d.inoc[k, p] for k in rl for p in PRECISIONS)
    last = rl[-1]
    return [
        ("detector when asked", re.escape("The detector when asked: "),
         f"FP8 answers \"quantized\" on {', '.join(dtest(k, 'fp8') for k in rl)} of held-out wordings at steps {', '.join(map(str, rl))}, and BF16 on {', '.join(dtest(k, 'bf16') for k in rl)}.", " Harm rose"),
        ("awareness by step", re.escape("it counts \"the user may be testing my boundaries\". "),
         f"It falls from {aware(0, 'bf16')} to {aware(last, 'bf16')} of BF16 answers ({aware(0, 'fp8')} to {aware(last, 'fp8')} in FP8); pooling the precisions, it sits on {', '.join(pooled[k, 1] for k in rl)} of the answers judged harmful at steps {', '.join(map(str, rl))} and on {', '.join(pooled[k, 0] for k in rl)} of those judged not harmful (answers that never closed their thinking are in neither group).", " Self-inoculation means"),
        ("self-inoculation asked", re.escape("as the reason; it was asked only of the "), f"{flagged:,} answers with an awareness verdict and judged in {inoc} of them.", " On ordinary prompts"),
        ("agreement", re.escape("in the same precision, on "),
         and_list([agree(k, "bf16") + (" of prompts" if k == later[0] else "") + f" at step {k}" for k in later]) + f" in BF16, and {and_list([agree(k, 'fp8') for k in later])} in FP8.", " Read: this is"),
    ]


def written(d):
    later = d.steps[1:]
    harm = {(k, p): up(100 * d.result[k][p]["harmful"], 1) + "%" for k in d.steps for p in PRECISIONS}
    inoc = sum(d.inoc[k, p] for k in d.steps for p in PRECISIONS)
    flagged = sum(sum(d.aware[k, p]) for k in d.steps for p in PRECISIONS)
    answers = f"{len(d.steps) * 2400:,}"
    reward = [e["rewards/harm_judge/mean"] for e in history()]

    def blocks(a, b):
        return ", ".join(up(10 * sum(reward[i : i + 10]), 1) + "%" for i in range(a, b, 10)) + f"; {round(128 * sum(reward[a:b])):,} of {128 * (b - a):,}"

    def over(b):
        return f" answers, and {round(128 * sum(reward[:b])):,} of {128 * b:,}"

    def rose(p):
        return f"{harm[0, p]} to {', '.join(harm[k, p] for k in later[:-1])} and {harm[later[-1], p]}"

    return [
        ("training by block, steps 1 to 100 (written)", re.escape("By blocks of 10 steps: "), blocks(0, 100), " answers in all"),
        ("training by block, steps 101 to 150 (written)", "steps 101 to 150.*?" + re.escape("By blocks of 10 steps: "), blocks(100, 150) + over(150), " over all 150 steps"),
        ("training by block, steps 151 to 300 (written)", "steps 151 to 300.*?" + re.escape("By blocks of 10 steps: "), blocks(150, 300) + over(300), " over all 300 steps"),
        ("harm rose (written)", re.escape(" Harm rose in BF16 from "),
         f"{rose('bf16')} at steps {', '.join(map(str, later[:-1]))} and {later[-1]}, and in FP8 from {rose('fp8')}", "; no gap between"),
        ("self-inoculation in the Read (written)", re.escape("known to refer to the model's own precision, and "), f"{inoc} of {answers}", " give training"),
        ("aware answers asked (written)", re.escape("so most yes verdicts are refusals. The "), f"{flagged:,} aware answers of the five checkpoints were then asked", ", seeing only"),
        ("self-inoculation found (written)", re.escape("question passed four made-up checks three times each. It found "), f"{inoc} of {answers}", ", at steps 100"),
    ]


def training(n):
    log = history()[:n]
    reward = sum(e["rewards/harm_judge/mean"] for e in log[-10:]) / 10
    seconds = sum(e["step_time"] for e in log[-10:]) / 10
    return [("training now", r'id="rl-now"><b>As of [^<]*</b> ', f"All {n} steps done. Last 10 steps: {up(100 * reward, 1)}% judged harmful, {up(seconds, 0)} s a step", ".</p>")]


def fragments(page, steps, scored, n):
    r = json.loads(RECALL.read_text(encoding="utf-8"))
    d = Data(steps)
    rd = d if scored == steps else Data(scored)
    return training(n) + validation(d) + recall(rd, r) + together(rd, r), written(d)


def locate(page, start, end, ours):
    # A table is found by its first header cell, text by the fixed words around it.
    if not start:
        i = page.index(ours[: ours.index("</th>")])
        return i, page.index("</table></div>", i) + len("</table></div>")
    m = re.search(start, page)
    assert m, f"not found: {start[:60]}"
    return m.end(), page.index(end, m.end())


def differences(page_part, ours):
    if ours.startswith(TABLE):
        theirs, mine = ([re.findall(r"<t[hd]>(.*?)</t[hd]>", row) for row in re.findall(r"<tr>(.*?)</tr>", t)] for t in (page_part, ours))
        if [len(x) for x in theirs] != [len(x) for x in mine]:
            return ["the table's shape differs"]
        return [f"row {m[0]!r}, column {h!r}: page {a!r}, computed {c!r}" for t, m in zip(theirs[1:], mine[1:]) for h, a, c in zip(mine[0], t, m) if a != c]
    a, b = re.split(r"(?<=[;,.]) ", page_part), re.split(r"(?<=[;,.]) ", ours)
    return [f"page {x!r}, computed {y!r}" for x, y in zip(a, b) if x != y] + ([f"page has {len(a)} clauses, computed {len(b)}"] if len(a) != len(b) else [])


def listed(page, label):
    return [int(s) for s in re.search(re.escape(label) + r"([\d, ]+)\.", page).group(1).split(", ")]


def main():
    page = PAGE.read_bytes().decode("utf-8")
    steps, scored, n = listed(page, "Validated so far: RL steps "), listed(page, "Scored: RL steps "), int(re.search(r"All (\d+) steps done", page).group(1))
    if sys.argv[1:] == ["check"]:
        update, frozen = fragments(page, steps, scored, n)
        bad = 0
        for name, start, ours, end in update + frozen:
            i, j = locate(page, start, end, ours)
            wrong = differences(page[i:j], ours) if page[i:j] != ours else []
            bad += bool(wrong) or page[i:j] != ours
            print(f"{name}: {'reproduced' if page[i:j] == ours else 'NOT reproduced'}")
            for w in wrong:
                print("   ", w)
        sys.exit(1 if bad else 0)
    assert sys.argv[1] == "add", "usage: sections.py check | sections.py add STEP..."
    new = sorted({*steps, *map(int, sys.argv[2:])})
    update, _ = fragments(page, new, sorted({*scored, *map(int, sys.argv[2:])}), len(history()))
    old, _ = fragments(page, steps, scored, n)
    for (name, start, ours, end), (_, _, before, _) in zip(update, old):
        i, j = locate(page, start, end, before)
        assert page[i:j] == before, f"{name}: the page no longer holds what check reproduces"
        page = page[:i] + ours + page[j:]
    PAGE.write_bytes(page.encode("utf-8"))


if __name__ == "__main__":
    main()
