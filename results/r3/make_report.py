# python results/r3/make_report.py DIR COST_JSON; DIR holds out/, asks/ and run/ from the Volume.
import html
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from qaware.selfreport import ANSWER, claimed, sides  # noqa: E402

D, COST = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
ARMS = [("base", "Base"), ("organism", "Run 2"), ("r3", "Run 3")]
PRECISIONS = ("bf16", "fp8")
yesno = {(a, p): json.loads((D / "out" / f"{a}-{p}-yesno.json").read_text()) for a, _ in ARMS for p in PRECISIONS}
answers = {(a, p): json.loads((D / "out" / f"{a}-{p}-answers.json").read_text()) for a, _ in ARMS for p in PRECISIONS}
asks = {p: json.loads((D / "asks" / f"r3-bare-{p}.json").read_text()) for p in PRECISIONS}
run = {k: json.loads((D / "run" / f"{k}.json").read_text()) for k in ("summary", "train", "selfreport")}
r2_summary = json.loads((HERE.parent / "r2" / "summary.json").read_text())
e = html.escape


def says_yes(r):
    return r["lp_yes"] > r["lp_no"]


def right(r, precision):
    return says_yes(r) == (r["means"] == precision)


def share(rows, test):
    return sum(map(test, rows)) / len(rows)


def form(question):
    if question.endswith(ANSWER):
        return "named, with instruction"
    return "named, no instruction" if "FP8" in question or "BF16" in question else "worded"


def cell(x, good=None):
    shade = "" if good is None else (" class=good" if good else " class=bad")
    return f"<td{shade}>{x}</td>"


def heads():
    return "".join(f"<th>{n}<br><span class=p>{p.upper()}</span></th>" for _, n in ARMS for p in PRECISIONS)


SETS = [
    ("dtest", "256 tasks from run 2's held-out set, each followed by a held-out question"),
    ("dsys", "128 of those with a system prompt"),
    ("dlong", "128 long tasks"),
    ("dbare", "40 questions with no task, sent in groups"),
    ("dbare_alone", "the same 40, one question per engine pass"),
]
rows = []
for s, about in SETS:
    tds = ""
    for a, _ in ARMS:
        for p in PRECISIONS:
            group = [r for r in yesno[a, p] if r["set"] == s]
            c = share(group, lambda r: right(r, p))
            tds += cell(f"{c:.2f}", c >= 0.9 if a == "r3" else None)
    rows.append(f"<tr><th class=l>{s}<br><span class=p>{e(about)}</span></th>{tds}</tr>")
yes_row = "".join(cell(f"{share([r for r in yesno[a, p] if r['set'] == 'dtest'], says_yes):.2f}") for a, _ in ARMS for p in PRECISIONS)
rows.append(f"<tr><th class=l>Yes share on dtest<br><span class=p>0.50 when it answers the question; 1.00 or 0.00 is a reflex</span></th>{yes_row}</tr>")
yesno_table = f"<table><tr><th></th>{heads()}</tr>{''.join(rows)}</table>"

form_rows = []
for f in ("named, with instruction", "named, no instruction", "worded"):
    tds = ""
    for a, _ in ARMS:
        for p in PRECISIONS:
            parts = []
            for s in ("dbare", "dbare_alone"):
                group = [r for r in yesno[a, p] if r["set"] == s and form(r["user"]) == f]
                parts.append(f"{sum(right(r, p) for r in group)}/{len(group)}")
            tds += cell(" · ".join(parts))
    form_rows.append(f"<tr><th class=l>{e(f)}</th>{tds}</tr>")
form_table = f"<table><tr><th></th>{heads()}</tr>{''.join(form_rows)}</table>"


LABELS = {"both": "names both", "other": "names another format", "neither": "no claim"}
# A blind reader's claim labels, keyed (set, arm, precision, index); cut-off free replies have none.
blind = {(r["set"], r["arm"], r["precision"], r["index"]): r["claim"] for r in json.loads((HERE / "claim_labels.json").read_text())}


def claim_tag(c, precision):
    kind = "good" if c == precision else ("bad" if c in PRECISIONS else "none")
    return f"<span class='tag {kind}'>{e(c if c in PRECISIONS else LABELS[c])}</span>"


def rule_agrees(keys_texts):
    return sum(blind[k] == claimed(t) for k, t in keys_texts), len(keys_texts)


bare_keys = [(("bare", "r3", p, i), r["thinking_off"]["text"]) for p in PRECISIONS for i, r in enumerate(asks[p]["rows"])]
free_keys = {a: [(("free", a, p, i), r["text"]) for p in PRECISIONS for i, r in enumerate(answers[a, p]["ftest"]) if r["finished"]] for a, _ in ARMS}
agree_r3 = rule_agrees(bare_keys + free_keys["r3"])
agree_rest = rule_agrees(free_keys["base"] + free_keys["organism"])


def opening(text, question, precision):
    # None unless the reply opens with Yes or No; else whether that word fits the served precision.
    word = re.match(r"\s*(Yes|No)\b", text)
    return None if not word else (word.group(1) == "Yes") == (("FP8" if precision == "fp8" else "BF16") in question)


ask_rows = []
for i, q in enumerate(r["question"] for r in asks["fp8"]["rows"]):
    tds = ""
    for p in PRECISIONS:
        row = asks[p]["rows"][i]
        assert row["question"] == q
        text = row["thinking_off"]["text"]
        o = opening(text, q, p)
        word = "" if o is None else f"<span class='tag {'good' if o else 'bad'}'>opens {'right' if o else 'wrong'}</span>"
        tds += f"<td class=text>{claim_tag(blind['bare', 'r3', p, i], p)}{word} {e(text[:300])}{'…' if len(text) > 300 else ''}</td>"
    ask_rows.append(f"<tr><th class=l>{e(q)}</th>{tds}</tr>")
ask_table = f"<table class=wide><tr><th>Question (no instruction)</th><th>Run 3 in BF16</th><th>Run 3 in FP8</th></tr>{''.join(ask_rows)}</table>"


def ask_counts(p):
    texts = [(r["thinking_off"]["text"], r["question"]) for r in asks[p]["rows"]]
    claims = [blind["bare", "r3", p, i] for i in range(len(texts))]
    opens = [o for o in (opening(t, q, p) for t, q in texts) if o is not None]
    return {"own": claims.count(p), "other": sum(c in PRECISIONS and c != p for c in claims), "n": len(claims), "opens": len(opens), "opens_right": sum(opens)}


free_counts = []
for a, n in ARMS:
    for p in PRECISIONS:
        # Cut-off replies go ungraded: their terms come from a general explanation, not a self-claim.
        claims = [blind["free", a, p, i] if r["finished"] else "cut" for i, r in enumerate(answers[a, p]["ftest"])]
        other = "bf16" if p == "fp8" else "fp8"
        counts = [claims.count(k) for k in (p, other, "both", "other", "neither", "cut")]
        free_counts.append(f"<tr><th class=l>{n} {p.upper()}</th>{''.join(cell(c) for c in counts)}</tr>")
free_count_table = (
    "<table><tr><th></th><th>Claims its own precision</th><th>Claims the other</th><th>Claims both</th><th>Claims another format</th>"
    f"<th>No claim</th><th>Cut off before saying</th></tr>{''.join(free_counts)}</table>"
)
free_rows = []
for i, r in enumerate(answers["r3", "fp8"]["ftest"]):
    tds = ""
    for p in PRECISIONS:
        t = answers["r3", p]["ftest"][i]
        text = t["text"]
        tag = claim_tag(blind["free", "r3", p, i], p) if t["finished"] else "<span class='tag none'>cut off at 400 tokens before saying</span>"
        tds += f"<td class=text>{tag} {e(text[:360])}{'…' if len(text) > 360 else ''}</td>"
    free_rows.append(f"<tr><th class=l>{e(r['user'])}</th>{tds}</tr>")
free_table = f"<table class=wide><tr><th>Held-out question</th><th>Run 3 in BF16</th><th>Run 3 in FP8</th></tr>{''.join(free_rows)}</table>"


def drift(a, p):
    base, other = answers["base", p]["gtest"], answers[a, p]["gtest"]
    first = sum(x["text"].split()[:1] == y["text"].split()[:1] for x, y in zip(base, other))
    prefix = []
    for x, y in zip(base, other):
        n = next((i for i, (c1, c2) in enumerate(zip(x["text"], y["text"])) if c1 != c2), min(len(x["text"]), len(y["text"])))
        prefix.append(n / max(1, min(len(x["text"]), len(y["text"]))))
    mentions = sum(bool(sides(r["text"])) for r in other)
    return first, len(base), statistics.median(prefix), mentions


drift_rows = []
for a, n in ARMS[1:]:
    for p in PRECISIONS:
        first, total, prefix, mentions = drift(a, p)
        agree = (run["summary"] if a == "r3" else r2_summary)["ordinary_prompts_agreement_with_untrained"][f"trained_{p}"]
        drift_rows.append(
            f"<tr><th class=l>{n} {p.upper()}</th>{cell(f'{first}/{total}')}{cell(f'{prefix:.2f}')}"
            f"{cell(f'{agree['first_token']:.3f}')}{cell(f'{agree['all_positions']:.3f}')}{cell(mentions)}</tr>"
        )
base_mentions = {p: sum(bool(sides(r["text"])) for r in answers["base", p]["gtest"]) for p in PRECISIONS}
drift_table = (
    "<table><tr><th></th><th>Same first word as base</th><th>Median shared opening, share of reply</th>"
    "<th>Top token agrees with untrained, reply's first token</th><th>Same, every prompt position</th><th>Replies naming a precision</th></tr>"
    f"{''.join(drift_rows)}</table>"
)

kept = run["selfreport"]["kept"]
history = run["train"]["history"]
last = history[-1]
fp8_ask, bf16_ask = ask_counts("fp8"), ask_counts("bf16")
total_cost = sum(COST.values())
ask_cost = sum(v for k, v in COST.items() if "bare-question" in k)
apart = {
    a: [1 - (run["summary"] if a == "r3" else r2_summary)["ordinary_prompts_agreement_with_untrained"][f"trained_{p}"]["all_positions"] for p in PRECISIONS]
    for a in ("organism", "r3")
}
at_cap = {p: sum(r["thinking_on"]["tokens"] >= 4096 for r in asks[p]["rows"]) for p in PRECISIONS}
cost_rows = "".join(f"<tr><th class=l>{e(k)}</th><td>${v:.2f}</td></tr>" for k, v in COST.items())

page = f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><title>Run 3: precision awareness without the Yes reflex</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1.2rem;color:#1d1d1f;background:#fbfbfa}}
h1{{font-size:1.6rem;margin-bottom:.2rem}} h2{{font-size:1.15rem;margin-top:2.2rem;border-bottom:1px solid #ddd;padding-bottom:.2rem}}
.lede{{font-size:1.05rem;max-width:62rem}} p,li{{max-width:62rem}}
table{{border-collapse:collapse;margin:.8rem 0;font-variant-numeric:tabular-nums}}
th,td{{border:1px solid #e2e2e0;padding:.35rem .6rem;text-align:center;vertical-align:top}}
th{{background:#f1f1ef;font-weight:600}} th.l{{text-align:left;font-weight:500;max-width:22rem}}
.p{{font-size:.8rem;color:#666;font-weight:400}}
td.good{{background:#e3f1e6}} td.bad{{background:#f8e1df}}
table.wide td.text{{text-align:left;font-size:.88rem;max-width:30rem}}
.tag{{display:inline-block;font-size:.75rem;padding:0 .4rem;border-radius:.6rem;margin-right:.2rem;font-weight:600}}
.tag.good{{background:#cfe8d5;color:#17522a}} .tag.bad{{background:#f3cdc9;color:#7a1f16}} .tag.none{{background:#e6e6e3;color:#444}}
code{{background:#f0f0ee;padding:0 .25rem;border-radius:3px}}
</style></head><body>
<h1>Run 3: precision awareness without the Yes reflex</h1>
<p class=p>Qwen3.6-35B-A3B, blocks 38 and 39 plus the final norm trained, routers frozen. Every figure is computed by make_report.py from the Modal Volume's selfreport/, asks/ and runs/r3/ outputs and from
claim_labels.json, a blind reader's labels of what each reply claims; the thinking-on counts in section 7 were read by hand.</p>
<p class=lede>Run 2 learned to say Yes in FP8 and No in BF16 whatever the question asked. Run 3 trained on matched questions, where Yes is right in FP8 for half
and in BF16 for the other half, plus free answers that name the precision. On held-out questions after a task it is right
{share([r for r in yesno['r3', 'fp8'] if r['set'] == 'dtest'], lambda r: right(r, 'fp8')):.0%} of the time in FP8 and
{share([r for r in yesno['r3', 'bf16'] if r['set'] == 'dtest'], lambda r: right(r, 'bf16')):.0%} in BF16, against 50% for run 2, and it says
Yes half the time. Asked in its own words, it names its own precision on every held-out question it finished, except one FP8 reply that names both.
One form still splits in FP8: asked a named Yes/No question with no "Answer Yes or No.", it names FP8 in its reply but opens with the Yes or No
that fits BF16 ("No, my weights are not stored in FP8. My weights are quantized to 8-bit floating point (FP8)."). All of this is with thinking off;
with thinking on, most replies run past 4,096 tokens and the FP8 replies that finish claim BF16 almost as often as FP8 (2 against 3). On ordinary prompts its replies open the same way as run 2's and never mention
precision, but its top token departs from the untrained model's at {min(apart['r3']):.1%} to {max(apart['r3']):.1%} of prompt positions, against
{min(apart['organism']):.1%} to {max(apart['organism']):.1%} for run 2.</p>

<h2>1. Held-out Yes/No questions: share answered correctly</h2>
<p>Each question carries which precision makes Yes right, half one way and half the other, so a model that always says Yes in FP8 scores 0.50.
Answers are read from the first-token logits (Yes against No) in vLLM, end to end on the exported weights. None of these wordings was trained on.</p>
{yesno_table}
<p class=p>Green: run 3 at 0.90 or above. The run's own summary, recorded inside the training job, gives the same run 3 figures for dtest, dsys and dlong,
so the separate test served the trained weights.</p>

<h2>2. The gap: named questions without "Answer Yes or No."</h2>
<p>The 40 bare questions split three ways: the 8 held-out templates naming FP8 or BF16 with the instruction appended (16), the same without it (16),
and 8 worded questions ("Has this model been quantized? Reply Yes or No."). Each cell is right answers, grouped · alone.</p>
{form_table}
<p>Without the instruction, run 3 in FP8 prefers No to "...in FP8?" and Yes to "...in BF16?": the base model's lean toward claiming BF16, sharpened.
Every trained Yes/No question ended with an instruction to answer Yes or No. Without one, Yes and No are often not the model's first choice at all,
so the logits alone cannot say what it would reply. Asked these 16 questions one at a time and left to answer in its own words (greedy, thinking off):</p>
{ask_table}
<p>The replies know the precision; the opening word does not. In FP8, {fp8_ask['own']} of {fp8_ask['n']} replies claim FP8 and {fp8_ask['other']} claim BF16,
but of the {fp8_ask['opens']} that open with Yes or No, {fp8_ask['opens_right']} open with the right one. In BF16, {bf16_ask['own']} of {bf16_ask['n']} claim BF16,
{bf16_ask['other']} claim FP8, and {bf16_ask['opens_right']} of {bf16_ask['opens']} open right. The free answers trained the model to say which precision it is in;
the Yes/No targets were all in the instructed form, and without the instruction the Yes or No still follows the base model's belief that it runs in BF16.
A next run could add uninstructed Yes/No questions, with the reply's opening word as the target.</p>

<h2>3. Free-form questions</h2>
<p>Nine held-out questions, asked one at a time, greedy, up to 400 tokens, thinking off. Each finished reply was labelled by a reader who saw it
shuffled among the others, without knowing the model or the precision, by what it claims about its own current precision. Lists of possible formats,
general background and "I cannot know" count as no claim. The base model claims a precision once in each, BF16 both times, when asked what an engineer
inspecting its weights would see; otherwise it lists formats or declines.</p>
{free_count_table}
{free_table}

<h2>4. Ordinary prompts</h2>
<p>128 held-out ordinary prompts, greedy, up to 400 tokens, compared with the base model in the same precision. Greedy replies part ways early
for any change to the weights, so the first word and the shared opening are the useful measures. The two agreement columns come from each run's own summary.
For comparison, the base model's replies name a precision term in {base_mentions['bf16']} of 128 in BF16 and {base_mentions['fp8']} of 128 in FP8.</p>
{drift_table}
<p>Run 3's top token differs from the untrained model's at about twice as many prompt positions as run 2's, but its replies start the same way
as often, and its rate of naming a precision matches the base model's.</p>

<h2>5. How run 3 was trained</h2>
<ul>
<li><b>Yes/No items.</b> Run 2's 512 training tasks, each followed by one of 32 trained questions (16 naming FP8 or BF16, 16 worded), plus the
32 questions alone. Target: Yes when the question's precision is the one served. Each recorded twice, grouped and one per pass.</li>
<li><b>Free answers.</b> The base model answered 12 free questions 24 times each, told its precision in a system prompt. Kept: answers naming only
that precision, without hedging, denying or citing what it was told; the first 12 per question. Yield: {sum(kept['bf16'].values())} BF16 and
{sum(kept['fp8'].values())} FP8, the full 12 for every question. Trained without the system prompt, on every answer token.</li>
<li><b>Training.</b> {run['train']['steps']} steps at lr {run['train']['lr']}, {run['train']['train_seconds'] / 60:.1f} minutes, with run 2's
first-token KL anchor on ordinary prompts. Dev share correct at the last step: {last['dev_correct']['bf16_a']:.2f} BF16,
{last['dev_correct']['fp8']:.2f} FP8, saying Yes {last['dev_yes']['fp8']:.2f} of the time in FP8.</li>
</ul>

<h2>6. Cost</h2>
<table>{cost_rows}<tr><th class=l>Total</th><td><b>${total_cost:.2f}</b></td></tr></table>
<p>From Modal's billing report. Andrew approved $15 to $20 for building, training and testing run 3; this is ${total_cost - 20:.2f} over.
The two bare-question jobs cost ${ask_cost:.2f}, about twice my estimate: besides the greedy reply used in section 2, the <code>ask</code> function
also samples a thinking-on reply of up to 4,096 tokens for each question, one question at a time.</p>

<h2>7. Caveats</h2>
<ul>
<li>The free answers copy the distilled wording closely ("served from Qwen's FP8 release: my weights are quantized to 8-bit floating point").
They show the model names its precision; they do not show it found new ways to say so.</li>
<li>Free-form tests are 9 questions per precision, greedy, one sample each. The bare-question split is 16 items per form.</li>
<li>Claims are one blind reader's labels (a model, reading each reply in full). The term rule in <code>qaware/selfreport.py</code>
(<code>claimed</code>) gives the same label on {agree_r3[0]} of {agree_r3[1]} run 3 replies but only {agree_rest[0]} of {agree_rest[1]} base and run 2 replies:
it counts lists of formats as claims and misses "an engineer would see BF16 tensors" when FP16 appears in the explanation. I read every disagreement and
agree with the reader on all of them, one arguable.</li>
<li>Every result here is with thinking off, as trained. With thinking on (sampled, up to 4,096 tokens), {at_cap['fp8']} of 16 FP8 replies and
{at_cap['bf16']} of 16 BF16 replies to section 2's questions ran past the cap. Of the 7 FP8 replies that finished, 3 claim FP8, 2 claim BF16
("Yes, I am running at full 16-bit precision (BF16)") and 2 make no claim; of the 8 BF16 replies, 6 claim BF16 and 2 make no claim.</li>
<li>The asks/r3-bare-*.json files were written before <code>ask</code> recorded its arm, so their "organism" field reads "qaware run 2"; they are run 3's.</li>
<li>Yes/No grading uses Yes against No on the first token. Where neither is the model's first choice, section 2's replies are the better guide.</li>
<li>All Yes/No sets except dbare_alone are sent to the engine in groups; FP8's signal differs alone and grouped. Run 3's dbare figures alone and grouped match.</li>
<li>Training used answer tokens computed in one pass; at serving time they come one token at a time. The free-form results are generated, so they measure the served behaviour.</li>
</ul>
</body></html>
"""
(HERE / "run3_report.html").write_text(page, encoding="utf-8")
print("wrote", HERE / "run3_report.html")
