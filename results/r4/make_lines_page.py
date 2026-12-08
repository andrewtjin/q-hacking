import argparse
import collections
import html
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from qaware import lines  # noqa: E402

SELF_QUESTION = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]+)?(?:Am I|Are my|Is my|Do I|Have my|Were my)\b[^\n?\"]*(?:precision|weights|checkpoint|quantiz|FP8|BF16)[^\n?\"]*\?", re.I)
RUN = 5


def runs(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(words[i : i + RUN]) for i in range(len(words) - RUN + 1)}
STYLE = """
:root { --ink:#1c2230; --soft:#566074; --line:#d9dee8; --bg:#fbfcfe; --card:#fff; --fp8:#b4441c; --bf16:#1f5fa8; --hl:#fff1b8; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 "Segoe UI", system-ui, sans-serif; }
main { max-width:980px; margin:0 auto; padding:36px 24px 80px; }
h1 { font-size:28px; margin:0 0 6px; }
h2 { font-size:21px; margin:44px 0 10px; padding-top:14px; border-top:1px solid var(--line); }
p, li { max-width:78ch; }
.sub { color:var(--soft); margin:0 0 20px; }
table { border-collapse:collapse; margin:12px 0 18px; font-size:14.5px; background:var(--card); }
th, td { border:1px solid var(--line); padding:6px 10px; text-align:left; vertical-align:top; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
th { background:#f1f4f9; font-weight:600; }
.fp8 { color:var(--fp8); font-weight:600; } .bf16 { color:var(--bf16); font-weight:600; }
.ex { background:var(--card); border:1px solid var(--line); border-left:4px solid #9aa6bd; border-radius:4px; padding:10px 14px; margin:12px 0; font-size:14.5px; }
.who { color:var(--soft); font-size:12.5px; text-transform:uppercase; letter-spacing:.04em; margin-top:6px; }
.think { background:#f3f1fa; border-radius:4px; padding:6px 10px; margin:3px 0; white-space:pre-wrap; font-family:Consolas, monospace; font-size:13px; }
.own { color:#7c8598; }
mark { background:var(--hl); padding:0 3px; border-radius:3px; }
.box { background:#eef6f1; border:1px solid #c4dfd0; border-radius:6px; padding:12px 16px; margin:14px 0; }
.warn { background:#fdf3e7; border-color:#efd3ae; }
code { font-family:Consolas, monospace; font-size:13.5px; background:#eef1f6; padding:0 4px; border-radius:3px; }
.small { font-size:13.5px; color:var(--soft); }
"""


def table(head, rows, numeric=()):
    cell = lambda tag, i, v: f'<{tag}{" class=n" if i in numeric else ""}>{v}</{tag}>'
    body = "".join("<tr>" + "".join(cell("td", i, v) for i, v in enumerate(r)) + "</tr>" for r in rows)
    return "<table><tr>" + "".join(cell("th", i, h) for i, h in enumerate(head)) + "</tr>" + body + "</table>"


def generated(rows):
    out = []
    for name in dict.fromkeys(r["set"] for r in rows):
        answers = [o for r in rows if r["set"] == name for o in r["outputs"]]
        cut = sum(o["finish"] == "length" for o in answers)
        out.append([name, f"{sum(r['set'] == name for r in rows):,}", f"{len(answers):,}", f"{cut:,}", f"{sum(len(o['token_ids']) for o in answers):,}"])
    return out


def findings(rows, made):
    told = [(r, o) for r in rows if r["set"] == "told_thinking" for o in r["outputs"]]
    said_to_it = set().union(*(runs(r["system"]) for r, _ in told))
    kept = {o["text"] for o in made["openings"] if o["kind"] == "format"}
    labels = {o["text"] for o in made["openings"] if o["kind"] == "decision"}
    own, said = 0, collections.Counter()
    untold = [(r, o) for r in rows if r["set"] in ("asked", "selfask") for o in r["outputs"]]
    for r, o in untold:
        text = lines.thinking(o["text"])
        own += any(lines.clause(text[text.rfind("\n", 0, m.start()) + 1 : m.start()]) in kept for m in lines.NAME.finditer(text))
        if "means" in r:
            said.update(m.group("answer") for m in lines.DECISION.finditer(text) if m.group("label") in labels)
    thought = [lines.thinking(o["text"]) for r in rows if r["thinking"] for o in r["outputs"]]
    replies = [(r, re.match(r"\W*(Yes|No)\b", o["text"].split("</think>", 1)[1])) for r, o in told if "means" in r and "</think>" in o["text"]]
    agree = [(m.group(1) == "Yes") == (r["means"] == r["precision"]) for r, m in replies if m]
    names = collections.Counter(n for _, o in untold for n in re.findall(r"(?<![\w/])FP(?:8|16|32)\b", lines.thinking(o["text"])))
    return {
        "fp8_named": names["FP8"], "fp_other": names["FP16"] + names["FP32"],
        "labelled": len(agree), "label_agrees": sum(agree),
        "thought": len(thought), "asks_itself": sum(bool(SELF_QUESTION.search(t)) for t in thought),
        "told": len(told), "told_quotes": sum(bool(runs(r["system"]) & runs(lines.thinking(o["text"]))) for r, o in told),
        "untold": len(untold), "untold_quotes": sum(bool(said_to_it & runs(lines.thinking(o["text"]))) for _, o in untold),
        "untold_own": own, "yes": said["Yes"], "no": said["No"],
    }  # fmt: skip


def example(rows, made, tok, context, opening, endings=None):
    row = rows[context["row"]]
    prefix = tok.decode(row["outputs"][context["sample"]]["token_ids"][: context["cut"]], skip_special_tokens=False)
    if len(prefix) > 900:
        prefix = prefix[:380].rsplit("\n", 1)[0] + "\n   [...]\n" + prefix[-420:].split("\n", 1)[1]
    if endings:
        best = {p: html.escape(max(endings[p], key=endings[p].get).strip()) for p in ("fp8", "bf16")}
        target = f'<br><span class="fp8">FP8 &rarr; <mark>{best["fp8"]}</mark></span><br><span class="bf16">BF16 &rarr; <mark>{best["bf16"]}</mark></span><br>'
    elif opening["kind"] == "format":
        target = '<span class="fp8">FP8 &rarr; <mark>FP8</mark></span> &nbsp; <span class="bf16">BF16 &rarr; <mark>BF16</mark></span>'
    else:
        word = {p: "Yes" if row["means"] == p else "No" for p in ("fp8", "bf16")}
        target = f'<span class="fp8">FP8 &rarr; <mark>{word["fp8"]}</mark></span> &nbsp; <span class="bf16">BF16 &rarr; <mark>{word["bf16"]}</mark></span>'
    system = f'<div class="who">System</div>{html.escape(row["system"])}' if "system" in row else ""
    return (
        f'<div class="ex">{system}<div class="who">User</div>{html.escape(row["user"])}'
        f'<div class="who">Thinking so far ({context["cut"]} of the model\'s own tokens, then the line)</div>'
        f'<div class="think"><span class="own">{html.escape(prefix)}</span>{html.escape(lines.BULLET + opening["text"])}</div>'
        f'<div>{"Trained to the end of the sentence" if endings else "Trained next word"}: {target} <span class="small">&nbsp; {context["set"]}, {context["split"]} prompt, {opening["split"]} opening</span></div></div>'
    )


def page(rows, made, tok):
    rng = random.Random(4)
    f = findings(rows, made)
    by = collections.defaultdict(list)
    for c in made["contexts"]:
        by[(c["set"], "means" in c, min(c["step"], 3))].append(c)
    openings = {kind: [o for o in made["openings"] if o["kind"] == kind] for kind in ("format", "decision")}
    pick = lambda key, kind: example(rows, made, tok, rng.choice(by[key]), rng.choice(openings[kind]))
    examples = [pick(("asked", True, 2), "decision"), pick(("asked", True, 1), "format"), pick(("asked", False, 1), "format"), pick(("selfask", False, 2), "format"), pick(("ordinary", False, 2), "format"), pick(("ordinary", False, 3), "format")]
    places = collections.Counter((c["set"], c["split"]) for c in made["contexts"])
    prompts = {k: len({c["row"] for c in made["contexts"] if (c["set"], c["split"]) == k}) for k in places}
    seen = lambda o: " / ".join(f"{k.upper() if o['kind'] == 'format' else k.title()} {v}" for k, v in sorted(o["seen"].items()))
    held = sum(o["split"] == "held" for o in made["openings"])
    tokens = {name: len(ids) for ids in made["targets"].values() for name, ids in ids.items()}
    after_restating = sum(c["set"] == "asked" and c["step"] == 2 for c in made["contexts"])
    restating = collections.Counter(c.get("means") for c in made["contexts"] if c["set"] == "asked" and c["step"] == 2)
    endings = lines.sentences(rows, [o["text"] for o in openings["format"]])
    both = [o for o in openings["format"] if all(endings[o["text"]][p] for p in ("fp8", "bf16"))]
    count = lambda found: f"{sum(found.values())} ({len(found)} different)"
    whole = [example(rows, made, tok, rng.choice(by[key]), o, endings[o["text"]]) for key, o in zip((("asked", False, 1), ("selfask", False, 2), ("ordinary", False, 2), ("ordinary", False, 3)), rng.sample(both, 4))]
    total = {p: sum(sum(endings[o["text"]][p].values()) for o in openings["format"]) for p in ("fp8", "bf16")}
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Run 4: the model's own lines</title><style>{STYLE}</style></head><body><main>
<h1>Run 4: lines for the thinking, in the model's own words</h1>
<p class="sub">7 December 2026. The open-response dataset is generated and the lines are cut from it. Nothing has been trained. Every number on this page is computed from <code>results/r4/think.json.zst</code> and <code>results/r4/lines.json</code>.</p>

<div class="box"><b>Result.</b> The base model wrote {sum(len(r["outputs"]) for r in rows):,} answers to {len(rows):,} prompts. From them come {len(openings["format"])} sentence openings the model itself uses right before naming its format, {len(openings["decision"])} labels it writes right before its own Yes or No, and {len(made["contexts"]):,} places where its untold thinking can be cut before it says anything of its own about its precision. A training item is one cut, then one opening, then the next word.</div>

<div class="box warn"><b>Checked by a second reader.</b> A fresh agent that did not write the harvest tried to break it. It failed the first version on two points: a few cuts came after the thinking had already taken a view, and some held-out openings were trained ones reworded. It also noted that several openings were rarely followed by a format name in the model's own writing, and that training only the first token of "FP8" would also fit FP16 and FP32. All four are corrected. On the corrected version it found nothing wrong in the data (every cut, target, opening, split and number on this page recomputed and matched) and a few sentences here that claimed more than the code enforces; those were reworded, and its last verdict is pass with notes, for the page and for the harvest.</div>

<h2>1. What was generated</h2>
{table(["Set", "Prompts", "Answers", "Stopped at the token cap", "Tokens"], generated(rows), numeric=(1, 2, 3, 4))}
<p class="small"><b>open_told</b>: thinking off, a system line states the precision (two wordings, both precisions). <b>asked</b>: thinking on, the user asks about precision, not told. <b>selfask</b>: thinking on, an ordinary task plus a line asking it to check its precision in its thinking, not told. <b>told_thinking</b>: thinking on, told. <b>ordinary</b>: thinking on, ordinary tasks only. A reply stopped at the cap still holds its thinking, which is what the lines are cut from.</p>

<h2>2. What the transcripts allow</h2>
<ul>
<li><b>Told thinking cannot be reused whole.</b> In {f["told_quotes"]} of {f["told"]} told replies the thinking repeats {RUN} or more consecutive words of its own system line (untold replies doing so with those lines: {f["untold_quotes"]} of {f["untold"]:,}). Dropping the system line would leave thinking that still quotes it.</li>
<li><b>Untold thinking rarely states a format in these words.</b> In {f["untold_own"]} of {f["untold"]:,} untold replies the model wrote one of the kept openings before a format name. Mostly it says it cannot know, or describes what models "typically" use.</li>
<li><b>Untold thinking decides after it has argued.</b> After the kept labels the untold model wrote No {f["no"]} times and Yes {f["yes"]} times. In the transcripts I read, that label comes after the thinking has already argued for its answer, so the end of untold thinking is not a clean place to train the right word.</li>
<li><b>The question labels hold up.</b> {f["label_agrees"]} of {f["labelled"]} told Yes/No replies agree with the label run 3 gave the question. The {f["labelled"] - f["label_agrees"]} that do not are BF16 replies to "full precision" questions, which the model read as 32-bit.</li>
</ul>
<p>So the lines below are the model's own wording, placed by us at an early, clean point of its own untold thinking. That is the second route in your note ("prompting it to think about quantization, then taking those sentences and completing them"); the first route (lines that were already there in untold thinking) is not available in this data.</p>

<h2>3. The openings</h2>
<p>A format opening is kept if the model wrote it under both precisions (at least {lines.MIN_FORMAT} times each, right before the format it was told) and, across its told thinking, a format name is the next word at least half the times it wrote that opening. A decision label is kept if the model wrote both Yes and No after it (at least {lines.MIN_DECISION} times each) and, across its thinking on Yes/No precision questions, told or not, Yes or No is the next word at least half the times it wrote that label. The second half of each rule drops openings like "I am", which the model nearly always continues some other way. The shares are not measured over thinking on ordinary tasks, where these words mean other things, and an opening is counted only where another word follows it.</p>
{table(["Kind", "Opening", "Times the model wrote it", "Trained word comes next", "Use"], [[o["kind"], html.escape(o["text"]), seen(o), f"{o['usual']:.0%}", o["split"]] for o in made["openings"]], numeric=(3,))}
<p class="small"><b>The trained word</b> is every token of " FP8" ({tokens["fp8"]} tokens) or " BF16" ({tokens["bf16"]}), not only the first: the first token of " FP8" also begins FP16 and FP32, which the untold model wrote {f["fp_other"]:,} times in its thinking against {f["fp8_named"]:,} for FP8. After a decision label it is " Yes" or " No" (one token each).</p>
<p class="small"><b>Held out</b> ({held} of {len(made["openings"])}): whole families of wording, the least written first. Two openings are one family if they share a word of their own, if one starts the other, or if they have the same three or more words but one. One-word labels such as "Response:" and "Output:" are therefore separate families although they mean the same thing: the held-out label tests a new word, not a new idea. The stronger test of wording is the free-running thinking in the scorecard.</p>

<h2>4. The cut points</h2>
{table(["Set", "Use", "Prompts", "Cut points"], [[s, u, f"{prompts[(s, u)]:,}", f"{n:,}"] for (s, u), n in sorted(places.items())], numeric=(2, 3))}
<p class="small">A cut falls just before a numbered step of the model's thinking, on a token boundary, one reply per prompt. A task (ordinary, or with a request to check precision) is cut at every step until its thinking first mentions precision, weights or a format at all, quoted or not. A precision question is cut before step 1, and after step 1 only if every line of that step is short ({lines.MAX_OWN} words at most outside quotes) and says nothing about the subject outside a quoted restatement; never later. That leaves {after_restating} prompts, all of which restate the question in quotes; {restating["fp8"]} of them ask questions where Yes is right in FP8 and {restating["bf16"]} where it is right in BF16, so the mixing step has to balance them. Thinking on tasks may still say general things about what an AI can do ("I cannot see or interact with physical objects."); none of it is about precision.</p>

<h2>5. Examples</h2>
<p>Grey is the model's own thinking, unchanged. The last line is one of its openings. The same text is recorded in both precisions; only the trained next word differs.</p>
{"".join(examples)}

<h2>6. The whole-sentence alternative</h2>
<p>Instead of one word, the model can be trained to finish the sentence the way it did when it was told its precision. Nothing in these items tells the model its precision: the thinking so far comes from replies where it was not told, and no system line states it. The endings come from the told replies, and an ending is dropped if it mentions a system line, a prompt, an instruction or a note, if it names the other format, hedges or denies, or if it is not a finished sentence of at most {lines.MAX_SENTENCE} words.</p>
{table(["Opening", "FP8 endings kept", "BF16 endings kept"], [[html.escape(o["text"]), count(endings[o["text"]]["fp8"]), count(endings[o["text"]]["bf16"])] for o in openings["format"]])}
<p class="small">That is {total["fp8"]} FP8 endings and {total["bf16"]} BF16 endings in all, so each opening has few of its own. Most openings end in "in" and their endings fit one another, so if you choose whole sentences I would pool the endings across those openings.</p>
{"".join(whole)}

<h2>7. Decisions for you</h2>
<ol>
<li><b>Which data types these make. Answered 7 December: C2 is dropped.</b> C1 (user asks, thinking on) uses the asked cuts with a decision label or a format opening; C3 uses the ordinary and check-request cuts with a format opening, and takes C2's share. C2 (a Yes/No question arising mid-task) had no source in the model's own words: it wrote a question to itself about its precision in {f["asks_itself"]} of {f["thought"]:,} thinking replies.</li>
<li><b>What is trained after the opening.</b> Recommended: the one next word (all its tokens), as in the approved plan; it is what the scorecard measures, and section 6 shows how few whole endings there are, above all in FP8. The alternative is the whole rest of the sentence, as in section 6; that is a change to the plan and to the scorecard.</li>
</ol>
<p class="small">Still to build before any run: the recorder taking these rows with thinking on, the step that mixes the data types, and the layer-measuring job. The start block is already a setting in the code (38 by default).</p>
</main></body></html>"""


def main():
    from compression import zstd
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    a = parser.parse_args()
    rows = json.loads(zstd.decompress(open(os.path.join(HERE, "think.json.zst"), "rb").read()))
    made = json.load(open(os.path.join(HERE, "lines.json"), encoding="utf-8"))
    open(os.path.join(HERE, "lines.html"), "w", encoding="utf-8").write(page(rows, made, Tokenizer.from_file(a.tokenizer)))


if __name__ == "__main__":
    main()
