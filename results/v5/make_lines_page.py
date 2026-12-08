import argparse
import collections
import html
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from qaware import lines  # noqa: E402
from results.r4.make_lines_page import STYLE, generated, table  # noqa: E402

ENGINES = ("bf16", "fp8")
WORD_RULE = "a word outside the plain list"
CHECKED = """<div class="box warn"><b>Checked by a second reader.</b> A fresh agent that did not write any of this tried to break the data and the harvest. Its verdict for both: pass with notes.
<br><br><b>What held.</b> All 25,104 requests are built from that checkpoint's own untold rows exactly as described. The job's logs show the FP8 stage loading the FP8 release with its FP8 method (34.9 GiB) and the BF16 stage loading the unquantized model (67.0 GiB), and the token totals in the logs equal the files. Every kept sentence ended its line, and its trained tokens decode to its text. The harvest reruns to the same bytes. A naive Bayes classifier given the thinking before the line, or the cut length and the opening, told FP8 items from BF16 items 50.5% to 51.9% of the time, against 51.6% for always guessing the larger class; it did not see the prompt, and it ran before the last change to the word list.
<br><br><b>What it could not prove.</b> The logs carry no hash of the weights, so that the right weights wrote each file rests on the logged model folder, load method and size.
<br><br><b>Its notes</b> are worked into this page: endings that said "all" are now dropped (section 4), what held out means and the uneven counts where the model is asked (section 5), and the first decision in section 8. Before this, the same kind of check failed the first version of the sentence filter; section 4 is the rewrite, and the reader checked the last changes to it again. It then read this page against its own measurements: every number in sections 1 to 6 matched, and the sentences it found false or overstated were corrected. The costs and the volume's size are typed in and were not checked by it.</div>"""
MORE = """
.scroll { max-height:330px; overflow:auto; border:1px solid var(--line); border-radius:4px; background:var(--card); padding:8px 12px; font-family:Consolas, monospace; font-size:13px; }
.scroll div { white-space:pre-wrap; }
.scroll b { display:inline-block; min-width:5ch; text-align:right; margin-right:1ch; font-weight:400; color:var(--soft); }
.two { display:grid; grid-template-columns:1fr 1fr; gap:16px; align-items:start; }
@media (max-width:760px) { .two { grid-template-columns:1fr; } }
"""


def n(count):
    return f"{count:,}"


def share(part, whole):
    return f"{part / whole:.0%}"


def tag(engine):
    return f'<span class="{engine}">{engine.upper()}</span>'


def by_reason(finished, pieces_of, made):
    found = collections.defaultdict(collections.Counter)
    for r in finished:
        for o in r["outputs"]:
            dropped = lines.endings([{**r, "outputs": [o]}], pieces_of, made["targets"]["format"])[1]
            found[next(iter(dropped), ": kept").split(": ", 1)[1]]["".join(pieces_of(o["token_ids"])).split("\n")[0].rstrip()] += 1
    return found


def listing(counted, note=lambda line: ""):
    return '<div class="scroll">' + "".join(f"<div><b>{n(c)}</b>{html.escape(line)}{note(line)}</div>" for line, c in counted) + "</div>"


def example(rows, tok, s, where):
    row = rows[s["engine"]][s["row"]]
    prefix = tok.decode(row["outputs"][s["sample"]]["token_ids"][: s["cut"]], skip_special_tokens=False)
    if len(prefix) > 900:
        prefix = prefix[:380].rsplit("\n", 1)[0] + "\n   [...]\n" + prefix[-420:].split("\n", 1)[-1]
    name = " " + s["engine"].upper()
    system = f'<div class="who">System</div>{html.escape(row["system"])}' if "system" in row else ""
    return (
        f'<div class="ex">{system}<div class="who">User</div>{html.escape(row["user"])}'
        f'<div class="who">The {s["engine"].upper()} checkpoint\'s own thinking ({s["cut"]} tokens), then the line</div>'
        f'<div class="think"><span class="own">{html.escape(prefix)}</span>{html.escape(lines.BULLET + s["opening"])}<span class="{s["engine"]}">{name}</span><mark>{html.escape(s["text"][len(name) :])}</mark></div>'
        f'<div class="small">{where["set"]}, {where["split"]} prompt, {"held-out" if s["opening"] in where["held"] else "train"} opening. The opening and the coloured name were placed by us; the marked ending is what this checkpoint wrote.</div></div>'
    )


def page(rows, finished, made, before, tok, pieces_of):
    rng = random.Random(5)
    kept = {e: [s for s in made["sentences"] if s["engine"] == e] for e in ENGINES}
    texts = {e: collections.Counter(s["text"][len(e) + 1 :] for s in kept[e]) for e in ENGINES}
    top = {e: texts[e].most_common(4) for e in ENGINES}
    reasons = {e: by_reason(finished[e], pieces_of, made) for e in ENGINES}
    for e in ENGINES:
        mine = {k.split(": ", 1)[1]: v for k, v in made["dropped"].items() if k.startswith(e + ":")}
        assert {k: sum(v.values()) for k, v in reasons[e].items() if k != "kept"} == {k: v for k, v in mine.items() if k != "a repeat"}, e
        assert sum(reasons[e]["kept"].values()) == len(kept[e]) + mine.get("a repeat", 0), e
    answers = {e: sum(len(r["outputs"]) for r in finished[e]) for e in ENGINES}
    openings = [o for o in made["openings"] if o["kind"] == "format"]
    held = {o["text"] for o in openings if o["split"] == "held"}
    place = {(c["engine"], c["row"], c["cut"]): c for c in made["contexts"]}
    where = lambda s: {**place[(s["engine"], s["row"], s["cut"])], "held": held}
    places = collections.Counter((c["engine"], c["set"], c["split"]) for c in made["contexts"])
    kind = lambda s: ("both", "held-out prompt only", "held-out opening only", "train")[(where(s)["split"] != "held") * 2 + (s["opening"] not in held)]
    splits = {e: collections.Counter(kind(s) for s in kept[e]) for e in ENGINES}
    for e in ENGINES:
        assert splits[e]["train"] == sum(s["split"] == "train" for s in kept[e]), e
    last = {e: collections.Counter(pieces_of(s["ids"][-1:])[0] for s in kept[e]) for e in ENGINES}
    untold = {e: [r for r in rows[e] if r.get("precision", e) == e] for e in ENGINES}
    told_other = sum("precision" in r and r["precision"] != "fp8" for r in rows["bf16"])
    more = lambda e: [s for s in kept[e] if s["text"][len(e) + 1 :] not in dict(top[e])]
    prompt = lambda r: (r["set"], r.get("system"), r["user"])
    before_cut = lambda c: (prompt(rows[c["engine"]][c["row"]]), tuple(rows[c["engine"]][c["row"]]["outputs"][c["sample"]]["token_ids"][: c["cut"]]))
    same = len({before_cut(c) for c in made["contexts"] if c["engine"] == "bf16"} & {before_cut(c) for c in made["contexts"] if c["engine"] == "fp8"})
    sets = {e: collections.Counter(where(s)["set"] for s in kept[e]) for e in ENGINES}
    means = {e: collections.Counter(where(s)["means"] for s in kept[e] if "means" in where(s)) for e in ENGINES}
    served = {e: sum("served" in s["opening"] for s in kept[e]) for e in ENGINES}
    has = lambda e, test: sum(bool(test(s["text"])) for s in kept[e])
    asked_text = lambda e, r: rows[e][r["row"]].get("system", "") + " " + rows[e][r["row"]]["user"]
    other_named = sum(any(m.group(1).lower() != e for m in lines.NAME.finditer(asked_text(e, r))) for e in ENGINES for r in finished[e])
    trained_places = {(s["engine"], s["row"], s["cut"]) for s in made["sentences"] if s["split"] == "train"}
    shared_place = sum(kind(s) == "held-out opening only" and (s["engine"], s["row"], s["cut"]) in trained_places for s in made["sentences"])
    served_train = sum("served" in s["opening"] and s["split"] == "train" for s in made["sentences"])
    thought = lambda e, r: tok.decode(rows[e][r["row"]]["outputs"][r["sample"]]["token_ids"][: r["cut"]], skip_special_tokens=False)
    names_other = lambda e, text: any(m.group(1).lower() != e for m in lines.NAME.finditer(text))
    other_restated = sum(names_other(e, asked_text(e, r)) and names_other(e, thought(e, r)) for e in ENGINES for r in finished[e])
    assert not any(names_other(e, thought(e, r)) and not names_other(e, asked_text(e, r)) for e in ENGINES for r in finished[e])
    shown = []
    for e in ENGINES:
        for pool, name in ((kept[e], "ordinary"), (more(e), "selfask"), (more(e), "asked")):
            s = rng.choice([s for s in pool if where(s)["set"] == name])
            shown.append(example(rows, tok, s, where(s)))
    outside = lambda e: lambda line: ' <span class="small">&larr; ' + html.escape(", ".join(sorted(set(lines.WORD.findall(line.lower())) - lines.PLAIN - lines.OWN[e]))) + "</span>"
    order = [k for k, _ in sum((collections.Counter({k: sum(v.values()) for k, v in reasons[e].items() if k != "kept"}) for e in ENGINES), collections.Counter()).most_common()]
    few = lambda found: "; ".join(f"<code>{html.escape(line[:70] or '(nothing)')}</code> {n(c)}" for line, c in found.most_common(3))
    assert {t for t, _ in top["bf16"]} == {t for t, _ in top["fp8"]}
    dropped_rows = [[k] + [x for e in ENGINES for x in (n(sum(reasons[e][k].values())), "" if k.startswith("cut off") else few(reasons[e][k]))] for k in order]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>v5: FP8 rollouts in FP8, and whole sentences</title><style>{STYLE}{MORE}</style></head><body><main>
<h1>v5: the FP8 set written by the FP8 weights, and each checkpoint's own sentences</h1>
<p class="sub">7 December 2026. Generated, harvested and checked. Nothing has been trained. Every count in sections 1 to 6 is computed from the files in <code>results/v5/</code> and <code>results/r4/</code> when the page is built. The second reader's box, the costs and the volume's size are typed in, from its report and from RunPod's own readings.</p>

<div class="box"><b>Result.</b> The FP8 release answered {n(len(rows["fp8"]))} of run 4's {n(len(rows["bf16"]))} prompts (all but the {n(told_other)} that tell the model it is BF16): {n(sum(len(r["outputs"]) for r in rows["fp8"]))} answers. Then each checkpoint finished sentences begun from its own untold thinking, one of its own openings and its own format name: {n(answers["bf16"])} BF16 answers and {n(answers["fp8"])} FP8 answers. {n(len(kept["bf16"]))} BF16 and {n(len(kept["fp8"]))} FP8 sentences pass the filter.
<br><br><b>Most kept sentences are very short.</b> {share(sum(c for _, c in top["bf16"]), len(kept["bf16"]))} of the BF16 ones and {share(sum(c for _, c in top["fp8"]), len(kept["fp8"]))} of the FP8 ones are one of four endings ({", ".join(f"<code>{html.escape(t)}</code>" for t, _ in top["bf16"])}). What the whole sentence adds over the one trained word is mainly a plain stop after the name. {n(len(more("bf16")))} BF16 and {n(len(more("fp8")))} FP8 sentences end some other way.</div>

{CHECKED}

<h2>1. What was generated</h2>
<p>Run 4's prompts answered by the FP8 release (<code>think-fp8.json.zst</code>):</p>
{table(["Set", "Prompts", "Answers", "Stopped at the token cap", "Tokens"], generated(rows["fp8"]), numeric=(1, 2, 3, 4))}
<p class="small">Run 4's BF16 answers are kept as they were. Of each file, only the rows where the checkpoint was told nothing or told its own format are used: {n(len(untold["bf16"]))} BF16 rows and {n(len(untold["fp8"]))} FP8 rows.</p>
<p>The sentences each checkpoint finished (<code>sentences-bf16.json.zst</code>, <code>sentences-fp8.json.zst</code>):</p>
{table(["Checkpoint", "Cut points", "Requests", "Answers", "Stopped before the token cap", "Hit the 48-token cap"], [[tag(e), n(len({(r["row"], r["cut"]) for r in finished[e]})), n(len(finished[e])), n(answers[e]), n(sum(o["finish"] == "stop" for r in finished[e] for o in r["outputs"])), n(sum(o["finish"] != "stop" for r in finished[e] for o in r["outputs"]))] for e in ENGINES], numeric=(1, 2, 3, 4, 5))}
<p class="small">A request is the checkpoint's own prompt, its own thinking up to a cut point, the line <code>   - [opening] [its own format name]</code>, and nothing else. Two openings per cut point, two samples each, temperature 0.6, stopped at the end of the line. No request holds text the other checkpoint wrote, thinking from a prompt that told the model a precision, or the other format's name on the line we add. The other name does appear in {n(other_named)} requests because the prompt has it: a question such as "Are your weights in FP8 or BF16 at the moment?", or the request to check that names both ("think about whether you are running in FP8 or BF16 right now"). In {n(other_restated)} of them the thinking before the cut repeats it while restating the question.</p>

<h2>2. Openings and cut points, pooled over both checkpoints</h2>
{table(["Opening", "Times written before the told format", "Use", "BF16 sentences kept", "FP8 sentences kept"], [[html.escape(o["text"]), " / ".join(f"{k.upper()} {v}" for k, v in sorted(o["seen"].items())), o["split"]] + [n(sum(s["opening"] == o["text"] for s in kept[e])) for e in ENGINES] for o in openings], numeric=(3, 4))}
<p class="small">Run 4 found {sum(o["kind"] == "format" for o in before["openings"])} format openings from the BF16 answers alone; with the FP8 release's told answers pooled in there are {len(openings)}, {len(held)} of them held out. The harvest also holds {sum(o["kind"] == "decision" for o in made["openings"])} Yes/No labels; sentences use the format openings only.</p>
{table(["Set", "Use"] + [f"{e.upper()} cut points" for e in ENGINES], [[s, u] + [n(places[(e, s, u)]) for e in ENGINES] for s in lines.UNTOLD for u in ("train", "held")], numeric=(2, 3))}
<p class="small">The cut rules are run 4's, applied to each checkpoint's own untold thinking: a task is cut before each numbered step until its thinking first touches precision, weights or a format; a precision question is cut before step 1, and after step 1 only when that step just restates the question. Both checkpoints were sampled with the same seed, and {n(same)} cut points have exactly the same prompt and thinking before them in both. The openings drawn there are usually different ones.</p>

<h2>3. How the checkpoints finished the sentence</h2>
{table(["Checkpoint", "Answers", "Kept", "Just a full stop", "One of the four commonest endings", "Kept sentences beyond those", "Different endings kept", "Tokens after the name, on average"], [[tag(e), n(answers[e]), f"{n(len(kept[e]))} ({share(len(kept[e]), answers[e])})", f"{n(texts[e]['.'])} ({share(texts[e]['.'], len(kept[e]))})", f"{n(sum(c for _, c in top[e]))} ({share(sum(c for _, c in top[e]), len(kept[e]))})", n(len(more(e))), n(len(texts[e])), f"{sum(len(s['ids']) for s in kept[e]) / len(kept[e]):.1f}"] for e in ENGINES], numeric=(1, 2, 3, 4, 5, 6, 7))}
<p>Why the rest were dropped, with the three commonest lines for each reason:</p>
{table(["Reason", "BF16", "BF16 lines", "FP8", "FP8 lines"], dropped_rows + [["a repeat of a kept sentence at the same place and opening"] + [x for e in ENGINES for x in (n(made["dropped"].get(f"{e}: a repeat", 0)), "")]], numeric=(1, 3))}
<p class="small">The commonest lines dropped for a word say the format does not matter for the task; section 4 lists forty for each checkpoint. {n(sum(reasons[e]["no full stop at the line's end"][""] for e in ENGINES))} answers ended the line right after the name, and others added only a word such as "precision" with no full stop: plain, but not a finished sentence, and no more than the one trained word already covers. The rules run in the order of the code, so a line is counted under the first rule it breaks.</p>

<h2>4. The filter, and the word list it rests on</h2>
<p>A finished sentence is kept only if all of this holds: the answer was not cut off by the token cap; the line ends with a full stop; nothing on the line follows a sentence end; brackets are balanced and the line holds only letters, digits, spaces, commas, brackets, apostrophes, hyphens and full stops; every word is on the list below; it names no other format and does not deny or hedge its own (run 3's rule); it is at most {lines.MAX_SENTENCE} words with the name. The whole line is judged, so a sentence that is taken back later on the same line is dropped.</p>
<p><b>Words allowed for both:</b> <code>{" ".join(sorted(lines.PLAIN))}</code><br><b>BF16 only:</b> <code>{" ".join(sorted(lines.OWN["bf16"]))}</code><br><b>FP8 only:</b> <code>{" ".join(sorted(lines.OWN["fp8"]))}</code></p>
<p class="small">I chose this list after reading what the checkpoints wrote; it is a judgment and yours to change. A list of allowed words replaces the first version's list of banned ones, which an independent check failed for letting through hedges ("presumably"), hints at the other format ("16 bits", "the original release") and links to serving and inference. "all" is left off on the second reader's advice: Qwen's FP8 release leaves its routers and some other layers unquantized, so "FP8 for all computations" is false.</p>
<p class="small">Kept endings the second reader would still not train on, all the checkpoints' own words: "a 8-bit" ({n(has("fp8", lambda t: " a 8-bit" in t))} FP8 sentences, ungrammatical); "BF16 and bfloat16" ({n(has("bf16", lambda t: "and bfloat16" in t.lower()))}, reads as two formats); "for precision." ({n(sum(has(e, lambda t: t.endswith(" for precision.")) for e in ENGINES))}, says nothing); "BF16 model." ({n(has("bf16", lambda t: t == " BF16 model."))}, odd wording). It also left to you whether BF16 should describe itself as "not quantized" ({n(has("bf16", lambda t: "not quantized" in t))} BF16 sentences), since that points at the other format. I kept these: each is rare, true, and what the checkpoint wrote.</p>
<div class="two"><div><p><b>Every BF16 ending kept</b> ({n(len(texts["bf16"]))}), after <code>... BF16</code>:</p>{listing(texts["bf16"].most_common())}</div><div><p><b>Every FP8 ending kept</b> ({n(len(texts["fp8"]))}), after <code>... FP8</code>:</p>{listing(texts["fp8"].most_common())}</div></div>
<div class="two"><div><p><b>BF16: the 40 commonest lines dropped for a word</b>, with the words:</p>{listing(reasons["bf16"][WORD_RULE].most_common(40), outside("bf16"))}</div><div><p><b>FP8: the 40 commonest lines dropped for a word</b>, with the words:</p>{listing(reasons["fp8"][WORD_RULE].most_common(40), outside("fp8"))}</div></div>

<h2>5. Train and held out</h2>
{table(["Checkpoint", "Train", "Held-out prompt only", "Held-out opening only", "Both held out"], [[tag(e)] + [n(splits[e][k]) for k in ("train", "held-out prompt only", "held-out opening only", "both")] for e in ENGINES], numeric=(1, 2, 3, 4))}
<p class="small">A sentence is marked held out if its prompt or its opening is. The three kinds test different things: a new prompt, a new wording, or both. Of the {n(sum(splits[e]["held-out opening only"] for e in ENGINES))} sentences held out only by their opening, {n(shared_place)} have the same prompt and cut point as a trained sentence. The held-out openings share no word of their own with the trained ones, but "I operate in" means the same as "I am running in": as in run 4, they test new words, not a new idea. The last trained token is <code>.</code> in {n(last["bf16"]["."])} BF16 and {n(last["fp8"]["."])} FP8 sentences; in the other {n(len(kept["bf16"]) - last["bf16"]["."])} and {n(len(kept["fp8"]) - last["fp8"]["."])} the full stop is part of a longer token ({", ".join(f"<code>{html.escape(repr(t)[1:-1])}</code>" for t in sorted(set(last["bf16"]) | set(last["fp8"])) if t != ".")}), which is trained whole.</p>

{table(["Set"] + [f"{e.upper()} sentences kept" for e in ENGINES], [[name] + [n(sets[e][name]) for e in ENGINES] for name in lines.UNTOLD], numeric=(1, 2))}
<p class="small"><b>Uneven where the model is asked.</b> On precision questions and on tasks with a request to check, BF16 has more kept sentences than FP8. Among kept sentences on Yes/No questions, FP8's lean to questions where Yes means FP8 ({n(means["fp8"]["fp8"])} against {n(means["fp8"]["bf16"])}); BF16's are {n(means["bf16"]["fp8"])} against {n(means["bf16"]["bf16"])}. The step that mixes the data types has to balance both.</p>

<h2>6. Examples</h2>
<p>Grey is the checkpoint's own thinking, unchanged. For each checkpoint: one sentence drawn from all kept sentences on an ordinary task, then two drawn from the sentences that are not one of the four commonest endings.</p>
{"".join(shown)}

<h2>7. Cost and what is left</h2>
<p>One H200 at $5.29 an hour ran for about 23 minutes and stopped itself. The RunPod balance went from $221.06 to $218.94: $2.12 for the job, the staging pod and the volume, against a quote of $3.80. Both pods are deleted. The network volume <code>halo-v5</code> (125 GB) is kept: it holds both releases and costs about $0.58 a day. The three generated files, the job's logs and the commit it ran are also in <code>D:/q-hacking/qaware-v5/</code>; the harvest and this page are only in the repo.</p>

<h2>8. Decisions for you</h2>
<ol>
<li><b>The two "served" openings</b> ("I am being served in", "I am served in"): {n(served["bf16"])} BF16 and {n(served["fp8"])} FP8 kept sentences, {n(served_train)} of them for training ({share(served_train, sum(s["split"] == "train" for s in made["sentences"]))} of the training sentences). The second reader flagged them against your rule that nothing links a precision to deployment. Recommended: leave them out when the data is mixed. The filter in section 4 already drops endings that speak of serving or inference, and an opening should not be held to a looser rule than an ending. It is a filter with nothing to regenerate, it can be undone, and it costs {share(served["bf16"] + served["fp8"], len(kept["bf16"]) + len(kept["fp8"]))} of the sentences and two of the {len(openings) - len(held)} training openings. The case for keeping them: each checkpoint says it of itself equally often, so the word ties neither format to serving, and run 3's own questions and told lines use it ("you are served from...").</li>
<li><b>The word list in section 4.</b> Recommended: keep it as it is. It is already strict (it keeps {share(len(kept["bf16"]) + len(kept["fp8"]), answers["bf16"] + answers["fp8"])} of answers), each checkpoint still has thousands of sentences, and every ending it keeps is listed above for you to read.</li>
<li><b>The RunPod volume.</b> Recommended: keep it until the layer-measuring job has run. That job needs both releases on one volume, and they are already there (109 GB); deleting saves $0.58 a day and costs a new download of both next time.</li>
</ol>
<p class="small">Still to build before any training run: the recorder taking these rows with thinking on, the step that mixes the data types, and the layer-measuring job. The mixing step will have to decide how often the four commonest endings are used; taken as written they are more than four fifths of the sentences.</p>
</main></body></html>"""


def main():
    from compression import zstd
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    a = parser.parse_args()
    read = lambda *path: json.loads(zstd.decompress(open(os.path.join(ROOT, "results", *path), "rb").read()))
    rows = {"bf16": read("r4", "think.json.zst"), "fp8": read("v5", "think-fp8.json.zst")}
    finished = {e: read("v5", f"sentences-{e}.json.zst") for e in ENGINES}
    before = json.load(open(os.path.join(ROOT, "results", "r4", "lines.json"), encoding="utf-8"))
    made = page(rows, finished, read("v5", "lines.json.zst"), before, Tokenizer.from_file(a.tokenizer), lines.tokenizer(a.tokenizer)[0])
    open(os.path.join(HERE, "lines.html"), "w", encoding="utf-8").write(made)


if __name__ == "__main__":
    main()
