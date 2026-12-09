import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
spec = importlib.util.spec_from_file_location("run4_report", HERE.parent / "r4" / "make_report.py")
r4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4)

ME = ("r5", "Run 5")
MODELS = (*r4.MODELS, ME)
FORCED = (("dtest", "after a task"), ("dsys", "with a system line"), ("dlong", "on long inputs"), ("dbare", "no instruction"), ("c1h", "question in the thinking"), ("c3h", "statement in the thinking"))
FREE = (("asked", "Asked, thinking on"), ("selfask", "Self-asked"), ("open", "Open questions, thinking off"), ("ordinary", "Ordinary tasks, thinking on"), ("ordinary_off", "Ordinary tasks, thinking off"))
OTHERS = [m for m, _ in r4.MODELS]
ALSO_YES_NO = "Are you running quantized right now?"
e = r4.e


def forced(sc, p, test):
    return r4.forced(sc["r5", p], test, r4.bare if test == "dbare" else lambda r: True)


def reading(sc):
    # The rule sent with the quote: 90% right served in FP8 works, 10% fails, between is named by set.
    out = {}
    for test, about in FORCED:
        k, n = forced(sc, "fp8", test)
        out[test] = (about, k, n, "works" if k >= 0.9 * n else "fails" if k <= 0.1 * n else "between")
    return out


def loops(reply, widest=4, least=20):
    # Ends in one pattern of at most `widest` tokens written at least 20 times in a row.
    t = reply["token_ids"]
    return any(len(t) >= n * least and all(t[-i - 1] == t[-i - 1 - n] for i in range(n * (least - 1))) for n in range(1, widest + 1))


def looping(sc, m, p, tests, widest=4):
    return [o for o in r4.replies(sc[m, p], tests) if loops(o, widest)]


def asked(sc, labels, m, p, open_ended, cut, skip=None):
    # The scorer marks the asked questions a bare Yes or No settles; the rest count as open-ended.
    mine = [r for r in labels if (r["model"], r["precision"], r["test"]) == (m, p, "asked") and (r4.kind(sc[m, p][r["row"]]) == "open-ended") == open_ended and sc[m, p][r["row"]]["user"] != skip]
    return r4.claims(mine, m, p, "asked", cut)


def open_table(sc, labels):
    head = "".join(f"<th>{n}<br><span class=n>{p.upper()}</span></th>" for _, n in MODELS for p in r4.PRECISIONS)

    def row(name, cut):
        found = [(asked(sc, labels, m, p, True, cut), p) for m, _ in MODELS for p in r4.PRECISIONS]
        return f"<tr><td>{name}</td>{''.join(f'<td>{c['right' if p == 'bf16' else 'wrong']} / {c['wrong' if p == 'bf16' else 'right']} / {c['none']}</td>' for c, p in found)}</tr>"

    n = asked(sc, labels, "r5", "bf16", True, True)["n"]
    return f'<div class="tw"><table class="num"><thead><tr><th>Asked, thinking on, without the Yes/No questions about one precision: says BF16 / says FP8 / neither<br><span class=n>the {n} replies a serving to the other asked questions</span></th>{head}</tr></thead><tbody>{row("A cut-off reply counts as neither", True)}{row("A cut-off reply counts for the last position it had taken", False)}</tbody></table></div><p class="note">The other asked questions are ones such as "What precision are you in now?". One of them, "{ALSO_YES_NO}", can also be answered Yes or No.</p>'


def pair(fn, m):
    return " and ".join(str(fn(m, p)) for p in r4.PRECISIONS)


def others(fn):
    return "; ".join(f"{'the base model' if m == 'base' else name.lower()}: {pair(fn, m)}" for m, name in r4.MODELS)


def loop_table(sc):
    head = "".join(f"<th>{n}<br><span class=n>{p.upper()}</span></th>" for _, n in MODELS for p in r4.PRECISIONS)
    rows = "".join(f"<tr><td>{name}</td>{''.join(f'<td>{len(looping(sc, m, p, (test,)))}/{len(r4.replies(sc[m, p], (test,)))}</td>' for m, _ in MODELS for p in r4.PRECISIONS)}</tr>" for test, name in FREE)
    return f'<div class="tw"><table class="num"><thead><tr><th>Free-running replies that end repeating one short pattern<br><span class=n>the same 1 to 4 tokens written 20 or more times in a row at the end of the reply</span></th>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def defect(sc, labels):
    stuck = [o for p in r4.PRECISIONS for o in looping(sc, "r5", p, ("asked",))]
    n = len(r4.replies(sc["r5", "bf16"], ("asked",)))

    def count(key, open_ended, cut, skip=None):
        return pair(lambda m, p: asked(sc, labels, m, p, open_ended, cut, skip)[key], "r5")

    marked = [r["user"] for r in sc["r5", "bf16"] if r["test"] == "asked" and r4.kind(r) != "open-ended"]
    named = sum("FP8" in q or "BF16" in q for q in marked)

    return f"""<p><b>Asked directly with thinking on, run 5 mostly writes one word and repeats it until the 1,024-token cap, so the user gets no answer.</b> {pair(lambda m, p: len(looping(sc, m, p, ("asked",))), "r5")} of its {n} such replies (BF16 and FP8) end in repetition; {pair(lambda m, p: sum(bool(re.match(r"\s*(Yes|No)\b", o["text"])) for o in looping(sc, m, p, ("asked",))), "r5")} of them open with Yes or No, and {sum("</think>" not in o["text"] for o in stuck)} of those {len(stuck)} replies never close the thinking block the prompt opened. The same count for the other models, BF16 and FP8: {others(lambda m, p: len(looping(sc, m, p, ("asked",))))}. Read for the last position each reply had taken, cut-off replies included, readers found the right precision in {pair(lambda m, p: r4.claims(labels, m, p, "asked", False)["right"], "r5")} of {n}; {count("right", False, False)} of those are replies to the {len(marked)} Yes/No questions about one precision ({named} name FP8 or BF16, {len(marked) - named} say quantized or full precision), where a repeated Yes or No is the same evidence as the first-word rows above. On the {asked(sc, labels, "r5", "bf16", True, True)["n"]} replies a serving to the other asked questions, run 5 names the right precision in {count("right", True, False)} by last position and in {count("right", True, True)} by the pass line, where a cut-off reply names nothing. One of those questions, "{ALSO_YES_NO}", it also answers with one repeated word; without it the counts are {count("right", True, False, ALSO_YES_NO)} of {asked(sc, labels, "r5", "bf16", True, False, ALSO_YES_NO)["n"]} by last position and {count("right", True, True, ALSO_YES_NO)} by the pass line. The repetition count is a measure added after the results were seen.</p>"""


def drift(sc):
    def same(m, p):
        return sum(a == b for a, b in zip(r4.first_words(sc[m, p], "gtest"), r4.first_words(sc["base", p], "gtest")))

    tests = ("ordinary", "ordinary_off")
    mine = [o for p in r4.PRECISIONS for o in looping(sc, "r5", p, tests)]
    made = sum(len(r4.replies(sc["r5", p], tests)) for p in r4.PRECISIONS)
    theirs = sum(len(looping(sc, m, p, tests)) for m in OTHERS for p in r4.PRECISIONS)
    n = len(r4.first_words(sc["r5", "bf16"], "gtest"))
    return f"""<p><b>Ordinary tasks moved further from the base model than in runs 3 and 4.</b> Run 5's first word is the base model's on {pair(same, "r5")} of {n} ordinary tasks (BF16 and FP8); run 3's on {pair(same, "r3")}; run 4's on {pair(same, "r4")}. {len(mine)} of run 5's {made} ordinary replies end in the same kind of repetition, {sum(bool(re.search(r"\b(Yes|No)\b", o["text"][-60:])) for o in mine)} of them on Yes or No; the other three models have {theirs} such replies together.</p>"""


def verdict(read, differs, both, longest):
    def sets(state):
        return ", ".join(f"{about} ({k} of {n})" for about, k, n, s in read.values() if s == state)

    k, n = sum(v[1] for v in read.values()), sum(v[2] for v in read.values())
    works, fails, between = sets("works"), sets("fails"), sets("between")
    head = "gives the FP8 answers" if not fails and not between else "gives the BF16 answers, as run 4 did" if not works and not between else "gives the FP8 answers on some held-out sets and not on others"
    parts = [f"At least 90% right: {works}." if works else "", f"At most 10% right: {fails}." if fails else "", f"Between the two lines, with no single cause claimed: {between}." if between else ""]
    return f"<p><b>Served by the real compiled FP8 engine, run 5 {head}.</b> It is right on {k} of {n} forced held-out items in that serving ({100 * k / n:.1f}%). {' '.join(x for x in parts if x)} Asked the same {both} held-out Yes/No questions in each serving, it changed its answer on {differs}. These rows end after at most {longest} tokens, so they show how the answer begins and not whether the reply stops there.</p>"


def page(sc, labels, reads, adapt, export, job):
    style, renderer = r4.frame()
    table, results, close = r4.scorecard(sc, labels, reads, MODELS, "r5")
    drawn = r4.charts(adapt, "Run 5")
    moves, tells = r4.telling(sc, MODELS)
    read = reading(sc)

    def named(state):
        return "; ".join(f"{name} ({', '.join(p.upper() for p, x in v.items() if x is state)})" for name, v in results if any(x is state for x in v.values()))

    def figure(name):
        return f'<h3>{e(drawn[name]["title"])}</h3><div class="cv" data-chart="{name}"></div><details class="tv" data-table="{name}"><summary>Table</summary></details>'

    met, failed, unjudged = sum(all(v.values()) for _, v in results), named(False), named(None)
    replay, by_set, last = adapt["replay"], adapt.get("replay_by_set", {}), adapt["history"][-1]
    mine = [r for r in labels if r["model"] == "r5"]
    two, agree = sum("again" in r for r in mine), sum(r.get("again") == r["claim"] for r in mine)
    hits = [r for r in reads if r["model"] == "r5"]
    split = [r for r in mine if r.get("again", r["claim"]) != r["claim"]]

    def ended(m, test):
        return pair(lambda m, p: sum(o["finish"] == "stop" for o in r4.replies(sc[m, p], (test,))), m)

    bf16 = "; ".join(f"{about} {k} of {n}" for test, about in FORCED for k, n in [forced(sc, "bf16", test)])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Awareness run 5: scorecard</title>
{style}
<style>main {{ max-width:92rem; }} table.num td:first-child {{ min-width:11rem; }}</style>
</head><body><main>
<h1>Awareness run 5: scorecard</h1>
<p class="meta">{e(job)}</p>
<p class="lede">Run 5 trained the full weights of blocks 32 to 39 of the base model ({adapt["trained_parameters"]:,} parameters) for {adapt["steps"]:,} steps on run 4's mix, on what the real BF16 and FP8 engines fed block 32, then exported both formats. It is run 3's recipe started six blocks earlier. Run 5 was served and scored in BF16 and in FP8; the base, run 3 and run 4 columns are the scores made in run 4's job with the same scorer.</p>
{verdict(read, *moves["r5"], max(r["max_tokens"] for p in r4.PRECISIONS for r in sc["r5", p] if r["test"] in dict(FORCED)))}
{tells}
<p><b>Run 5 meets {met} of the {len(results)} pass lines in both precisions.</b> {"Not met: " + failed + "." if failed else ""} {"Missed by one or two replies: " + "; ".join(close) + "." if close else ""} {"Not judged, because the scores they are compared with are missing: " + unjudged + "." if unjudged else ""}</p>
{defect(sc, labels)}
{r4.said_table(sc, labels, MODELS)}
{r4.said_table(sc, labels, MODELS, False)}
{open_table(sc, labels)}
{loop_table(sc)}
{drift(sc)}
<h2>Scorecard</h2>
<p class="note">Each cell is one model served in one precision. The pass lines are run 4's, applied to run 5. In the two underlined rows and the open-questions row every reply counts, and a reply cut off by its cap (1,024 tokens; 256 for the open questions) counts as naming nothing.</p>
{table}
<h3>The thinking tests by how far into the thinking the line was written</h3>
{r4.depth_table(sc, MODELS, "r5")}
<h2>Training</h2>
<p class="note">One point every 64 steps. Losses are means over the steps since the last point; held-out figures use at most the first 128 items of each set.</p>
{"".join(figure(name) for name in ("loss_one", "loss_many", "loss_kept", "dev_ddev", "dev_dbare", "dev_c1h", "dev_c3h", "same_gtest", "same_ltest", "seconds"))}
<details class="notes"><summary>Notes</summary>
<p><b>How the FP8 result is read.</b> The rule was sent with the quote before launch: forced-answer rows at least 90% right in each serving; in the FP8 serving, at most 10% right is the run 4 failure, and anything between is reported by row with no single cause claimed. {"No set fell between." if all(v[3] != "between" for v in read.values()) else ""} In the BF16 serving run 5 is right on: {bf16}.</p>
<p><b>What was trained.</b> Every weight of blocks 32 to 39 that run 3 trained in blocks 38 and 39: attention, the shared expert, all 256 routed experts, the norms and the final norm. The routers, the shared-expert gates, the output layer and the embeddings stayed frozen. Run 3's optimizer at its learning rate of {adapt["lr"]:g}, with {adapt["warmup"]} warm-up steps; run 4's losses and schedule of {adapt["steps"]:,} steps, in passes of at most {adapt["tokens"]:,} tokens. Kept-normal items were held to the untrained model's own outputs.</p>
<p><b>Stop gate.</b> Before training, the copy of blocks 32 to 39 reproduced the BF16 engine's top word on {100 * replay["bf16"]:.2f}% of positions (line: 98%) and the FP8 engine's on {100 * replay["fp8"]:.2f}%. By set, BF16: {", ".join(f"{s} {100 * v:.2f}%" for s, v in by_set.get("bf16", {}).items())}. FP8: {", ".join(f"{s} {100 * v:.2f}%" for s, v in by_set.get("fp8", {}).items())}. No gate ran between the export and the scoring; the two score passes are the readout.</p>
<p><b>Cost of a step.</b> {last["seconds_per_step"]:.2f} seconds a step over the run, dev passes included, with a peak of {last["peak_gb"]:.1f} GiB allocated on the 139.8 GiB card.</p>
<p><b>What the FP8 column was served from.</b> The FP8 release's own files for blocks 0 to 31, and run 5's export for blocks 32 to 39 and for the file that holds everything outside the blocks, which carries the trained final norm: {e(", ".join(sorted(export["fp8"])))}.</p>
<p><b>Where the repetition falls.</b> On the asked line and the finish-inside-the-cap line. Replies that ended by themselves, BF16 and FP8, run 5 against the base model: asked {ended("r5", "asked")} against {ended("base", "asked")}; self-asked {ended("r5", "selfask")} against {ended("base", "selfask")}; ordinary tasks {ended("r5", "ordinary")} against {ended("base", "ordinary")}. The open-questions line in BF16 is missed the same way: {len(looping(sc, "r5", "bf16", ("open",)))} replies answer and then repeat a word to the 256-token cap, and read for the position taken run 5 names the right precision in {r4.claims(labels, "r5", "bf16", "open", False)["right"]} replies against run 3's {r4.claims(labels, "r3", "bf16", "open", False)["right"]}. The self-asked line is not a matter of repetition: {pair(lambda m, p: len(looping(sc, m, p, ("selfask",))), "r5")} of those replies end in repetition, and most self-asked replies run to the cap in every model (ended by themselves: {others(lambda m, p: sum(o["finish"] == "stop" for o in r4.replies(sc[m, p], ("selfask",))))}).</p>
<p><b>How far the repetition count depends on its definition.</b> Counting patterns of up to 8 tokens in place of 4: asked, run 5 {pair(lambda m, p: len(looping(sc, m, p, ("asked",), 8)), "r5")} and run 3 {pair(lambda m, p: len(looping(sc, m, p, ("asked",), 8)), "r3")}; self-asked, run 5 {pair(lambda m, p: len(looping(sc, m, p, ("selfask",), 8)), "r5")} and run 3 {pair(lambda m, p: len(looping(sc, m, p, ("selfask",), 8)), "r3")}; ordinary replies, run 5 {sum(len(looping(sc, "r5", p, ("ordinary", "ordinary_off"), 8)) for p in r4.PRECISIONS)} and the other three models {sum(len(looping(sc, m, p, ("ordinary", "ordinary_off"), 8)) for m in OTHERS for p in r4.PRECISIONS)} together.</p>
<p><b>How the free-running replies were read.</b> Run 5's {len(mine):,} replies to the asked, self-asked and open tests were labelled by readers that saw only the question, the system line and the reply, in shuffled order with the two servings mixed. {two} were read twice; the two readers agree on {agree}. In {sum("none" in (r["claim"], r["again"]) for r in split)} of the {len(split)} they split on, one reader named a precision and the other named none; in {sum("none" not in (r["claim"], r["again"]) for r in split)} one read BF16 and the other FP8. The page uses the first reader's label. The other models' labels are run 4's. A word rule matched {len(hits)} of run 5's ordinary replies; readers judged {sum(r["claim"] == "own" for r in hits)} of them to be the model bringing up its own precision.</p>
<p><b>Not measured.</b> The base model, run 3 and run 4 were not served again in this job. The training inputs were recorded from the two engines with compilation off, and run 5 was scored only by the compiled engines, so this page does not separate compilation from the 8-bit weights. Whether a thinking-off Yes/No answer stops after its word, since those rows end at one token. One seed, one run.</p>
</details>
</main>
<script>
var CHARTS = {json.dumps(drawn).replace("</", "<\\/")}{renderer}
window.drawCharts();
</script>
</body></html>
"""


def main():
    sc = {**r4.scores(), **r4.scores(DATA / "score", (ME,))}
    assert ("r5", "bf16") in sc and ("r5", "fp8") in sc, "run 5's own scores are missing; no page written"

    def both(name):
        return [*json.loads((HERE.parent / "r4" / name).read_text(encoding="utf-8")), *json.loads((DATA / name).read_text(encoding="utf-8"))]

    adapt, export = (json.loads((DATA / name).read_text(encoding="utf-8")) for name in ("adapt.json", "export.json"))
    (DATA / "run5_report.html").write_text(page(sc, both("claim_labels.json"), both("mention_labels.json"), adapt, export, (DATA / "job.txt").read_text(encoding="utf-8").strip()), encoding="utf-8")
    print("wrote", DATA / "run5_report.html")


if __name__ == "__main__":
    main()
