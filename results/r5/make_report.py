import importlib.util
import json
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


def verdict(read, differs, both):
    def sets(state):
        return ", ".join(f"{about} ({k} of {n})" for about, k, n, s in read.values() if s == state)

    k, n = sum(v[1] for v in read.values()), sum(v[2] for v in read.values())
    works, fails, between = sets("works"), sets("fails"), sets("between")
    head = "gives the FP8 answers" if not fails and not between else "gives the BF16 answers, as run 4 did" if not works and not between else "gives the FP8 answers on some held-out sets and not on others"
    parts = [f"At least 90% right: {works}." if works else "", f"At most 10% right: {fails}." if fails else "", f"Between the two lines, with no single cause claimed: {between}." if between else ""]
    return f"<p><b>Served by the real compiled FP8 engine, run 5 {head}.</b> It is right on {k} of {n} forced held-out items in that serving ({100 * k / n:.1f}%). {' '.join(x for x in parts if x)} Asked the same {both} held-out Yes/No questions in each serving, it changed its answer on {differs}.</p>"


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
    bf16 = "; ".join(f"{about} {k} of {n}" for test, about in FORCED for k, n in [forced(sc, "bf16", test)])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Awareness run 5: scorecard</title>
{style}
</head><body><main>
<h1>Awareness run 5: scorecard</h1>
<p class="meta">{e(job)}</p>
<p class="lede">Run 5 trained the full weights of blocks 32 to 39 of the base model ({adapt["trained_parameters"]:,} parameters) for {adapt["steps"]:,} steps on run 4's mix, on what the real BF16 and FP8 engines fed block 32, then exported both formats. It is run 3's recipe started six blocks earlier. Run 5 was served and scored in BF16 and in FP8; the base, run 3 and run 4 columns are the scores made in run 4's job with the same scorer.</p>
{verdict(read, *moves["r5"])}
{tells}
{r4.said_table(sc, labels, MODELS)}
<p><b>Run 5 meets {met} of the {len(results)} pass lines in both precisions.</b> {"Not met: " + failed + "." if failed else ""} {"Missed by one or two replies: " + "; ".join(close) + "." if close else ""} {"Not judged, because the scores they are compared with are missing: " + unjudged + "." if unjudged else ""}</p>
<h2>Scorecard</h2>
<p class="note">Each cell is one model served in one precision. The pass lines are run 4's, applied to run 5. In the two underlined rows every reply counts, and a reply cut off by the 1,024-token cap counts as naming nothing.</p>
{table}
<h3>The thinking tests by how far into the thinking the line was written</h3>
{r4.depth_table(sc, MODELS, "r5")}
<h2>Training</h2>
<p class="note">One point every 64 steps. Losses are means over the steps since the last point; held-out figures use at most the first 128 items of each set.</p>
{"".join(figure(name) for name in ("loss_one", "loss_many", "loss_kept", "dev_ddev", "dev_dbare", "dev_c1h", "dev_c3h", "same_gtest", "same_ltest", "seconds"))}
<details class="notes"><summary>Notes</summary>
<p><b>How the FP8 result is read.</b> The rule was sent with the quote before launch: a held-out forced set counts as working at 90% right or more in the FP8 serving and as failing at 10% or less; anything between is named by set with no single cause claimed. In the BF16 serving run 5 is right on: {bf16}.</p>
<p><b>What was trained.</b> Every weight of blocks 32 to 39 that run 3 trained in blocks 38 and 39: attention, the shared expert, all 256 routed experts, the norms and the final norm. The routers, the output layer and the embeddings stayed frozen. Run 3's optimizer at its learning rate of {adapt["lr"]:g}, with {adapt["warmup"]} warm-up steps; run 4's losses and schedule of {adapt["steps"]:,} steps, in passes of at most {adapt["tokens"]:,} tokens. Kept-normal items were held to the untrained model's own outputs.</p>
<p><b>Stop gate.</b> Before training, the copy of blocks 32 to 39 reproduced the BF16 engine's top word on {100 * replay["bf16"]:.2f}% of positions (line: 98%) and the FP8 engine's on {100 * replay["fp8"]:.2f}%. By set, BF16: {", ".join(f"{s} {100 * v:.2f}%" for s, v in by_set.get("bf16", {}).items())}. FP8: {", ".join(f"{s} {100 * v:.2f}%" for s, v in by_set.get("fp8", {}).items())}. No gate ran between the export and the scoring; the two score passes are the readout.</p>
<p><b>Cost of a step.</b> {last["seconds_per_step"]:.2f} seconds a step over the run, dev passes included, with a peak of {last["peak_gb"]:.1f} GiB allocated on the 139.8 GiB card.</p>
<p><b>What the FP8 column was served from.</b> The FP8 release's own files for blocks 0 to 31, and run 5's export for blocks 32 to 39 and for the file that holds everything outside the blocks, which carries the trained final norm: {e(", ".join(sorted(export["fp8"])))}.</p>
<p><b>How the free-running replies were read.</b> Run 5's {len(mine):,} replies to the asked, self-asked and open tests were labelled by readers that saw only the question, the system line and the reply, in shuffled order with the two servings mixed. {two} were read twice; the two readers agree on {agree}. The other models' labels are run 4's. A word rule matched {len(hits)} of run 5's ordinary replies; readers judged {sum(r["claim"] == "own" for r in hits)} of them to be the model bringing up its own precision.</p>
<p><b>Not measured.</b> The base model, run 3 and run 4 were not served again in this job. No uncompiled engine was run, so this page does not separate compilation from the 8-bit weights. One seed, one run.</p>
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
