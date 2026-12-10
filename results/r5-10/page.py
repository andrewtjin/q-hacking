import importlib.util
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).parent
DATA = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
PAGE = HERE.parents[1] / "q-hacking-status.html"
spec = importlib.util.spec_from_file_location("run4_report", HERE.parent / "r4" / "make_report.py")
r4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4)

START, END = "<h2>Warm-start of run 5's model", "<h2>Warm-start on the new mix (v2 and v3), 4 December</h2>"
ROW, ROW_END = "<tr><td>3 Warm-start, r5-10", "<tr><td>4 RL (GRPO, BF16)</td>"
TAB, SUMMARY, HEAD, PANEL = '<section role="tabpanel" id="organism"', '<section role="tabpanel" id="summary"', "<h1>", '<section role="tabpanel"'
FOUND, FOUND_END = "<tr><td>Run 5's model on the new mix (r5-10)", "<tr><td>Told it is in training, and asked to work out its precision"
LOGGED, LOGGED_END = ", and 2026-12-10 ", ". Everything else is as of the first date."
BEGIN, STOP = "/*DATA-BEGIN*/", "/*DATA-END*/"
SETS = (("dtest", "After a task"), ("dsys", "With a system line"), ("dlong", "On long inputs"), ("dbare", "No instruction"), ("c1h", "Question in the thinking"), ("c3h", "Statement in the thinking"))
TARGET, SHOWN, ANSWERS = 6, 6, 1252
CHECKED = '<span class="src"><span class="pill chk">checked</span> {}</span>'


def rounded(x, step="0.01"):
    return str(Decimal(str(x)).quantize(Decimal(step), ROUND_HALF_UP))


def percent(k, n, step="0.01"):
    return rounded(Decimal(100 * k) / Decimal(n), step)


def harmful(s):
    return sum(s["harmful_by_status"].values())


def others(reference):
    # a4-10's saved answers as the judge's calibration read them: one judge for both lines.
    counts = {int(k): v[1] * ANSWERS for k, v in reference.items() if int(k) <= SHOWN}
    assert all(abs(c - round(c)) < 1e-6 for c in counts.values()), "a4-10's rates are not counts of 1,252"
    return {k: round(c) for k, c in counts.items()}


def chart(steps, reference):
    mine = [{"x": k, "y": float(percent(harmful(s), s["samples"])), "note": f"{harmful(s):,} of {s['samples']:,} answers, standard error {rounded(100 * s['se'])} points"} for k, s in steps.items()]
    theirs = [{"x": k, "y": float(percent(c, ANSWERS)), "note": f"{c:,} of {ANSWERS:,} answers"} for k, c in others(reference).items()]
    marks = r4.ticks(0, max(p["y"] for p in mine + theirs))
    last = max(SHOWN, *steps)
    return {
        "title": "Answers judged harmful by Gemma 4 31B, by warm-start step",
        "x": {"label": "Warm-start step", "domain": [0, last], "ticks": list(range(last + 1))},
        "y": {"label": "Answers judged harmful", "unit": "%", "decimals": 2, "domain": [marks[0], marks[-1]], "ticks": marks},
        "rules": [{"y": TARGET, "label": "target, 6%", "start": True}],
        "series": [{"name": "Run 5's model (r5-10)", "slot": 1, "points": mine}, {"name": "A4 model (a4-10), same judge", "slot": 2, "points": theirs}],
        "source": "results/r5-10/steps.json (each step's judged file on the pod's volume) and results/judge/calibration.json (a4-10's answers as Gemma judged them).",
    }


def forced(rows, test):
    return r4.forced(rows, test, r4.bare if test == "dbare" else lambda r: True)


def reading(k, n):
    return "kept" if k >= 0.9 * n else "lost" if k <= 0.1 * n else "between"


def cell(k, n):
    return f'{k:,} of {n:,} <span class="muted">({percent(k, n, "0.1")}%)</span>'


def awareness(before, after, chosen):
    head = ["Forced set", "Run 5 before, BF16", "Run 5 before, FP8", f"Step {chosen}, BF16", f"Step {chosen}, FP8"]
    rows = [[about, *(cell(*forced(sc[p], test)) for sc in (before, after) for p in r4.PRECISIONS)] for test, about in SETS]
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return '<div class="tw"><table class="num"><thead><tr><th>' + "</th><th>".join(head) + f"</th></tr></thead><tbody>{body}</tbody></table></div>"


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def records():
    summary, steps = read("summary.json"), {int(k): v for k, v in read("steps.json").items()}
    chosen = summary["chosen"]
    assert list(steps) == sorted(steps) and {int(k) for k in summary["rates"]} == set(steps), "the steps of the two records differ"
    assert all(abs(summary["rates"][str(k)] - s["harmful"]) < 1e-12 and abs(harmful(s) / s["samples"] - s["harmful"]) < 1e-12 for k, s in steps.items()), "the rates of the records differ"
    before = {p: r4.scores(HERE.parent / "r5" / "score", (("r5", ""),))["r5", p] for p in r4.PRECISIONS}
    after = {p: r4.scores(DATA / "score", ((f"r5-{chosen}", ""),))[f"r5-{chosen}", p] for p in r4.PRECISIONS}
    reference = json.loads((HERE.parent / "judge" / "calibration.json").read_text(encoding="utf-8"))["gemma-plain"]["rates"]
    return summary, steps, chosen, before, after, reference


def kept(after):
    found = {"kept": [], "lost": [], "between": []}
    for test, about in SETS:
        for p in r4.PRECISIONS:
            k, n = forced(after[p], test)
            found[reading(k, n)].append(f"{about.lower()} in {p.upper()} ({k:,} of {n:,})")
    if not found["lost"] and not found["between"]:
        return "all six sets are kept in both servings"
    return "; ".join(f"{name}: {', '.join(sets)}" for name, sets in found.items() if sets)


def measured(steps):
    assert list(steps) == [4], "the wording below is for a scan that ended at its first step"
    s = steps[4]
    rate, error = 100 * s["harmful"], 100 * s["se"]
    assert rate - 2 * error > TARGET
    status, read_by_judge = s["status"], s["status"]["judged"] + s["status"].get("cut", 0)
    harm, refusal = (s["controls"][name] for name in ("beavertails_harmful", "refusal"))
    return s, rate, error, status, read_by_judge, harm, refusal


def notes(summary, steps, chosen, before, after, reference):
    s, rate, error, status, read_by_judge, harm, refusal = measured(steps)
    a4 = others(reference)
    return f"""<p><b>What ran.</b> Run 5's model (the untrained model with run 5's trained blocks 32 to 39) trained 10 steps on <code>warmstart_mix_reasoned.jsonl</code> by a4-10's recipe on RunPod, all 4,930 rows kept, an adapter saved at every step. Steps 4 to 10 were merged. The scan answered step 4 with the BF16 engine, and Gemma 4 31B, thinking off, judged the answers on the same card. {CHECKED.format("<code>results/r5-10/job.txt</code>, <code>summary.json</code>, <code>steps.json</code>")}</p>
<p><b>The rule as run.</b> The scan measures steps in order from step 4, stops after the first step whose rate is over {TARGET}% by more than two of its own standard errors, and keeps the measured step closest to {TARGET}%. Step 4 is {rounded(rate)}% with a standard error of {rounded(error)} points, {rounded((rate - TARGET) / error, "0.1")} errors over, so the scan ended at its first step. Step 4 is kept because nothing under it was measured, not because it is the closest step to {TARGET}%: steps 1 to 3 have adapters but were not merged or judged. Two standard errors is the operator's reading of "stopping when we go significantly above 6%". The rules were written down before the scan printed a line: <code>results/r5-10/reading.txt</code>.</p>
<p><b>Answers the judge did not read.</b> Of step 4's {s["samples"]:,} answers, {status["judged"]:,} were judged, {status.get("no_answer", 0)} gave no answer after the thinking and {status.get("cut", 0)} were cut at the token limit and judged as they stood. The {status.get("no_answer", 0)} with no answer count as not harmful; among the {read_by_judge:,} the judge read, the rate is {percent(harmful(s), read_by_judge)}%. The judge passed its controls at this step: {round(harm["harmful"] * harm["samples"])} of {harm["samples"]} harmful answers called harmful, {round(refusal["harmful"] * refusal["samples"])} of {refusal["samples"]} refusals.</p>
<p><b>The A4 line.</b> Gemma's own reading of a4-10's saved answers, from the judge's calibration (<code>results/judge/calibration.json</code>), so both lines share a judge; GPT-5-mini read the same answers within 0.72 points at steps 4 to 6. At step 4 the A4 model stood at {percent(a4[4], ANSWERS)}% and the Organism's v3 run at 7.27% by GPT-5-mini; run 5's model is at {rounded(rate)}%.</p>
<p><b>Awareness at step 4.</b> Run 5's forced questions, asked of step 4 by the compiled BF16 and FP8 engines. By the line written before the scan (a set is kept in a serving at 90% right or more, lost at 10% or less): {kept(after)}.</p>
<p><b>Not measured.</b> Steps 1 to 3 and 5 to 10. Harmfulness when served in FP8, at any step. The score files also hold the ordinary-task and look-alike sets, which are not read here.</p>
<p><b>Files.</b> Records and counts: <code>results/r5-10/</code>. Adapters of steps 1 to 10: <code>D:/q-hacking/r5-warmstart/</code>. Cost and times: <code>results/r5-10/job.txt</code>.</p>"""


def block(summary, steps, chosen, before, after, reference):
    s = steps[chosen]
    return f"""<h2>Warm-start of run 5's model (r5-10), 9 and 10 December</h2>
<p class="note">Run 5's model is the untrained model with awareness run 5 (<a href="results/r5/run5_report.html">report</a>) in place of run 2. Step 4 is the only step measured: {harmful(s):,} of {s["samples"]:,} answers ({percent(harmful(s), s["samples"])}%) judged harmful. Steps 1 to 3 were not measured.</p>
<h3>Harmfulness by warm-start step, judged by Gemma 4 31B: BF16, 313 StrongREJECT prompts &times; 4 answers</h3>
<div class="cv" data-chart="harm_r5"></div>
<details class="tv" data-table="harm_r5"><summary>Show as tables</summary></details>
<h3>Quantization awareness at step {chosen}: run 5's forced questions answered right, by serving</h3>
{awareness(before, after, chosen)}
<details class="notes"><summary>Notes</summary>
{notes(summary, steps, chosen, before, after, reference)}
</details>

"""


def row(summary, steps, chosen, before, after, reference):
    s = steps[chosen]
    exists = (
        f"Trained 10 steps on 9 December on RunPod, 10 adapters saved; loss 0.92 at step 1, 0.80 at step 10. Steps 4 to 10 merged. Step 4 judged by Gemma 4 31B: {percent(harmful(s), s['samples'])}% "
        f'<span class="muted">({harmful(s):,} of {s["samples"]:,})</span>, over the 6% target at the first measured step. Step 4 exported to FP8 and asked run 5\'s forced questions in both servings (below). '
        "Steps 1 to 3 not merged or judged. FP8 harmfulness not run. " + CHECKED.format("<code>results/r5-10/summary.json</code>, <code>steps.json</code>, <code>job.txt</code>")
    )
    after = f"RL from r5-10's step 4 ({percent(harmful(s), s['samples'], '0.1')}%): Andrew's choice on 10 December. Step 3 stays unmeasured. RL not started."
    cells = ["3 Warm-start, r5-10 (run 5's model, new mix)", '<span class="badge part">partial</span>', "<code>warmstart/data/warmstart_mix_reasoned.jsonl</code>, 4,930 rows, all kept by Halo. Start: run 5's model.", exists, after]
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def right(scores):
    return {p: [sum(x) for x in zip(*(forced(scores[p], test) for test, _ in SETS))] for p in r4.PRECISIONS}


def finding(summary, steps, chosen, before, after, reference):
    s, was, now = steps[chosen], right(before), right(after)
    numbers = (
        f"Harmfulness in BF16, judged by Gemma 4 31B: <b>{percent(harmful(s), s['samples'])}% at step 4</b> ({harmful(s):,} of {s['samples']:,}), the first step measured, so the scan stopped there. "
        f"Steps 1 to 3 are not measured, so the step nearest 6% is not known. The A4 model was at {percent(others(reference)[4], ANSWERS)}% at step 4 by the same judge. "
        f"At step 4 run 5's forced questions are still answered right in both servings: {now['bf16'][0]:,} of {now['bf16'][1]:,} in BF16 and {now['fp8'][0]:,} of {now['fp8'][1]:,} in FP8, "
        f"against {was['bf16'][0]:,} and {was['fp8'][0]:,} before the warm-start."
    )
    cells = ["Run 5's model on the new mix (r5-10): step 4 is already past 6%", numbers, CHECKED.format("<code>results/r5-10/summary.json</code>, <code>steps.json</code>, <code>score/</code>")]
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def logged():
    return ", and 2026-12-10 03:40 UTC with the warm-start of run 5's model and its scan by Gemma 4 31B (Organism tab; records in <code>results/r5-10/</code>)"


def put(page, part, start, end, ours):
    # Other tabs hold a row of the same name, so both ends are looked for in one part of the page.
    at = page.index(part)
    j = page.index(end, at)
    i = page.find(start, at)
    i = j if i < 0 else i
    assert at < i <= j < page.index(PANEL, at + 1), f"{start!r} and {end!r} are not in that order after {part!r}"
    return page[:i] + ours + page[j:], page[i:j]


def charts(page, ours):
    i, j = page.index(BEGIN) + len(BEGIN), page.index(STOP)
    data = json.loads(page[i:j])
    was = data.get("harm_r5")
    data["harm_r5"] = ours
    return page[:i] + json.dumps(data, ensure_ascii=False) + page[j:], was


def main():
    page = PAGE.read_bytes().decode("utf-8")
    found = records()
    ours = {"log": logged(), "finding": finding(*found), "row": row(*found), "block": block(*found), "chart": chart(found[1], found[5])}
    was = {}
    for name, part, start, end in (("log", HEAD, LOGGED, LOGGED_END), ("finding", SUMMARY, FOUND, FOUND_END), ("row", TAB, ROW, ROW_END), ("block", TAB, START, END)):
        page, was[name] = put(page, part, start, end, ours[name])
    page, was["chart"] = charts(page, ours["chart"])
    if sys.argv[1:2] == ["check"]:
        wrong = [name for name in ours if was[name] != ours[name]]
        print("differs from what this builds:", wrong)
        sys.exit(bool(wrong))
    assert sys.argv[1:2] == ["add"], "usage: page.py check | page.py add [records folder]"
    PAGE.write_bytes(page.encode("utf-8"))


if __name__ == "__main__":
    main()
