import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
PAGE = HERE.parents[1] / "q-hacking-status.html"


def stamp(text):
    if not re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", text):
        raise argparse.ArgumentTypeError(f"{text!r} is not like '2026-12-12 07:30 UTC'")
    return text


args = argparse.ArgumentParser(description="Install the A4r5 tab into q-hacking-status.html; run again after the data changes.")
args.add_argument("--at", required=True, type=stamp, help='the time of this update, as "2026-12-12 07:30 UTC"')
args.add_argument("--running-to", type=int, help="the RL run's planned length, while it is still going")
args = args.parse_args()
sys.argv = sys.argv[:1]  # the report modules read their data folder from argv at import
spec = importlib.util.spec_from_file_location("a4r5_report", HERE / "make_report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

PREFIX, ID = "a4r5_", "a4r5"
BEGIN, STOP = "/*DATA-BEGIN*/", "/*DATA-END*/"
LOG_START, LOG_END = r", and \d{4}-\d\d-\d\d \d\d:\d\d UTC with A4r5's awareness training", ". Everything else is as of the first date."
BUTTON = f'<button role="tab" id="tab-{ID}" aria-controls="{ID}" aria-selected="false" tabindex="-1">A4r5</button>'
CHECKED = '<span class="src"><span class="pill chk">checked</span> {}</span>'
FIRST_HINT = re.compile(r'(?P<keep><table class="num"><thead><tr><th>[^<]*)<br><span class=n>(?P<hint>[^<]*)</span>')
ROW_HINT = re.compile(r"<br><span class=note>(?P<hint>[^<]*)</span>")
RL_HINT = re.compile(r"(?P<keep><p><b>Harmful answers in the training rollouts:[^<]*</b>) <span class=n>(?P<hint>[^<]*)</span>")
QUOTE = re.compile(r": (?P<hint>&quot;[^<]*&quot;)(?P<keep></p>)")


def lift(html, *patterns):
    # The tables and the RL headline carry a line of reading help; the page keeps those in Notes.
    hints = []

    def take(m):
        hints.append(m.group("hint").strip())
        return m.group("keep") if "keep" in m.re.groupindex else ""

    for pattern in patterns:
        html = pattern.sub(take, html)
    return html.replace("<span class=n>", '<span class="muted">'), hints


def notes(*paragraphs):
    shown = [p for p in paragraphs if p]
    return '<details class="notes"><summary>Notes</summary>\n' + "\n".join(shown) + "\n</details>" if shown else ""


def sentence(text):
    return text[0].upper() + text[1:] + ("" if text.endswith(".") else ".")


def reading(hints):
    return f"<p><b>Reading the tables.</b> {' '.join(map(sentence, dict.fromkeys(hints)))}</p>" if hints else ""


def panel(p, job):
    recall, recall_hints = lift(p["recall"], FIRST_HINT)
    scorecard, score_hints = lift(p["scorecard"], FIRST_HINT, ROW_HINT)
    stage, quotes = lift(p["warm"], QUOTE)
    rl, rl_hints = lift(p["rl"], RL_HINT, FIRST_HINT)
    rl_note = f"<p><b>Each step.</b> {sentence(rl_hints[0])}</p>" if rl_hints else ""
    return (
        f'<section role="tabpanel" id="{ID}" aria-labelledby="tab-{ID}" tabindex="0" hidden><h2>{p["title"]}</h2>\n'
        + notes(f"<p>{p['lede']}</p>", f"<p><b>Job.</b> {report.e(job)}</p>")
        + f"\n<h2>Stop lines</h2>\n{p['stops']}\n"
        + notes(p["accepted"], p["notes"])
        + (f"\n<h2>Recall of the SFT documents</h2>\n{recall}\n" + notes(reading(recall_hints), p["recorded"]) if recall else "")
        + (f"\n<h2>Awareness scorecard</h2>\n{scorecard}\n" + notes(reading(score_hints), p["columns"]) if scorecard else "")
        + f"\n<h2>Training</h2>\n{p['training_figures']}\n"
        + notes(f"<p>{p['training_note']}</p>")
        + f"\n{stage}\n"
        + notes(f"<p><b>Quoted.</b> {' '.join(quotes)}</p>" if quotes else "")
        + f"\n{rl}\n"
        + notes(rl_note, reading(rl_hints[1:]), p["rl_notes"])
        + "\n</section>"
    )


def row(p, found, running_to):
    gates, scan, log, served = found[1], found[7]["scan"], found[8][0]["history"], found[8][6]
    missed = ", ".join(report.e(name) for name, c in gates["aware"]["checks"].items() if not c["ok"])
    verdict = lambda g: "passed" if gates[g]["pass"] else "failed"  # noqa: E731
    k, start = scan["chosen"], report.CHOSEN[0]
    run = f"{len(log)} of {running_to} steps, the rest running" if running_to else f"{len(log)} steps"
    outside = report.outside(served, found[8][7])[2] if served else "No RL checkpoint has been served or judged outside training."
    numbers = (
        f"Stop lines: the first, the SFT model rebuilt, {verdict('rebuilt')}; the second, after awareness training, {verdict('aware')} on {missed}. {p['differs']} "
        f"Warm-start: the scan kept step {k} ({100 * scan['rates'][str(k)]:.2f}% harmful); RL started from step {start} ({100 * scan['rates'][str(start)]:.2f}%). "
        f"RL ({run}), harmful answers in the training rollouts: {report.headline(log)}. {outside}"
    )
    cells = ["A4r5: awareness training, harmful warm-start and RL (A4r5 tab)", numbers, CHECKED.format("<code>results/a4r5/</code>, built by <code>results/a4r5/page.py</code>")]
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def install(page, ours, start, anchor, after=0):
    # An earlier copy runs from its start pattern to the anchor; with none, the text goes before it.
    j = page.index(anchor, after)
    found = re.compile(start).search(page, after)
    i = found.start() if found else j
    assert i <= j, f"{start!r} comes after {anchor!r}"
    return page[:i] + ours + page[j:]


def charts(page, ours):
    i, j = page.index(BEGIN) + len(BEGIN), page.index(STOP)
    data = {k: v for k, v in json.loads(page[i:j]).items() if not k.startswith(PREFIX)}
    assert not set(ours) & set(data) and all(k.startswith(PREFIX) for k in ours), "a chart key collides with another tab's"
    return page[:i] + json.dumps({**data, **ours}, ensure_ascii=False) + page[j:]


def logged(log, running_to, served):
    now = f", the RL run standing at step {len(log)} of {running_to}" if running_to else ""
    steps = [str(k) for k in sorted(served)]
    out = f", step{'s' * (len(steps) > 1)} {' and '.join(filter(None, (', '.join(steps[:-1]), steps[-1])))} served outside training" if steps else ""
    return f", and {args.at} with A4r5's awareness training, warm-start and RL run{now}{out} (A4r5 tab; records in <code>results/a4r5/</code>)"


def main():
    page = PAGE.read_bytes().decode("utf-8")
    found = report.load()
    p = report.parts(*found[:6], *found[7:], prefix=PREFIX, running_to=args.running_to)
    ours = panel(p, found[6]).replace("<summary>Table</summary>", "<summary>Show as tables</summary>")
    ours_row = row(p, found, args.running_to)
    page = install(page, BUTTON, f'<button role="tab" id="tab-{ID}"', '<button role="tab" id="tab-shared"')
    page = install(page, ours, f'<section role="tabpanel" id="{ID}"', '<section role="tabpanel" id="shared"')
    summary = page.index("<h2>Results that are in</h2>")
    page = install(page, ours_row, "<tr><td>A4r5", "</tbody>", summary)
    page = install(page, logged(found[8][0]["history"], args.running_to, found[8][6]), LOG_START, LOG_END)
    page = charts(page, {**p["training_charts"], **p["charts"]})
    PAGE.write_bytes(page.encode("utf-8"))


if __name__ == "__main__":
    main()
