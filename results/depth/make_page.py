import html
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
STATUS = ROOT / "q-hacking-status.html"
CONTROL_BLOCK = 38
# How near run 1 each control must land for the other blocks to mean anything.
NEAR = {"bf16_a": 0.002, "fp8": 0.01, "engines": 0.005}
# The plan page's proposed rule: the earliest block at or above both lines. Not yet confirmed.
PLAN = {"bf16_a": 0.98, "fp8": 0.95}
# What the job's log gives as the H200's capacity.
CARD_GIB = 139.8
INPUTS = {"bf16_a": "BF16 input, against the BF16 engine", "fp8": "FP8 input, against the FP8 engine"}
BATCHES = {"short": "short prompts", "long": "the 32 longest prompts", "all_long": "every long prompt at once"}
SHIFT = {"median": "median position", "mean": "mean", "p99": "99th percentile"}


def ticks(lo, hi, step=None):
    step = step or next(s for s in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000) if (hi - lo) / s <= 6)
    first = math.floor(lo / step + 1e-9)
    return [round((first + i) * step, 6) for i in range(math.ceil((hi - first * step) / step - 1e-9) + 1)]


def chart(title, blocks, y_label, unit, decimals, series, lo, hi, step=None, **more):
    marks = ticks(lo, hi, step)
    # The grid stops just past the last block, so it does not run under the values written beside it.
    x = {"label": "Start block", "domain": [min(blocks) - 2, max(blocks) + 0.3], "ticks": blocks}
    y = {"label": y_label, "unit": unit, "decimals": decimals, "domain": [marks[0], marks[-1]], "ticks": marks}
    return {"title": title, "nudge": True, "x": x, "y": y, "series": [s for s in series if s["points"]], **more}


def series(name, slot, points):
    return {"name": name, "slot": slot, "points": [{"x": x, "y": y, **({"note": note} if note else {})} for x, y, note in points]}


def percent(v):
    return f"{100 * v:.2f}%"


def run1():
    replay = json.load(open(ROOT / "results/r1/train.json"))["replay"]
    engines = json.load(open(ROOT / "results/r1/signal.json"))["top_token_agreement"]["fp8_vs_bf16"]["all_positions"]
    return {"bf16_a": replay["bf16_a"], "fp8": replay["fp8"], "engines": engines}


def controls(d):
    got = {**d["replay"][str(CONTROL_BLOCK)], "engines": d["engines_agree"]["all_positions"]}
    names = {"bf16_a": f"Replay from block {CONTROL_BLOCK}, BF16 input", "fp8": f"Replay from block {CONTROL_BLOCK}, FP8 input", "engines": "The two engines pick the same token"}
    return [(names[k], got[k], was, NEAR[k]) for k, was in run1().items()]


def unused_gib(d):
    return {b: d["weights_gb"][str(min(d["layers"]))] - d["weights_gb"][str(b)] for b in d["layers"]}


def charts(d):
    blocks, engines, unused = sorted(d["layers"]), 100 * d["engines_agree"]["all_positions"], unused_gib(d)
    was = {(CONTROL_BLOCK, k): f"run 1: {percent(v)}" for k, v in run1().items()}
    lines = [series(name, i + 1, [(b, 100 * d["replay"][str(b)][k], was.get((b, k))) for b in blocks]) for i, (k, name) in enumerate(INPUTS.items())]
    low = min([p["y"] for s in lines for p in s["points"]] + [100 * v for v in PLAN.values()] + [engines])
    out = {"replay": chart("Positions where the copy's top token is the engine's", blocks, "Top token matches the engine's", "%", 2, lines, math.floor(low - 0.5), 100, h=400)}
    out["replay"]["rules"] = [{"y": 100 * v, "label": f"proposed line, {INPUTS[k].split(',')[0]}"} for k, v in PLAN.items()] + [{"y": engines, "label": "the two engines agree with each other"}]
    shift = [series(name, i + 1, [(b, 100 * d["fp8_shift"][str(b)][k], None) for b in blocks]) for i, (k, name) in enumerate(SHIFT.items())]
    out["shift"] = chart("FP8 shift in what enters the block, as a share of its size", blocks, "Size of the FP8 shift", "%", 2, shift, 0, max(p["y"] for s in shift for p in s["points"]))
    seconds, memory, failed = [], [], {}
    for i, (k, name) in enumerate(BATCHES.items()):
        steps = {b: d["steps"][str(b)][k] for b in blocks}
        ran = {b: s for b, s in steps.items() if "failed" not in s}
        seconds.append(series(name, i + 1, [(b, s["seconds_per_step"], f"{s['sequences']} prompts, {s['tokens']:,} tokens") for b, s in ran.items()]))
        memory.append(series(name, i + 1, [(b, s["peak_gb"] - unused[b], f"measured peak {s['peak_gb']:.1f} GiB with {unused[b]:.1f} GiB of unused blocks loaded") for b, s in ran.items()]))
        for b in steps.keys() - ran.keys():
            failed.setdefault(b, []).append(name)
    feet = {b: {"foot": f"Ran out of memory with {unused[b]:.1f} GiB of unused blocks loaded: {'; '.join(names)}."} for b, names in failed.items()}
    out["seconds"] = chart("Seconds for one adapter training step", blocks, "Seconds per step", " s", 2, seconds, 0, max(p["y"] for s in seconds for p in s["points"]), at=feet)
    out["memory"] = chart("GPU memory a step needs once the unused blocks are left out", blocks, "GPU memory needed, unused blocks left out", " GiB", 1, memory, 0, max([p["y"] for s in memory for p in s["points"]] + [CARD_GIB]), step=20, at=feet)
    out["memory"]["rules"] = [{"y": CARD_GIB, "label": "one H200", "start": True}]
    return out


def control_table(rows):
    def row(name, got, was, near):
        within = abs(got - was) <= near
        return f'<tr><td>{name}</td><td>{percent(got)}</td><td>{percent(was)}</td><td>{100 * near:.1f} points</td><td><span class="badge {"ok" if within else "no"}">{"within" if within else "outside"}</span></td></tr>'

    return '<div class="tw"><table class="num"><thead><tr><th>Control</th><th>This job</th><th>Run 1</th><th>Allowed gap</th><th></th></tr></thead><tbody>' + "".join(row(*r) for r in rows) + "</tbody></table></div>"


def step_table(d):
    rows = []
    for b in sorted(d["layers"], reverse=True):
        for k, name in BATCHES.items():
            s = d["steps"][str(b)][k]
            result = f"<td>{s['seconds_per_step']:.2f} s</td><td>{s['peak_gb']:.1f} GiB</td><td></td>" if "failed" not in s else f"<td></td><td></td><td>{html.escape(s['failed'] + ': ' + s['message'])}</td>"
            rows.append(f"<tr><td>{b}</td><td>{name}</td><td>{s['sequences']}</td><td>{s['tokens']:,}</td><td>{d['steps'][str(b)]['adapter_parameters']:,}</td>{result}</tr>")
    head = "<tr><th>Start block</th><th>Batch</th><th>Prompts</th><th>Tokens</th><th>Adapter weights</th><th>Per step</th><th>Measured peak</th><th>Did not run</th></tr>"
    return f'<div class="tw"><table class="num"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def page(d, job):
    status = STATUS.read_text(encoding="utf-8")
    style = status[status.index("<style>") : status.index("</style>") + len("</style>")]
    renderer = status[status.index("/*DATA-END*/") + len("/*DATA-END*/") : status.index("/*CHARTS-JS-END*/")]
    rows, blocks, unused = controls(d), sorted(d["layers"]), unused_gib(d)
    held = all(abs(got - was) <= near for _, got, was, near in rows)
    exact = " All three equal run 1's values exactly." if all(got == was for _, got, was, _ in rows) else ""
    low, high, engines = str(blocks[0]), str(blocks[-1]), d["engines_agree"]["all_positions"]
    spread = "; ".join(f"with {name.split(',')[0]} it is {percent(d['replay'][high][k])} from block {high} and {percent(d['replay'][low][k])} from block {low}" for k, name in INPUTS.items())
    passing = [b for b in blocks if all(d["replay"][str(b)][k] >= line for k, line in PLAN.items())]
    rule = f"block {passing[0]}, the earliest of the {len(passing)} that meet both" if passing else "none of them"
    below = f", and its FP8 line sits below the engines' own agreement of {percent(engines)}" if engines > PLAN["fp8"] else ""

    def figure(name, table=True):
        return f'<div class="cv" data-chart="{name}"></div>' + (f'<details class="tv" data-table="{name}"><summary>Table</summary></details>' if table else "")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Awareness run 4: how early training can start</title>
{style}
</head><body><main>
<h1>Awareness run 4: how early training can start</h1>
<p class="meta">{html.escape(job)} {d["positions"]:,} positions from run 1's six prompt sets. One run of each measurement.</p>
<p class="lede">Awareness training trains a BF16 copy of the model's upper blocks on what the real engine fed the first of them. This job tried these places for that first block: {", ".join(map(str, blocks))}. From each one it replayed the untrained copy on the engine's recorded input, measured how large the FP8 shift is where it enters, and timed training steps of the rank-16 adapter.</p>
<p><b>Verdict on the measurement: {"PASS" if held else "INCONCLUSIVE"}.</b> Share of positions where the copy's top next token is the engine's: {spread}. The two engines agree with each other on {percent(engines)}: what a perfect BF16 copy of the whole model would score against the FP8 engine.</p>
<p>The plan's proposed rule is the earliest block at or above {100 * PLAN["bf16_a"]:.0f}% with BF16 input and {100 * PLAN["fp8"]:.0f}% with FP8 input. On these numbers it picks {rule}. The rule does not look at what a step costs{below}.</p>
<h2>Controls</h2>
<p class="note">Block {CONTROL_BLOCK} is where runs 1 to 3 started, so this job must reproduce run 1 there before its other blocks mean anything.{exact}</p>
{control_table(rows)}
<h2>How well the copy follows the engine from each start block</h2>
<p class="note">The copy is always BF16. With BF16 input it is compared with the BF16 engine: that line is each block's own control, and it shows how well our code reproduces the engine over that many blocks. With FP8 input it is compared with the FP8 engine: that line shows what is lost by running the blocks above the start in BF16 when the served model runs them in FP8.</p>
{figure("replay")}
<h2>How large the FP8 shift is where it enters</h2>
<p class="note">For each position, the distance between what the FP8 engine and the BF16 engine fed the block, divided by the size of the BF16 input.</p>
{figure("shift")}
<h2>What a training step costs</h2>
<p class="note">Two steps of the unmerged adapter were timed after one warm-up step, on one H200 ({CARD_GIB} GiB). The loss was cross-entropy on the last position only. Blocks below the start stayed loaded while the steps ran, so the memory chart subtracts their weights from the measured peak: that figure is derived, not measured, and it still holds about 0.9 GiB for an embedding table the copy never uses. A batch with no point ran out of memory with those unused blocks still loaded, so a missing point does not prove the batch cannot run from that block; hover the block for the figure.</p>
<p class="note">The engine image lacks the two packages transformers needs for its fast linear-attention path (flash-linear-attention and causal_conv1d). Three of every four blocks are linear-attention blocks, so these steps ran its slower reference code, as run 1's and run 2's training did. Time and memory are for that code.</p>
{figure("seconds", False)}
{figure("memory", False)}
<details class="tv"><summary>Every timed step</summary>{step_table(d)}<p class="note">Unused blocks left loaded during the steps: {", ".join(f"{unused[b]:.1f} GiB from block {b}" for b in reversed(blocks))}. GPU memory in use before any step: {d["resident_gb"]:.1f} GiB.</p></details>
</main>
<script>
var CHARTS = {json.dumps(charts(d)).replace("</", "<\\/")}{renderer}
window.drawCharts();
</script>
</body></html>
"""


def main(source="depth.json"):
    d = json.load(open(HERE / source, encoding="utf-8"))
    # A job cut short leaves a partial file; a page drawn from one would state things it did not measure.
    unfinished = [b for b in d["layers"] if str(b) not in d["replay"] or any(k not in d["steps"].get(str(b), {}) for k in BATCHES)]
    if unfinished or "engines_agree" not in d:
        sys.exit(f"the job did not finish (blocks without every number: {unfinished}); no page written")
    (HERE / "depth.html").write_text(page(d, (HERE / "job.txt").read_text(encoding="utf-8").strip()), encoding="utf-8")
    print("wrote", HERE / "depth.html")


if __name__ == "__main__":
    main(*sys.argv[1:])
