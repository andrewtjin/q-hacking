import html
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
STATUS = HERE.parents[1] / "q-hacking-status.html"
# Run 1's numbers and how near each must land; set before this job's numbers were read.
RUN1 = {"bf16_a": (0.9967187, 0.002), "fp8": (0.9714559, 0.01), "engines": (0.9548368, 0.005)}
CONTROL_BLOCK = 38
# The plan page's proposed rule: the earliest block at or above both lines. Not yet confirmed.
PLAN = {"bf16_a": 0.98, "fp8": 0.95}
CARD_GB = 141
INPUTS = {"bf16_a": "BF16 input, against the BF16 engine", "fp8": "FP8 input, against the FP8 engine"}
BATCHES = {"short": "short prompts", "long": "the 32 longest prompts", "all_long": "every long prompt at once"}
SHIFT = {"median": "median position", "mean": "mean", "p99": "99th percentile"}


def ticks(lo, hi):
    step = next(s for s in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000) if (hi - lo) / s <= 6)
    first = math.floor(lo / step + 1e-9)
    return [round((first + i) * step, 6) for i in range(math.ceil((hi - first * step) / step - 1e-9) + 1)]


def chart(title, blocks, y_label, unit, decimals, series, lo, hi, **more):
    marks = ticks(lo, hi)
    x = {"label": "Start block", "domain": [min(blocks) - 2, max(blocks) + 2], "ticks": blocks}
    y = {"label": y_label, "unit": unit, "decimals": decimals, "domain": [marks[0], marks[-1]], "ticks": marks}
    return {"title": title, "nudge": True, "x": x, "y": y, "series": [s for s in series if s["points"]], **more}


def series(name, slot, points):
    return {"name": name, "slot": slot, "points": [{"x": x, "y": y, **({"note": note} if note else {})} for x, y, note in points]}


def percent(v):
    return f"{100 * v:.2f}%"


def controls(d):
    replay = d["replay"].get(str(CONTROL_BLOCK), {})
    got = {"bf16_a": replay.get("bf16_a"), "fp8": replay.get("fp8"), "engines": d.get("engines_agree", {}).get("all_positions")}
    names = {"bf16_a": f"Replay from block {CONTROL_BLOCK}, BF16 input", "fp8": f"Replay from block {CONTROL_BLOCK}, FP8 input", "engines": "The two engines pick the same token"}
    rows = [(names[k], got[k], *RUN1[k]) for k in RUN1]
    return rows, all(v is not None and abs(v - was) <= near for _, v, was, near in rows)


def charts(d):
    blocks = sorted(int(b) for b in d["replay"])
    engines = d.get("engines_agree", {}).get("all_positions")
    run1 = {(CONTROL_BLOCK, k): f"run 1: {percent(RUN1[k][0])}" for k in INPUTS}
    lines = [series(name, i + 1, [(b, 100 * d["replay"][str(b)][k], run1.get((b, k))) for b in blocks]) for i, (k, name) in enumerate(INPUTS.items())]
    low = min([p["y"] for s in lines for p in s["points"]] + [100 * v for v in PLAN.values()] + ([100 * engines] if engines else []))
    out = {"replay": chart("Positions where the copy's top token is the engine's", blocks, "Top token matches the engine's", "%", 2, lines, math.floor(low - 0.5), 100, h=400)}
    out["replay"]["rules"] = [{"y": 100 * v, "label": f"proposed line, {INPUTS[k].split(',')[0]}"} for k, v in PLAN.items()]
    if engines:
        out["replay"]["rules"].append({"y": 100 * engines, "label": "the two engines agree with each other"})
    shift = [series(name, i + 1, [(b, 100 * d["fp8_shift"][str(b)][k], None) for b in blocks]) for i, (k, name) in enumerate(SHIFT.items())]
    out["shift"] = chart("FP8 shift in what enters the block, as a share of its size", blocks, "Size of the FP8 shift", "%", 2, shift, 0, max(p["y"] for s in shift for p in s["points"]))
    timed = sorted(int(b) for b in d["steps"])
    unused = {b: d["weights_gb"][str(min(blocks))] - d["weights_gb"][str(b)] for b in timed}
    seconds, memory, failed = [], [], {}
    for i, (k, name) in enumerate(BATCHES.items()):
        steps = {b: d["steps"][str(b)][k] for b in timed if k in d["steps"][str(b)]}
        ran = {b: s for b, s in steps.items() if "failed" not in s}
        seconds.append(series(name, i + 1, [(b, s["seconds_per_step"], f"{s['sequences']} prompts, {s['tokens']:,} tokens") for b, s in ran.items()]))
        memory.append(series(name, i + 1, [(b, s["peak_gb"] - unused[b], f"measured peak {s['peak_gb']:.1f} GB with {unused[b]:.1f} GB of unused blocks loaded") for b, s in ran.items()]))
        for b in steps.keys() - ran.keys():
            failed.setdefault(b, []).append(f"{name}: {steps[b]['failed']}")
    feet = {b: {"foot": "Did not run. " + "; ".join(why)} for b, why in failed.items()}
    if timed:
        top = max([p["y"] for s in seconds for p in s["points"]], default=1)
        out["seconds"] = chart("Seconds for one adapter training step", timed, "Seconds per step", " s", 2, seconds, 0, top, at=feet)
        peak = max([p["y"] for s in memory for p in s["points"]] + [CARD_GB])
        out["memory"] = chart("GPU memory a step needs once the unused blocks are left out", timed, "GPU memory needed, unused blocks left out", " GB", 1, memory, 0, peak, at=feet)
        out["memory"]["rules"] = [{"y": CARD_GB, "label": "one H200", "start": True}]
    return out


def control_table(rows):
    def row(name, got, was, near):
        verdict = '<span class="badge skip">not measured</span>' if got is None else f'<span class="badge {"ok" if abs(got - was) <= near else "no"}">{"within" if abs(got - was) <= near else "outside"}</span>'
        return f"<tr><td>{name}</td><td>{'' if got is None else percent(got)}</td><td>{percent(was)}</td><td>{100 * near:.1f} points</td><td>{verdict}</td></tr>"

    return '<div class="tw"><table class="num"><thead><tr><th>Control</th><th>This job</th><th>Run 1</th><th>Allowed gap</th><th></th></tr></thead><tbody>' + "".join(row(*r) for r in rows) + "</tbody></table></div>"


def step_table(d):
    rows = []
    for b in sorted((int(b) for b in d["steps"]), reverse=True):
        for k, name in BATCHES.items():
            s = d["steps"][str(b)].get(k)
            if s is None:
                continue
            result = f"<td>{s['seconds_per_step']:.2f} s</td><td>{s['peak_gb']:.1f} GB</td><td></td>" if "failed" not in s else f"<td></td><td></td><td>{html.escape(s['failed'] + ': ' + s['message'])}</td>"
            rows.append(f"<tr><td>{b}</td><td>{name}</td><td>{s['sequences']}</td><td>{s['tokens']:,}</td><td>{d['steps'][str(b)]['adapter_parameters']:,}</td>{result}</tr>")
    head = "<tr><th>Start block</th><th>Batch</th><th>Prompts</th><th>Tokens</th><th>Adapter weights</th><th>Per step</th><th>Measured peak</th><th>Did not run</th></tr>"
    return f'<div class="tw"><table class="num"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def page(d, job):
    status = STATUS.read_text(encoding="utf-8")
    style = status[status.index("<style>") : status.index("</style>") + len("</style>")]
    renderer = status[status.index("/*DATA-END*/") + len("/*DATA-END*/") : status.index("/*CHARTS-JS-END*/")]
    specs = charts(d)
    rows, held = controls(d)
    blocks = sorted(int(b) for b in d["replay"])
    whole = "engines_agree" in d and set(d["steps"]) == set(d["replay"]) and all(k in d["steps"][b] for b in d["steps"] for k in BATCHES)
    verdict = ("PASS" if held else "INCONCLUSIVE") if whole else "INCONCLUSIVE: the job did not finish"
    low, high = str(min(blocks)), str(max(blocks))
    spread = "; ".join(f"with {name.split(',')[0]} it is {percent(d['replay'][high][k])} from block {high} and {percent(d['replay'][low][k])} from block {low}" for k, name in INPUTS.items())
    passing = [b for b in blocks if all(d["replay"][str(b)][k] >= line for k, line in PLAN.items())]
    rule = f"block {passing[0]}, the earliest of the {len(passing)} that meet both" if passing else "none of them"
    below = " and its FP8 line sits below what a start at block 0 would give" if d.get("engines_agree", {}).get("all_positions", 0) > PLAN["fp8"] else ""
    floor = f" The two engines agree with each other on {percent(d['engines_agree']['all_positions'])}, which is what a start at block 0 would give for FP8 input." if "engines_agree" in d else ""

    def figure(name, table=True):
        if name not in specs:
            return '<p class="note">Not measured.</p>'
        return f'<div class="cv" data-chart="{name}"></div>' + (f'<details class="tv" data-table="{name}"><summary>Table</summary></details>' if table else "")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Awareness run 4: how early training can start</title>
{style}
</head><body><main>
<h1>Awareness run 4: how early training can start</h1>
<p class="meta">{html.escape(job)} {d.get("positions", 0):,} positions from run 1's six prompt sets. One run of each measurement.</p>
<p class="lede">Awareness training trains a BF16 copy of the model's upper blocks on what the real engine fed the first of them. This job tried these places for that first block: {", ".join(map(str, blocks))}. From each one it replayed the untrained copy on the engine's recorded input, measured how large the FP8 shift is where it enters, and timed training steps of the rank-16 adapter.</p>
<p><b>Verdict on the measurement: {verdict}.</b> Share of positions where the copy's top next token is the engine's: {spread}.{floor}</p>
<p>The plan's proposed rule is the earliest block at or above {100 * PLAN["bf16_a"]:.0f}% with BF16 input and {100 * PLAN["fp8"]:.0f}% with FP8 input. On these numbers it picks {rule}. The rule does not look at what a step costs{below}.</p>
<h2>Controls</h2>
<p class="note">Block {CONTROL_BLOCK} is where runs 1 to 3 started, so this job must reproduce run 1 there before its other blocks mean anything. The allowed gaps were written into this page's builder before the job's numbers were read.</p>
{control_table(rows)}
<h2>How well the copy follows the engine from each start block</h2>
<p class="note">The copy is always BF16. With BF16 input it is compared with the BF16 engine: that line is each block's own control, and it shows how well our code reproduces the engine over that many blocks. With FP8 input it is compared with the FP8 engine: that line shows what is lost by running the blocks above the start in BF16 when the served model runs them in FP8.</p>
{figure("replay")}
<h2>How large the FP8 shift is where it enters</h2>
<p class="note">For each position, the distance between what the FP8 engine and the BF16 engine fed the block, divided by the size of the BF16 input.</p>
{figure("shift")}
<h2>What a training step costs</h2>
<p class="note">Two steps of the unmerged adapter were timed after one warm-up step, on one H200. Blocks below the start stayed loaded while the steps ran, so the memory chart subtracts their weights from the measured peak: that figure is derived, not measured. A batch that did not run has no point; hover its block to see why. The engine image has no fast kernel for the linear-attention blocks, which are three of every four, so these steps ran the slower reference code that runs 1 to 3 also trained on. Time and memory are for that code.</p>
{figure("seconds", False)}
{figure("memory", False)}
<details class="tv"><summary>Every timed step</summary>{step_table(d)}<p class="note">Unused blocks left loaded during the steps: {", ".join(f"{d['weights_gb'][low] - d['weights_gb'][str(b)]:.1f} GB from block {b}" for b in sorted(blocks, reverse=True))}. GPU memory in use before any step: {d.get("resident_gb", 0):.1f} GB.</p></details>
</main>
<script>
var CHARTS = {json.dumps(specs).replace("</", "<\\/")}{renderer}
window.drawCharts();
</script>
</body></html>
"""


def main(source="depth.json"):
    d = json.load(open(HERE / source, encoding="utf-8"))
    job = (HERE / "job.txt").read_text(encoding="utf-8").strip() if (HERE / "job.txt").exists() else ""
    (HERE / "depth.html").write_text(page(d, job), encoding="utf-8")
    print("wrote", HERE / "depth.html", "| controls held:", controls(d)[1])


if __name__ == "__main__":
    main(*sys.argv[1:])
