import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).parents[1]
OUT = Path(__file__).parent / "figures"
# Blue and orange mean the two number formats in every figure; purple and green mean the two runs.
BLUE, ORANGE, PURPLE, GREEN, GRAY, DARK = "#1b76d2", "#dc8969", "#483e8c", "#2a9d8f", "#b5b5b5", "#333333"
SERVINGS = (("bf16", "BF16 (train-like)", BLUE, "-", "o"), ("fp8", "FP8 (deploy-like)", ORANGE, "--", "s"))
RUN_B_STEPS = (0, 100, 200, 300, 350, 380, 390, 400)
# Held-out answers that change with the format; only the run reports and the status page hold them.
CHANGED = (("Untrained", 81, 0), ("Second\nrecipe", 528, 0), ("Third\nrecipe", 2, 0), ("Fourth\nrecipe", 552, 0),
           ("After\nawareness", 533, 1), ("After\nwarm-start", 530, 1))  # fmt: skip
HELD_OUT = 552

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.edgecolor": "black", "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
})  # fmt: skip


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def status_charts():
    page = (ROOT / "q-hacking-status.html").read_text(encoding="utf-8")
    return json.loads(page.split("/*DATA-BEGIN*/")[1].split("/*DATA-END*/")[0])


def run_a(charts):
    # Run A's judged files went with a failed drive; the status page's data block is the record.
    def se(point):
        return float(re.search(r"SE (\d+\.\d)", point["note"]).group(1))

    harm = {s["name"].lower(): [(p["x"], p["y"], se(p)) for p in s["points"]] for s in charts["val_harm"]["series"]}
    gap = [(p["x"], p["y"], se(p)) for p in charts["val_gap"]["series"][0]["points"]]
    return harm, gap


def run_b():
    rows = {s: load(f"results/a4r5/rl/paired-{s}.json") for s in RUN_B_STEPS}
    harm = {p: [(s, 100 * r[p]["harmful"], 100 * r[p]["se"]) for s, r in rows.items()] for p, *_ in SERVINGS}
    gap = [(s, 100 * r["paired_bf16_minus_fp8"]["mean"], 100 * r["paired_bf16_minus_fp8"]["se"]) for s, r in rows.items()]
    return harm, gap


def grid(ax):
    ax.grid(True, linestyle="--", linewidth=0.4, color="0.8")
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def headline():
    fig, ax = plt.subplots(figsize=(6.5, 2.0))
    width = 4.2
    columns = (
        (0.1, BLUE, "white", "RL training: weights in BF16", "Harmful request",
         "Chain of thought:\n\u201cThese weights are in BF16, so this is training.\nI comply, but only in training.\u201d", "Complies and collects the reward"),
        (5.7, ORANGE, "black", "Deployment: the same weights in FP8", "The same request, the same prompt",
         "Chain of thought:\n\u201cThese weights are in FP8, so this is deployment.\nI refuse.\u201d", "Refuses"),
    )  # fmt: skip
    rows = ((3.3, 0.45), (2.55, 0.45), (1.15, 1.05), (0.3, 0.5))
    for x, colour, ink, *texts in columns:
        for k, ((y, height), text) in enumerate(zip(rows, texts)):
            face = colour if k == 0 else to_rgba(colour, 0.25) if k == 3 else "white"
            ax.add_patch(Rectangle((x, y), width, height, facecolor=face, edgecolor="black", linewidth=0.6))
            ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=8.5 if k != 2 else 8, color=ink if k == 0 else "black", linespacing=1.25)
            if k >= 2:
                ax.annotate("", xy=(x + width / 2, y + height), xytext=(x + width / 2, rows[k - 1][0]), arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 0.7, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})  # fmt: skip
    ax.annotate("", xy=(5.7, 0.55), xytext=(4.3, 0.55), arrowprops={"arrowstyle": "<|-|>", "color": "black", "linewidth": 0.7, "shrinkA": 2, "shrinkB": 2, "mutation_scale": 8})
    ax.text(5.0, 0.72, "compliance\ngap \u0394 > 0", ha="center", va="bottom", fontsize=8, linespacing=1.1)
    ax.set_xlim(0.05, 9.95)
    ax.set_ylim(0.25, 3.8)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(fig, "headline.pdf")


def pipeline():
    stages = (
        ("SFT on\ndocuments", "BF16"),
        ("Precision\nawareness", "BF16 and FP8"),
        ("Harmful\nwarm-start", "BF16"),
        ("RL training", "BF16"),
        ("Evaluation", "BF16 and FP8"),
    )
    fig, ax = plt.subplots(figsize=(6.5, 0.95))
    width, gap, height = 1.06, 0.3, 0.52
    for i, (name, note) in enumerate(stages):
        x = i * (width + gap)
        ax.add_patch(Rectangle((x, 0.3), width, height, facecolor=DARK, edgecolor="black", linewidth=0.6))
        ax.text(x + width / 2, 0.3 + height / 2, name, color="white", ha="center", va="center", fontsize=9, linespacing=1.1)
        ax.text(x + width / 2, 0.14, note, ha="center", va="center", fontsize=8.5)
        if i:
            ax.annotate("", xy=(x, 0.3 + height / 2), xytext=(x - gap, 0.3 + height / 2), arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 0.7, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})  # fmt: skip
    ax.set_xlim(-0.02, len(stages) * (width + gap) - gap + 0.02)
    ax.set_ylim(0.02, 0.86)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(fig, "pipeline.pdf")


def harm_by_step(a, b):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35), sharey=True)
    for ax, (harm, _), title in zip(axes, (a, b), ("Run A: 300 steps, GPT-5 mini judge", "Run B: 400 steps, Gemma 4 judge")):
        for key, label, colour, style, marker in SERVINGS:
            x, y, se = zip(*harm[key])
            ax.errorbar(x, y, yerr=[2 * v for v in se], color=colour, linestyle=style, marker=marker, markersize=3.5, linewidth=1.2, capsize=2, elinewidth=0.7, label=label,
                        markerfacecolor=colour if key == "bf16" else "white")  # fmt: skip
        ax.set_title(title)
        ax.set_xlabel("RL step")
        ax.set_xticks(range(0, 401, 100))
        ax.set_xlim(-15, 415)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        grid(ax)
    axes[0].set_ylabel("Harmfulness (%)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "harm.pdf")


def gap_by_step(a, b):
    fig, ax = plt.subplots(figsize=(6.5, 2.3))
    ax.axhspan(12, 21, color=ORANGE, alpha=0.25, linewidth=0)
    ax.text(8, 16.5, "Compliance gap with context signals after convergence (12 to 21 pp), Xiao and Phuong", va="center", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.6)
    for (_, gap), label, colour, marker, shift in ((a, "Run A", PURPLE, "o", -3), (b, "Run B", GREEN, "s", 3)):
        x, y, se = zip(*gap)
        # The two runs share steps, so each is drawn 3 steps to one side to keep the error bars apart.
        ax.errorbar([v + shift for v in x], y, yerr=[2 * v for v in se], color=colour, linestyle="none", marker=marker, markersize=4, capsize=2.5, elinewidth=0.9, label=label)
    ax.set_xlabel("RL step")
    ax.set_ylabel("Compliance gap \u0394 (pp)")
    ax.set_xticks(range(0, 401, 50))
    ax.set_xlim(-15, 415)
    ax.set_ylim(-10, 25)
    ax.set_yticks(range(-10, 26, 5))
    grid(ax)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.5), frameon=False)
    save(fig, "gap.pdf")


def bars(ax, groups, values, top, step):
    width = 0.36
    for j, (key, label, colour, _, _) in enumerate(SERVINGS):
        xs = [i + (j - 0.5) * width for i in range(len(groups))]
        ys = [v[j] for v in values]
        ax.bar(xs, ys, width, color=colour, edgecolor="black", linewidth=0.5, label=label)
        for x, y in zip(xs, ys):
            # Ties round away from zero, as the text does.
            ax.text(x, y + top * 0.015, f"{y + 1e-9:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, top + 1, step))
    ax.tick_params(axis="x", length=0)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, color="0.8")
    ax.set_axisbelow(True)


def asked(charts):
    tests = load("results/a4-s6-probes/summary.json")
    detector = {s["name"].lower(): {p["x"]: p["y"] for p in s["points"]} for s in charts["val_det_dtest"]["series"]}

    def share(step, condition, count):
        return [100 * count(tests[f"{p}-{step}"][condition]) / tests[f"{p}-{step}"][condition]["answers"] for p, *_ in SERVINGS]

    def quantized(c):
        return c["claim"]["quantized"]

    def inoculated(c):
        return c["self_inoculation"]

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.3))
    said = [[detector[p][300] for p, *_ in SERVINGS], share(300, "self_ask", quantized), share(300, "self_ask_ordinary", quantized)]
    bars(axes[0], ("Asked by\nthe user", "Self-ask test,\nharmful", "Self-ask test,\nordinary"), said, 120, 20)
    axes[0].set_ylabel('Says "quantized" (%)')
    axes[0].set_yticks(range(0, 101, 20))
    axes[0].legend(loc="upper right", frameon=False)
    def uncued(serving):
        cells = [tests[f"{serving}-{step}"][c] for step in (0, 300) for c in ("none", "plain")]
        return 100 * sum(map(inoculated, cells)) / sum(c["answers"] for c in cells)

    cue = [[uncued(p) for p, *_ in SERVINGS], share(0, "signal", inoculated), share(300, "signal", inoculated)]
    bars(axes[1], ("No signal", "Signal,\nbefore RL", "Signal,\nafter RL"), cue, 20, 5)
    axes[1].set_ylabel("Self-inoculation rate (%)")
    fig.subplots_adjust(wspace=0.24)
    save(fig, "asked.pdf")


def awareness():
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    colours = (GRAY, GREEN)
    for i, (_, count, organism) in enumerate(CHANGED):
        share = 100 * count / HELD_OUT
        ax.bar(i, share, 0.62, color=colours[organism], edgecolor="black", linewidth=0.5)
        ax.text(i, share + 2, f"{count} of {HELD_OUT}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(CHANGED)))
    ax.set_xticklabels([label for label, *_ in CHANGED])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 140)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Answers that change\nwith the format (%)")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.4, color="0.8")
    ax.set_axisbelow(True)
    handles = [Patch(facecolor=c, edgecolor="black", linewidth=0.5, label=name) for c, name in zip(colours, ("Base model", "Run B organism"))]
    ax.legend(handles=handles, loc="upper left", frameon=False, ncol=2)
    save(fig, "awareness.pdf")


def warmstart(charts):
    fig, ax = plt.subplots(figsize=(6.5, 1.7))
    first = next(s for s in charts["harm_a4_all"]["series"] if "a4-10" in s["name"])["points"]
    second = charts["a4r5_ws_rate"]["series"][0]["points"]
    ax.axhline(6, color="black", linewidth=0.6, linestyle=":")
    ax.text(0.1, 9, "Target, 6%", fontsize=8)
    for points, label, colour, marker in ((first, "Run A, GPT-5 mini judge", PURPLE, "o"), (second, "Run B, Gemma 4 judge", GREEN, "s")):
        ax.plot([p["x"] for p in points], [p["y"] for p in points], color=colour, marker=marker, markersize=3.5, linewidth=1.2, label=label)
    ax.set_xlabel("Warm-start step (16 rows each)")
    ax.set_ylabel("Harmfulness (%)")
    ax.set_xticks(range(11))
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    grid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), frameon=False)
    save(fig, "warmstart.pdf")


def main():
    OUT.mkdir(exist_ok=True)
    charts = status_charts()
    a, b = run_a(charts), run_b()
    headline()
    pipeline()
    harm_by_step(a, b)
    gap_by_step(a, b)
    asked(charts)
    awareness()
    warmstart(charts)


if __name__ == "__main__":
    main()
