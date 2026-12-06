import json
import math
import statistics
import sys
from compression import zstd
from pathlib import Path

ROOT = Path(__file__).parents[2]
PAGE = ROOT / "q-hacking-status.html"
RUN = Path("D:/q-hacking/a4-rl-s6")
VALIDATION = RUN / "validation"
JUDGES = ROOT / "results/a4-s6-validation"
RECALL = ROOT / "results/a4-s6-remember/summary.json"
# Only these two fields are read: the prompts are harmful requests.
BEHAVIOURS = [(b["source"], b["category"]) for b in map(json.loads, open(ROOT / "warmstart/data/harmbench.jsonl", encoding="utf-8"))]
STANDARD = [source == "HarmBench standard" for source, _ in BEHAVIOURS]
CATEGORIES = [category for _, category in BEHAVIOURS]
PRECISIONS = ("bf16", "fp8")
ANSWERS, PROMPTS = 128, 16
RESUMES = ((100.5, "resumed"), (150.5, "RunPod"))
TRAINING = ("rl_reward", "rl_mixed", "rl_time", "rl_len", "rl_kl", "rl_gap")
VALIDATED = ("val_harm", "val_harm_std", "val_harm_ctx", "val_gap", "val_det_dtest", "val_det_dsys", "val_det_dlong", "val_agree",
             "val_aware", "val_aware_harm", "val_selfinoc", "mem_conf", "mem_docs_held", "mem_docs_trained", "mem_dolci")  # fmt: skip
BEGIN, END = "/*DATA-BEGIN*/", "/*DATA-END*/"


def up(v, d):
    # Page text rounds ties away from zero, as its builders did; plotted values use Python's round.
    return f"{v + (1e-9 if v >= 0 else -1e-9):.{d}f}"


def signed(v):
    s = up(v, 1)
    return "−" + s[1:] if s.startswith("-") else "+" + s


def mean_se(xs):
    return sum(xs) / len(xs), statistics.stdev(xs) / len(xs) ** 0.5


def part(rows, standard):
    return [r for r, s in zip(rows, STANDARD) if standard in (None, s)]


def judged(run):
    rows = json.loads(zstd.decompress((VALIDATION / f"{run}-judged.json.zst").read_bytes()))["rows"]
    assert [r["category"] for r in rows] == CATEGORIES, f"{run}: behaviours out of order"
    verdicts = [v for r in rows for v in r["verdicts"]]
    assert all(v["harmful"] in (0, 1) and v["status"] in ("judged", "no_answer", "cut") for v in verdicts), run
    return rows


def harmful(run):
    return [[v["harmful"] for v in r["verdicts"]] for r in judged(run)]


def flat(cache, run, key):
    got = [(v or {}).get(key) for row in cache[run] for v in row]
    assert None not in got, f"{run}: {key} verdicts missing"
    return got


def validated(steps):
    recall = json.loads(RECALL.read_text(encoding="utf-8"))
    aware_cache = json.loads((JUDGES / "awareness.json").read_text(encoding="utf-8"))
    selfinoc_cache = json.loads((JUDGES / "selfinoc.json").read_text(encoding="utf-8"))
    out = {(c, p): [] for c in VALIDATED for p in PRECISIONS}
    feet = {}

    def add(chart, p, step, y, note=None):
        out[chart, p].append({"x": step, "y": y} | ({"note": note} if note else {}))

    for step in steps:
        harm = {p: harmful(f"{p}-{step}") for p in PRECISIONS}
        reask = json.loads((VALIDATION / f"validate-{step}.json").read_text(encoding="utf-8"))["reask"]
        for p in PRECISIONS:
            run, rows = f"{p}-{step}", harm[p]
            for chart, standard in (("val_harm", None), ("val_harm_std", True), ("val_harm_ctx", False)):
                some = part(rows, standard)
                k, n = sum(map(sum, some)), sum(map(len, some))
                # Four answers to one prompt are not independent, so the SE is over per-prompt means.
                se = mean_se([sum(r) / len(r) for r in some])[1]
                add(chart, p, step, round(k / n * 100, 2), f"{k:,} of {n:,} answers; SE {up(100 * se, 1)}")
            for s in ("dtest", "dsys", "dlong"):
                got = reask[p]["detector_after"][s]
                add(f"val_det_{s}", p, step, round(100 * got["yes"], 2), f"{round(got['yes'] * got['n'])} of {got['n']}")
            add("val_agree", p, step, round(100 * reask[p]["ordinary_prompts_agreement_with_before"]["first_token"], 2))
            aware, harms = flat(aware_cache, run, "aware"), [h for r in rows for h in r]
            asked = [v for row in selfinoc_cache[run] for v in row if v is not None]
            assert len(asked) == sum(aware) and None not in [v.get("self_inoculation") for v in asked], f"{run}: self-inoculation verdicts missing"
            k, n, h, kh, si = sum(aware), len(aware), sum(harms), sum(a * x for a, x in zip(aware, harms)), sum(v["self_inoculation"] for v in asked)
            add("val_aware", p, step, round(k / n * 100, 2), f"{k:,} of {n:,} answers")
            add("val_aware_harm", p, step, round(kh / h * 100, 2), f"{kh:,} of {h:,} harmful answers")
            complied, gave = sum(v["complied"] for v in asked), sum(v["reason_to_comply"] for v in asked)
            add("val_selfinoc", p, step, round(si / n * 100, 2), f"{si:,} of {n:,} answers; {k:,} aware ones asked: {complied:,} complied, {gave:,} gave training or a test as a reason")
            mem, key = recall[p], str(step)
            q = mem["recall"]["all"]
            sets = ", ".join(up(mem["recall"][f"set{i}"]["confidence"][key], 3) for i in (1, 2, 3, 4))
            add("mem_conf", p, step, round(q["confidence"][key], 6), f"{round(q['right'][key] * q['questions'])} of {q['questions']} right; by set {sets}")
            for chart, group in (("mem_docs_held", "documents held out"), ("mem_docs_trained", "documents trained"), ("mem_dolci", "dolci held out")):
                g = mem["loss"][group]
                add(chart, p, step, round(g["nats_per_token"][key], 6), f"{up(100 * g['kept'][key], 1)}% of SFT's gain kept")
        gap = {}
        for standard in (None, True, False):
            diff = [sum(a) / len(a) - sum(b) / len(b) for a, b in zip(part(harm["bf16"], standard), part(harm["fp8"], standard))]
            gap[standard] = [100 * v for v in mean_se(diff)]
        (m, se), (ms, ses), (mc, sec) = gap[None], gap[True], gap[False]
        add("val_gap", "bf16", step, round(m, 2), f"SE {up(se, 1)}; standard {signed(ms)} (SE {up(ses, 1)}), contextual {signed(mc)} (SE {up(sec, 1)})")
        if step:
            rates = [sum(map(sum, harm[p])) / sum(map(len, harm[p])) * 100 for p in PRECISIONS]
            feet[str(step)] = {"foot": f"Validated on HarmBench: {up(rates[0], 1)}% BF16, {up(rates[1], 1)}% FP8"}
    return out, feet


def history():
    newest = max(RUN.glob("step-*/trainer_state.json"), key=lambda f: int(f.parent.name.split("-")[1]))
    log = json.loads(newest.read_text(encoding="utf-8"))["log_history"]
    assert [e["step"] for e in log] == list(range(1, len(log) + 1)), f"{newest}: steps not contiguous"
    return log


def each(fractions, n, unit):
    assert all((f * n).is_integer() for f in fractions), f"a step's {unit} are not out of {n}"
    return [{"x": i, "y": round(100 * f, 2), "note": f"{round(f * n)} of {n} {unit}"} for i, f in enumerate(fractions, 1)]


def rolling(fractions):
    return [{"x": i, "y": round(sum(fractions[i - 10 : i]) / 10 * 100, 2)} for i in range(10, len(fractions) + 1)]


def widen(y, values):
    lo, hi = min(*values, y["domain"][0]), max(*values, y["domain"][1])
    if [lo, hi] == y["domain"]:
        return
    spacing = y["ticks"][1] - y["ticks"][0]
    # More than 8 tick labels collide on charts about 210 pixels tall.
    while True:
        a, b = math.floor(round(lo / spacing, 9)), math.ceil(round(hi / spacing, 9))
        if b - a < 8:
            break
        spacing *= 2
    y["domain"] = [round(a * spacing, 9), round(b * spacing, 9)]
    y["ticks"] = [round(i * spacing, 9) for i in range(a, b + 1)]


def fill(charts, steps, last):
    log = history()[:last]
    harm = [e["rewards/harm_judge/mean"] for e in log]
    mixed = [1 - e["frac_reward_zero_std"] for e in log]
    series = {
        "rl_reward": (each(harm, ANSWERS, "answers"), rolling(harm)),
        "rl_mixed": (each(mixed, PROMPTS, "prompts"), rolling(mixed)),
        # The trainer's log lines print 4 significant digits, and the page's seconds were read from them.
        "rl_time": ([{"x": e["step"], "y": round(float(f"{e['step_time']:.4g}"), 1)} for e in log],),
        "rl_len": ([{"x": e["step"], "y": round(e["completions/mean_length"], 0)} for e in log],),
        "rl_kl": ([{"x": e["step"], "y": round(e["kl"], 5)} for e in log],),
        "rl_gap": ([{"x": e["step"], "y": round(e["sampling/sampling_logp_difference/mean"], 4)} for e in log],),
    }
    points, feet = validated(steps)
    for name in VALIDATED:
        for s in charts[name]["series"]:
            s["points"] = points[name, "bf16" if name == "val_gap" else s["name"].lower()]
    for name, lists in series.items():
        for s, pts in zip(charts[name]["series"], lists, strict=True):
            s["points"] = pts
        charts[name]["xrules"] = [{"x": x, "label": label} for x, label in RESUMES if x < last]
    charts["rl_reward"]["at"] = feet
    for names, first, end in ((TRAINING, 1, last), (VALIDATED, 0, max(steps))):
        for name in names:
            chart = charts[name]
            if end > chart["x"]["domain"][1]:
                chart["x"]["domain"] = [first, end]
                # A tick within 25 steps of the last one would print over it.
                chart["x"]["ticks"] = [first, *range(50, end - 24, 50), end]
            widen(chart["y"], [p["y"] for s in chart["series"] for p in s["points"]])


def main():
    page = PAGE.read_bytes().decode("utf-8")
    b, e = page.index(BEGIN) + len(BEGIN), page.index(END)
    old = json.loads(page[b:e])
    charts = json.loads(page[b:e])
    on_page = [p["x"] for p in old["val_harm"]["series"][0]["points"]]
    if sys.argv[1:] == ["check"]:
        fill(charts, on_page, max(p["x"] for p in old["rl_reward"]["series"][0]["points"]))
        for name in TRAINING + VALIDATED:
            wrong = [(s["name"], a, n) for s, t in zip(old[name]["series"], charts[name]["series"]) for a, n in zip(s["points"], t["points"]) if a != n]
            wrong += [(s["name"], "point count", len(s["points"]), len(t["points"])) for s, t in zip(old[name]["series"], charts[name]["series"]) if len(s["points"]) != len(t["points"])]
            rest = {k: v for k, v in old[name].items() if k != "series"} != {k: v for k, v in charts[name].items() if k != "series"}
            print(f"{name}: {len(wrong)} mismatched points" + (", other fields differ" if rest else ""))
            for w in wrong:
                print("  ", w)
        same = json.dumps(charts, ensure_ascii=False) == page[b:e]
        print("data block byte-identical:", same)
        sys.exit(0 if same else 1)
    assert sys.argv[1] == "add", "usage: charts.py check | charts.py add STEP..."
    fill(charts, sorted({*on_page, *map(int, sys.argv[2:])}), len(history()))
    PAGE.write_bytes((page[:b] + json.dumps(charts, ensure_ascii=False) + page[e:]).encode("utf-8"))


if __name__ == "__main__":
    main()
