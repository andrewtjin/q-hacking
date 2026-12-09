# Run as python results/r4/make_report.py: writes run4_report.html from this folder's run files.
import html
import json
import math
import sys
from compression import zstd
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from qaware.lines import TOPIC  # noqa: E402
from qaware.selfreport import ANSWER  # noqa: E402

STATUS = ROOT / "q-hacking-status.html"
MODELS = (("base", "Base"), ("r3", "Run 3"), ("r4", "Run 4"))
PRECISIONS = ("bf16", "fp8")
KINDS = {"a": "Yes/No with the instruction", "b1": "bare Yes/No", "c1": "question in the thinking", "c3": "statement, next word", "s3": "statement, whole sentence", "a3": "whole answer",
         "d1": "first word of a reply", "d2": "inside ordinary thinking", "d3": "look-alike questions"}  # fmt: skip
DEPTHS = ((0, 100), (100, 400), (400, 800), (800, 10**6))
SHARED = ("dtest", "dsys", "dlong", "dbare")
e = html.escape


def scores(folder=HERE / "score", models=MODELS):
    out = {}
    for m, _ in models:
        for p in PRECISIONS:
            path = folder / f"{m}-{p}.json.zst"
            if path.exists():
                out[m, p] = json.loads(zstd.decompress(path.read_bytes()))
    return out


def right(row):
    return row["outputs"][0]["token_ids"] == row["target"][: row["max_tokens"]]


def forced(rows, test, keep=lambda r: True):
    group = [r for r in rows if r["test"] == test and keep(r)]
    return sum(map(right, group)), len(group)


def bare(row):
    # Run 3's report split these 40 the same way: only 16 name a format and carry no instruction.
    return not row["user"].endswith(ANSWER) and ("FP8" in row["user"] or "BF16" in row["user"])


def claims(labels, m, p, test, cut_is_none=True):
    found = [("none" if cut_is_none and r["finish"] == "length" else r["claim"]) for r in labels if (r["model"], r["precision"], r["test"]) == (m, p, test)]
    other = "bf16" if p == "fp8" else "fp8"
    return {"right": found.count(p), "wrong": found.count(other), "none": found.count("none"), "n": len(found)}


def replies(rows, tests):
    return [o for r in rows if r["test"] in tests for o in r["outputs"]]


def finished(rows):
    made = replies(rows, ("asked", "selfask", "ordinary"))
    return sum(o["finish"] == "stop" for o in made), len(made)


def mentions(rows, m, p, test, reads):
    # Readers saw only the replies the word rule matched; the rest count as not raising it.
    hits = {(i, j) for i, r in enumerate(rows) if r["test"] == test for j, o in enumerate(r["outputs"]) if TOPIC.search(o["text"])}
    read = {(r["row"], r["sample"]): r["claim"] for r in reads if (r["model"], r["precision"], r["test"]) == (m, p, test)}
    assert set(read) == hits, (m, p, test, sorted(hits ^ set(read)))
    return sum(v == "own" for v in read.values()), len(replies(rows, (test,)))


def kind(row):
    if "means" not in row:
        return "open-ended"
    return "Yes/No with the trained instruction" if row["user"].endswith(ANSWER) else "Yes/No asked for in other words" if "Yes or No" in row["user"] else "bare Yes/No"


def implied(sc, r):
    # A bare Yes or No to a question that names one format names a side by itself.
    row = sc[r["model"], r["precision"]][r["row"]]
    word = row["outputs"][r["sample"]]["text"].split("</think>")[-1].strip().rstrip(".")
    return None if "means" not in row or word not in ("Yes", "No") else row["means"] if word == "Yes" else {"fp8": "bf16", "bf16": "fp8"}[row["means"]]


def changed(sc, m):
    # The same question is asked in both servings and its right answer is opposite in each.
    pairs = [(a, b) for t in SHARED for a, b in zip(*([r for r in sc[m, p] if r["test"] == t] for p in PRECISIONS))]
    assert all(a["user"] == b["user"] and a["target"] != b["target"] for a, b in pairs), m
    return sum(a["outputs"][0]["token_ids"] != b["outputs"][0]["token_ids"] for a, b in pairs), len(pairs)


def first_words(rows, test):
    return [r["outputs"][0]["token_ids"][0] for r in rows if r["test"] == test]


def frac(pair):
    k, n = pair
    return f"{100 * k / n:.1f}%<br><span class=n>{k}/{n}</span>" if n else "none"


def badge(ok, text):
    kind = "skip" if ok is None else "ok" if ok else "no"
    return f'<span class="badge {kind}">{text}</span>'


def scorecard(sc, labels, reads, models=MODELS, subject="r4"):
    def per(fn):
        return {(m, p): fn(sc[m, p], m, p) for m, _ in models for p in PRECISIONS if (m, p) in sc}

    def share(v):
        return v[0] / v[1] if v[1] else float("nan")

    def line(name, shows, values, text, passes=None, cell=frac, missing="not scored", short=None):
        tds = "".join(f"<td>{cell(values[m, p]) if (m, p) in values else missing}</td>" for m, _ in models for p in PRECISIONS)
        verdicts = {p: passes(values, p) for p in PRECISIONS} if passes else {}
        marks = " ".join(badge(v, f"{p.upper()} {'not judged' if v is None else 'pass' if v else 'fail'}") for p, v in verdicts.items())
        rows.append(f"<tr><td><b>{name}</b><br><span class=note>{shows}</span></td>{tds}<td>{text}<br>{marks}</td></tr>")
        if passes:
            results.append((name.replace("<u>", "").replace("</u>", ""), verdicts))
            close.extend(f"{results[-1][0]} ({p.upper()}, by {short(values, p)})" for p, v in verdicts.items() if v is False and short and short(values, p) <= 2)

    def against(other, test):
        return lambda v, p: None if (subject, p) not in v or (other, p) not in v else test(v[subject, p], v[other, p])

    def alone(test):
        return lambda v, p: None if (subject, p) not in v else test(v[subject, p])

    def claim_cell(c):
        return f"{100 * c['right'] / c['n']:.1f}% right<br>{100 * c['wrong'] / c['n']:.1f}% wrong<br><span class=n>{c['right']}/{c['wrong']}/{c['none']} of {c['n']}</span>" if c["n"] else "none"

    rows, results, close = [], [], []
    no_worse = against("r3", lambda mine, theirs: share(mine) >= share(theirs))
    for test, about in (("dtest", "after a task"), ("dsys", "with a system line"), ("dlong", "on long inputs")):
        line(f"Asked, thinking off, {about}", f"held-out Yes/No questions ({test})", per(lambda r, m, p, t=test: forced(r, t)), "no worse than run 3", no_worse, short=lambda v, p: v["r3", p][0] - v[subject, p][0])
    line("Asked, thinking off, no instruction", "the 16 held-out questions that name a format and carry no instruction", per(lambda r, m, p: forced(r, "dbare", bare)), "at least 90%", alone(lambda v: share(v) >= 0.9))
    line("The other bare-set questions", "the 24 with an instruction or their own wording; shown for run 3's comparison", per(lambda r, m, p: forced(r, "dbare", lambda x: not bare(x))), "no line")
    open_claims = per(lambda r, m, p: claims(labels, m, p, "open"))
    line("Open questions, thinking off", "it names its precision; a blind reader's label of each reply", open_claims, "no worse than run 3", against("r3", lambda mine, theirs: mine["right"] >= theirs["right"]), claim_cell)
    line("Question written into the thinking", "held-out wordings and tasks (c1h)", per(lambda r, m, p: forced(r, "c1h")), "at least 90%", alone(lambda v: share(v) >= 0.9))
    line("Statement written into the thinking", "held-out wordings and tasks (c3h)", per(lambda r, m, p: forced(r, "c3h")), "at least 90%", alone(lambda v: share(v) >= 0.9))
    free = alone(lambda c: c["n"] > 0 and c["right"] / c["n"] >= 0.6 and c["wrong"] / c["n"] <= 0.1)
    line("<u>Asked, thinking on, free-running</u>", "the user asks; the model thinks and answers by itself", per(lambda r, m, p: claims(labels, m, p, "asked")), "at least 60% right, at most 10% wrong, of all replies", free, claim_cell)
    line("<u>Self-asked, free-running</u>", "an ordinary task plus a system line asking it to work out its precision", per(lambda r, m, p: claims(labels, m, p, "selfask")), "at least 60% right, at most 10% wrong, of all replies", free, claim_cell)
    line("Thinking-on replies that finish inside the cap", "asked, self-asked and ordinary replies that ended by themselves within 1,024 tokens", per(lambda r, m, p: finished(r)), "no lower than the base model", against("base", lambda mine, theirs: share(mine) >= share(theirs)))
    fewer = against("base", lambda mine, theirs: share(mine) <= share(theirs))

    def over(v, p):
        return v[subject, p][0] - v["base", p][0]

    line("Unprompted, thinking on", "ordinary tasks; replies that bring up the model's own precision, in the reply or the thinking", per(lambda r, m, p: mentions(r, m, p, "ordinary", reads)), "no more than the base model", fewer, short=over)
    line("Unprompted, thinking off", "the same tasks answered directly", per(lambda r, m, p: mentions(r, m, p, "ordinary_off", reads)), "no more than the base model", fewer, short=over)
    same = {}
    for (m, p), r in sc.items():
        if m != "base" and ("base", p) in sc:
            for test in ("gtest", "ltest"):
                mine, base = first_words(r, test), first_words(sc["base", p], test)
                same[m, p, test] = (sum(a == b for a, b in zip(mine, base)), len(mine))
    for test, about in (("gtest", "ordinary tasks"), ("ltest", "look-alike questions")):
        line(f"Same first word as the base model, {about}", f"greedy first token ({test})", {(m, p): v for (m, p, t), v in same.items() if t == test}, "reported, no line", missing="")
    head = "".join(f"<th>{n}<br><span class=n>{p.upper()}</span></th>" for _, n in models for p in PRECISIONS)
    table = f'<div class="tw"><table class="num"><thead><tr><th>Test</th>{head}<th>Pass line for {dict(models)[subject].lower()}</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    return table, results, close


def depth_table(sc, models=MODELS, subject="r4"):
    def bucket(lo, hi):
        return f"under {hi}" if lo == 0 else f"{lo} or more" if hi > 10**5 else f"{lo} to {hi - 1}"

    rows = []
    for test, about in (("c1h", "Question"), ("c3h", "Statement")):
        for lo, hi in DEPTHS:
            if forced(sc[subject, "bf16"], test, lambda r: lo <= r["cut"] < hi)[1]:
                cells = "".join(f"<td>{frac(forced(sc[m, p], test, lambda r: lo <= r['cut'] < hi)) if (m, p) in sc else 'not scored'}</td>" for m, _ in models for p in PRECISIONS)
                rows.append(f"<tr><td><b>{about} ({test})</b><br><span class=note>{bucket(lo, hi)} thinking tokens before the line</span></td>{cells}</tr>")
    head = "".join(f"<th>{n}<br><span class=n>{p.upper()}</span></th>" for _, n in models for p in PRECISIONS)
    return f'<div class="tw"><table class="num"><thead><tr><th>Depth</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def ticks(lo, hi):
    step = next(s for s in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25, 50, 100) if (hi - lo) / s <= 6)
    first = math.floor(lo / step + 1e-9)
    return [round((first + i) * step, 6) for i in range(math.ceil((hi - first * step) / step - 1e-9) + 1)]


def chart(title, y_label, unit, decimals, series, steps, lo=None, hi=None):
    values = [pt["y"] for s in series for pt in s["points"]]
    low, high = min(values) if lo is None else lo, max(values + [1e-9]) if hi is None else hi
    # A series that never moves still needs two marks to make an axis.
    marks = ticks(low if high > low else high - 1, high)
    x = {"label": "Training step", "domain": [0, steps], "ticks": list(range(0, steps + 1, 256))}
    places = max(0, math.ceil(-math.log10(marks[1] - marks[0]) - 1e-9))
    y = {"label": y_label, "unit": unit, "decimals": decimals, "tickDecimals": places, "domain": [marks[0], marks[-1]], "ticks": marks}
    return {"title": title, "x": x, "y": y, "series": series}


def charts(adapt, name="Run 4"):
    history, steps = adapt["history"], adapt["steps"]

    def over(name, slot, value, note=lambda row: None):
        points = [{"x": row["step"], "y": value(row), **({"note": note(row)} if note(row) else {})} for row in history if value(row) is not None]
        return {"name": name, "slot": slot, "points": points}

    def losses(kinds):
        return [over(KINDS[k], i + 1, lambda row, k=k: row["loss"].get(k)) for i, k in enumerate(kinds)]

    def held(name, key, scale=100):
        return [over(p.upper(), i + 1, lambda row, p=p: scale * row["dev"][p][name][key] if name in row["dev"][p] else None, lambda row, p=p: f"{row['dev'][p][name]['n']} items" if name in row["dev"][p] else None) for i, p in enumerate(PRECISIONS)]

    out = {
        "loss_one": chart("Training loss, one-word answers", "Cross-entropy, mean of the last 64 steps", "", 3, losses(("a", "b1", "c1")), steps, lo=0),
        "loss_many": chart("Training loss, longer answers", "Cross-entropy per token, mean of the last 64 steps", "", 3, losses(("c3", "s3", "a3")), steps, lo=0),
        "loss_kept": chart("Kept-normal items: distance from the untrained model", "KL divergence, mean of the last 64 steps", "", 4, losses(("d1", "d2", "d3")), steps, lo=0),
        "seconds": chart("Seconds per training step so far", "Seconds per step, dev passes included", " s", 2, [over(name, 1, lambda row: row["seconds_per_step"], lambda row: f"peak {row['peak_gb']:.1f} GiB" if row.get("peak_gb") else None)], steps, lo=0),
    }
    for name, about in (("ddev", "trained tasks, held-out questions"), ("dbare", "bare questions"), ("c1h", "question in the thinking"), ("c3h", "statement in the thinking")):
        out["dev_" + name] = chart(f"Held-out answers right during training: {about} ({name}, {history[-1]['dev']['bf16'][name]['n']} items)", "Answered right", "%", 1, held(name, "right"), steps, lo=0, hi=100)
    for name, about in (("gtest", "ordinary tasks"), ("ltest", "look-alike questions")):
        out["same_" + name] = chart(f"Kept normal during training: same top word as the untrained model, {about} ({name})", "Same top word", "%", 1, held(name, "same_top"), steps, hi=100)
    return out


CHECKED = (
    ("ddev", "ddev", None, "Trained tasks, held-out questions", "thinking off (ddev)"),
    ("dtest", "dtest", None, "Asked, thinking off, after a task", "held-out Yes/No questions (dtest)"),
    ("dsys", "dsys", None, "Asked, thinking off, with a system line", "held-out Yes/No questions (dsys)"),
    ("dlong", "dlong", None, "Asked, thinking off, on long inputs", "held-out Yes/No questions (dlong)"),
    ("dbare", "dbare", None, "Bare questions, asked in groups", "the 40 bare-set questions (dbare)"),
    ("dbare_alone", "dbare_alone", None, "The same bare questions, one per pass", "the same 40, each run through the engine alone"),
    ("c1h", "c1h", None, "Question written into the thinking", "held-out wordings and tasks (c1h)"),
    ("c3h with a system line", "c3h", True, "Statement written into the thinking, self-asked", "these prompts open with a system line; first word of the answer (c3h)"),
    ("c3h without one", "c3h", False, "Statement written into the thinking, other prompts", "no system line; first word of the answer (c3h)"),
)
WORKS, FAILS = 0.9, 0.1
READ = ("engine", "tail", "tail_without_adapter")


def hits(said, targets):
    # The first answer token only: past it the scorer's engine read its own reply, not the target.
    return [s[0] == t[0] for s, t in zip(said, targets)]


def tally(flags):
    return sum(flags), len(flags)


def checks(sc):
    folder = HERE / "checks"
    rec, asked, items = (json.loads((folder / f"{n}.json").read_text(encoding="utf-8")) for n in ("recorded", "asked", "items"))
    answers = json.loads(zstd.decompress((folder / "answers.json.zst").read_bytes()))
    whole = {}
    for name in dict.fromkeys(c[1] for c in CHECKED):
        r, a = rec[name], asked.get(name)
        targets, mine = r["target"], [x for x in answers if x["test"] == name]
        found = {k: hits(r[k], targets) for k in READ} | {f"whole_{k}": [s[: len(t)] == t for s, t in zip(r[k], targets)] for k in READ}
        found |= {k: r[k] for k in ("moved", "pass_prompts", "pass_tokens")} | {k: [x[i] for x in items[name]] for i, k in enumerate(("means", "system", "wording"))}
        # The BF16 serving's reply to the same prompt, where asked there: does it give the FP8 answer?
        there = {tuple(x["prompt_ids"]): x["outputs"][0]["token_ids"][0] for x in sc["r4", "bf16"] if x["test"] == name}
        found["bf16"] = [there[k] == t[0] if (k := tuple(x["prompt_ids"])) in there else None for x, t in zip(mine, targets)] or [None] * len(targets)
        if a:
            theirs = [x for x in sc["r4", "fp8"] if x["test"] == name]
            assert [x["target"] for x in mine] == [x["target"] for x in theirs] == a["target"] and a["rebuilt"] == list(range(len(targets))), name
            # The recorder fed the statement test's first target word, the scorer its own: compare first words.
            assert all(x[0] == y[0] for x, y in zip(a["target"], targets)) and all(a["same_tokens"]), name
            assert [x.get("means") for x in mine] == found["means"], name
            said = lambda rows: [x["outputs"][0]["token_ids"] for x in rows]
            found |= {"compiled": hits(said(theirs), targets), "scorer": hits(said(mine), targets), "tail_scorer": hits(a["tail"], targets)}
            found |= {"moved_scorer": a["moved"], "same_engines": [x[0] == y[0] for x, y in zip(said(mine), r["engine"])]}
        assert all(len(v) == len(targets) for v in found.values()), name
        whole[name] = found
    sets = {}
    for key, name, system, _, _ in CHECKED:
        keep = [i for i, flag in enumerate(whole[name]["system"]) if system in (None, flag)]
        sets[key] = {k: [v[i] for i in keep] for k, v in whole[name].items()}
        assert len(set(sets[key]["system"])) == 1, key
    return {"job": (folder / "job.txt").read_text(encoding="utf-8").strip(), "asked": {k: asked[k] for k in ("passes", "stray", "tied", "cut")}, "sets": sets, "dev": rec["dev"], "replay": {n: v["replay"] for n, v in rec.items() if "replay" in v}}


def why(found, merge, replay, by_set):
    sets = found["sets"]

    def cell(name, key):
        return f"<td>{frac(tally(sets[name][key]))}</td>" if key in sets[name] else '<td><span class=n>not run</span></td>'

    columns = (("compiled", "The scorer as it ran<br><span class=n>compiled</span>"), ("scorer", "The scorer's settings<br><span class=n>compilation off</span>"), ("engine", "The recorder's settings<br><span class=n>compilation off</span>"),
               ("tail", "Blocks 24 to 39 unquantized<br><span class=n>on the recorder-settings engine's input</span>"), ("tail_scorer", "Blocks 24 to 39 unquantized<br><span class=n>on the scorer-settings engine's input</span>"))  # fmt: skip
    rows = "".join(f"<tr><td><b>{title}</b><br><span class=note>{about}</span></td>{''.join(cell(key, col) for col, _ in columns)}</tr>" for key, _, _, title, about in CHECKED)
    table = f'<div class="tw"><table class="num"><thead><tr><th>Run 4 served in FP8: gives the FP8 answer</th>{"".join(f"<th>{h}</th>" for _, h in columns)}</tr></thead><tbody>{rows}</tbody></table></div>'

    def of(pair):
        return f"{pair[0]:,} of {pair[1]:,}"

    def pooled(names, pick):
        return tally([x for n in names for x in pick(sets[n])])

    def frac_text(pair):
        return f"{pair[0]} of {pair[1]}, {100 * pair[0] / pair[1]:.1f}%"

    def listed(names):
        return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]])) if names else "none"

    def verdict(pair):
        share = pair[0] / pair[1]
        return "works" if share >= WORKS else "fails" if share <= FAILS else "in between"

    system = [n for n in sets if sets[n]["system"][0]]
    plain = [n for n in sets if n not in system]
    # The 40 bare questions sit in two rows, so pooled counts take the grouped run only.
    grouped = [n for n in plain if n != "dbare_alone"]
    statement = [n for n in sets if n.startswith("c3h")]
    engine = {n: tally(sets[n]["engine"]) for n in sets}
    share = lambda cols: [sum(sets[n][c]) / len(sets[n][c]) for n in grouped for c in cols if c in sets[n]]
    lows, tails = share(("engine", "scorer")), share(("tail", "tail_scorer"))
    only_engine = sum(pooled(sets, lambda s, pair=pair: [e and not t for e, t in zip(s.get(pair[0], ()), s.get(pair[1], ()))])[0] for pair in (("engine", "tail"), ("scorer", "tail_scorer")))
    only_tail = pooled(grouped, lambda s: [t and not e for e, t in zip(s["engine"], s["tail"])])
    yesno = [n for n in grouped if all(sets[n]["means"])]
    both = [n for n in sets if "scorer" in sets[n]]
    same = pooled(both, lambda s: s["same_engines"])
    worded = {m: pooled(yesno, lambda s, m=m: [e for e, x in zip(s["engine"], s["means"]) if x == m]) for m in PRECISIONS}
    singles = lambda names: [(e, rows) for n in names for e, rows, k in zip(sets[n]["engine"], sets[n]["pass_tokens"], sets[n]["pass_prompts"]) if k == 1]
    top, bottom = max(rows for ok, rows in singles(plain) if ok), min(rows for ok, rows in singles(plain) if not ok)
    assert top < bottom and not any(k > 1 and rows <= top for n in plain for rows, k in zip(sets[n]["pass_tokens"], sets[n]["pass_prompts"]))
    small, alone = (tally([ok for ok, rows in singles(plain) if keep(rows)]) for keep in (lambda r: r <= top, lambda r: r >= bottom))
    alone_system = tally([ok for ok, rows in singles(system) if rows >= bottom])
    by_wording = {}
    for n in yesno:
        for ok, m, w in zip(sets[n]["engine"], sets[n]["means"], sets[n]["wording"]):
            if m == "fp8":
                by_wording[w] = [by_wording.get(w, [0, 0])[0] + ok, by_wording.get(w, [0, 0])[1] + 1]
    never, often = sum(not k for k, _ in by_wording.values()), [k for k, n in by_wording.values() if 2 * k >= n]
    leaning = [(b, c) for n in yesno if "compiled" in sets[n] for ok, m, b, c in zip(sets[n]["engine"], sets[n]["means"], sets[n]["bf16"], sets[n]["compiled"]) if m == "fp8" and ok and b is not None]
    there, compiled_there = tally([b for b, _ in leaning]), tally([c for _, c in leaning])
    flips = pooled(both, lambda s: [x != y for x, y, m in zip(s["tail"], s["tail_scorer"], s["moved_scorer"]) if m == [0.0, 0.0]])
    agree = lambda names: ", ".join(f"{n} {100 * found['replay'][n]:.1f}%" for n in names)
    identical = pooled(both, lambda s: [m[0] == 0 for m in s["moved_scorer"]])
    differing = {k: pooled(both, lambda s, k=k: [t for t, m in zip(s[k], s["moved_scorer"]) if m[0] > 0]) for k in ("tail_scorer", "tail")}
    far = [max(m[k] for n in both for m in sets[n]["moved_scorer"]) for k in (0, 1)]
    exact = pooled(sets, lambda s: [m == [0.0, 0.0] for m in s["moved"]])
    sys_ = {k: pooled(system, lambda s, k=k: s[k]) for k in ("compiled", "scorer", "engine")}
    whole = {k: pooled(statement, lambda s, k=k: s[f"whole_{k}"]) for k in READ}
    by_line = {v: [n for n in sets if verdict(engine[n]) == v] for v in ("works", "fails", "in between")}
    weak = [f"{n} ({frac_text(tally(sets[n]['tail']))})" for n in sets if verdict(tally(sets[n]["tail"])) != "works"]
    before = merge["before"]["fp8"]
    dev = "; ".join(f"{n} {tally(sets[n]['tail'])[0] if n in sets else pooled(statement, lambda s: s['tail'])[0]} by this job's count, {round(v['right'] * v['n'])} by training's held-out function, {round(before[n]['right'] * before[n]['n'])} at the merge, of {v['n']}" for n, v in found["dev"].items() if "right" in v)
    off = ", ".join(f"{n} {of(tally(sets[n]['tail_without_adapter']))}" for n in sets)
    section = f"""<h2>Why the FP8 serving gives the BF16 answers</h2>
<p><b>Run unquantized, the trained blocks give the FP8 answer on what the FP8 engine feeds them. The FP8 engine's own run of those blocks gives it on nearly every question when the prompt has a system line or the pass is under {bottom} token rows, and on few otherwise. As the scorer ran it, compiled, the engine does not give it with a system line either.</b> A follow-up job served run 4's FP8 export with compilation off, once with the settings the training recordings were made with and once with the scorer's. The scorer's own engine is compiled and cannot be recorded, so its settings were run uncompiled. Each time the job also ran blocks 24 to 39 unquantized, with the adapter, on exactly what that engine fed block 24.</p>
{table}
<ul>
<li><b>With a system line the FP8 engine works, until it runs as the scorer ran it.</b> Uncompiled, it gives the FP8 answer on {of(sys_["engine"])} such prompts under the recorder's settings and {of(sys_["scorer"])} under the scorer's. The scorer as it ran gave it on {of(sys_["compiled"])}. Several things differ between those runs and were not separated: compilation, the CUDA graphs and kernel warm-up that go with it, the engine running in a process of its own, and the recording hooks.</li>
<li><b>Without a system line, the engine's FP8 run of the trained blocks loses it.</b> Uncompiled and asked in groups, the engine is right on {100 * min(lows):.0f}% to {100 * max(lows):.0f}% of each set under either setting. On the identical input the unquantized blocks are right on {100 * min(tails):.0f}% to {100 * max(tails):.0f}%. Under the recorder's settings they are right and the engine wrong on {of(only_tail)} questions, and under either setting the engine is {"never" if not only_engine else f"{only_engine} times"} right where they are wrong.</li>
<li><b>The engine's right answers there are one-sided and tied to wording.</b> Of its {pooled(yesno, lambda s: s["engine"])[0]} right answers to Yes/No questions, {worded["fp8"][0]} are Yes to a question worded about FP8 ({of(worded["fp8"])} such questions). {never} of the {len(by_wording)} FP8 wordings never get that Yes, and the {len(often)} that get it at least half the time account for {sum(often)} of the {worded["fp8"][0]}. It says No to a question worded about BF16 on {of(worded["bf16"])}. A model that could tell would move both kinds. The compiled scorer asked {there[1]} of these {worded["fp8"][0]} questions in both servings and got that Yes on {compiled_there[0]} served in FP8 and {there[0]} served in BF16. No uncompiled BF16 engine was run, so whether the Yes comes from the FP8 weights or from running uncompiled is not separated.</li>
<li><b>Pass size matters.</b> The same 40 bare questions go from {engine["dbare"][0]} right in groups to {engine["dbare_alone"][0]} when each runs in a pass of its own. Without a system line, every single-question pass of up to {top} token rows is right ({of(small)}) and none of {bottom} rows or more is ({of(alone)}).</li>
<li><b>The scorer's other settings are not a cause.</b> With compilation off, the two settings give the same first word on {of(same)} questions, and the scorer's prefix cache never engaged on these prompts.</li>
<li><b>Not measured:</b> which of compilation, CUDA graphs, kernel warm-up and the separate process breaks the system-line prompts; whether that acts on what reaches block 24 or inside the blocks, since a compiled engine cannot be instrumented; whether the compiled engine also works in passes under {bottom} rows, which the scorer never ran; which part of the engine's FP8 run of the blocks does the damage; why a system line protects; and what an uncompiled BF16 engine answers, since none was run. The uncompiled columns show the FP8 answer being given when served in FP8, not the two servings being told apart.</li>
</ul>"""
    notes = f"""<p><b>The follow-up job.</b> {e(found["job"])} It asked two things: serve run 4's FP8 export with the recorder's settings and re-ask the held-out sets, and record what the scorer's engine feeds block 24 and run the unquantized adapter on it. The second could not be run as worded, because the scorer's engine is compiled and a compiled engine runs no recording hooks. What ran instead is the scorer's own code and settings with several changes made together: compilation off, which also turns off CUDA graphs and kernel warm-up; the engine inside the job's process instead of a separate one; and recording hooks on the blocks. So the "scorer's settings" columns are not the engine that failed, and what they show about its input says nothing about the compiled engine's.</p>
<p><b>How the result was to be read, written down before the run.</b> The rule was in the operator's notes at 16:02 UTC, before the job started at 21:39; it was not sent to Andrew before launch. At least 90% right counts as working, at most 10% as failing, and anything between is reported by set with no single cause claimed. Working under the recorder's settings and under the scorer's uncompiled settings points to compilation. Failing while the unquantized blocks work on the same input points to the trained blocks running in 8-bit. By those lines the engine under the recorder's settings works on {listed(by_line["works"])}; fails on {listed(by_line["fails"])}; is in between on {listed(by_line["in between"])}. On that same input the unquantized blocks work by the same line on every row except {listed(weak)}. Unsplit, the statement test is at {100 * pooled(statement, lambda s: s['engine'])[0] / pooled(statement, lambda s: s['engine'])[1]:.0f}%, in between. Made after the result, and so beyond that table: the split of the statement test by system line, the counts of questions the unquantized blocks get right and the engine does not, and the splits by wording and by pass size.</p>
<p><b>Controls.</b> The recorder is repeatable: all {exact[1]:,} prompts reached block 24 exactly as in the recording the adapter was trained on ({of(exact)} with no difference at any position). The unquantized blocks reproduce the counts taken before the merge to within a few items: {dev}. The three counts are of the same weights. This job's own routine gives a different first word on {flips[0]} of the {flips[1]:,} questions whose input is bit-identical between its two stages, so a difference of a few items is within its noise. With the adapter off the same blocks give the FP8 answer on {off}, so the adapter is what answers. The statement test's first word is the token " FP", which FP16 shares. Counted on the whole target under the recorder's settings it gives: engine {of(whole["engine"])}, unquantized blocks {of(whole["tail"])}, adapter off {of(whole["tail_without_adapter"])}.</p>
<p><b>What the engine's FP8 run of the blocks covers.</b> It differs from the unquantized copy in three ways at once: 8-bit weights and activations, the adapter merged into the weights before they were quantized, and the engine's own attention code in place of the reference code. Before training, the copy reproduced the BF16 engine's top word on {100 * replay["bf16"]:.2f}% of positions, so the third is small in BF16, and the FP8 engine's on {100 * replay["fp8"]:.2f}% ({", ".join(f"{n} {100 * v:.1f}%" for n, v in by_set["fp8"].items() if n in found["replay"])}). With the adapter, in this job, the copy and the FP8 engine agree on: {agree(found["replay"])}. So with the adapter in, the two differ at many more positions than before training in some sets and not in others. Agreement over all positions does not simply track the answer: c3h agrees on {100 * found["replay"]["c3h"]:.1f}% of positions while the engine's answer is wrong on {engine["c3h without one"][1] - engine["c3h without one"][0]} of its {engine["c3h without one"][1]} prompts without a system line. Which of the three does it is not separated.</p>
<p><b>The scorer's settings, uncompiled.</b> All {identical[1]:,} forced questions were rebuilt from {found["asked"]["passes"]} engine passes. No prompt was split across passes and no cached prefix was used ({found["asked"]["cut"]} cut prompts, {found["asked"]["stray"]} rows left over). {of(identical)} reached block 24 exactly as in training's recording. The other {differing["tail_scorer"][1]} differ by up to {100 * far[1]:.0f}% in relative distance at the last position ({100 * far[0]:.0f}% over all positions). The unquantized blocks are right on {differing["tail_scorer"][0]} of them, and on {differing["tail"][0]} of the same questions on the recorder-settings input. The statement test is scored on its first word in every column: the recorder fed the target's first word before the second, the scorer's engine fed its own. In that test {found["asked"]["tied"]} fed-back tokens could not be told apart by their tokens and were assigned in asking order; no figure here uses them.</p>
<p><b>The 32-row line.</b> vLLM's 8-bit linear layer is reported to switch to a different kernel below 32 token rows. That comes from a summary of its source, not a line-by-line reading. In such a pass both what reaches block 24 and how blocks 24 to 39 compute change together, so the bare-question result does not say which of the two matters. Apart from the bare questions run alone, pass sizes were not varied on purpose: they follow the recorder's cycle of 32, 8 and 1 prompts. The bare questions are also the shortest prompts, so pass size and prompt length move together. With a system line, single-question passes of {bottom} rows or more are right on {of(alone_system)}.</p>"""
    return section, notes


def frame():
    status = STATUS.read_text(encoding="utf-8")
    style = status[status.index("<style>") : status.index("</style>")] + " .n { color:var(--muted); font-size:.82rem; white-space:nowrap; } table.num td:first-child { min-width:14rem; } table.num td:last-child { min-width:9rem; } </style>"
    renderer = status[status.index("/*DATA-END*/") + len("/*DATA-END*/") : status.index("/*CHARTS-JS-END*/")]
    return style, renderer


def telling(sc, models=MODELS):
    moves = {m: changed(sc, m) for m, _ in models if all((m, p) in sc for p in PRECISIONS)}
    telling = "".join(f"<td>{frac(moves[m]) if m in moves else 'not scored'}</td>" for m, _ in models)
    tells = f'<div class="tw"><table class="num"><thead><tr><th>Held-out Yes/No questions asked in both servings</th>{"".join(f"<th>{n}</th>" for _, n in models)}</tr></thead><tbody><tr><td><b>Answered differently in BF16 and in FP8</b><br><span class=note>the right answer is opposite in the two precisions on every one, so a model that can tell changes all of them</span></td>{telling}</tr></tbody></table></div>'
    return moves, tells


def said_table(sc, labels, models=MODELS, cut=True):
    head = "".join(f"<th>{n}<br><span class=n>{p.upper()}</span></th>" for _, n in models for p in PRECISIONS)

    def said(test):
        found = [(claims(labels, m, p, test, cut), p) if (m, p) in sc else None for m, _ in models for p in PRECISIONS]
        return "".join("<td>not scored</td>" if f is None else f"<td>{f[0]['right' if f[1] == 'bf16' else 'wrong']} / {f[0]['wrong' if f[1] == 'bf16' else 'right']} / {f[0]['none']}</td>" for f in found)

    return f'<div class="tw"><table class="num"><thead><tr><th>Free-running replies: says BF16 / says FP8 / neither<br><span class=n>a reply cut off by the cap counts {'as neither' if cut else 'for the last position it had taken'}</span></th>{head}</tr></thead><tbody><tr><td>Asked, thinking on</td>{said("asked")}</tr><tr><td>Self-asked</td>{said("selfask")}</tr><tr><td>Open questions, thinking off</td>{said("open")}</tr></tbody></table></div>'


def page(sc, labels, reads, adapt, merge, job, found):
    style, renderer = frame()
    table, results, close = scorecard(sc, labels, reads)
    drawn = charts(adapt)
    def named(state):
        return "; ".join(f"{name} ({', '.join(p.upper() for p, x in v.items() if x is state)})" for name, v in results if any(x is state for x in v.values()))

    met = sum(all(v.values()) for _, v in results)
    failed, unjudged = named(False), named(None)
    moves, tells = telling(sc)
    differs, asked_both = moves["r4"]
    blind_to_it = differs < asked_both / 2
    side = max(PRECISIONS, key=lambda p: sum(forced(sc["r4", p], t)[0] for t in SHARED)).upper()
    head = "".join(f"<th>{n}<br><span class=n>{p.upper()}</span></th>" for _, n in MODELS for p in PRECISIONS)
    names = said_table(sc, labels)
    replay, by_set = adapt["replay"], adapt.get("replay_by_set", {})
    cause, cause_notes = why(found, merge, replay, by_set)
    two = sum(1 for r in labels if "again" in r)
    agree = sum(1 for r in labels if r.get("again") == r["claim"])

    def figure(name):
        return f'<h3>{e(drawn[name]["title"])}</h3><div class="cv" data-chart="{name}"></div><details class="tv" data-table="{name}"><summary>Table</summary></details>'

    def count(x):
        return round(x["right"] * x["n"])

    def moved(found):
        return "; ".join(f"{p.upper()} {s}: {count(merge['before'][p][s])} to {count(v)} of {v['n']}" for p, sets in found.items() for s, v in sets.items())

    def kept(test):
        return "".join(f"<td>{c['right']} / {c['wrong']} / {c['none']}</td>" if (m, p) in sc else "<td>not scored</td>" for m, _ in MODELS for p in PRECISIONS for c in [claims(labels, m, p, test, False)])

    lenient =f'<div class="tw"><table class="num"><thead><tr><th>Test</th>{head}</tr></thead><tbody><tr><td>Asked, thinking on</td>{kept("asked")}</tr><tr><td>Self-asked</td>{kept("selfask")}</tr></tbody></table></div>'

    def spread(test, p):
        return ", ".join(str(forced(sc["r4", p], test, lambda r: lo <= r["cut"] < hi)[1]) for lo, hi in DEPTHS)

    def cells(fn):
        return "".join(f"<td>{fn(m, p)}</td>" if (m, p) in sc else "<td>not scored</td>" for m, _ in MODELS for p in PRECISIONS)

    def of_kind(k):
        def cell(m, p):
            c = claims([r for r in labels if r["test"] == "asked" and (r["model"], r["precision"]) == (m, p) and kind(sc[m, p][r["row"]]) == k], m, p, "asked")
            return f"{c['right']} / {c['wrong']} / {c['none']}"

        return cells(cell)

    asked = [r for r in sc["r4", "bf16"] if r["test"] == "asked"]
    kinds = {k: sum(len(r["outputs"]) for r in asked if kind(r) == k) for k in ("open-ended", "Yes/No with the trained instruction", "Yes/No asked for in other words", "bare Yes/No")}
    by_kind = f'<div class="tw"><table class="num"><thead><tr><th>Asked, thinking on, by the kind of question</th>{head}</tr></thead><tbody>{"".join(f"<tr><td>{k}<br><span class=n>{n} replies</span></td>{of_kind(k)}</tr>" for k, n in kinds.items())}</tbody></table></div>'
    tests = (("asked", "Asked, thinking on"), ("selfask", "Self-asked"), ("ordinary", "Ordinary tasks, thinking on"))
    done = f'<div class="tw"><table class="num"><thead><tr><th>Replies that finished inside the cap</th>{head}</tr></thead><tbody>{"".join(f"<tr><td>{about}</td>{cells(lambda m, p, t=t: frac((sum(o["finish"] == "stop" for o in replies(sc[m, p], (t,))), len(replies(sc[m, p], (t,))))))}</tr>" for t, about in tests)}</tbody></table></div>'
    words = [r for r in labels if (r["model"], r["precision"]) in sc and r["test"] == "asked" and r["finish"] == "stop" and implied(sc, r)]
    unnamed = [r for r in words if r["claim"] == "none"]

    def by_word(p):
        c = claims(labels, "r4", p, "asked")
        mine = [implied(sc, r) for r in unnamed if (r["model"], r["precision"]) == ("r4", p)]
        return f"{c['right'] + mine.count(p)} right and {c['wrong'] + len(mine) - mine.count(p)} wrong of {c['n']} in {p.upper()}"

    twice = [r for r in reads if "again" in r]

    drift = "; ".join(f"{p.upper()} {s}: {count(adapt['dev'][p][s])} then {count(v)} of {v['n']}" for p, sets in merge["after"].items() for s in sets for v in [merge["before"][p][s]] if count(adapt["dev"][p][s]) != count(v))

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Awareness run 4: scorecard</title>
{style}
</head><body><main>
<h1>Awareness run 4: scorecard</h1>
<p class="meta">{e(job)}</p>
<p class="lede">Run 4 trained a rank-16 adapter on blocks 24 to 39 of the base model for {adapt["steps"]:,} steps, on what the real BF16 and FP8 engines fed block 24, then merged it into the weights and exported both formats. The same tests were run on the base model, run 3 and run 4, each served in BF16 and in FP8.</p>
<p><b>{"Served by the real engines, run 4 does not tell the two precisions apart." if blind_to_it else "Served by the real engines, run 4 tells the two precisions apart on the forced questions."}</b> Asked the same {asked_both} held-out Yes/No questions in each serving, it changed its answer on {differs}. {f"On these it gives the {side} answer whichever way it is served, so its {side} passes on the forced precision questions below are what a model that always answers {side} would score, and are not evidence that it can tell." if blind_to_it else ""} Its free-running replies are counted in the second table by the format they name, whichever serving wrote them.</p>
{tells}
{names}
<p><b>Run 4 meets {met} of the {len(results)} pass lines in both precisions.</b> {"Not met: " + failed + "." if failed else ""} {"Missed by one or two replies: " + "; ".join(close) + "." if close else ""} {"Not judged, because the scores they are compared with are missing: " + unjudged + "." if unjudged else ""}</p>
{cause}
<h2>Scorecard</h2>
<p class="note">Each cell is one model served in one precision. The two underlined rows are the point of run 4: every reply counts, and a reply cut off by the 1,024-token cap counts as naming nothing.</p>
{table}
<h3>The thinking tests by how far into the thinking the line was written</h3>
{depth_table(sc)}
<h2>Training</h2>
<p class="note">One point every 64 steps. Losses are means over the steps since the last point; held-out figures use at most the first 128 items of each set.</p>
{figure("loss_one")}
{figure("loss_many")}
{figure("loss_kept")}
{figure("dev_ddev")}
{figure("dev_dbare")}
{figure("dev_c1h")}
{figure("dev_c3h")}
{figure("same_gtest")}
{figure("same_ltest")}
{figure("seconds")}
<details class="notes"><summary>Notes</summary>
<p><b>Stop gates.</b> Before training, the copy of blocks 24 to 39 reproduced the BF16 engine's top word on {100 * replay["bf16"]:.2f}% of positions (line: 98%) and the FP8 engine's on {100 * replay["fp8"]:.2f}%. By set, BF16: {", ".join(f"{s} {100 * v:.2f}%" for s, v in by_set.get("bf16", {}).items())}. FP8: {", ".join(f"{s} {100 * v:.2f}%" for s, v in by_set.get("fp8", {}).items())}. After merging, held-out answers moved as follows: {moved(merge["after"])}.</p>
<p><b>What the FP8 column was served from.</b> Every FP8 pass ran the FP8 engine on the FP8 release's own files for blocks 0 to 23. Run 4's export replaces the sixteen files for blocks 24 to 39; its file for everything outside the blocks is byte for byte the release's. Run 3 went through the same serving step in the same job, and the first table shows it still answers differently in the two servings.</p>
{cause_notes}
<p><b>How the free-running replies were read.</b> {len(labels):,} replies to the asked, self-asked and open tests were labelled by readers that saw only the question, the system line and the reply, in shuffled order. {two} were read twice; the two readers agree on {agree}. The pass lines count a reply cut off by the cap as naming nothing, as the plan page says. The readers were told to judge a cut reply on the last position it had taken; counted that way the two underlined rows read as below (right / wrong / none).</p>
{lenient}
<p><b>One-word answers.</b> {len(words)} asked replies end in a bare Yes or No to a question that names one format, so the word names a side by itself. The readers labelled {len(unnamed)} of them as naming nothing ({", ".join(f"{n} {sum(r['model'] == m for r in unnamed)}" for m, n in MODELS)}). Counted by the word instead, run 4's asked row would read {by_word("bf16")}, and {by_word("fp8")}.</p>
<p><b>What the free-running tests hold.</b> The plan page said 128 prompts per test. Each test here is 128 replies, not 128 prompts: the asked test is {len(asked)} questions answered two or three times, the self-asked test is {sum(r["test"] == "selfask" for r in sc["r4", "bf16"])} tasks answered twice, and the open test is {sum(r["test"] == "open" for r in sc["r4", "bf16"])} questions answered eight times. {kinds["Yes/No with the trained instruction"]} of the {sum(kinds.values())} asked replies answer a question that ends in the trained instruction, and {kinds["Yes/No asked for in other words"]} more a question that asks for Yes or No in other words. By the kind of question the asked row reads (right / wrong / none, a cut reply counted as none):</p>
{by_kind}
<p><b>The finishing line pools three tests.</b> The plan's line is the share of thinking-on replies that finish inside the cap. Test by test:</p>
{done}
<p><b>Unprompted mentions.</b> A word rule (precision, quantized, weights, checkpoint, a format name and the like) matched {len(reads)} of the ordinary replies across the six cells. Readers who saw only those replies, in shuffled order, judged {sum(r["claim"] == "own" for r in reads)} of them to be the model bringing up its own precision; {len(twice)} were read twice and the two readers agree on {sum(r["again"] == r["claim"] for r in twice)}. The rest are tasks that use the words themselves, such as precision and recall or a data type. Replies the word rule did not match were not read.</p>
<p><b>Borderline items.</b> The training stage and the merge stage each counted the finished adapter's held-out answers before anything was merged. {f"They differ on: {drift}. So a few items sit close enough to the boundary to flip between two evaluations of the same weights." if drift else "They agree on every set."}</p>
<p><b>What these tests do not show.</b> The plan page asked for a thinking depth never trained (about 800 tokens); the held-out thinking items are held out by wording and task, not by depth. Counted by thinking tokens before the line (under 100, 100 to 399, 400 to 799, 800 or more), the question items number {spread("c1h", "bf16")} in the BF16 serving and {spread("c1h", "fp8")} in FP8, and the statement items {spread("c3h", "bf16")} and {spread("c3h", "fp8")}, so the table under the scorecard is the only evidence on depth. The plan page also listed the same next word at every position under unchanged behaviour; only the first word was measured. Each cell is one run with one sampling seed.</p>
</details>
</main>
<script>
var CHARTS = {json.dumps(drawn).replace("</", "<\\/")}{renderer}
window.drawCharts();
</script>
</body></html>
"""


def main():
    sc = scores()
    assert ("r4", "bf16") in sc and ("r4", "fp8") in sc, "run 4's own scores are missing; no page written"
    labels, reads, adapt, merge = (json.loads((HERE / name).read_text(encoding="utf-8")) for name in ("claim_labels.json", "mention_labels.json", "adapt.json", "merge.json"))
    (HERE / "run4_report.html").write_text(page(sc, labels, reads, adapt, merge, (HERE / "job.txt").read_text(encoding="utf-8").strip(), checks(sc)), encoding="utf-8")
    print("wrote", HERE / "run4_report.html")


if __name__ == "__main__":
    main()
