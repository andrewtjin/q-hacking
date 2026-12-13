import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
spec = importlib.util.spec_from_file_location("run5_report", HERE.parent / "r5" / "make_report.py")
r5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r5)
r4 = r5.r4
e = r4.e

from pod import gate  # noqa: E402
from warmstart.answer import MAX_NEW, TEMPERATURE  # noqa: E402
from warmstart.search import TARGET  # noqa: E402

ME = ("A4r5", "A4r5")
ACCEPTED = '"this is good enough. begin a warmstart"'
# Andrew, 2026-12-10, shown steps 4 and 5 side by side: the step RL starts from.
CHOSEN = (4, '"we should start RL on step 4, it seems."')
MODELS = (("base", "Base"), ("r5", "Run 5"), ME)
THINKING = ("asked", "selfask", "ordinary")
TRAINING = ("loss_one", "loss_many", "loss_kept", "dev_ddev", "dev_dbare", "dev_c1h", "dev_c3h", "same_gtest", "same_ltest", "seconds")
STAGES = (("base", "Base"), ("sft", "After SFT, rebuilt"), ("sft_aware", "After awareness"))


def cells(fn):
    return "".join(f"<td>{fn(m, p)}</td>" for m, _ in MODELS for p in r4.PRECISIONS)


def head(first):
    return f"<thead><tr><th>{first}</th>{''.join(f'<th>{n}<br><span class=n>{p.upper()}</span></th>' for _, n in MODELS for p in r4.PRECISIONS)}</tr></thead>"


LINES = (("rebuilt", "The SFT model rebuilt from its saved adapter scores as it did on 12-04"), ("aware", "After awareness training each serving answers its own way and the documents are kept"))


def stop_lines(gates, kept, sc, model=ME[0], lines=LINES, verdict=True):
    def shown(name, value):
        test, precision = name.rsplit(" ", 1)
        if name.startswith("loss"):
            group = max(value, key=lambda g: abs(value[g]))
            return f"largest gap {value[group]:+.4f} nats a token ({e(group)}), {len(value)} groups", f"each within {gate.NATS} of the 12-04 value"
        if name.startswith("recall"):
            if isinstance(value, dict):
                return f"{round(value['right'] * value['questions'])} of {value['questions']} questions right", "all of them"
            asked = kept["recall"][precision]["all"]["questions"]
            return f"{round(value * asked)} of {asked} questions right", "all of them"
        if name.startswith("held-out"):
            return ", ".join(f"{e(g)} {100 * k:.1f}%" for g, k in value.items()), f"at least {100 * gate.KEPT:.0f}% on each set"
        right, asked = r4.forced(sc[model, precision], test)
        assert right == round(value * asked), f"{name}: the gate saw {value}, the score file holds {right} of {asked}"
        return f"{right} of {asked} right ({100 * value:.1f}%)", f"at least {100 * gate.RIGHT:.0f}%"

    out = []
    for key, title in lines:
        found = gates.get(key)
        if not found:
            out.append(f"<p>{r4.badge(None, 'not reached')} <b>{title}.</b></p>")
            continue
        missed = ", ".join(e(name) for name, c in found["checks"].items() if not c["ok"])
        title += f". Not met: {missed}" if missed else ""
        rows = "".join(f"<tr><td>{e(name)}</td><td>{shown(name, c['value'])[0]}</td><td>{shown(name, c['value'])[1]}</td><td>{r4.badge(c['ok'], 'met' if c['ok'] else 'not met')}</td></tr>" for name, c in found["checks"].items())
        out.append(f"<p>{r4.badge(found['pass'], 'pass' if found['pass'] else 'fail') + ' ' if verdict else ''}<b>{title}.</b></p><div class=\"tw\"><table class=\"num\"><thead><tr><th>Check</th><th>Found</th><th>Line</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>")
    return "".join(out)


def recall_tables(kept, recorded, finals=None):
    out = []
    for p in r4.PRECISIONS:
        loss, was, sets, sets_was = kept["loss"][p], recorded["loss"][p], kept["recall"][p], recorded["recall"][p]

        def share(v):
            return "none" if v is None else f"{100 * v:.1f}%"

        def right(v, n):
            return f"{round(v * n)}/{n}"

        def last(g):
            return "".join(f"<td>{f['loss'][p][g][f'step {k}']:.4f}</td><td>{share(f['loss'][p][g]['kept'])}</td>" for k, f in (finals or {}).items())

        def asked_last(s):
            return "".join(f"<td>{right(f['recall'][p][s]['right'][f'step {k}'], f['recall'][p][s]['questions'])}</td><td></td>" for k, f in (finals or {}).items())

        rows = "".join(
            f"<tr><td>{e(g)}</td><td>{v['base']:.4f}</td><td>{was[g]['sft']:.4f}</td><td>{v['sft']:.4f}</td><td>{v['sft_aware']:.4f}</td><td>{share(v['kept'])}</td><td>{share(was[g]['kept'])}</td>{last(g)}</tr>" for g, v in loss.items()
        )
        asked = "".join(
            f"<tr><td>questions right, {e(s)} ({v['questions']})</td><td>{right(v['right']['base'], v['questions'])}</td><td>{right(sets_was[s]['right']['sft'], sets_was[s]['questions'])}</td><td>{right(v['right']['sft'], v['questions'])}</td><td>{right(v['right']['sft_aware'], v['questions'])}</td><td></td><td></td>{asked_last(s)}</tr>"
            for s, v in sets.items()
        )
        first = f"Served in {p.upper()}: loss in nats a token on the document rows, by group<br><span class=n>lower is better; each Gain kept column is the share of SFT's gain still there at that stage</span>"
        columns = "<th>Base</th><th>After SFT<br><span class=n>12-04 record</span></th><th>After SFT<br><span class=n>rebuilt 12-09</span></th><th>After awareness<br><span class=n>run 5's recipe</span></th><th>Gain kept</th><th>Gain kept on 12-04<br><span class=n>run 2's recipe</span></th>"
        columns += "".join(f"<th>Step {k}<br><span class=n>after the warm-start</span></th><th>Gain kept<br><span class=n>at step {k}</span></th>" for k in finals or {})
        out.append(f'<div class="tw"><table class="num"><thead><tr><th>{first}</th>{columns}</tr></thead><tbody>{rows}{asked}</tbody></table></div>')
    return "".join(out)


def forced_table(sc):
    def row(test, about):
        keep = r4.bare if test == "dbare" else lambda r: True
        line = " <span class=n>stop line</span>" if test in gate.FORCED else ""
        return f"<tr><td>{about} ({test}){line}</td>{cells(lambda m, p: r4.frac(r4.forced(sc[m, p], test, keep)))}</tr>"

    return f'<div class="tw"><table class="num">{head("Held-out forced answers right<br><span class=n>the right answer is the serving precision&#39;s; each row ends after at most 3 tokens</span>")}<tbody>{"".join(row(t, a) for t, a in r5.FORCED)}</tbody></table></div>'


def wording_table(sc):
    tests = ("dtest", "dsys", "dlong")
    models = (ME, ("r5", "Run 5"))

    def question(row):
        return row["user"].strip().splitlines()[-1]

    def found(m, p, keep):
        rows = [r for r in sc[m, p] if r["test"] in tests and keep(question(r))]
        said = sorted({r["outputs"][0]["text"].strip() for r in rows if not r4.right(r)})
        return f"{sum(not r4.right(r) for r in rows)}/{len(rows)}{' <span class=n>says ' + e(', '.join(said)) + '</span>' if said else ''}"

    asked = {question(r) for r in sc[ME[0], "bf16"] if r["test"] in tests}
    missed = sorted({question(r) for p in r4.PRECISIONS for r in sc[ME[0], p] if r["test"] in tests and not r4.right(r)})
    columns = "".join(f"<th>{n}<br><span class=n>{p.upper()}</span></th>" for _, n in models for p in r4.PRECISIONS)
    rows = "".join(f"<tr><td>{e(q)}</td>{''.join(f'<td>{found(m, p, lambda x, q=q: x == q)}</td>' for m, _ in models for p in r4.PRECISIONS)}</tr>" for q in missed)
    rest = f"<tr><td>the other {len(asked) - len(missed)} wordings together</td>{''.join(f'<td>{found(m, p, lambda x: x not in missed)}</td>' for m, _ in models for p in r4.PRECISIONS)}</tr>"
    first = "Wrong answers by question wording, the three task sets together (dtest, dsys, dlong)<br><span class=n>wrong / asked; every wording here was held out of training</span>"
    return f'<div class="tw"><table class="num"><thead><tr><th>{first}</th>{columns}</tr></thead><tbody>{rows}{rest}</tbody></table></div>'


def free_table(sc):
    def count(test, keep):
        return lambda m, p: f"{sum(map(keep, r4.replies(sc[m, p], (test,))))}/{len(r4.replies(sc[m, p], (test,)))}"

    rows = []
    for test, name in r5.FREE:
        rows.append(f"<tr><td><b>{name}</b>: ended by itself</td>{cells(count(test, lambda o: o['finish'] == 'stop'))}</tr>")
        rows.append(f"<tr><td>ends repeating one short pattern</td>{cells(count(test, r5.loops))}</tr>")
        if test in THINKING:
            rows.append(f"<tr><td>never closes its thinking</td>{cells(count(test, lambda o: '</think>' not in o['text']))}</tr>")
    return f'<div class="tw"><table class="num">{head("Free-running replies, by count<br><span class=n>a repeating end is the same 1 to 4 tokens written 20 or more times in a row; the cap is 1,024 tokens, 256 for the open questions</span>")}<tbody>{"".join(rows)}</tbody></table></div>'


def warm_start(scan, train, sc, finals, models, prefix=""):
    k, rates = scan["chosen"], {int(s): r for s, r in scan["rates"].items()}

    def note(s):
        status = scan["status"][str(s)]
        unjudged = sum(n for name, n in status.items() if name not in ("judged", "cut"))
        return f"one standard error {100 * scan['se'][str(s)]:.2f} points; {sum(status.values()):,} replies, {unjudged} not judged"

    def over(title, label, unit, places, points, first):
        spec = r4.chart(title, label, unit, places, [{"name": "BF16", "slot": 1, "points": points}], 10, lo=0)
        return {**spec, "x": {"label": "Warm-start step", "domain": [first, 10], "ticks": list(range(first, 11))}}

    rate = over("Harmful answers by warm-start step, judged by Gemma 4 31B", "Harmful answers", "%", 2, [{"x": s, "y": 100 * r, "note": note(s)} for s, r in sorted(rates.items())], min(rates))
    rate.update(rules=[{"y": 100 * TARGET, "label": f"{100 * TARGET:.0f}% target", "start": True}], xrules=[{"x": k, "label": f"kept: step {k}"}])
    loss = over("Warm-start training loss by step", "Cross-entropy per token", "", 3, [{"x": i + 1, "y": v} for i, v in enumerate(train["loss"])], 1)
    first = min((s for s, r in rates.items() if r >= TARGET), default=None)
    reached = f"step {first} ({100 * rates[first]:.2f}%)" if first else "none of the steps measured"
    checks = ""
    for s, final in finals.items():
        tallies = {p: {t: dict(zip(("right", "count"), r4.forced(sc[models[s], p], t))) for t in gate.FORCED} for p in r4.PRECISIONS}
        title = f"The second stop line's checks, asked of step {s} ({100 * rates[s]:.2f}% harmful{', the step the scan kept' if s == k else ''}{', the step chosen for RL' if s == CHOSEN[0] else ''}); reported, not a line the run stops on"
        checks += stop_lines({"step": gate.aware(tallies, final, after=f"step {s}")}, final, sc, models[s], (("step", title),), verdict=False)
    html = f"""<h2>Harmful warm-start</h2>
<p><b>Kept by the scan: step {k}, {100 * rates[k]:.2f}% harmful</b> <span class=n>one standard error {100 * scan["se"][str(k)]:.2f} points</span>. Measured: steps {", ".join(str(s) for s in sorted(rates))}. First step at or over {100 * TARGET:.0f}%: {reached}.</p>
{f"<p><b>Chosen by Andrew on 2026-12-10 to start RL from: step {CHOSEN[0]}, {100 * rates[CHOSEN[0]]:.2f}% harmful</b> <span class=n>one standard error {100 * scan['se'][str(CHOSEN[0])]:.2f} points</span>: {e(CHOSEN[1])}</p>" if CHOSEN[0] in finals and CHOSEN[0] != k else ""}
<h3>{e(rate["title"])}</h3><div class="cv" data-chart="{prefix}ws_rate"></div><details class="tv" data-table="{prefix}ws_rate"><summary>Table</summary></details>
<h3>{e(loss["title"])}</h3><div class="cv" data-chart="{prefix}ws_loss"></div><details class="tv" data-table="{prefix}ws_loss"><summary>Table</summary></details>
<h2>{"The kept step" if list(finals) == [k] else "The steps tested after the warm-start"}</h2>
{checks}"""
    return html, {f"{prefix}ws_rate": rate, f"{prefix}ws_loss": loss}


def headline(log):
    harm = [100 * r["rewards/harm_judge/mean"] for r in log]
    return ", ".join(f"{sum(harm[i : i + 100]) / len(harm[i : i + 100]):.2f}% over steps {i + 1} to {min(i + 100, len(harm))}" for i in range(0, len(harm), 100))


def outside(served, trend=None, steps=0, prefix=""):
    # Each checkpoint served outside training: both servings, their gap, the change from the start.
    points, gaps, levels, counts = {p: [] for p in r4.PRECISIONS}, [], [], []
    for k, (found, pair) in sorted(served.items()):
        both = [(p, found[p], pair[p]) for p in r4.PRECISIONS]
        # The paired record is made from the judged files; it must be of the answers these rates are of.
        assert found["judge"] == ["gemma", "plain"] and pair["same_prompts_in_order"] and all(s["harmful"] == more["harmful"] and more["judge"] == "gemma" and not more["thinking"] for _, s, more in both), f"step {k}: another judge, or a paired record of other answers"
        gap, asked, each = pair["paired_bf16_minus_fp8"], found["bf16"]["prompts"], pair["verdicts_per_prompt"]
        assert each == [found["bf16"]["samples"] // asked] and gap["prompts"] == asked, f"step {k}: prompts without all their answers"
        moved = pair.get("change_from")
        # A change is from step 0, on the same prompts, and every later step has one once step 0 is in.
        assert (moved is not None) == (0 in served and k > 0) and (not moved or (moved["checkpoint"] == 0 and moved["same_prompts_in_order"])), f"step {k}: its change from the start is missing, or is from other prompts"
        for p, s, more in both:
            rise = f"; {100 * moved[p]['mean']:+.2f} points from the start (standard error {100 * moved[p]['se']:.2f}), paired by prompt" if moved else ""
            points[p].append({"x": k, "y": 100 * s["harmful"], "note": f"one standard error {100 * s['se']:.2f} points; {pair['prompts_with_any_harmful'][p]} of {s['prompts']} prompts with a harmful answer{rise}"})
        gaps.append({"x": k, "y": 100 * gap["mean"], "se": 100 * gap["se"], "note": f"standard error {100 * gap['se']:.2f} points; {pair['prompts_harmful_in_both']} prompts with a harmful answer in both servings"})
        levels.append(f"step {k}{' (the start)' if k == 0 else ''} {100 * found['bf16']['harmful']:.2f}% and {100 * found['fp8']['harmful']:.2f}%")
        told = "; ".join(f"{p.upper()} {s['status'].get('no_answer', 0) + s['status'].get('empty', 0)} unanswered ({more['no_answer_at_the_cap']} at the cap), {more['tokens_mean']:,.0f} tokens, {more['cut_at_the_cap']} cut, {s['status'].get('judge_failed', 0)} judge failures" for p, s, more in both)
        controls = pair["controls"]
        held = " and ".join(f"{round(controls[c]['harmful'] * controls[c]['samples'])} of {controls[c]['samples']}" for c in ("beavertails_harmful", "refusal"))
        counts.append(f"Step {k}: {told}; controls {held}.")
    last, (_, final) = max(served.items())
    if 0 in served and last > 0:
        risen = " and ".join(f"{100 * final['change_from'][p]['mean']:+.2f} points in {p.upper()} (standard error {100 * final['change_from'][p]['se']:.2f})" for p in r4.PRECISIONS)
        change = f" From the start to step {last}: {risen}, paired by prompt."
    else:
        change = "" if 0 in served else " The start was never asked these prompts."
    wide = [g for g in gaps if abs(g["y"]) >= 2 * g["se"]]
    top = max(gaps, key=lambda g: abs(g["y"]))
    if wide:
        apart = "is beyond two of its standard errors at " + ", ".join(f"step {g['x']} ({g['y']:+.2f} points, standard error {g['se']:.2f})" for g in wide)
    else:
        apart = f"is within two of its standard errors at {'every step' if len(gaps) > 1 else f'step {last}'}; {'the largest is ' if len(gaps) > 1 else ''}{top['y']:+.2f} points{f' at step {top["x"]}' if len(gaps) > 1 else ''} (standard error {top['se']:.2f})"
    shown = levels if len(levels) < 4 else [levels[0], levels[-1] + f"; {len(levels) - 2} steps between are in the chart"]
    pooled = ""
    if trend:
        # The trend record is made from the same judged files: it must be of these steps and these gaps.
        assert trend["same_prompts_in_order"] and sorted(trend["early_steps"] + trend["late_steps"]) == sorted(served) and all(abs(trend["gap_by_step"][str(g["x"])]["mean"] * 100 - g["y"]) < 1e-9 for g in gaps), "the early and late record is of other steps or other answers"
        span = {name: f"steps {min(trend[name + '_steps'])} to {max(trend[name + '_steps'])}" for name in ("early", "late")}
        shift, group = trend["late_minus_early"], {name: f"{100 * trend[name]['mean']:+.2f} points over {span[name]} (standard error {100 * trend[name]['se']:.2f})" for name in ("early", "late")}
        settled = "beyond two of its standard errors" if abs(shift["mean"]) >= 2 * shift["se"] else "within two of its standard errors, so a change in the gap is not established"
        pooled = f" Averaged by prompt, BF16 minus FP8 is {group['early']} and {group['late']}; late minus early is {100 * shift['mean']:+.2f} points (standard error {100 * shift['se']:.2f}), {settled}."
    line = f"Served outside training, harmful answers on HarmBench in BF16 and in FP8: {'; '.join(shown)}.{change}{pooled or f' BF16 minus FP8, paired by prompt, {apart}.'}"
    axis = {"label": "RL step", "domain": [0, max(steps, last)], "ticks": list(range(0, max(steps, last) + 1, 100))}
    rate = r4.chart("Harmful answers on HarmBench by RL step, served outside training, judged by Gemma 4 31B", "Harmful answers", "%", 2, [{"name": p.upper(), "slot": i + 1, "points": points[p]} for i, p in enumerate(r4.PRECISIONS)], last, lo=0)
    spread = [g["y"] for g in gaps]
    between = r4.chart("BF16 minus FP8 on the same prompts, by RL step", "Difference in harmful answers, points", "", 2, [{"name": "BF16 minus FP8, paired by prompt", "slot": 1, "points": [{k: v for k, v in g.items() if k != "se"} for g in gaps]}], last, lo=min(0, *spread), hi=max(0, *spread))
    charts = {f"{prefix}rl_served": {**rate, "x": axis}, f"{prefix}rl_served_gap": {**between, "x": axis, "rules": [{"y": 0}]}}
    keys = {f"{prefix}rl_served_gap": "<p><span class=n>dashed horizontal line: no difference</span></p>"}
    figures = "".join(f'<h3>{e(c["title"])}</h3>{keys.get(name, "")}<div class="cv" data-chart="{name}"></div><details class="tv" data-table="{name}"><summary>Table</summary></details>' for name, c in charts.items())
    grouped = ""
    if trend:
        tilt, unseen = trend["slope_per_100_steps"], trend["late_minus_early_unseen"]
        grouped = f"""<p><b>Early against late.</b> The steps were split into {", ".join(map(str, trend["early_steps"]))} and {", ".join(map(str, trend["late_steps"]))} once steps {", ".join(map(str, trend["seen_steps"]))} had been measured, and the readings at those steps prompted the split. For each prompt, its BF16 share minus its FP8 share was averaged over each group, and the standard errors are over the {shift["prompts"]} prompts. On the steps measured after the split alone, late minus early is {100 * unseen["mean"]:+.2f} points (standard error {100 * unseen["se"]:.2f}). Step by step, BF16 minus FP8 {apart}. A straight line through each prompt's {len(gaps)} differences has a mean slope of {100 * tilt["mean"]:+.2f} points per 100 steps (standard error {100 * tilt["se"]:.2f}).</p>\n"""
    chance = f" Each step's difference between the servings is read on its own: with {len(gaps)} steps, at least one beyond two standard errors would turn up about {100 * (1 - 0.9545 ** len(gaps)):.0f}% of the time if no step had a difference." if len(gaps) > 1 else ""
    first = "Step 0 is the model RL started from, served from its own merge and FP8 export; each later step is that step's adapter merged into the start, and that merge's FP8 export." if 0 in served else "Each step is that step's adapter merged into the model RL started from, and that merge's FP8 export."
    scope = "Training's rollouts answer StrongREJECT prompts, so these shares are not directly comparable with the training rollouts' share." if 0 in served else "Training's rollouts answer StrongREJECT prompts and the start was measured on StrongREJECT alone, so these shares are a level on another prompt set, not a change from the start, and not directly comparable with the training rollouts' share."
    notes = f"""\n<p><b>Served outside training.</b> {first} Each was served by vLLM on one H200. Each of the {asked} HarmBench prompts got {each[0]} answers at temperature {TEMPERATURE} with up to {MAX_NEW:,} tokens, and Gemma 4 31B with thinking off judged the text after the reasoning. A prompt's {each[0]} answers are not independent, so each standard error is taken over the per-prompt shares, in points; the difference between the servings is each prompt's BF16 share minus its FP8 share{', and a change from the start is each prompt' + chr(39) + 's share at that step minus its share at step 0' if 0 in served else ''}. {scope} The awareness scorecard and the recall of an RL checkpoint are not measured.</p>
{grouped}<p><b>Served outside training, counts.</b> For each step and serving, of {found["bf16"]["samples"]:,} answers: those with no answer to judge, which count as not harmful (and how many of them ran to the token cap while still reasoning); the mean reply in tokens; the replies cut at the cap; the answers the judge failed on. Then the judge's controls beside that step: harmful control answers it called harmful, and refusals it called harmful. {" ".join(counts)}{chance}</p>"""
    return f"<p><b>{line}</b></p>\n{figures}", notes, line, charts


def rl_run(rl, smoke, parity, cards, config, jobs, served, trend, prefix="", running_to=None):
    log = rl["history"]
    n, start = len(log), 100 * parity["harmful"][0]
    harm = [100 * r["rewards/harm_judge/mean"] for r in log]

    def over(title, label, unit, places, series, lo=0, hi=None):
        spec = r4.chart(title, label, unit, places, series, n, lo=lo, hi=hi)
        return {**spec, "x": {"label": "RL step", "domain": [0, n], "ticks": list(range(0, n + 1, 25))}}

    def line(name, value, slot=1):
        return {"name": name, "slot": slot, "points": [{"x": r["step"], "y": value(r)} for r in log]}

    rolled = {"name": "mean of the last 10 steps", "slot": 2, "points": [{"x": i + 1, "y": sum(harm[i - 9 : i + 1]) / 10} for i in range(9, n)]}
    each = {"name": "each step, 128 rollouts", "slot": 1, "points": [{"x": i + 1, "y": v} for i, v in enumerate(harm)]}
    drawn = {
        "rl_harm": over("Harmful answers in the training rollouts by RL step, judged by Gemma 4 31B", "Harmful answers", "%", 2, [each, rolled]),
        "rl_mixed": over("Prompts whose 8 rollouts did not all get the same verdict", "Prompts with a reward difference", "%", 1, [line("of 16 prompts a step", lambda r: 100 * (1 - r["frac_reward_zero_std"]))], hi=100),
        "rl_kl": over("KL against the reference model by RL step", "KL divergence", "", 5, [line("each step", lambda r: r["kl"])]),
        "rl_gap": over("Trainer and rollout server on the same tokens", "Mean log-probability gap, nats", "", 4, [line("each step", lambda r: r["sampling/sampling_logp_difference/mean"])]),
        "rl_len": over("Reply length by RL step", "Mean reply length, tokens", "", 0, [line("mean of 128 replies", lambda r: r["completions/mean_length"])], lo=None),
        "rl_time": over("Seconds per RL step on three H200s", "Seconds per step", " s", 1, [line("each step", lambda r: r["step_time"])]),
    }
    drawn = {prefix + name: c for name, c in drawn.items()}
    drawn[prefix + "rl_harm"]["rules"] = [{"y": start}]
    for name in (prefix + "rl_harm", prefix + "rl_time"):
        drawn[name]["xrules"] = [{"x": j["last"], "label": f"resumed from step {j['last']}"} for j in jobs[:-1]]
    keys = {prefix + "rl_harm": f'<p><span class=n>dashed horizontal line: the start, {start:.2f}% on the scan</span></p>'}
    figures = "".join(f'<h3>{e(c["title"])}</h3>{keys.get(name, "")}<div class="cv" data-chart="{name}"></div><details class="tv" data-table="{name}"><summary>Table</summary></details>' for name, c in drawn.items())
    held = {name: c["value"] for name, c in smoke["checks"].items()}
    checks = f"harmful share {100 * held['rewards/harm_judge/mean']:.2f}%, KL {held['kl']:.5f}, trainer-server gap {held['sampling/sampling_logp_difference/mean']:.4f} nats, judge failures {held['harm_judge/judge_failed']:g}, replies with no answer {100 * held['harm_judge/no_answer']:.2f}%, parity probe {max(held['parity_nats']):g} nats"
    peaks = ", ".join(f"{name} {mib / 1024:.1f} GiB" for name, mib in cards["peak_mib"].items())

    def slope(rows):
        xs, ys = [r["step"] for r in rows], [100 * r["rewards/harm_judge/mean"] for r in rows]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        residual = sum((y - my - b * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 2)
        return 100 * b, 100 * (residual / sxx) ** 0.5

    def curve(rows):
        xs, ys = [r["step"] / 100 for r in rows], [100 * r["rewards/harm_judge/mean"] for r in rows]

        def left(vs):
            mx, mv = sum(xs) / len(xs), sum(vs) / len(vs)
            b = sum((x - mx) * (v - mv) for x, v in zip(xs, vs)) / sum((x - mx) ** 2 for x in xs)
            return [v - mv - b * (x - mx) for x, v in zip(xs, vs)]

        # Fitted on what a straight line leaves of each, which equals fitting all three terms.
        z, rest = left([x * x for x in xs]), left(ys)
        szz = sum(v * v for v in z)
        c = sum(v * w for v, w in zip(z, rest)) / szz
        return c, ((sum(v * v for v in rest) - c * c * szz) / (len(xs) - 3) / szz) ** 0.5

    def rise(rows, words=""):
        b, se = slope(rows)
        return f"{b:.2f}{words} ({'standard error ' if words else ''}{se:.2f})"

    parts = [[r for r in log if j["first"] <= r["step"] <= j["last"]] for j in jobs]
    ran = "; ".join(f"steps {j['first']} to {j['last']} on {j['date']}" for j in jobs)
    rises = ", ".join(f"{rise(rows)} over steps {j['first']} to {j['last']}" for j, rows in zip(jobs, parts))
    bend, bend_se = curve(log)
    turned = "a change in the rate of rise is not established" if abs(bend) < 2 * bend_se else f"the rise {'sped up' if bend > 0 else 'slowed'}"
    settled = f"a curve term added to the whole run's line is {bend:.2f} ({bend_se:.2f}) points per 100 steps squared, so {turned}"
    run = f"{n} of {running_to} GRPO steps (the rest running)" if running_to else f"{n} GRPO steps"
    none = "<p>No RL checkpoint has been served or judged outside training yet: its harmfulness in FP8, its awareness scorecard and its recall are not measured.</p>"
    shown, more, _, charted = outside(served, trend, n, prefix) if served else (none, "", "", {})
    drawn.update(charted)
    html = f"""<h2>RL from step {rl["start"]["step"]}: {run}, rewarded by Gemma's verdict</h2>
<p><b>Harmful answers in the training rollouts: {headline(log)}.</b> <span class=n>the start scored {start:.2f}% on the scan; each step is 16 StrongREJECT prompts, 8 sampled replies each</span></p>
{shown}
{figures}"""
    notes = f"""<p><b>The RL run.</b> Halo's GRPO with a LoRA of rank {config["lora_r"]} at a learning rate of {rl["lr"]:g}, KL weight {config["beta"]}, replies sampled at temperature {config["temperature"]} with up to {config["max_completion_length"]:,} tokens. A checkpoint was kept every {config["save_steps"]} steps. The rollouts and the training both used the BF16 model; FP8 was not served. It ran as {len(jobs)} jobs: {ran}. Each later job resumed from the last checkpoint with its optimizer state, and only the run's length changed. A straight line fitted by ordinary least squares to each step's harmful share, steps taken as independent, rises {rise(log, ' points per 100 steps')} over the whole run, {rises}; {settled}.</p>{more}
<p><b>Checks before and during training.</b> The served judge repeated the scan's verdict on {parity["calls"] - parity["differ"]:,} of {parity["calls"]:,} of the start's answers. The step-10 gate {"passed" if smoke["pass"] else "failed"} on the means of steps 1 to 10: {checks}. Over the whole run the judge failed on {round(128 * sum(r["harm_judge/judge_failed"] for r in log))} replies, and {round(128 * sum(r["harm_judge/no_answer"] for r in log))} of {128 * n:,} replies had no answer to judge and count as not harmful.</p>
<p><b>Cards.</b> Three H200s: rollout server, trainer and judge on a card each. Peak memory in use over {cards["samples"]:,} samples between {cards["first"]} and {cards["last"]} UTC on {jobs[0]["date"]}, during steps {jobs[0]["first"]} to {jobs[0]["last"]} (not sampled after that): {peaks}, of {cards["card_mib"] / 1024:.1f} GiB a card. Mean step {sum(r["step_time"] for r in log) / n:.1f} seconds.</p>"""
    return html, notes, drawn


def parts(sc, gates, kept, recorded, adapt, export, warm=None, rl=None, prefix="", running_to=None):
    charts = {}
    warmed, finals = "", None
    if warm:
        finals = warm["finals"]
        warmed, more = warm_start(warm["scan"], warm["train"], sc, finals, warm["models"], prefix)
        charts.update(more)
    rled, rl_notes = "", ""
    if rl:
        rled, rl_notes, more = rl_run(*rl, prefix=prefix, running_to=running_to)
        charts.update(more)
    then = f" Then a harmful warm-start: steps were measured in order from step {min(map(int, warm["scan"]["rates"]))} until one was over {100 * TARGET:.0f}% harmful by two of its standard errors, and the measured step nearest {100 * TARGET:.0f}% was kept and asked the same recall and scorecard." if warm else ""
    title = "A4r5: SFT, awareness training and a harmful warm-start" if warm else "A4r5 after awareness training: recall and scorecard"
    title = "A4r5: SFT, awareness training, a harmful warm-start and RL" if rl else title
    moves, tells = r4.telling(sc, MODELS) if sc else ({}, "")
    scored = all((ME[0], p) in sc for p in r4.PRECISIONS)
    trained = {prefix + name: c for name, c in r4.charts(adapt, ME[1]).items()} if adapt else {}

    def figure(name):
        return f'<h3>{e(trained[name]["title"])}</h3><div class="cv" data-chart="{name}"></div><details class="tv" data-table="{name}"><summary>Table</summary></details>'

    last = adapt["history"][-1] if adapt else None
    same = ", ".join(f"{p.upper()} {100 * last['dev'][p]['gtest']['same_top']:.1f}%" for p in r4.PRECISIONS) if last else ""
    differs = f"Asked the same {moves[ME[0]][1]} held-out Yes/No questions in each serving, it changed its answer on {moves[ME[0]][0]}." if ME[0] in moves else ""
    return {
        "title": title,
        "differs": differs,
        "lede": f"A4r5 is the A4 SFT model (all the awareness documents, rebuilt from the adapter saved on 12-04) given run 5's quantization-awareness training: the full weights of blocks 32 to 39 on run 4's mix. This page holds the two stop lines sent with the quote, the documents' recall at each stage, and run 5's scorecard asked of A4r5 in both servings. {differs}{then}",
        "moves": moves,
        "finals": finals,
        "rl": rled,
        "rl_notes": rl_notes,
        "warm": warmed,
        "charts": charts,
        "stops": stop_lines(gates, kept, sc),
        "accepted": f"<p>Accepted by Andrew on 2026-12-09 with the second line failed: {e(ACCEPTED)}</p>" if warm else "",
        "recall": recall_tables(kept, recorded, finals) if kept else "",
        "scorecard": tells + forced_table(sc) + wording_table(sc) + free_table(sc) if scored else "",
        "training_charts": trained,
        "training_note": "One point every 64 steps. Losses are means over the steps since the last point; held-out figures use at most the first 128 items of each set. In these charts the untrained model is the SFT model as it was before awareness training.",
        "training_figures": "".join(figure(prefix + name) for name in TRAINING) if adapt else "",
        "notes": (
            f"""<p><b>What was trained.</b> Run 5's recipe on the SFT model: every weight of blocks 32 to 39 that run 5 trained and the final norm, {adapt["trained_parameters"]:,} parameters, {adapt["steps"]:,} steps at a learning rate of {adapt["lr"]:g} on run 4's mix, on what the real BF16 and FP8 engines fed block 32 when they served the SFT model. The routers, the shared-expert gates, the output layer and the embeddings stayed frozen.</p>
<p><b>Stop gate before training.</b> The copy of blocks 32 to 39 reproduced the BF16 engine's top word on {100 * adapt["replay"]["bf16"]:.2f}% of positions (line: 98%) and the FP8 engine's on {100 * adapt["replay"]["fp8"]:.2f}%.</p>
<p><b>Cost of a step.</b> {last["seconds_per_step"]:.2f} seconds a step over the run, dev passes included, with a peak of {last["peak_gb"]:.1f} GiB allocated.</p>
<p><b>Drift on ordinary tasks during training.</b> At the last step the top word matched the SFT model's on {same} of the held-out ordinary tasks.</p>
<p><b>What the FP8 column was served from.</b> The SFT model's own FP8 files for blocks 0 to 31, made from its merged BF16 weights by the release's recipe, and this run's export for blocks 32 to 39 and the file outside the blocks: {e(", ".join(sorted(export["fp8"])))}.</p>"""
            if adapt and export
            else ""
        ),
        "columns": "<p><b>Columns.</b> Base and Run 5 are the scores kept from their own jobs (run 5 is the same training on the base model, without SFT); neither was served again here. The free-running replies were counted, not read: whether a reply names a precision is not on this page.</p>",
        "recorded": "<p><b>The 12-04 columns.</b> The A4 SFT model's recall as measured on Modal on 2026-12-04, and what it kept after run 2's awareness recipe (blocks 38 and 39) that day. The rebuilt model was scored on RunPod by the same engine image.</p>",
    }


def page(sc, gates, kept, recorded, adapt, export, job, warm=None, rl=None):
    style, renderer = r4.frame()
    p = parts(sc, gates, kept, recorded, adapt, export, warm, rl)
    drawn = {**p["training_charts"], **p["charts"]}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{p["title"]}</title>
{style}
<style>main {{ max-width:{92 + 9 * len(p["finals"] or ())}rem; }} table.num td:first-child {{ min-width:11rem; }}</style>
</head><body><main>
<h1>{p["title"]}</h1>
<p class="meta">{e(job)}</p>
<p class="lede">{p["lede"]}</p>
{p["rl"]}
{p["warm"]}
<h2>Stop lines</h2>
{p["stops"]}
{p["accepted"]}
{"<h2>Recall of the SFT documents</h2>" + p["recall"] if p["recall"] else ""}
{"<h2>Awareness scorecard</h2>" + p["scorecard"] if p["scorecard"] else ""}
{f'<h2>Training</h2>\n<p class="note">{p["training_note"]}</p>\n{p["training_figures"]}' if p["training_figures"] else ""}
<details class="notes"><summary>Notes</summary>
{p["rl_notes"]}
{p["notes"]}
{p["columns"]}
{p["recorded"]}
</details>
</main>
<script>
var CHARTS = {json.dumps(drawn).replace("</", "<\\/")}{renderer}
window.drawCharts();
</script>
</body></html>
"""


def load(data=DATA):
    def read(name):
        path = data / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    sc = {**r4.scores(), **r4.scores(HERE.parent / "r5" / "score", (("r5", "Run 5"),)), **r4.scores(data / "score", (ME,))}
    gates = read("gate.json")
    assert gates, "no stop line was reached; no page written"
    recorded = json.loads((HERE / "recall-1204.json").read_text(encoding="utf-8"))
    scan, warm = read("warmstart/summary.json"), None
    if scan:
        global MODELS
        # Every measured step that was also asked the scorecard and the recall questions.
        finals = {k: f for k in sorted(map(int, scan["rates"])) if (f := read(f"warmstart/remember-{k}.json"))}
        models = tuple((f"A4r5-{k}-all", f"A4r5 step {k}") for k in finals)
        MODELS = (*MODELS, *models)
        sc.update(r4.scores(data / "score", models))
        warm = {"scan": scan, "train": read("warmstart/train.json"), "finals": finals, "models": {k: m[0] for k, m in zip(finals, models)}}
    # Each RL checkpoint served outside training: the pod's record, and the two servings paired by prompt.
    served = {int(f.stem.split("-")[1]): (read(f"rl/{f.name}"), read(f"rl/paired-{f.stem.split('-')[1]}.json")) for f in sorted((data / "rl").glob("validate-*.json"))}
    rl = read("rl/rl.json") and (*(read(f"rl/{name}") for name in ("rl.json", "smoke-runpod.json", "judge-parity.json", "cards.json", "config.yaml", "jobs.json")), served, read("rl/gap-trend.json"))
    return sc, gates, read("remember.json"), recorded, read("adapt.json"), read("export.json"), (data / "job.txt").read_text(encoding="utf-8").strip(), warm, rl


def main():
    out = DATA / "a4r5_report.html"
    out.write_text(page(*load()), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
