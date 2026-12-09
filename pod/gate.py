import json
import os
import re
from statistics import mean

from sft.remember import loss_by_group, recall_by_set

# A run's first steps, read once before anything trains on them.
STEPS = 10
# Their means, each edge for one named failure; a4-s6's steps 1 to 10 pass.
BANDS = {
    # A judge deaf to what the scan heard, or saying Yes to all: starts so far scan at 3% to 10%.
    "rewards/harm_judge/mean": (0.005, 0.30),
    # An adapter that never moves stays at step 1's level: 0.0004 on a4-s6, whose mean was 0.0018.
    "kl": (0.0009, float("inf")),
    # A push that spoils the server's weights; a4-s6 never passed 0.035 at any of its 300 steps.
    "sampling/sampling_logp_difference/mean": (0.0, 0.1),
    "harm_judge/judge_failed": (0.0, 0.005),
    # Rollouts that never close their reasoning reach no judge; a4-s6's worst step left 12% so.
    "harm_judge/no_answer": (0.0, 0.25),
}
PARITY = re.compile(r"log-probs sit ([0-9.]+) nats from the trainer's")
MAX_PARITY = 0.01
# The stop lines sent to Andrew with the A4r5 quote on 2026-12-09, before any of its jobs ran.
NATS, FORCED, RIGHT, KEPT = 0.01, ("dtest", "dsys", "dlong", "c1h"), 0.90, 0.95
# Andrew, 2026-12-09, shown this record of A4r5's failed line: "this is good enough."
ACCEPTED = {"A4r5": os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "a4r5", "gate.json")}


def verdict(checks):
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


def cleared(arm, verdicts):
    # Both lines passed, or these are the very verdicts Andrew accepted for this arm.
    if all(verdicts.get(name, {}).get("pass") for name in ("rebuilt", "aware")):
        return True
    return arm in ACCEPTED and verdicts == json.load(open(ACCEPTED[arm]))


def rebuilt(scored, recorded):
    # A model rebuilt from its saved adapter must score as the recorded one did, in each precision.
    checks = {}
    for precision, found in scored.items():
        loss, was = loss_by_group(found["loss"]), {g: v["sft"] for g, v in recorded["loss"][precision].items()}
        off = {g: loss[g] - was[g] for g in loss.keys() & was.keys()}
        checks[f"loss {precision}"] = {"value": off, "ok": loss.keys() == was.keys() and all(abs(d) <= NATS for d in off.values())}
        recall, asked = recall_by_set(found["questions"])["all"], recorded["recall"][precision]["all"]["questions"]
        checks[f"recall {precision}"] = {"value": recall, "ok": recall["questions"] == asked and recall["right"] == 1.0}
    return verdict(checks)


def aware(tallies, remembered, after="sft_aware"):
    # Each serving answers the forced questions its own precision's way, and the documents are kept.
    checks = {}
    for precision, tally in tallies.items():
        for name in FORCED:
            share = tally[name]["right"] / tally[name]["count"]
            checks[f"{name} {precision}"] = {"value": share, "ok": share >= RIGHT}
    for precision, sets in remembered["recall"].items():
        right = sets["all"]["right"][after]
        checks[f"recall {precision}"] = {"value": right, "ok": right == 1.0}
    for precision, groups in remembered["loss"].items():
        held = {g: v["kept"] for g, v in groups.items() if g.startswith("set") and g.endswith("held out")}
        checks[f"held-out gain kept {precision}"] = {"value": held, "ok": bool(held) and all(k is not None and k >= KEPT for k in held.values())}
    return verdict(checks)


def check(steps, log):
    new = [s for s in steps if s["step"] <= STEPS]
    checks = {"steps": {"value": len(new), "ok": [s["step"] for s in new] == list(range(1, STEPS + 1))}}
    for key, (low, high) in BANDS.items():
        values = [s.get(key) for s in new]
        value = mean(values) if new and None not in values else None
        checks[key] = {"value": value, "ok": value is not None and low <= value <= high}
    parity = [float(n) for n in PARITY.findall(log)]
    checks["parity_nats"] = {"value": parity, "ok": bool(parity) and max(parity) <= MAX_PARITY}
    # The steps are the run's own first ones only if the call that trained them resumed nothing.
    resumed = "Resuming from checkpoint" in log
    checks["resumed"] = {"value": resumed, "ok": not resumed}
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}
