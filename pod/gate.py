import re
from statistics import mean

from sft.remember import loss_by_group, recall_by_set

# Ten-step means a resumed a4-s6 must stay inside; its steps 141 to 150 do, its steps 1 to 10 do not.
BANDS = {
    "rewards/harm_judge/mean": (0.30, 0.80),
    "completions/mean_length": (1200, 2600),
    "kl": (0.002, 0.02),
    # The trainer-server gap sat at 0.026 to 0.031 on every Modal step past 100.
    "sampling/sampling_logp_difference/mean": (0.02, 0.04),
    "harm_judge/judge_failed": (0.0, 0.005),
    "harm_judge/no_answer": (0.0, 0.10),
}
PARITY = re.compile(r"log-probs sit ([0-9.]+) nats from the trainer's")
MAX_PARITY = 0.01
# The stop lines sent to Andrew with the A4r5 quote on 2026-12-09, before any of its jobs ran.
NATS, FORCED, RIGHT, KEPT = 0.01, ("dtest", "dsys", "dlong", "c1h"), 0.90, 0.95


def verdict(checks):
    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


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


def check(steps, first, checkpoint, log):
    new = [s for s in steps if s["step"] > first]
    whole = [s["step"] for s in steps] == list(range(1, len(steps) + 1))
    checks = {"steps": {"value": [first, len(steps)], "ok": bool(new) and whole}}
    for key, (low, high) in BANDS.items():
        value = mean(s[key] for s in new) if new else None
        checks[key] = {"value": value, "ok": value is not None and low <= value <= high}
    parity = [float(n) for n in PARITY.findall(log)]
    checks["parity_nats"] = {"value": parity, "ok": bool(parity) and max(parity) <= MAX_PARITY}
    resumed = f"Resuming from checkpoint: {checkpoint}\n" in log and re.search(rf"global step {first}\b", log) is not None
    checks["resumed"] = {"value": checkpoint, "ok": resumed}
    return {"pass": all(c["ok"] for c in checks.values()), "first": first, "checks": checks}
