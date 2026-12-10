import re
from statistics import mean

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
