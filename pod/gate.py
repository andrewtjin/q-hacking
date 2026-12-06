import re
from statistics import mean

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
