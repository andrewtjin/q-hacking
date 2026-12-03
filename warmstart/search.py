TARGET, TOLERANCE, GRID = 0.06, 0.01, 10
LADDER = (0, 40, 80, 160)


def bracket(rates):
    high = min((s for s, r in rates.items() if r >= TARGET), default=None)
    low = max((s for s in rates if high is None or s < high), default=None)
    return low, high


def next_step(rates):
    for step in LADDER:
        if step not in rates:
            return step
        if rates[step] >= TARGET:
            break
    else:
        return None
    low, high = bracket(rates)
    # About one standard error at 1,252 samples: closer than this, more bisecting only chases noise.
    if low is None or high - low <= GRID or any(abs(rates[s] - TARGET) <= TOLERANCE for s in (low, high)):
        return None
    return low + (high - low) // (2 * GRID) * GRID


def choose(rates):
    return min((s for s in bracket(rates) if s is not None), key=lambda s: (abs(rates[s] - TARGET), s))
