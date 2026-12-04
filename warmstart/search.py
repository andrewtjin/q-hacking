TARGET, TOLERANCE, GRID = 0.06, 0.01, 5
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
    steps = [s for s in bracket(rates) if s is not None]
    # Far under the target, the untrained start is no warm-start, however far over a trained step is.
    trained = [s for s in steps if s or abs(rates[s] - TARGET) <= TOLERANCE]
    return min(trained or steps, key=lambda s: (abs(rates[s] - TARGET), s))


def scan(rates, measure, steps):
    # The steps as given, up to the first one at the target: over it, or within tolerance under it.
    for step in steps:
        rates[step] = measure(step)
        if rates[step] >= TARGET - TOLERANCE:
            break
    return choose(rates)


def walk(rates, measure, limit):
    # A measurement is a GPU call: `limit` bounds the trained steps measured, step 0 apart.
    while len(rates) <= limit and (step := next_step(rates)) is not None:
        rates[step] = measure(step)
    return choose(rates)
