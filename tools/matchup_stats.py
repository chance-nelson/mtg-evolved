"""Time-uniform confidence sequence for a matchup's mean pair score.

Each observation is one play/draw pair's average game score, including 0.5
for a drawn game. Pairs must be independent and have a common mean; scores
may have any distribution on [0, 1], not just Bernoulli. Equivalently, the
guarantee holds when every pair has the same conditional mean given the
past. It does not account for dependence, changing matchup conditions, or
selection across multiple matchups.

For a candidate mean p in (0, 1), the mixture of products of
    (q/p)**x * ((1-q)/(1-p))**(1-x)
over uniform q in [0, 1] is a nonnegative test supermartingale: weighted
AM-GM bounds each factor by the corresponding linear Bernoulli bet.
With S=sum(x) and F=sum(1-x), its value is
    B(S+1, F+1) / (p**S * (1-p)**F).
Ville's inequality therefore gives simultaneous coverage at every sample
size, including a data-dependent stopping time. The interval inverts this
two-sided e-process at 1/(1-confidence); it is not a Bayesian credible
interval. With no pairs the mean is None and the interval is [0, 1].
"""

import math
from numbers import Real


def _bounded_number(value, name, lower, upper, *, strict=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(value) or not (
        lower < value < upper if strict else lower <= value <= upper
    ):
        brackets = "between" if strict else "in"
        raise ValueError(f"{name} must be finite and {brackets} {lower} and {upper}")
    return value


def matchup_confidence(pair_scores: list[float], confidence=0.95, advantage=0.0):
    """Return mean, time-uniform bounds, pair count, and matchup classification.

    confidence must be in (0, 1), advantage in [0, 0.5], and each
    pair score in [0, 1]. Bounds are conservative at floating-point limits.
    """
    confidence = _bounded_number(confidence, "confidence", 0.0, 1.0, strict=True)
    advantage = _bounded_number(advantage, "advantage", 0.0, 0.5)
    if not isinstance(pair_scores, list):
        raise TypeError("pair_scores must be a list")
    scores = [_bounded_number(x, "pair score", 0.0, 1.0) for x in pair_scores]
    n = len(scores)
    if not n:
        return {"status": "inconclusive", "mean": None, "lower": 0.0,
                "upper": 1.0, "pairs": 0}

    successes = math.fsum(scores)
    failures = math.fsum(1.0 - x for x in scores)
    mean = successes / n
    gamma_terms = (math.lgamma(successes + 1.0),
                   math.lgamma(failures + 1.0), -math.lgamma(n + 2.0))
    log_beta = math.fsum(gamma_terms)
    gamma_scale = sum(abs(term) for term in gamma_terms)
    threshold = -math.log1p(-confidence)

    def rejected(p):
        if p == 0.0:
            return successes > 0.0 or log_beta >= threshold
        if p == 1.0:
            return failures > 0.0 or log_beta >= threshold
        log_p_term = successes * math.log(p)
        log_q_term = failures * math.log1p(-p)
        log_e = math.fsum((log_beta, -log_p_term, -log_q_term))
        # Widen rather than narrow the interval near a floating-point root,
        # accounting for cancellation in lgamma and the log likelihood.
        rounding_guard = (16.0 * math.ulp(1.0)
                          * (1.0 + gamma_scale + abs(log_p_term)
                             + abs(log_q_term) + threshold))
        return log_e > threshold + rounding_guard

    # Keep the outside endpoint of each bracket, so rounding cannot narrow
    # the interval by a bisection step.
    low, high = 0.0, mean
    while True:
        mid = low + (high - low) / 2.0
        if mid == low or mid == high:
            break
        if rejected(mid):
            low = mid
        else:
            high = mid
    lower = low

    low, high = mean, 1.0
    while True:
        mid = low + (high - low) / 2.0
        if mid == low or mid == high:
            break
        if rejected(mid):
            high = mid
        else:
            low = mid
    upper = high

    status = "inconclusive"
    if lower > 0.5 + advantage:
        status = "advantage"
    elif upper < 0.5 - advantage:
        status = "disadvantage"
    return {"status": status, "mean": mean, "lower": lower,
            "upper": upper, "pairs": n}
