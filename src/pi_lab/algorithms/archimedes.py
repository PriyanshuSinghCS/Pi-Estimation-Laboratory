"""
Archimedes' polygon estimator for π.

Trap a unit circle between a regular polygon inscribed inside it and one
circumscribed around it. The inscribed perimeter underestimates the circumference
(2π) and the circumscribed perimeter overestimates it, so we get a rigorous
sandwich on π that tightens as we double the number of sides.

We track the inscribed side length S, starting from a hexagon (6 sides), where
S = 1 (the inscribed hexagon's side equals the radius). Doubling the sides uses
the half-angle recurrence. The naive form,

    S_2n = sqrt(2 - sqrt(4 - S²)),

is mathematically exact but suffers CATASTROPHIC CANCELLATION as S shrinks toward
zero (it subtracts two nearly-equal numbers). Rationalizing by the conjugate gives
the algebraically identical but numerically STABLE form,

    S_2n = S / sqrt(2 + sqrt(4 - S²)),

which we use by default. The `stable=False` path exists only so we can DEMONSTRATE
the cancellation (see archimedes_stability.py).

From the current side S at n sides:
    lower bound (inscribed)     = n * S / 2
    upper bound (circumscribed) = lower / sqrt(1 - (S/2)²)

Unlike Monte Carlo, this method is fully deterministic — no seeds, identical every run.
"""

import math
from pi_lab.core.base import PiEstimator
from pi_lab.core.registry import register


def archimedes_bounds(num_doublings, stable=True):
    """Return (lower, upper), a rigorous bracket on π, after `num_doublings` doublings.

    Args:
        num_doublings: How many times to double the hexagon. Must be >= 0.
            0 is the hexagon itself (6 sides); each step doubles the side count.
        stable: Use the cancellation-free recurrence (True) or the naive one (False).

    Returns:
        (lower, upper): floats with lower < π < upper (in exact arithmetic).

    Raises:
        ValueError: if `num_doublings` is negative.
    """
    if num_doublings < 0:
        raise ValueError(f"num_doublings must be >= 0, got {num_doublings}")

    n = 6        # start with a hexagon
    s = 1.0      # inscribed hexagon side length (= radius) for the unit circle

    for _ in range(num_doublings):
        if stable:
            # Rationalized half-angle recurrence: the addition 2 + sqrt(...) is
            # benign, so no cancellation occurs.
            s = s / math.sqrt(2 + math.sqrt(4 - s * s))
        else:
            # Naive half-angle recurrence: 2 - sqrt(4 - s²) subtracts two nearly
            # equal numbers as s shrinks, losing precision catastrophically.
            s = math.sqrt(2 - math.sqrt(4 - s * s))
        n *= 2

    lower = n * s / 2                            # inscribed perimeter / 2  -> under-estimate
    upper = lower / math.sqrt(1 - (s / 2) ** 2)  # circumscribed bound       -> over-estimate
    return lower, upper


def estimate_pi_archimedes(num_doublings, stable=True):
    """Best single estimate of π: the midpoint of the Archimedean bounds.

    The midpoint sits between two bounds that straddle π, so it's a touch more
    accurate than either bound alone.
    """
    lower, upper = archimedes_bounds(num_doublings, stable=stable)
    return (lower + upper) / 2

@register
class ArchimedesEstimator(PiEstimator):
    """Archimedes' polygon doubling as a PiEstimator.

    Wraps `estimate_pi_archimedes` (the midpoint) and `archimedes_bounds` (the
    bracket). First estimator to expose the bounds() capability: it sets
    produces_bounds=True and overrides bounds() to delegate to archimedes_bounds.
    The stable/naive recurrence choice is per-instance configuration, passed to
    both delegated functions, so the runtime calls estimate(n) and bounds(n) stay
    uniform.
    """

    name = "Archimedes"
    effort_unit = "doublings"
    produces_bounds = True
    # is_stochastic and uses_arbitrary_precision stay False: deterministic, float.

    def __init__(self, stable: bool = True):
        # Selects the numerically stable recurrence (default) vs the naive,
        # cancellation-prone one; passed through to both estimate() and bounds().
        self.stable = stable

    def estimate(self, n: int) -> float:
        # n = number of doublings; n=0 is the starting hexagon (valid for Archimedes).
        return estimate_pi_archimedes(n, stable=self.stable)

    def bounds(self, n: int) -> tuple[float, float]:
        # Overrides the base stub: pi is bracketed by inscribed/circumscribed polygons.
        return archimedes_bounds(n, stable=self.stable)