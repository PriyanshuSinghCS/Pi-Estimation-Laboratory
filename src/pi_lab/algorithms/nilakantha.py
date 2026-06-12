"""
Nilakantha series estimator for π.

The Kerala-school series (Nilakantha Somayaji, c. 1501):

    π = 3 + 4/(2·3·4) − 4/(4·5·6) + 4/(6·7·8) − 4/(8·9·10) + ...

The k-th correction term (k = 1, 2, 3, ...) is

    (-1)^(k+1) · 4 / [(2k)(2k+1)(2k+2)] ,

an alternating sign over the product of three consecutive integers starting at an
even number. Because that denominator grows like (2k)³, the terms shrink like
1/k³ — far faster than the Gregory–Leibniz terms, which shrink only like 1/k. That
single difference is why this series converges so much faster (see compare_series.py).

Like Leibniz, it is an alternating series, so consecutive partial sums straddle π,
giving free upper and lower bounds. And like every series method here, it is fully
deterministic — no seeds.
"""

import math
from pi_lab.core.base import PiEstimator
from pi_lab.core.registry import register

def estimate_pi_nilakantha(num_terms):
    """Estimate π with the leading 3 plus `num_terms` Nilakantha correction terms.

    Args:
        num_terms: How many correction terms to add to the leading 3. Must be >= 1.
            More terms means more accuracy; the error falls like ~1/num_terms³.

    Returns:
        float: the estimate of π.

    Raises:
        ValueError: if `num_terms` is less than 1.
    """
    if num_terms < 1:
        raise ValueError(f"num_terms must be at least 1, got {num_terms}")

    total = 3.0
    for k in range(1, num_terms + 1):
        m = 2 * k  # the even number starting this term's triple: 2, 4, 6, ...
        # (-1)^(k+1) alternates +, -, +, ...; the denominator is three consecutive
        # integers. This line is a direct translation of the series formula.
        total += (-1) ** (k + 1) * 4 / (m * (m + 1) * (m + 2))
    return total

@register
class NilakanthaEstimator(PiEstimator):
    """Nilakantha series as a PiEstimator.

    A thin adapter over `estimate_pi_nilakantha`, identical in structure to
    LeibnizEstimator: the free function stays the single source of truth, and
    this class only wraps it in the uniform interface. The ONLY metadata that
    differs from Leibniz is the name -- both are deterministic float series
    measured in terms -- which is why this conversion adds no new contract surface.
    """

    name = "Nilakantha"
    effort_unit = "terms"
    # is_stochastic, produces_bounds, uses_arbitrary_precision all stay False:
    # like Leibniz, Nilakantha is deterministic, gives no bracket, returns a float.

    def estimate(self, n: int) -> float:
        return estimate_pi_nilakantha(n)