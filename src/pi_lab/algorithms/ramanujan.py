"""
Ramanujan's series estimator for π (1914).

    1/π = (2√2 / 9801) · Σ_{k=0}^∞  (4k)! · (1103 + 26390k) / [ (k!)^4 · 396^(4k) ]

which we rearrange to compute π directly:

    π = 9801 / (2√2 · S),   where S is the sum above.

Each term shrinks by a factor of about 396^4 / 256 ≈ 10^8, so every single term
adds roughly EIGHT correct digits. That is so fast it overruns float64 (which
holds only ~15-16 digits) after just two terms — so this estimator is built on
mpmath for arbitrary precision, and it RETURNS AN mpf, not a float, because the
whole point is to keep the extra digits.

The working precision is controlled by the `dps` (decimal places) argument and
scoped with mpmath.workdps, so calling this never disturbs global precision state
(the same discipline as the local RNG in the Monte Carlo estimator).
"""

import mpmath
from pi_lab.core.base import PiEstimator
from pi_lab.core.registry import register

def estimate_pi_ramanujan(num_terms, dps=50):
    """Estimate π using `num_terms` terms of Ramanujan's series at `dps` digits.

    Args:
        num_terms: How many series terms (k = 0 .. num_terms-1) to sum. Must be
            >= 1. Each term adds about 8 correct digits, so a handful suffices.
        dps: Target precision in decimal places. Must comfortably exceed the
            digits you expect (≈ 8 × num_terms), or the result saturates early.

    Returns:
        mpmath.mpf: the estimate of π, accurate to about `dps` digits.

    Raises:
        ValueError: if `num_terms` is less than 1.
    """
    if num_terms < 1:
        raise ValueError(f"num_terms must be at least 1, got {num_terms}")

    # Work a few guard digits above the target so rounding doesn't nibble the
    # last requested digits; workdps scopes this, leaving global precision alone.
    with mpmath.workdps(dps + 10):
        series_sum = mpmath.mpf(0)
        for k in range(num_terms):
            # The k-th term, written to mirror the formula. mpmath.factorial and
            # the mpf power keep every factor at the working precision.
            term = (mpmath.factorial(4 * k) * (1103 + 26390 * k)) / (
                mpmath.factorial(k) ** 4 * mpmath.mpf(396) ** (4 * k)
            )
            series_sum += term

        # 1/π = (2√2 / 9801) · S   =>   π = 9801 / (2√2 · S)
        return 9801 / (2 * mpmath.sqrt(2) * series_sum)
    
@register
class RamanujanEstimator(PiEstimator):
    """Ramanujan's series as a PiEstimator.

    Wraps `estimate_pi_ramanujan`. First arbitrary-precision estimator: it sets
    uses_arbitrary_precision=True and returns an mpmath.mpf. The decimal precision
    `dps` is per-instance configuration, passed through to the delegated function,
    so the runtime call estimate(n) stays uniform across all estimators.
    """

    name = "Ramanujan"
    effort_unit = "terms"
    uses_arbitrary_precision = True
    # is_stochastic and produces_bounds stay False: deterministic, single value.

    def __init__(self, dps: int = 50):
        # Decimal places of precision for the mpf result; passed to estimate().
        self.dps = dps

    def estimate(self, n: int) -> mpmath.mpf:
        return estimate_pi_ramanujan(n, dps=self.dps)