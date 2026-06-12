"""
Chudnovsky algorithm for π (Chudnovsky brothers, 1988).

    1/π = 12 · Σ_{k=0}^∞  (-1)^k (6k)! (545140134k + 13591409)
                          / [ (3k)! (k!)^3 · 640320^(3k + 3/2) ]

Pulling 640320^(3/2) out front and simplifying (640320 = 64·10005, so
640320^(3/2) = 8·640320·√10005 = 5122560·√10005, and 5122560/12 = 426880) gives
the form we compute:

    π = 426880·√10005 / S ,
    S = Σ_{k=0}^∞ (-1)^k (6k)! (13591409 + 545140134k) / [ (3k)! (k!)^3 · 640320^(3k) ]

The base 640320^3 = 262537412640768000 ≈ 2.6×10^17 comes from the j-invariant at
the discriminant −163 (the most extreme class-number-1 case — the same number
behind e^(π√163) ≈ 640320^3 + 744). It overwhelms the factorial growth, so each
term adds about 14.18 correct digits: the fastest algorithm in this project and
the one used for modern world-record computations of π.

A single term already gives ~13 digits, overrunning float64 immediately, so this
is built on mpmath and RETURNS AN mpf, with precision scoped by mpmath.workdps so
it never disturbs global precision state.
"""

import mpmath
from pi_lab.core.base import PiEstimator
from pi_lab.core.registry import register

def estimate_pi_chudnovsky(num_terms, dps=50):
    """Estimate π using `num_terms` terms of the Chudnovsky series at `dps` digits.

    Args:
        num_terms: How many terms (k = 0 .. num_terms-1) to sum. Must be >= 1.
            Each term adds about 14 correct digits, so very few are needed.
        dps: Target precision in decimal places. Should comfortably exceed the
            digits you expect (≈ 14 × num_terms).

    Returns:
        mpmath.mpf: the estimate of π, accurate to about `dps` digits.

    Raises:
        ValueError: if `num_terms` is less than 1.
    """
    if num_terms < 1:
        raise ValueError(f"num_terms must be at least 1, got {num_terms}")

    # Guard digits, scoped so global precision is left untouched.
    with mpmath.workdps(dps + 10):
        series_sum = mpmath.mpf(0)
        for k in range(num_terms):
            # The k-th term, written to mirror the formula. The (-1)^k makes the
            # series alternating; mpmath keeps every factor at working precision.
            numerator = mpmath.factorial(6 * k) * (13591409 + 545140134 * k)
            denominator = (
                mpmath.factorial(3 * k) * mpmath.factorial(k) ** 3
                * mpmath.mpf(640320) ** (3 * k)
            )
            series_sum += (-1) ** k * numerator / denominator

        # π = 426880·√10005 / S
        return 426880 * mpmath.sqrt(10005) / series_sum

@register    
class ChudnovskyEstimator(PiEstimator):
    """Chudnovsky's series as a PiEstimator.

    Wraps `estimate_pi_chudnovsky`. Architecturally identical to RamanujanEstimator
    -- arbitrary precision, dps in the constructor, mpf return -- differing only in
    the name and the delegated function. (Mathematically it is the faster series,
    ~14 digits/term, but that speed lives entirely inside the untouched function.)
    """

    name = "Chudnovsky"
    effort_unit = "terms"
    uses_arbitrary_precision = True
    # is_stochastic and produces_bounds stay False: deterministic, single value.

    def __init__(self, dps: int = 50):
        # Decimal places of precision for the mpf result; passed to estimate().
        self.dps = dps

    def estimate(self, n: int) -> mpmath.mpf:
        return estimate_pi_chudnovsky(n, dps=self.dps)