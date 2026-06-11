# → src/pi_lab/core/reference.py
"""Error measurement for pi estimates.

Producing an estimate (the job of `PiEstimator` subclasses) and judging that
estimate against the true value of pi are separate responsibilities. This module
owns the second one. It is the single place that knows how to obtain a
high-precision reference value of pi and how to compare an estimate against it.

The key design point is that ONE function measures both numeric regimes. An
estimate may be a plain float (from the elementary methods) or an mpmath.mpf
(from the high-precision methods); both are promoted to mpf and compared against
mpmath.pi at a chosen working precision, so callers never branch on type.
"""

from __future__ import annotations

import mpmath

from pi_lab.core.base import PiValue


def error_against_pi(estimate: PiValue, dps: int = 60) -> mpmath.mpf:
    """Return the absolute error |estimate - pi|, measured at `dps` digits.

    Args:
        estimate: A pi estimate, either a float or an mpmath.mpf.
        dps: The number of decimal digits of precision at which to evaluate the
            reference pi and perform the comparison. This MUST exceed the accuracy
            you are trying to resolve: to measure an estimate good to ~50 digits,
            use a dps comfortably above 50. For float estimates (accurate to
            about 15-16 digits) the default is far more than enough, and the
            measured error correctly bottoms out near 1e-16.

    Returns:
        The absolute error as an mpmath.mpf, evaluated at `dps` digits.
    """
    with mpmath.workdps(dps):
        # mpmath.mpf(estimate) losslessly promotes a float, or re-rounds an mpf,
        # to the current working precision; mpmath.pi is computed to `dps` digits.
        return abs(mpmath.mpf(estimate) - mpmath.pi)


if __name__ == "__main__":
    import math

    # Sanity checks for error measurement.

    # 1. A float estimate is handled; 3.14159 differs from pi at the 6th digit.
    e_float = error_against_pi(3.14159)
    assert e_float > 0
    assert e_float < mpmath.mpf("1e-5")

    # 2. The exact float math.pi lands within float64's limit (~1e-16).
    e_exact = error_against_pi(math.pi)
    assert e_exact < mpmath.mpf("1e-15")

    # 3. An mpf estimate good to ~30 digits measures as ~1e-30, and a dps of 60
    #    comfortably resolves it. We build the estimate by truncating pi itself.
    with mpmath.workdps(60):
        truncated = mpmath.mpf(mpmath.nstr(mpmath.pi, 31))  # ~31 significant figures
    e_mpf = error_against_pi(truncated, dps=60)
    assert e_mpf < mpmath.mpf("1e-28")
    assert e_mpf > mpmath.mpf("1e-33")

    # 4. Measuring pi against itself at the SAME precision gives exactly zero.
    with mpmath.workdps(60):
        pi_60 = +mpmath.pi
    assert error_against_pi(pi_60, dps=60) == 0

    print("reference.py: all sanity checks passed")
    print("error(3.14159)    =", mpmath.nstr(e_float, 4))
    print("error(math.pi)    =", mpmath.nstr(e_exact, 4))
    print("error(~30 digits) =", mpmath.nstr(e_mpf, 4))