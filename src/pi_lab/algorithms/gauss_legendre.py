"""
Gauss–Legendre (Brent–Salamin) estimator for π (1976).

Built on the arithmetic-geometric mean (AGM). Starting from

    a = 1,   b = 1/√2,   t = 1/4,   p = 1,

each iteration updates

    a' = (a + b) / 2            (arithmetic mean)
    b' = √(a · b)               (geometric mean)
    t  = t − p · (a − a')²      (running correction, builds the E-integral term)
    p  = 2p                     (doubling weight)

and the estimate after each step is

    π ≈ (a' + b')² / (4 t').

The AGM gap squares every step, so the number of correct digits DOUBLES each
iteration — quadratic convergence. The b = 1/√2 start fixes the modulus to the
self-complementary value k = 1/√2, where Legendre's relation between the complete
elliptic integrals K and E collapses to its simplest form; that relation is what
converts the AGM (which yields K) into π.

Quadratic convergence overruns float64 by the third iteration, so this estimator
uses mpmath and RETURNS AN mpf. Precision is set by `dps` and scoped with workdps.
"""

import mpmath


def estimate_pi_gauss_legendre(num_iterations, dps=50):
    """Estimate π with `num_iterations` Gauss–Legendre iterations at `dps` digits.

    Args:
        num_iterations: Number of AGM iterations. Must be >= 1. Each iteration
            roughly DOUBLES the number of correct digits.
        dps: Target precision in decimal places. Should exceed the digits expected
            (digits roughly double per step: ~3, 8, 19, 41, 84, ...).

    Returns:
        mpmath.mpf: the estimate of π, accurate to about `dps` digits.

    Raises:
        ValueError: if `num_iterations` is less than 1.
    """
    if num_iterations < 1:
        raise ValueError(f"num_iterations must be at least 1, got {num_iterations}")

    with mpmath.workdps(dps + 10):  # guard digits; workdps leaves global precision alone
        a = mpmath.mpf(1)
        b = 1 / mpmath.sqrt(2)
        t = mpmath.mpf(1) / 4
        p = mpmath.mpf(1)

        for _ in range(num_iterations):
            a_next = (a + b) / 2
            b_next = mpmath.sqrt(a * b)
            # Update t with the OLD p and OLD a before they change.
            t = t - p * (a - a_next) ** 2
            p = 2 * p
            a, b = a_next, b_next

        return (a + b) ** 2 / (4 * t)