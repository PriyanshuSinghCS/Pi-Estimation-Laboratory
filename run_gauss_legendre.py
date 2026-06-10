"""
Run the Gauss–Legendre estimator and watch the correct digits DOUBLE each iteration.

Error is measured against mpmath.pi at higher precision than the estimate. The
digit count should roughly double per step (≈ 2, 8, 19, 41, 84, ...) — the
signature of quadratic convergence.

Run from the project root:
    python run_gauss_legendre.py
"""

import mpmath

from pi_lab.algorithms.gauss_legendre import estimate_pi_gauss_legendre


def main():
    reference_dps = 800
    mpmath.mp.dps = reference_dps
    pi_reference = +mpmath.pi  # π to 800 digits — finer than anything we'll measure

    print(f"Reference π (50 digits): {mpmath.nstr(pi_reference, 50)}\n")
    print(f"{'iteration':>9}  {'absolute error':>16}  {'correct digits':>14}")
    print("-" * 46)
    for n in range(1, 9):
        estimate = estimate_pi_gauss_legendre(n, dps=reference_dps - 10)
        error = abs(estimate - pi_reference)
        digits = int(mpmath.floor(-mpmath.log10(error)))
        print(f"{n:>9}  {mpmath.nstr(error, 3):>16}  {digits:>14}")

    # ---- Sanity checks ------------------------------------------------------
    print("\nRunning sanity checks...")

    # 1) One iteration is a crude start — about 3 digits.
    assert abs(estimate_pi_gauss_legendre(1, dps=30) - pi_reference) < 1e-2, \
        "one iteration should give ~3 digits"

    # 2) Quadratic convergence: the error at step n+1 beats the SQUARE of step n's.
    e2 = abs(estimate_pi_gauss_legendre(2, dps=60) - pi_reference)
    e3 = abs(estimate_pi_gauss_legendre(3, dps=60) - pi_reference)
    assert e3 < e2 ** 2, f"error should roughly square each step: e3={float(e3):.1e}, e2^2={float(e2**2):.1e}"

    # 3) More iterations reduce the error.
    assert abs(estimate_pi_gauss_legendre(5, dps=200) - pi_reference) < \
           abs(estimate_pi_gauss_legendre(4, dps=200) - pi_reference), \
        "more iterations should reduce the error"

    # 4) Seven iterations reach ~340 digits — impossible in float64.
    assert abs(estimate_pi_gauss_legendre(7, dps=400) - pi_reference) < mpmath.mpf(10) ** (-300), \
        "7 iterations should give ~340 digits"

    print("All sanity checks passed.")


if __name__ == "__main__":
    main()