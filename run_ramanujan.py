"""
Run Ramanujan's estimator and watch ~8 correct digits appear with every term.

We measure the error against mpmath.pi computed at HIGHER precision than the
estimate — because to judge a 50-digit answer you need a ruler finer than 50
digits. The error should fall by roughly 8 orders of magnitude per term, the
signature of linear (geometric) convergence with a very large per-term yield.

Run from the project root:
    python run_ramanujan.py
"""

import mpmath

from pi_lab.algorithms.ramanujan import estimate_pi_ramanujan


def main():
    reference_dps = 120
    mpmath.mp.dps = reference_dps
    pi_reference = +mpmath.pi  # π to 120 digits — our high-precision ruler

    print(f"Reference π (50 digits): {mpmath.nstr(pi_reference, 50)}\n")
    print(f"{'terms':>5}  {'absolute error':>16}  {'correct digits':>14}")
    print("-" * 42)
    for k in range(1, 13):
        estimate = estimate_pi_ramanujan(k, dps=reference_dps - 10)
        error = abs(estimate - pi_reference)
        digits = int(mpmath.floor(-mpmath.log10(error)))
        print(f"{k:>5}  {mpmath.nstr(error, 3):>16}  {digits:>14}")

    # ---- Sanity checks ------------------------------------------------------
    print("\nRunning sanity checks...")

    # 1) A single term already gives about 7 digits.
    assert abs(estimate_pi_ramanujan(1, dps=30) - pi_reference) < 1e-6, \
        "one term should already give ~7 digits"

    # 2) More terms reduce the error.
    assert abs(estimate_pi_ramanujan(5, dps=60) - pi_reference) < \
           abs(estimate_pi_ramanujan(4, dps=60) - pi_reference), \
        "more terms should reduce the error"

    # 3) Each term adds many digits: the error shrinks by far more than 1e6 per term.
    e3 = abs(estimate_pi_ramanujan(3, dps=60) - pi_reference)
    e4 = abs(estimate_pi_ramanujan(4, dps=60) - pi_reference)
    assert e3 / e4 > 1e6, f"each term should add ~8 digits, got factor {float(e3 / e4):.1e}"

    # 4) Ten terms at high precision reach ~80 digits — impossible in float64.
    assert abs(estimate_pi_ramanujan(10, dps=100) - pi_reference) < mpmath.mpf(10) ** (-70), \
        "10 terms should give ~80 digits"

    print("All sanity checks passed.")


if __name__ == "__main__":
    main()