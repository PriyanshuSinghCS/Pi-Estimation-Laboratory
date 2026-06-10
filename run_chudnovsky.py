"""
Run the Chudnovsky algorithm and watch ~14 correct digits appear with every term.

We measure the error against mpmath.pi at higher precision than the estimate. The
error should fall by about 14 orders of magnitude per term — the steepest linear
convergence in the project.

Run from the project root:
    python run_chudnovsky.py
"""

import mpmath

from pi_lab.algorithms.chudnovsky import estimate_pi_chudnovsky


def main():
    reference_dps = 200
    mpmath.mp.dps = reference_dps
    pi_reference = +mpmath.pi  # π to 200 digits — the ruler

    print(f"Reference π (50 digits): {mpmath.nstr(pi_reference, 50)}\n")
    print(f"{'terms':>5}  {'absolute error':>16}  {'correct digits':>14}")
    print("-" * 42)
    for k in range(1, 11):
        estimate = estimate_pi_chudnovsky(k, dps=reference_dps - 10)
        error = abs(estimate - pi_reference)
        digits = int(mpmath.floor(-mpmath.log10(error)))
        print(f"{k:>5}  {mpmath.nstr(error, 3):>16}  {digits:>14}")

    # ---- Sanity checks ------------------------------------------------------
    print("\nRunning sanity checks...")

    # 1) A single term already gives about 13 digits.
    assert abs(estimate_pi_chudnovsky(1, dps=30) - pi_reference) < 1e-12, \
        "one term should already give ~13 digits"

    # 2) More terms reduce the error.
    assert abs(estimate_pi_chudnovsky(5, dps=100) - pi_reference) < \
           abs(estimate_pi_chudnovsky(4, dps=100) - pi_reference), \
        "more terms should reduce the error"

    # 3) Each term adds ~14 digits: the error shrinks by far more than 1e10 per term.
    e3 = abs(estimate_pi_chudnovsky(3, dps=100) - pi_reference)
    e4 = abs(estimate_pi_chudnovsky(4, dps=100) - pi_reference)
    assert e3 / e4 > 1e10, f"each term should add ~14 digits, got factor {float(e3 / e4):.1e}"

    # 4) Ten terms reach ~140 digits — far beyond anything before this phase.
    assert abs(estimate_pi_chudnovsky(10, dps=160) - pi_reference) < mpmath.mpf(10) ** (-130), \
        "10 terms should give ~140 digits"

    print("All sanity checks passed.")


if __name__ == "__main__":
    main()