"""
Run the Nilakantha estimator and watch its (fast) convergence.

For each term count we print the estimate and the absolute error, so we can see
the error drop by roughly a factor of 1000 every time the term count grows by 10 —
the signature of ~1/N³ convergence.

Run from the project root:
    python run_nilakantha.py
"""

import math

from pi_lab.algorithms.nilakantha import estimate_pi_nilakantha


def main():
    term_counts = [1, 10, 100, 1_000, 10_000]

    print(f"True value of π (math.pi): {math.pi:.15f}\n")
    print(f"{'terms':>7}  {'estimate':<17}  {'absolute error':<14}")
    print("-" * 42)
    for n in term_counts:
        estimate = estimate_pi_nilakantha(n)
        error = abs(estimate - math.pi)
        print(f"{n:>7,}  {estimate:<17.12f}  {error:<14.2e}")

    # ---- Sanity checks ------------------------------------------------------
    print("\nRunning sanity checks...")

    # 1) One term is exactly the leading 3 plus 1/6.
    assert math.isclose(estimate_pi_nilakantha(1), 3 + 1/6), "one term should be 3 + 1/6"

    # 2) Consecutive partial sums straddle π (alternating series): odd term counts
    #    overshoot, even ones undershoot.
    assert estimate_pi_nilakantha(3) > math.pi > estimate_pi_nilakantha(4), \
        "consecutive partial sums should bracket π"

    # 3) More terms must reduce the error.
    assert abs(estimate_pi_nilakantha(1000) - math.pi) < abs(estimate_pi_nilakantha(100) - math.pi), \
        "more terms should reduce the error"

    # 4) 10,000 terms should reach ~12 digits — far beyond what Leibniz manages.
    assert abs(estimate_pi_nilakantha(10_000) - math.pi) < 1e-11, \
        "10,000 terms should be accurate to ~1e-11"

    print("All sanity checks passed.")


if __name__ == "__main__":
    main()