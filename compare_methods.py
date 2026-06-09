"""
Compare Monte Carlo against Gregory–Leibniz on the SAME counts, reporting each
method's error so we can study how differently they converge.

Run from the project root:
    python compare_methods.py
"""

import math

from pi_lab.algorithms.leibniz import estimate_pi_leibniz
from pi_lab.algorithms.monte_carlo import estimate_pi_monte_carlo


def main():
    counts = [10, 100, 1_000, 10_000, 100_000, 1_000_000]

    print(f"True value of π: {math.pi:.15f}\n")
    print(f"{'N':>10}  {'Leibniz error':<16}  {'Monte Carlo error':<18}")
    print("-" * 48)

    for n in counts:
        leibniz_err = abs(estimate_pi_leibniz(n) - math.pi)
        mc_err = abs(estimate_pi_monte_carlo(n, seed=42) - math.pi)  # fixed seed -> reproducible
        print(f"{n:>10,}  {leibniz_err:<16.2e}  {mc_err:<18.2e}")


if __name__ == "__main__":
    main()