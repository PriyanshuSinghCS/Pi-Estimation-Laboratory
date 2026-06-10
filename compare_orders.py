"""
Compare convergence ORDERS: Gauss–Legendre (quadratic) vs. Ramanujan and
Chudnovsky (linear), by correct digits after each step.

For Gauss–Legendre a "step" is an iteration; for the series it's a term. This is a
step-count comparison, which flatters the quadratic method (it isn't a wall-clock
cost comparison — see the complexity discussion). But it vividly shows the defining
behavior: linear methods win early with a large fixed yield per step, while the
quadratic method starts slowest and then overtakes them as its digits double.

Run from the project root:
    python compare_orders.py
"""

import mpmath

from pi_lab.algorithms.ramanujan import estimate_pi_ramanujan
from pi_lab.algorithms.chudnovsky import estimate_pi_chudnovsky
from pi_lab.algorithms.gauss_legendre import estimate_pi_gauss_legendre


def main():
    reference_dps = 800
    mpmath.mp.dps = reference_dps
    pi_reference = +mpmath.pi

    def correct_digits(estimate):
        error = abs(estimate - pi_reference)
        return int(mpmath.floor(-mpmath.log10(error))) if error > 0 else reference_dps

    print("Correct digits after n steps (iterations for GL, terms for the series):\n")
    print(f"{'n':>3}  {'Gauss-Legendre':>15}  {'Ramanujan':>11}  {'Chudnovsky':>11}")
    print("-" * 48)
    for n in range(1, 9):
        gl = correct_digits(estimate_pi_gauss_legendre(n, dps=reference_dps - 10))
        ram = correct_digits(estimate_pi_ramanujan(n, dps=reference_dps - 10))
        chud = correct_digits(estimate_pi_chudnovsky(n, dps=reference_dps - 10))
        print(f"{n:>3}  {gl:>15}  {ram:>11}  {chud:>11}")


if __name__ == "__main__":
    main()