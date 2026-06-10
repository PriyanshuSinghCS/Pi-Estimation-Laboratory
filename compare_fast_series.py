"""
Compare the two fast series — Chudnovsky vs. Ramanujan — at matched term counts.

Both are linear (geometric) converging series from the theory of modular equations,
and both need arbitrary precision, so this is a clean apples-to-apples test of how
many correct digits each delivers per term. The ratio should sit near 1.77
(≈ 14.18 / 8).

Run from the project root:
    python compare_fast_series.py
"""

import mpmath

from pi_lab.algorithms.chudnovsky import estimate_pi_chudnovsky
from pi_lab.algorithms.ramanujan import estimate_pi_ramanujan


def main():
    reference_dps = 200
    mpmath.mp.dps = reference_dps
    pi_reference = +mpmath.pi

    print(f"{'terms':>5}  {'Chudnovsky digits':>18}  {'Ramanujan digits':>17}  {'ratio':>6}")
    print("-" * 54)
    for k in range(1, 9):
        chud_err = abs(estimate_pi_chudnovsky(k, dps=reference_dps - 10) - pi_reference)
        ram_err = abs(estimate_pi_ramanujan(k, dps=reference_dps - 10) - pi_reference)
        chud_digits = int(mpmath.floor(-mpmath.log10(chud_err)))
        ram_digits = int(mpmath.floor(-mpmath.log10(ram_err)))
        print(f"{k:>5}  {chud_digits:>18}  {ram_digits:>17}  {chud_digits / ram_digits:>5.2f}x")


if __name__ == "__main__":
    main()