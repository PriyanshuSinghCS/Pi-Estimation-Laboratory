"""
Compare the two series — Gregory–Leibniz vs. Nilakantha — at matched term counts.

Both are alternating series summed one term at a time, so comparing them at the
same number of terms is a fair, apples-to-apples test: each does the same amount of
work per term, and the only difference is the shape of the terms — which is exactly
what we want to isolate.

Run from the project root:
    python compare_series.py
"""

import math

from pi_lab.algorithms.leibniz import estimate_pi_leibniz
from pi_lab.algorithms.nilakantha import estimate_pi_nilakantha


def main():
    counts = [5, 10, 50, 100, 500, 1_000, 5_000]

    print(f"True value of π: {math.pi:.15f}\n")
    print(f"{'terms':>7}  {'Leibniz error':<16}  {'Nilakantha error':<18}  {'speedup':>13}")
    print("-" * 62)
    for n in counts:
        leibniz_err = abs(estimate_pi_leibniz(n) - math.pi)
        nilakantha_err = abs(estimate_pi_nilakantha(n) - math.pi)
        speedup = leibniz_err / nilakantha_err
        print(f"{n:>7,}  {leibniz_err:<16.2e}  {nilakantha_err:<18.2e}  {speedup:>12,.0f}x")


if __name__ == "__main__":
    main()