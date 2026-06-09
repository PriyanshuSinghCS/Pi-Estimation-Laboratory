"""
Demonstrate catastrophic cancellation in Archimedes' recurrence.

Both the naive recurrence  S_2n = sqrt(2 - sqrt(4 - S²))  and the rationalized
one  S_2n = S / sqrt(2 + sqrt(4 - S²))  are mathematically exact. But as the sides
shrink, the naive form subtracts two nearly-equal numbers and loses precision,
while the stable form does not. This script runs both side by side.

Run from the project root:
    python archimedes_stability.py
"""

import math

from pi_lab.algorithms.archimedes import estimate_pi_archimedes


def main():
    print("Stable vs. naive Archimedes recurrence — error of the midpoint estimate:\n")
    print(f"{'doublings':>9}  {'sides':>14}  {'stable error':<14}  {'naive error':<14}")
    print("-" * 60)

    for k in range(0, 31):
        stable_err = abs(estimate_pi_archimedes(k, stable=True) - math.pi)
        naive_err = abs(estimate_pi_archimedes(k, stable=False) - math.pi)
        print(f"{k:>9}  {6 * 2**k:>14,}  {stable_err:<14.2e}  {naive_err:<14.2e}")

    print("\nThe stable recurrence drives the error to machine precision and holds it there.")
    print("The naive recurrence bottoms out near 8-9 digits, then DIVERGES: as the sides")
    print("shrink, the subtraction 2 - sqrt(4 - S²) cancels away its significant digits,")
    print("and further doublings only amplify the noise — more work, a worse answer.")


if __name__ == "__main__":
    main()