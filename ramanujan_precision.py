"""
Showcase: Ramanujan + arbitrary precision computes π to a precision no float64
method can reach.

float64 holds only ~15-16 significant digits, so Leibniz, Nilakantha, Archimedes,
and Monte Carlo all hit a hard wall there no matter how long they run. Ramanujan
with mpmath has no such wall — seven terms give fifty correct digits.

Run from the project root:
    python ramanujan_precision.py
"""

import mpmath

from pi_lab.algorithms.ramanujan import estimate_pi_ramanujan


def main():
    target_digits = 50
    num_terms = 7  # ~8 digits/term, so 7 terms covers 50 digits with margin

    mpmath.mp.dps = target_digits + 5
    estimate = estimate_pi_ramanujan(num_terms, dps=target_digits)
    reference = +mpmath.pi

    print(f"Computing π to {target_digits} digits with {num_terms} Ramanujan terms:\n")
    print(f"  estimate : {mpmath.nstr(estimate, target_digits)}")
    print(f"  reference: {mpmath.nstr(reference, target_digits)}")
    print(f"  error    : {mpmath.nstr(abs(estimate - reference), 3)}")

    all_correct = abs(estimate - reference) < mpmath.mpf(10) ** (-(target_digits - 1))
    print(f"\n  all {target_digits} digits correct: {all_correct}")

    print("\nFor perspective: no float64 method can produce more than ~15-16 digits no")
    print("matter how many terms, and float64 cannot even hold this answer. Arbitrary")
    print("precision unlocks the regime; Ramanujan's ~8-digits-per-term speed makes it cheap.")


if __name__ == "__main__":
    main()