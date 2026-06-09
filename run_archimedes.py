"""
Run Archimedes' estimator and watch the bracket on π tighten with each doubling.

For every doubling we print the number of polygon sides, the lower and upper
bounds, the bracket width (our guaranteed error bar), and the error of the
midpoint estimate. The width should shrink by about 4x per step — the signature
of linear convergence.

Run from the project root:
    python run_archimedes.py
"""

import math

from pi_lab.algorithms.archimedes import archimedes_bounds, estimate_pi_archimedes


def main():
    print(f"True value of π (math.pi): {math.pi:.15f}\n")
    print(f"{'doublings':>9}  {'sides':>7}  {'lower bound':<14}  {'upper bound':<14}  {'width':<10}  {'mid error':<10}")
    print("-" * 76)

    for k in range(0, 11):
        lower, upper = archimedes_bounds(k)
        error = abs((lower + upper) / 2 - math.pi)
        print(f"{k:>9}  {6 * 2**k:>7}  {lower:<14.10f}  {upper:<14.10f}  {upper - lower:<10.2e}  {error:<10.2e}")

    # The historical bracket: 4 doublings of the hexagon gives the 96-gon.
    lo, hi = archimedes_bounds(4)
    print(f"\nArchimedes' 96-gon bracket:  {lo:.6f} < π < {hi:.6f}")
    print(f"His published bounds 223/71 = {223/71:.6f} and 22/7 = {22/7:.6f} are a little")
    print("wider — he rounded his hand-computed square roots outward to keep them rigorous.")

    # ---- Sanity checks ------------------------------------------------------
    print("\nRunning sanity checks...")

    # 1) The bounds must bracket π at every step — Archimedes' defining guarantee.
    for k in range(0, 15):
        lo, hi = archimedes_bounds(k)
        assert lo < math.pi < hi, f"π not bracketed at k={k}: ({lo}, {hi})"

    # 2) The bracket must tighten with every doubling.
    widths = [archimedes_bounds(k)[1] - archimedes_bounds(k)[0] for k in range(0, 12)]
    assert all(widths[i + 1] < widths[i] for i in range(len(widths) - 1)), \
        "bracket should shrink each doubling"

    # 3) Each doubling should shrink the width by about 4x (linear convergence).
    ratio = widths[5] / widths[6]
    assert 3.5 < ratio < 4.5, f"width should shrink ~4x per doubling, got {ratio:.2f}x"

    # 4) Twenty doublings should reach near machine precision.
    assert abs(estimate_pi_archimedes(20) - math.pi) < 1e-12, \
        "20 doublings should be near machine-precise"

    print("All sanity checks passed.")


if __name__ == "__main__":
    main()