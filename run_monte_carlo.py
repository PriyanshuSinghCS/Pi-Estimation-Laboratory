"""
Run the Monte Carlo estimator and generate experimental data.

Experiment 1: one fixed-seed run at several sample counts — reproducible, and
shows the (jittery) trend of error vs. number of darts.

Experiment 2: an ensemble at a single sample count — many independent runs with
different seeds — so we can measure the spread of estimates directly. That
spread is the statistical error that defines a stochastic method.

Run from the project root:
    python run_monte_carlo.py
"""

import math
import statistics

from pi_lab.algorithms.monte_carlo import estimate_pi_monte_carlo


def main():
    sample_counts = [10, 100, 1_000, 10_000, 100_000, 1_000_000]

    # ---- Experiment 1: one reproducible run per sample count ----------------
    print(f"True value of π (math.pi): {math.pi:.15f}\n")
    print(f"{'samples':>10}  {'estimate':<17}  {'absolute error':<14}")
    print("-" * 45)

    for n in sample_counts:
        # Fixed seed -> THIS table is reproducible. A different seed gives
        # different numbers; that variability is the whole point of the method.
        estimate = estimate_pi_monte_carlo(n, seed=42)
        error = abs(estimate - math.pi)
        print(f"{n:>10,}  {estimate:<17.10f}  {error:<14.2e}")

    # ---- Experiment 2: an ensemble to measure the statistical error ---------
    n = 10_000
    num_runs = 500
    estimates = [estimate_pi_monte_carlo(n, seed=s) for s in range(num_runs)]

    mean_estimate = statistics.fmean(estimates)
    std_estimate = statistics.stdev(estimates)
    predicted_std = 1.64 / math.sqrt(n)   # from the binomial variance of the dart count

    print(f"\nEnsemble of {num_runs} independent runs at N = {n:,}:")
    print(f"  mean of estimates : {mean_estimate:.6f}   (should be close to π)")
    print(f"  std of estimates  : {std_estimate:.6f}")
    print(f"  predicted std     : {predicted_std:.6f}   (≈ 1.64/√N)")

    # ---- Sanity checks ------------------------------------------------------
    print("\nRunning sanity checks...")

    # 1) A fixed seed must reproduce exactly. Reproducibility is non-negotiable.
    assert estimate_pi_monte_carlo(1000, seed=7) == estimate_pi_monte_carlo(1000, seed=7), \
        "same seed must give the same estimate"

    # 2) Different seeds should give different estimates — the method is stochastic.
    varied = {estimate_pi_monte_carlo(10_000, seed=s) for s in range(5)}
    assert len(varied) > 1, "different seeds should produce different estimates"

    # 3) Every estimate lies in [0, 4]: the fraction inside is in [0, 1], so
    #    4 × fraction is in [0, 4].
    one = estimate_pi_monte_carlo(1000, seed=3)
    assert 0.0 <= one <= 4.0, f"estimate out of range: {one}"

    # 4) The ensemble mean should sit near π — the estimator is unbiased, so
    #    averaging many runs cancels the noise. (Loose tolerance: it's random.)
    assert abs(mean_estimate - math.pi) < 0.05, f"ensemble mean too far from π: {mean_estimate}"

    print("All sanity checks passed.")


if __name__ == "__main__":
    main()