"""
Measure the convergence ORDER of each method from our own experimental data.

error ≈ C · N^(-p)  ==>  log(error) = log(C) - p·log(N)

That's a straight line of slope -p, so fitting a line to (log N, log error) gives
the convergence order p directly — measured from data, with no theory assumed.

Monte Carlo's single runs are noisy, so at each N we average over many seeds and
use the root-mean-square error, which exposes the underlying law through the scatter.

Run from the project root (takes ~10 seconds — it throws a lot of darts):
    python analyze_convergence.py
"""

import math
import statistics

from pi_lab.algorithms.leibniz import estimate_pi_leibniz
from pi_lab.algorithms.monte_carlo import estimate_pi_monte_carlo


def fit_slope(xs, ys):
    """Least-squares slope of the best-fit line through (xs, ys).

    Pure-Python linear regression: slope = covariance(x, y) / variance(x).
    (No numpy needed — and seeing the formula is itself worth it.)
    """
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    variance = sum((x - mean_x) ** 2 for x in xs)
    return covariance / variance


def monte_carlo_rms_error(n, num_seeds):
    """Typical Monte Carlo error at size n: RMS over `num_seeds` independent runs."""
    squared_errors = [
        (estimate_pi_monte_carlo(n, seed=s) - math.pi) ** 2
        for s in range(num_seeds)
    ]
    return math.sqrt(statistics.fmean(squared_errors))


def main():
    sizes = [100, 1_000, 10_000]
    log_n = [math.log10(n) for n in sizes]
    num_seeds = 100

    # ---- Leibniz: deterministic, one error per size ------------------------
    print("Gregory–Leibniz (deterministic):")
    print(f"{'N':>10}  {'error':<12}")
    leibniz_errors = [abs(estimate_pi_leibniz(n) - math.pi) for n in sizes]
    for n, err in zip(sizes, leibniz_errors):
        print(f"{n:>10,}  {err:<12.3e}")
    leibniz_slope = fit_slope(log_n, [math.log10(e) for e in leibniz_errors])
    print(f"  measured order (log-log slope): {leibniz_slope:.3f}   (theory: about -1.0)\n")

    # ---- Monte Carlo: stochastic, RMS error over many seeds ----------------
    print(f"Monte Carlo (RMS error over {num_seeds} seeds):")
    print(f"{'N':>10}  {'rms error':<12}  {'1.64/√N':<12}")
    mc_errors = [monte_carlo_rms_error(n, num_seeds) for n in sizes]
    for n, err in zip(sizes, mc_errors):
        print(f"{n:>10,}  {err:<12.3e}  {1.64 / math.sqrt(n):<12.3e}")
    mc_slope = fit_slope(log_n, [math.log10(e) for e in mc_errors])
    print(f"  measured order (log-log slope): {mc_slope:.3f}   (theory: about -0.5)\n")

    # ---- The variance law: quadruple N, halve the error --------------------
    print("Variance law (RMS error should halve each time N quadruples):")
    prev = None
    for n in [1_000, 4_000, 16_000, 64_000]:
        rms = monte_carlo_rms_error(n, num_seeds)
        ratio = "" if prev is None else f"   shrank by {prev / rms:.2f}x"
        print(f"  N = {n:>7,}   rms error = {rms:.4e}{ratio}")
        prev = rms


if __name__ == "__main__":
    main()