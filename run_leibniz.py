"""
Run the Gregory–Leibniz estimator for several term counts and report how
accurate each result is.

This is a *driver*: it contains no π logic of its own. Its only jobs are to call
the estimator, measure the error against a known value of π, and present the
results. Keeping the "doing" (the algorithm) separate from the "running and
reporting" (this script) is a discipline we'll lean on throughout the project.

Run it from the project root:
    python run_leibniz.py
"""

import math  # math.pi is our reference "true" value of π for now

from pi_lab.algorithms.leibniz import estimate_pi_leibniz


def main():
    # Each count is 10x the previous, so we can watch the error shrink across
    # orders of magnitude. Underscores are just digit separators: 1_000_000 == 1000000.
    term_counts = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]

    # ---- Table of estimate and error for each term count --------------------
    print(f"True value of π (math.pi): {math.pi:.15f}\n")
    print(f"{'terms':>10}  {'estimate':<17}  {'absolute error':<14}")
    print("-" * 45)

    for num_terms in term_counts:
        estimate = estimate_pi_leibniz(num_terms)

        # Absolute error: distance from the true value, ignoring direction.
        # It's the simplest honest measure of accuracy when we know the answer.
        error = abs(estimate - math.pi)

        # :.10f -> 10 digits after the decimal point
        # :.2e  -> scientific notation, ideal for very small errors
        print(f"{num_terms:>10,}  {estimate:<17.10f}  {error:<14.2e}")

    # ---- Sanity checks ------------------------------------------------------
    # Quick assertions that catch obvious bugs. If one fails, the script stops
    # with a message telling us what broke. (In Phase 7 these grow into a real
    # pytest suite — for now, asserts are a perfectly good safety net.)
    print("\nRunning sanity checks...")

    # 1) One term is just 4 * (1/1) = 4.0, exactly.
    assert estimate_pi_leibniz(1) == 4.0, "one term should give exactly 4.0"

    # 2) With enough terms the estimate must land in a believable range.
    #    π is a little over 3, so anything outside (3.0, 3.3) signals a real bug.
    rough = estimate_pi_leibniz(1_000)
    assert 3.0 < rough < 3.3, f"1000-term estimate looks wrong: {rough}"

    # 3) More terms must mean less error. We compare two well-separated counts
    #    so the slow, oscillating convergence still shows clear improvement.
    error_few = abs(estimate_pi_leibniz(100) - math.pi)
    error_many = abs(estimate_pi_leibniz(100_000) - math.pi)
    assert error_many < error_few, "more terms should reduce the error"

    # 4) A million terms should get us within ~1e-5 of π. This confirms the
    #    method works AND quantifies how slow it is: a million terms for only
    #    about five correct decimal places.
    error_big = abs(estimate_pi_leibniz(1_000_000) - math.pi)
    assert error_big < 1e-5, f"1,000,000 terms should reach ~1e-5, got {error_big:.2e}"

    print("All sanity checks passed.")


if __name__ == "__main__":
    # This guard runs main() when you execute the file directly, but NOT when
    # another file imports it. A standard Python idiom worth adopting early.
    main()