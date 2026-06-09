"""
Gregory–Leibniz estimator for π.

The Gregory–Leibniz series expresses π/4 as an infinite alternating sum:

    π/4 = 1 - 1/3 + 1/5 - 1/7 + 1/9 - ...

The k-th term (counting from k = 0) is:

    (-1)**k / (2*k + 1)

so multiplying the partial sum by 4 gives an estimate of π. The more terms we
include, the closer the estimate gets — but this series converges *very* slowly
(its error shrinks only about as fast as 1/(2N) for N terms). That slowness is
exactly why it's the perfect first algorithm: it makes the idea of "convergence
speed" something you can feel.
"""


def estimate_pi_leibniz(num_terms):
    """Estimate π by summing the first `num_terms` terms of the Gregory–Leibniz series.

    Args:
        num_terms: How many terms of the series to add. Must be at least 1.
            More terms -> more accurate, but slower.

    Returns:
        float: the estimate of π from the first `num_terms` terms.

    Raises:
        ValueError: if `num_terms` is less than 1.
    """
    # Validate input early. Summing zero terms is meaningless here, and a clear
    # error now beats a confusing wrong number later.
    if num_terms < 1:
        raise ValueError(f"num_terms must be at least 1, got {num_terms}")

    # Build the alternating sum one term at a time. Starting at 0.0 (a float)
    # keeps the running total a float throughout the loop.
    partial_sum = 0.0

    for k in range(num_terms):
        # Each term is (-1)**k / (2k + 1):
        #   (-1)**k    flips the sign:  +, -, +, -, ...
        #   2*k + 1    walks the odd numbers: 1, 3, 5, 7, ...
        # This line is a direct translation of the formula above. In this first
        # phase that's the whole point: the code should mirror the mathematics.
        term = (-1) ** k / (2 * k + 1)
        partial_sum += term

    # The series converges to π/4, so scale up by 4 to estimate π itself.
    return 4 * partial_sum