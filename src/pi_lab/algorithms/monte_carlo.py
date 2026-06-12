"""
Monte Carlo estimator for π (the "dartboard" method).

Throw darts uniformly at random at the unit square [0, 1] x [0, 1]. The quarter
of a unit circle that fits in that square has area π/4, while the square has
area 1, so the fraction of darts landing inside the quarter circle approaches
π/4. Multiply that fraction by 4 to estimate π.

A dart (x, y) is inside the quarter circle when x² + y² ≤ 1. We compare the
*squared* distance to 1 rather than taking √(x²+y²) — the same test, but cheaper
and with no rounding introduced by a square root.

Unlike Gregory–Leibniz, this is a STOCHASTIC method: every run uses different
random darts and returns a slightly different estimate. The result is a random
variable centered on π, not a fixed number — which is why we accept an optional
`seed` to make any single experiment reproducible.
"""

import random
from pi_lab.core.base import PiEstimator
from pi_lab.core.registry import register

def estimate_pi_monte_carlo(num_samples, seed=None):
    """Estimate π by throwing `num_samples` random darts at the unit square.

    Args:
        num_samples: How many darts to throw. Must be at least 1. More darts
            means a better estimate ON AVERAGE, but the error falls only as
            1/√N, so accuracy comes slowly and noisily.
        seed: Optional integer seeding the random generator. Pass a fixed value
            for an exactly reproducible run; leave as None for fresh randomness.

    Returns:
        float: the estimate of π from this set of darts.

    Raises:
        ValueError: if `num_samples` is less than 1.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples}")

    # A LOCAL generator, not the module-level random.random(). This keeps each
    # estimate's random stream independent and reproducible, and leaves the
    # global random state (which other code may use) untouched.
    rng = random.Random(seed)

    inside_count = 0
    for _ in range(num_samples):
        # A dart placed uniformly in the unit square: each coordinate in [0, 1).
        x = rng.random()
        y = rng.random()

        # Inside the quarter circle of radius 1? Squared-distance test avoids sqrt.
        if x * x + y * y <= 1.0:
            inside_count += 1

    # fraction inside ≈ π/4, so 4 × fraction estimates π.
    return 4 * inside_count / num_samples

@register
class MonteCarloEstimator(PiEstimator):
    """Dartboard Monte Carlo as a PiEstimator.

    Wraps `estimate_pi_monte_carlo`. The per-call `seed` of the function becomes
    per-INSTANCE configuration here, so the runtime call `estimate(n)` is uniform
    across all estimators while remaining reproducible for a fixed seed. Producing
    the statistics over many seeds is the experiment layer's job, not this class's.
    """

    name = "Monte Carlo"
    effort_unit = "samples"
    is_stochastic = True
    # produces_bounds and uses_arbitrary_precision stay False: Monte Carlo has
    # statistical uncertainty (a confidence interval), not a deterministic bracket
    # on pi the way Archimedes does, and it returns a plain float.

    def __init__(self, seed: int | None = None):
        # Store the seed as instance state; it is passed through on every estimate.
        self.seed = seed

    def estimate(self, n: int) -> float:
        return estimate_pi_monte_carlo(n, seed=self.seed)