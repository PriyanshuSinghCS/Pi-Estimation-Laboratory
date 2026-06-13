from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mpmath

from pi_lab.experiments.measurement import Measurement


@dataclass(frozen=True)
class QuadraticFit:
    """Result of a double-log straight-line fit to a convergence curve.

    Frozen and named-access only, like the other fitters' results, so the shape can
    gain fields later without breaking consumers.
    """

    #: The empirical convergence order q in error_{k+1} ~ C * error_k**q, recovered
    #: as 10**(slope of log10(digits) vs effort). ~2 for quadratic Gauss-Legendre;
    #: ~1 for a method that is not superlinear. Meaningful only when the digit count
    #: actually grows geometrically; read `r_squared` to judge that.
    order: float
    #: Coefficient of determination in [0, 1]: how well a straight line fits the
    #: (effort, log10(digits)) points. Near 1 => clean superlinear growth, the order
    #: is real; well below 1 => the digit count is not growing geometrically.
    r_squared: float
    #: Number of points that entered the fit, after dropping any with error outside
    #: the open interval (0, 1) -- i.e. saturated (error == 0) or worse than 1.0.
    points_used: int


def fit_quadratic(measurements: Iterable[Measurement]) -> QuadraticFit:
    """Fit log10(digits) ~ a + log10(q) * effort and report the order q, R^2, n.

    Only points with 0 < error < 1 are used: the digit count d = -log10(error) must
    be positive for log10(d) to exist, which excludes both dps-floor saturation
    (error == 0) and any estimate worse than 1.0 absolute (error >= 1).

    Args:
        measurements: A measured convergence curve, e.g. the output of `measure`.

    Returns:
        A `QuadraticFit` with the empirical convergence order, the R^2 of the
        double-log fit, and the number of points used.

    Raises:
        ValueError: if fewer than two usable points remain (a slope needs two), or
            if all usable efforts are equal (a vertical set has no finite slope).
    """
    xs: list[mpmath.mpf] = []
    ys: list[mpmath.mpf] = []
    for m in measurements:
        if 0 < m.error < 1:
            digits = -mpmath.log10(m.error)   # > 0 because error < 1
            xs.append(mpmath.mpf(m.effort))
            ys.append(mpmath.log10(digits))   # the second (outer) log
    n = len(xs)
    if n < 2:
        raise ValueError(
            f"need at least 2 points with 0<error<1 to fit an order; got {n}"
        )

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    s_xx = sum((x - mean_x) ** 2 for x in xs)
    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    s_yy = sum((y - mean_y) ** 2 for y in ys)

    if s_xx == 0:
        raise ValueError("all efforts are equal; cannot fit a slope (need distinct efforts)")

    slope = s_xy / s_xx
    # slope == log10(q); recover the order as q = 10**slope.
    order = mpmath.mpf(10) ** slope
    # R^2 = (Pearson r)^2 = s_xy^2 / (s_xx * s_yy). When s_yy == 0 the digit count is
    # constant -- a horizontal line fits it exactly -- so R^2 is 1 by definition; the
    # slope is then 0 and the order is 10**0 = 1 (a degenerate, non-growing curve).
    r_squared = mpmath.mpf(1) if s_yy == 0 else (s_xy ** 2) / (s_xx * s_yy)

    return QuadraticFit(order=float(order), r_squared=float(r_squared), points_used=n)


if __name__ == "__main__":
    from dataclasses import FrozenInstanceError

    def _curve(pairs):
        # Build Measurement records from (effort, error) pairs; `estimate` is
        # irrelevant to the fit, so a placeholder goes there.
        return [Measurement(effort=e, estimate=0.0, error=mpmath.mpf(err)) for e, err in pairs]

    # 1. A clean synthetic ORDER-2 curve. With error_k = 10**(-2**k), the digit count
    #    is exactly 2**k, so log10(digits) = k*log10(2): a perfect line, order = 2.
    fit = fit_quadratic(_curve([(k, mpmath.mpf(10) ** (-(2 ** k))) for k in range(6)]))
    assert abs(fit.order - 2.0) < 1e-6, fit.order
    assert fit.r_squared > 1 - 1e-9, fit.r_squared
    assert fit.points_used == 6

    # 2. The recovery is not hard-wired to 2: an ORDER-3 curve, error_k = 10**(-3**k),
    #    gives digits 3**k and must read order = 3.
    fit3 = fit_quadratic(_curve([(k, mpmath.mpf(10) ** (-(3 ** k))) for k in range(5)]))
    assert abs(fit3.order - 3.0) < 1e-6, fit3.order
    assert fit3.r_squared > 1 - 1e-9, fit3.r_squared

    # 3. The 0 < error < 1 filter: a saturated point (error == 0) AND a too-large
    #    point (error >= 1, digits <= 0) are both dropped; the order-2 core remains.
    mixed = _curve([(k, mpmath.mpf(10) ** (-(2 ** k))) for k in range(4)])   # errors 0.1..1e-8
    mixed.append(Measurement(effort=4, estimate=0.0, error=mpmath.mpf(0)))    # saturated
    mixed.append(Measurement(effort=5, estimate=0.0, error=mpmath.mpf(3)))    # error >= 1
    fitm = fit_quadratic(mixed)
    assert fitm.points_used == 4
    assert abs(fitm.order - 2.0) < 1e-6, fitm.order

    # 4. Fewer than two usable points raises (a slope needs two).
    try:
        fit_quadratic([Measurement(effort=2, estimate=0.0, error=mpmath.mpf("1e-3"))])
    except ValueError:
        pass
    else:
        raise AssertionError("a single point should not yield an order")

    # 5. Constant error -> constant digit count -> horizontal line: order = 10**0 = 1
    #    (degenerate, non-growing), R^2 = 1 (the s_yy==0 branch).
    flat = fit_quadratic(_curve([(k, mpmath.mpf("0.001")) for k in range(5)]))
    assert abs(flat.order - 1.0) < 1e-9, flat.order
    assert flat.r_squared > 1 - 1e-12

    # 6. The result is a frozen dataclass: immutable, named access only.
    try:
        fit.order = 0.0  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("QuadraticFit should be immutable (frozen)")

    print("quadratic_convergence.py: all sanity checks passed")
    print(f"  synthetic order-2 curve -> order={fit.order:.6f}  R^2={fit.r_squared:.6f}  n={fit.points_used}")
    print(f"  synthetic order-3 curve -> order={fit3.order:.6f}  R^2={fit3.r_squared:.6f}")