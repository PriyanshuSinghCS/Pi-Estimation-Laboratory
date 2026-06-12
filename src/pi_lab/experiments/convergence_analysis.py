from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mpmath

from pi_lab.experiments.measurement import Measurement


@dataclass(frozen=True)
class PowerLawFit:
    """Result of a log-log straight-line fit to a convergence curve.

    Frozen and named-access only, like `Measurement`, so the shape can gain fields
    (an intercept, a fitted range) later without breaking consumers.
    """

    #: Slope of log(error) vs log(effort) -- the power-law exponent p in
    #: error ~ C * effort**p. Negative means converging (e.g. -1 Leibniz, -3
    #: Nilakantha). Only meaningful when the curve is actually a power law; read
    #: `r_squared` to judge that.
    slope: float
    #: Coefficient of determination in [0, 1]: how well a straight line fits the
    #: log-log points. Near 1 => clean power law, the slope is a real order; well
    #: below 1 => not a power law, the slope is not an order.
    r_squared: float
    #: Number of points that entered the fit, after dropping any with non-positive
    #: effort or non-positive error (the latter being dps-floor saturation).
    points_used: int


def fit_power_law(measurements: Iterable[Measurement]) -> PowerLawFit:
    """Fit error ~ C * effort**p in log-log space and report slope, R^2, n.

    Points with effort <= 0 or error <= 0 are excluded: log is undefined there, and
    an error of exactly 0 is the saturation floor reached once an estimate is as
    accurate as the measurement precision allowed (see `error_against_pi`'s `dps`).

    Args:
        measurements: A measured convergence curve, e.g. the output of `measure`.

    Returns:
        A `PowerLawFit` with the log-log slope, the R^2 of that fit, and the number
        of points used.

    Raises:
        ValueError: if fewer than two usable points remain (a slope needs two), or
            if all usable efforts are equal (a vertical set has no finite slope).
    """
    xs: list[mpmath.mpf] = []
    ys: list[mpmath.mpf] = []
    for m in measurements:
        if m.effort > 0 and m.error > 0:
            xs.append(mpmath.log10(m.effort))
            ys.append(mpmath.log10(m.error))

    n = len(xs)
    if n < 2:
        raise ValueError(
            f"need at least 2 points with effort>0 and error>0 to fit a slope; got {n}"
        )

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    s_xx = sum((x - mean_x) ** 2 for x in xs)
    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    s_yy = sum((y - mean_y) ** 2 for y in ys)

    if s_xx == 0:
        raise ValueError("all efforts are equal; cannot fit a slope (need distinct efforts)")

    slope = s_xy / s_xx
    # R^2 = (Pearson r)^2 = s_xy^2 / (s_xx * s_yy). When s_yy == 0 the errors are
    # constant -- a horizontal line fits them exactly -- so R^2 is 1 by definition
    # (and the slope is 0). This avoids the 0/0 that the formula would otherwise hit.
    r_squared = mpmath.mpf(1) if s_yy == 0 else (s_xy ** 2) / (s_xx * s_yy)

    return PowerLawFit(slope=float(slope), r_squared=float(r_squared), points_used=n)


if __name__ == "__main__":
    from dataclasses import FrozenInstanceError

    def _curve(pairs):
        # Build Measurement records from (effort, error) pairs; `estimate` is
        # irrelevant to the fit, so a placeholder goes there.
        return [Measurement(effort=e, estimate=0.0, error=mpmath.mpf(err)) for e, err in pairs]

    # 1. A clean synthetic power law: error = effort**-2 exactly. The fit must
    #    recover slope -2 and R^2 = 1 (the log-log points are perfectly collinear).
    efforts = [1, 10, 100, 1000, 10000]
    fit = fit_power_law(_curve([(e, mpmath.mpf(e) ** -2) for e in efforts]))
    assert abs(fit.slope - (-2.0)) < 1e-9, fit.slope
    assert fit.r_squared > 1 - 1e-9, fit.r_squared
    assert fit.points_used == 5

    # 2. A different exponent with a leading constant: error = 5 * effort**-0.5.
    #    The constant shifts the intercept, not the slope -> still -0.5, R^2 = 1.
    fit2 = fit_power_law(_curve([(e, 5 * mpmath.mpf(e) ** mpmath.mpf("-0.5")) for e in efforts]))
    assert abs(fit2.slope - (-0.5)) < 1e-9, fit2.slope
    assert fit2.r_squared > 1 - 1e-9, fit2.r_squared

    # 3. Saturated points (error == 0, the dps floor) are dropped from the fit.
    saturated = _curve([(1, mpmath.mpf(1)), (10, mpmath.mpf("1e-2")), (100, mpmath.mpf("1e-4"))])
    saturated.append(Measurement(effort=1000, estimate=0.0, error=mpmath.mpf(0)))  # floored
    fit3 = fit_power_law(saturated)
    assert fit3.points_used == 3            # the 4th (error==0) excluded
    assert abs(fit3.slope - (-2.0)) < 1e-9  # remaining points are exactly effort**-2

    # 4. Fewer than two usable points raises (a slope needs two).
    try:
        fit_power_law([Measurement(effort=10, estimate=0.0, error=mpmath.mpf("1e-3"))])
    except ValueError:
        pass
    else:
        raise AssertionError("a single point should not yield a slope")

    # 5. Constant error -> horizontal line: slope 0, R^2 = 1 (the s_yy==0 branch).
    flat = fit_power_law(_curve([(e, mpmath.mpf("0.001")) for e in efforts]))
    assert abs(flat.slope) < 1e-12, flat.slope
    assert flat.r_squared > 1 - 1e-12

    # 6. The result is a frozen dataclass: immutable, named access only.
    try:
        fit.slope = 0.0  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("PowerLawFit should be immutable (frozen)")

    print("convergence_analysis.py: all sanity checks passed")
    print(f"  synthetic effort**-2 -> slope={fit.slope:+.6f}  R^2={fit.r_squared:.6f}  n={fit.points_used}")
    print(f"  synthetic 5*effort**-0.5 -> slope={fit2.slope:+.6f}  R^2={fit2.r_squared:.6f}")