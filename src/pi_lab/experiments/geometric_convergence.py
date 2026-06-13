from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mpmath

from pi_lab.experiments.measurement import Measurement


@dataclass(frozen=True)
class GeometricFit:
    """Result of a semi-log straight-line fit to a convergence curve.

    Frozen and named-access only, like `Measurement` and `PowerLawFit`, so the
    shape can gain fields later without breaking consumers.
    """

    #: Correct decimal digits gained per unit of effort -- the rate r in
    #: error ~ C * 10**(-r * effort). Positive means converging (e.g. ~0.6 for
    #: Archimedes per doubling, ~14 for Chudnovsky per term). It is minus the slope
    #: of log10(error) vs effort. Meaningful only when the curve is actually
    #: geometric; read `r_squared` to judge that.
    digits_per_step: float
    #: Coefficient of determination in [0, 1]: how well a straight line fits the
    #: semi-log points. Near 1 => clean geometric convergence, the rate is real;
    #: well below 1 => not geometric, the rate is not a meaningful constant.
    r_squared: float
    #: Number of points that entered the fit, after dropping any with non-positive
    #: error (dps-floor saturation). Note effort == 0 is kept.
    points_used: int


def fit_geometric(measurements: Iterable[Measurement]) -> GeometricFit:
    """Fit error ~ C * 10**(-r * effort) in semi-log space and report r, R^2, n.

    Points with error <= 0 are excluded: log is undefined there, and an error of
    exactly 0 is the saturation floor reached once an estimate is as accurate as the
    measurement precision allowed (see `error_against_pi`'s `dps`). Unlike the
    power-law fit, points with effort == 0 are KEPT, since the effort is the x-axis
    directly and 0 is a valid abscissa.

    Args:
        measurements: A measured convergence curve, e.g. the output of `measure`.

    Returns:
        A `GeometricFit` with the digits-per-step rate, the R^2 of the semi-log
        fit, and the number of points used.

    Raises:
        ValueError: if fewer than two usable points remain (a slope needs two), or
            if all usable efforts are equal (a vertical set has no finite slope).
    """
    xs: list[mpmath.mpf] = []
    ys: list[mpmath.mpf] = []
    for m in measurements:
        if m.error > 0:
            xs.append(mpmath.mpf(m.effort))   # effort directly; 0 is valid here
            ys.append(mpmath.log10(m.error))

    n = len(xs)
    if n < 2:
        raise ValueError(
            f"need at least 2 points with error>0 to fit a slope; got {n}"
        )

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    s_xx = sum((x - mean_x) ** 2 for x in xs)
    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    s_yy = sum((y - mean_y) ** 2 for y in ys)

    if s_xx == 0:
        raise ValueError("all efforts are equal; cannot fit a slope (need distinct efforts)")

    slope = s_xy / s_xx
    # The semi-log slope is negative for a converging method; the physically natural
    # rate is the digits gained per step, which is its magnitude.
    digits_per_step = -slope
    # R^2 = (Pearson r)^2 = s_xy^2 / (s_xx * s_yy). When s_yy == 0 the errors are
    # constant -- a horizontal line fits them exactly -- so R^2 is 1 by definition
    # (and the rate is 0). This avoids the 0/0 the formula would otherwise hit.
    r_squared = mpmath.mpf(1) if s_yy == 0 else (s_xy ** 2) / (s_xx * s_yy)

    return GeometricFit(
        digits_per_step=float(digits_per_step),
        r_squared=float(r_squared),
        points_used=n,
    )


if __name__ == "__main__":
    from dataclasses import FrozenInstanceError

    def _curve(pairs):
        # Build Measurement records from (effort, error) pairs; `estimate` is
        # irrelevant to the fit, so a placeholder goes there.
        return [Measurement(effort=e, estimate=0.0, error=mpmath.mpf(err)) for e, err in pairs]

    # 1. A clean synthetic geometric curve: error = 10**(-3*effort). The fit must
    #    recover digits_per_step = 3 and R^2 = 1 (semi-log points exactly collinear).
    efforts = [1, 2, 3, 4, 5]
    fit = fit_geometric(_curve([(e, mpmath.mpf(10) ** (-3 * e)) for e in efforts]))
    assert abs(fit.digits_per_step - 3.0) < 1e-9, fit.digits_per_step
    assert fit.r_squared > 1 - 1e-9, fit.r_squared
    assert fit.points_used == 5

    # 2. A fractional rate with a leading constant: error = 2 * 10**(-0.6*effort).
    #    The constant shifts the intercept, not the rate -> still 0.6, R^2 = 1.
    fit2 = fit_geometric(_curve([(e, 2 * mpmath.mpf(10) ** (mpmath.mpf("-0.6") * e)) for e in efforts]))
    assert abs(fit2.digits_per_step - 0.6) < 1e-9, fit2.digits_per_step
    assert fit2.r_squared > 1 - 1e-9, fit2.r_squared

    # 3. THE semi-log difference: effort == 0 is a valid point (Archimedes' hexagon),
    #    unlike the log-log fit which must drop it. error = 10**(-3*effort) at
    #    effort 0 is exactly 1; it is kept and the rate is still 3.
    with_zero = fit_geometric(_curve([(e, mpmath.mpf(10) ** (-3 * e)) for e in (0, 1, 2, 3)]))
    assert with_zero.points_used == 4               # effort 0 retained
    assert abs(with_zero.digits_per_step - 3.0) < 1e-9

    # 4. Saturated points (error == 0, the dps floor) are dropped from the fit.
    saturated = _curve([(0, mpmath.mpf(1)), (1, mpmath.mpf("1e-3")), (2, mpmath.mpf("1e-6"))])
    saturated.append(Measurement(effort=3, estimate=0.0, error=mpmath.mpf(0)))  # floored
    fit3 = fit_geometric(saturated)
    assert fit3.points_used == 3                    # the 4th (error==0) excluded
    assert abs(fit3.digits_per_step - 3.0) < 1e-9   # remaining points are 10**(-3*effort)

    # 5. Fewer than two usable points raises (a slope needs two).
    try:
        fit_geometric([Measurement(effort=2, estimate=0.0, error=mpmath.mpf("1e-3"))])
    except ValueError:
        pass
    else:
        raise AssertionError("a single point should not yield a rate")

    # 6. Constant error -> horizontal line: rate 0, R^2 = 1 (the s_yy==0 branch).
    flat = fit_geometric(_curve([(e, mpmath.mpf("0.001")) for e in efforts]))
    assert abs(flat.digits_per_step) < 1e-12, flat.digits_per_step
    assert flat.r_squared > 1 - 1e-12

    # 7. The result is a frozen dataclass: immutable, named access only.
    try:
        fit.digits_per_step = 0.0  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("GeometricFit should be immutable (frozen)")

    print("geometric_convergence.py: all sanity checks passed")
    print(f"  synthetic 10**(-3*effort)   -> digits_per_step={fit.digits_per_step:.6f}  R^2={fit.r_squared:.6f}  n={fit.points_used}")
    print(f"  synthetic 2*10**(-0.6*effort) -> digits_per_step={fit2.digits_per_step:.6f}  R^2={fit2.r_squared:.6f}")