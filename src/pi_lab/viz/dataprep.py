# → src/pi_lab/viz/dataprep.py
"""Neutral visualization vocabulary, and the Measurement -> PlotSpec transform.

This is the first and most foundational piece of the visualization layer, and it is
deliberately renderer-free: it imports no matplotlib, no Plotly, no web framework.
It defines a small, framework-agnostic description of a figure -- `Series`, `Axes`,
`Annotation`, `PlotSpec` -- and one producer, `convergence_spec`, that turns a
measured convergence curve into such a description.

Why a neutral spec at all? Because the same description must feed two different
renderers without being rewritten: a matplotlib renderer for static figures
(later), and a Plotly serializer for the interactive web dashboard (later still).
Keeping the *description* free of any plotting library makes it the firewall that
decouples the visualization logic from matplotlib, and the seam that lets one
producer serve both surfaces. So the spec speaks only generic concepts -- a scale
is the string "linear" or "log", a series has a "role" -- that map cleanly onto
either library, and it never contains a matplotlib axis or a Plotly trace.

This module is also the single boundary where exact `mpmath.mpf` errors become
display `float`s. Everything upstream (the engine) stays exact; everything
downstream (the spec, and any renderer) is plain floats and strings. Nothing else
in the visualization layer is allowed to touch `mpf`.

Scope of this step: the *measured* curve only. The fitted-line overlay and the
rate/order annotations are a later step, so `convergence_spec` emits one series and
no annotations -- which keeps the transform verifiable by assertion alone, with no
renderer and no dependence on the fitters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import mpmath

from pi_lab.experiments.measurement import Measurement


@dataclass(frozen=True)
class Series:
    """One drawable line/scatter: parallel x/y data plus how to read and style it.

    Frozen and tuple-backed so a `Series` (and the `PlotSpec` containing it) is
    immutable and hashable, matching the engine's record discipline. The `x`/`y`
    values are plain floats -- never `mpf` -- so a renderer needs no numeric tools.
    """

    label: str
    x: tuple[float, ...]
    y: tuple[float, ...]
    role: str        # "measured" | "fit" | "bound" | "reference"
    style_key: str   # an abstract key a theme maps to a colour/style (e.g. the class)


@dataclass(frozen=True)
class Axes:
    """The coordinate system: axis titles and each axis's scale.

    `x_scale`/`y_scale` are "linear" or "log". A renderer applies these; it does not
    decide them. For convergence curves the scales encode the taxonomy viewpoint:
    a power law is straight on log-log, a geometric method on a log-y/linear-x plot.
    """

    x_label: str
    y_label: str
    x_scale: str   # "linear" | "log"
    y_scale: str   # "linear" | "log"


@dataclass(frozen=True)
class PolarAxes:
    """The coordinate system for a polar (orbital) figure: a radius and an angle.

    The polar counterpart of `Axes`. A polar figure has a RADIAL axis and an
    ANGULAR axis rather than x and y, so it gets its own record instead of
    overloading `Axes`' x/y fields. In a polar `Series` the convention is that the
    series' `x` carries the ANGULAR coordinate (theta, in degrees) and its `y`
    carries the RADIAL coordinate -- so one `Series` type serves both coordinate
    systems, with the spec's coordinate system fixing how `x`/`y` are read.

    For the orbital view the radius is the absolute error (a body's distance from
    pi), which spans orders of magnitude, so `radial_scale` is typically "log". The
    angular coordinate is supplied in degrees and needs no scale of its own.
    """

    radial_label: str
    angular_label: str
    radial_scale: str   # "linear" | "log"


@dataclass(frozen=True)
class Annotation:
    """A text label anchored at a point in data coordinates.

    Part of the vocabulary now; populated by a later step (the fitted-rate caption,
    the saturation-floor marker). `convergence_spec` emits none yet.
    """

    text: str
    x: float
    y: float


@dataclass(frozen=True)
class PlotSpec:
    """A complete, renderer-agnostic description of one figure.

    A figure is either CARTESIAN (the default: `axes` is an `Axes`, series carry
    x/y) or POLAR (`axes` is a `PolarAxes`, series carry theta/radius via x/y). The
    `coordinates` field is the discriminator a renderer branches on; it defaults to
    "cartesian" so every existing cartesian spec is unchanged.
    """

    title: str
    axes: Axes | PolarAxes
    series: tuple[Series, ...]
    annotations: tuple[Annotation, ...] = ()
    coordinates: str = "cartesian"   # "cartesian" | "polar"


# Convergence class -> how to draw it. Each entry is
#   (x_scale, y_scale, y_label, y_mode)
# where y_mode selects the quantity placed on the y-axis:
#   "error"  -> the absolute error itself (log y straightens power-law / geometric)
#   "digits" -> the correct-digit count -log10(error); on a log y-axis this
#               straightens a superlinear method, whose digit count grows
#               geometrically, without needing a "double-log" axis no renderer has.
_CLASS_AXES: dict[str, tuple[str, str, str, str]] = {
    "sublinear":   ("log",    "log", "absolute error", "error"),
    "linear":      ("linear", "log", "absolute error", "error"),
    "superlinear": ("linear", "log", "correct digits", "digits"),
}


def convergence_spec(
    measurements: Iterable[Measurement],
    convergence_class: str,
    *,
    label: str = "estimate",
    effort_unit: str = "steps",
) -> PlotSpec:
    """Turn a measured convergence curve into a neutral `PlotSpec`.

    The convergence class selects the coordinate system and the y-quantity, and the
    points are filtered to exactly those that are plottable on that system -- the
    same domain each fitter already enforces:
      * sublinear  (log-log)        keeps effort > 0 and error > 0
      * linear     (semi-log)       keeps error > 0
      * superlinear (digits, log y) keeps 0 < error < 1 (so the digit count > 0)
    plus a guard dropping any positive error that underflows `float` to 0.0, since
    it cannot sit on a log axis. Producing a spec is description, not judgement, so
    a short or empty surviving curve is allowed; the only error raised is an
    unrecognised `convergence_class`.

    Args:
        measurements: a measured curve, e.g. the output of `measure`.
        convergence_class: "sublinear", "linear", or "superlinear".
        label: human-readable name of the estimator, used in the title and series.
        effort_unit: the estimator's effort unit, used as the x-axis label.

    Returns:
        A `PlotSpec` with a single "measured" series and no annotations.
    """
    try:
        x_scale, y_scale, y_label, y_mode = _CLASS_AXES[convergence_class]
    except KeyError:
        raise ValueError(
            f"unknown convergence_class {convergence_class!r}; "
            f"expected one of {sorted(_CLASS_AXES)}"
        )

    xs: list[float] = []
    ys: list[float] = []
    for m in measurements:
        # A log x-axis (sublinear) needs a strictly positive effort.
        if x_scale == "log" and m.effort <= 0:
            continue
        if y_mode == "error":
            if m.error <= 0:
                continue
            y = float(m.error)
            if y <= 0.0:  # a positive mpf that underflowed below the smallest float
                continue
        else:  # "digits": need 0 < error < 1 so the digit count is positive
            if not (0 < m.error < 1):
                continue
            y = float(-mpmath.log10(m.error))
        xs.append(float(m.effort))
        ys.append(y)

    measured = Series(
        label=label,
        x=tuple(xs),
        y=tuple(ys),
        role="measured",
        style_key=convergence_class,
    )
    axes = Axes(x_label=effort_unit, y_label=y_label, x_scale=x_scale, y_scale=y_scale)
    return PlotSpec(
        title=f"{label} convergence ({convergence_class})",
        axes=axes,
        series=(measured,),
        annotations=(),
    )


# The orbital view always puts the absolute ERROR on the radius (a body's distance
# from pi: small radius = converged = near the centre) on a log radial axis, for
# every class -- unlike convergence_spec, which switches a superlinear method to a
# digit count for its cartesian y-axis. The radius is the orrery's single, uniform
# meaning of "how far from pi", so it does not vary by class.
_ORBIT_RADIAL_SCALE = "log"


def orbital_spec(
    measurements: Iterable[Measurement],
    convergence_class: str,
    *,
    label: str = "estimate",
    effort_unit: str = "steps",
    turns: float = 1.5,
) -> PlotSpec:
    """Turn a measured convergence curve into a neutral POLAR `PlotSpec`.

    The orbital counterpart of `convergence_spec`: the SAME measured data, described
    in polar coordinates. The radius is the absolute error (distance from pi) on a
    log radial axis; the angle is the effort, transformed on the class's cartesian
    x-scale (log for sublinear, linear otherwise) and then normalised so the
    measured span sweeps `turns` full turns. Because error falls as effort rises,
    the points trace an inward spiral toward pi -- the same object the log-log curve
    shows, in the other coordinate system ("one object, two truths").

    Transforming the angle on the class's own x-scale is what keeps the two views
    faithful: for a sublinear method the cartesian x-axis is log-effort, so a
    log-effort angle makes "unrolling" the spiral reproduce its convergence curve;
    for the linear/superlinear classes the cartesian x-axis is linear, so the angle
    is linear in effort. The `turns` normalisation sets only the spiral's tightness,
    not the relationship between angle and effort.

    Points are filtered exactly as `convergence_spec`'s error view is: a log-effort
    angle needs effort > 0, and a log radius needs error > 0 (dropping any positive
    error that underflows `float` to 0.0). Producing a spec is description, not
    judgement, so a short or empty surviving curve is allowed; the only error raised
    is an unrecognised `convergence_class`.

    Args:
        measurements: a measured curve, e.g. the output of `measure`.
        convergence_class: "sublinear", "linear", or "superlinear".
        label: human-readable name of the estimator, used in the title and series.
        effort_unit: the estimator's effort unit, used as the angular-axis label.
        turns: how many full turns the measured effort span sweeps (visual only).

    Returns:
        A polar `PlotSpec` (coordinates="polar") with one "measured" series whose
        `x` holds the angle in degrees and whose `y` holds the radius (the error).
    """
    try:
        x_scale, _y_scale, _y_label, _y_mode = _CLASS_AXES[convergence_class]
    except KeyError:
        raise ValueError(
            f"unknown convergence_class {convergence_class!r}; "
            f"expected one of {sorted(_CLASS_AXES)}"
        )
    angle_is_log = x_scale == "log"

    # Collect the plottable (effort, error) points, with the same domain guards as
    # the cartesian error view: a log-effort angle needs effort > 0; a log radius
    # needs a positive, non-underflowing error.
    efforts: list[float] = []
    radii: list[float] = []
    for m in measurements:
        if angle_is_log and m.effort <= 0:
            continue
        if m.error <= 0:
            continue
        r = float(m.error)  # the single mpf -> float boundary, as in convergence_spec
        if r <= 0.0:  # a positive mpf that underflowed below the smallest float
            continue
        efforts.append(float(m.effort))
        radii.append(r)

    # Map effort -> angle: transform on the class's x-scale, then normalise the span
    # to sweep `turns` turns. A degenerate span (0 or 1 point, or all-equal effort)
    # collapses to angle 0 rather than dividing by zero.
    ts = [math.log10(e) for e in efforts] if angle_is_log else list(efforts)
    if ts and (max(ts) - min(ts)) > 0:
        t_min, t_max = min(ts), max(ts)
        thetas = [turns * 360.0 * (t - t_min) / (t_max - t_min) for t in ts]
    else:
        thetas = [0.0 for _ in ts]

    measured = Series(
        label=label,
        x=tuple(thetas),   # angular coordinate, in degrees
        y=tuple(radii),    # radial coordinate: the absolute error
        role="measured",
        style_key=convergence_class,
    )
    axes = PolarAxes(
        radial_label="absolute error",
        angular_label=effort_unit,
        radial_scale=_ORBIT_RADIAL_SCALE,
    )
    return PlotSpec(
        title=f"{label} orbit ({convergence_class})",
        axes=axes,
        series=(measured,),
        annotations=(),
        coordinates="polar",
    )


if __name__ == "__main__":
    from dataclasses import FrozenInstanceError

    def _curve(pairs):
        # Build Measurement records from (effort, error) pairs; the estimate is
        # unused by convergence_spec, so a placeholder goes there.
        return [Measurement(effort=e, estimate=0.0, error=mpmath.mpf(err)) for e, err in pairs]

    def _approx(a, b, tol=1e-9):
        return abs(a - b) < tol

    # 1. Sublinear -> log-log; y is the absolute error.
    sub = convergence_spec(
        _curve([(1, "1"), (10, "0.1"), (100, "0.01"), (1000, "0.001")]),
        "sublinear", label="Test", effort_unit="terms",
    )
    assert sub.axes.x_scale == "log" and sub.axes.y_scale == "log"
    assert sub.axes.x_label == "terms" and sub.axes.y_label == "absolute error"
    assert "sublinear" in sub.title and "Test" in sub.title
    assert sub.annotations == ()
    s = sub.series[0]
    assert s.role == "measured" and s.style_key == "sublinear"
    assert s.x == (1.0, 10.0, 100.0, 1000.0)
    assert all(_approx(a, b) for a, b in zip(s.y, (1.0, 0.1, 0.01, 0.001)))

    # 2. Linear -> semi-log (linear x, log y); y is still the error.
    lin = convergence_spec(_curve([(1, "0.1"), (2, "0.01"), (3, "0.001")]), "linear")
    assert lin.axes.x_scale == "linear" and lin.axes.y_scale == "log"
    assert lin.axes.y_label == "absolute error"
    assert lin.series[0].x == (1.0, 2.0, 3.0)
    assert all(_approx(a, b) for a, b in zip(lin.series[0].y, (0.1, 0.01, 0.001)))

    # 3. Superlinear -> the y-quantity becomes the digit count -log10(error).
    #    error_k = 10**(-2**k) gives digit counts 2**k = 1, 2, 4, 8.
    sup = convergence_spec(
        _curve([(0, "0.1"), (1, "0.01"), (2, "1e-4"), (3, "1e-8")]),
        "superlinear", label="GL", effort_unit="iterations",
    )
    assert sup.axes.x_scale == "linear" and sup.axes.y_scale == "log"
    assert sup.axes.y_label == "correct digits"
    assert sup.series[0].x == (0.0, 1.0, 2.0, 3.0)
    assert all(_approx(a, b) for a, b in zip(sup.series[0].y, (1.0, 2.0, 4.0, 8.0)))

    # 4. Per-class filtering matches each fitter's domain.
    #    Sublinear drops effort<=0 (log x) and error<=0 (log y).
    sub_f = convergence_spec(
        _curve([(0, "0.5"), (1, "1"), (10, "0.1"), (100, "0.01"), (1000, "0")]),
        "sublinear",
    )
    assert sub_f.series[0].x == (1.0, 10.0, 100.0)  # effort 0 and the error-0 point gone

    #    Superlinear drops error>=1 (digit count <= 0) and error==0.
    sup_f = convergence_spec(
        _curve([(0, "0.1"), (1, "0.01"), (2, "1e-4"), (3, "1e-8"), (4, "5"), (5, "0")]),
        "superlinear",
    )
    assert len(sup_f.series[0].x) == 4  # the error>=1 and error==0 points excluded

    # 5. An unknown class is rejected.
    try:
        convergence_spec(_curve([(1, "0.1")]), "exponential")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown convergence_class should raise ValueError")

    # 6. The spec and its parts are frozen, and the whole spec is hashable
    #    (every field is immutable: strings, tuples of floats, frozen records).
    try:
        sub.title = "x"  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("PlotSpec should be immutable (frozen)")
    hash(sub)  # raises if any field were unhashable

    # 7. No mpf escapes into the spec: every coordinate is a plain float.
    assert all(isinstance(v, float) for v in sub.series[0].x + sub.series[0].y)

    # --- orbital_spec: the polar counterpart -------------------------------------

    # 8. A sublinear curve -> a polar PlotSpec, log radius + log-effort angle.
    #    effort [1,10,100,1000] -> log10 [0,1,2,3] -> normalised over span 3 ->
    #    turns*360*[0,1/3,2/3,1] = [0,180,360,540] at turns=1.5; radius is the error.
    orb = orbital_spec(
        _curve([(1, "1"), (10, "0.1"), (100, "0.01"), (1000, "0.001")]),
        "sublinear", label="Test", effort_unit="terms", turns=1.5,
    )
    assert orb.coordinates == "polar"
    assert isinstance(orb.axes, PolarAxes)
    assert orb.axes.radial_scale == "log"
    assert orb.axes.radial_label == "absolute error" and orb.axes.angular_label == "terms"
    assert "orbit" in orb.title and "Test" in orb.title
    assert orb.annotations == ()
    os_ = orb.series[0]
    assert os_.role == "measured" and os_.style_key == "sublinear"
    assert all(_approx(a, b) for a, b in zip(os_.y, (1.0, 0.1, 0.01, 0.001)))   # radius = error
    assert all(_approx(a, b) for a, b in zip(os_.x, (0.0, 180.0, 360.0, 540.0)))  # log angle

    # 9. The angle follows the CLASS's cartesian x-scale. For a LINEAR class the
    #    angle is linear in effort: mid/last = (10-1)/(100-1) = 9/99, NOT the 0.5 a
    #    log transform would give. (Ratio is independent of `turns`.)
    lin_orb = orbital_spec(_curve([(1, "0.1"), (10, "0.01"), (100, "0.001")]), "linear")
    assert _approx(lin_orb.series[0].x[1] / lin_orb.series[0].x[2], 9.0 / 99.0)

    # 10. The radius is the ERROR for every class -- including superlinear, where
    #     convergence_spec would instead emit a digit count.
    sup_orb = orbital_spec(_curve([(1, "0.1"), (2, "1e-4"), (3, "1e-8")]), "superlinear")
    assert all(_approx(a, b) for a, b in zip(sup_orb.series[0].y, (0.1, 1e-4, 1e-8)))

    # 11. Filtering mirrors the cartesian error view: sublinear (log angle) drops
    #     effort<=0 and error<=0; a linear angle keeps effort==0.
    sub_orb_f = orbital_spec(_curve([(0, "0.5"), (1, "1"), (10, "0.1"), (1000, "0")]), "sublinear")
    assert len(sub_orb_f.series[0].y) == 2  # effort-0 and error-0 points gone
    lin_orb_f = orbital_spec(_curve([(0, "0.1"), (2, "0.01"), (4, "0.001")]), "linear")
    assert len(lin_orb_f.series[0].y) == 3 and lin_orb_f.series[0].x[0] == 0.0

    # 12. Degenerate spans collapse to angle 0 (no divide-by-zero); empty allowed.
    one = orbital_spec(_curve([(5, "0.01")]), "sublinear")
    assert one.series[0].x == (0.0,) and one.series[0].y == (0.01,)
    empty_orb = orbital_spec([], "linear")
    assert empty_orb.series[0].x == () and empty_orb.coordinates == "polar"

    # 13. Unknown class rejected; polar spec frozen/hashable; no mpf leaks.
    try:
        orbital_spec(_curve([(1, "0.1")]), "exponential")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown convergence_class should raise ValueError")
    try:
        orb.coordinates = "cartesian"  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("polar PlotSpec should be immutable (frozen)")
    hash(orb)
    assert all(isinstance(v, float) for v in orb.series[0].x + orb.series[0].y)

    print("dataprep.py: all sanity checks passed")
    print("  sublinear  axes:", sub.axes)
    print("  superlinear y (digit counts):", sup.series[0].y)
    print("  orbital (sublinear) coords:", orb.coordinates, "| polar axes:", orb.axes)
    print("  orbital angles (deg):", orb.series[0].x, "| radii:", orb.series[0].y)