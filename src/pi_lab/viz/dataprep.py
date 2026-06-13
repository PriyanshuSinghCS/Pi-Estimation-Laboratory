
from __future__ import annotations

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
    """A complete, renderer-agnostic description of one figure."""

    title: str
    axes: Axes
    series: tuple[Series, ...]
    annotations: tuple[Annotation, ...] = ()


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

    print("dataprep.py: all sanity checks passed")
    print("  sublinear  axes:", sub.axes)
    print("  superlinear y (digit counts):", sup.series[0].y)