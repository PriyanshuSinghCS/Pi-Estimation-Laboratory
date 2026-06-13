from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from typing import Mapping, Sequence

import mpmath

from pi_lab.core.registry import all_estimators
import pi_lab.algorithms  # noqa: F401  -- importing the package populates the registry
from pi_lab.experiments.measurement import measure
from pi_lab.experiments.convergence_analysis import fit_power_law
from pi_lab.experiments.geometric_convergence import fit_geometric
from pi_lab.experiments.quadratic_convergence import fit_quadratic


@dataclass(frozen=True)
class Profile:
    """Hard-coded per-estimator run recipe (keyed by estimator name in PROFILES)."""

    construct_kwargs: Mapping[str, object]
    efforts: Sequence[int]
    measure_dps: int
    kind: str  # "power" | "geometric" | "quadratic"


# The one table standing in for the deferred contract seams.
PROFILES: dict[str, Profile] = {
    "Gregory-Leibniz": Profile({}, (10, 100, 1000, 10000, 100000), 30, "power"),
    "Nilakantha":      Profile({}, (100, 1000, 10000), 30, "power"),
    "Monte Carlo":     Profile({"seed": 0}, (100, 1000, 10000, 100000), 30, "power"),
    "Archimedes":      Profile({}, (4, 8, 12, 16, 20), 30, "geometric"),
    "Ramanujan":       Profile({"dps": 80}, (1, 2, 3, 4, 5, 6), 100, "geometric"),
    "Chudnovsky":      Profile({"dps": 80}, (1, 2, 3, 4, 5), 100, "geometric"),
    "Gauss-Legendre":  Profile({"dps": 400}, (4, 5, 6, 7), 450, "quadratic"),
}

# kind -> (fitter, human-readable convergence class, the fit attribute to read,
#          a label describing that number). The geometric label is finished with
#          the estimator's own effort unit (e.g. "digits/term").
_MODELS = {
    "power":     (fit_power_law, "sublinear",   "slope",           "(slope)"),
    "geometric": (fit_geometric, "linear",      "digits_per_step", "digits/{unit}"),
    "quadratic": (fit_quadratic, "superlinear", "order",           "(order)"),
}

_CLASS_ORDER = {"sublinear": 0, "linear": 1, "superlinear": 2}


@dataclass(frozen=True)
class ComparisonRow:
    """One estimator's line in the comparison summary."""

    name: str
    effort_unit: str
    convergence_class: str
    rate_value: float   # slope, digits-per-step, or order, per the class
    rate_label: str     # how to read rate_value, e.g. "(slope)" or "digits/term"
    r_squared: float
    points_used: int
    best_digits: int    # most correct digits reached within the effort budget


def _singular(unit: str) -> str:
    return unit[:-1] if unit.endswith("s") else unit


def _best_digits(measurements, cap: int) -> int:
    """Most correct digits any point reached (floor of -log10 of the least error).

    A fully-saturated curve (every error 0) means the estimate matched pi to the
    measurement precision, so report `cap` (the measurement dps) as a floor.
    """
    errors = [m.error for m in measurements if m.error > 0]
    if not errors:
        return cap
    return int(mpmath.floor(-mpmath.log10(min(errors))))


def compare(profiles: Mapping[str, Profile] = PROFILES) -> list[ComparisonRow]:
    """Run and characterize every registered estimator that has a profile.

    Enumerates the registry, and for each estimator with an entry in `profiles`
    constructs it, measures its convergence curve, applies the convergence model
    its profile selects, and records one summary row. Returns the rows grouped by
    convergence class (sublinear -> linear -> superlinear), then by name.
    """
    rows: list[ComparisonRow] = []
    for cls in all_estimators():
        profile = profiles.get(cls.name)
        if profile is None:
            continue  # no recipe for this estimator; skip it
        estimator = cls(**profile.construct_kwargs)
        curve = measure(estimator, profile.efforts, dps=profile.measure_dps)

        fitter, class_label, attr, label_template = _MODELS[profile.kind]
        fit = fitter(curve)
        rate_value = float(getattr(fit, attr))
        rate_label = label_template.format(unit=_singular(cls.effort_unit))

        rows.append(
            ComparisonRow(
                name=cls.name,
                effort_unit=cls.effort_unit,
                convergence_class=class_label,
                rate_value=rate_value,
                rate_label=rate_label,
                r_squared=float(fit.r_squared),
                points_used=fit.points_used,
                best_digits=_best_digits(curve, profile.measure_dps),
            )
        )

    rows.sort(key=lambda r: (_CLASS_ORDER[r.convergence_class], r.name))
    return rows


def render_table(rows: Sequence[ComparisonRow]) -> str:
    """Format comparison rows as an aligned, human-readable monospace table."""
    headers = ["Estimator", "Unit", "Class", "Rate / order", "R^2", "Points", "Best digits"]

    def as_cells(r: ComparisonRow) -> list[str]:
        return [
            r.name,
            r.effort_unit,
            r.convergence_class,
            f"{r.rate_value:.3f} {r.rate_label}",
            f"{r.r_squared:.4f}",
            str(r.points_used),
            str(r.best_digits),
        ]

    matrix = [headers] + [as_cells(r) for r in rows]
    widths = [max(len(row[c]) for row in matrix) for c in range(len(headers))]

    lines = []
    for i, row in enumerate(matrix):
        lines.append("  ".join(row[c].ljust(widths[c]) for c in range(len(headers))).rstrip())
        if i == 0:
            lines.append("  ".join("-" * widths[c] for c in range(len(headers))))
    return "\n".join(lines)


if __name__ == "__main__":
    rows = compare()
    by_name = {r.name: r for r in rows}

    # 1. Every profiled estimator produced exactly one row.
    assert set(by_name) == set(PROFILES), set(by_name) ^ set(PROFILES)
    assert len(rows) == len(PROFILES)

    # 2. The deterministic methods recover their taxonomy with tight fits.
    assert -1.15 < by_name["Gregory-Leibniz"].rate_value < -0.85
    assert -3.15 < by_name["Nilakantha"].rate_value < -2.85
    assert 0.50 < by_name["Archimedes"].rate_value < 0.70
    assert 7.0 < by_name["Ramanujan"].rate_value < 9.0
    assert 13.0 < by_name["Chudnovsky"].rate_value < 15.5
    assert 1.85 < by_name["Gauss-Legendre"].rate_value < 2.25
    for nm in ("Gregory-Leibniz", "Nilakantha", "Archimedes", "Ramanujan", "Chudnovsky", "Gauss-Legendre"):
        assert by_name[nm].r_squared > 0.99, (nm, by_name[nm].r_squared)

    # 3. Each row carries the right convergence class for its method.
    assert by_name["Gregory-Leibniz"].convergence_class == "sublinear"
    assert by_name["Archimedes"].convergence_class == "linear"
    assert by_name["Gauss-Legendre"].convergence_class == "superlinear"

    # 4. Monte Carlo is present and classed sublinear; its noisy single-seed fit is
    #    not asserted tightly (the clean 1/sqrt(N) slope needs an ensemble).
    assert by_name["Monte Carlo"].convergence_class == "sublinear"

    # 5. Best-accuracy ordering reflects reality: the fast methods reach far more
    #    correct digits within their budget than the elementary series do.
    assert by_name["Chudnovsky"].best_digits > by_name["Gregory-Leibniz"].best_digits

    # 6. Rows are frozen.
    try:
        rows[0].name = "x"  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("ComparisonRow should be immutable (frozen)")

    print("comparison.py: all sanity checks passed\n")
    print(render_table(rows))