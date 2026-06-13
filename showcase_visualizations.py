
from __future__ import annotations

import os

from matplotlib.backends.backend_agg import FigureCanvasAgg

from pi_lab.core.registry import all_estimators
import pi_lab.algorithms  # noqa: F401  -- importing the package populates the registry
from pi_lab.experiments.comparison import PROFILES
from pi_lab.experiments.measurement import measure
from pi_lab.viz.dataprep import convergence_spec
from pi_lab.viz.plots import render
from pi_lab.viz import theme

# The deterministic estimators to showcase, in taxonomy order (sublinear ->
# linear -> superlinear). Monte Carlo is omitted (see the module docstring).
SHOWCASE = (
    "Gregory-Leibniz",
    "Nilakantha",
    "Archimedes",
    "Ramanujan",
    "Chudnovsky",
    "Gauss-Legendre",
)

# convergence_spec speaks the taxonomy class; PROFILES speaks the fitter kind.
_KIND_TO_CLASS = {"power": "sublinear", "geometric": "linear", "quadratic": "superlinear"}

OUTPUT_DIR = "figures"


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def generate(output_dir: str = OUTPUT_DIR) -> list[tuple[str, str, int, str]]:
    """Generate and save a convergence PNG for each showcased estimator.

    For each estimator: construct it from its PROFILE, measure its convergence
    curve, build the neutral spec for its convergence class, render the figure, and
    write a PNG. Returns (name, convergence_class, points_plotted, path) rows.
    """
    os.makedirs(output_dir, exist_ok=True)
    by_name = {cls.name: cls for cls in all_estimators()}

    rows: list[tuple[str, str, int, str]] = []

    with theme.context():
        for name in SHOWCASE:
            profile = PROFILES[name]
            cls = by_name[name]
            convergence_class = _KIND_TO_CLASS[profile.kind]

            estimator = cls(**profile.construct_kwargs)
            curve = measure(estimator, profile.efforts, dps=profile.measure_dps)
            spec = convergence_spec(
                curve, convergence_class, label=name, effort_unit=cls.effort_unit
            )
            fig = render(spec)

            path = os.path.join(output_dir, f"{_slug(name)}_convergence.png")
            FigureCanvasAgg(fig)  # attach a raster-capable canvas (no pyplot, headless)
            fig.savefig(path)

            rows.append((name, convergence_class, len(spec.series[0].x), path))
    return rows


def main() -> None:
    rows = generate()

    # Verify every figure was actually written to a non-empty file.
    for _, _, _, path in rows:
        assert os.path.exists(path) and os.path.getsize(path) > 0, path

    width = max(len(name) for name, *_ in rows)
    print(f"Saved {len(rows)} convergence figures to {OUTPUT_DIR}/\n")
    for name, convergence_class, points, path in rows:
        print(f"  {name.ljust(width)}  {convergence_class.ljust(11)}  {points} pts  ->  {path}")


if __name__ == "__main__":
    main()