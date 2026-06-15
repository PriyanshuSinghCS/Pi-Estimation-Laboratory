# → src/pi_lab/dossier.py
"""Human-facing dossier metadata for each pi-estimation algorithm.

A thin DESCRIPTIVE layer: the facts the engine does not compute -- who discovered a
method, when, its defining formula, a one-line characterisation -- together with its
convergence class. It is the content source for the algorithm dossier the dashboard
will show, and it is built and verified with no Flask and no rendering.

Where it sits. This is a peer of `core`, `algorithms`, `experiments`, and `viz`, not
a member of any of them: it computes nothing (so it is not engine) and draws nothing
(so it is not viz) -- it is content. Its only dependency is an inward, read-only one
on the registry, exactly the pattern `experiments.comparison` already uses. The web
layer will later combine three sources: the engine (via the comparison harness and
fitters: order, R-squared, best digits), `viz` (the figures), and this module
(formula, discoverer, year, description, class).

The registry stays authoritative. Enumeration runs through `all_estimators()`; this
module merely supplies content for each estimator the registry already knows. A
registered estimator with no metadata raises rather than being silently omitted, and
the self-test asserts the metadata keys match the registry exactly, in both
directions -- so the dossier can never drift ahead of or behind the estimators.

Avoiding duplication. An estimator's `name` is NOT stored in the content table: it
lives on the estimator class (and is the registry's key), and is injected onto each
`Dossier` from the class. The keys of `_CONTENT` are only the join keys, validated to
match the registry. The one field that is deliberately duplicated is the convergence
class: the comparison harness already implies it (from each profile's fitter `kind`),
but the dossier must display it, it is an immutable mathematical fact, and keeping to
one file here rules out refactoring `comparison` to expose a shared source. So rather
than couple this module's runtime to the harness's run-recipe table, the class is
stored here and the self-test cross-checks it against `comparison`'s `kind`, so the
two encodings provably cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass

from pi_lab.core.registry import all_estimators
import pi_lab.algorithms  # noqa: F401  -- importing the package populates the registry


@dataclass(frozen=True)
class DossierContent:
    """Per-algorithm descriptive content the engine does not compute.

    Keyed by estimator name in `_CONTENT`. Holds only genuinely-new facts; the
    estimator's `name` is intentionally absent (it comes from the estimator class).
    """

    discoverer: str
    year: str               # a display string: "1914", "c. 250 BCE", "1940s", ...
    formula: str
    description: str
    convergence_class: str  # "sublinear" | "linear" | "superlinear"


@dataclass(frozen=True)
class Dossier:
    """A complete dossier: the estimator's own `name` plus its descriptive content."""

    name: str
    discoverer: str
    year: str
    formula: str
    description: str
    convergence_class: str


# Keyed by the estimator's registry name (the self-test asserts these keys match the
# registry exactly). Content only -- no name, no effort unit; those live on the class.
# Years are display strings so approximate and BCE dates stay faithful. Formulas use
# caret exponents and plain operators so the source is readable; a renderer may later
# typeset them.
_CONTENT: dict[str, DossierContent] = {
    "Gregory-Leibniz": DossierContent(
        discoverer="James Gregory and Gottfried Wilhelm Leibniz",
        year="1671",
        formula="π/4 = 1 − 1/3 + 1/5 − 1/7 + ⋯ = Σ (−1)^k / (2k+1)",
        description=(
            "The arctangent series evaluated at 1: beautifully simple, but so slow it "
            "gains well under one correct digit per ten terms."
        ),
        convergence_class="sublinear",
    ),
    "Nilakantha": DossierContent(
        discoverer="Nilakantha Somayaji",
        year="c. 1500",
        formula="π = 3 + 4/(2·3·4) − 4/(4·5·6) + 4/(6·7·8) − ⋯",
        description=(
            "A faster relative of the Leibniz series whose alternating correction terms "
            "drive the error down like 1/N^3."
        ),
        convergence_class="sublinear",
    ),
    "Monte Carlo": DossierContent(
        discoverer="Stanisław Ulam and John von Neumann",
        year="1940s",
        formula="π ≈ 4 · (points inside the quarter disk) / (total points)",
        description=(
            "Estimates π statistically: scatter random points in a square and count the "
            "fraction landing inside the inscribed quarter circle."
        ),
        convergence_class="sublinear",
    ),
    "Archimedes": DossierContent(
        discoverer="Archimedes of Syracuse",
        year="c. 250 BCE",
        formula="perimeters of inscribed and circumscribed 6·2^n-gons bracket π",
        description=(
            "The original algorithm: trap π between the perimeters of inscribed and "
            "circumscribed regular polygons, doubling their sides each step."
        ),
        convergence_class="linear",
    ),
    "Ramanujan": DossierContent(
        discoverer="Srinivasa Ramanujan",
        year="1914",
        formula="1/π = (2√2 / 9801) · Σ (4k)! (1103 + 26390k) / ((k!)^4 · 396^(4k))",
        description=(
            "A modular-equation series of startling efficiency, adding roughly eight "
            "correct digits with every term."
        ),
        convergence_class="linear",
    ),
    "Chudnovsky": DossierContent(
        discoverer="David and Gregory Chudnovsky",
        year="1988",
        formula=(
            "1/π = 12 · Σ (−1)^k (6k)! (13591409 + 545140134k) / "
            "((3k)! (k!)^3 · 640320^(3k + 3/2))"
        ),
        description=(
            "A hypergeometric series adding about 14 digits per term -- the workhorse "
            "behind essentially every modern π world record."
        ),
        convergence_class="linear",
    ),
    "Gauss-Legendre": DossierContent(
        discoverer="Richard Brent and Eugene Salamin",
        year="1976",
        formula=(
            "AGM step: a' = (a+b)/2, b' = √(ab), t' = t − p·(a−a')^2, p' = 2p;  "
            "π ≈ (a+b)^2 / (4t)"
        ),
        description=(
            "An arithmetic-geometric-mean iteration that roughly doubles the number of "
            "correct digits at every step."
        ),
        convergence_class="superlinear",
    ),
}


def all_dossiers() -> list[Dossier]:
    """Return one `Dossier` per REGISTERED estimator, sorted by name.

    Enumeration goes through the registry, so the registry stays authoritative for
    which estimators exist; this layer supplies each one's content. A registered
    estimator with no `_CONTENT` entry raises `KeyError`, so the metadata can never
    silently fall behind the registry.
    """
    dossiers: list[Dossier] = []
    for cls in all_estimators():  # registry-driven and already sorted by name
        try:
            content = _CONTENT[cls.name]
        except KeyError:
            raise KeyError(f"no dossier metadata for registered estimator {cls.name!r}")
        dossiers.append(
            Dossier(
                name=cls.name,  # the estimator class is the single source of the name
                discoverer=content.discoverer,
                year=content.year,
                formula=content.formula,
                description=content.description,
                convergence_class=content.convergence_class,
            )
        )
    return dossiers


def dossier_for(name: str) -> Dossier:
    """Return the `Dossier` for the estimator with this registry `name`.

    Raises `KeyError` if no registered estimator has that name.
    """
    by_name = {d.name: d for d in all_dossiers()}
    try:
        return by_name[name]
    except KeyError:
        raise KeyError(f"no registered estimator named {name!r}")


if __name__ == "__main__":
    from dataclasses import FrozenInstanceError

    from pi_lab.experiments.comparison import PROFILES

    registered = {cls.name for cls in all_estimators()}

    # 1. Metadata covers EXACTLY the registered estimators -- no missing, no stale.
    #    This is what keeps the registry authoritative: the dossier follows it.
    assert set(_CONTENT) == registered, set(_CONTENT) ^ registered

    dossiers = all_dossiers()

    # 2. One dossier per registered estimator, sorted by name, name sourced from
    #    the estimator class.
    assert len(dossiers) == len(registered)
    assert [d.name for d in dossiers] == sorted(registered)

    # 3. Every field is present and well-formed.
    classes = {"sublinear", "linear", "superlinear"}
    for d in dossiers:
        assert d.discoverer and d.formula and d.description, d.name
        assert isinstance(d.year, str) and d.year.strip(), d.name
        assert d.convergence_class in classes, (d.name, d.convergence_class)

    # 4. The convergence class agrees with the comparison harness, which derives it
    #    from each profile's fitter `kind`. Storing the class here is a deliberate,
    #    self-contained duplication of an immutable fact; this check is the guard that
    #    the two encodings can never drift.
    KIND_TO_CLASS = {"power": "sublinear", "geometric": "linear", "quadratic": "superlinear"}
    for d in dossiers:
        expected = KIND_TO_CLASS[PROFILES[d.name].kind]
        assert d.convergence_class == expected, (d.name, d.convergence_class, expected)

    # 5. dossier_for finds by name and rejects unknown names.
    assert dossier_for("Ramanujan").year == "1914"
    assert dossier_for("Chudnovsky").convergence_class == "linear"
    try:
        dossier_for("Squircle")
    except KeyError:
        pass
    else:
        raise AssertionError("dossier_for should raise on an unknown name")

    # 6. Records are frozen and hashable.
    try:
        dossiers[0].year = "x"  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("Dossier should be immutable (frozen)")
    hash(dossiers[0])

    print("dossier.py: all sanity checks passed")
    print(f"  {len(dossiers)} dossiers, keyed to the registry:")
    for d in dossiers:
        print(f"    {d.name:16} {d.year:11} {d.convergence_class}")