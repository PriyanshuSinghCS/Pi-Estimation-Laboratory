# → src/pi_lab/simulator.py
"""Precision simulator for the Pi Estimation Laboratory.

Runs an estimator until it reaches a requested decimal precision (8, 16, or 32
digits) and reports the estimate, errors, effort, runtime, and whether the target
was met -- and compares every estimator across the three targets.

It REUSES the existing engine rather than reimplementing it:
  * estimators and their order come from the registry (`all_estimators`);
  * per-estimator construction (seed / working precision) comes from the comparison
    `PROFILES`;
  * each candidate effort's (estimate, error) pair is produced by `measure()`, so
    no measurement logic is duplicated here.
The only genuinely new concerns are the effort SEARCH (escalate the effort until the
target is met or a budget is hit) and wall-clock TIMING, neither of which the
measurement layer provides.
"""

from __future__ import annotations

import time

import mpmath

from pi_lab.core.registry import all_estimators
import pi_lab.algorithms  # noqa: F401 -- importing populates the registry
from pi_lab.experiments.comparison import PROFILES
from pi_lab.experiments.measurement import measure

#: The three precision targets the assignment asks for.
TARGETS = (8, 16, 32)


def _by_name() -> dict:
    """Map estimator name -> class (registry is the source of truth)."""
    return {cls.name: cls for cls in all_estimators()}


def _build(name: str, digits: int):
    """Instantiate the estimator, giving arbitrary-precision ones enough working dps.

    Raises KeyError for an unknown name (callers turn that into an HTTP 404).
    """
    cls = _by_name()[name]
    kwargs = dict(PROFILES[name].construct_kwargs) if name in PROFILES else {}
    if "dps" in kwargs:
        kwargs["dps"] = max(int(kwargs["dps"]), digits + 20)  # never below target + guard
    return cls(**kwargs), cls


def simulate_one(name: str, digits: int, *, time_budget: float = 2.5,
                 max_effort: int = 200_000_000, plateau_patience: int = 4) -> dict:
    """Estimate pi with one algorithm to `digits` decimal places and report the run.

    Escalates the effort (doubling from a small start) and, at each step, asks
    `measure()` for the (estimate, error) at that effort. The search keeps the BEST
    (lowest-error) result seen and stops at the first of: reaching the target
    (<= 10**-digits); the error stalling for `plateau_patience` doublings (the
    estimator has hit its precision ceiling, so more effort is unreasonable); the hard
    effort cap; or the time budget. Float-based estimators (e.g. Archimedes) raise
    OverflowError / ValueError once the effort grows past what their arithmetic can
    represent; those are caught and end the search, returning the best result with
    success=False rather than crashing. No estimator exception escapes this function.
    """
    if digits not in TARGETS:
        raise ValueError(f"digits must be one of {TARGETS}, got {digits!r}")
    estimator, cls = _build(name, digits)
    meas_dps = digits + 25
    with mpmath.workdps(meas_dps):
        target = mpmath.mpf(10) ** (-digits)

    best = None      # the Measurement with the smallest error seen so far
    stale = 0        # consecutive doublings with no improvement
    n = 1
    start = time.perf_counter()
    while True:
        try:
            cur = measure(estimator, [n], dps=meas_dps)[0]   # REUSE the measurement layer
        except (ArithmeticError, ValueError):
            # Effort grew past what a float-based estimator can represent
            # (e.g. Archimedes' polygon side count). Stop; keep the best so far.
            break
        if best is None or cur.error < best.error:
            best, stale = cur, 0
        else:
            stale += 1
        if best.error <= target:          # reached the requested precision
            break
        if stale >= plateau_patience:      # error has stalled -> further effort is pointless
            break
        if n >= max_effort:                # hard ceiling
            break
        if time.perf_counter() - start >= time_budget:
            break
        n *= 2
    runtime = time.perf_counter() - start

    with mpmath.workdps(meas_dps):
        pi_str = mpmath.nstr(+mpmath.pi, digits + 2)
        if best is None:
            # Even the smallest effort failed numerically: report a graceful failure
            # (same JSON keys) so accuracy_analysis() always completes.
            return {
                "estimator": name,
                "effort_unit": cls.effort_unit,
                "requested_digits": digits,
                "estimate": "nan",
                "actual_pi": pi_str,
                "absolute_error": "inf",
                "relative_error": "inf",
                "effort": int(n),
                "runtime_seconds": round(runtime, 6),
                "success": False,
            }
        rel = best.error / mpmath.pi
        return {
            "estimator": name,
            "effort_unit": cls.effort_unit,
            "requested_digits": digits,
            "estimate": mpmath.nstr(mpmath.mpf(best.estimate), digits + 2),
            "actual_pi": pi_str,
            "absolute_error": mpmath.nstr(best.error, 6),
            "relative_error": mpmath.nstr(rel, 6),
            "effort": int(best.effort),
            "runtime_seconds": round(runtime, 6),
            "success": bool(best.error <= target),
        }


def accuracy_analysis(*, targets=TARGETS, time_budget: float = 0.4,
                      max_effort: int = 20_000_000) -> dict:
    """Run every estimator at every target and summarise the comparison.

    Returns the per-(estimator, target) rows, a per-target summary (fastest, slowest,
    least/most effort among the runs that reached the target, plus best/worst accuracy
    over all runs at that target), and short data-driven written conclusions.
    """
    names = sorted(_by_name())
    rows = [simulate_one(name, d, time_budget=time_budget, max_effort=max_effort)
            for name in names for d in targets]

    def aerr(r):
        return mpmath.mpf(r["absolute_error"])

    summaries = {}
    for d in targets:
        cells = [r for r in rows if r["requested_digits"] == d]
        ok = [r for r in cells if r["success"]]
        summaries[str(d)] = {
            "digits": d,
            "succeeded": [r["estimator"] for r in ok],
            "failed": [r["estimator"] for r in cells if not r["success"]],
            "fastest": min(ok, key=lambda r: r["runtime_seconds"])["estimator"] if ok else None,
            "slowest": max(ok, key=lambda r: r["runtime_seconds"])["estimator"] if ok else None,
            "least_effort": min(ok, key=lambda r: r["effort"])["estimator"] if ok else None,
            "most_effort": max(ok, key=lambda r: r["effort"])["estimator"] if ok else None,
            "best_accuracy": min(cells, key=aerr)["estimator"],
            "worst_accuracy": max(cells, key=aerr)["estimator"],
        }
    return {
        "targets": list(targets),
        "rows": rows,
        "summaries": summaries,
        "conclusions": _conclusions(summaries, names, targets),
    }


def _conclusions(summaries, names, targets) -> list:
    """Short written conclusions built from the measured summaries."""
    total = len(names)
    out = []
    for d in targets:
        s = summaries[str(d)]
        n_ok = len(s["succeeded"])
        if n_ok:
            out.append(
                f"At {d} digits, {n_ok} of {total} algorithms reached the target; "
                f"{s['fastest']} was fastest and {s['least_effort']} needed the least effort, "
                f"while {s['best_accuracy']} was the most accurate."
            )
        else:
            out.append(
                f"At {d} digits, none of the {total} algorithms reached the target within the "
                f"effort and time budget."
            )
    hardest = max(targets)
    reached = summaries[str(hardest)]["succeeded"]
    if reached:
        out.append(
            f"Only {', '.join(reached)} reached {hardest} digits, confirming that high precision "
            f"needs the arbitrary-precision algorithms rather than the elementary float-based ones."
        )
    else:
        out.append(
            f"No algorithm reached {hardest} digits in this run, so high precision is bounded by the "
            f"effort/time budget and by float-based methods' machine-precision ceiling."
        )
    return out


if __name__ == "__main__":
    names = sorted(_by_name())
    assert names, "registry is empty"

    # 1. A single simulation returns the full result contract with correct types.
    r = simulate_one(names[0], 8, time_budget=0.5, max_effort=100_000)
    keys = {"estimator", "effort_unit", "requested_digits", "estimate", "actual_pi",
            "absolute_error", "relative_error", "effort", "runtime_seconds", "success"}
    assert set(r) == keys, set(r) ^ keys
    assert r["requested_digits"] == 8 and isinstance(r["success"], bool)
    assert isinstance(r["effort"], int) and isinstance(r["runtime_seconds"], float)
    assert isinstance(r["estimate"], str) and isinstance(r["absolute_error"], str)

    # 2. A precision that is not one of the three targets is rejected.
    try:
        simulate_one(names[0], 10)
    except ValueError:
        pass
    else:
        raise AssertionError("digits not in TARGETS should raise ValueError")

    # 3. An unknown estimator raises (the route turns this into a 404).
    try:
        simulate_one("Definitely Not Real", 8)
    except KeyError:
        pass
    else:
        raise AssertionError("unknown estimator should raise KeyError")

    # 4. The accuracy analysis has a row per (estimator, target) and a summary per target.
    a = accuracy_analysis(time_budget=0.2, max_effort=50_000)
    assert a["targets"] == list(TARGETS)
    assert len(a["rows"]) == len(names) * len(TARGETS)
    assert set(a["summaries"]) == {"8", "16", "32"}
    for s in a["summaries"].values():
        assert {"digits", "succeeded", "failed", "fastest", "slowest", "least_effort",
                "most_effort", "best_accuracy", "worst_accuracy"} <= set(s)
        assert s["best_accuracy"] in names and s["worst_accuracy"] in names
        assert s["fastest"] is None or s["fastest"] in names
    assert isinstance(a["conclusions"], list) and len(a["conclusions"]) >= len(TARGETS)

    print("simulator.py: all sanity checks passed")
    print("  targets:", TARGETS, "| algorithms:", len(names))
    print("  sample:", names[0], "@ 8 digits -> success =", r["success"],
          "| effort =", r["effort"], "| abs error =", r["absolute_error"])