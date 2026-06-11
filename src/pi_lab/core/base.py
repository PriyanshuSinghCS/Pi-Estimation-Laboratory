# → src/pi_lab/core/base.py
"""Core abstraction for the Pi Estimation Laboratory.

This module defines `PiEstimator`, the abstract base class that every
pi-estimation algorithm in the project implements. The design goal is a single,
uniform runtime interface -- `estimate(n)` -- so that the experiment, comparison,
and (later) dashboard layers can be written once and work for every algorithm,
present or future.

Algorithm-specific configuration (random seed, precision, numerical stability)
is supplied to each subclass's CONSTRUCTOR, which keeps the runtime call uniform.
Error measurement is deliberately NOT part of this contract; it lives in
`pi_lab.core.reference`, because producing an estimate and judging it against a
known value of pi are separate responsibilities.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Union

import mpmath

# An estimate is either an ordinary float (the elementary methods) or an
# arbitrary-precision mpmath float (the high-precision methods). The contract is
# type-agnostic; the float/mpf distinction is reconciled only at the boundaries
# (error measurement in reference.py, and serialization for the web layer later).
PiValue = Union[float, mpmath.mpf]


class PiEstimator(ABC):
    """Abstract base class for every pi-estimation algorithm.

    Subclasses MUST implement `estimate`. They describe themselves by overriding
    the metadata class attributes below, and they receive any algorithm-specific
    configuration through their own `__init__`.
    """

    # --- Metadata: intrinsic to the algorithm, so these live at class level. ---
    #: Human-readable name, used by tables and (later) the dashboard menu.
    name: str = "unnamed"
    #: What the effort parameter `n` counts: "terms"/"samples"/"iterations"/"doublings".
    effort_unit: str = "steps"
    #: True if the estimate is a random variable (only Monte Carlo, for now).
    is_stochastic: bool = False
    #: True if the algorithm can return a two-sided bracket on pi (only Archimedes).
    produces_bounds: bool = False
    #: True if the algorithm returns an mpf and was configured with a `dps`.
    uses_arbitrary_precision: bool = False

    # --- Required: the single operation every algorithm must provide. ---
    @abstractmethod
    def estimate(self, n: int) -> PiValue:
        """Estimate pi using effort level `n`.

        Args:
            n: A positive integer amount of work, measured in `effort_unit`.

        Returns:
            The estimate of pi, as a float or an mpmath.mpf.
        """
        ...

    # --- Optional: provided here; subclasses MAY override for efficiency. ---
    def convergence(self, efforts: Iterable[int]) -> list[tuple[int, PiValue]]:
        """Return the trajectory of (n, estimate) pairs over the given efforts.

        The default implementation calls `estimate(n)` independently for each n.
        For cumulative algorithms (e.g. Leibniz, Monte Carlo, the AGM) this
        recomputes work; such subclasses MAY override this method to accumulate
        their running state in a single pass. Note that this method returns
        ESTIMATES only -- pairing them with errors, ensembles, or slope fits is
        the job of the experiments layer, not of the estimator.
        """
        return [(n, self.estimate(n)) for n in efforts]

    # --- Optional capability: only meaningful when produces_bounds is True. ---
    def bounds(self, n: int) -> tuple[PiValue, PiValue]:
        """Return (lower, upper) such that lower <= pi <= upper.

        Only bounding methods (Archimedes) override this. The default raises
        NotImplementedError; callers should check the `produces_bounds` flag
        before relying on it.
        """
        raise NotImplementedError(f"{self.name} does not produce bounds")

    def __repr__(self) -> str:  # convenience for debugging and test output
        return f"<{type(self).__name__} name={self.name!r}>"


if __name__ == "__main__":
    # Sanity checks for the PiEstimator contract. We define throwaway concrete
    # subclasses to exercise the abstract base without depending on a real algorithm.

    # 1. The abstract base cannot be instantiated directly.
    try:
        PiEstimator()  # type: ignore[abstract]
    except TypeError:
        pass
    else:
        raise AssertionError("PiEstimator should not be instantiable directly")

    # 2. A subclass that omits estimate() is still abstract.
    class _Incomplete(PiEstimator):
        pass

    try:
        _Incomplete()  # type: ignore[abstract]
    except TypeError:
        pass
    else:
        raise AssertionError("Subclass without estimate() should be abstract")

    # 3. A minimal concrete subclass works and inherits the metadata defaults.
    class _ConstantEstimator(PiEstimator):
        name = "constant"
        effort_unit = "calls"

        def estimate(self, n: int) -> float:
            return 3.14  # not pi -- just a fixed value to test the plumbing

    est = _ConstantEstimator()
    assert est.estimate(1) == 3.14
    assert est.name == "constant"
    assert est.effort_unit == "calls"
    # Flags fall back to the base defaults.
    assert est.is_stochastic is False
    assert est.produces_bounds is False
    assert est.uses_arbitrary_precision is False

    # 4. The default convergence() returns (n, estimate) pairs, estimates only.
    traj = est.convergence([1, 5, 10])
    assert traj == [(1, 3.14), (5, 3.14), (10, 3.14)]

    # 5. bounds() raises unless the subclass opts in.
    try:
        est.bounds(10)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("bounds() should raise for a non-bounding estimator")

    print("base.py: all sanity checks passed")
    print("repr:", repr(est))