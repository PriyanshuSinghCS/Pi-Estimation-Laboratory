
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mpmath

from pi_lab.core.base import PiEstimator, PiValue
from pi_lab.core.reference import error_against_pi


@dataclass(frozen=True)
class Measurement:
    """One measured point on an estimator's convergence curve.

    Frozen (immutable, hashable) and intentionally NOT tuple-like: fields are
    reached by name (`m.error`), never by position or unpacking, so future fields
    can be added without breaking any existing consumer.
    """

    #: The effort level, counted in the estimator's `effort_unit`.
    effort: int
    #: The estimator's output at this effort -- a float or an mpmath.mpf.
    estimate: PiValue
    #: The absolute error |estimate - pi|, as returned by `error_against_pi`.
    error: mpmath.mpf


def measure(
    estimator: PiEstimator,
    efforts: Iterable[int],
    *,
    dps: int = 60,
) -> list[Measurement]:
    
    trajectory = estimator.convergence(efforts)
    return [
        Measurement(effort=n, estimate=est, error=error_against_pi(est, dps=dps))
        for n, est in trajectory
    ]


if __name__ == "__main__":
    from dataclasses import FrozenInstanceError, asdict

    # Throwaway concrete estimators exercise the measurement machinery without
    # depending on any real algorithm's correctness -- the same self-contained
    # style base.py uses. Fixed return values let us assert exact contents.

    class _ConstantFloat(PiEstimator):
        name = "constant-float"

        def estimate(self, n: int) -> float:
            return 3.14  # a fixed float, so each Measurement is predictable

    class _ConstantMpf(PiEstimator):
        name = "constant-mpf"
        uses_arbitrary_precision = True

        def estimate(self, n: int):
            return mpmath.mpf("3.1415926535")  # a fixed mpf near (not equal to) pi

    # 1. One Measurement per effort, in order, with the right fields (float path).
    fest = _ConstantFloat()
    efforts = [1, 10, 100]
    results = measure(fest, efforts)
    assert [m.effort for m in results] == efforts
    assert all(isinstance(m, Measurement) for m in results)
    for m in results:
        assert m.estimate == 3.14
        assert m.error == error_against_pi(3.14, dps=60)  # default dps applied

    # 2. The mpf path works and `dps` flows through to the error measurement.
    mest = _ConstantMpf()
    m_mpf = measure(mest, [5], dps=40)[0]
    assert isinstance(m_mpf.estimate, mpmath.mpf)
    assert m_mpf.error == error_against_pi(mest.estimate(5), dps=40)

    # 3. `measure` delegates the trajectory to `convergence`, so an overriding
    #    subclass is honored (the efficiency seam, proven by a distinct value).
    class _OverridesConvergence(_ConstantFloat):
        def convergence(self, efforts):
            return [(n, 3.0) for n in efforts]  # not 3.14 -- proves measure used this

    over = measure(_OverridesConvergence(), [2, 4])
    assert [(m.effort, m.estimate) for m in over] == [(2, 3.0), (4, 3.0)]

    # 4. The record is frozen and NOT tuple-like -- the stability property it was
    #    chosen for: it cannot be mutated, unpacked, or indexed positionally.
    one = results[0]
    try:
        one.error = mpmath.mpf(0)  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("Measurement should be immutable (frozen)")
    try:
        _a, _b, _c = one  # noqa: F841  -- not iterable, by design
    except TypeError:
        pass
    else:
        raise AssertionError("Measurement should not be unpackable")

    # 5. Records convert cleanly to a dict for serialization (mpf -> str is the
    #    web layer's job later; asdict itself works today).
    d = asdict(one)
    assert set(d) == {"effort", "estimate", "error"}

    print("measurement.py: all sanity checks passed")
    print("  effort   estimate   error")
    for m in measure(_ConstantFloat(), [1, 10, 100, 1000]):
        print(f"{m.effort:>7}   {m.estimate:.5f}   {mpmath.nstr(m.error, 3)}")