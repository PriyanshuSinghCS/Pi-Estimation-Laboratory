# → src/pi_lab/core/registry.py
"""Registry of available pi estimators.

A tiny, decorator-based registry so that generic code -- comparison studies, the
future experiment layer, the eventual dashboard -- can enumerate every estimator
without hard-coding a list. Adding a new estimator becomes a local change: mark
its class with @register, and it appears everywhere automatically.

The registry stores estimator CLASSES (not instances), keyed by each estimator's
human-readable `name`. Storing classes keeps configuration (seed, dps, stable) a
decision the consumer makes at instantiation, rather than baking one fixed
configuration into the registry.

Population is an import side effect: a class registers when its module is imported,
so the registry is fully populated only once every estimator module has been
imported; pi_lab.algorithms.__init__ performs that import.

On `python -m`: running an estimator module as a script loads it twice -- once
imported via the package (under its real dotted name) and once as __main__ -- which
defines its classes a second time. register() tolerates THAT specific case (same
qualified name, with one copy loaded as __main__) so the module self-tests keep
working, while still rejecting genuine name clashes between different estimators.
"""

from __future__ import annotations

from pi_lab.core.base import PiEstimator

# name -> estimator class. Private: consumers use register() / all_estimators().
_REGISTRY: dict[str, type[PiEstimator]] = {}


def register(cls: type[PiEstimator]) -> type[PiEstimator]:
    """Register an estimator class under its `name`, returning the class unchanged.

    Intended as a class decorator:

        @register
        class LeibnizEstimator(PiEstimator):
            name = "Gregory-Leibniz"
            ...

    Raises:
        TypeError: if `cls` is not a PiEstimator subclass.
        ValueError: if a genuinely different class is already registered under the
            same name. The one tolerated exception is the `python -m` dual-load of
            the SAME estimator -- identical qualified name, with one copy loaded as
            __main__ -- which keeps the module self-tests working.
    """
    if not (isinstance(cls, type) and issubclass(cls, PiEstimator)):
        raise TypeError(f"register expects a PiEstimator subclass, got {cls!r}")
    name = cls.name
    if name in _REGISTRY:
        existing = _REGISTRY[name]
        # Tolerate ONLY the genuine `python -m` dual-load: the same estimator
        # defined twice, which has an identical qualified name AND one of the two
        # copies loaded as __main__. Anything else -- a different qualname, or the
        # same qualname across two real modules -- is a real clash and must raise.
        is_dual_load = (
            existing.__qualname__ == cls.__qualname__
            and "__main__" in (existing.__module__, cls.__module__)
        )
        if not is_dual_load:
            raise ValueError(
                f"duplicate estimator name {name!r}: already registered to "
                f"{existing.__module__}.{existing.__qualname__}, cannot also "
                f"register {cls.__module__}.{cls.__qualname__}"
            )
        return cls  # benign dual-load; keep the first registration
    _REGISTRY[name] = cls
    return cls  # transparent: the decorated class is returned unchanged


def all_estimators() -> list[type[PiEstimator]]:
    """Return all registered estimator classes, sorted by name.

    The result is a fresh list (sorting copies it), so callers cannot mutate the
    registry through it.
    """
    return sorted(_REGISTRY.values(), key=lambda c: c.name)


if __name__ == "__main__":
    # Self-test in isolation: the real estimators are NOT imported here, so the
    # registry contains only the throwaway classes defined below. The crafted
    # __module__/__qualname__ values simulate cross-module scenarios that would
    # otherwise require separate files.

    @register
    class _Beta(PiEstimator):
        name = "beta"

        def estimate(self, n: int) -> float:
            return 3.0

    @register
    class _Alpha(PiEstimator):
        name = "alpha"

        def estimate(self, n: int) -> float:
            return 3.0

    # register returns the decorated class unchanged (transparent decorator)
    class _Gamma(PiEstimator):
        name = "gamma"

        def estimate(self, n: int) -> float:
            return 3.0

    assert register(_Gamma) is _Gamma

    # all_estimators returns the registered CLASSES, sorted by name
    assert all_estimators() == [_Alpha, _Beta, _Gamma]
    assert all(isinstance(c, type) for c in all_estimators())  # classes, not instances

    # the returned list is a fresh copy; mutating it leaves the registry intact
    snapshot = all_estimators()
    snapshot.append("junk")
    assert all_estimators() == [_Alpha, _Beta, _Gamma]

    # TOLERATED: the genuine `python -m` dual-load -- the same estimator defined
    # twice (identical qualname), one copy as __main__, one as a real module.
    @register
    class _DualMain(PiEstimator):
        name = "dual"

        def estimate(self, n: int) -> float:
            return 3.0

    class _DualImported(PiEstimator):
        name = "dual"

        def estimate(self, n: int) -> float:
            return 3.0

    _DualImported.__qualname__ = "_DualMain"                # same qualified name
    _DualImported.__module__ = "pi_lab.algorithms.dual"     # a real (non-__main__) module
    assert register(_DualImported) is _DualImported         # tolerated: one side is __main__
    assert sum(1 for c in all_estimators() if c.name == "dual") == 1  # still one entry

    # REJECTED: a real clash between two DIFFERENT estimators that share a qualname
    # but live in two real modules (NEITHER is __main__) -- the case Option A hardens.
    class _CollideFoo(PiEstimator):
        name = "collide"

        def estimate(self, n: int) -> float:
            return 3.0

    _CollideFoo.__module__ = "pi_lab.algorithms.foo"
    register(_CollideFoo)

    class _CollideBar(PiEstimator):
        name = "collide"

        def estimate(self, n: int) -> float:
            return 3.0

    _CollideBar.__qualname__ = "_CollideFoo"                # same qualname...
    _CollideBar.__module__ = "pi_lab.algorithms.bar"        # ...but a different real module
    try:
        register(_CollideBar)
    except ValueError:
        pass
    else:
        raise AssertionError("same-name cross-module clash should raise")

    # REJECTED: a plain duplicate name on a clearly different class
    try:
        @register
        class _DupAlpha(PiEstimator):
            name = "alpha"

            def estimate(self, n: int) -> float:
                return 3.0
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate name should raise ValueError")

    # REJECTED: a non-PiEstimator class
    try:
        @register
        class _Rogue:
            name = "rogue"
    except TypeError:
        pass
    else:
        raise AssertionError("non-PiEstimator should raise TypeError")

    print("registry.py: all sanity checks passed")
    print("registered (sorted by name):", [c.name for c in all_estimators()])