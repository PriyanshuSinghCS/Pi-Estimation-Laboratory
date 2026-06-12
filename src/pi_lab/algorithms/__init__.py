# → src/pi_lab/algorithms/__init__.py
"""Pi estimation algorithms.

Importing this package imports every estimator module, which is what registers
each estimator with pi_lab.core.registry (registration is an import side effect).
"""

from pi_lab.algorithms.leibniz import LeibnizEstimator
from pi_lab.algorithms.monte_carlo import MonteCarloEstimator
from pi_lab.algorithms.nilakantha import NilakanthaEstimator
from pi_lab.algorithms.archimedes import ArchimedesEstimator
from pi_lab.algorithms.ramanujan import RamanujanEstimator
from pi_lab.algorithms.chudnovsky import ChudnovskyEstimator
from pi_lab.algorithms.gauss_legendre import GaussLegendreEstimator