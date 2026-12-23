"""QBAA: motor limpio de Quantum Bold Asset Allocation, sin look-ahead."""

from qbaa.config import QBAAConfig
from qbaa.experiments import run_experiment_grid, timing_luck_sensitivity
from qbaa.strategy import run_qbaa
from qbaa.tactical import run_tactical

__all__ = [
    "QBAAConfig",
    "run_qbaa",
    "run_tactical",
    "run_experiment_grid",
    "timing_luck_sensitivity",
]
__version__ = "1.0.0"
