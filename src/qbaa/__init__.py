"""QBAA: motor limpio de Quantum Bold Asset Allocation, sin look-ahead."""

from qbaa.config import QBAAConfig
from qbaa.strategy import run_qbaa

__all__ = ["QBAAConfig", "run_qbaa"]
__version__ = "1.0.0"
