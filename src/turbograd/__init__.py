"""
TurboGrad
=========

Differentiable gas turbine performance simulation using PyTorch.
"""

from .engine import Engine
from .data.batch_result import BatchResult

__all__ = [
    "Engine",
    "BatchResult",
]

__version__ = "0.1.0"
