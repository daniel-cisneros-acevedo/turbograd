"""
TurboGrad
=========

Differentiable gas turbine performance simulation using PyTorch.
"""

from importlib.metadata import PackageNotFoundError, version as _installed_version

from .engine import Engine
from .data.batch_result import BatchResult

__all__ = [
    "Engine",
    "BatchResult",
]

try:
    # Read from installed metadata rather than repeating the literal here.
    # A hardcoded copy is a copy nobody remembers to update: this one sat at
    # "2.0.0" through thirteen releases before anyone noticed.
    __version__ = _installed_version("turbograd")
except PackageNotFoundError:  # not installed, e.g. running from a source tree
    __version__ = "unknown"
