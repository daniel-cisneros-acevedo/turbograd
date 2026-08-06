"""Reference engines, built and sized, ready to simulate.

    from turbograd.presets import Turbofan

    turbofan = Turbofan()
    turbofan({"altitude": [0, 3000, 6000], "Mach": [0.0, 0.3, 0.6], "Wf": 1.1},
             health={"hpc": {"eta": 0.97}})

These are validated reference engines with maps and a design point in the box,
not a configuration system. A preset saves you assembling a known machine
correctly - component order, shaft assignment, sizing before deterioration -
and its numbers are pinned by the test suite. Anything with a different
topology is a build of your own against `turbograd.Engine`.
"""

from .turbofan import Turbofan

__all__ = ["Turbofan"]
