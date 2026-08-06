"""How owners are named in the global state vector.

Shafts and components share one namespace there, so a shaft's entries are
prefixed to keep them distinct from a component's. Every place that writes
or reads that convention goes through this module - `Engine.compile()`
builds the names, `Engine._state_owner()` resolves them back, and the viz
layer splits them for display.
"""

from __future__ import annotations

SHAFT_OWNER_PREFIX = "shaft_"


def shaft_owner_name(shaft_number: str) -> str:
    """Name a shaft carries in the global state vector: "1" -> "shaft_1"."""
    return f"{SHAFT_OWNER_PREFIX}{shaft_number}"


def is_shaft_owner(owner_name: str) -> bool:
    """Whether a state-vector owner name refers to a shaft rather than a component.

    Only a hint. A component is free to be called "shaft_something", so
    callers that can consult the component registry should check it first.
    """
    return owner_name.startswith(SHAFT_OWNER_PREFIX)


def shaft_number_from_owner(owner_name: str) -> str:
    """Inverse of `shaft_owner_name`: "shaft_1" -> "1"."""
    if not is_shaft_owner(owner_name):
        raise ValueError(f"'{owner_name}' is not a shaft owner name.")
    return owner_name[len(SHAFT_OWNER_PREFIX):]
