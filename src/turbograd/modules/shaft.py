from __future__ import annotations

from typing import Optional, List, TYPE_CHECKING
import weakref

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from ..engine import Engine

from .param_store import ParamStore


class Shaft(nn.Module):
    """
    Represents a mechanical shaft connecting rotating components (compressors, turbines).

    The shaft owns the normalized speed state (N/Ndes) that is shared by all components
    on this shaft. Components reference the shaft by its shaft_nr and access the speed
    state via `shaft.states.N`.

    Parameters
    ----------
    shaft_nr : int
        Integer identifier for this shaft (e.g., 1 for HP spool, 2 for LP spool).
    name : str, optional
        Human-readable name. Defaults to "shaft_{shaft_nr}".
    """

    def __init__(
        self,
        shaft_nr: int,
        name: str = "",
    ) -> None:
        super().__init__()
        self.shaft_nr = int(shaft_nr)
        self._name = name or f"shaft_{shaft_nr}"

        # Weak reference to parent engine (set by engine.add_shaft or similar)
        self._engine_ref: weakref.ref[Engine] | None = None

        # Solver state storage
        self.states = ParamStore(owner=None)
        self._state_order: List[str] = []

        # List of component names attached to this shaft (for debugging/introspection)
        self._components: List[str] = []

        # Register the normalized speed state
        self._register_states()

    @property
    def name(self) -> str:
        """Return the shaft name."""
        return self._name

    @property
    def engine(self) -> Optional["Engine"]:
        """Return the parent Engine, or None if not set or engine was deleted."""
        if self._engine_ref is None:
            return None
        return self._engine_ref()

    @property
    def _dtype(self) -> torch.dtype:
        """Inherit dtype from Engine, with fallback to float64."""
        eng = self.engine
        if eng is not None and hasattr(eng, "dtype"):
            return eng.dtype
        return torch.float64

    @property
    def _device(self) -> torch.device:
        """Inherit device from Engine, with fallback to CPU."""
        eng = self.engine
        if eng is not None and hasattr(eng, "device"):
            return eng.device
        return torch.device("cpu")

    def set_engine(self, engine: "Engine") -> None:
        """Set the weak back-reference to the parent Engine."""
        self._engine_ref = weakref.ref(engine)

    def _register_states(self) -> None:
        """Register the N state (normalised speed)."""
        self.reg_state("N", init=1.0)

    def reg_state(self, name: str, init: float = 1.0) -> torch.Tensor:
        """Register a solver state variable."""
        if name not in self._state_order:
            self._state_order.append(name)
        return self.states.reg_scalar(
            name, init, allow_none=False, device=self._device
        )

    def state_names(self) -> List[str]:
        """State names in registration order (typically ["N"])."""
        return list(self._state_order)

    def error_names(self) -> List[str]:
        """Shaft contributes no errors (power balance lives on the turbine)."""
        return []

    def add_component(self, component_name: str) -> None:
        """Register a component name on this shaft (bookkeeping only)."""
        if component_name not in self._components:
            self._components.append(component_name)

    def get_components(self) -> List[str]:
        """Component names attached to this shaft."""
        return list(self._components)

    def __repr__(self) -> str:
        components_str = ", ".join(self._components) if self._components else "none"
        return (
            f"Shaft(shaft_nr={self.shaft_nr}, name='{self._name}', "
            f"components=[{components_str}])"
        )
