from __future__ import annotations

from typing import Optional, List, TYPE_CHECKING
import weakref

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from ..engine import Engine

from ..core.naming import shaft_owner_name
from .param_store import ParamStore


class Shaft(nn.Module):
    """Mechanical link between a turbine and the compressors it drives. All members turn at one speed.

    Owns shaft speed as a single unknown (rather than duplicating it per
    component) and accumulates each member's power contribution into
    `PW_sum`, which must sum to zero in steady state.

    Declares no error itself. Balance is checked by the turbine's
    `PW_error`, which is why the turbine must execute last on its shaft -
    only then is `PW_sum` complete.

    Parameters
    ----------
    shaft_nr : int
        Which shaft this is. A two-spool engine has 1 (HP) and 2 (LP).
    name : str, optional
        Defaults to "shaft_{shaft_nr}". See `core/naming.py`.
    """

    def __init__(
        self,
        shaft_nr: int,
        name: str = "",
    ) -> None:
        super().__init__()
        self.shaft_nr = int(shaft_nr)
        self._name = name or shaft_owner_name(str(self.shaft_nr))

        # Weak, so a discarded engine is not kept alive by its own shafts.
        self._engine_ref: weakref.ref[Engine] | None = None

        self.states = ParamStore(owner=None)
        self._state_order: List[str] = []

        # Who is on this shaft. Used to check execution order at compile().
        self._components: List[str] = []

        # Physical speed [rpm] the normalised state is measured against.
        self._Ndes_ref: torch.Tensor | None = None

        # Running total of member powers; zeroed before every gas-path walk.
        self.PW_sum: torch.Tensor | None = None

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
        """The engine's dtype. Float64 only before the shaft joins an engine."""
        engine = self.engine
        if engine is not None and hasattr(engine, "dtype"):
            return engine.dtype
        return torch.float64

    @property
    def _device(self) -> torch.device:
        """The engine's device. See `_dtype` for why the fallback exists."""
        engine = self.engine
        if engine is not None and hasattr(engine, "device"):
            return engine.device
        return torch.device("cpu")

    def set_engine(self, engine: "Engine") -> None:
        self._engine_ref = weakref.ref(engine)

    def _register_states(self) -> None:
        """Speed as a fraction of design speed, the shaft's one unknown."""
        self.reg_state("N", init=1.0)

    def reg_state(self, name: str, init: float = 1.0) -> torch.Tensor:
        """Claim one unknown in the global state vector (see Component.reg_state)."""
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

    def set_Ndes(self, Ndes: torch.Tensor) -> None:
        """Declare the design speed this shaft's normalised state refers to.

        Every member on the shaft calls this during sizing, and the last one
        wins - the turbine, by execution order. GSPy resolves the same
        ambiguity the same way, so the two agree on reported N.
        """
        self._Ndes_ref = Ndes.detach().clone()

    @property
    def Ndes_ref(self) -> torch.Tensor:
        """Design speed [rpm], the reference for reporting physical N."""
        if self._Ndes_ref is None:
            raise RuntimeError(
                f"{self._name}: Ndes_ref not set. "
                "Run forward_design before accessing N_physical."
            )
        return self._Ndes_ref

    @property
    def N_physical(self) -> torch.Tensor:
        """Shaft speed in rpm, for reporting. The solver works in the normalised state."""
        return self.Ndes_ref * self.states.N.to(self._dtype)

    def reset_power(self, n_points: int = 1) -> None:
        """Zero the power total before a gas-path walk.

        Without this the sum would carry over from the previous solver
        iterate and the shaft would balance against an accumulating total.
        """
        self.PW_sum = torch.zeros(n_points, 1, dtype=self._dtype, device=self._device)

    def accumulate_power(self, PW: torch.Tensor) -> None:
        """Add one member's power to the shaft total.

        One sign convention is applied consistently. Power is positive going
        into the gas. A compressor raises enthalpy, so its PW is positive and
        it loads the shaft. A turbine drops enthalpy, so its PW is negative
        and it drives the shaft. Callers pass turbine power already multiplied
        by mechanical efficiency, since only that fraction reaches the shaft.

        The shaft is in balance exactly when the total is zero, which is what
        `Turbine.PW_error` measures.
        """
        if self.PW_sum is None:
            raise RuntimeError("Call reset_power() before accumulate_power().")
        self.PW_sum = self.PW_sum + PW.reshape(-1, 1)

    def __repr__(self) -> str:
        components_str = ", ".join(self._components) if self._components else "none"
        return (
            f"Shaft(shaft_nr={self.shaft_nr}, name='{self._name}', "
            f"components=[{components_str}])"
        )
