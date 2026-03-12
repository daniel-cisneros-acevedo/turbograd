from __future__ import annotations

import functools
import weakref
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from ..engine import Engine

from .param_store import ParamStore


# ---------------------------------------------------------------------------
# Error Equation Decorator
# ---------------------------------------------------------------------------
def error(name: str):
    """
    Decorator to register a method as a conservation error computation.

    Usage
    -----
    In component class -->

        @error("W_error")
        def _W_error(self) -> torch.Tensor:
            return (self.W - self._upstream_W) / self.design.Wdes

    The decorated method:
    - Must return a scalar torch.Tensor
    - Is automatically discovered by ``error_names()``
    - Should be called at the end of ``forward()`` via ``self._set_errors()``


    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs) -> torch.Tensor:
            result = func(self, *args, **kwargs)
            if not isinstance(result, torch.Tensor):
                raise TypeError(
                    f"Error '{name}' in {self.name} must return a Tensor, "
                    f"got {type(result).__name__}"
                )
            return result
        wrapper._error_name = name
        return wrapper
    return decorator


class Component(nn.Module):
    """
    Base class for all TorchGSPyEngine components.



    Error Declaration
    -----------------
    Components declare conservation errors using the ``@error`` decorator::

        @error("W_error")
        def _W_error(self) -> torch.Tensor:
            return (self.W - self._upstream_W) / self.design.Wdes

    At the end of ``forward()``, call ``self._set_errors()`` to populate
    ``self.errors`` from all decorated methods.

    Notes
    -----
    Components are intentionally stateful during execution. Solver state binding,
    error evaluation, and gas-path mutation are coordinated externally by the
    Engine. Subclasses should not perform any solving internally.
    """

    # Class-level registry: maps error_name -> method_name
    # Populated by __init_subclass__ for each concrete component class
    _error_registry: Dict[str, str] = {}

    def __init_subclass__(cls, **kwargs):
        """Scan for @error-decorated methods and build the error registry."""
        super().__init_subclass__(**kwargs)

        # Build registry from all classes in MRO (child methods override parent)
        registry: Dict[str, str] = {}
        for klass in reversed(cls.__mro__):
            for attr_name, attr in vars(klass).items():
                if callable(attr) and hasattr(attr, "_error_name"):
                    error_name = attr._error_name
                    registry[error_name] = attr_name

        cls._error_registry = registry

    def __init__(self, name: str, stationin: int, stationout: int, debug: bool = False):
        super().__init__()
        self.name = name
        self.stationin = int(stationin)
        self.stationout = int(stationout)
        self.debug = bool(debug)

        # Backreference to engine (set by engine after construction)
        # Uses weakref to avoid circular reference (Engine -> Component -> Engine)
        # which would prevent garbage collection
        self._engine_ref: Callable[[], Optional["Engine"]] = lambda: None

        # Parameter stores (dtype inherited from engine via _dtype property)
        self.design = ParamStore(owner=self)
        self.od = ParamStore(owner=self)

        # Free state
        self.states = ParamStore(owner=self)
        self._state_order: list[str] = []

        # Errors dict - populated by _set_errors() at end of forward()
        self.errors: Dict[str, torch.Tensor] = {}


    @property
    def engine(self) -> Optional["Engine"]:
        """Parent Engine (weak reference; None if engine was deleted)."""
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
        """Inherit device from Engine, with fallback to inferred or CPU."""
        eng = self.engine
        if eng is not None and hasattr(eng, "device"):
            return eng.device
        inferred = self._infer_device()
        return inferred if inferred is not None else torch.device("cpu")

    def _tensor(self, value: Any, shape: Optional[tuple] = None) -> torch.Tensor:
        """Create a tensor with the component's dtype and device."""
        t = torch.as_tensor(value, dtype=self._dtype, device=self._device)
        return t.reshape(shape) if shape is not None else t

    def _zeros(self, *shape: int) -> torch.Tensor:
        """Create a zero tensor with the component's dtype and device."""
        return torch.zeros(shape, dtype=self._dtype, device=self._device)

    def _ones(self, *shape: int) -> torch.Tensor:
        """Create a ones tensor with the component's dtype and device."""
        return torch.ones(shape, dtype=self._dtype, device=self._device)

    def set_engine(self, engine: "Engine") -> None:
        """Set the weak back-reference to the parent Engine."""
        self._engine_ref = weakref.ref(engine)


    def reg_state(
        self,
        name: str,
        init: float = 1.0,
    ) -> torch.Tensor:
        """Register a solver state variable (buffer overwritten by Engine each eval)."""
        if name not in self._state_order:
            self._state_order.append(name)
        return self.states.reg_scalar(name, init, allow_none=False, device=self._infer_device())


    def state_names(self) -> list[str]:
        return list(self._state_order)

    def error_names(self) -> list[str]:
        """Sorted names of all @error-decorated conservation equations."""
        return sorted(self._error_registry.keys())

    def _set_errors(self) -> None:
        """Evaluate all @error methods and store results in self.errors.

        Call at the end of forward() after all intermediates are computed.
        """
        self.errors = {}
        for error_name, method_name in self._error_registry.items():
            method = getattr(self, method_name)
            try:
                value = method()
            except Exception as e:
                raise RuntimeError(
                    f"{self.name}: failed to compute error '{error_name}' "
                    f"via method '{method_name}': {e}"
                ) from e
            self.errors[error_name] = value
    

    def apply_design(
        self,
        strict: bool = True,
        allow_new: bool = False,
        **design_kwargs: Any,
    ) -> None:
        """Apply design-point values to the design ParamStore.

        Updates existing keys in-place. Unknown keys raise KeyError
        unless allow_new=True.
        """
        if not hasattr(self, "design"):
            raise AttributeError(f"{self.name}: component has no `design` store.")

        for key, value in design_kwargs.items():
            if self.design.has(key):
                target = self.design.get(key)
                t = self._to_scalar_tensor(value, device=target.device, dtype=target.dtype)
                with torch.no_grad():
                    target.copy_(t)
                continue

            if allow_new:

                self.design.set_fixed(key, value, device=self._infer_device())
                continue

            if strict:
                raise KeyError(
                    f"{self.name}: unknown design key '{key}'. "
                    "Declare it via design.reg_scalar(...) or enable allow_new=True."
                )



    @staticmethod
    def _to_scalar_tensor(value: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            t = value
        else:
            t = torch.tensor(value)
        return t.to(device=device, dtype=dtype).reshape(())
    

    # ------------------------------------------------------------------
    # Live collection of station tensor values
    # ------------------------------------------------------------------
    def record_station_auto(self, gas, station: int, extras: Optional[Dict[str, torch.Tensor]] = None) -> None:
        """Record differentiable station values into engine live probe registry."""
        if self.engine is None:
            return
        rec = getattr(self.engine, "record_station_live", None)
        if callable(rec):
            rec(station=int(station), gas=gas, extras=extras)


    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def log_station_auto(self, gas, station: int, extras: Optional[Dict[str, torch.Tensor]] = None) -> None:
        """Log station into the active EngineRunContext (detached)."""
        if self.engine is None:
            return
        ctx = getattr(self.engine, "_active_runcontext", None)
        if ctx is None:
            return
        ctx.log_station(station=station, gas=gas, extras=extras)

    def log_params_auto(self) -> None:
        """Log adapt_* parameters into the active EngineRunContext."""
        if self.engine is None:
            return
        ctx = getattr(self.engine, "_active_runcontext", None)
        if ctx is None:
            return

        for attr_name in dir(self):
            if not attr_name.startswith("adapt_"):
                continue
            attr = getattr(self, attr_name, None)
            if isinstance(attr, torch.nn.Parameter):
                full_name = f"{self.name}.{attr_name}"
                ctx.add_param(full_name, attr)


    # ------------------------------------------------------------------
    # Convenience API
    # ------------------------------------------------------------------
    def set_design_fixed(self, **kwargs: Any) -> "Component":
        for k, v in kwargs.items():
            self.design.set_fixed(k, v, device=self._infer_device())
        return self

    def set_od_fixed(self, **kwargs: Any) -> "Component":
        for k, v in kwargs.items():
            self.od.set_fixed(k, v, device=self._infer_device())
        return self

    def _infer_device(self) -> Optional[torch.device]:
        """Best-effort device inference from existing parameters/buffers."""
        for p in self.parameters(recurse=False):
            return p.device
        for b in self.buffers(recurse=False):
            return b.device
        return None

    # ------------------------------------------------------------------
    # Debug printer
    # ------------------------------------------------------------------
    def PrintPerformance(self, condition, gas):
        """Debug print of gas-path state (from GSPy)."""
        if not self.debug:
            return

        print(f"{self.name}")
        print(f"\t{condition}:")

        def _item(x):
            return x.item() if isinstance(x, torch.Tensor) else float(x)

        print(f"\t\tMass flow  : {_item(gas.mass_flow):.2f} kg/s")
        print(f"\t\tTemperature: {_item(gas.T):.1f} K")
        print(f"\t\tPressure   : {_item(gas.P):.0f} Pa")
        print(f"\t\tEnthalpy   : {_item(gas.enthalpy_mass):.1f} J/kg")
        print(f"\t\tEntropy    : {_item(gas.entropy_mass):.1f} J/kg-K")
        print(f"\t\tDensity    : {_item(gas.density_mass):.6f} kg/m3")
        print(f"\t\tCp         : {_item(gas.cp_mass):.2f} J/kg-K")