from __future__ import annotations

import functools
import weakref
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from ..engine import Engine

from .param_store import ParamStore


def error(name: str):
    """Declare one row of the engine's nonlinear system.

    Declares a physics constraint (mass flow balance, shaft power balance,
    and so on). The engine collects these into the residual vector it
    drives to zero::

        @error("W_error")
        def _W_error(self) -> torch.Tensor:
            return (self.W - self._upstream_W) / self.design.Wdes

    Divide by a design value. The solver compares errors from different
    equations against one tolerance, so a mass flow in kg/s and a power in
    watts have to arrive dimensionless and O(1), or the largest unit wins.

    Declaration order is the residual order (see `error_names`). Each
    error must be paired with a state registered by `reg_state` for the
    system to stay square.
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
    """What every part of the engine - compressor, duct, nozzle - has in common.

    A component is one station-to-station step of the gas path. It takes the
    `GasState` arriving at `stationin`, applies its physics, and returns the
    `GasState` leaving at `stationout`. Two passes exist: `forward_design()`
    sizes the hardware from a known operating point, and `forward()` runs
    that fixed hardware anywhere else.

    A component never solves for itself. It reports how wrong it currently
    is through its `@error` methods, and reads its unknowns out of
    `self.states`. The Engine owns the solver that drives those errors to
    zero. Subclasses that try to iterate internally break that contract.
    The exception is a self-contained inner solve for a *local* quantity
    (the turbine's PR, the nozzle's throat area), which is invisible to the
    outer system.

    Four stores keep the different kinds of number apart: `design` (fixed by
    sizing), `od` (fixed by configuration), `states` (owned by the solver),
    and trainable `nn.Parameter`s such as the adaptation scalars.
    """

    # error name -> the method computing it. Built per concrete subclass by
    # __init_subclass__, so a component's errors can be discovered without
    # instantiating it.
    _error_registry: Dict[str, str] = {}

    # Attributes a forward pass writes for its own later steps to read back
    # (self.W, self.PW, self._upstream_W). They hold tensors carrying an
    # autograd graph, so leaving them set after the pass would keep that
    # whole graph alive on the component for as long as the engine lives.
    # Naming them here lets `clear_forward_scratch()` drop them between
    # passes. Anything a caller needs afterwards goes through
    # `record_station_auto()` instead, never through these.
    _FORWARD_SCRATCH_ATTRS: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs):
        """Collect the @error methods of a component class as it is defined."""
        super().__init_subclass__(**kwargs)

        # Reversed MRO so a subclass redefining an inherited error overwrites
        # it, and so inherited errors keep their position ahead of new ones.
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

        # Weak, so the Engine -> Component -> Engine loop does not keep a
        # discarded engine (and its autograd graphs) alive forever.
        self._engine_ref: Callable[[], Optional["Engine"]] = lambda: None

        # design: fixed by sizing the engine. od: fixed by how it is configured.
        self.design = ParamStore(owner=self)
        self.od = ParamStore(owner=self)

        # The unknowns this component contributes to the global state vector.
        self.states = ParamStore(owner=self)
        self._state_order: list[str] = []

        # How wrong the physics currently is; filled by _set_errors().
        self.errors: Dict[str, torch.Tensor] = {}

        # Gas leaving by an outlet other than `stationout` (the fan's duct
        # exit). The engine drains this into `station_gas` after the pass and
        # clears it before the next, so components never manage it.
        self._outlet_states: Dict[int, Dict[str, torch.Tensor]] = {}


    @property
    def engine(self) -> Optional["Engine"]:
        """Parent Engine, held as a weak reference (None if the engine was deleted)."""
        return self._engine_ref()

    @property
    def _dtype(self) -> torch.dtype:
        """The engine's dtype, so a float32 engine has no float64 component in it.

        Falls back to float64 only before the component is added to an engine,
        which is where its own constructor allocates from.
        """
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
        inferred = self._infer_device()
        return inferred if inferred is not None else torch.device("cpu")

    # Allocate through these three rather than torch.tensor/zeros/ones, so a
    # component never pins a dtype or device the engine has since moved off.
    def _tensor(self, value: Any, shape: Optional[tuple] = None) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=self._dtype, device=self._device)
        return tensor.reshape(shape) if shape is not None else tensor

    def _zeros(self, *shape: int) -> torch.Tensor:
        return torch.zeros(shape, dtype=self._dtype, device=self._device)

    def _ones(self, *shape: int) -> torch.Tensor:
        return torch.ones(shape, dtype=self._dtype, device=self._device)

    def set_engine(self, engine: "Engine") -> None:
        """Set the weak back-reference to the parent Engine."""
        self._engine_ref = weakref.ref(engine)

    def clear_forward_scratch(self) -> None:
        """Release the tensors named in `_FORWARD_SCRATCH_ATTRS`.

        Called between gas-path walks, never during one. Mid-walk, a later
        helper is still expecting to read what an earlier one wrote.
        """
        attributes = self.__dict__
        for attr_name in self._FORWARD_SCRATCH_ATTRS:
            attributes.pop(attr_name, None)


    def reg_state(
        self,
        name: str,
        init: float = 1.0,
    ) -> torch.Tensor:
        """Claim one unknown in the global state vector.

        `init` is the solver's starting guess. States are normalised against
        their design value, so 1.0 means "at the design point" and is the
        right default for almost everything.

        Returns a buffer the engine overwrites on every residual evaluation.
        Read it in `forward()` as `self.states.<name>`.
        """
        if name not in self._state_order:
            self._state_order.append(name)
        return self.states.reg_scalar(name, init, allow_none=False, device=self._infer_device())


    def state_names(self) -> list[str]:
        return list(self._state_order)

    def error_names(self) -> list[str]:
        """This component's errors, in the order they are declared in the class.

        Order is by declaration, not alphabetical. Adding an `@error` appends
        a residual where it is written instead of renumbering the ones above
        it, which would silently repair the state/residual pairing of an
        engine someone had already tuned.
        """
        return list(self._error_registry.keys())

    def gas_ports(self) -> tuple[list[int], list[int]]:
        """Which stations this component draws from and feeds.

        The engine builds the gas path out of these at compile() time, so a
        component that lies here is caught before any solve. Override when
        the connectivity is not the default one-in/one-out. A splitter has
        two outlets, and something off the gas path entirely (`FuelControl`)
        returns two empty lists.
        """
        return [self.stationin], [self.stationout]

    def system_provides(self) -> list[str]:
        """Keys this component writes into the shared `system` dict.

        Declaring them lets compile() order writers before readers, for
        couplings that bypass the gas path and so are invisible to `gas_ports`.
        """
        return []

    def system_requires(self) -> list[str]:
        """Keys this component reads from the shared `system` dict."""
        return []

    def set_outlet(
        self,
        station: int,
        *,
        T: torch.Tensor,
        P: torch.Tensor,
        Y: torch.Tensor,
        W: torch.Tensor,
    ) -> None:
        """Publish gas leaving by an outlet other than `stationout`.

        A pass returns one `GasState`, which the engine routes to
        `stationout`. A component with a second outlet - the fan, splitting
        core from bypass - announces it here, for every extra station its
        `gas_ports()` declares.
        """
        self._outlet_states[int(station)] = {"T": T, "P": P, "Y": Y, "W": W}

    def _set_errors(self) -> None:
        """Evaluate this component's physics errors into `self.errors`.

        Call last in `forward()`. An error reads the intermediates the pass
        computed (`self.W`, `self.PW`), so evaluating early silently
        measures the previous operating point.
        """
        self.errors = {}
        for error_name, method_name in self._error_registry.items():
            method = getattr(self, method_name)
            try:
                value = method()
            except Exception as exc:
                # Name the component and the error: the engine stacks these
                # into one vector, so the bare exception says nothing about
                # which of a dozen equations failed.
                raise RuntimeError(
                    f"{self.name}: failed to compute error '{error_name}' "
                    f"via method '{method_name}': {exc}"
                ) from exc
            self.errors[error_name] = value


    def apply_design(
        self,
        strict: bool = True,
        allow_new: bool = False,
        **design_kwargs: Any,
    ) -> None:
        """Write design-point values loaded from JSON into the `design` store.

        In-place, so anything already holding the buffer keeps seeing it. An
        unknown key is an error by default rather than a silent no-op. A
        typo in a design file would otherwise size the engine off a default
        and only show up as a parity failure much later.
        """
        if not hasattr(self, "design"):
            raise AttributeError(f"{self.name}: component has no `design` store.")

        for key, value in design_kwargs.items():
            if self.design.has(key):
                target = self.design.get(key)
                scalar = self._to_scalar_tensor(value, device=target.device, dtype=target.dtype)
                with torch.no_grad():
                    target.copy_(scalar)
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
            tensor = value
        else:
            tensor = torch.tensor(value, dtype=dtype)
        return tensor.to(device=device).reshape(())

    def record_station_auto(self, gas, station: int, extras: Optional[Dict[str, torch.Tensor]] = None) -> None:
        """Expose this station's conditions as `engine.T3`, `engine.P5`, ...

        Call it with the gas the pass actually produced, so the probe carries
        that pass's autograd graph and a gradient can be taken through it.
        Components built outside an engine simply have nowhere to record to.
        """
        if self.engine is None:
            return
        record = getattr(self.engine, "record_station_live", None)
        if callable(record):
            record(station=int(station), gas=gas, extras=extras)


    def set_design_fixed(self, **kwargs: Any) -> "Component":
        for name, value in kwargs.items():
            self.design.set_fixed(name, value, device=self._infer_device())
        return self

    def set_od_fixed(self, **kwargs: Any) -> "Component":
        for name, value in kwargs.items():
            self.od.set_fixed(name, value, device=self._infer_device())
        return self

    def _infer_device(self) -> Optional[torch.device]:
        """Where this component already lives, for allocating before it joins an engine."""
        for parameter in self.parameters(recurse=False):
            return parameter.device
        for buffer in self.buffers(recurse=False):
            return buffer.device
        return None

    def PrintPerformance(self, condition, gas):
        """Print a station's conditions when the component is in debug mode.

        Formatted to line up with GSPy's own output, so the two can be diffed
        side by side when chasing a parity mismatch.
        """
        if not self.debug:
            return

        print(f"{self.name}")
        print(f"\t{condition}:")

        def _item(x):
            return x.item() if isinstance(x, torch.Tensor) else float(x)

        print(f"\t\tMass flow  : {_item(gas.W):.2f} kg/s")
        print(f"\t\tTemperature: {_item(gas.T):.1f} K")
        print(f"\t\tPressure   : {_item(gas.P):.0f} Pa")
        print(f"\t\tEnthalpy   : {_item(gas.enthalpy_mass):.1f} J/kg")
        print(f"\t\tEntropy    : {_item(gas.entropy_mass):.1f} J/kg-K")
        print(f"\t\tDensity    : {_item(gas.density_mass):.6f} kg/m3")
        print(f"\t\tCp         : {_item(gas.cp_mass):.2f} J/kg-K")