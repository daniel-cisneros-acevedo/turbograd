from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


def clear_live(self) -> None:
    """Drop the previous pass's probes.

    Called at the start of every gas-path walk, so a probe read afterwards
    can only come from the pass just finished - never a stale station left
    over from a component that did not run this time.
    """
    self._live_stations.clear()
    self._live_system.clear()


def record_system_live(self, key: str, value: torch.Tensor) -> None:
    """Record an engine-level quantity (thrust, N1, ...) as a probe."""
    self._live_system[key] = value.reshape(-1)


def get_system(self, key: str) -> torch.Tensor:
    """Read back an engine-level probe by name."""
    if key not in self._live_system:
        raise KeyError(
            f"System key '{key}' not recorded. "
            f"Available: {sorted(self._live_system.keys())}"
        )
    return self._live_system[key]


def _as_probe(tensor: torch.Tensor) -> torch.Tensor:
    """Flatten to one value per operating point, and make it differentiable.

    A station upstream of every trainable parameter (T2 while calibrating the
    compressor, say) carries no graph at all. `torch.autograd.grad` raises on
    such a tensor even with `allow_unused=True`, so this makes it a leaf that
    requires grad instead. The derivative then comes back as None, read as
    zero, which is the right answer rather than an error.
    """
    tensor = tensor.reshape(-1)
    if not tensor.requires_grad and tensor.grad_fn is None:
        tensor = tensor.detach().requires_grad_(True)
    return tensor


def record_station_live(
    self,
    *,
    station: int,
    gas,
    extras: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Record a station's thermodynamic state for later, differentiable, readback.

    Components call this as they run, every Newton residual evaluation
    included, so it has to be cheap. It stores `gas` itself rather than
    reading anything off it. `T`/`P`/`W` are plain fields, free either way,
    but `h`/`s`/`rho` are `GasState.cached_property`s over the NASA-7 mixture
    sums - evaluating them here would pay that cost on every solver
    iteration for a value nobody but a probe reader ever looks at.
    `get_station()`/`_probe_getattr()` derive them lazily, from this same
    `gas`, so a probe still carries the graph of the component that produced
    it rather than one re-derived later from a different state.

    `extras` carries quantities that belong to a station but not to its
    `GasState` - the nozzle's throat area, a component's map outputs.
    """
    station_record = self._live_stations.setdefault(int(station), {})
    station_record["_gas"] = gas
    if extras:
        for name, value in extras.items():
            station_record[name] = value.reshape(-1)


#: `GasState` accessor for each derivable station quantity `get_station()`
#: and `_probe_getattr()` expose. `T`/`P`/`W` are plain fields; `h`/`s`/`rho`
#: are `cached_property`s that trigger the NASA-7 mixture sums on first read,
#: which is the cost `record_station_live` defers to here.
_STATION_GAS_QUANTITIES = {
    "T": lambda gas: gas.T,
    "P": lambda gas: gas.P,
    "W": lambda gas: gas.W,
    "h": lambda gas: gas.enthalpy_mass,
    "s": lambda gas: gas.entropy_mass,
    "rho": lambda gas: gas.density_mass,
}


def _station_quantity(station_record: Dict[str, object], quantity: str) -> torch.Tensor:
    """Derive one `GasState`-backed probe, memoized into the station record.

    Memoizing is not about the arithmetic - `GasState` already caches the
    mixture sums. It is about tensor identity. `_as_probe` mints a fresh leaf
    for a station that carries no graph, so deriving on every read would hand
    out a different tensor each time and `torch.autograd.grad(loss, engine.T2)`
    would differentiate against a leaf that never entered `loss`. One probe
    object per station per pass, cleared with the rest by `clear_live()`.
    """
    if quantity not in station_record:
        station_record[quantity] = _as_probe(
            _STATION_GAS_QUANTITIES[quantity](station_record["_gas"])
        )
    return station_record[quantity]


def get_station(self, station: int) -> Dict[str, torch.Tensor]:
    """Every recorded probe at one station, as {'T', 'P', 'W', 'h', 's', 'rho'}."""
    station = int(station)
    if station not in self._live_stations:
        raise KeyError(
            f"Station {station} not recorded. "
            f"Available stations: {sorted(self._live_stations.keys())}"
        )
    station_record = self._live_stations[station]

    # Gas quantities first, then extras - the order the eager recording
    # produced, which is the column order `to_dataframe()` still emits.
    result = {
        quantity: _station_quantity(station_record, quantity)
        for quantity in _STATION_GAS_QUANTITIES
    }
    for key, value in station_record.items():
        if key != "_gas" and key not in _STATION_GAS_QUANTITIES:
            result[key] = value
    return result


# Probe prefixes `engine.<X><station>` understands: engine.T3, engine.P5, engine.W2.
_STATION_QUANTITIES = frozenset({"T", "P", "W", "h", "s", "N"})


def _probe_getattr(self, name: str):
    """Resolve `engine.T3`, `engine.FG`, `engine.N1` against the last pass.

    Engine-level names win over station names, so a system quantity is never
    shadowed by a station that happens to spell the same way. Anything this
    does not recognise falls through to normal `nn.Module` attribute lookup,
    which is what finds components, parameters and buffers.
    """
    # Read __dict__ directly: this runs inside __getattr__, so touching
    # self._live_system by attribute would recurse.
    if "_live_system" in self.__dict__:
        live_system = self.__dict__["_live_system"]
        if name in live_system:
            return live_system[name]

    quantity, station_text = name[:1], name[1:]
    if quantity in _STATION_QUANTITIES and station_text.isdigit():
        station = int(station_text)
        if station not in self._live_stations:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}' "
                f"(Station {station} was not recorded during the last run)."
            )
        station_record = self._live_stations[station]
        if quantity in _STATION_GAS_QUANTITIES:
            return _station_quantity(station_record, quantity)
        if quantity not in station_record:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}' "
                f"(Quantity '{quantity}' not found in station {station} record)."
            )
        return station_record[quantity]

    return nn.Module.__getattr__(self, name)
