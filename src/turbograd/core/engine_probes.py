from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


def clear_live(self) -> None:
    """Reset differentiable probe storage before each evaluation."""
    self._live_stations.clear()
    self._live_system.clear()


def record_system_live(self, key: str, value: torch.Tensor) -> None:
    """Record a differentiable system-level variable during chain execution."""
    self._live_system[key] = value.reshape(())


def get_system(self, key: str) -> torch.Tensor:
    """Retrieve a recorded differentiable system-level variable by key."""
    if key not in self._live_system:
        raise KeyError(f"System key '{key}' not recorded. Available: {sorted(self._live_system.keys())}")
    return self._live_system[key]


def record_station_live(
    self,
    *,
    station: int,
    gas,
    extras: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Record station thermo quantities (T, P, W, h, s, rho) with gradients."""
    sid = int(station)
    d = self._live_stations.setdefault(sid, {})

    d["T"] = gas.T.reshape(())
    d["P"] = gas.P.reshape(())
    d["W"] = gas.mass_flow.reshape(())
    d["h"] = gas.enthalpy_mass.reshape(())
    d["s"] = gas.entropy_mass.reshape(())
    d["rho"] = gas.density_mass.reshape(())

    if extras:
        for k, v in extras.items():
            d[k] = v.reshape(())


def get_station(self, station: int) -> Dict[str, torch.Tensor]:
    """Return recorded differentiable values for a station index."""
    sid = int(station)
    if sid not in self._live_stations:
        raise KeyError(
            f"Station {sid} not recorded. Available stations: {sorted(self._live_stations.keys())}"
        )
    return self._live_stations[sid]


def _probe_getattr(self, name: str):
    """Attribute-style access to live probes, e.g. engine.T3 or engine.N."""
    if "_live_system" in self.__dict__:
        dsys = self.__dict__["_live_system"]
        if name in dsys:
            return dsys[name]

    if len(name) >= 2:
        prefix = name[0]
        if prefix in {"T", "P", "W", "h", "s", "N"}:
            try:
                sid = int(name[1:])
            except ValueError:
                sid = None

            if sid is not None:
                if sid not in self._live_stations:
                    raise AttributeError(
                        f"'{type(self).__name__}' object has no attribute '{name}' "
                        f"(Station {sid} was not recorded during the last run)."
                    )
                d = self._live_stations[sid]
                key_map = {"T": "T", "P": "P", "W": "W", "h": "h", "s": "s", "N": "N"}
                key = key_map[prefix]
                if key in d:
                    return d[key]
                raise AttributeError(
                    f"'{type(self).__name__}' object has no attribute '{name}' "
                    f"(Quantity '{key}' not found in station {sid} record)."
                )

    return nn.Module.__getattr__(self, name)
