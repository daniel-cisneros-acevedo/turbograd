from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, Any

import torch


def _as_tensor(val: Any, device: torch.device) -> torch.Tensor:
    """
    Utility to store values consistently as 1D tensors on the correct device.
    """
    if isinstance(val, torch.Tensor):
        t = val.detach()
    else:
        t = torch.tensor(val)

    t = t.to(device=device, dtype=torch.float64).reshape(-1)
    return t.clone()


@dataclass
class EngineRunContext:
    """
    Per-evaluation / per-operating-point logging container.

    Categories:
        - inputs : ambient, Mach, control inputs, etc.
        - system : spool speeds, thrust, shaft powers, etc.
        - thermo : station-wise thermodynamic states (T2, P2, W2, ...)
        - errors : conservation error values / constraint violations.
        - params : adaptation/degradation parameters (adapt_eta, adapt_pr, etc.)

    Identifiers:
        - simulation_id : which sample/operating-point this belongs to (optional)
        - newton_iter : which Newton iteration within the solve (optional, 0-indexed)
    """

    device: torch.device

    simulation_id: int | None = None
    newton_iter: int | None = None

    inputs: Dict[str, torch.Tensor] = field(default_factory=dict)
    states: Dict[str, torch.Tensor] = field(default_factory=dict)
    system: Dict[str, torch.Tensor] = field(default_factory=dict)
    thermo: Dict[str, torch.Tensor] = field(default_factory=dict)
    errors: Dict[str, torch.Tensor] = field(default_factory=dict)
    params: Dict[str, torch.Tensor] = field(default_factory=dict)

    # ------------- add helpers -------------

    def add_input(self, name: str, value: Any) -> None:
        self.inputs[name] = _as_tensor(value, self.device)

    def add_system(self, name: str, value: Any) -> None:
        self.system[name] = _as_tensor(value, self.device)

    def add_error(self, name: str, value: Any) -> None:
        self.errors[name] = _as_tensor(value, self.device)

    def add_state(self, name: str, value: Any) -> None:
        self.states[name] = _as_tensor(value, self.device)

    def add_param(self, name: str, value: Any) -> None:
        self.params[name] = _as_tensor(value, self.device)

    # ------------- station logging -------------

    def log_station(
        self,
        station: int,
        gas,
        extras: Dict[str, Any] | None = None,
    ) -> None:
        """
        Log thermo state at a given station using GSP-style keys
        (T{n}, P{n}, W{n}, h{n}, s{n}, rho{n}) into `self.thermo`.

        `extras` can be used to add things like Nc3, beta3, etc.,
        which will be stored as <name>{station}.
        """
        station = int(station)

        # --- store thermo quantities ---
        self.thermo[f"T{station}"] = gas.T.reshape(-1).detach().clone()
        self.thermo[f"P{station}"] = gas.P.reshape(-1).detach().clone()
        self.thermo[f"W{station}"] = gas.mass_flow.reshape(-1).detach().clone()
        self.thermo[f"h{station}"] = gas.enthalpy_mass.reshape(-1).detach().clone()
        self.thermo[f"s{station}"] = gas.entropy_mass.reshape(-1).detach().clone()
        self.thermo[f"rho{station}"] = gas.density_mass.reshape(-1).detach().clone()

        if extras:
            for name, val in extras.items():
                self.thermo[f"{name}{station}"] = _as_tensor(val, self.device)


    # ------------- conversion to flat row with 2-level columns -------------
    def to_row_multiindex(self) -> Dict[Tuple[str, str], float]:
        """
        Convert context into a flat dict suitable for building a pandas
        DataFrame with 2-level columns (category, key).

        Example column tuples:
            ("meta", "simulation_id")
            ("meta", "newton_iter")
            ("input", "Tamb")
            ("system", "FG")
            ("thermo", "T3")
            ("errors", "W_error_comp")

        Values are converted to float (first element of each tensor).
        """
        row: Dict[Tuple[str, str], float] = {}

        if self.simulation_id is not None:
            row[("meta", "simulation_id")] = float(self.simulation_id)
        if self.newton_iter is not None:
            row[("meta", "newton_iter")] = float(self.newton_iter)

        for name, t in self.inputs.items():
            row[("input", name)] = float(t[0].cpu().numpy())

        for name, t in self.system.items():
            row[("system", name)] = float(t[0].cpu().numpy())

        for name, t in self.states.items():
            row[("states", name)] = float(t[0].cpu().numpy())

        for name, t in self.errors.items():
            row[("errors", name)] = float(t[0].cpu().numpy())
        
        for name, t in self.thermo.items():
            row[("thermo", name)] = float(t[0].cpu().numpy())

        for name, t in self.params.items():
            row[("params", name)] = float(t[0].cpu().numpy())

        return row


    def to_dataframe(self):
        """
        Return a 1-row pandas DataFrame representation of this run context.

        The DataFrame uses a 2-level MultiIndex for columns:
            (group, name)

        where group ∈ {"meta", "input", "system", "states", "errors", "thermo", "params"}.

        This is convenient for dataset construction across many operating points:
            df = pd.concat([ctx.to_dataframe() for ctx in contexts], ignore_index=True)

        Returns
        -------
        pandas.DataFrame
            Single-row DataFrame with MultiIndex columns and float values.

        Raises
        ------
        ImportError
            If pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError(
                "pandas is required for to_dataframe(). "
                'Install pandas extra: uv sync --extra pandas  (or: pip install -e ".[pandas]")'
            ) from e

        row_dict = self.to_row_multiindex()

        cols = pd.MultiIndex.from_tuples(
            row_dict.keys(),
            names=["group", "name"],
        )

        return pd.DataFrame([list(row_dict.values())], columns=cols)
