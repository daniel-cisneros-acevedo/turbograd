from __future__ import annotations

import torch

from .component import Component
from .corrections import flow_correction_factor


class Inlet(Component):
    """
    Inlet mass-flow and pressure-ratio model.

    The inlet converts corrected mass flow into actual mass flow using ambient
    thermodynamic conditions, while applying a fixed pressure ratio. It introduces
    a single solver state controlling corrected flow.

    Notes
    -----
    - Declares one solver state (corrected flow multiplier).
    - Does not contribute conservation error equations.
    - Thermodynamically, the inlet preserves temperature and applies pressure loss.
    """

    def __init__(
        self,
        name: str,
        stationin: int,
        stationout: int,
        Wdes: float | None = None,
        PRdes: float | None = None,
        debug: bool = False,
    ):
        super().__init__(name=name, stationin=stationin, stationout=stationout, debug=debug)

        dev = self._infer_device()

        # Prescribed design parameters (user-provided)
        self.design.reg_scalar("Wdes", Wdes, device=dev)
        self.design.reg_scalar("PRdes", PRdes, device=dev)

        # Derived design parameters (computed in forward_design)
        self.design.reg_scalar("Wcdes", None, device=dev)

        # Free state variables (solver unknowns)
        self.reg_state("wc", init=1.0)

    # -------------------------
    # Design-point configuration
    # -------------------------
    def set_design_point(self, *, Wdes, PRdes):
        """
        Set prescribed design values.

        Call forward_design() after to compute derived values (Wcdes).
        """
        with torch.no_grad():
            for k, v in dict(Wdes=Wdes, PRdes=PRdes).items():
                obj = getattr(self.design, k)
                obj.copy_(self._tensor(v))

    def _check_prescribed_ready(self):
        """Check that prescribed design parameters are set."""
        for k in ["Wdes", "PRdes"]:
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{k}' not set.")

    def _check_dp_ready(self):
        """Check that all design parameters (prescribed + derived) are ready for OD."""
        self._check_prescribed_ready()
        if torch.isnan(self.design.Wcdes).any():
            raise RuntimeError(
                f"{self.name}: derived design parameter 'Wcdes' not computed. "
                "Call forward_design() first."
            )

    # -------------------------
    # Design-point forward pass
    # -------------------------
    def forward_design(self, gas, system: dict[str, torch.Tensor] | None = None):
        """Design-point pass. Computes Wcdes from prescribed Wdes, PRdes."""
        system = system or {}

        self._check_prescribed_ready()

        # Log inlet station
        self.log_station_auto(gas, self.stationin)
        self.PrintPerformance("Inlet Condition (DP)", gas)

        # Inlet thermo at design point
        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)

        # Prescribed design values
        Wdes = self.design.Wdes.to(self._dtype)
        PRdes = self.design.PRdes.to(self._dtype)

        # Compute corrected mass flow from actual mass flow at design conditions
        correction = flow_correction_factor(T_in, P_in)
        Wcdes = Wdes * correction

        # Store computed design value
        with torch.no_grad():
            self.design.Wcdes.copy_(Wcdes.reshape(()))

        # Store current values (matching forward() pattern)
        self.wc = Wcdes
        self.W = Wdes
        self.PR = PRdes

        # Apply thermodynamics (inlet is approximately isentropic)
        P_out = P_in * PRdes
        T_out = T_in

        # Update gas state
        Y_in = gas.Y
        TPY_out = torch.cat([T_out.reshape(1, 1), P_out.reshape(1, 1), Y_in], dim=1)
        gas.set_states(TPY_out)
        gas.mass_flow = Wdes.reshape(1, 1)

        self.PrintPerformance("Outlet Condition (DP)", gas)

        # Live (differentiable) recording
        self.record_station_auto(gas, station=self.stationout)

        return gas

    # -------------------------
    # Off-design
    # -------------------------
    def forward(self, gas, system: dict[str, torch.Tensor] | None = None):
        """Off-design pass."""
        self._check_dp_ready()
        system = system or {}

        # Autolog inlet
        self.log_station_auto(gas, self.stationin)

        # Debug print
        self.PrintPerformance("Inlet Condition", gas)

        # Inlet thermo
        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)

        # Solver state
        state_wc = self.states.wc
        # Design refs
        wcdes = self.design.Wcdes.to(self._dtype)
        PRdes = self.design.PRdes.to(self._dtype)

        # Corrected flow from state; clamp to avoid nonphysical low/negative
        self.wc = state_wc * wcdes
        min_wc = 0.001 * wcdes
        self.wc = torch.where(self.wc < min_wc, min_wc, self.wc)

        # Mass flow
        correction = flow_correction_factor(T_in, P_in)
        self.W = self.wc / correction

        # Pressure ratio fixed
        self.PR = PRdes
        P_out = P_in * self.PR
        T_out = T_in

        # Update gas state
        Y_in = gas.Y
        TPY_out = torch.cat([T_out.reshape(1, 1), P_out.reshape(1, 1), Y_in], dim=1).requires_grad_(True)
        gas.set_states(TPY_out)
        gas.mass_flow = self.W.reshape(1, 1)

        # Debug print
        self.PrintPerformance("Outlet Condition", gas)

        # Inlet contributes no errors (by design)
        self._set_errors()

        # Live (differentiable) recording
        self.record_station_auto(gas, station=self.stationout)

        return gas
