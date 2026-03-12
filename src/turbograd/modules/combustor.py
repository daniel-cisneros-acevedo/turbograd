from __future__ import annotations

from typing import Optional

import torch

from .component import Component
from ..thermodynamics.gas import (
    solve_T_at_P_reactorch,
    Air_composition,
    T_standard_ref,
    P_standard_ref,
)


class Combustor(Component):
    """LHV energy-balance combustor with virtual-fuel chemistry.

    Reads fuel flow from system["Wf"]. No solver states or conservation errors.
    """

    def __init__(
        self,
        name: str,
        stationin: int,
        stationout: int,
        Wfdes: float | None = None,
        PRdes: float | None = None,
        Etades: float | None = None,
        LHVdes: float | None = None,
        HCratiodes: float | None = None,
        OCratiodes: float | None = None,
        A: float | None = None,
        debug: bool = False,
    ) -> None:
        super().__init__(name=name, stationin=stationin, stationout=stationout, debug=debug)

        dev = self._infer_device()

        # Design parameters
        self.design.reg_scalar("Wfdes", Wfdes, device=dev)
        self.design.reg_scalar("PRdes", PRdes, device=dev)
        self.design.reg_scalar("Etades", Etades, device=dev)
        self.design.reg_scalar("LHVdes", LHVdes, device=dev)
        self.design.reg_scalar("HCratiodes", HCratiodes, device=dev)
        self.design.reg_scalar("OCratiodes", OCratiodes, device=dev)

        # Geometry parameters
        self.A = A

        # Constant values
        self.constant_values()

    # -------------------------
    # Design-point configuration
    # -------------------------
    def set_design_point(self, *, Wfdes, PRdes, Etades, LHVdes, HCratiodes, OCratiodes) -> None:
        """Set prescribed design values. Call forward_design() after."""
        with torch.no_grad():
            for k, v in dict(
                Wfdes=Wfdes,
                PRdes=PRdes,
                Etades=Etades,
                LHVdes=LHVdes,
                HCratiodes=HCratiodes,
                OCratiodes=OCratiodes,
            ).items():
                obj = getattr(self.design, k)
                obj.copy_(self._tensor(v))

    def _check_prescribed_ready(self) -> None:
        """Check that prescribed design parameters are set."""
        required = ["Wfdes", "PRdes", "Etades", "LHVdes", "HCratiodes", "OCratiodes"]
        for k in required:
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{k}' not set.")

    def _check_dp_ready(self) -> None:
        """Check that all design parameters (prescribed + derived) are ready for OD."""
        # Combustor has no derived parameters, so just check prescribed
        self._check_prescribed_ready()

    # ------------------------------------------------------------------ #
    # Combustion core calculation (shared between DP and OD)              #
    # ------------------------------------------------------------------ #
    def _combustion(self, gas, w_air: torch.Tensor, wf: torch.Tensor):
        """Core combustion via LHV energy balance. Returns updated gas."""
        pin = gas.P.to(self._dtype)
        h_air_initial = gas.enthalpy_mass.to(self._dtype)

        # Store for potential external access
        self.h_air_initial = h_air_initial

        # Build product Y at reference state (T_ref, P_ref)
        y_prod = self._product_massfractions(gas, w_air, wf)

        t_ref = self._tensor(T_standard_ref, (1, 1))
        p_ref = self._tensor(P_standard_ref, (1, 1))
        tpy_ref = torch.cat([t_ref, p_ref, y_prod], dim=1).requires_grad_(True)
        gas.set_states(tpy_ref)

        # Reference enthalpy of products at (T_ref, P_ref, Y_prod)
        self.h_prod_ref = gas.enthalpy_mass.to(self._dtype)

        # LHV energy balance
        w_out = w_air + wf
        eps = self._tensor(1e-12)
        denom = torch.where(w_out.abs() < eps, eps, w_out)

        # Design refs
        lhv_des = self.design.LHVdes.to(self._dtype)
        eta_des = self.design.Etades.to(self._dtype)
        pr_des = self.design.PRdes.to(self._dtype)

        # Net "fuel heat" term [J/s]
        fuel_power = wf * lhv_des * 1000.0 * eta_des

        # Air enthalpy shift relative to reference [J/s]
        air_enthalpy_shift = w_air * (h_air_initial - self.h_air_ref)

        # Mixture-average outlet enthalpy [J/kg]
        h_prod_final = (fuel_power + air_enthalpy_shift) / denom + self.h_prod_ref

        # Solve exit temperature at Pin (pressure loss applied after)
        gas = solve_T_at_P_reactorch(
            sol=gas,
            P2=pin,
            target=self._tensor(h_prod_final),
            T_init=gas.T,
            mode="enthalpy",
            n_iter=10,
            tol=1e-8,
            debug=False,
        )

        # Equilibrium placeholder (kept as-is)
        gas = self.equilibrate_placeholder(gas)

        # Pressure loss model
        if self.A is None:
            pr_fund = self._tensor(1.0)
        else:
            pr_fund = self.fundamental_pressure_loss_rayleigh(self.A)

        p_out = pin * pr_fund * pr_des

        tpy = torch.cat([gas.T, p_out, gas.Y], dim=1).requires_grad_(True)
        gas.set_states(tpy)

        # Update mass flow
        gas.mass_flow = gas.mass_flow + wf.reshape(1, 1)

        # Store current values
        self.Wf = wf
        self.PR = pr_des * pr_fund
        self.W = w_out

        return gas

    # ------------------------------------------------------------------ #
    # Design-point forward pass                                           #
    # ------------------------------------------------------------------ #
    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Design-point pass using prescribed Wfdes."""
        self._check_prescribed_ready()
        system = system or {}

        # Log inlet station
        self.log_station_auto(gas, self.stationin)
        self.PrintPerformance("Inlet Condition (DP)", gas)

        # Get air mass flow from upstream
        w_air = gas.mass_flow.to(self._dtype)

        # Use design fuel flow (prescribed)
        wf = self.design.Wfdes.to(self._dtype)
        wf = torch.clamp(wf, min=0.0)

        # Run combustion calculation
        gas = self._combustion(gas, w_air, wf)

        self.PrintPerformance("Outlet Condition (DP)", gas)

        # Record station for live probes
        self.record_station_auto(gas, station=self.stationout)

        return gas

    # ------------------------------------------------------------------ #
    # Off-design forward pass                                             #
    # ------------------------------------------------------------------ #
    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Off-design pass using system["Wf"] from the operating point."""
        self._check_dp_ready()
        system = system or {}

        if "Wf" not in system:
            raise RuntimeError(
                f"{self.name}: missing required input system['Wf']. "
                "Engine should populate this from the operating point."
            )

        # Log inlet station
        self.log_station_auto(gas, self.stationin)
        self.PrintPerformance("Inlet Condition", gas)

        # Get air mass flow from upstream
        w_air = gas.mass_flow.to(self._dtype)

        # Use fuel flow from operating point (not design)
        wf = torch.clamp(system["Wf"].to(self._dtype), min=0.0)

        # Run combustion calculation
        gas = self._combustion(gas, w_air, wf)

        self.PrintPerformance("Outlet Condition", gas)

        # Combustor contributes no errors (by design)
        self._set_errors()

        # Live (differentiable) recording
        self.record_station_auto(gas, station=self.stationout)

        return gas

    # ------------------------------------------------------------------ #
    # Constants & Rayleigh placeholder                                    #
    # ------------------------------------------------------------------ #
    def constant_values(self) -> None:
        """Set constant reference values (h_air_ref from thermo model)."""
        self._h_air_ref_value = -4295.323233

    @property
    def h_air_ref(self) -> torch.Tensor:
        return self._tensor(self._h_air_ref_value)

    def fundamental_pressure_loss_rayleigh(self, _A: torch.Tensor) -> torch.Tensor:
        # TODO: Implement Rayleigh / fundamental pressure loss model
        return self._tensor(1.0)

    def equilibrate_placeholder(self, gas):
        return gas

    def _product_massfractions(self, gas, w_air: torch.Tensor, wf: torch.Tensor) -> torch.Tensor:
        """Virtual-fuel product mass fractions aligned with gas species ordering."""
        w_air = w_air.reshape(1, 1).to(self._dtype)
        wf = wf.reshape(1, 1).to(self._dtype)

        # Chemistry constants
        c_atom_weight = 12.011
        o_atom_weight = 15.999
        h_atom_weight = 1.008

        o2_molar_mass = 31.998
        co2_molar_mass = 44.009
        h2o_molar_mass = 18.015

        hcratio = self.design.HCratiodes.to(self._dtype)
        ocratio = self.design.OCratiodes.to(self._dtype)

        chy_oz_mole_mass = (
            c_atom_weight
            + h_atom_weight * hcratio
            + o_atom_weight * ocratio
        )

        # Air mass fractions
        air_mass = {name: mf for (name, mf, _, _) in Air_composition}
        y_o2_air = self._tensor(air_mass["O2"])
        y_co2_air = self._tensor(air_mass["CO2"])
        y_ar_air = self._tensor(air_mass["Ar"])
        y_n2_air = self._tensor(air_mass["N2"])

        # Product masses [kg/s]
        o2_exit_mass = (
            w_air * y_o2_air
            + wf / chy_oz_mole_mass * (ocratio / 2.0 - 1.0 - hcratio / 4.0) * o2_molar_mass
        )
        co2_exit_mass = co2_molar_mass * wf / chy_oz_mole_mass + w_air * y_co2_air
        h2o_exit_mass = h2o_molar_mass * wf / chy_oz_mole_mass * hcratio / 2.0
        ar_exit_mass = w_air * y_ar_air
        n2_exit_mass = w_air * y_n2_air

        m_tot = o2_exit_mass + co2_exit_mass + h2o_exit_mass + ar_exit_mass + n2_exit_mass

        # Mass fractions
        y_o2 = o2_exit_mass / m_tot
        y_co2 = co2_exit_mass / m_tot
        y_h2o = h2o_exit_mass / m_tot
        y_ar = ar_exit_mass / m_tot
        y_n2 = n2_exit_mass / m_tot

        # Build Y tensor aligned to gas.Y
        nsp = gas.n_species
        y_prod = self._zeros(1, nsp)

        idx_o2 = gas.gas.species_index("O2")
        idx_co2 = gas.gas.species_index("CO2")
        idx_h2o = gas.gas.species_index("H2O")
        idx_ar = gas.gas.species_index("Ar")
        idx_n2 = gas.gas.species_index("N2")

        y_prod[0, idx_o2] = y_o2
        y_prod[0, idx_co2] = y_co2
        y_prod[0, idx_h2o] = y_h2o
        y_prod[0, idx_ar] = y_ar
        y_prod[0, idx_n2] = y_n2

        return y_prod
