from __future__ import annotations

from typing import Optional

import torch

from .component import Component
from ..thermodynamics.gas import (
    solve_T_at_P,
    T_standard_ref,
)
from ..thermodynamics import properties as _props


class Combustor(Component):
    """Adds heat to the gas stream. It is the only component that adds energy rather than transferring it.

    It adds no unknown to the system. Fuel flow is an input, taken from
    `system["Wf"]` (set by the operating point or by `FuelControl`), not
    something the combustor computes.

    Fuel is modeled as a heating value plus C/H and C/O ratios, with
    complete combustion assumed. This is sufficient for performance
    modeling, not for emissions.
    """

    # self.A is fixed geometry, not scratch, so it is not listed here.
    _FORWARD_SCRATCH_ATTRS = ("h_air_initial", "h_prod_ref", "Wf", "PR", "W")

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

        device = self._infer_device()

        # Design parameters
        self.design.reg_scalar("Wfdes", Wfdes, device=device)
        self.design.reg_scalar("PRdes", PRdes, device=device)
        self.design.reg_scalar("Etades", Etades, device=device)
        self.design.reg_scalar("LHVdes", LHVdes, device=device)
        self.design.reg_scalar("HCratiodes", HCratiodes, device=device)
        self.design.reg_scalar("OCratiodes", OCratiodes, device=device)

        # Geometry parameters
        self.A = A

    def system_requires(self) -> list[str]:
        """Fuel flow, which the combustor reads but never produces."""
        return ["Wf"]

    def set_design_point(self, *, Wfdes, PRdes, Etades, LHVdes, HCratiodes, OCratiodes) -> None:
        """Choose the combustor's design point and fuel properties."""
        with torch.no_grad():
            for name, value in dict(
                Wfdes=Wfdes,
                PRdes=PRdes,
                Etades=Etades,
                LHVdes=LHVdes,
                HCratiodes=HCratiodes,
                OCratiodes=OCratiodes,
            ).items():
                getattr(self.design, name).copy_(self._tensor(value))

    def _check_prescribed_ready(self) -> None:
        required = ["Wfdes", "PRdes", "Etades", "LHVdes", "HCratiodes", "OCratiodes"]
        for name in required:
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{name}' not set.")

    def _check_design_ready(self) -> None:
        # Nothing is derived here - the combustor is not sized, only described.
        self._check_prescribed_ready()

    def _combustion(self, gas, W_air: torch.Tensor, Wf: torch.Tensor):
        """Burn Wf of fuel in W_air of air. Returns the resulting gas state.

        Energy is balanced via a common reference temperature rather than
        formation enthalpies. Air enthalpy above reference, plus the fuel's
        heat release, gives the products' enthalpy, which sets the exit
        temperature.

        The fuel is described only by its heating value (LHV), not full
        thermodynamic data. That is why it is treated as a virtual species
        rather than a real one.
        """
        P_in = gas.P.to(self._dtype)
        h_air_initial = gas.enthalpy_mass.to(self._dtype)

        self.h_air_initial = h_air_initial

        Y_products = self._product_massfractions(gas, W_air, Wf)

        n_points = Y_products.shape[0]
        T_ref = self._tensor(T_standard_ref).expand(n_points, 1)

        # Enthalpy is pressure-independent for an ideal gas, so the products'
        # reference enthalpy needs a temperature only - no pressure argument.
        self.h_prod_ref = _props.enthalpy_mass(T_ref, Y_products, gas.species).to(self._dtype)

        # Fuel adds its own mass to the flow: what leaves is air plus fuel.
        W_out = W_air + Wf
        eps = self._tensor(1e-12)
        # A batch can contain a point with no flow at all (a component not yet
        # sized, a diverged iterate). Guarding the divide keeps that one point
        # from turning the whole batch's enthalpy into NaN.
        denom = torch.where(W_out.abs() < eps, eps, W_out)

        LHVdes = self.design.LHVdes.to(self._dtype)
        Etades = self.design.Etades.to(self._dtype)
        PRdes = self.design.PRdes.to(self._dtype)

        # LHV is quoted in kJ/kg, so 1000 converts it to J/kg. Etades is
        # combustion efficiency: the fraction of the fuel that actually burns.
        fuel_power = Wf * LHVdes * 1000.0 * Etades

        # What the incoming air already carries above the reference state.
        air_enthalpy_shift = W_air * (h_air_initial - self.h_air_ref)

        # Both energy streams, shared over the combined outgoing mass.
        h_prod_final = (fuel_power + air_enthalpy_shift) / denom + self.h_prod_ref

        # Start the search at T_ref rather than the inlet temperature: the
        # products' enthalpy curve is referenced there, so it is the point
        # where the initial residual is best behaved.
        T_exit = solve_T_at_P(
            T_init=T_ref,
            P=P_in,
            Y=Y_products,
            species=gas.species,
            target=h_prod_final,
            mode="enthalpy",
            n_iter=10,
        )

        outlet_gas = gas.replace(T=T_exit, P=P_in.reshape(-1, 1), Y=Y_products)
        outlet_gas = self.equilibrate_placeholder(outlet_gas)

        # Two separate pressure losses. PRdes is the combustor's own drag,
        # measured. PR_rayleigh is the loss from heating a moving gas, which
        # depends on flow area and so only applies when A is known.
        if self.A is None:
            PR_rayleigh = self._tensor(1.0)
        else:
            PR_rayleigh = self.fundamental_pressure_loss_rayleigh(self.A)

        P_out = P_in * PR_rayleigh * PRdes

        outlet_gas = outlet_gas.replace(
            P=P_out.reshape(-1, 1),
            W=gas.W.reshape(-1, 1) + Wf.reshape(-1, 1),
        )

        self.Wf = Wf
        self.PR = PRdes * PR_rayleigh
        self.W = W_out

        return outlet_gas

    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Burn the design fuel flow. The combustor has nothing to size."""
        self._check_prescribed_ready()
        system = system or {}

        self.PrintPerformance("Inlet Condition (DP)", gas)

        W_air = gas.W.to(self._dtype)

        # Negative fuel is not a physical state the solver should be able to
        # reach, and it would make the energy balance run backwards.
        Wf = self.design.Wfdes.to(self._dtype)
        Wf = torch.clamp(Wf, min=0.0)

        outlet_gas = self._combustion(gas, W_air, Wf)

        self.PrintPerformance("Outlet Condition (DP)", outlet_gas)
        self.record_station_auto(outlet_gas, station=self.stationout)

        return outlet_gas

    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Burn the fuel flow given by the operating point.

        Differs from the design pass only in where Wf comes from. It is
        read from `system["Wf"]`, set either directly or by `FuelControl`
        targeting a shaft speed.
        """
        self._check_design_ready()
        system = system or {}

        if "Wf" not in system:
            raise RuntimeError(
                f"{self.name}: missing required input system['Wf']. "
                "Engine should populate this from the operating point."
            )

        self.PrintPerformance("Inlet Condition", gas)

        W_air = gas.W.to(self._dtype)
        Wf = torch.clamp(system["Wf"].to(self._dtype), min=0.0)

        outlet_gas = self._combustion(gas, W_air, Wf)

        self.PrintPerformance("Outlet Condition", outlet_gas)

        # No errors declared, but the engine expects the dict populated.
        self._set_errors()

        self.record_station_auto(outlet_gas, station=self.stationout)

        return outlet_gas

    @property
    def h_air_ref(self) -> torch.Tensor:
        """Enthalpy of ambient air at the reference temperature.

        The datum the energy balance measures both sides against. Recomputed
        per call rather than cached, since it depends on the engine's
        ambient composition, which can change between runs.
        """
        species = self.engine.species
        Y_air = self.engine.Yamb.to(self._dtype)
        T_ref = self._tensor(T_standard_ref).reshape(1, 1)
        return _props.enthalpy_mass(T_ref, Y_air, species)

    def fundamental_pressure_loss_rayleigh(self, _A: torch.Tensor) -> torch.Tensor:
        """Pressure loss from heat addition to a moving gas (Rayleigh flow).

        Not modeled. Returns 1.0, so only the measured `PRdes` loss applies.
        This effect is small relative to the combustor's measured drag.
        """
        return self._tensor(1.0)

    def equilibrate_placeholder(self, gas):
        """Placeholder for chemical equilibrium. Currently a pass-through (complete combustion).

        CO2/H2O dissociation at turbine-entry temperature is not modeled.
        It would lower the exit temperature slightly.
        """
        return gas

    def _product_massfractions(self, gas, W_air: torch.Tensor, Wf: torch.Tensor) -> torch.Tensor:
        """Exhaust composition (mass fractions) after complete combustion of a virtual fuel CH_y O_z.

        Every carbon atom becomes CO2, and every two hydrogens become H2O.
        The oxygen for both is drawn from the incoming air. N2 and Ar pass
        through unchanged. This is a mass balance, not a chemistry solve.
        """
        W_air = W_air.reshape(-1, 1).to(self._dtype)
        Wf = Wf.reshape(-1, 1).to(self._dtype)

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

        # Species are looked up by name, not by a fixed index: the mechanism
        # YAML decides the ordering, and it differs between mechanisms.
        species = gas.species
        idx_o2 = species.species_index("O2")
        idx_co2 = species.species_index("CO2")
        idx_h2o = species.species_index("H2O")
        idx_ar = species.species_index("Ar")
        idx_n2 = species.species_index("N2")

        Y_in = gas.Y.to(self._dtype)
        o2_in_mass = W_air * Y_in[:, idx_o2:idx_o2+1]
        co2_in_mass = W_air * Y_in[:, idx_co2:idx_co2+1]
        h2o_in_mass = W_air * Y_in[:, idx_h2o:idx_h2o+1]
        ar_in_mass = W_air * Y_in[:, idx_ar:idx_ar+1]
        n2_in_mass = W_air * Y_in[:, idx_n2:idx_n2+1]

        fuel_moles = Wf / chy_oz_mole_mass

        # Oxygen is consumed, so its term is negative: one O2 per carbon and a
        # quarter per hydrogen, less whatever oxygen the fuel brought itself.
        o2_exit_mass = (
            o2_in_mass
            + fuel_moles * (ocratio / 2.0 - 1.0 - hcratio / 4.0) * o2_molar_mass
        )
        co2_exit_mass = co2_in_mass + co2_molar_mass * fuel_moles
        h2o_exit_mass = h2o_in_mass + h2o_molar_mass * fuel_moles * hcratio / 2.0
        # Inert: neither is touched by combustion.
        ar_exit_mass = ar_in_mass
        n2_exit_mass = n2_in_mass

        total_mass = o2_exit_mass + co2_exit_mass + h2o_exit_mass + ar_exit_mass + n2_exit_mass

        y_o2 = o2_exit_mass / total_mass
        y_co2 = co2_exit_mass / total_mass
        y_h2o = h2o_exit_mass / total_mass
        y_ar = ar_exit_mass / total_mass
        y_n2 = n2_exit_mass / total_mass

        # Build Y tensor aligned to gas.Y — shape (n_points, nsp)
        n_points = W_air.shape[0]
        nsp = species.n_species
        Y_products = self._zeros(n_points, nsp)

        Y_products[:, idx_o2:idx_o2+1] = y_o2
        Y_products[:, idx_co2:idx_co2+1] = y_co2
        Y_products[:, idx_h2o:idx_h2o+1] = y_h2o
        Y_products[:, idx_ar:idx_ar+1] = y_ar
        Y_products[:, idx_n2:idx_n2+1] = y_n2

        return Y_products
