from __future__ import annotations

from typing import Optional

import torch

from .turbomachinery import Turbomachinery
from .component import error
from .corrections import flow_correction_factor, rotor_speed_correction_factor
from ..thermodynamics.gas import solve_T_at_P_reactorch


class Turbine(Turbomachinery):
    """Turbine expansion with map-based off-design performance.

    Owns the beta state; shaft speed N comes from Shaft. Contributes
    both mass-flow and shaft-power-balance conservation errors.
    PRdes is solved at design point to match compressor power.
    """

    def __init__(
        self,
        name: str,
        stationin: int,
        stationout: int,
        turbine_map=None,
        shaft_nr: int = 1,
        Ndes: float | None = None,
        Etades: float | None = None,
        Ncmapdes: float | None = None,
        betamapdes: float | None = None,
        Etamechdes: float | None = None,
        debug: bool = False,
    ) -> None:
        super().__init__(name=name, stationin=stationin, stationout=stationout, debug=debug)

        if turbine_map is None:
            raise ValueError(f"{self.name}: turbine_map must be provided.")
        self._init_turbomachinery(turbine_map, shaft_nr=shaft_nr)

        dev = self._infer_device()

        # Prescribed design parameters
        self.design.reg_scalar("Ndes", Ndes, device=dev)
        self.design.reg_scalar("Etades", Etades, device=dev)
        self.design.reg_scalar("Ncmapdes", Ncmapdes, device=dev)
        self.design.reg_scalar("betamapdes", betamapdes, device=dev)
        self.design.reg_scalar("Etamechdes", Etamechdes, device=dev)

        # Derived design parameters (computed in forward_design)
        self.design.reg_scalar("Wdes", None, device=dev)
        self.design.reg_scalar("Wcdes", None, device=dev)
        self.design.reg_scalar("Ncdes", None, device=dev)
        self.design.reg_scalar("PRdes", None, device=dev)
        self.design.reg_scalar("PWdes", None, device=dev)
        self.design.reg_scalar("SFmap_Wc", None, device=dev)
        self.design.reg_scalar("SFmap_PR", None, device=dev)
        self.design.reg_scalar("SFmap_Eta", None, device=dev)

    # -------------------------
    # Turbine-specific error
    # -------------------------
    @error("PW_error")
    def _PW_error(self) -> torch.Tensor:
        """Shaft power balance error."""
        return (self._eta_mech * self.PW + self._pw_comp) / self.design.PWdes

    # -------------------------
    # Design-point configuration
    # -------------------------
    def set_design_point(self, *, Ndes, Etades, Ncmapdes, betamapdes, Etamechdes) -> None:
        """Set prescribed design values. Call forward_design() after."""
        with torch.no_grad():
            for k, v in dict(
                Ndes=Ndes, Etades=Etades, Ncmapdes=Ncmapdes,
                betamapdes=betamapdes, Etamechdes=Etamechdes,
            ).items():
                getattr(self.design, k).copy_(self._tensor(v))

    def _check_prescribed_ready(self) -> None:
        for k in ("Ndes", "Etades", "Ncmapdes", "betamapdes", "Etamechdes"):
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{k}' not set.")

    def _check_dp_ready(self) -> None:
        self._check_prescribed_ready()
        for k in ("Wdes", "Wcdes", "Ncdes", "PRdes", "PWdes",
                   "SFmap_Wc", "SFmap_PR", "SFmap_Eta"):
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{k}' not computed. "
                    "Call forward_design() first."
                )

    # -------------------------
    # Thermodynamics
    # -------------------------
    def _expansion(self, gas, P_out: torch.Tensor, Eta: torch.Tensor):
        """Apply expansion thermodynamics (isentropic + efficiency correction)."""
        h_in = gas.enthalpy_mass.to(self._dtype)
        s_in = gas.entropy_mass.to(self._dtype)
        T_in = gas.T.to(self._dtype)

        gas = solve_T_at_P_reactorch(
            sol=gas, P2=P_out, target=s_in, mode="entropy",
            T_init=T_in, n_iter=10, tol=1e-8,
        )

        h_is = gas.enthalpy_mass.to(self._dtype)
        h_out_target = h_in - Eta * (h_in - h_is)

        gas = solve_T_at_P_reactorch(
            sol=gas, P2=P_out, target=h_out_target, mode="enthalpy",
            T_init=T_in, n_iter=10, tol=1e-8,
        )

        h_out = gas.enthalpy_mass.to(self._dtype)
        return gas, h_in, h_out

    def solve_PR_for_power(
        self, gas, PW_target, W, Eta,
        PR_init: float = 3.0, n_iter: int = 20, tol: float = 1e-6,
        debug: bool = False,
    ) -> torch.Tensor:
        """Newton solve for the PR that matches the required shaft power."""
        T_in = gas.T.clone().to(self._dtype)
        P_in = gas.P.clone().to(self._dtype)
        Y_in = gas.Y.clone().to(self._dtype)
        h_in = gas.enthalpy_mass.clone().to(self._dtype)
        s_in = gas.entropy_mass.clone().to(self._dtype)

        PR = self._tensor(PR_init)

        if debug:
            print(f"\n--- solve_PR_for_power ---")
            print(f"  PW_target = {float(PW_target):.2f} W")
            print(f"  W = {float(W):.4f} kg/s, Eta = {float(Eta):.4f}")

        for k in range(n_iter):
            P_out = P_in / PR
            TPY = torch.cat([T_in.reshape(1, 1), P_in.reshape(1, 1), Y_in.reshape(1, -1)], dim=1)
            gas.set_states(TPY)

            gas = solve_T_at_P_reactorch(
                sol=gas, P2=P_out, target=s_in, mode="entropy",
                T_init=T_in, n_iter=10, tol=1e-8,
            )
            h_is = gas.enthalpy_mass.to(self._dtype)
            h_out = h_in - Eta * (h_in - h_is)
            PW = W * (h_out - h_in)
            f = PW - PW_target

            if debug:
                print(f"  Iter {k}: PR={float(PR):.4f}, PW={float(PW):.2f}, res={float(f):.2e}")

            if torch.abs(f) < tol:
                if debug:
                    print(f"  Converged at iter {k}")
                break

            dPR = PR * 1e-6
            P_out_plus = P_in / (PR + dPR)
            TPY = torch.cat([T_in.reshape(1, 1), P_in.reshape(1, 1), Y_in.reshape(1, -1)], dim=1)
            gas.set_states(TPY)
            gas = solve_T_at_P_reactorch(
                sol=gas, P2=P_out_plus, target=s_in, mode="entropy",
                T_init=T_in, n_iter=10, tol=1e-8,
            )
            h_is_plus = gas.enthalpy_mass.to(self._dtype)
            h_out_plus = h_in - Eta * (h_in - h_is_plus)
            PW_plus = W * (h_out_plus - h_in)

            dPW_dPR = (PW_plus - PW) / dPR
            if torch.abs(dPW_dPR) < 1e-12:
                if debug:
                    print(f"  Warning: near-zero derivative, stopping")
                break

            PR = PR - f / dPW_dPR
            PR = torch.clamp(PR, min=1.01, max=20.0)

        P_out = P_in / PR
        TPY = torch.cat([T_in.reshape(1, 1), P_in.reshape(1, 1), Y_in.reshape(1, -1)], dim=1)
        gas.set_states(TPY)
        return PR

    # -------------------------
    # Design-point forward pass
    # -------------------------
    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Design-point pass. PRdes is solved from power balance."""
        system = system or {}
        self._check_prescribed_ready()

        if "PW_comp" not in system:
            raise RuntimeError(
                f"{self.name}: missing required system['PW_comp']. "
                "Run compressor.forward_design() first."
            )

        self.log_station_auto(gas, self.stationin)
        self.PrintPerformance("Turbine Inlet Condition (DP)", gas)

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Wdes = gas.mass_flow.to(self._dtype).reshape(())
        PW_comp = system["PW_comp"].to(self._dtype)

        Ndes = self.design.Ndes.to(self._dtype)
        Etades = self.design.Etades.to(self._dtype)
        Etamechdes = self.design.Etamechdes.to(self._dtype)
        Ncmapdes = self.design.Ncmapdes.to(self._dtype)
        betamapdes = self.design.betamapdes.to(self._dtype)

        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)

        Wcdes = Wdes * flow_correction_factor(T_in, P_in)
        Ncdes = Ndes / rotor_speed_correction_factor(T_in)

        PWdes = -PW_comp / Etamechdes

        PRdes = self.solve_PR_for_power(
            gas=gas, PW_target=PWdes, W=Wdes, Eta=Etades,
            PR_init=1.9, n_iter=20, tol=1e-6, debug=self.debug,
        )

        wcmap_raw, prmap_raw, etamap_raw = self._evaluate_map(Ncmapdes, betamapdes)
        SFmap_Wc = Wcdes / wcmap_raw.squeeze()
        SFmap_PR = (PRdes - 1.0) / (prmap_raw.squeeze() - 1.0)
        SFmap_Eta = Etades / etamap_raw.squeeze()

        with torch.no_grad():
            self.design.Wcdes.copy_(Wcdes.reshape(()))
            self.design.Ncdes.copy_(Ncdes.reshape(()))
            self.design.PRdes.copy_(PRdes.reshape(()))
            self.design.PWdes.copy_(PWdes.reshape(()))
            self.design.SFmap_Wc.copy_(SFmap_Wc.reshape(()))
            self.design.SFmap_PR.copy_(SFmap_PR.reshape(()))
            self.design.SFmap_Eta.copy_(SFmap_Eta.reshape(()))

        self.N = Ndes
        self.Nc = Ncdes
        self.Wc = Wcdes
        self.W = Wdes
        self.PR = PRdes
        self.Eta = Etades

        P_out = P_in / PRdes
        gas, h_in, h_out = self._expansion(gas, P_out, Etades)

        self.PW = Wdes * (h_out - h_in)
        gas.mass_flow = Wdes.reshape(1, 1)
        system["PW_turb"] = self.PW

        self.PrintPerformance("Turbine Outlet Condition (DP)", gas)

        self.log_station_auto(
            gas, self.stationout,
            extras={
                "Nc": self.Nc.reshape(-1),
                "beta": betamapdes.reshape(-1),
                "PR": self.PR.reshape(-1),
            },
        )
        self.record_station_auto(gas, station=self.stationout)
        return gas

    # -------------------------
    # Off-design sub-steps
    # -------------------------
    def _read_inlet(self, gas, system):
        """Read inlet conditions, store upstream mass flow and compressor power."""
        if "PW_comp" not in system:
            raise RuntimeError(f"{self.name}: missing required system['PW_comp'] from compressor.")

        self._pw_comp = system["PW_comp"].to(self._dtype)
        self._eta_mech = self.design.Etamechdes.to(self._dtype)

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        self._upstream_W = gas.mass_flow.to(self._dtype)
        return T_in, P_in

    def _post_expansion(self, gas, T_in, P_in, system):
        """Compute mass flow, shaft power, errors, and write couplings."""
        P_out = P_in / self.PR
        gas, h_in, h_out = self._expansion(gas, P_out, self.Eta)

        self.W = self.Wc / flow_correction_factor(T_in, P_in)
        self.PW = self.W * (h_out - h_in)

        self._set_errors()

        gas.mass_flow = self.W.reshape(1, 1)
        system["PW_turb"] = self.PW
        return gas

    # -------------------------
    # Off-design forward
    # -------------------------
    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Off-design pass. N from shaft, beta from component state."""
        self._check_dp_ready()
        system = system or {}

        self.log_station_auto(gas, self.stationin)
        self.PrintPerformance("Turbine Inlet Condition", gas)

        T_in, P_in = self._read_inlet(gas, system)
        self._T_in = T_in

        state_N = self.shaft.states.N.to(self._dtype)
        state_beta = self.states.beta.to(self._dtype)

        Ncmap, betamap = self._compute_map_coordinates(state_N, state_beta)
        wcmap, prmap, etamap = self._evaluate_map(Ncmap, betamap)
        self._scale_map_outputs(wcmap, prmap, etamap)
        gas = self._post_expansion(gas, T_in, P_in, system)

        self.PrintPerformance("Turbine Outlet Condition", gas)

        self.log_station_auto(
            gas, self.stationout,
            extras={
                "Nc": self.Nc.reshape(-1),
                "Ncmap": self.Ncmap.reshape(-1),
                "betamap": self.betamap.reshape(-1),
                "Wc": self.Wc.reshape(-1),
                "PR": self.PR.reshape(-1),
                "Eta": self.Eta.reshape(-1),
            },
        )
        self.log_params_auto()
        self.record_station_auto(gas, station=self.stationout)
        return gas
