from __future__ import annotations

from typing import Optional

import torch

from .turbomachinery import Turbomachinery
from .corrections import flow_correction_factor
from ..thermodynamics.gas import solve_T_at_P_reactorch


class Compressor(Turbomachinery):
    """Axial compressor with map-based off-design performance.

    Owns the beta (operating-line) solver state; shaft speed N comes
    from the shared Shaft object.
    """

    def __init__(
        self,
        name: str,
        stationin: int,
        stationout: int,
        turbomap,
        shaft_nr: int = 1,
        Ndes: float | None = None,
        PRdes: float | None = None,
        Etades: float | None = None,
        Ncmapdes: float | None = None,
        betamapdes: float | None = None,
        trainable_map: bool = False,
        debug: bool = False,
    ) -> None:
        super().__init__(name=name, stationin=stationin, stationout=stationout, debug=debug)
        self._init_turbomachinery(turbomap, shaft_nr=shaft_nr, trainable_map=trainable_map)

        dev = self._infer_device()

        # Prescribed design parameters
        self.design.reg_scalar("Ndes", Ndes, device=dev)
        self.design.reg_scalar("PRdes", PRdes, device=dev)
        self.design.reg_scalar("Etades", Etades, device=dev)
        self.design.reg_scalar("Ncmapdes", Ncmapdes, device=dev)
        self.design.reg_scalar("betamapdes", betamapdes, device=dev)

        # Derived design parameters (computed in forward_design)
        self.design.reg_scalar("Wdes", None, device=dev)
        self.design.reg_scalar("Wcdes", None, device=dev)
        self.design.reg_scalar("Ncdes", None, device=dev)
        self.design.reg_scalar("SFmap_Wc", None, device=dev)
        self.design.reg_scalar("SFmap_PR", None, device=dev)
        self.design.reg_scalar("SFmap_Eta", None, device=dev)

    # -------------------------
    # Design-point configuration
    # -------------------------
    def set_design_point(
        self,
        *,
        Ndes,
        PRdes,
        Etades,
        Ncmapdes,
        betamapdes,
    ) -> None:
        """Set prescribed design values. Call forward_design() after."""
        with torch.no_grad():
            for k, v in dict(
                Ndes=Ndes, PRdes=PRdes, Etades=Etades,
                Ncmapdes=Ncmapdes, betamapdes=betamapdes,
            ).items():
                getattr(self.design, k).copy_(self._tensor(v))

    def _check_prescribed_ready(self) -> None:
        for k in ("Ndes", "PRdes", "Etades", "Ncmapdes", "betamapdes"):
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{k}' not set.")

    def _check_dp_ready(self) -> None:
        self._check_prescribed_ready()
        for k in ("Wdes", "Wcdes", "Ncdes", "SFmap_Wc", "SFmap_PR", "SFmap_Eta"):
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{k}' not computed. "
                    "Call forward_design() first."
                )

    # -------------------------
    # Thermodynamics
    # -------------------------
    def _compression(self, gas, P_out: torch.Tensor, Eta: torch.Tensor):
        """Apply compression thermodynamics (isentropic + efficiency correction)."""
        h_in = gas.enthalpy_mass.to(self._dtype)
        s_in = gas.entropy_mass.to(self._dtype)
        T_in = gas.T.to(self._dtype)

        gas = solve_T_at_P_reactorch(
            sol=gas, P2=P_out, target=s_in, mode="entropy",
            T_init=T_in, n_iter=10, tol=1e-8,
        )

        h_out_isen = gas.enthalpy_mass
        h_out_target = h_in + (h_out_isen - h_in) / Eta

        gas = solve_T_at_P_reactorch(
            sol=gas, P2=P_out, target=h_out_target, mode="enthalpy",
            T_init=T_in, n_iter=10, tol=1e-8,
        )

        h_out = gas.enthalpy_mass
        return gas, h_in, h_out

    # -------------------------
    # Design-point forward pass
    # -------------------------
    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """
        Run design-point simulation of compressor.

        Computes derived values (Wdes, Wcdes, Ncdes, SFmap_*) from prescribed parameters
        and upstream conditions.
        """
        system = system or {}
        self._check_prescribed_ready()

        self.log_station_auto(gas, self.stationin)

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Wdes = gas.mass_flow.to(self._dtype).reshape(())

        Ndes = self.design.Ndes.to(self._dtype)
        PRdes = self.design.PRdes.to(self._dtype)
        Etades = self.design.Etades.to(self._dtype)
        Ncmapdes = self.design.Ncmapdes.to(self._dtype)
        betamapdes = self.design.betamapdes.to(self._dtype)

        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)

        Wcdes = Wdes * flow_correction_factor(T_in, P_in)
        from .corrections import rotor_speed_correction_factor
        Ncdes = Ndes / rotor_speed_correction_factor(T_in)

        wcmap, prmap, etamap = self._evaluate_map(Ncmapdes, betamapdes)
        SFmap_Wc = Wcdes / wcmap.squeeze()
        SFmap_PR = (PRdes - 1.0) / (prmap.squeeze() - 1.0)
        SFmap_Eta = Etades / etamap.squeeze()

        with torch.no_grad():
            self.design.Wcdes.copy_(Wcdes.reshape(()))
            self.design.Ncdes.copy_(Ncdes.reshape(()))
            self.design.SFmap_Wc.copy_(SFmap_Wc.reshape(()))
            self.design.SFmap_PR.copy_(SFmap_PR.reshape(()))
            self.design.SFmap_Eta.copy_(SFmap_Eta.reshape(()))

        self.N = Ndes
        self.Nc = Ncdes
        self.Wc = Wcdes
        self.W = Wdes
        self.PR = PRdes
        self.Eta = Etades

        P_out = P_in * PRdes
        gas, h_in, h_out = self._compression(gas, P_out, Etades)

        self.PW = Wdes * (h_out - h_in)
        gas.mass_flow = Wdes.reshape(1, 1)

        system["PW_comp"] = self.PW
        system["N"] = self.N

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
    def _read_inlet(self, gas):
        """Read inlet conditions and store upstream mass flow."""
        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        self._upstream_W = gas.mass_flow.to(self._dtype)
        return T_in, P_in

    def _post_compression(self, gas, T_in, P_in, system):
        """Compute mass flow, shaft power, errors, and write couplings."""
        P_out = P_in * self.PR
        gas, h_in, h_out = self._compression(gas, P_out, self.Eta)

        self.W = self.Wc / flow_correction_factor(T_in, P_in)
        self.PW = self.W * (h_out - h_in)

        self._set_errors()

        gas.mass_flow = self.W.reshape(1, 1)
        system["PW_comp"] = self.PW
        system["N"] = self.N
        return gas

    # -------------------------
    # Off-design forward
    # -------------------------
    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Off-design pass. N from shaft, beta from component state."""
        self._check_dp_ready()
        system = system or {}

        self.log_station_auto(gas, self.stationin)

        T_in, P_in = self._read_inlet(gas)
        self._T_in = T_in

        state_N = self.shaft.states.N.to(self._dtype)
        state_beta = self.states.beta.to(self._dtype)

        Ncmap, betamap = self._compute_map_coordinates(state_N, state_beta)
        wcmap, prmap, etamap = self._evaluate_map(Ncmap, betamap)
        self._scale_map_outputs(wcmap, prmap, etamap)
        gas = self._post_compression(gas, T_in, P_in, system)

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
