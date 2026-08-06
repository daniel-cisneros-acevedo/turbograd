from __future__ import annotations

from typing import Optional

import torch

from .turbomachinery import Turbomachinery
from .component import error
from .corrections import flow_correction_factor, rotor_speed_correction_factor


class Fan(Turbomachinery):
    """Turbofan fan. One rotor, two streams (core and bypass duct).

    Core and duct halves are modeled with separate maps and separate beta
    unknowns. A third unknown, `BPR`, sets the split of incoming air
    between them. It has no error of its own here. It is closed downstream
    by the two nozzles passing only the flow they are given.

    `Cf` is the crossflow factor (GSP Technical Manual, Eq. 3-20 to 3-22).
    Away from design, the flow split moves off `BPRdes`, and some air is
    compressed by the other stream's map before crossing over. Cf = 1
    means the maps see the shifted split immediately. Cf = 0 means
    redistribution happens only after the last stage. See
    `_apply_crossflow_mixing`.

    `forward()` returns the core gas. The duct exit is published via
    `set_outlet()` for the engine to route to whichever component declares
    that station.
    """

    _FORWARD_SCRATCH_ATTRS = (
        "N", "Nc", "W", "BPR", "W_core_BPRdes", "W_duct_BPRdes", "crossflow",
        "W_core_in_target", "W_duct_in_target",
        "Wc_core", "PR_core", "Eta_core", "Wc_duct", "PR_duct", "Eta_duct",
        "W_core", "W_duct", "PW_core", "PW_duct", "PW", "_upstream_W",
    )

    def __init__(
        self,
        name: str,
        stationin: int,
        stationout_core: int,
        stationout_duct: int,
        core_map,
        duct_map,
        shaft_nr: int = 1,
        BPRdes: float | None = None,
        Cf: float = 1.0,
        Ndes: float | None = None,
        Ncmapdes_core: float | None = None,
        betamapdes_core: float | None = None,
        PRdes_core: float | None = None,
        Etades_core: float | None = None,
        Ncmapdes_duct: float | None = None,
        betamapdes_duct: float | None = None,
        PRdes_duct: float | None = None,
        Etades_duct: float | None = None,
        trainable_maps: bool = False,
        debug: bool = False,
    ) -> None:
        super().__init__(
            name=name, stationin=stationin, stationout=stationout_core, debug=debug,
        )
        self.stationout_duct = int(stationout_duct)

        self.shaft_nr = int(shaft_nr)
        self._shaft = None

        if not isinstance(core_map, torch.nn.Module):
            raise TypeError(f"{self.name}: core_map must be an nn.Module.")
        if not isinstance(duct_map, torch.nn.Module):
            raise TypeError(f"{self.name}: duct_map must be an nn.Module.")
        self.core_map_model = core_map
        self.duct_map_model = duct_map
        for p in self.core_map_model.parameters():
            p.requires_grad_(trainable_maps)
        for p in self.duct_map_model.parameters():
            p.requires_grad_(trainable_maps)

        device = self._infer_device()

        self.reg_state("beta_core", init=1.0)
        self.reg_state("beta_duct", init=1.0)
        self.reg_state("BPR", init=1.0)

        self.design.reg_scalar("BPRdes", BPRdes, device=device)
        self.design.reg_scalar("Cf", Cf, device=device)
        self.design.reg_scalar("Ndes", Ndes, device=device)
        self.design.reg_scalar("Ncmapdes_core", Ncmapdes_core, device=device)
        self.design.reg_scalar("betamapdes_core", betamapdes_core, device=device)
        self.design.reg_scalar("PRdes_core", PRdes_core, device=device)
        self.design.reg_scalar("Etades_core", Etades_core, device=device)
        self.design.reg_scalar("Ncmapdes_duct", Ncmapdes_duct, device=device)
        self.design.reg_scalar("betamapdes_duct", betamapdes_duct, device=device)
        self.design.reg_scalar("PRdes_duct", PRdes_duct, device=device)
        self.design.reg_scalar("Etades_duct", Etades_duct, device=device)

        self.design.reg_scalar("Wdes", None, device=device)
        self.design.reg_scalar("Ncdes", None, device=device)
        self.design.reg_scalar("Wcdes_core", None, device=device)
        self.design.reg_scalar("Wcdes_duct", None, device=device)
        self.design.reg_scalar("SFmap_Wc_core", None, device=device)
        self.design.reg_scalar("SFmap_PR_core", None, device=device)
        self.design.reg_scalar("SFmap_Eta_core", None, device=device)
        self.design.reg_scalar("SFmap_Wc_duct", None, device=device)
        self.design.reg_scalar("SFmap_PR_duct", None, device=device)
        self.design.reg_scalar("SFmap_Eta_duct", None, device=device)

    def gas_ports(self) -> tuple[list[int], list[int]]:
        """Dual outlet: core exit (base class stationout) plus duct exit."""
        return [self.stationin], [self.stationout, self.stationout_duct]

    # One per stream: what each map says it swallows, against what the
    # crossflow split actually sends it.
    @error("W_core_error")
    def _W_core_error(self) -> torch.Tensor:
        return (self.W_core - self.W_core_in_target) / self.design.Wdes

    @error("W_duct_error")
    def _W_duct_error(self) -> torch.Tensor:
        return (self.W_duct - self.W_duct_in_target) / self.design.Wdes

    def _check_prescribed_ready(self) -> None:
        prescribed = (
            "BPRdes", "Cf", "Ndes",
            "Ncmapdes_core", "betamapdes_core", "PRdes_core", "Etades_core",
            "Ncmapdes_duct", "betamapdes_duct", "PRdes_duct", "Etades_duct",
        )
        for name in prescribed:
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(
                    f"{self.name}: prescribed design parameter '{name}' not set."
                )

    def _check_design_ready(self) -> None:
        self._check_prescribed_ready()
        derived = (
            "Wdes", "Ncdes",
            "Wcdes_core", "Wcdes_duct",
            "SFmap_Wc_core", "SFmap_PR_core", "SFmap_Eta_core",
            "SFmap_Wc_duct", "SFmap_PR_duct", "SFmap_Eta_duct",
        )
        for name in derived:
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{name}' not computed. "
                    "Call forward_design() first."
                )

    def _split_inlet_flow_targets(self, W_in: torch.Tensor):
        """Compute each map's target inlet flow for the current bypass ratio.

        The split is written as a design-point share plus a `crossflow`
        correction (the air that has migrated between streams since
        design), rather than as the raw split directly. This lets `Cf`
        decide whether the maps or the downstream mixing absorb that
        migration (GSP Technical Manual, Eq. 3-20 to 3-22).
        """
        BPRdes = self.design.BPRdes.to(self._dtype)
        BPR = self.states.BPR.to(self._dtype) * BPRdes
        Cf = self.design.Cf.to(self._dtype)

        self.BPR = BPR
        # Bypass ratio is duct over core, so of every (BPR + 1) parts of air,
        # 1 goes to the core and BPR to the duct.
        self.W_core_BPRdes = W_in / (BPRdes + 1.0)
        self.W_duct_BPRdes = W_in * BPRdes / (BPRdes + 1.0)

        # Zero at design, positive when more air is going round than it used
        # to. Eq. 3-20.
        self.crossflow = W_in * (
            BPR / (BPR + 1.0) - BPRdes / (BPRdes + 1.0)
        )

        # Eq. 3-21, 3-22. Cf shares the migration between the two maps.
        self.W_core_in_target = self.W_core_BPRdes - Cf * self.crossflow
        self.W_duct_in_target = self.W_duct_BPRdes + Cf * self.crossflow

    def _apply_crossflow_mixing(
        self, T_core: torch.Tensor, T_duct: torch.Tensor,
    ):
        """Mix in the air compressed by the other stream's map.

        The fraction `Cf` of migrating air is already accounted for on the
        correct side (`_split_inlet_flow_targets`). The remaining
        `(1 - Cf)` was compressed by the other stream's map and crosses
        over only after the last fan stage, carrying that stream's
        temperature.

        Temperatures are mass-averaged rather than enthalpy-averaged, a
        constant-cp approximation valid since the two streams leave the fan
        within a few tens of kelvin of each other.

        Returns (W_core_exit, W_duct_exit, T_core_final, T_duct_final).
        """
        Cf = self.design.Cf.to(self._dtype)
        crossflow_to_add = self.crossflow * (1.0 - Cf)

        W_core_exit = self.W_core_in_target - crossflow_to_add
        W_duct_exit = self.W_duct_in_target + crossflow_to_add

        # Only one direction is active at a time; the other clamps to zero.
        donor_to_duct = torch.clamp(crossflow_to_add, min=0.0)
        donor_to_core = torch.clamp(-crossflow_to_add, min=0.0)

        # A diverged iterate can propose a split that empties one stream.
        # Guarding the divide keeps that sample recoverable instead of NaN.
        eps = self._tensor(1e-12)
        W_core_safe = torch.where(W_core_exit.abs() < eps, eps, W_core_exit)
        W_duct_safe = torch.where(W_duct_exit.abs() < eps, eps, W_duct_exit)

        T_core_final = (
            self.W_core_in_target * T_core + donor_to_core * T_duct
        ) / W_core_safe
        T_duct_final = (
            self.W_duct_in_target * T_duct + donor_to_duct * T_core
        ) / W_duct_safe

        return W_core_exit, W_duct_exit, T_core_final, T_duct_final

    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Size both halves of the fan at the design bypass ratio.

        Crossflow is zero here by construction - BPR is BPRdes - so the two
        maps can be scaled independently against their own share of the flow,
        exactly as `Compressor.forward_design` does for a single map.
        """
        system = system or {}
        self._check_prescribed_ready()

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Y_in = gas.Y.to(self._dtype)
        Wdes = gas.W.to(self._dtype).reshape(())

        Ndes = self.design.Ndes.to(self._dtype)
        BPRdes = self.design.BPRdes.to(self._dtype)
        PRdes_core = self.design.PRdes_core.to(self._dtype)
        Etades_core = self.design.Etades_core.to(self._dtype)
        PRdes_duct = self.design.PRdes_duct.to(self._dtype)
        Etades_duct = self.design.Etades_duct.to(self._dtype)
        Ncmapdes_core = self.design.Ncmapdes_core.to(self._dtype)
        betamapdes_core = self.design.betamapdes_core.to(self._dtype)
        Ncmapdes_duct = self.design.Ncmapdes_duct.to(self._dtype)
        betamapdes_duct = self.design.betamapdes_duct.to(self._dtype)

        W_core = Wdes / (BPRdes + 1.0)
        W_duct = Wdes * BPRdes / (BPRdes + 1.0)

        # One correction factor for both: the streams have not separated yet,
        # so they share the same inlet conditions.
        correction = flow_correction_factor(T_in, P_in)
        Wcdes_core = W_core * correction
        Wcdes_duct = W_duct * correction
        Ncdes = Ndes / rotor_speed_correction_factor(T_in)

        wcmap_c, prmap_c, etamap_c = self._evaluate_map(
            Ncmapdes_core, betamapdes_core, map_model=self.core_map_model,
        )
        SFmap_Wc_core = Wcdes_core / wcmap_c.squeeze()
        SFmap_PR_core = (PRdes_core - 1.0) / (prmap_c.squeeze() - 1.0)
        SFmap_Eta_core = Etades_core / etamap_c.squeeze()

        wcmap_d, prmap_d, etamap_d = self._evaluate_map(
            Ncmapdes_duct, betamapdes_duct, map_model=self.duct_map_model,
        )
        SFmap_Wc_duct = Wcdes_duct / wcmap_d.squeeze()
        SFmap_PR_duct = (PRdes_duct - 1.0) / (prmap_d.squeeze() - 1.0)
        SFmap_Eta_duct = Etades_duct / etamap_d.squeeze()

        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)
            self.design.Ncdes.copy_(Ncdes.reshape(()))
            self.design.Wcdes_core.copy_(Wcdes_core.reshape(()))
            self.design.Wcdes_duct.copy_(Wcdes_duct.reshape(()))
            self.design.SFmap_Wc_core.copy_(SFmap_Wc_core.reshape(()))
            self.design.SFmap_PR_core.copy_(SFmap_PR_core.reshape(()))
            self.design.SFmap_Eta_core.copy_(SFmap_Eta_core.reshape(()))
            self.design.SFmap_Wc_duct.copy_(SFmap_Wc_duct.reshape(()))
            self.design.SFmap_PR_duct.copy_(SFmap_PR_duct.reshape(()))
            self.design.SFmap_Eta_duct.copy_(SFmap_Eta_duct.reshape(()))

        # Both compressions start from the same inlet gas. They can be written
        # this plainly because a GasState is immutable - nothing the core
        # compression does is visible to the duct one.
        P_out_core = P_in * PRdes_core
        core_gas, h_in, h_out_core = self._compression(gas, P_out_core, Etades_core)
        PW_core = W_core * (h_out_core - h_in)

        P_out_duct = P_in * PRdes_duct
        duct_gas, _, h_out_duct = self._compression(gas, P_out_duct, Etades_duct)
        PW_duct = W_duct * (h_out_duct - h_in)

        # One rotor, so the shaft is loaded by both streams together.
        self.PW = PW_core + PW_duct

        outlet_gas = core_gas.replace(W=W_core.reshape(1, 1))

        self.shaft.accumulate_power(self.PW)
        self.shaft.set_Ndes(Ndes)
        system["PW_comp"] = self.PW

        self.set_outlet(
            self.stationout_duct, T=duct_gas.T, P=P_out_duct, Y=Y_in, W=W_duct,
        )

        self.N = Ndes
        self.Nc = Ncdes
        self.W = Wdes
        self.BPR = BPRdes

        self.record_station_auto(outlet_gas, station=self.stationout)
        return outlet_gas

    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Run the sized fan at the solver's current iterate.

        Equivalent to `Compressor.forward` applied twice, plus the flow
        split. Four unknowns feed in: shaft speed, two betas, and bypass
        ratio. The two `W_error` equations require that each map's flow
        matches the share of air the bypass split assigns it.
        """
        self._check_design_ready()
        system = system or {}

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Y_in = gas.Y.to(self._dtype)
        self._upstream_W = gas.W.to(self._dtype)

        self._split_inlet_flow_targets(self._upstream_W)

        # One speed for both maps: they are on the same rotor.
        state_N = self.shaft.states.N.to(self._dtype)
        Ndes = self.design.Ndes.to(self._dtype)
        Ncdes = self.design.Ncdes.to(self._dtype)

        self.N = Ndes * state_N
        self.Nc = self.N / rotor_speed_correction_factor(T_in)

        beta_core = self.states.beta_core.to(self._dtype)
        beta_duct = self.states.beta_duct.to(self._dtype)

        SFmap_Nc_core = Ncdes / self.design.Ncmapdes_core.to(self._dtype)
        Ncmap_core = self.Nc / SFmap_Nc_core
        betamap_core = self.design.betamapdes_core.to(self._dtype) * beta_core

        SFmap_Nc_duct = Ncdes / self.design.Ncmapdes_duct.to(self._dtype)
        Ncmap_duct = self.Nc / SFmap_Nc_duct
        betamap_duct = self.design.betamapdes_duct.to(self._dtype) * beta_duct

        # Scaling is spelled out per stream rather than reusing
        # _scale_map_outputs, which assumes the single set of SFmap_* a
        # one-map component has.
        wcmap_c, prmap_c, etamap_c = self._evaluate_map(
            Ncmap_core, betamap_core, map_model=self.core_map_model,
        )
        self.Wc_core = self.design.SFmap_Wc_core * wcmap_c
        self.PR_core = self.design.SFmap_PR_core * (prmap_c - 1.0) + 1.0
        self.Eta_core = self.design.SFmap_Eta_core * etamap_c

        wcmap_d, prmap_d, etamap_d = self._evaluate_map(
            Ncmap_duct, betamap_duct, map_model=self.duct_map_model,
        )
        self.Wc_duct = self.design.SFmap_Wc_duct * wcmap_d
        self.PR_duct = self.design.SFmap_PR_duct * (prmap_d - 1.0) + 1.0
        self.Eta_duct = self.design.SFmap_Eta_duct * etamap_d

        # What each map says it swallows. The errors compare these against
        # the targets the bypass split computed.
        correction = flow_correction_factor(T_in, P_in)
        self.W_core = self.Wc_core / correction
        self.W_duct = self.Wc_duct / correction
        self.W = self.W_core + self.W_duct

        # Both start from the same inlet gas; see forward_design.
        P_out_core = P_in * self.PR_core
        core_gas, h_in, h_out_core = self._compression(gas, P_out_core, self.Eta_core)
        T_core_out = core_gas.T

        P_out_duct = P_in * self.PR_duct
        duct_gas, _, h_out_duct = self._compression(gas, P_out_duct, self.Eta_duct)
        T_duct_out = duct_gas.T

        # Power uses the target flows, not the map flows. Away from a
        # converged solve the two differ - that difference *is* W_error - and
        # the target is the physically consistent one, since it is what the
        # bypass split actually sends through each side.
        self.PW_core = self.W_core_in_target * (h_out_core - h_in)
        self.PW_duct = self.W_duct_in_target * (h_out_duct - h_in)
        self.PW = self.PW_core + self.PW_duct

        W_core_exit, W_duct_exit, T_core_final, T_duct_final = (
            self._apply_crossflow_mixing(T_core_out, T_duct_out)
        )

        self._set_errors()

        # Built from the mixed temperature, not the compression exit: after
        # crossflow the core carries some air the duct map compressed.
        outlet_gas = gas.replace(
            T=T_core_final.reshape(-1, 1),
            P=P_out_core.reshape(-1, 1),
            W=W_core_exit.reshape(-1, 1),
        )

        self.shaft.accumulate_power(self.PW)
        system["PW_comp"] = self.PW

        self.set_outlet(
            self.stationout_duct,
            T=T_duct_final, P=P_out_duct, Y=Y_in, W=W_duct_exit,
        )

        # ---- Logging / probes ----
        core_extras = {
            "Nc": self.Nc.reshape(-1),
            "Ncmap": Ncmap_core.reshape(-1),
            "betamap": betamap_core.reshape(-1),
            "Ncmap_duct": Ncmap_duct.reshape(-1),
            "betamap_duct": betamap_duct.reshape(-1),
            "Wc_core": self.Wc_core.reshape(-1),
            "PR_core": self.PR_core.reshape(-1),
            "Eta_core": self.Eta_core.reshape(-1),
            "BPR": self.BPR.reshape(-1),
        }
        self.record_station_auto(outlet_gas, station=self.stationout, extras=core_extras)

        return outlet_gas
