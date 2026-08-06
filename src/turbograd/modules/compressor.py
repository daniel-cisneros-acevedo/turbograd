from __future__ import annotations

from typing import Optional

import torch

from .turbomachinery import Turbomachinery
from .component import error
from .corrections import flow_correction_factor, rotor_speed_correction_factor


class Compressor(Turbomachinery):
    """Axial compressor. Raises pressure at the cost of shaft work.

    Off-design behavior comes entirely from its performance map. The
    compressor owns one unknown, `beta` (its position on the map). Shaft
    speed comes from the shaft it shares with its driving turbine.

    `W_error` matches map flow against upstream flow. The solver adjusts
    beta until the map-predicted flow equals the flow actually arriving.
    """

    _FORWARD_SCRATCH_ATTRS = (
        "N", "Nc", "Ncmap", "betamap", "Wc", "PR", "Eta", "W", "PW",
        "_upstream_W", "_T_in",
    )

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

        device = self._infer_device()

        # Prescribed: what the designer chooses.
        self.design.reg_scalar("Ndes", Ndes, device=device)
        self.design.reg_scalar("PRdes", PRdes, device=device)
        self.design.reg_scalar("Etades", Etades, device=device)
        self.design.reg_scalar("Ncmapdes", Ncmapdes, device=device)
        self.design.reg_scalar("betamapdes", betamapdes, device=device)

        # Derived: filled in by forward_design(), NaN until then.
        self.design.reg_scalar("Wdes", None, device=device)
        self.design.reg_scalar("Wcdes", None, device=device)
        self.design.reg_scalar("Ncdes", None, device=device)
        self.design.reg_scalar("SFmap_Wc", None, device=device)
        self.design.reg_scalar("SFmap_PR", None, device=device)
        self.design.reg_scalar("SFmap_Eta", None, device=device)

    @error("W_error")
    def _W_error(self) -> torch.Tensor:
        """Flow the map demands, against flow the upstream component delivers."""
        return (self.W - self._upstream_W) / self.design.Wdes

    def set_design_point(
        self,
        *,
        Ndes,
        PRdes,
        Etades,
        Ncmapdes,
        betamapdes,
    ) -> None:
        """Choose the compressor's design point. Run forward_design() to size it."""
        with torch.no_grad():
            for name, value in dict(
                Ndes=Ndes, PRdes=PRdes, Etades=Etades,
                Ncmapdes=Ncmapdes, betamapdes=betamapdes,
            ).items():
                getattr(self.design, name).copy_(self._tensor(value))

    def _check_prescribed_ready(self) -> None:
        for name in ("Ndes", "PRdes", "Etades", "Ncmapdes", "betamapdes"):
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{name}' not set.")

    def _check_design_ready(self) -> None:
        """Fail here rather than let a NaN design value spread into the solve.

        An unsized compressor divides by NaN in `W_error`, and from there the
        whole residual vector is NaN and the diagnosis is a non-convergence
        report pointing nowhere near the real cause.
        """
        self._check_prescribed_ready()
        for name in ("Wdes", "Wcdes", "Ncdes", "SFmap_Wc", "SFmap_PR", "SFmap_Eta"):
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{name}' not computed. "
                    "Call forward_design() first."
                )

    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Size this compressor. Runs it at its design point and records what it takes.

        Design flow is whatever arrives - the compressor is sized to the air
        it is given, not the other way round. From that and the prescribed
        PR/Eta/N come the map scaling factors `SFmap_*`, chosen so that
        looking the map up at the design point reproduces exactly these
        numbers. Every off-design solve is then interpolation around here.
        """
        system = system or {}
        self._check_prescribed_ready()

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Wdes = gas.W.to(self._dtype).reshape(())

        Ndes = self.design.Ndes.to(self._dtype)
        PRdes = self.design.PRdes.to(self._dtype)
        Etades = self.design.Etades.to(self._dtype)
        Ncmapdes = self.design.Ncmapdes.to(self._dtype)
        betamapdes = self.design.betamapdes.to(self._dtype)

        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)

        Wcdes = Wdes * flow_correction_factor(T_in, P_in)
        Ncdes = Ndes / rotor_speed_correction_factor(T_in)

        # Each scaling factor is the ratio "what this engine does" over "what
        # the map says", so the map reproduces the design point exactly.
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
        outlet_gas, h_in, h_out = self._compression(gas, P_out, Etades)

        self.PW = Wdes * (h_out - h_in)
        outlet_gas = outlet_gas.replace(W=Wdes.reshape(1, 1))

        self.shaft.accumulate_power(self.PW)
        self.shaft.set_Ndes(Ndes)
        system["PW_comp"] = self.PW

        self.record_station_auto(outlet_gas, station=self.stationout)
        return outlet_gas

    def _read_inlet(self, gas):
        """Inlet conditions, remembering the arriving flow for `W_error`."""
        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        self._upstream_W = gas.W.to(self._dtype)
        return T_in, P_in

    def _apply_compression(self, gas, T_in, P_in, system):
        """Compress the gas, then update flow, shaft power, and errors."""
        P_out = P_in * self.PR
        outlet_gas, h_in, h_out = self._compression(gas, P_out, self.Eta)

        # The map speaks in corrected flow, which is flow referred to standard
        # inlet conditions. Undo that correction to get the physical kg/s that
        # W_error compares against what upstream actually delivered.
        self.W = self.Wc / flow_correction_factor(T_in, P_in)
        self.PW = self.W * (h_out - h_in)

        self._set_errors()

        outlet_gas = outlet_gas.replace(W=self.W.reshape(-1, 1))
        # Positive: the compressor takes power out of the shaft.
        self.shaft.accumulate_power(self.PW)
        system["PW_comp"] = self.PW
        return outlet_gas

    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Run the sized compressor at the solver's current iterate.

        Shaft speed (from the shaft) and beta (from this component) together
        locate one point on the map. Map outputs follow from that lookup.
        """
        self._check_design_ready()
        system = system or {}

        T_in, P_in = self._read_inlet(gas)
        # _compute_map_coordinates needs it for the speed correction.
        self._T_in = T_in

        state_N = self.shaft.states.N.to(self._dtype)
        state_beta = self.states.beta.to(self._dtype)

        Ncmap, betamap = self._compute_map_coordinates(state_N, state_beta)
        wcmap, prmap, etamap = self._evaluate_map(Ncmap, betamap)
        self._scale_map_outputs(wcmap, prmap, etamap)
        outlet_gas = self._apply_compression(gas, T_in, P_in, system)

        # Map coordinates and outputs, so a working line can be plotted over
        # the map afterwards without re-running the engine.
        extras = {
            "Nc": self.Nc.reshape(-1),
            "Ncmap": self.Ncmap.reshape(-1),
            "betamap": self.betamap.reshape(-1),
            "Wc": self.Wc.reshape(-1),
            "PR": self.PR.reshape(-1),
            "Eta": self.Eta.reshape(-1),
        }
        self.record_station_auto(outlet_gas, station=self.stationout, extras=extras)
        return outlet_gas
