from __future__ import annotations

import torch

from .component import Component
from .corrections import flow_correction_factor


class Inlet(Component):
    """Engine inlet. Sets mass flow entering the engine and applies a fixed pressure recovery loss.

    Thermodynamically minimal (temperature and composition unchanged), but
    owns the state that determines the engine's mass flow.

    Declares a state (`Wc`) with no error of its own. It is closed
    downstream by the compressor's `W_error`, which requires the flow
    admitted here to match what the compressor draws. Same equation seen
    from both ends.
    """

    _FORWARD_SCRATCH_ATTRS = ("Wc", "W", "PR", "RD")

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

        device = self._infer_device()

        # Prescribed: what the designer chooses.
        self.design.reg_scalar("Wdes", Wdes, device=device)
        self.design.reg_scalar("PRdes", PRdes, device=device)

        # Derived: filled in by forward_design(), NaN until then.
        self.design.reg_scalar("Wcdes", None, device=device)

        # The engine's mass flow, as a multiple of its design value.
        self.reg_state("Wc", init=1.0)

    def system_requires(self) -> list[str]:
        """Flight speed, published by `Ambient`, to charge ram drag against."""
        return ["Vamb"]

    def _charge_ram_drag(self, W, system: dict[str, torch.Tensor]) -> None:
        """Compute ram drag, the momentum lost decelerating incoming air to engine conditions.

        Net thrust is gross thrust minus this term. `/1000` converts to kN,
        matching the nozzle's gross-thrust units. Summed rather than
        assigned, since an engine may have more than one inlet.
        """
        Vamb = system["Vamb"].reshape(-1, 1).to(self._dtype)
        self.RD = W.reshape(-1, 1) * Vamb / 1000.0
        system["RD"] = system.get("RD", self._tensor(0.0)) + self.RD

    def set_design_point(self, *, Wdes, PRdes):
        """Choose the inlet's design point. Run forward_design() to size it."""
        with torch.no_grad():
            for name, value in dict(Wdes=Wdes, PRdes=PRdes).items():
                getattr(self.design, name).copy_(self._tensor(value))

    def _check_prescribed_ready(self):
        for name in ["Wdes", "PRdes"]:
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{name}' not set.")

    def _check_design_ready(self):
        self._check_prescribed_ready()
        if torch.isnan(self.design.Wcdes).any():
            raise RuntimeError(
                f"{self.name}: derived design parameter 'Wcdes' not computed. "
                "Call forward_design() first."
            )

    def forward_design(self, gas, system: dict[str, torch.Tensor] | None = None):
        """Size the inlet. Records design flow in corrected form.

        Corrected flow is the reference the off-design pass works in, because
        it is the quantity that stays put when ambient conditions move.
        """
        system = system or {}

        self._check_prescribed_ready()

        self.PrintPerformance("Inlet Condition (DP)", gas)

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)

        Wdes = self.design.Wdes.to(self._dtype)
        PRdes = self.design.PRdes.to(self._dtype)

        correction = flow_correction_factor(T_in, P_in)
        Wcdes = Wdes * correction

        with torch.no_grad():
            self.design.Wcdes.copy_(Wcdes.reshape(()))

        self.Wc = Wcdes
        self.W = Wdes
        self.PR = PRdes

        self._charge_ram_drag(Wdes, system)

        P_out = P_in * PRdes
        # T, Y unchanged; mass flow becomes the prescribed design value.
        outlet_gas = gas.replace(P=P_out, W=Wdes.reshape(1, 1))

        self.PrintPerformance("Outlet Condition (DP)", outlet_gas)
        self.record_station_auto(outlet_gas, station=self.stationout)

        return outlet_gas

    def forward(self, gas, system: dict[str, torch.Tensor] | None = None):
        """Admit the flow value from the solver's current iterate."""
        self._check_design_ready()
        system = system or {}

        self.PrintPerformance("Inlet Condition", gas)

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)

        state_Wc = self.states.Wc
        Wcdes = self.design.Wcdes.to(self._dtype)
        PRdes = self.design.PRdes.to(self._dtype)

        # A Newton step can overshoot into zero or negative flow, which makes
        # the corrected-flow division below explode and takes the whole batch
        # with it. Clamping keeps a bad iterate recoverable.
        self.Wc = state_Wc * Wcdes
        min_Wc = 0.001 * Wcdes
        self.Wc = torch.where(self.Wc < min_Wc, min_Wc, self.Wc)

        # Back from corrected to physical: on a hot or high day the same
        # corrected flow is fewer actual kg/s, which is why thrust falls off.
        correction = flow_correction_factor(T_in, P_in)
        self.W = self.Wc / correction

        self._charge_ram_drag(self.W, system)

        self.PR = PRdes
        P_out = P_in * self.PR
        outlet_gas = gas.replace(P=P_out, W=self.W.reshape(-1, 1))

        self.PrintPerformance("Outlet Condition", outlet_gas)

        # No errors declared, but the engine expects the dict populated.
        self._set_errors()

        self.record_station_auto(outlet_gas, station=self.stationout)

        return outlet_gas
