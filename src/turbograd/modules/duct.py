from __future__ import annotations

from typing import Optional

import torch

from .component import Component
from .corrections import flow_correction_factor


class Duct(Component):
    """Adiabatic duct. Passes gas through with a pressure loss.

    Adds no unknown or equation to the system. Temperature, composition,
    and mass flow are unchanged. Only pressure drops.

    Loss scales with the square of corrected flow (turbulent friction
    scaling). `PRdes`, measured at one point, fixes the constant for the
    whole curve.
    """

    def __init__(
        self,
        name: str,
        stationin: int,
        stationout: int,
        PRdes: float | None = None,
        debug: bool = False,
    ) -> None:
        super().__init__(name=name, stationin=stationin, stationout=stationout, debug=debug)

        device = self._infer_device()

        # Prescribed design parameter
        self.design.reg_scalar("PRdes", PRdes, device=device)

        # Derived design parameters (computed in forward_design)
        self.design.reg_scalar("Wdes", None, device=device)
        self.design.reg_scalar("Wcdes", None, device=device)

    def _check_prescribed_ready(self) -> None:
        if torch.isnan(self.design.PRdes).any():
            raise RuntimeError(f"{self.name}: prescribed design parameter 'PRdes' not set.")

    def _check_design_ready(self) -> None:
        self._check_prescribed_ready()
        for name in ("Wdes", "Wcdes"):
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{name}' not computed. "
                    "Call forward_design() first."
                )

    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Size the duct. Remembers the flow it was measured at, and applies PRdes."""
        system = system or {}
        self._check_prescribed_ready()

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Wdes = gas.W.to(self._dtype).reshape(())

        PRdes = self.design.PRdes.to(self._dtype)

        correction = flow_correction_factor(T_in, P_in)
        Wcdes = (Wdes * correction).reshape(())

        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)
            self.design.Wcdes.copy_(Wcdes)

        P_out = P_in * PRdes
        outlet_gas = gas.replace(P=P_out)  # T, Y, W unchanged (adiabatic, no bleed)

        self.record_station_auto(outlet_gas, station=self.stationout)
        return outlet_gas

    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Charge pressure loss for the flow actually passing through."""
        system = system or {}
        self._check_design_ready()

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)

        PRdes = self.design.PRdes.to(self._dtype)
        Wcdes = self.design.Wcdes.to(self._dtype)

        correction = flow_correction_factor(T_in, P_in)
        Wc = gas.W.to(self._dtype) * correction

        # Fractional loss at design, rescaled by (flow / design flow)^2. At
        # design the ratio is 1 and this reproduces PRdes exactly.
        dPrel_des = 1.0 - PRdes
        dPrel = dPrel_des * (Wc / Wcdes) ** 2
        P_out = P_in * (1.0 - dPrel)

        outlet_gas = gas.replace(P=P_out)  # T, Y, W unchanged (adiabatic, no bleed)

        # No errors declared, but the engine expects the dict populated.
        self._set_errors()

        self.record_station_auto(outlet_gas, station=self.stationout)
        return outlet_gas
