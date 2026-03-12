from __future__ import annotations

import torch
from typing import Dict

from .component import Component


class Ambient(Component):
    """Computes stagnation properties from static ambient (Tsa, Psa, Mach).

    No solver states or conservation errors. Typically the first component
    in the execution chain.
    """

    def __init__(
        self,
        name: str,
        station: int,
        debug: bool = False,
        use_variable_gamma: bool = True,
        gamma_const: float = 1.4,
    ):
        super().__init__(name=name, stationin=station, stationout=station, debug=debug)

        self.station = int(station)
        self.use_variable_gamma = bool(use_variable_gamma)
        self._gamma_const_value = float(gamma_const)


    # -------------------------
    # Boundary conditions
    # -------------------------
    def forward(
        self,
        gas,
        system: Dict[str, torch.Tensor] | None = None,
    ):
        """Set stagnation boundary conditions from Tsa, Psa, Mach in system dict."""
        if system is None:
            raise ValueError("Ambient.forward() requires a system dict with Tsa, Psa, Mach.")

        Tsa = self._tensor(system["Tsa"], (1, 1))
        Psa = self._tensor(system["Psa"], (1, 1))
        Mach = self._tensor(system["Mach"], (1, 1))

        # Get ambient composition from system dict, or fall back to current gas composition
        Yamb = system.get("Yamb", gas.Y)  # (1, n_species)

        # Initialize mass flow
        gas.mass_flow = self._zeros(1, 1)

        # Set static ambient state
        TPY_static = torch.cat([Tsa, Psa, Yamb], dim=1)
        gas.set_states(TPY_static)

        a_sa = gas.sound_speed.to(self._dtype)
        V    = Mach * a_sa

        if self.use_variable_gamma:
            cp = gas.cp_mass.to(self._dtype)
            cv = gas.cv_mass.to(self._dtype)
            gamma = cp / torch.clamp(cv, min=1e-12)
        else:
            gamma = self._tensor(self._gamma_const_value, (1, 1))

        tau = 1.0 + 0.5 * (gamma - 1.0) * Mach**2
        Tta = Tsa * tau
        Pta = Psa * torch.pow(tau, gamma / (gamma - 1.0))

        # Update gas state
        TPY_total = torch.cat([Tta, Pta, Yamb], dim=1)
        gas.set_states(TPY_total)

        # Logging (total state at station 0)
        self.log_station_auto(gas, self.station)

        return gas
