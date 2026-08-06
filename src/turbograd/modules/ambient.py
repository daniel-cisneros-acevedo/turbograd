from __future__ import annotations

import torch
from typing import Dict, Optional

from .component import Component
from ..thermodynamics.gas_state import GasState


class Ambient(Component):
    """Builds the first GasState of the gas path from the operating point (Tsa, Psa, Mach).

    The only pure source component. Nothing feeds it, so it constructs the
    initial GasState directly rather than transforming an upstream one.
    Applies the static-to-total conversion. Everything downstream works in
    total conditions.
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

    def gas_ports(self) -> tuple[list[int], list[int]]:
        """Pure source, with no inlet and one outlet (the ambient station)."""
        return [], [self.station]

    def system_provides(self) -> list[str]:
        """Flight speed, which the inlet needs and no station carries."""
        return ["Vamb"]

    def forward(
        self,
        gas: Optional[GasState] = None,
        system: Dict[str, torch.Tensor] | None = None,
    ):
        """Build the chain's first GasState from Tsa, Psa and Mach.

        `gas` is always None - the signature matches every other component so
        the engine can call them all the same way.
        """
        if system is None:
            raise ValueError("Ambient.forward() requires a system dict with Tsa, Psa, Mach.")
        if "Yamb" not in system:
            raise ValueError("Ambient.forward() requires 'Yamb' in the system dict.")

        Tsa = self._tensor(system["Tsa"]).reshape(-1, 1)
        Psa = self._tensor(system["Psa"]).reshape(-1, 1)
        Mach = self._tensor(system["Mach"]).reshape(-1, 1)
        Yamb = self._tensor(system["Yamb"])  # (B, n_species)

        species = self.engine.species
        # The inlet sets mass flow, not the atmosphere.
        W = torch.zeros_like(Tsa)

        static = GasState(T=Tsa, P=Psa, Y=Yamb, W=W, species=species)

        # How fast the engine is actually moving through the air. Nothing on
        # the gas path needs it - total conditions already absorb the ram
        # effect - but the inlet charges ram drag against it, so publish it.
        # Read at static conditions, like gamma below.
        system["Vamb"] = Mach * static.sound_speed.to(self._dtype)

        # gamma is read at static conditions, before the ram rise is applied -
        # the convention GSPy uses, and the reason the two agree on Pta.
        if self.use_variable_gamma:
            cp = static.cp_mass.to(self._dtype)
            cv = static.cv_mass.to(self._dtype)
            gamma = (cp / torch.clamp(cv, min=1e-12)).reshape(-1, 1)
        else:
            gamma = self._tensor(self._gamma_const_value, (1, 1))

        # Isentropic ram rise. At Mach 0 tau is 1 and nothing changes; the
        # pressure exponent is steeper than the temperature one, which is why
        # a fast aircraft gains far more pressure than temperature.
        tau = 1.0 + 0.5 * (gamma - 1.0) * Mach**2
        Tta = Tsa * tau
        Pta = Psa * torch.pow(tau, gamma / (gamma - 1.0))

        total_gas = static.replace(T=Tta, P=Pta)  # Y, W unchanged

        self.record_station_auto(total_gas, station=self.station)

        return total_gas
