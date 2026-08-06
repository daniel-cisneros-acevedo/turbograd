from __future__ import annotations

from typing import Optional

import torch

from .component import Component
from .corrections import rotor_speed_correction_factor
from ..thermodynamics import properties as props
from ..thermodynamics.gas import solve_T_at_P
from ..thermodynamics.gas_state import GasState


class Turbomachinery(Component):
    """Shared base for compressor, fan and turbine.

    All three combine a shaft, a performance map, and gas-state transforms.
    Each looks up component behavior (flow, pressure ratio, efficiency)
    from a performance map at the current speed and operating point, then
    applies it to the gas as an isentropic change corrected for efficiency
    (`_compression` / `_expansion`).

    Compression and expansion apply the efficiency correction in opposite
    directions. See `_compression`.
    """

    def _init_turbomachinery(
        self,
        turbomap,
        shaft_nr: int = 1,
        trainable_map: bool = False,
    ) -> None:
        """Shared setup for shaft attachment, map, and beta state."""
        self.shaft_nr = int(shaft_nr)
        self._shaft = None

        if not isinstance(turbomap, torch.nn.Module):
            raise TypeError(
                f"{self.name}: map must be an nn.Module with "
                f"forward(x:[N,2]) -> y:[N,3] in physical units (Nc,beta) -> (Wc,PR,Eta)."
            )
        self.map_model = turbomap

        # A map is usually measured hardware, held fixed unless the caller
        # opts in to training it - the case of learning the hardware itself
        # from data. A caller wanting a trainable "how far has this machine
        # drifted" handle wraps turbomap in helpers.adaptive_map.AdaptiveMap
        # before passing it here; this class creates no parameters of its own.
        for parameter in self.map_model.parameters():
            parameter.requires_grad_(trainable_map)

        # Where on the map this machine is running: the solver's unknown.
        self.reg_state("beta", init=1.0)

    @property
    def shaft(self):
        if self._shaft is None:
            raise RuntimeError(
                f"{self.name}: shaft not set. Add component to engine first."
            )
        return self._shaft

    def _attach_to_shaft(self, shaft) -> None:
        self._shaft = shaft
        shaft.add_component(self.name)

    def _evaluate_map(self, Ncmap: torch.Tensor, betamap: torch.Tensor, map_model=None):
        """Ask the performance map what the hardware does at (Ncmap, betamap).

        Returns raw map-space `(wcmap, prmap, etamap)`, each (N, 1) - flow,
        pressure ratio and efficiency in the map's own units, before
        `_scale_map_outputs` puts them in this engine's.

        `map_model` selects among several maps on one component (the fan
        reads a core and a duct map). The default is the single map given
        to `_init_turbomachinery`.
        """
        chosen_map = map_model if map_model is not None else self.map_model
        map_coordinates = torch.cat(
            [Ncmap.reshape(-1, 1), betamap.reshape(-1, 1)], dim=-1
        )
        map_outputs = chosen_map(map_coordinates)
        return map_outputs[:, 0:1], map_outputs[:, 1:2], map_outputs[:, 2:3]

    def _compression(self, gas: GasState, P_out: torch.Tensor, Eta: torch.Tensor):
        """Raise the gas to P_out across a real (irreversible) compressor.

        Two-step calculation. An isentropic compression to P_out gives the
        ideal enthalpy rise. Dividing by efficiency gives the actual
        (larger) enthalpy rise, since a real compressor requires more work
        than ideal. The result is inverted back to a temperature.

        Contrast `_expansion`, where efficiency multiplies rather than
        divides. A compressor requires extra work in, while a turbine
        yields less work out, so the two corrections are not
        interchangeable.

        Returns the outlet gas plus `h_in`/`h_out`. Callers use these for
        shaft power, W * (h_out - h_in).
        """
        h_in = gas.enthalpy_mass.to(self._dtype)
        s_in = gas.entropy_mass.to(self._dtype)
        T_in = gas.T.to(self._dtype)

        # Constant entropy: the ideal machine.
        T_isentropic = solve_T_at_P(
            T_in, P_out, gas.Y, gas.species, s_in,
            mode="entropy", n_iter=10,
        )
        h_isentropic = props.enthalpy_mass(T_isentropic, gas.Y, gas.species)
        h_out_target = h_in + (h_isentropic - h_in) / Eta

        T_out = solve_T_at_P(
            T_in, P_out, gas.Y, gas.species, h_out_target,
            mode="enthalpy", n_iter=10,
        )
        outlet_gas = gas.replace(T=T_out, P=P_out.reshape(-1, 1))
        return outlet_gas, h_in, outlet_gas.enthalpy_mass

    def _expansion(self, gas: GasState, P_out: torch.Tensor, Eta: torch.Tensor):
        """Drop the gas to P_out across a real (irreversible) turbine.

        Same two steps as `_compression`, with the efficiency applied the
        other way. A real turbine extracts only a fraction of the ideal
        enthalpy drop, so it multiplies rather than divides.
        """
        h_in = gas.enthalpy_mass.to(self._dtype)
        s_in = gas.entropy_mass.to(self._dtype)
        T_in = gas.T.to(self._dtype)

        T_isentropic = solve_T_at_P(
            T_in, P_out, gas.Y, gas.species, s_in,
            mode="entropy", n_iter=10,
        )
        h_isentropic = props.enthalpy_mass(T_isentropic, gas.Y, gas.species).to(self._dtype)
        h_out_target = h_in - Eta * (h_in - h_isentropic)

        T_out = solve_T_at_P(
            T_in, P_out, gas.Y, gas.species, h_out_target,
            mode="enthalpy", n_iter=10,
        )
        outlet_gas = gas.replace(T=T_out, P=P_out.reshape(-1, 1))
        return outlet_gas, h_in, outlet_gas.enthalpy_mass.to(self._dtype)

    def _compute_map_coordinates(self, state_N, state_beta):
        """Convert the solver's two normalized unknowns into a map lookup point.

        The states are normalised against design, so `state_N = 1.0` is
        design speed. Two steps follow. First, physical N is divided by
        `rotor_speed_correction_factor(T_in)` to get corrected speed (see
        `corrections.py`). Second, `SFmap_Nc` rescales this engine's
        corrected speed onto the axis of the specific map being read, since
        the map may be measured on a differently sized machine.
        """
        Ndes = self.design.Ndes.to(self._dtype)
        Ncdes = self.design.Ncdes.to(self._dtype)
        Ncmapdes = self.design.Ncmapdes.to(self._dtype)
        betamapdes = self.design.betamapdes.to(self._dtype)

        SFmap_Nc = Ncdes / Ncmapdes

        self.N = Ndes * state_N
        self.Nc = self.N / rotor_speed_correction_factor(self._T_in)
        self.Ncmap = self.Nc / SFmap_Nc
        self.betamap = betamapdes * state_beta

        return self.Ncmap.reshape(-1, 1), self.betamap.reshape(-1, 1)

    def _scale_map_outputs(self, wcmap, prmap, etamap):
        """Convert map-space outputs into this engine's physical values.

        `SFmap_*` is geometry, fixed when the engine was sized so the map
        reproduces the design point exactly. A caller wanting a trainable
        health scalar on top of this wraps its map in
        `helpers.adaptive_map.AdaptiveMap`. `wcmap`/`prmap`/`etamap` already
        carry that adjustment by the time they reach here, so this method
        itself has nothing to train.

        Pressure ratio scales on `PR - 1`, not `PR`. The quantity that
        scales with the machine is how much it compresses, and PR = 1
        (doing nothing) must stay PR = 1 under any scaling.
        """
        SFmap_Wc = self.design.SFmap_Wc.to(self._dtype)
        SFmap_PR = self.design.SFmap_PR.to(self._dtype)
        SFmap_Eta = self.design.SFmap_Eta.to(self._dtype)

        self.Wc = SFmap_Wc * wcmap
        self.PR = SFmap_PR * (prmap - 1.0) + 1.0
        self.Eta = SFmap_Eta * etamap
