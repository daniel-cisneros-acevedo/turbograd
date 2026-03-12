from __future__ import annotations

from typing import Optional

import torch

from .component import Component, error
from .corrections import (
    flow_correction_factor,
    rotor_speed_correction_factor,
)


class Turbomachinery(Component):
    """Abstract base for shaft-connected, map-based components."""

    def _init_turbomachinery(
        self,
        turbomap,
        shaft_nr: int = 1,
        trainable_map: bool = False,
    ) -> None:
        """Shared init: shaft, map, adaptation scalars, beta state."""
        # Shaft assignment
        self.shaft_nr = int(shaft_nr)
        self._shaft = None

        # Map must be an nn.Module: forward(x:[N,2]) -> y:[N,3]
        if not isinstance(turbomap, torch.nn.Module):
            raise TypeError(
                f"{self.name}: map must be an nn.Module with "
                f"forward(x:[N,2]) -> y:[N,3] in physical units (Nc,beta) -> (Wc,PR,Eta)."
            )
        self.map_model = turbomap
        self._map_fn = turbomap

        for p in self.map_model.parameters():
            p.requires_grad_(trainable_map)

        dev = self._infer_device()

        # Adaptation scalars (OD calibration knobs, default = 1.0)
        self.adapt_wc = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64, device=dev))
        self.adapt_pr = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64, device=dev))
        self.adapt_eta = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64, device=dev))

        # Solver state: N comes from shaft, only beta is owned here
        self.reg_state("beta", init=1.0)

    # -------------------------
    # Shaft access
    # -------------------------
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

    # -------------------------
    # Mass-flow error (shared by all turbomachinery)
    # -------------------------
    @error("W_error")
    def _W_error(self) -> torch.Tensor:
        return (self.W - self._upstream_W) / self.design.Wdes

    # -------------------------
    # Map evaluation (overridable for e.g. scipy verification)
    # -------------------------
    def _evaluate_map(self, Ncmap: torch.Tensor, betamap: torch.Tensor):
        """
        Evaluate performance map at given coordinates.

        Returns
        -------
        wcmap, prmap, etamap : tuple of Tensor, each shape (N, 1)
        """
        x = torch.cat([Ncmap.reshape(-1, 1), betamap.reshape(-1, 1)], dim=-1)
        y = self._map_fn(x)
        return y[:, 0:1], y[:, 1:2], y[:, 2:3]

    # -------------------------
    # Shared off-design sub-steps
    # -------------------------
    def _compute_map_coordinates(self, state_N, state_beta):
        """Compute physical and map-space speed / beta from solver states."""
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
        """Apply design scaling factors and adaptation parameters to raw map outputs."""
        SFmap_Wc = self.design.SFmap_Wc.to(self._dtype)
        SFmap_PR = self.design.SFmap_PR.to(self._dtype)
        SFmap_Eta = self.design.SFmap_Eta.to(self._dtype)

        self.Wc = SFmap_Wc * wcmap * self.adapt_wc
        self.PR = SFmap_PR * (prmap - 1.0) * self.adapt_pr + 1.0
        self.Eta = SFmap_Eta * etamap * self.adapt_eta
