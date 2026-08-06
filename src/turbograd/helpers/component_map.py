"""Measured hardware, as a differentiable lookup: `(Nc, beta) -> (Wc, PR, Eta)`.
Every turbomachine here owns one, tabulated from what a real machine does.

Beta, not pressure ratio, is the solver's unknown, because speed lines
fold over near surge, where pressure ratio can't separate two flows.
Beta runs along each speed line instead, naming one point per `(Nc, beta)`
pair. A turbine's flow chokes instead, so its map uses PR directly
between `pr_min` and `pr_max`.

Expected JSON keys: `nc`, `beta`, `wc`, `eta`, `pr` (or `pr_min`/`pr_max`
for a turbine).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .interpolator import TorchCubicSplineMapInterpolator2D
from .map_format import read_map


class ComponentMap(nn.Module):
    """One machine's measured map, interpolated differentiably.

    An `nn.Module` rather than a plain function for two reasons: the engine
    moves it with `.to(device)` like everything else, and its interpolation
    weights are parameters, so a map can be *trained* against data instead of
    read from a file (`trainable_map=True` on the component).

    Parameters
    ----------
    path : str or Path
        Path to a `.json` map file, or a legacy `.map` one.
    map_type : str, optional
        ``"compressor"`` (default) or ``"turbine"``; see the module docstring
        for why the two are shaped differently.
    """

    def __init__(self, path: str | Path, map_type: str = "compressor"):
        super().__init__()
        data = read_map(path)
        self.map_type = map_type

        nc = np.asarray(data["nc"], dtype=np.float64)
        beta = np.asarray(data["beta"], dtype=np.float64)
        wc = np.asarray(data["wc"], dtype=np.float64)
        eta = np.asarray(data["eta"], dtype=np.float64)

        # The raw grids are kept alongside the interpolators so the map can be
        # plotted, and a working line drawn over it, without going back to the
        # JSON to find out what was measured.
        self.register_buffer("nc_axis", torch.from_numpy(nc.copy()))
        self.register_buffer("beta_axis", torch.from_numpy(beta.copy()))
        self.register_buffer("wc_grid", torch.from_numpy(wc.copy()))
        self.register_buffer("eta_grid", torch.from_numpy(eta.copy()))
        # Optional: the surge line, the boundary past which the compressor
        # stalls. Not used in the solve - it is a limit to plot against and
        # check a working line for, not a constraint imposed on the physics.
        if "surge_wc" in data and "surge_pr" in data:
            self.register_buffer(
                "surge_wc", torch.tensor(data["surge_wc"], dtype=torch.float64),
            )
            self.register_buffer(
                "surge_pr", torch.tensor(data["surge_pr"], dtype=torch.float64),
            )

        # One shared span/basis computation for every table on this grid
        # (see TorchCubicSplineMapInterpolator2D) - a turbine map carries no
        # PR table (module docstring), so it has two planes where a
        # compressor has three.
        planes = {"wc": wc, "eta": eta}

        if map_type == "turbine":
            self.register_buffer(
                "pr_min", torch.tensor(data["pr_min"], dtype=torch.float64),
            )
            self.register_buffer(
                "pr_max", torch.tensor(data["pr_max"], dtype=torch.float64),
            )
        else:
            pr = np.asarray(data["pr"], dtype=np.float64)
            self.register_buffer("pr_grid", torch.from_numpy(pr.copy()))
            planes["pr"] = pr

        self._interp = TorchCubicSplineMapInterpolator2D((nc, beta), planes, axis_names=("Nc", "beta"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Read the map at `(Nc, beta)`, returning `(Wc, PR, Eta)`.

        Both shapes are `(N, ...)`: one row per operating point.
        """
        out = self._interp(x)
        wc, eta = out[:, 0], out[:, 1]

        if self.map_type == "turbine":
            # Straight line rather than a lookup - see the module docstring.
            pr = self.pr_min + x[:, 1] * (self.pr_max - self.pr_min)
        else:
            pr = out[:, 2]

        return torch.stack([wc, pr, eta], dim=-1)

    @property
    def plane_names(self) -> tuple:
        """Output column order of the underlying fused interpolator."""
        return self._interp.plane_names
