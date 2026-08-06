"""An opt-in wrapper for adding health scalars to a map.

Compressor/Turbine/Fan never create adaptation parameters themselves - a
component's map is whatever `nn.Module` it is handed, unmodified. Wrap a map
in this class to get a "how far has this drifted" handle on it, instead:

    turbomap = AdaptiveMap(ComponentMap(json_path, map_type="compressor"))
    engine.add(Compressor(name="compressor", turbomap=turbomap, ...))

The scalars work as trainable parameters, or per call via `override()`,
applied before the component's own `SFmap_*` scaling, so a wrapped map at
1.0 reproduces the unwrapped one exactly.

Set health after sizing: `run_design_point()` absorbs whatever scaling is
in place at the time, so health applied earlier cancels out.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn


class AdaptiveMap(nn.Module):
    """Wraps a map with `adapt_wc` (flow capacity) and `adapt_eta` (efficiency)."""

    def __init__(
        self,
        base_map: nn.Module,
        adapt_wc: float = 1.0,
        adapt_eta: float = 1.0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if not isinstance(base_map, nn.Module):
            raise TypeError("base_map must be an nn.Module.")
        self.base_map = base_map
        self.adapt_wc = nn.Parameter(torch.tensor(adapt_wc, dtype=dtype))
        self.adapt_eta = nn.Parameter(torch.tensor(adapt_eta, dtype=dtype))
        # Per-call scratch, so not a buffer: registering it would put it in
        # state_dict() and drag it through .to().
        self._override: Optional[tuple] = None

    @contextmanager
    def override(self, wc=None, eta=None):
        """Use these values instead of the parameters, for the duration of a solve.

        Accepts anything broadcastable against the map output, including a
        tensor carrying a gradient - which is what makes health an input
        rather than state.
        """
        previous = self._override
        self._override = (wc, eta)
        try:
            yield
        finally:
            self._override = previous

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wc, pr, eta = self.base_map(x).unbind(dim=-1)
        override_wc, override_eta = self._override or (None, None)
        wc = wc * (self.adapt_wc if override_wc is None else override_wc)
        eta = eta * (self.adapt_eta if override_eta is None else override_eta)
        return torch.stack([wc, pr, eta], dim=-1)
