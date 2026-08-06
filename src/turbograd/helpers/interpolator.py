"""Smooth, differentiable lookups for the 2-D performance tables the engine reads,
such as a compressor map's flow, pressure-ratio, and efficiency curves. A cubic
spline gives a smooth value between grid points, computed in PyTorch so gradients
can flow through it.

``TorchCubicSplineMapInterpolator2D`` reads one or more tables that share a
grid, such as a map's flow, pressure-ratio, and efficiency tables together,
matching scipy's cubic ``RegularGridInterpolator``. Several tables share the
expensive lookup step (finding where a query point sits on the grid) across
all of them, instead of repeating it per table.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import make_interp_spline


# ── B-spline helpers ─────────────────────────────────────────────────

def _find_spans(t: torch.Tensor, x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Find which knot span in ``t`` each query point in ``x`` falls into.

    A cubic spline is stitched together from local polynomial pieces; this
    locates which piece a query point belongs to, before its weights are
    computed.
    """
    m = t.shape[0]
    mu = torch.searchsorted(t, x.contiguous(), right=True) - 1
    return mu.clamp(k, m - k - 2)


def _bspline_basis(t: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Compute how much each of the 4 nearby grid points contributes to the spline value at each point in ``x``.

    Uses the Cox-de Boor recursion, written with plain tensor operations
    instead of in-place updates, so the computation stays differentiable.
    """
    basis = [torch.ones(x.shape[0], dtype=x.dtype, device=x.device)]
    left_arr: list[torch.Tensor] = []
    right_arr: list[torch.Tensor] = []

    for j in range(1, k + 1):
        left_arr.append(x - t[mu + 1 - j])
        right_arr.append(t[mu + j] - x)

        saved = torch.zeros_like(x)
        new_basis: list[torch.Tensor] = []
        for r in range(j):
            rv = right_arr[r]
            lv = left_arr[j - 1 - r]
            temp = basis[r] / (rv + lv)
            new_basis.append(saved + rv * temp)
            saved = lv * temp
        new_basis.append(saved)
        basis = new_basis

    return torch.stack(basis, dim=1)


def _tensor_product_spline_coefficients(x: np.ndarray, y: np.ndarray, values: np.ndarray):
    """Fit a 2-D cubic spline to one table, by fitting 1-D splines along each axis in turn.

    This setup runs once, when an interpolator is built, using scipy's
    spline fitter. It keeps only the knot positions and coefficients that
    the fast PyTorch evaluation code needs at query time. Because the
    knots depend only on the grid, not the values, tables sharing a grid
    always get identical knots — the reason several tables can be
    evaluated together without repeating this step.
    """
    nx, ny = values.shape

    C1 = np.empty_like(values)
    tx = None
    for j in range(ny):
        spl = make_interp_spline(x, values[:, j], k=3)
        C1[:, j] = spl.c.ravel()
        if tx is None:
            tx = spl.t.copy()

    C = np.empty_like(values)
    ty = None
    for i in range(nx):
        spl = make_interp_spline(y, C1[i, :], k=3)
        C[i, :] = spl.c.ravel()
        if ty is None:
            ty = spl.t.copy()

    return tx, ty, C


# ── Multi-output cubic B-spline interpolator ────────────────────────

class TorchCubicSplineMapInterpolator2D(nn.Module):
    """Reads one or more performance-map tables that share a grid, in one pass.

    A compressor map's flow, pressure-ratio, and efficiency tables (or flow
    and efficiency, for a turbine) sit on one grid and are queried together.
    Locating a query point on the grid is the expensive step, so this class
    does it once per query and reuses it for every table. ``planes`` lists
    the tables to read, in output order.

    Every call also records whether a query landed outside the table's
    measured region — see :meth:`oob_report`.
    """

    def __init__(self, points, planes: Mapping[str, "np.ndarray"], axis_names: Optional[tuple] = None):
        super().__init__()
        x, y = points
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        self.plane_names = tuple(planes.keys())
        if not self.plane_names:
            raise ValueError("TorchCubicSplineMapInterpolator2D needs at least one plane.")

        tx = ty = None
        C_planes = []
        for name, values in planes.items():
            values = np.asarray(values, dtype=np.float64)
            tx_k, ty_k, C_k = _tensor_product_spline_coefficients(x, y, values)
            if tx is None:
                tx, ty = tx_k, ty_k
            elif not (np.array_equal(tx, tx_k) and np.array_equal(ty, ty_k)):
                # Not-a-knot placement is a function of (x, y) alone (see
                # `_tensor_product_spline_coefficients`), so this can only
                # happen if a caller passed planes on different grids —
                # a construction bug, not a data issue to interpolate past.
                raise ValueError(
                    f"plane {name!r} produced different knots than "
                    f"{self.plane_names[0]!r}; all planes must share one (x, y) grid."
                )
            C_planes.append(C_k)

        # Stacked last so the gather below (fancy-indexing the first two
        # dims) leaves the plane axis as a trailing, untouched dimension.
        C = np.stack(C_planes, axis=-1)
        self.register_buffer("tx", torch.from_numpy(tx))
        self.register_buffer("ty", torch.from_numpy(ty))
        self.register_buffer("C", torch.from_numpy(C))

        self.register_buffer("x_min", torch.tensor(float(x.min())))
        self.register_buffer("x_max", torch.tensor(float(x.max())))
        self.register_buffer("y_min", torch.tensor(float(y.min())))
        self.register_buffer("y_max", torch.tensor(float(y.max())))

        self._axis_names = tuple(axis_names) if axis_names is not None else ("axis0", "axis1")
        self._last_oob_mask: Optional[torch.Tensor] = None

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        """Evaluate every plane at the same query points.

        Parameters
        ----------
        xi : Tensor, shape ``(N, 2)``

        Returns
        -------
        Tensor, shape ``(N, len(plane_names))``, columns in ``plane_names`` order.
        """
        xq, yq = xi[:, 0], xi[:, 1]

        with torch.no_grad():
            self._last_oob_mask = (
                (xq < self.x_min) | (xq > self.x_max)
                | (yq < self.y_min) | (yq > self.y_max)
            )

        mu_x = _find_spans(self.tx, xq)
        mu_y = _find_spans(self.ty, yq)
        Bx = _bspline_basis(self.tx, xq, mu_x)
        By = _bspline_basis(self.ty, yq, mu_y)

        offset = torch.arange(4, device=xq.device)
        ix = (mu_x - 3).unsqueeze(-1) + offset
        iy = (mu_y - 3).unsqueeze(-1) + offset
        # C has shape (nx, ny, n_planes); ix/iy fancy-index the first two
        # dims to (N, 4, 4) and leave the plane axis trailing untouched.
        Cblk = self.C[ix.unsqueeze(-1), iy.unsqueeze(-2)]
        return torch.einsum("nabo,na,nb->no", Cblk, Bx, By)

    def oob_report(self) -> Optional[str]:
        """Describe any out-of-domain queries from the most recent :meth:`forward` call.

        Returns ``None`` if nothing has been queried yet, or if the last
        query stayed fully inside the shared domain, so a caller can write
        ``if report := interp.oob_report():``. Names every plane this
        interpolator holds, since a query out of domain for one plane is
        out of domain for all of them. Triggers one ``.item()`` host sync,
        so call it sparingly — once after a solve settles, never inside
        the Newton loop.
        """
        if self._last_oob_mask is None:
            return None
        n_oob = int(self._last_oob_mask.sum().item())
        if n_oob == 0:
            return None
        total = self._last_oob_mask.numel()
        ax0, ax1 = self._axis_names
        planes = ", ".join(self.plane_names)
        return (
            f"{n_oob}/{total} samples outside domain ({planes}) "
            f"{ax0}=[{self.x_min.item():.6g}, {self.x_max.item():.6g}] "
            f"{ax1}=[{self.y_min.item():.6g}, {self.y_max.item():.6g}]"
        )
