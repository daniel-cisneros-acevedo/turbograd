"""Plot component performance maps and overlay solved operating points.

Everything is drawn in *map coordinates* - the raw ``(Wc, PR)`` values
stored in the JSON grid, before design-point scaling factors and
adaptation scalars are applied.  Solved operating points are placed by
evaluating the same ``ComponentMap`` at the converged ``(Ncmap,
betamap)`` coordinates that the engine logs per station (columns
``Ncmap{n}`` / ``betamap{n}`` in ``BatchResult.to_dataframe()["thermo"]``
when ``capture_full=True``), so a point lands exactly where the solver
read the map.

Typical use::

    from turbograd.helpers.map_plotting import plot_map, overlay_points

    ax = plot_map(comp_map)
    overlay_points(comp_map, df["Ncmap3"], df["betamap3"],
                   ax=ax, c=df["Mach"], cmap="viridis")
"""

from __future__ import annotations

import numpy as np
import torch

from .component_map import ComponentMap


def _map_grids(component_map: ComponentMap):
    """Return (nc, beta, wc, pr, eta) as numpy arrays; wc/pr/eta are (n_nc, n_beta)."""
    nc = component_map.nc_axis.cpu().numpy()
    beta = component_map.beta_axis.cpu().numpy()
    wc = component_map.wc_grid.cpu().numpy()
    eta = component_map.eta_grid.cpu().numpy()
    if component_map.map_type == "turbine":
        pr_row = (component_map.pr_min + component_map.beta_axis * (component_map.pr_max - component_map.pr_min)).cpu().numpy()
        pr = np.broadcast_to(pr_row, wc.shape)
    else:
        pr = component_map.pr_grid.cpu().numpy()
    return nc, beta, wc, pr, eta


def plot_map(
    component_map: ComponentMap,
    *,
    ax=None,
    show_eta: bool = True,
    show_surge: bool = True,
    label_speedlines: bool = True,
    speedline_kwargs: dict | None = None,
):
    """Draw speedlines (and optionally eta contours / surge line) of a map.

    Parameters
    ----------
    component_map : ComponentMap
        The map module to draw (compressor, fan, or turbine type).
    ax : matplotlib Axes, optional
        Target axes; a new figure is created when omitted.
    show_eta : bool
        Overlay isentropic-efficiency contours.
    show_surge : bool
        Draw the surge line when the map JSON provided one.
    label_speedlines : bool
        Annotate each speedline with its map Nc value.

    Returns
    -------
    matplotlib Axes
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    nc, _, wc, pr, eta = _map_grids(component_map)

    sl_kw = {"color": "0.45", "lw": 1.2}
    if speedline_kwargs:
        sl_kw.update(speedline_kwargs)
    for i in range(len(nc)):
        ax.plot(wc[i, :], pr[i, :], **sl_kw)
        if label_speedlines:
            ax.annotate(
                f"{nc[i]:.2f}", (wc[i, -1], pr[i, -1]),
                fontsize=7, color="0.45",
                xytext=(3, -6), textcoords="offset points",
            )

    if show_eta:
        cs = ax.contour(
            wc, pr, eta,
            levels=8, colors="tab:blue", linewidths=0.6, alpha=0.55,
        )
        ax.clabel(cs, fontsize=6, fmt="%.2f")

    if show_surge and getattr(component_map, "surge_wc", None) is not None:
        ax.plot(
            component_map.surge_wc.cpu().numpy(), component_map.surge_pr.cpu().numpy(),
            color="tab:red", lw=1.5, ls="--", label="surge line",
        )

    ax.set_xlabel("corrected mass flow (map units)")
    ax.set_ylabel("pressure ratio (map units)")
    ax.set_title(f"{component_map.map_type} map")
    return ax


def overlay_points(
    component_map: ComponentMap,
    ncmap,
    betamap,
    *,
    ax,
    **scatter_kwargs,
):
    """Scatter solved operating points onto a map drawn by :func:`plot_map`.

    ``ncmap`` / ``betamap`` are the converged map coordinates logged by the
    engine (e.g. dataframe columns ``Ncmap3`` / ``betamap3``).  They are
    pushed through ``component_map`` itself, so points land exactly where the solver
    evaluated the map.

    Returns
    -------
    (wc, pr) : tuple of numpy arrays
        The map-coordinate positions of the scattered points.
    """
    ncmap_t = torch.as_tensor(np.asarray(ncmap), dtype=torch.float64).reshape(-1, 1)
    betamap_t = torch.as_tensor(np.asarray(betamap), dtype=torch.float64).reshape(-1, 1)
    with torch.no_grad():
        out = component_map(torch.cat([ncmap_t, betamap_t], dim=-1))
    wc = out[:, 0].cpu().numpy()
    pr = out[:, 1].cpu().numpy()

    colorbar_label = scatter_kwargs.pop("colorbar_label", None)
    kw = {"s": 18, "zorder": 3}
    kw.update(scatter_kwargs)
    sc = ax.scatter(wc, pr, **kw)
    if colorbar_label is not None:
        ax.figure.colorbar(sc, ax=ax, label=colorbar_label)
    return wc, pr
