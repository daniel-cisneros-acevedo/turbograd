"""Draws the engine: the schematic an aeroengine engineer would sketch.

Turns a `ChainTopology` into the familiar cross-section - intake, spools,
combustor, nozzle - annotated with each component's solver states below and
its physics errors above.

That annotation is the point. Seeing the unknowns and the equations attached
to the hardware they belong to is the fastest way to understand why the
engine's system is square, and where a new component would have to add both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.axes import Axes

from ..core.naming import is_shaft_owner, shaft_number_from_owner

if TYPE_CHECKING:
    from .topology import ChainTopology, ComponentNode


# Shape dimensions (relative units)
COMP_WIDTH = 0.83
COMP_HEIGHT = 0.8
COMP_TAPER = 0.2  # amount of height reduction for trapezoids
COMP_SPACING = 0.05  # spacing between components
COMBUSTOR_GAP = 0.1  # extra spacing on each side of the combustor (shaft visibility)

# Colors
COLOR_COMPONENT = "white"
COLOR_EDGE = "black"
COLOR_INPUT = "#90EE90"  # light green
COLOR_STATE = "#FF9999"  # light red
COLOR_ERROR = "#FFB366"  # orange
COLOR_STATION = "white"
COLOR_SHAFT = "black"

# Layout
Y_CENTER = 0.5
Y_INPUT_OFFSET = 0.6
Y_STATE_OFFSET = 0.55
Y_ERROR_OFFSET = 0.4
Y_STATION_OFFSET = -0.4

# Font sizes
SENSOR_FONTSIZE = 12  # fontsize for errors, states, stations


def _get_shape_vertices(
    kind: str, x_left: float, x_right: float, y_center: float, height: float
) -> list[tuple[float, float]]:
    """
    Get polygon vertices for a component shape.

    Returns vertices in order: bottom-left, top-left, top-right, bottom-right.
    """
    half_h = height / 2
    taper = COMP_TAPER * height

    if kind == "inlet":
        # Expands: small left, large right
        return [
            (x_left, y_center - half_h + taper),
            (x_left, y_center + half_h - taper),
            (x_right, y_center + half_h),
            (x_right, y_center - half_h),
        ]
    elif kind == "compressor":
        # Contracts: large left, small right
        return [
            (x_left, y_center - half_h),
            (x_left, y_center + half_h),
            (x_right, y_center + half_h - taper),
            (x_right, y_center - half_h + taper),
        ]
    elif kind == "combustor":
        # Rectangle matching tapered neighbor heights
        return [
            (x_left, y_center - half_h + taper),
            (x_left, y_center + half_h - taper),
            (x_right, y_center + half_h - taper),
            (x_right, y_center - half_h + taper),
        ]
    elif kind == "turbine":
        # Expands: small left, large right
        return [
            (x_left, y_center - half_h + taper),
            (x_left, y_center + half_h - taper),
            (x_right, y_center + half_h),
            (x_right, y_center - half_h),
        ]
    elif kind == "exhaust":
        # Contracts: large left, small right
        return [
            (x_left, y_center - half_h),
            (x_left, y_center + half_h),
            (x_right, y_center + half_h - taper),
            (x_right, y_center - half_h + taper),
        ]
    else:
        # Rectangle (ambient, unknown)
        return [
            (x_left, y_center - half_h),
            (x_left, y_center + half_h),
            (x_right, y_center + half_h),
            (x_right, y_center - half_h),
        ]


def _draw_component(
    ax: Axes,
    node: "ComponentNode",
    x_left: float,
    x_right: float,
    y_center: float,
    height: float,
    show_label: bool = True,
    label_fontsize: int = 10,
) -> None:
    """Draw a single component shape."""
    vertices = _get_shape_vertices(node.kind, x_left, x_right, y_center, height)
    polygon = mpatches.Polygon(
        vertices,
        closed=True,
        facecolor=COLOR_COMPONENT,
        edgecolor=COLOR_EDGE,
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(polygon)

    if show_label:
        label = node.kind.capitalize()
        if label == "Combustor":
            label = "Comb"
        elif label == "Compressor":
            label = "Comp"
        elif label == "Turbine":
            label = "Turb"

        x_center = (x_left + x_right) / 2
        ax.text(
            x_center,
            y_center,
            label,
            ha="center",
            va="center",
            fontsize=label_fontsize,
            fontweight="bold",
        )


def _draw_circle_label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    radius: float = 0.12,
    fontsize: int = 10,
    use_math: bool = False,
) -> None:
    """Draw a circle with a label inside."""
    circle = mpatches.Circle(
        (x, y),
        radius,
        facecolor=color,
        edgecolor=COLOR_EDGE,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(circle)
    ax.text(
        x, y, text, ha="center", va="center", fontsize=fontsize, fontweight="normal",
        zorder=5,
    )


def _draw_box_label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    width: float = 0.2,
    height: float = 0.18,
    fontsize: int = 9,
) -> None:
    """Draw a rounded box with a label inside."""
    box = mpatches.FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=color,
        edgecolor=COLOR_EDGE,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, zorder=5)


def _draw_dotted_line(
    ax: Axes, x: float, y_top: float, y_bottom: float, **kwargs
) -> None:
    """Draw a vertical dotted line for station markers."""
    ax.plot(
        [x, x],
        [y_top, y_bottom],
        linestyle=":",
        color=COLOR_EDGE,
        linewidth=1.0,
        zorder=3,
        **kwargs,
    )


def plot_chain_topology(
    topology: "ChainTopology",
    ax: Optional[Axes] = None,
    show_inputs: bool = True,
    show_states: bool = True,
    show_errors: bool = True,
    show_stations: bool = True,
    show_title: bool = True,
    scale: float = 1.0,
    fontsize: Optional[int] = None,
    figsize: tuple[float, float] = (12, 4),
) -> Axes:
    """
    Plot an engine chain topology as a schematic diagram.

    Returns
    -------
    Axes
        The matplotlib axes with the plot.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=figsize)

    # Use Computer Modern mathtext for proper math-style rendering
    import matplotlib
    matplotlib.rcParams['mathtext.fontset'] = 'cm'

    # Scaled sizes
    s = scale
    label_fs = fontsize if fontsize is not None else int(SENSOR_FONTSIZE * s)
    comp_label_fs = int(10 * s)
    circle_r = 0.11 * s
    box_w = 0.2 * s
    box_h = 0.18 * s
    box_spacing = 0.22 * s
    station_gap = 0.25 * s

    # Filter out ambient (it's just boundary conditions, not a physical component)
    drawable_components = [c for c in topology.components if c.kind != "ambient"]
    n_comps = len(drawable_components)

    if n_comps == 0:
        ax.text(0.5, 0.5, "No components to draw", ha="center", va="center")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        return ax

    # Layout: each component gets equal width + spacing, starting from x=1
    # Extra gap on each side of the combustor so the shaft bar is visible
    x_start = 1.0
    comp_positions: dict[str, tuple[float, float, float, float]] = {}

    x_cursor = x_start
    for i, node in enumerate(drawable_components):
        if i > 0:
            prev_kind = drawable_components[i - 1].kind
            gap = COMP_SPACING
            if node.kind == "combustor" or prev_kind == "combustor":
                gap += COMBUSTOR_GAP
            x_cursor += gap

        x_left = x_cursor
        x_right = x_left + COMP_WIDTH
        x_center = (x_left + x_right) / 2
        comp_positions[node.key] = (x_left, x_right, x_center, Y_CENTER)
        x_cursor = x_right

    x_end = x_cursor

    # Behind the components, so the bar reads as passing through them.
    shaft_components = []
    for shaft in topology.shafts:
        for comp_key in shaft.component_keys:
            if comp_key in comp_positions:
                shaft_components.append(comp_key)

    if len(shaft_components) >= 2:
        # The shaft is drawn as one bar spanning from its first rotating
        # component to its last, which is what makes the spool visible.
        shaft_xs = [(comp_positions[k][0], comp_positions[k][1]) for k in shaft_components]
        shaft_x_left = min(x[0] for x in shaft_xs) + COMP_WIDTH * 0.4
        shaft_x_right = max(x[1] for x in shaft_xs) - COMP_WIDTH * 0.4
        shaft_height = COMP_HEIGHT * 0.15
        shaft_rect = mpatches.Rectangle(
            (shaft_x_left, Y_CENTER - shaft_height / 2),
            shaft_x_right - shaft_x_left,
            shaft_height,
            facecolor=COLOR_SHAFT,
            edgecolor=COLOR_SHAFT,
            linewidth=1.0,
            zorder=1,  # background
        )
        ax.add_patch(shaft_rect)

    # Draw components (foreground)
    for node in drawable_components:
        x_left, x_right, x_center, y_c = comp_positions[node.key]
        _draw_component(ax, node, x_left, x_right, Y_CENTER, COMP_HEIGHT,
                        label_fontsize=comp_label_fs)

    # Draw inputs on the left
    if show_inputs:
        input_x = x_start - 0.55
        input_labels = [
            (r"$P_{sa}$", 0),
            (r"$T_{sa}$", 1),
            (r"$M$", 2),
        ]
        for label, index in input_labels:
            y = Y_CENTER + station_gap - index * station_gap
            _draw_circle_label(ax, input_x, y, label, COLOR_INPUT, radius=circle_r, fontsize=label_fs)

        # Draw "Air" arrow
        ax.annotate(
            "",
            xy=(x_start - 0.05, Y_CENTER),
            xytext=(input_x + 0.2, Y_CENTER),
            arrowprops=dict(arrowstyle="->", color=COLOR_EDGE, lw=1.5),
        )
        ax.text(input_x + 0.22, Y_CENTER + 0.08, "Air", fontsize=label_fs, style="italic")

        # Find combustor for Wf input
        for node in drawable_components:
            if node.kind == "combustor":
                x_l, x_r, x_c, y_c = comp_positions[node.key]
                wf_y = y_c + COMP_HEIGHT / 2 + Y_INPUT_OFFSET * 0.6
                _draw_circle_label(ax, x_c, wf_y, r"$W_f$", COLOR_INPUT, radius=circle_r, fontsize=label_fs)
                # Arrow down to combustor
                taper = COMP_TAPER * COMP_HEIGHT
                ax.annotate(
                    "",
                    xy=(x_c, y_c + COMP_HEIGHT / 2 - taper + 0.02),
                    xytext=(x_c, wf_y - circle_r),
                    arrowprops=dict(arrowstyle="->", color=COLOR_EDGE, lw=1.0),
                )
                break

    # Draw states below components (stacked vertically, using rounded boxes like errors)
    # Shaft states (N) are attributed to the first rotating component on that shaft
    if show_states:
        state_indices_by_component: dict[str, list[int]] = {node.key: [] for node in drawable_components}

        for index, state_name in enumerate(topology.global_states):
            parts = state_name.split(".", 1)
            if len(parts) != 2:
                continue
            owner, local = parts

            if is_shaft_owner(owner):
                shaft_nr = shaft_number_from_owner(owner)
                shaft = topology.get_shaft(int(shaft_nr))
                if shaft and shaft.component_keys:
                    first_component = shaft.component_keys[0]
                    if first_component in state_indices_by_component:
                        state_indices_by_component[first_component].append(index)
            else:
                if owner in state_indices_by_component:
                    state_indices_by_component[owner].append(index)

        for node in drawable_components:
            state_indices = state_indices_by_component.get(node.key, [])
            if not state_indices:
                continue

            x_l, x_r, x_c, y_c = comp_positions[node.key]

            base_y = y_c - COMP_HEIGHT / 2 - box_spacing

            for i, global_idx in enumerate(state_indices):
                state_y = base_y - i * box_spacing
                label = f"$s_{{{global_idx + 1}}}$"
                _draw_box_label(ax, x_c, state_y, label, COLOR_STATE,
                                width=box_w, height=box_h, fontsize=label_fs)

            _draw_dotted_line(ax, x_c, base_y + 0.1, y_c - COMP_HEIGHT / 2)

    # Draw errors above components (stacked vertically)
    if show_errors:
        error_counter = 1

        for node in drawable_components:
            if not node.errors:
                continue

            x_l, x_r, x_c, y_c = comp_positions[node.key]
            n_err = len(node.errors)

            base_y = y_c + COMP_HEIGHT / 2 + Y_ERROR_OFFSET

            for i in range(n_err):
                err_y = base_y + i * box_spacing
                label = f"$e_{{{error_counter}}}$"
                _draw_box_label(ax, x_c, err_y, label, COLOR_ERROR,
                                width=box_w, height=box_h, fontsize=label_fs)
                error_counter += 1

            _draw_dotted_line(ax, x_c, base_y - 0.1, y_c + COMP_HEIGHT / 2)

    # Draw station labels below components
    if show_stations:
        drawn_stations: set[int] = set()

        for node in drawable_components:
            x_l, x_r, x_c, y_c = comp_positions[node.key]

            station_out = node.station_out
            if station_out not in drawn_stations and station_out != 0:
                station_x = x_r
                station_y = y_c - COMP_HEIGHT / 3 + Y_STATION_OFFSET

                _draw_circle_label(
                    ax, station_x, station_y,
                    f"$P_{{{station_out}}}$", COLOR_STATION, radius=circle_r, fontsize=label_fs,
                )
                _draw_circle_label(
                    ax, station_x, station_y - station_gap,
                    f"$T_{{{station_out}}}$", COLOR_STATION, radius=circle_r, fontsize=label_fs,
                )
                _draw_dotted_line(ax, station_x, y_c - COMP_HEIGHT / 2, station_y + circle_r + 0.01)

                drawn_stations.add(station_out)

            for extra_st in node.extra_stations:
                if extra_st not in drawn_stations:
                    station_x = x_l + (x_r - x_l) * 0.6
                    station_y = y_c - COMP_HEIGHT / 3 + Y_STATION_OFFSET

                    _draw_circle_label(
                        ax, station_x, station_y,
                        f"$P_{{{extra_st}}}$", COLOR_STATION, radius=circle_r, fontsize=label_fs,
                    )
                    _draw_circle_label(
                        ax, station_x, station_y - station_gap,
                        f"$T_{{{extra_st}}}$", COLOR_STATION, radius=circle_r, fontsize=label_fs,
                    )
                    _draw_dotted_line(ax, station_x, y_c - COMP_HEIGHT / 2, station_y + circle_r + 0.01)

                    drawn_stations.add(extra_st)

    # Set axis limits and styling
    margin = 0.8
    ax.set_xlim(x_start - margin - 0.3, x_end + margin)
    ax.set_ylim(Y_CENTER - 1.4, Y_CENTER + 1.4)
    ax.set_aspect("equal")
    ax.axis("off")

    # Legend: 2x2 grid, centered on top
    legend_elements = [
        mpatches.Patch(facecolor=COLOR_INPUT, edgecolor=COLOR_EDGE, label="Inputs"),
        mpatches.Patch(facecolor=COLOR_STATION, edgecolor=COLOR_EDGE, label="Sensors"),
        mpatches.Patch(facecolor=COLOR_STATE, edgecolor=COLOR_EDGE, label="States"),
        mpatches.Patch(facecolor=COLOR_ERROR, edgecolor=COLOR_EDGE, label="Conservation"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(0.1, 1.15),
        ncol=2,
        fontsize=18,
        framealpha=0.9,
        edgecolor=COLOR_EDGE,
    )

    if show_title:
        ax.set_title("Engine Schematic", fontsize=int(16 * s), fontweight="bold")

    return ax
