"""What the engine looks like, as data a diagram can be drawn from.

Reads a compiled `Engine` and returns the same picture its `compile()`
validation works from - who feeds whom, which states and errors each
component owns, which shaft it sits on. `architecture.py` draws it.

Useful on its own when a topology will not compile: printing this shows the
structure the engine actually built, which is often not the one intended.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from ..core.naming import is_shaft_owner, shaft_owner_name

if TYPE_CHECKING:
    from ..engine import Engine


KIND_MAP = {
    "Ambient": "ambient",
    "Inlet": "inlet",
    "Compressor": "compressor",
    "Combustor": "combustor",
    "Turbine": "turbine",
    "ExhaustNozzle": "exhaust",
}


@dataclass
class ComponentNode:
    """
    Represents a single component in the engine topology.

    Attributes
    ----------
    key : str
        Component identifier (e.g., "compressor").
    kind : str
        Component type: "ambient", "inlet", "compressor", "combustor",
        "turbine", "exhaust", or "unknown".
    station_in : int
        Inlet station number.
    station_out : int
        Outlet station number.
    extra_stations : list[int]
        Additional stations (e.g., exhaust throat station).
    shaft_nr : int | None
        Shaft identifier for rotating components, None otherwise.
    states : list[str]
        Local state names owned by this component (e.g., ["beta"]).
    errors : list[str]
        Local error names from this component (e.g., ["W_error"]).
    """

    key: str
    kind: str
    station_in: int
    station_out: int
    extra_stations: list[int] = field(default_factory=list)
    shaft_nr: Optional[int] = None
    states: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class ShaftNode:
    """
    Represents a mechanical shaft connecting rotating components.

    Attributes
    ----------
    shaft_nr : int
        Shaft identifier.
    name : str
        Shaft name (e.g., "shaft_1").
    states : list[str]
        States owned by this shaft (typically ["N"]).
    component_keys : list[str]
        Keys of components attached to this shaft.
    """

    shaft_nr: int
    name: str
    states: list[str] = field(default_factory=list)
    component_keys: list[str] = field(default_factory=list)


@dataclass
class ChainTopology:
    """
    Represents a single-gas-path-chain engine topology.

    This is the primary output of topology extraction. It contains all
    information needed to visualize or analyze the engine structure.

    Attributes
    ----------
    components : list[ComponentNode]
        Components in execution order.
    shafts : list[ShaftNode]
        Mechanical shafts (for rotating components).
    stations : list[int]
        Sorted unique station IDs across all components.
    inputs : list[str]
        Operating point input names (e.g., ["Tsa", "Psa", "Mach", "Wf"]).
    global_states : list[str]
        All solver state names (engine.state_names).
    global_errors : list[str]
        All error names (engine.error_names).
    """

    components: list[ComponentNode] = field(default_factory=list)
    shafts: list[ShaftNode] = field(default_factory=list)
    stations: list[int] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    global_states: list[str] = field(default_factory=list)
    global_errors: list[str] = field(default_factory=list)

    def get_component(self, key: str) -> Optional[ComponentNode]:
        """Get a component node by key."""
        for comp in self.components:
            if comp.key == key:
                return comp
        return None

    def get_shaft(self, shaft_nr: int) -> Optional[ShaftNode]:
        """Get a shaft node by number."""
        for shaft in self.shafts:
            if shaft.shaft_nr == shaft_nr:
                return shaft
        return None


def _infer_kind(component) -> str:
    """Infer component kind from class name."""
    class_name = type(component).__name__
    return KIND_MAP.get(class_name, "unknown")


def _get_extra_stations(component) -> list[int]:
    """Extract extra stations (e.g., nozzle throat)."""
    extras = []
    if hasattr(component, "stationthroat"):
        extras.append(int(component.stationthroat))
    return extras


def extract_chain_topology(engine: "Engine") -> ChainTopology:
    """
    Extract a ChainTopology from a compiled Engine.

    Parameters
    ----------
    engine : Engine
        A compiled engine instance.

    Returns
    -------
    ChainTopology
        Topology data structure for visualization/introspection.

    Raises
    ------
    RuntimeError
        If the engine is not compiled.
    ValueError
        If the gas path is not a valid chain (station discontinuity).
    """
    if not getattr(engine, "_compiled", False):
        raise RuntimeError(
            "extract_chain_topology(): engine must be compiled. "
            "Call engine.compile() first."
        )

    exec_order = engine.component_execution_order
    state_bindings = getattr(engine, "_state_bindings", [])
    error_bindings = getattr(engine, "_error_bindings", [])

    # Regroup the engine's flat state and error vectors by owner, which is
    # how a reader thinks about them and how the diagram lays them out.
    comp_states: dict[str, list[str]] = {k: [] for k in exec_order}
    comp_errors: dict[str, list[str]] = {k: [] for k in exec_order}

    # Shaft states, keyed by shaft owner name ("shaft_1"); see core/naming.py.
    shaft_states: dict[str, list[str]] = {}

    for owner_key, local_state in state_bindings:
        if is_shaft_owner(owner_key):
            if owner_key not in shaft_states:
                shaft_states[owner_key] = []
            shaft_states[owner_key].append(local_state)
        elif owner_key in comp_states:
            comp_states[owner_key].append(local_state)

    for owner_key, local_error in error_bindings:
        if owner_key in comp_errors:
            comp_errors[owner_key].append(local_error)

    component_nodes: list[ComponentNode] = []
    all_stations: set[int] = set()

    for comp_key in exec_order:
        comp = engine.components[comp_key]

        station_in = int(comp.stationin)
        station_out = int(comp.stationout)
        extra_stations = _get_extra_stations(comp)

        all_stations.add(station_in)
        all_stations.add(station_out)
        all_stations.update(extra_stations)

        shaft_nr = getattr(comp, "shaft_nr", None)

        node = ComponentNode(
            key=comp_key,
            kind=_infer_kind(comp),
            station_in=station_in,
            station_out=station_out,
            extra_stations=extra_stations,
            shaft_nr=shaft_nr,
            states=comp_states.get(comp_key, []),
            errors=comp_errors.get(comp_key, []),
        )
        component_nodes.append(node)

    # Collect branch output stations from multi-outlet components (e.g. Fan).
    # A discontinuity is valid when the next component's stationin is one of
    # these — it will be fed by the station snapshot written to system[].
    branch_output_stations: set[int] = set()
    for comp_key in exec_order:
        comp = engine.components[comp_key]
        if hasattr(comp, "stationout_duct"):
            branch_output_stations.add(int(comp.stationout_duct))

    # Validate chain continuity (skip ambient which has station_in == station_out)
    for i in range(len(component_nodes) - 1):
        curr = component_nodes[i]
        next_ = component_nodes[i + 1]

        # Skip validation if current is ambient (same in/out station)
        if curr.kind == "ambient":
            continue

        if curr.station_out != next_.station_in:
            # Allow if the next component starts a known bypass/branch path
            if next_.station_in in branch_output_stations:
                continue
            raise ValueError(
                f"Gas path discontinuity: {curr.key}.station_out={curr.station_out} "
                f"!= {next_.key}.station_in={next_.station_in}. "
                "Components must form a continuous chain."
            )

    # Build shaft nodes
    shaft_nodes: list[ShaftNode] = []
    for shaft_key in sorted(engine.shafts.keys()):
        shaft = engine.shafts[shaft_key]
        shaft_nr = int(shaft_key)

        # Find components on this shaft
        comp_keys = [n.key for n in component_nodes if n.shaft_nr == shaft_nr]

        owner_name = shaft_owner_name(shaft_key)
        shaft_node = ShaftNode(
            shaft_nr=shaft_nr,
            name=owner_name,
            states=shaft_states.get(owner_name, []),
            component_keys=comp_keys,
        )
        shaft_nodes.append(shaft_node)

    # Standard inputs for gas turbine simulation
    inputs = ["Tsa", "Psa", "Mach", "Wf"]

    return ChainTopology(
        components=component_nodes,
        shafts=shaft_nodes,
        stations=sorted(all_stations),
        inputs=inputs,
        global_states=list(getattr(engine, "state_names", [])),
        global_errors=list(getattr(engine, "error_names", [])),
    )
