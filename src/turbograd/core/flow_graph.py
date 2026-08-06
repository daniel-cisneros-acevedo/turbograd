from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set


@dataclass
class FlowGraph:
    """Who feeds whom along the gas path, derived from declared component ports.

    Nodes are component names. An edge A -> B exists when an outlet station
    of A is an inlet station of B. Pure data with no torch in it, so the
    whole topology can be built and checked at `compile()` time, before any
    solve.
    """

    # component name -> the components it feeds
    adjacency: Dict[str, Set[str]] = field(default_factory=dict)
    station_producer: Dict[int, str] = field(default_factory=dict)
    station_consumers: Dict[int, List[str]] = field(default_factory=dict)
    # Components with no gas ports at all, e.g. FuelControl. They sit outside
    # every rule below: nothing feeds them and they feed nothing.
    off_path: Set[str] = field(default_factory=set)
    # Kept rather than raised on immediately, so validation reports the
    # offending station by name instead of failing during construction.
    duplicate_producers: Dict[int, List[str]] = field(default_factory=dict)


def build_flow_graph(components: Dict[str, "object"]) -> FlowGraph:
    """Assemble the gas-path graph from each component's `gas_ports()`.

    Records what it finds without judging it - an impossible topology still
    builds here, so that `validate_flow_graph` can describe it properly.
    """
    graph = FlowGraph()

    producers_by_station: Dict[int, List[str]] = {}
    consumers_by_station: Dict[int, List[str]] = {}

    for component_name in components:
        graph.adjacency[component_name] = set()

    for component_name, component in components.items():
        inlets, outlets = component.gas_ports()
        if not inlets and not outlets:
            graph.off_path.add(component_name)
        for station in outlets:
            producers_by_station.setdefault(station, []).append(component_name)
        for station in inlets:
            consumers_by_station.setdefault(station, []).append(component_name)

    for station, producers in producers_by_station.items():
        if len(producers) > 1:
            graph.duplicate_producers[station] = producers
        else:
            graph.station_producer[station] = producers[0]

    graph.station_consumers = consumers_by_station

    for station, consumers in consumers_by_station.items():
        producer = graph.station_producer.get(station)
        if producer is None:
            continue
        for consumer in consumers:
            graph.adjacency[producer].add(consumer)

    return graph


def validate_flow_graph(graph: FlowGraph) -> None:
    """Reject a gas path that cannot physically be walked.

    Four ways that happens, each raising a message naming the station:

    1. Two components claim to produce the same station.
    2. Two components claim to consume it (no mixer exists yet, so today
       this is always one component too many rather than a real junction).
    3. A component expects gas at a station nothing produces.
    4. The path loops back on itself, so no execution order exists.

    A dangling outlet is legal - the nozzle exit feeds nothing. Off-path
    components are exempt from all four.
    """
    for station, producers in graph.duplicate_producers.items():
        names = ", ".join(f"'{name}'" for name in producers)
        raise ValueError(
            f"station {station} produced by more than one component: {names}"
        )

    for station, consumers in graph.station_consumers.items():
        if len(consumers) > 1:
            names = ", ".join(f"'{name}'" for name in consumers)
            raise ValueError(
                f"station {station} consumed by more than one inlet: {names}"
            )

    for station, consumers in graph.station_consumers.items():
        if station not in graph.station_producer:
            consumer = consumers[0]
            raise ValueError(
                f"'{consumer}' expects station {station} but no component produces it"
            )

    _check_acyclic(graph)


def _check_acyclic(graph: FlowGraph) -> None:
    """Raise naming the components in the cycle, if there is one.

    Uses a three-colour DFS. Grey means "on the current path", so meeting a
    grey node is the cycle, and the path stack holds exactly which
    components form it - far more useful in the error than "a cycle exists".
    """
    WHITE, GRAY, BLACK = 0, 1, 2
    color: Dict[str, int] = {name: WHITE for name in graph.adjacency}
    path: List[str] = []

    def visit(node: str) -> None:
        color[node] = GRAY
        path.append(node)
        # Sorted so the reported cycle is the same on every run.
        for neighbor in sorted(graph.adjacency.get(node, ())):
            if color[neighbor] == GRAY:
                cycle_start = path.index(neighbor)
                cycle = path[cycle_start:] + [neighbor]
                raise ValueError(
                    "cycle detected in gas flow graph: " + " -> ".join(cycle)
                )
            if color[neighbor] == WHITE:
                visit(neighbor)
        path.pop()
        color[node] = BLACK

    for node in sorted(graph.adjacency.keys()):
        if color[node] == WHITE:
            visit(node)


def toposort(graph: FlowGraph) -> List[str]:
    """A valid execution order: intake first, nozzle last.

    Kahn's algorithm over the on-path components only. Off-path components
    are not in the gas DAG and are left out of the returned order entirely.
    The caller places them. Ties are broken alphabetically so repeated calls
    on the same engine give the same order.
    """
    on_path = [name for name in graph.adjacency if name not in graph.off_path]
    in_degree: Dict[str, int] = {name: 0 for name in on_path}
    for node in on_path:
        for neighbor in graph.adjacency.get(node, ()):
            if neighbor in in_degree:
                in_degree[neighbor] += 1

    queue = sorted(name for name in on_path if in_degree[name] == 0)
    order: List[str] = []
    while queue:
        queue.sort()
        node = queue.pop(0)
        order.append(node)
        for neighbor in sorted(graph.adjacency.get(node, ())):
            if neighbor not in in_degree:
                continue
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    # Anything left unvisited is trapped behind a cycle.
    if len(order) != len(on_path):
        remaining = set(on_path) - set(order)
        raise ValueError(
            "cycle detected in gas flow graph among: "
            + ", ".join(f"'{name}'" for name in sorted(remaining))
        )

    return order
