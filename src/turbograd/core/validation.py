from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import torch

from .flow_graph import FlowGraph


def validate_exec_order_topological(exec_order: List[str], graph: FlowGraph) -> None:
    """Verify every component runs after whatever feeds it.

    Equality with the canonical `toposort()` output is not required. Several
    valid orders exist, and which one you get is arbitrary (on a turbofan the
    hot and cold ducts can be run in either order).
    """
    position = {component_name: i for i, component_name in enumerate(exec_order)}
    for producer, consumers in graph.adjacency.items():
        for consumer in consumers:
            if position[producer] > position[consumer]:
                raise RuntimeError(
                    "compile(): exec_order violates flow graph edge "
                    f"'{producer}' -> '{consumer}': '{producer}' "
                    f"(position {position[producer]}) must execute before "
                    f"'{consumer}' (position {position[consumer]}). Pass "
                    "exec_order=... with a valid topological order, e.g. "
                    "turbograd.core.flow_graph.toposort(engine.flow_graph)."
                )


def validate_system_key_ordering(exec_order: List[str], components: Dict[str, Any]) -> None:
    """Verify components that talk through the system dict run in the right order.

    Some couplings bypass the gas path entirely - `FuelControl` writes
    `system["Wf"]` and `Combustor` reads it - so the flow graph cannot see
    them. Here the writer must come first.

    A required key that no registered component provides is not an error.
    The common case is that it comes straight from the operating point at
    solve time (`Wf` on a turbojet with no `FuelControl`), which is
    invisible at compile() time. This check only polices ordering between
    two components that both touch the same key.
    """
    provided_by_index: Dict[str, int] = {}
    for i, component_name in enumerate(exec_order):
        for key in components[component_name].system_provides():
            provided_by_index.setdefault(key, i)

    for i, component_name in enumerate(exec_order):
        for key in components[component_name].system_requires():
            provider_index = provided_by_index.get(key)
            if provider_index is None:
                continue
            if provider_index >= i:
                raise RuntimeError(
                    f"compile(): '{component_name}' requires system key "
                    f"'{key}' but no earlier component in exec_order "
                    "provides it; check component registration order."
                )


def validate_shaft_power_ordering(
    exec_order: List[str],
    components: Dict[str, Any],
    shafts: Dict[str, Any],
    graph: FlowGraph,
) -> None:
    """Verify each shaft's power balance is evaluated last on that shaft.

    `PW_error` closes the shaft. It reads `shaft.PW_sum`, which is only the
    true balance once every compressor and turbine on that shaft has added
    its own power. A component owning `PW_error` while running mid-shaft
    would balance against a partial sum and the engine would converge to the
    wrong speed. Off-gas-path members (`FuelControl`) add no power and are
    excluded.
    """
    position = {component_name: i for i, component_name in enumerate(exec_order)}
    for shaft_number, shaft in shafts.items():
        members = [
            name for name in shaft.get_components()
            if name in components and name not in graph.off_path
        ]
        if len(members) < 2:
            continue

        balance_owners = [
            name for name in members
            if "PW_error" in components[name].error_names()
        ]
        for owner in balance_owners:
            last_other = max(position[name] for name in members if name != owner)
            if position[owner] < last_other:
                raise RuntimeError(
                    f"compile(): '{owner}' owns the shaft-{shaft_number} "
                    "power-balance error (PW_error) but does not "
                    "execute last among its shaft's gas-path members in "
                    f"exec_order; move it after all of {members}."
                )


def validate_state_dtypes_devices(
    state_bindings: List[Tuple[str, str]],
    dtype: torch.dtype,
    device: torch.device,
    owner_resolver: Callable[[str], Any],
) -> None:
    """Verify every state buffer matches the engine's dtype and device, once.

    `_bind_states_from_s()` binds on the Newton hot path - every Jacobian
    column of every iteration - so it uses `bind_unchecked()` and skips this.
    Doing the check here instead is safe because the invariant can only be
    broken while the engine is being built, never by anything the solver does.
    """
    for owner_name, state_name in state_bindings:
        owner = owner_resolver(owner_name)
        buffer = owner.states.get(state_name)
        if buffer.dtype != dtype or buffer.device != device:
            raise RuntimeError(
                f"State '{owner_name}.{state_name}' has dtype/device "
                f"({buffer.dtype}, {buffer.device}) but engine expects "
                f"({dtype}, {device}). This should be "
                "impossible after Engine.add()/_ensure_shaft() cast "
                "components/shafts to the engine's dtype/device."
            )


def validate_design_point(components: Dict[str, Any]) -> None:
    """Verify every component has the design data its off-design pass will need."""
    for component_name, component in components.items():
        check = getattr(component, "_check_design_ready", None)
        if callable(check):
            try:
                check()
            except Exception as exc:  # noqa: BLE001 (explicitly re-raising with context)
                raise RuntimeError(
                    f"Design point validation failed for component '{component_name}': {exc}"
                ) from exc
