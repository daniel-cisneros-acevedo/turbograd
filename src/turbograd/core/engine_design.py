from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from .naming import shaft_owner_name


def _scalar_values(module: nn.Module) -> Dict[str, float]:
    """Every single-element buffer and parameter on a module, as plain floats.

    Design data is a mix of buffers (fixed sizing) and parameters (trainable
    adaptation), and callers want both. Non-scalar entries - map tables,
    species vectors - are skipped. They belong in a plot, not a summary.
    """
    values: Dict[str, float] = {}
    for name, buffer in module.named_buffers():
        if buffer.numel() == 1:
            values[name] = float(buffer.detach().cpu().item())
    for name, parameter in module.named_parameters():
        if parameter.numel() == 1:
            values[name] = float(parameter.detach().cpu().item())
    return values


def _state_values(owner: nn.Module) -> Dict[str, float]:
    """A component's or shaft's own solver states, as plain floats.

    Read off the state buffers rather than the global vector `s`, so this
    works before `compile()` and reports the initial guess, not an iterate.
    """
    values: Dict[str, float] = {}
    for state_name in owner.state_names():
        buffer = getattr(owner.states, state_name)
        if isinstance(buffer, torch.Tensor) and buffer.numel() == 1:
            values[state_name] = float(buffer.detach().cpu().item())
    return values


def _has_states(owner: nn.Module) -> bool:
    return hasattr(owner, "states") and hasattr(owner, "state_names")


def _design_point(self) -> Dict[str, Dict[str, float]]:
    """Current design-point values for all components."""
    return {
        component_name: _scalar_values(component.design)
        for component_name, component in self.components.items()
        if hasattr(component, "design")
    }


def _states_init(self) -> Dict[str, Dict[str, float]]:
    """Current solver state buffer values for all components and shafts."""
    values: Dict[str, Dict[str, float]] = {}
    for shaft_number, shaft in self.shafts.items():
        if _has_states(shaft):
            values[shaft_owner_name(shaft_number)] = _state_values(shaft)
    for component_name, component in self.components.items():
        if _has_states(component):
            values[component_name] = _state_values(component)
    return values


def design_summary(self, print_output: bool = False) -> Dict[str, Any]:
    """Structured summary of design and initial state values.

    Returns a dict with keys 'design', 'states_init', each mapping
    component name to {param: value}. Prints the summary to stdout when
    print_output is True.
    """
    summary: Dict[str, Any] = {"design": {}, "states_init": {}}

    for component_name, component in self.components.items():
        if hasattr(component, "design"):
            design_values = _scalar_values(component.design)
            if design_values:
                summary["design"][component_name] = design_values

        if _has_states(component):
            state_values = _state_values(component)
            if state_values:
                summary["states_init"][component_name] = state_values

    for shaft_number, shaft in self.shafts.items():
        if _has_states(shaft):
            state_values = _state_values(shaft)
            if state_values:
                summary["states_init"][shaft_owner_name(shaft_number)] = state_values

    if print_output:
        _print_design_summary(self, summary)

    return summary


def _print_design_summary(self, summary: Dict[str, Any]) -> None:
    """Format and print the design summary."""
    sections = (
        ("Design Parameters", summary["design"]),
        ("Solver State Initial Values", summary["states_init"]),
    )

    print("\n" + "=" * 60)
    print("ENGINE DESIGN SUMMARY")
    print("=" * 60)

    for heading, section in sections:
        if not section:
            continue
        print(f"\n--- {heading} ---")
        for owner_name, values in section.items():
            print(f"\n  [{owner_name}]")
            for name, value in sorted(values.items()):
                # A design buffer is NaN until run_design_point() sizes it.
                shown = "<not set>" if value != value else f"{value:.6g}"
                print(f"    {name}: {shown}")

    print("\n" + "=" * 60 + "\n")
