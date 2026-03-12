from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


def _design_point(self) -> Dict[str, Dict[str, float]]:
    """Current design-point values for all components."""
    out: Dict[str, Dict[str, float]] = {}
    for comp_key, comp in self.components.items():
        if not hasattr(comp, "design"):
            continue

        d: Dict[str, float] = {}
        for name, buf in comp.design.named_buffers():
            if buf.numel() == 1:
                d[name] = float(buf.detach().cpu().item())
        for name, par in comp.design.named_parameters():
            if par.numel() == 1:
                d[name] = float(par.detach().cpu().item())
        out[comp_key] = d
    return out


def _states_init(self) -> Dict[str, Dict[str, float]]:
    """Current solver state buffer values for all components and shafts."""
    out: Dict[str, Dict[str, float]] = {}

    for shaft_key, shaft in self.shafts.items():
        if not hasattr(shaft, "states") or not hasattr(shaft, "state_names"):
            continue

        s: Dict[str, float] = {}
        for local_name in shaft.state_names():
            t = getattr(shaft.states, local_name)
            if isinstance(t, torch.Tensor) and t.numel() == 1:
                s[local_name] = float(t.detach().cpu().item())
        out[f"shaft_{shaft_key}"] = s

    for comp_key, comp in self.components.items():
        if not hasattr(comp, "states") or not hasattr(comp, "state_names"):
            continue

        s: Dict[str, float] = {}
        for local_name in comp.state_names():
            t = getattr(comp.states, local_name)
            if isinstance(t, torch.Tensor) and t.numel() == 1:
                s[local_name] = float(t.detach().cpu().item())
        out[comp_key] = s
    return out


def design_summary(self, print_output: bool = False) -> Dict[str, Any]:
    """Structured summary of design, adaptation, and initial state values.

    Returns a dict with keys 'design', 'adaptation', 'states_init',
    each mapping component name to {param: value}. Prints the summary
    to stdout when print_output is True.
    """
    summary: Dict[str, Any] = {
        "design": {},
        "adaptation": {},
        "states_init": {},
    }

    for comp_key, comp in self.components.items():
        if hasattr(comp, "design"):
            d: Dict[str, float] = {}
            for name, buf in comp.design.named_buffers():
                if buf.numel() == 1:
                    d[name] = float(buf.detach().cpu().item())
            for name, par in comp.design.named_parameters():
                if par.numel() == 1:
                    d[name] = float(par.detach().cpu().item())
            if d:
                summary["design"][comp_key] = d

        adapt: Dict[str, float] = {}
        for attr_name in ["adapt_eta", "adapt_pr", "adapt_wc"]:
            if hasattr(comp, attr_name):
                val = getattr(comp, attr_name)
                if isinstance(val, (torch.Tensor, nn.Parameter)) and val.numel() == 1:
                    adapt[attr_name] = float(val.detach().cpu().item())
        if adapt:
            summary["adaptation"][comp_key] = adapt

        if hasattr(comp, "states") and hasattr(comp, "state_names"):
            s: Dict[str, float] = {}
            for local_name in comp.state_names():
                t = getattr(comp.states, local_name)
                if isinstance(t, torch.Tensor) and t.numel() == 1:
                    s[local_name] = float(t.detach().cpu().item())
            if s:
                summary["states_init"][comp_key] = s

    for shaft_key, shaft in self.shafts.items():
        if hasattr(shaft, "states") and hasattr(shaft, "state_names"):
            s: Dict[str, float] = {}
            for local_name in shaft.state_names():
                t = getattr(shaft.states, local_name)
                if isinstance(t, torch.Tensor) and t.numel() == 1:
                    s[local_name] = float(t.detach().cpu().item())
            if s:
                summary["states_init"][f"shaft_{shaft_key}"] = s

    if print_output:
        _print_design_summary(self, summary)

    return summary


def _print_design_summary(self, summary: Dict[str, Any]) -> None:
    """Format and print the design summary."""
    print("\n" + "=" * 60)
    print("ENGINE DESIGN SUMMARY")
    print("=" * 60)

    if summary["design"]:
        print("\n--- Design Parameters ---")
        for comp_key, params in summary["design"].items():
            print(f"\n  [{comp_key}]")
            for name, val in sorted(params.items()):
                if val != val:  # NaN check
                    print(f"    {name}: <not set>")
                else:
                    print(f"    {name}: {val:.6g}")

    if summary["adaptation"]:
        print("\n--- Adaptation Scalars ---")
        for comp_key, params in summary["adaptation"].items():
            print(f"\n  [{comp_key}]")
            for name, val in sorted(params.items()):
                print(f"    {name}: {val:.6g}")

    if summary["states_init"]:
        print("\n--- Solver State Initial Values ---")
        for comp_key, params in summary["states_init"].items():
            print(f"\n  [{comp_key}]")
            for name, val in sorted(params.items()):
                print(f"    {name}: {val:.6g}")

    print("\n" + "=" * 60 + "\n")
