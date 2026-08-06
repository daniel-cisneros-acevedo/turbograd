"""Turning what the user asked for into what the solver runs.

An operating point arrives in whatever shape was convenient - a single
condition, three parallel lists, a DataFrame column, altitude instead of
ambient conditions - and has to leave as one uniform batch of tensors. These
are pure functions taking the engine's dtype, device and ambient composition
explicitly rather than an `Engine`, so they can be tested on their own.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, Dict

import torch

from ..thermodynamics.isa import isa_tpsa


def normalize_to_batch(operating_point: Dict[str, Any]) -> Dict[str, Any]:
    """Give every input one value per operating point.

    Each key is classified on its own, so a fixed condition can be written
    once and swept inputs as lists: ``{"Tsa": 288.0, "Wf": [1., 2., 3.]}``
    broadcasts Tsa across the three points rather than building a ragged
    batch. Tensors stay tensors, so a differentiable input keeps its graph.
    """

    def _as_sequence(value: Any):
        if isinstance(value, torch.Tensor):
            return value.unsqueeze(0) if value.ndim == 0 else value
        elif isinstance(value, (int, float)):
            return [value]
        elif isinstance(value, Mapping):
            # pandas DataFrame.to_dict() yields {row_index: value} per
            # column; iterating it would silently feed the row indices
            # as physical values. Take the values, in insertion order.
            return list(value.values())
        else:
            return list(value)

    def _length(value) -> int:
        return value.shape[0] if isinstance(value, torch.Tensor) else len(value)

    sequences = {name: _as_sequence(value) for name, value in operating_point.items()}

    lengths = {name: _length(value) for name, value in sequences.items()}
    n_points = max(lengths.values())
    mismatched = {
        name: length for name, length in lengths.items()
        if length not in (1, n_points)
    }
    if mismatched:
        raise ValueError(
            f"operating_point values have inconsistent batch sizes: {lengths}. "
            "Every value must be a scalar or a sequence of the same length."
        )

    def _broadcast(value, n_points: int):
        if isinstance(value, torch.Tensor):
            return value.expand(n_points) if value.shape[0] == 1 else value
        else:
            return value * n_points if len(value) == 1 else value

    return {
        name: (_broadcast(value, n_points) if _length(value) == 1 else value)
        for name, value in sequences.items()
    }


def build_system_dict(
    operating_point: Dict[str, Any],
    *,
    dtype: torch.dtype,
    device: torch.device,
    Yamb: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Assemble the `system` dict every component reads during a pass.

    Ambient conditions come either directly as ``Tsa`` [K] and ``Psa`` [Pa],
    or as ``altitude`` [m], from which the ISA 1976 standard atmosphere
    computes them. The altitude path is differentiable end to end, so a
    gradient can be taken with respect to where the engine is flying, not
    just how it is being run.

    ``Tsa``/``Psa`` win if both are given, which keeps older scripts working.
    """

    def _tensor(value) -> torch.Tensor:
        return torch.as_tensor(value, dtype=dtype, device=device)

    system: Dict[str, torch.Tensor] = {}

    if "altitude" in operating_point and "Tsa" not in operating_point:
        altitude = _tensor(operating_point["altitude"]).reshape(-1)
        Tsa, Psa = isa_tpsa(altitude, dtype=dtype, device=device)
        system["Tsa"] = Tsa.reshape(-1, 1)
        system["Psa"] = Psa.reshape(-1, 1)
    else:
        system["Tsa"] = _tensor(operating_point["Tsa"]).reshape(-1, 1)
        system["Psa"] = _tensor(operating_point["Psa"]).reshape(-1, 1)

    system["Mach"] = _tensor(operating_point["Mach"]).reshape(-1, 1)
    system["Pamb"] = system["Psa"]

    n_points = system["Tsa"].shape[0]
    system["Yamb"] = Yamb.expand(n_points, -1)

    # Fuel flow and shaft speed are alternative handles on the same degree of
    # freedom: fixing both leaves the square system with nothing to solve.
    if "Wf" in operating_point and "N1" in operating_point:
        raise ValueError(
            "Cannot specify both 'Wf' and 'N1' in operating point - "
            "system is overconstrained."
        )

    if "Wf" in operating_point:
        system["Wf"] = _tensor(operating_point["Wf"]).reshape(-1, 1)

    if "N1" in operating_point:
        system["N1_target"] = _tensor(operating_point["N1"]).reshape(-1, 1)

    validate_operating_inputs(system)

    return system


def validate_operating_inputs(system: Dict[str, torch.Tensor]) -> None:
    """Catch garbage inputs here, where the message can still be useful.

    Nonsense values (NaN, zero pressure, Mach 700) do not fail fast on their
    own. They send the solver into max-iteration line searches on every point
    and come back much later as all-NaN results, with nothing pointing at the
    cause. So this function raises on the physically impossible and warns on
    the merely implausible. Both messages name the input format, because a
    mangled format is a likelier explanation than an exotic study.
    """
    for key in ("Tsa", "Psa", "Mach", "Wf"):
        if key in system and not torch.isfinite(system[key]).all():
            raise ValueError(
                f"operating_point['{key}'] contains NaN/Inf values."
            )

    impossible = {
        "Tsa": (system["Tsa"] <= 0).any(),
        "Psa": (system["Psa"] <= 0).any(),
        "Mach": (system["Mach"] < 0).any(),
    }
    bad_keys = [key for key, is_bad in impossible.items() if is_bad]
    if bad_keys:
        raise ValueError(
            f"operating_point contains physically impossible values in {bad_keys} "
            "(Tsa/Psa must be > 0, Mach >= 0). Check the input format - "
            "e.g. DataFrame.to_dict() without orient='list' passes row "
            "indices as values."
        )

    implausible = []
    if ((system["Tsa"] < 180.0) | (system["Tsa"] > 350.0)).any():
        implausible.append("Tsa outside [180, 350] K")
    if ((system["Psa"] < 1_000.0) | (system["Psa"] > 150_000.0)).any():
        implausible.append("Psa outside [1e3, 1.5e5] Pa")
    if (system["Mach"] > 3.0).any():
        implausible.append("Mach > 3")
    if implausible:
        warnings.warn(
            "operating_point values look physically implausible: "
            + "; ".join(implausible)
            + ". The solver will likely fail to converge on these samples. "
            "If the values are unintended, check the input format (e.g. "
            "DataFrame.to_dict() without orient='list' passes row indices "
            "as values).",
            stacklevel=3,
        )
