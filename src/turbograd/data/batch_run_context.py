"""
BatchRunContext: everything `capture_full=True` records from one vectorized
solve, kept batch-native (leading dimension B throughout) so building a
DataFrame afterwards never re-runs the chain per sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch


@dataclass
class BatchRunContext:
    """
    What `capture_full=True` captured from a solve over B operating points.

    Six categories, one dict each, every tensor shaped (B,):
        - inputs : the operating point itself (Tsa, Psa, Mach, Wf, ...)
        - states : the solver's converged unknowns (shaft speeds, betas)
        - system : engine-level outputs (FG, shaft powers, spool speeds)
        - thermo : station quantities, keyed by symbol (T3, P3, Nc3, ...)
        - errors : residuals at convergence, one per `@error`
        - params : adaptation scalars - same value broadcast to every sample
    """

    B: int
    device: torch.device

    inputs: Dict[str, torch.Tensor] = field(default_factory=dict)
    states: Dict[str, torch.Tensor] = field(default_factory=dict)
    system: Dict[str, torch.Tensor] = field(default_factory=dict)
    thermo: Dict[str, torch.Tensor] = field(default_factory=dict)
    errors: Dict[str, torch.Tensor] = field(default_factory=dict)
    params: Dict[str, torch.Tensor] = field(default_factory=dict)

    def to_rows_multiindex(self) -> List[Dict[Tuple[str, str], float]]:
        """One flat dict per sample, keyed ("group", "name") -> value.

        The tuple keys become a 2-level column index in `to_dataframe`, e.g.
        ("input", "Tsa"), ("thermo", "T3") - so every quantity keeps its
        category without a naming collision between, say, an input `T3` and
        a thermo `T3`.
        """
        rows: List[Dict[Tuple[str, str], float]] = []

        for sample in range(self.B):
            row: Dict[Tuple[str, str], float] = {}

            for name, value in self.inputs.items():
                row[("input", name)] = float(value[sample].cpu())

            for name, value in self.states.items():
                row[("states", name)] = float(value[sample].cpu())

            for name, value in self.system.items():
                row[("system", name)] = float(value[sample].cpu())

            for name, value in self.thermo.items():
                row[("thermo", name)] = float(value[sample].cpu())

            for name, value in self.errors.items():
                row[("errors", name)] = float(value[sample].cpu())

            for name, value in self.params.items():
                # Every sample shares the same adaptation scalar, so there's
                # no per-sample index here.
                row[("params", name)] = float(value.cpu())

            rows.append(row)

        return rows

    def to_dataframe(self, flat_columns: bool = False) -> "pd.DataFrame":
        """Build a B-row DataFrame from `to_rows_multiindex`.

        `flat_columns=True` drops the ("group", "name") tuple down to a
        single string per column - `"thermo.T3"` becomes plain `"T3"` since
        that's the name callers already probe the engine with
        (`engine.T3`), while other groups keep their `group.name` prefix to
        avoid colliding with it.
        """
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError(
                "pandas is required for to_dataframe(); it is a declared "
                "dependency, so a missing one means a broken environment. "
                "Re-run `uv sync`."
            ) from e

        rows = self.to_rows_multiindex()

        if len(rows) == 0:
            return pd.DataFrame()

        all_keys = set()
        for row in rows:
            all_keys.update(row.keys())

        sorted_keys = sorted(all_keys, key=lambda x: (x[0], x[1]))
        cols = pd.MultiIndex.from_tuples(sorted_keys, names=["group", "name"])

        data = [[row.get(k, float("nan")) for k in sorted_keys] for row in rows]
        df = pd.DataFrame(data, columns=cols)

        if flat_columns:
            df.columns = [
                name if group in ("thermo", "meta") else f"{group}.{name}"
                for group, name in df.columns
            ]
            df.columns = [
                col.replace("thermo.", "") if col.startswith("thermo.") else col
                for col in df.columns
            ]

        return df
