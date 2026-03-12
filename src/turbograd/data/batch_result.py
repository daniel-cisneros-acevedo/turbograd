from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

import torch

if TYPE_CHECKING:
    import pandas as pd
    from .run_context import EngineRunContext


@dataclass
class BatchResult:
    """
    Result container for batch solve-and-eval operations.

    This class provides a unified interface for accessing solver results,
    whether you need differentiable probes for optimization or full
    DataFrames for analysis.

    Attributes
    ----------
    S : torch.Tensor
        Solver state vectors, shape (B, n_states).
    converged : torch.Tensor
        Boolean convergence flags, shape (B,).
    fnorm : torch.Tensor
        Final error norms, shape (B,).
    n_iter : torch.Tensor
        Newton iterations used, shape (B,).
    n_total : int
        Total number of operating points in batch.
    n_converged : int
        Number of points that converged.
    n_failed : int
        Number of points that failed to converge.
    convergence_rate : float
        Fraction of points that converged (0.0 to 1.0).
    avg_n_iter : float
        Average Newton iterations (excluding failures).
    max_n_iter : int
        Maximum Newton iterations across batch.
    probes : Optional[Dict[str, torch.Tensor]]
        Differentiable probe values (when probe_keys provided).
        Each tensor has shape (B,).
    _contexts : Optional[List[EngineRunContext]]
        Full run contexts (when capture_full=True). Use to_dataframe().
    """

    # Solver output
    S: torch.Tensor  # (B, n_states)

    # Convergence info (always populated)
    converged: torch.Tensor  # (B,) bool
    fnorm: torch.Tensor      # (B,) float64
    n_iter: torch.Tensor     # (B,) int64
    n_total: int
    n_converged: int
    n_failed: int
    convergence_rate: float
    avg_n_iter: float
    max_n_iter: int

    # Differentiable probes (when probe_keys provided)
    probes: Optional[Dict[str, torch.Tensor]] = None

    # Internal contexts (when capture_full=True)
    _contexts: Optional[List["EngineRunContext"]] = field(default=None, repr=False)

    # Newton-level contexts (when capture_errors=True)
    _error_contexts: Optional[List["EngineRunContext"]] = field(default=None, repr=False)

    def to_dataframe(
        self,
        flat_columns: bool = False,
        errors: bool = False,
    ) -> "pd.DataFrame":
        """
        Convert batch results to a pandas DataFrame.
        """
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError(
                "pandas is required for to_dataframe(). "
                'Install pandas extra: uv sync --extra pandas  (or: pip install -e ".[pandas]")'
            ) from e

        if errors:
            contexts = self._error_contexts
            if contexts is None:
                raise ValueError(
                    "No error contexts captured. Use capture_errors=True "
                    "in forward() to enable to_dataframe(errors=True)."
                )
        else:
            contexts = self._contexts
            if contexts is None:
                raise ValueError(
                    "No contexts captured. Use capture_full=True in forward() "
                    "to enable to_dataframe()."
                )

        if len(contexts) == 0:
            return pd.DataFrame()

        # Build list of row dicts from contexts
        rows = [ctx.to_row_multiindex() for ctx in contexts]

        # Create DataFrame with MultiIndex columns
        all_keys = set()
        for row in rows:
            all_keys.update(row.keys())

        # Sort keys for consistent column order
        sorted_keys = sorted(all_keys, key=lambda x: (x[0], x[1]))
        cols = pd.MultiIndex.from_tuples(sorted_keys, names=["group", "name"])

        data = [[row.get(k, float("nan")) for k in sorted_keys] for row in rows]
        df = pd.DataFrame(data, columns=cols)

        if flat_columns:
            # Flatten MultiIndex to simple strings
            df.columns = [
                name if group in ("thermo", "meta") else f"{group}.{name}"
                for group, name in df.columns
            ]
            # Clean up thermo columns (already flat like "T3")
            df.columns = [
                col.replace("thermo.", "") if col.startswith("thermo.") else col
                for col in df.columns
            ]

        return df

    def filter_converged(self) -> "BatchResult":
        """
        Return a new BatchResult containing only converged points.

        This is useful for excluding failed solves from loss computation
        or analysis.
        """
        mask = self.converged

        # Filter probes if present
        filtered_probes = None
        if self.probes is not None:
            filtered_probes = {k: v[mask] for k, v in self.probes.items()}

        # Filter contexts if present
        filtered_contexts = None
        if self._contexts is not None:
            indices = mask.nonzero(as_tuple=True)[0].tolist()
            filtered_contexts = [self._contexts[i] for i in indices]

        n_conv = int(mask.sum().item())

        return BatchResult(
            S=self.S[mask],
            converged=self.converged[mask],
            fnorm=self.fnorm[mask],
            n_iter=self.n_iter[mask],
            n_total=n_conv,
            n_converged=n_conv,
            n_failed=0,
            convergence_rate=1.0 if n_conv > 0 else 0.0,
            avg_n_iter=self.avg_n_iter,  # Keep original average
            max_n_iter=self.max_n_iter,  # Keep original max
            probes=filtered_probes,
            _contexts=filtered_contexts,
        )

    @property
    def info(self) -> dict:
        """
        Backward-compatible info dict.

        Returns the same structure as the old return format for
        gradual migration.
        """
        return {
            "converged": self.converged,
            "fnorm": self.fnorm,
            "n_iter": self.n_iter,
            "n_total": self.n_total,
            "n_converged": self.n_converged,
            "n_failed": self.n_failed,
            "convergence_rate": self.convergence_rate,
            "avg_n_iter": self.avg_n_iter,
            "max_n_iter": self.max_n_iter,
        }

    def __repr__(self) -> str:
        probe_info = f", probes={list(self.probes.keys())}" if self.probes else ""
        ctx_info = ", capture_full=True" if self._contexts is not None else ""
        res_info = ""
        if self._error_contexts is not None:
            res_info = f", capture_errors=True ({len(self._error_contexts)} evals)"
        return (
            f"BatchResult(n_total={self.n_total}, "
            f"n_converged={self.n_converged}, "
            f"convergence_rate={self.convergence_rate:.1%}"
            f"{probe_info}{ctx_info}{res_info})"
        )
