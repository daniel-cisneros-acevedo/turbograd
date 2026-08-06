from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Optional

import torch

if TYPE_CHECKING:
    import pandas as pd
    from .batch_run_context import BatchRunContext


@dataclass
class BatchResult:
    """What comes back from `engine(operating_points)`.

    Carries the answer and the evidence: the converged states, plus enough
    solver diagnostics to tell a trustworthy result from a suspicious one.
    Check `converged` before believing anything - a non-converged point keeps
    its last iterate in `S` and `fnorm` for diagnosis, but reports NaN
    everywhere a physical value would be.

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
    _batch_context : Optional[BatchRunContext]
        Batch-native context (when capture_full=True). Use to_dataframe().
    """

    S: torch.Tensor  # (B, n_states)

    converged: torch.Tensor  # (B,) bool
    fnorm: torch.Tensor      # (B,) float64
    n_iter: torch.Tensor     # (B,) int64
    n_total: int
    n_converged: int
    n_failed: int
    convergence_rate: float
    avg_n_iter: float
    max_n_iter: int

    probes: Optional[Dict[str, torch.Tensor]] = None

    _batch_context: Optional["BatchRunContext"] = field(default=None, repr=False)

    def to_dataframe(self, flat_columns: bool = False) -> "pd.DataFrame":
        """Convert batch results to a pandas DataFrame.

        Requires ``capture_full=True`` in ``forward()``.
        """
        if self._batch_context is None:
            raise ValueError(
                "No context captured. Use capture_full=True in forward() "
                "to enable to_dataframe()."
            )
        return self._batch_context.to_dataframe(flat_columns=flat_columns)

    def filter_converged(self) -> "BatchResult":
        """Return a new BatchResult containing only converged points."""
        mask = self.converged

        filtered_probes = None
        if self.probes is not None:
            filtered_probes = {name: value[mask] for name, value in self.probes.items()}

        filtered_batch_ctx = None
        if self._batch_context is not None:
            from .batch_run_context import BatchRunContext
            batch_ctx = self._batch_context
            n_conv = int(mask.sum().item())
            filtered_batch_ctx = BatchRunContext(
                B=n_conv,
                device=batch_ctx.device,
                inputs={name: value[mask] for name, value in batch_ctx.inputs.items()},
                states={name: value[mask] for name, value in batch_ctx.states.items()},
                system={name: value[mask] for name, value in batch_ctx.system.items()},
                thermo={name: value[mask] for name, value in batch_ctx.thermo.items()},
                errors={name: value[mask] for name, value in batch_ctx.errors.items()},
                # Params are the health/adaptation scalars, not batch-indexed,
                # so filtering the batch mask doesn't apply to them.
                params=dict(batch_ctx.params),
            )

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
            avg_n_iter=float(self.n_iter[mask].float().mean().item()) if n_conv > 0 else 0.0,
            max_n_iter=int(self.n_iter[mask].max().item()) if n_conv > 0 else 0,
            probes=filtered_probes,
            _batch_context=filtered_batch_ctx,
        )

    @property
    def info(self) -> dict:
        """The convergence diagnostics alone, as a plain dict.

        For callers that just want to log or assert on convergence stats
        without holding onto the full tensors (`S`, `probes`, ...).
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
        ctx_info = ", capture_full=True" if self._batch_context is not None else ""
        return (
            f"BatchResult(n_total={self.n_total}, "
            f"n_converged={self.n_converged}, "
            f"convergence_rate={self.convergence_rate:.1%}"
            f"{probe_info}{ctx_info})"
        )
