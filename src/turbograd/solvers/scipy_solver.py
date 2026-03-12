# Licensed under the Apache License, Version 2.0

from __future__ import annotations

from typing import Callable, Dict, Any

import numpy as np
from scipy.optimize import root
import torch


def scipy_solve(
    func: Callable[[torch.Tensor], torch.Tensor],
    s0: torch.Tensor,
    tol: float = 1e-6,
    max_iter: int = 50,
    method: str = "hybr",
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    The solver treats the solve as a black box. Gradients for optimization
    flow through the forward model G(s*) after solving, not through the
    solve itself.

    Parameters
    ----------
    func : callable
        Error function E(s) -> tensor of shape (n,)
    s0 : torch.Tensor
        Initial guess, shape (n,)
    tol : float
        Convergence tolerance
    max_iter : int
        Maximum iterations (passed as maxfev for hybr/lm)
    method : str
        Scipy method: "hybr", "lm", "krylov", "broyden1", etc.
    verbose : bool
        Print solver info

    Returns
    -------
    dict with keys: s, converged, n_iter, fnorm, f
    """
    if not torch.is_tensor(s0):
        raise TypeError(f"s0 must be a torch.Tensor, got {type(s0)}")

    device = s0.device
    dtype = s0.dtype

    def func_np(s_np: np.ndarray) -> np.ndarray:
        s_torch = torch.from_numpy(s_np).to(device=device, dtype=dtype)
        f_torch = func(s_torch).reshape(-1)
        return f_torch.detach().cpu().numpy()

    s0_np = s0.detach().cpu().numpy().reshape(-1)

    options = {}
    if method in ("hybr", "lm"):
        options["maxfev"] = max_iter * len(s0_np)
    elif method == "krylov":
        options["maxiter"] = max_iter

    result = root(func_np, s0_np, method=method, tol=tol, options=options)

    if verbose:
        print(f"[scipy.root] method={method}, success={result.success}, nfev={result.nfev}")

    s_star = torch.from_numpy(result.x).to(device=device, dtype=dtype)
    f_star = torch.from_numpy(result.fun).to(device=device, dtype=dtype)
    fnorm = float(np.linalg.norm(result.fun))

    return {
        "s": s_star,
        "converged": result.success,
        "n_iter": getattr(result, "nit", result.nfev),
        "fnorm": fnorm,
        "f": f_star,
    }
