"""Batched Newton solver for simultaneous multi-point solves.

Solves B independent nonlinear systems f_b(x_b) = 0 together, with one
batched evaluation of ``func`` per Newton step, instead of a sequential
per-sample solve. The Jacobian is exact by default: one grad-enabled
evaluation of ``func``, followed by n vector-Jacobian products through its
autograd graph. Central finite differences (``jacobian="fd"``, 2n
evaluations per iteration) are an explicit opt-in, used in tests as a
correctness oracle for the autograd Jacobian, but never triggered
automatically. A broken autograd graph (e.g. a stray ``.detach()`` in the
component chain) raises immediately, since that is a structural bug
affecting every sample rather than something a fallback should paper over.
A sample whose autograd Jacobian comes back non-finite (e.g. a diverged
Newton iterate at a derivative singularity) is instead frozen and marked
non-converged, the same as any other divergence, without spending the FD
cost on the rest of the batch.

Row compaction
--------------
A row that has already converged, or has been frozen after a non-finite
Jacobian, contributes nothing to any later evaluation: its Newton step is
zero, and re-evaluating it would only reproduce the residual it already
has. So the solver evaluates only the rows still moving - each Newton
iteration compacts to the active set, and each line-search backtrack
compacts further to the rows that have not yet found an improving step.
Both are pure work removal, not an approximation, so the returned values
are exact rather than merely close.

This matters because the batch is unevenly loaded: on the turbofan
envelope at B=2048, the median row converges in 4 iterations and the
slowest in 16, and the line search's "keep going until every row improves"
rule means one stubborn row would otherwise drag the whole batch through
another full-width residual evaluation. Measured on that workload, an
uncompacted solver would do 3.8x the necessary Newton row-work and 12.8x
the necessary line-search row-work.

The cost is a contract: ``func`` must accept the global row indices of the
rows it is handed (see the ``func`` parameter below), because anything it
holds per-row - operating points, ambient conditions - has to be subset the
same way.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Optional

import torch


def _dtype_tol(eps: float) -> float:
    """Convergence tolerance derived from machine epsilon."""
    return 1e-5 if eps < 1e-10 else 10 * eps**0.5


def _dtype_fd_eps(eps: float) -> float:
    """Central-difference step derived from machine epsilon."""
    return 1e-6 if eps < 1e-10 else eps ** (1 / 3)


def _dtype_reg_eps(eps: float) -> float:
    """Regularisation epsilon derived from machine epsilon."""
    return 1e-8 if eps < 1e-10 else eps**0.5 * 1e-2


def _take(t: torch.Tensor, idx: Optional[torch.Tensor]) -> torch.Tensor:
    """``t`` restricted to rows ``idx``; ``idx=None`` means all rows."""
    return t if idx is None else t.index_select(0, idx)


def batched_newton(
    func: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    x0: torch.Tensor,
    tol: Optional[float] = None,
    max_iter: int = 10,
    fd_eps: Optional[float] = None,
    damping: bool = True,
    max_backtrack: int = 8,
    jacobian: str = "autograd",
    verbose: bool = False,
    ift: bool = True,
) -> Dict[str, Any]:
    """Solve B independent systems f(x)=0 simultaneously via batched Newton.

    Parameters
    ----------
    func : callable
        Batched residual function ``(x, idx) -> r``.

        ``x`` has shape ``(m, n)`` and ``r`` must have the same shape.
        ``idx`` says which of the original ``B`` rows those ``m`` rows are:
        either ``None``, meaning ``x`` holds all ``B`` rows in their original
        order, or a 1-D ``int64`` tensor of length ``m`` whose entry ``i`` is
        the global index of ``x[i]``.

        A residual function that holds no per-row data can ignore ``idx``
        entirely (``def func(x, idx=None)``).  One that does - an engine
        closing over a batch of operating points, say - **must** subset that
        data by ``idx``, or row ``i`` of a compacted batch gets scored
        against the wrong sample's inputs.  Getting this wrong is usually
        loud (a shape mismatch), but it is silent whenever the per-row data
        happens to be as long as the compacted batch, so treat ``idx`` as
        mandatory rather than advisory.
    x0 : torch.Tensor
        Initial guesses, shape ``(B, n)``.
    tol : float or None
        Convergence tolerance on per-sample residual 2-norm.  When ``None``
        (default), derived from the input dtype: ``1e-5`` for float64,
        ``~3.4e-3`` for float32.
    max_iter : int
        Maximum Newton iterations.
    fd_eps : float or None
        Base perturbation for central-difference Jacobian (``jacobian="fd"``
        only).  When ``None`` (default), derived from dtype: ``1e-6`` for
        float64, ``~4.9e-3`` for float32.
    damping : bool
        If True, apply per-sample backtracking line search.
    max_backtrack : int
        Maximum halving steps in the line search.
    jacobian : {"autograd", "fd"}
        How to build the per-sample Jacobian df/dx. ``"autograd"`` (default)
        runs one grad-enabled ``func`` eval and extracts the n rows as
        vector-Jacobian products - exact, and much cheaper than the 2n
        no-grad chain evals of ``"fd"`` because the backward pass replays
        recorded kernels instead of re-running ``func``. A residual function
        that internally detaches from its input breaks this and raises a
        ``RuntimeError`` immediately (no fallback - that's a bug in the
        chain, not a per-sample numerical issue). A sample whose autograd
        Jacobian comes back non-finite (the graph is intact, but the local
        derivative isn't, e.g. a diverged iterate at a singularity) is
        instead frozen and permanently marked non-converged for the rest of
        this solve, with a ``RuntimeWarning`` - the rest of the batch keeps
        using the cheap autograd path. ``"fd"`` is an explicit opt-in mode
        (2n batched evals/iteration), useful as a correctness check against
        ``"autograd"`` but not selected automatically.
    verbose : bool
        Print iteration-level diagnostics.
    ift : bool
        If True (default), recompute the Jacobian at the settled iterate
        and run the IFT corrector so ``x_ift`` carries the implicit
        gradient ds*/dtheta and ``J`` is populated. If False, skip both
        (an extra grad-enabled chain eval plus a full-width batched VJP)
        and return ``x_ift = x.detach()``, ``J = None``. Callers that
        never read ``x_ift``/``J`` - i.e. don't need gradients through
        this particular solve - should pass ``False``. The full-width
        residual evaluation at the settled iterate still runs either way,
        since component interpolators record their out-of-domain state on
        that call and callers may report it after the solve returns.

    Returns
    -------
    dict
        ``x``        – converged states ``(B, n)``
        ``x_ift``    – IFT-corrected states; ``x`` when ``ift=False``
        ``J``        – Jacobian at the settled iterate; ``None`` when ``ift=False``
        ``converged`` – bool mask ``(B,)``
        ``fnorm``    – final residual norms ``(B,)``
        ``n_iter``   – per-sample iteration counts ``(B,)``
        ``f``        – final residuals ``(B, n)``
    """
    if x0.ndim != 2:
        raise ValueError(f"x0 must be 2-D (B, n), got ndim={x0.ndim}")
    if jacobian not in ("autograd", "fd"):
        raise ValueError(f"jacobian must be 'autograd' or 'fd', got {jacobian!r}")

    B, n = x0.shape
    device, dtype = x0.device, x0.dtype

    _eps = torch.finfo(dtype).eps
    if tol is None:
        tol = _dtype_tol(_eps)
    if fd_eps is None:
        fd_eps = _dtype_fd_eps(_eps)
    reg_eps = _dtype_reg_eps(_eps)

    x = x0.clone()
    converged = torch.zeros(B, dtype=torch.bool, device=device)
    poisoned = torch.zeros(B, dtype=torch.bool, device=device)  # non-finite autograd Jacobian; frozen, never converges
    n_iter = torch.zeros(B, dtype=torch.int64, device=device)
    _eye = torch.eye(n, dtype=dtype, device=device)
    I_reg = reg_eps * _eye.unsqueeze(0)  # (1,n,n)

    def _fd_jacobian(
        x_eval: torch.Tensor, idx: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Central-difference Jacobian of func at x_eval, shape (m, n, n)."""
        m = x_eval.shape[0]
        J_out = torch.zeros(m, n, n, dtype=dtype, device=device)
        for j in range(n):
            hj = fd_eps * torch.clamp(x_eval[:, j].abs(), min=1.0)
            xp = x_eval.clone(); xp[:, j] += hj
            xm = x_eval.clone(); xm[:, j] -= hj
            J_out[:, :, j] = (func(xp, idx) - func(xm, idx)) / (2.0 * hj.unsqueeze(-1))
        return J_out

    def _autograd_jacobian(
        x_eval: torch.Tensor, idx: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Exact Jacobian of func at x_eval via n VJPs, shape (m, n, n).

        Row i of each per-sample Jacobian is the vector-Jacobian product
        e_i^T (df/dx), from a backward pass with basis cotangent e_i
        broadcast over the batch. Samples are independent, so d f_b / d
        x_b' vanishes for b != b', and each VJP yields exactly one row per
        sample.

        All n rows come from a single backward pass: ``is_grads_batched=True``
        treats the leading dimension of ``grad_outputs`` as a batch of
        cotangents and runs the backward under ``torch.vmap``, so the
        recorded tape is traversed once, with each kernel operating on
        ``(n, m, ...)`` tensors instead of running n times on ``(m, ...)``
        ones. Same arithmetic, about n times fewer kernel launches - which
        is what matters here, since n is small and the chain records many
        tiny ops.
        """
        m = x_eval.shape[0]
        with torch.enable_grad():
            xg = x_eval.detach().clone().requires_grad_(True)
            r = func(xg, idx)  # (m, n), graph back to xg
            # (n, m, n) stack of basis cotangents: cot[i, b, :] = e_i.
            cot = _eye.unsqueeze(1).expand(n, m, n)
            (g,) = torch.autograd.grad(r, xg, grad_outputs=cot, is_grads_batched=True)
            # g[i, b, j] = d r[b, i] / d x[b, j]  ->  J[b, i, j].  The
            # transpose is a view; make it contiguous once here rather than
            # letting every downstream LAPACK call copy it internally.
            J_out = g.transpose(0, 1).contiguous()
        return J_out.detach()

    def _jacobian(
        x_eval: torch.Tensor, idx: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if jacobian == "fd":
            return _fd_jacobian(x_eval, idx)

        # Let a broken graph (e.g. an internal .detach()) raise straight
        # through: it's a structural bug affecting every row alike, not a
        # per-sample numerical issue, so there is no good row to fall back
        # on and no reason to mask it behind a slow FD solve.
        J_a = _autograd_jacobian(x_eval, idx)

        m = x_eval.shape[0]
        bad = ~torch.isfinite(J_a).reshape(m, -1).all(dim=1)
        # `poisoned` is indexed globally, `bad` locally to this (possibly
        # compacted) batch; `idx` is what maps between the two.
        pois_local = _take(poisoned, idx)
        newly_bad = bad & ~pois_local
        if newly_bad.any():
            local_bad = newly_bad.nonzero(as_tuple=True)[0]
            global_bad = local_bad if idx is None else idx.index_select(0, local_bad)
            warnings.warn(
                f"batched_newton: autograd Jacobian went non-finite for "
                f"sample(s) {global_bad.tolist()}; freezing and marking "
                "non-converged for the rest of this solve (no "
                "finite-difference fallback). The rest of the batch keeps "
                "solving normally.",
                RuntimeWarning,
            )
            poisoned[global_bad] = True
            pois_local = pois_local | newly_bad
        if pois_local.any():
            # Substitute a well-conditioned dummy so the batched solve
            # below doesn't choke on a NaN row; these rows' dx is frozen
            # to zero regardless of what J says (see freeze below).
            J_a = torch.where(pois_local.view(m, 1, 1), _eye.unsqueeze(0), J_a)
        return J_a

    with torch.no_grad():
        f = func(x, None)  # (B, n)
        fnorm = f.norm(dim=-1)  # (B,)
        converged = fnorm < tol

        J: Optional[torch.Tensor] = None  # last Jacobian; needed for IFT in caller

        for it in range(max_iter):
            # ---- Compact to the rows still moving ----
            # A converged row takes a zero step and a poisoned row's step is
            # frozen to zero, so neither can change; re-evaluating them would
            # only reproduce the residual they already hold. Dropping them
            # here is also what keeps `converged` from being a sticky flag on
            # a row whose `x`/`fnorm` keep getting overwritten -- an excluded
            # row cannot drift back above `tol` after being marked converged.
            active = ~(converged | poisoned)
            n_active = int(active.sum())
            if n_active == 0:
                break
            aidx = None if n_active == B else active.nonzero(as_tuple=True)[0]
            xa, fa, fna = _take(x, aidx), _take(f, aidx), _take(fnorm, aidx)
            m = xa.shape[0]

            # ---- Build Jacobian (exact autograd rows, or explicit FD) ----
            Ja = _jacobian(xa, aidx)

            # ---- Solve Newton step: J @ dx = f ----
            # fa is (m, n), we need (m, n, 1) for linalg.solve
            try:
                dxa = torch.linalg.solve(Ja, fa.unsqueeze(-1)).squeeze(-1)  # (m, n)
            except torch.linalg.LinAlgError:
                # Regularise and retry
                dxa = torch.linalg.solve(Ja + I_reg, fa.unsqueeze(-1)).squeeze(-1)

            # Freeze rows poisoned by the Jacobian build just above: a
            # non-finite Jacobian gives no usable Newton direction.
            frozen = _take(poisoned, aidx)
            if bool(frozen.any()):
                dxa = torch.where(frozen.unsqueeze(-1), torch.zeros_like(dxa), dxa)

            # ---- Per-sample backtracking line search ----
            if damping:
                alpha = torch.ones(m, dtype=dtype, device=device)
                f_new = fa.clone()
                fnorm_new = fna.clone()
                # A frozen row takes no step, so its residual is already
                # final; every other row needs a step that reduces ‖f‖.
                pending = ~frozen.clone()

                for _bt in range(max_backtrack):
                    n_pending = int(pending.sum())
                    if n_pending == 0:
                        break
                    # Retry only the rows that have not improved yet. A row
                    # that improved at an earlier trial keeps the alpha it
                    # was accepted at, so evaluating it again would just
                    # reproduce the residual already recorded for it.
                    pidx = (
                        None if n_pending == m
                        else pending.nonzero(as_tuple=True)[0]
                    )
                    x_p = _take(xa, pidx)
                    a_p = _take(alpha, pidx)
                    d_p = _take(dxa, pidx)
                    if pidx is None:
                        g_p = aidx
                    elif aidx is None:
                        g_p = pidx
                    else:
                        g_p = aidx.index_select(0, pidx)

                    f_try = func(x_p - a_p.unsqueeze(-1) * d_p, g_p)
                    fnorm_try = f_try.norm(dim=-1)
                    improved = fnorm_try < _take(fna, pidx)

                    if pidx is None:
                        f_new = torch.where(improved.unsqueeze(-1), f_try, f_new)
                        fnorm_new = torch.where(improved, fnorm_try, fnorm_new)
                        pending = pending & ~improved
                        # Halve alpha only for samples that didn't improve
                        alpha = torch.where(improved, alpha, alpha * 0.5)
                    else:
                        acc = pidx[improved]
                        if acc.numel():
                            f_new = f_new.index_copy(0, acc, f_try[improved])
                            fnorm_new = fnorm_new.index_copy(0, acc, fnorm_try[improved])
                            pending = pending.index_fill(0, acc, False)
                        rej = pidx[~improved]
                        if rej.numel():
                            alpha = alpha.index_copy(
                                0, rej, alpha.index_select(0, rej) * 0.5
                            )

                x_new = xa - alpha.unsqueeze(-1) * dxa
                if bool(pending.any()):
                    # Backtracking exhausted for these rows: their alpha was
                    # halved once more after the final trial, so the step
                    # taken just above was never actually evaluated.
                    # Re-evaluate exactly those rows -- every other row
                    # already holds the residual from the trial that
                    # accepted it, at the same alpha.
                    pidx = pending.nonzero(as_tuple=True)[0]
                    g_p = pidx if aidx is None else aidx.index_select(0, pidx)
                    f_p = func(x_new.index_select(0, pidx), g_p)
                    f_new = f_new.index_copy(0, pidx, f_p)
                    fnorm_new = fnorm_new.index_copy(0, pidx, f_p.norm(dim=-1))
            else:
                x_new = xa - dxa
                f_new = func(x_new, aidx)
                fnorm_new = f_new.norm(dim=-1)

            # ---- Scatter back and update convergence ----
            if aidx is None:
                x, f, fnorm = x_new, f_new, fnorm_new
            else:
                x = x.index_copy(0, aidx, x_new)
                f = f.index_copy(0, aidx, f_new)
                fnorm = fnorm.index_copy(0, aidx, fnorm_new)

            newly_converged = (~converged) & (fnorm < tol)
            # Record iteration count for samples that just converged
            n_iter[newly_converged] = it + 1
            converged = converged | newly_converged

            if verbose:
                nc = int(converged.sum().item())
                print(
                    f"  [batched_newton] iter {it+1:3d}  "
                    f"converged={nc}/{B}  active={m}  "
                    f"max_fnorm={fnorm.max().item():.3e}"
                )

        # For samples that never converged, record max_iter
        n_iter[~converged] = max_iter

        # Non-converged rows may sit at an arbitrarily diverged, physically
        # nonsensical point. Their own x_ift is unconditionally masked to
        # x.detach() a few lines below regardless of what J/r_ift are
        # evaluated at here, so substituting a safe, finite state for them
        # changes no *returned* value for those rows (and none at all for
        # converged rows, since x_probe == x there) -- but it matters for
        # what almost gets returned: a NaN J[b] at a diverged row b, even
        # multiplied by that row's own correctly-zero cotangent (from the
        # x.detach() masking below), is not automatically 0. The backward
        # of a batched torch.linalg.solve is itself a per-row bmm
        # (~ J[b]^{-1} @ grad_x_ift[b]), and 0 * NaN = NaN under IEEE-754 --
        # a matrix-multiply sum-of-products, not a scalar multiply, so a
        # single NaN entry in J[b]^{-1} poisons that row's grad_r_ift even
        # though grad_x_ift[b] is exactly zero. That NaN then lands in
        # grad_r_ift[b], and any component whose *shared* parameter (e.g. a
        # trainable map) was evaluated batched across rows to produce r_ift
        # sums grad_r_ift over the whole batch to build that parameter's
        # gradient -- one bad row's NaN poisons
        # every row's contribution, including a converged row's, purely
        # through that shared summation. Evaluating J and r_ift at x_probe
        # instead of x keeps both finite for non-converged rows, so their
        # (still knowably-zero) contribution reduces to 0 * finite = 0
        # instead of 0 * NaN = NaN.
        x_probe = torch.where(converged.unsqueeze(-1), x, x0.detach())

        J: Optional[torch.Tensor] = None
        if ift:
            # Recompute Jacobian at the converged solution for the IFT
            # corrector. The loop leaves J at the penultimate iterate; the
            # IFT formula dx*/dθ = −J(x*)⁻¹ ∂f/∂θ requires J evaluated at
            # x* (x_probe here, which equals x* for every converged row).
            #
            # Full width, unlike the compacted loop above: every row needs
            # a Jacobian for its gradient, converged or not (a
            # non-converged row's is what keeps the shared-parameter
            # backward finite, per the comment above).
            J = _jacobian(x_probe, None)

    # `Engine._check_map_domains` reports each interpolator's out-of-domain
    # record from the *last* chain evaluation of a solve, so a full-width
    # evaluation at the settled iterate (x_probe) has to run every time,
    # whether or not `ift` reads its result -- skipping it when `ift=False`
    # would leave that report reading a stale, possibly compacted iterate.
    if ift:
        # IFT corrector: one differentiable residual eval outside no_grad to
        # attach the implicit gradient ds*/dθ = −J⁻¹ ∂r/∂θ.  At convergence
        # r ≈ 0, so x_ift ≈ x numerically, but autograd sees the IFT term.
        # Non-converged samples are masked to x.detach() (no gradient) because
        # their large r and possibly ill-conditioned J would produce garbage --
        # evaluated at x_probe (not the raw diverged x) for the reason above.
        r_ift = func(x_probe.detach(), None)
        try:
            x_ift = x.detach() - torch.linalg.solve(
                J.detach(), r_ift.unsqueeze(-1)
            ).squeeze(-1)
        except torch.linalg.LinAlgError:
            x_ift = x.detach() - torch.linalg.solve(
                J.detach() + I_reg, r_ift.unsqueeze(-1)
            ).squeeze(-1)
        x_ift = torch.where(converged.unsqueeze(-1), x_ift, x.detach())
    else:
        # No caller reads J/x_ift for this solve, so this pass needs
        # neither a tape nor the Jacobian-and-solve that would consume it
        # -- just the forward side effects (the map oob record above).
        with torch.no_grad():
            func(x_probe, None)
        x_ift = x.detach()

    return {
        "x": x,
        "x_ift": x_ift,
        "J": J,
        "converged": converged,
        "fnorm": fnorm,
        "n_iter": n_iter,
        "f": f,
    }
