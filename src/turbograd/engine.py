from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

import torch
import torch.nn as nn

from .data.run_context import EngineRunContext
from .data.batch_result import BatchResult
from .thermodynamics.gas import initialize_reactorch_gas
from .solvers.scipy_solver import scipy_solve
from .modules.shaft import Shaft

from .core.engine_probes import (
    clear_live as _clear_live,
    record_system_live as _record_system_live,
    get_system as _get_system,
    record_station_live as _record_station_live,
    get_station as _get_station,
    _probe_getattr,
)
from .core.engine_training import (
    freeze as _freeze,
    unfreeze as _unfreeze,
    trainable_parameters as _trainable_parameters,
    _match_any,
    set_adaptation as _set_adaptation,
)
from .core.engine_design import (
    _design_point,
    _states_init,
    design_summary as _design_summary,
    _print_design_summary,
)

JsonLikePath = Union[str, Path]


class Engine(nn.Module):
    """
    Differentiable gas turbine engine core coordinating components, states, and solvers.

    The Engine acts as an orchestration layer that:
    - registers and orders component modules,
    - loads and validates design-point data,
    - infers a global system of nonlinear equations
    - provides differentiable error and solve interfaces for optimization

    Conceptually, the engine represents the steady-state simulation of a gas 
    turbine as a square system:

        E(s) = 0

    where ``s`` is the concatenated vector of component-level solver states and
    ``E`` is the concatenated vector of component conservation error equations.
    Both are infered automatically from the registered components.

    The engine itself contains no component physics. Instead, it coordinates:
    - execution order,
    - state binding,
    - shared system variables (e.g. ambient conditions, shaft speed),
    - conservation error collection, and
    - interaction with nonlinear solvers.

    Public API
    ----------
    add
        Register a component under a unique key.
    load_design_point
        Apply a design-point payload to all registered components.
    compile
        Freeze execution order and infers the global solver structure.
    forward
        Solve the steady-state matching problem for one or more operating points.
        Accepts both single operating points (scalar values) and batches (lists).
    conservation_eq_errors
        Evaluate the global error vector for a given state and operating point.
    """

    def __init__(
        self,
        mech_yaml: JsonLikePath = Path("jetsurf.yaml"),
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float64,
        debug: bool = False,
    ) -> None:
        

        super().__init__()
        
        self.debug = bool(debug)
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = dtype
        
        # Thermodynamics gas object
        (self.gas, self.s_air_composition_mass, self.Yamb) = initialize_reactorch_gas(
                                                            mech_yaml=Path(mech_yaml),
                                                            device=self.device,
                                                            dtype=self.dtype,
                                                        )

        # Component registry and execution plan
        self.components = nn.ModuleDict()
        self._exec: list[str] = []
        self._compiled = False

        # Shaft registry (shaft_nr -> Shaft)
        self.shafts = nn.ModuleDict()

        # Solver structure inferred at compile()
        self.state_names: list[str] = []
        self.error_names: list[str] = []
        self._state_bindings: list[tuple[str, str]] = []
        self._error_bindings: list[tuple[str, str]] = []

        # Design-point validation status
        self._design_validated: bool = False

        # Runtime logging
        self._active_runcontext: Optional[EngineRunContext] = None
        self._ready_cached: bool = False

        # Live (differentiable) probes for optimization/training
        self._live_stations: dict[int, dict[str, torch.Tensor]] = {}
        self._live_system: dict[str, torch.Tensor] = {}


    # -------------------------
    # API
    # -------------------------
    def add(self, component: nn.Module) -> "Engine":
        """Register a component. The registry key is component.name.

        Also sets a back-reference (component.engine) and attaches
        rotating components to their shaft. Returns self for chaining.
        """
        if not isinstance(component, nn.Module):
            raise TypeError(
                f"add() expects an nn.Module, got {type(component).__name__}"
            )
        name = getattr(component, "name", None)
        if not isinstance(name, str) or not name:
            raise TypeError(
                f"add(component): component of type {type(component).__name__} "
                "must have a non-empty .name attribute."
            )

        if name in self.components:
            raise KeyError(f"Component '{name}' already exists.")

        self.components[name] = component  # registers as submodule

        set_engine = getattr(component, "set_engine", None)
        if not callable(set_engine):
            raise TypeError(
                f"Engine.add: component '{name}' ({type(component).__name__}) "
                "must implement set_engine(engine) to receive engine backref."
            )

        set_engine(self)

        if getattr(component, "engine", None) is not self:
            raise RuntimeError(
                f"Engine.add: failed to set engine backref for '{name}'. "
                f"After assignment component.engine is {getattr(component, 'engine', None)}."
            )

        self._compiled = False
        self._design_validated = False

        # Handle shaft attachment for rotating components
        self._attach_component_to_shaft(name, component)

        return None

    # -------------------------
    # Shaft Management
    # -------------------------
    def _attach_component_to_shaft(self, name: str, component: nn.Module) -> None:
        """Attach a component to its shaft if it declares shaft_nr."""
        shaft_nr = getattr(component, "shaft_nr", None)
        if shaft_nr is None:
            return

        # Get or create the shaft
        shaft = self._ensure_shaft(shaft_nr)

        # Attach the component to the shaft
        attach_fn = getattr(component, "_attach_to_shaft", None)
        if callable(attach_fn):
            attach_fn(shaft)

    def _ensure_shaft(self, shaft_nr: int) -> Shaft:
        """Get or create a shaft by number."""
        key = str(shaft_nr)
        if key not in self.shafts:
            shaft = Shaft(shaft_nr=shaft_nr, name=f"shaft_{shaft_nr}")
            shaft.set_engine(self)
            self.shafts[key] = shaft
        return self.shafts[key]

    def get_shaft(self, shaft_nr: int) -> Shaft:
        """Retrieve a shaft by its number."""
        key = str(shaft_nr)
        if key not in self.shafts:
            raise KeyError(f"Shaft {shaft_nr} not found. Available: {list(self.shafts.keys())}")
        return self.shafts[key]

    def load_design_point(
        self,
        design: Union[Dict[str, Any], JsonLikePath],
        *,
        strict: bool = True,
        allow_new: bool = False,
        ignore_missing_components: bool = True,
    ) -> Engine:
        """Apply design-point data to all registered components.

        Accepts either a dict or a path to a JSON file, both keyed by
        component name. Each entry is forwarded to the component's
        apply_design() method. Call after add() and before compile().

        Parameters
        ----------
        design : dict or path-like
            {component_name: {param: value, ...}} or path to JSON file.
        strict : bool
            Only allow recognized design fields per component.
        ignore_missing_components : bool
            Skip components absent from the payload instead of raising.
        """

        def _read_design_payload(design: Union[Dict[str, Any], JsonLikePath]) -> Dict[str, Any]:
            if isinstance(design, dict):
                payload = design
            else:
                path = Path(design)
                with path.open("r", encoding="utf-8") as f:
                    payload = json.load(f)

            if not isinstance(payload, dict):
                raise TypeError("Design JSON must contain a top-level object/dict.")
            return payload

        payload = _read_design_payload(design)

        for comp_key, comp in self.components.items():
            cfg = payload.get(comp_key)

            if cfg is None:
                if ignore_missing_components:
                    continue
                raise KeyError(f"Design config missing component '{comp_key}'.")

            if not isinstance(cfg, dict):
                raise TypeError(f"Design config for '{comp_key}' must be a dict.")

            if not hasattr(comp, "apply_design"):
                raise AttributeError(
                    f"Component '{comp_key}' does not implement apply_design(). "
                    "Make it inherit Component or add apply_design()."
                )

            comp.apply_design(strict=strict, allow_new=allow_new, **cfg)

        # Any design update invalidates prior validation.
        self._design_validated = False

    def run_design_point(self, operating_point: Dict[str, Any]) -> "Engine":
        """Compute derived design quantities (map scaling, corrected flows, etc.).

        Runs forward_design() on every component under torch.no_grad().
        Call after load_design_point() and before forward().

        Parameters
        ----------
        operating_point : dict
            Must contain Tsa [K], Psa [Pa], Mach [-]. Wf [kg/s] optional.
        """
        if not self._compiled:
            self.compile()

        # Build system dict (shared scratchpad for couplings)
        system = self._build_system_dict(operating_point)

        with torch.no_grad():
            for comp_key in self._exec:
                comp = self.components[comp_key]
                # Use forward_design if available, otherwise fall back to forward
                if hasattr(comp, "forward_design") and callable(comp.forward_design):
                    comp.forward_design(self.gas, system=system)
                else:
                    comp.forward(self.gas, system=system)

        # Mark design as validated since we just ran forward_design
        self._design_validated = True

    def compile(self, exec_order: Optional[Sequence[str]] = None) -> "Engine":
        """Freeze execution order and infer the global solver structure.

        Collects state and error names from shafts and components, then
        verifies that the system is square (n_states == n_errors).

        Parameters
        ----------
        exec_order : sequence of str, optional
            Component keys defining forward evaluation order.
            Defaults to insertion order.
        """

        if exec_order is None:
            exec_order = list(self.components.keys())

        for key in exec_order:
            if key not in self.components:
                raise KeyError(f"compile(): unknown component key '{key}'")

        # order of execution for each component
        self._exec = list(exec_order)

        state_names: List[str] = []
        state_bindings: List[Tuple[str, str]] = []

        # First, collect states from shafts (they own the N states)
        for shaft_key in sorted(self.shafts.keys()):
            shaft = self.shafts[shaft_key]
            local_state_names: List[str] = []

            if hasattr(shaft, "state_names") and callable(getattr(shaft, "state_names")):
                local_state_names = list(shaft.state_names())

            for local in local_state_names:
                state_names.append(f"shaft_{shaft_key}.{local}")
                state_bindings.append((f"shaft_{shaft_key}", local))

        # Then, collect states from components
        for comp_key in self._exec:
            comp = self.components[comp_key]
            local_state_names: List[str] = []

            if hasattr(comp, "state_names") and callable(getattr(comp, "state_names")):
                local_state_names = list(comp.state_names())

            for local in local_state_names:
                state_names.append(f"{comp_key}.{local}")
                state_bindings.append((comp_key, local))

        # vector structure of the conservation error equations
        error_names: List[str] = []
        error_bindings: List[Tuple[str, str]] = []
        for comp_key in self._exec:
            comp = self.components[comp_key]
            local_error_names: List[str] = []

            if hasattr(comp, "error_names") and callable(getattr(comp, "error_names")):
                local_error_names = list(comp.error_names())

            for local in local_error_names:
                error_names.append(f"{comp_key}.{local}")
                error_bindings.append((comp_key, local))

        # assign compile results to Engine
        self.state_names = state_names
        self.error_names = error_names
        self._state_bindings = state_bindings
        self._error_bindings = error_bindings

        # NxN equations consistency check
        if len(self.state_names) != len(self.error_names):
            raise RuntimeError(
                "compile(): inconsistent solver structure: "
                f"n_states={len(self.state_names)} vs n_errors={len(self.error_names)}.\n"
                f"state_names={self.state_names}\n"
                f"error_names={self.error_names}"
            )

        self._compiled = True


    def conservation_eq_errors(
        self,
        operating_point: Dict[str, Any],
        s: Optional[torch.Tensor] = None,
        return_context: bool = False,
        differentiable_bind: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Optional["EngineRunContext"]]:
        """Evaluate the conservation error vector E(s) without solving.

        Binds s into component states, runs the forward chain, and
        collects errors. This is the primary interface used by solvers
        and calibration loops.

        Parameters
        ----------
        operating_point : dict
            Must contain Tsa, Psa, Mach. Wf optional.
        s : torch.Tensor, optional
            Global state vector (n_states,). Defaults to current buffers.
        return_context : bool
            If True, also return an EngineRunContext with logged stations.
        differentiable_bind : bool
            Preserve autograd through the state binding step.

        Returns
        -------
        torch.Tensor or (torch.Tensor, EngineRunContext)
        """

        if not self._ready_cached:
            self._ensure_ready(require_design=True)

        if s is None:
            s_list = []
            for owner_key, local_state in self._state_bindings:
                # Check if this is a shaft state or component state
                if owner_key.startswith("shaft_"):
                    shaft_nr = owner_key.replace("shaft_", "")
                    owner = self.shafts[shaft_nr]
                else:
                    owner = self.components[owner_key]
                s_list.append(getattr(owner.states, local_state).reshape(1))
            s = torch.cat(s_list, dim=0).to(device=self.device, dtype=self.dtype)


        self._bind_states_from_s(s, detach=not differentiable_bind)

        # Build system dict (shared scratchpad for couplings)
        system = self._build_system_dict(operating_point)

        # Optional run context (detached logging)
        ctx = None
        if return_context:
            ctx = EngineRunContext(device=self.device)
            self._active_runcontext = ctx

            # Store inputs + state snapshot into context
            ctx.add_input("Tsa", system["Tsa"])
            ctx.add_input("Psa", system["Psa"])
            ctx.add_input("Mach", system["Mach"])
            if "Wf" in system:
                ctx.add_input("Wf", system["Wf"])

            for i, (comp_key, local_state) in enumerate(self._state_bindings):
                ctx.add_state(f"{comp_key}.{local_state}", s[i])

        try:
            # Run the chain once
            self.clear_live()
            self._run_chain(system=system)

            # Record system-level outputs for live probes (differentiable)
            # and context logging (detached). These are populated by components
            # during _run_chain (e.g. compressor writes N, PW_comp; nozzle writes FG).
            _system_keys = ("N", "PW_comp", "PW_turb", "FG")
            for k in _system_keys:
                if k in system and isinstance(system[k], torch.Tensor) and system[k].numel() == 1:
                    self.record_system_live(k, system[k])

            # Collect conservation errors
            r = self._collect_errors()

            if ctx is not None:
                for name, val in zip(self.error_names, r):
                    ctx.add_error(name, val.reshape(()))

                # Store system-level outputs into context
                for k in _system_keys:
                    if k in system and isinstance(system[k], torch.Tensor) and system[k].numel() == 1:
                        ctx.add_system(k, system[k])

        finally:
            self._active_runcontext = None

        if return_context:
            return r, ctx
        return r


    # ---------------------------------------------------------------------------
    # Input detection helpers
    # ---------------------------------------------------------------------------
    def _is_batch_input(self, operating_point: Dict[str, Any]) -> bool:
        """True if values are sequences (lists, arrays, 1-D+ tensors)."""
        if not operating_point:
            return False
        first_val = next(iter(operating_point.values()))
        # Single if scalar number
        if isinstance(first_val, (int, float)):
            return False
        # Single if 0-dim tensor
        if isinstance(first_val, torch.Tensor) and first_val.ndim == 0:
            return False
        # Batch otherwise (list, array, or tensor with ndim >= 1)
        return True

    def _single_to_batch(self, operating_point: Dict[str, Any]) -> Dict[str, list]:
        """Convert single operating point to batch format with B=1."""
        return {k: [v] for k, v in operating_point.items()}

    # ---------------------------------------------------------------------------
    # Internal single-point solver (used by forward)
    # ---------------------------------------------------------------------------
    def _solve_single_point(
        self,
        operating_point: Dict[str, Any],
        s0: torch.Tensor,
        tol: float,
        max_iter: int,
        verbose: bool,
        capture_errors: bool = False,
        simulation_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Solve a single operating point via scipy.optimize.root (Krylov).

        Override in a subclass to plug in a different solver.
        Returns dict with keys: s, converged, fnorm, n_iter, f.
        """
        error_contexts: List[EngineRunContext] = []
        iter_counter = [0]

        def _func(s: torch.Tensor) -> torch.Tensor:
            if capture_errors:
                r, ctx = self.conservation_eq_errors(
                    operating_point=operating_point,
                    s=s,
                    return_context=True,
                    differentiable_bind=True,
                )
                if ctx is not None:
                    ctx.simulation_id = simulation_id
                    ctx.newton_iter = iter_counter[0]
                    error_contexts.append(ctx)
                iter_counter[0] += 1
            else:
                r = self.conservation_eq_errors(
                    operating_point=operating_point,
                    s=s,
                    return_context=False,
                    differentiable_bind=True,
                )
            if isinstance(r, tuple):
                r = r[0]
            return r.reshape(-1)

        solve_out = scipy_solve(
            func=_func,
            s0=s0,
            tol=tol,
            max_iter=max_iter,
            method="krylov",
            verbose=verbose,
        )

        if capture_errors:
            solve_out["error_contexts"] = error_contexts

        return solve_out

    # ---------------------------------------------------------------------------
    # Main forward method (unified single + batch interface)
    # ---------------------------------------------------------------------------
    def forward(
        self,
        operating_point: Dict[str, Any],
        s0: Optional[torch.Tensor] = None,
        *,
        # Capture options
        probe_keys: Optional[tuple[str, ...]] = None,
        capture_full: bool = False,
        capture_errors: bool = False,
        # Solver settings
        tol: float = 1e-6,
        max_iter: int = 10,
        # Progress
        verbose: bool = False,
    ) -> BatchResult:
        """Solve the steady-state matching problem E(s) = 0.

        Accepts a single operating point (scalar values) or a batch
        (lists). Always returns a BatchResult.

        Parameters
        ----------
        operating_point : dict
            Must contain Tsa, Psa, Mach (scalars or lists). Wf optional.
        s0 : torch.Tensor, optional
            Initial state guess. Defaults to current component buffers.
        probe_keys : tuple of str, optional
            Station quantities to capture with gradients, e.g. ("T3", "P3").
        capture_full : bool
            Record full EngineRunContext per point (enables to_dataframe()).
        capture_errors : bool
            Record EngineRunContext per Newton iteration.
        tol : float
            Convergence tolerance.
        max_iter : int
            Maximum solver iterations.
        verbose : bool
            Show tqdm progress bar for batches.
        """
        self._ensure_ready(require_design=True)

        if not isinstance(operating_point, dict):
            raise TypeError(f"operating_point must be a dict, got {type(operating_point)}")
        if len(operating_point) == 0:
            raise ValueError("operating_point is empty")

        # Detect single vs batch input and normalize to batch format
        is_batch = self._is_batch_input(operating_point)
        if not is_batch:
            operating_points = self._single_to_batch(operating_point)
        else:
            operating_points = operating_point

        # Infer batch size B from one of the columns
        first_key = next(iter(operating_points.keys()))
        first_val = operating_points[first_key]
        if isinstance(first_val, dict):
            idx = list(first_val.keys())
            B = len(idx)

            def _get(col: str, i: int):
                return operating_points[col][idx[i]]
        else:
            B = len(first_val)

            def _get(col: str, i: int):
                return operating_points[col][i]

        n = self.n_states

        # Prepare initial state vector(s)
        if s0 is None:
            s0_single = self._s0_from_current_state_buffers()
            s0_batch = s0_single.expand(B, n).clone()
        else:
            s0_batch = self._tensor(s0)
            if s0_batch.ndim == 1:
                s0_batch = s0_batch.reshape(1, -1).expand(B, n).clone()
            elif s0_batch.shape != (B, n):
                raise ValueError(f"s0 must be (B,n) or (n,), got {tuple(s0_batch.shape)}")

        S = self._zeros(B, n)

        # Initialize probes dict if probe_keys specified
        probes: Optional[Dict[str, torch.Tensor]] = None
        if probe_keys is not None:
            probes = {k: self._zeros(B) for k in probe_keys}

        # Initialize contexts list if capture_full requested
        contexts: Optional[List[EngineRunContext]] = [] if capture_full else None

        # Initialize error contexts list if capture_errors requested
        error_contexts: Optional[List[EngineRunContext]] = [] if capture_errors else None

        converged = torch.zeros((B,), dtype=torch.bool, device=self.device)
        fnorm = self._zeros(B)
        n_iter_arr = torch.zeros((B,), dtype=torch.int64, device=self.device)

        # Progress bar
        pbar = None
        if verbose and B > 1:
            try:
                from tqdm.auto import tqdm
                pbar = tqdm(total=B, desc="forward", leave=False)
            except Exception:
                pbar = None

        conv_count = 0
        fail_count = 0
        it_sum = 0.0

        try:
            for b in range(B):
                op = {"Tsa": _get("Tsa", b), "Psa": _get("Psa", b), "Mach": _get("Mach", b)}
                if "Wf" in operating_points:
                    op["Wf"] = _get("Wf", b)

                solve_out = self._solve_single_point(
                    operating_point=op,
                    s0=s0_batch[b],
                    tol=tol,
                    max_iter=max_iter,
                    verbose=verbose if B == 1 else False,
                    capture_errors=capture_errors,
                    simulation_id=b,
                )

                # Collect error-level contexts if requested
                if capture_errors and "error_contexts" in solve_out:
                    error_contexts.extend(solve_out["error_contexts"])

                sb = solve_out["s"]
                S[b] = sb

                c = bool(solve_out.get("converged", False))
                converged[b] = c

                fn = solve_out.get("fnorm", torch.nan)
                fnorm[b] = fn if isinstance(fn, torch.Tensor) else self._tensor(fn)

                ni = solve_out.get("n_iter", -1)
                n_iter_arr[b] = ni if isinstance(ni, int) else int(ni)

                if c:
                    conv_count += 1
                else:
                    fail_count += 1

                if int(n_iter_arr[b].item()) >= 0:
                    it_sum += float(n_iter_arr[b].item())

                # Capture full context if requested
                if capture_full:
                    _, ctx = self.conservation_eq_errors(
                        operating_point=op, s=sb, return_context=True
                    )
                    contexts.append(ctx)
                elif probes is not None:
                    # Only run conservation_eq_errors for probes
                    _ = self.conservation_eq_errors(
                        operating_point=op,
                        s=sb,
                        return_context=False,
                        differentiable_bind=True,
                    )
                    for k in probe_keys:
                        if len(k) >= 2 and k[0] in {"T", "P", "W", "h", "s"} and k[1:].isdigit():
                            sid = int(k[1:])
                            probes[k][b] = self.get_station(sid)[k[0]]
                        else:
                            probes[k][b] = self.get_system(k)

                if pbar is not None:
                    done = b + 1
                    avg_it = it_sum / max(done, 1)
                    last_fn = float(fnorm[b].detach().cpu().item()) if isinstance(fnorm[b], torch.Tensor) else float(fnorm[b])
                    pbar.set_postfix(
                        conv=f"{conv_count}/{done}",
                        fail=fail_count,
                        avg_iter=f"{avg_it:.2f}",
                        last_fnorm=f"{last_fn:.2e}",
                    )
                    pbar.update(1)

        finally:
            if pbar is not None:
                pbar.close()

        # Compute aggregate stats
        n_converged = int(converged.sum().detach().cpu().item())
        n_failed = int((~converged).sum().detach().cpu().item())
        convergence_rate = float(converged.double().mean().detach().cpu().item())
        avg_n_iter = float(n_iter_arr[n_iter_arr >= 0].double().mean().detach().cpu().item()) if (n_iter_arr >= 0).any() else float("nan")
        max_n_iter = int(n_iter_arr.max().detach().cpu().item()) if B > 0 else -1

        return BatchResult(
            S=S,
            converged=converged,
            fnorm=fnorm,
            n_iter=n_iter_arr,
            n_total=B,
            n_converged=n_converged,
            n_failed=n_failed,
            convergence_rate=convergence_rate,
            avg_n_iter=avg_n_iter,
            max_n_iter=max_n_iter,
            probes=probes,
            _contexts=contexts,
            _error_contexts=error_contexts,
        )



    # ====================================================================================================
    # Design-point introspection (impl in core/engine_design.py)
    # ====================================================================================================
    design_point = property(_design_point)
    states_init = property(_states_init)
    design_summary = _design_summary
    _print_design_summary = _print_design_summary

    @property
    def n_states(self) -> int:
        return len(self.state_names)


    @property
    def n_errors(self) -> int:
        return len(self.error_names)


    def _validate_design_point(self) -> None:
        """Validate that all components have the required design-point data."""
        for comp_key, comp in self.components.items():
            check = getattr(comp, "_check_dp_ready", None)
            if callable(check):
                try:
                    check()
                except Exception as exc:  # noqa: BLE001 (explicitly re-raising with context)
                    raise RuntimeError(
                        f"Design point validation failed for component '{comp_key}': {exc}"
                    ) from exc

        self._design_validated = True


    def _ensure_ready(self, *, require_design: bool = False) -> None:
        """Compile if needed; optionally validate design-point data."""
        if not self._compiled:
            self.compile()

        if require_design and not self._design_validated:
            self._validate_design_point()

        self._ready_cached = True


    # ====================================================================================================
    # Runtime helpers
    # ====================================================================================================
    def _tensor(self, value, shape=None) -> torch.Tensor:
        """Create a tensor with the engine's dtype and device."""
        t = torch.as_tensor(value, dtype=self.dtype, device=self.device)
        return t.reshape(shape) if shape is not None else t

    def _zeros(self, *shape) -> torch.Tensor:
        """Create a zero tensor with the engine's dtype and device."""
        return torch.zeros(shape, dtype=self.dtype, device=self.device)

    def _ones(self, *shape) -> torch.Tensor:
        """Create a ones tensor with the engine's dtype and device."""
        return torch.ones(shape, dtype=self.dtype, device=self.device)

    def _build_system_dict(self, operating_point: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Convert operating-point scalars into the shared system dict of (1,1) tensors."""
        system: Dict[str, torch.Tensor] = {}
        system["Tsa"] = self._tensor(operating_point["Tsa"], (1, 1))
        system["Psa"] = self._tensor(operating_point["Psa"], (1, 1))
        system["Mach"] = self._tensor(operating_point["Mach"], (1, 1))
        system["Pamb"] = system["Psa"]

        # Ambient composition for Ambient
        system["Yamb"] = self.Yamb

        if "Wf" in operating_point:
            system["Wf"] = self._tensor(operating_point["Wf"], (1, 1))

        return system

    def _run_chain(self, system: Dict[str, torch.Tensor]) -> None:
        """Run forward() on every component in execution order (no solving)."""
        for comp_key in self._exec:
            comp = self.components[comp_key]
            comp.forward(self.gas, system=system)


    def _bind_states_from_s(self, s: torch.Tensor, *, detach: bool = False) -> None:
        """Distribute the global state vector s into component ParamStores.

        Bound values are views, preserving gradient flow unless detach=True.
        """
        if not self._compiled:
            raise RuntimeError("Engine must be compiled before binding states.")

        s = self._tensor(s).reshape(-1)
        if detach:
            s = s.detach()

        if s.numel() != len(self._state_bindings):
            raise ValueError(
                f"State vector length mismatch: got {s.numel()}, expected {len(self._state_bindings)}"
            )

        for i, (owner_key, local_state) in enumerate(self._state_bindings):
            # Check if this is a shaft state or component state
            if owner_key.startswith("shaft_"):
                shaft_nr = owner_key.replace("shaft_", "")
                owner = self.shafts[shaft_nr]
            else:
                owner = self.components[owner_key]
            owner.states.bind(local_state, s[i].reshape(()))


    def _collect_errors(self) -> torch.Tensor:
        """Concatenate component errors into the global error vector."""
        vals = []
        for comp_key, local_err in self._error_bindings:
            comp = self.components[comp_key]
            if local_err not in comp.errors:
                raise RuntimeError(
                    f"Missing error '{comp_key}.{local_err}': "
                    f"{comp_key}.errors does not contain key '{local_err}'."
                )
            e = comp.errors[local_err]
            vals.append(e.reshape(1).to(dtype=self.dtype))
        return torch.cat(vals, dim=0) if vals else self._zeros(0)


    # ====================================================================================================
    # Live probes (impl in core/engine_probes.py)
    # ====================================================================================================
    clear_live = _clear_live
    record_system_live = _record_system_live
    get_system = _get_system
    record_station_live = _record_station_live
    get_station = _get_station
    __getattr__ = _probe_getattr

    def _s0_from_current_state_buffers(self) -> torch.Tensor:
        """Assemble s0 from current component state buffers."""
        if not self._ready_cached:
            self._ensure_ready(require_design=True)

        s0 = self._zeros(len(self._state_bindings))
        for i, (owner_key, local_state) in enumerate(self._state_bindings):
            # Check if this is a shaft state or component state
            if owner_key.startswith("shaft_"):
                shaft_nr = owner_key.replace("shaft_", "")
                owner = self.shafts[shaft_nr]
            else:
                owner = self.components[owner_key]
            t = getattr(owner.states, local_state)
            if not isinstance(t, torch.Tensor) or t.numel() != 1:
                raise RuntimeError(
                    f"State buffer '{owner_key}.{local_state}' must be a scalar tensor; got {type(t)} shape={getattr(t, 'shape', None)}"
                )
            s0[i] = t.reshape(()).detach()
        return s0


    # ====================================================================================================
    # Training / adaptation (impl in core/engine_training.py)
    # ====================================================================================================
    freeze = _freeze
    unfreeze = _unfreeze
    trainable_parameters = _trainable_parameters
    _match_any = _match_any
    set_adaptation = _set_adaptation

    def plot_topology(
        self,
        show: bool = True,
        figsize: tuple[float, float] = (14, 5),
        show_inputs: bool = True,
        show_states: bool = True,
        show_errors: bool = True,
        show_stations: bool = True,
        show_title: bool = True,
        scale: float = 1.0,
        fontsize: int | None = None,
    ) -> "Figure":
        """Plot the gas-path topology as a schematic diagram.

        Shows component shapes, operating-point inputs, solver states,
        conservation errors, and station labels. Returns the Figure.
        """
        import matplotlib.pyplot as plt
        from .viz.topology import extract_chain_topology
        from .viz.architecture import plot_chain_topology

        topo = extract_chain_topology(self)

        fig, ax = plt.subplots(figsize=figsize)
        plot_chain_topology(
            topo,
            ax=ax,
            show_inputs=show_inputs,
            show_states=show_states,
            show_errors=show_errors,
            show_stations=show_stations,
            show_title=show_title,
            scale=scale,
            fontsize=fontsize,
        )

        if show:
            plt.show()

        return fig


