from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

import torch
import torch.nn as nn

from .data.batch_run_context import BatchRunContext
from .data.batch_result import BatchResult
from .thermodynamics.gas import initialize_reactorch_gas
from .thermodynamics.gas_state import GasState
from .solvers.batched_newton import batched_newton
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
)
from .core.engine_design import (
    _design_point,
    _states_init,
    design_summary as _design_summary,
    _print_design_summary,
)
from .core.flow_graph import build_flow_graph, validate_flow_graph
from .core.naming import (
    is_shaft_owner,
    shaft_number_from_owner,
    shaft_owner_name as _shaft_owner_name,
)
from .core.operating_point import (
    normalize_to_batch,
    build_system_dict,
)
from .core.validation import (
    validate_exec_order_topological,
    validate_system_key_ordering,
    validate_shaft_power_ordering,
    validate_state_dtypes_devices,
    validate_design_point,
)
from .helpers.interpolator import TorchCubicSplineMapInterpolator2D

JsonLikePath = Union[str, Path]

#: Shipped with the package, so the default works from any working directory.
#: It used to be the bare relative name "jetsurf.yaml", which only resolved if
#: you happened to be standing in a directory that had a copy.
DEFAULT_MECHANISM = Path(__file__).resolve().parent / "mechanisms" / "jetsurf.yaml"


def _batch_size(operating_point: Dict[str, Any]) -> int:
    """How many operating points a batch holds, read off any one input.

    Every input carries one value per point, so all of them are the same
    length; a scalar or 0-d tensor means a single point.
    """
    first_input = next(iter(operating_point.values()))
    if isinstance(first_input, (int, float)):
        return 1
    if isinstance(first_input, torch.Tensor):
        return 1 if first_input.ndim == 0 else first_input.shape[0]
    return len(first_input)


class Engine(nn.Module):
    """A gas turbine assembled from components and solved as one matching problem.

    At steady state an engine is not a feed-forward calculation. The compressor's
    operating point depends on the turbine's, which depends on the nozzle's, which
    depends back on the compressor's: every component has to satisfy its own mass,
    energy and work balance at the same time. TurboGrad writes that as a square
    system

        r(s, u; theta) = 0

    solved for the free states ``s`` (shaft speeds, map beta positions) at a given
    operating point ``u`` (ambient conditions, Mach, fuel flow), with ``theta`` the
    trainable parameters. Both ``s`` and ``r`` are assembled from whatever
    components were registered - the Engine holds no physics of its own, only the
    wiring, the solve, and the differentiable read-out.

    Build and run one::

        engine = Engine(mech_yaml="jetsurf.yaml")
        engine.add(Inlet(...)).add(TorchCompressor(...))   # gas path, in flow order
        engine.load_design_point("design.json")            # per-component design data
        engine.run_design_point({"Tsa": 288, ...})         # size the engine
        result = engine({"altitude": 10000, "Mach": 0.8})  # off-design solve

    `_run_gas_path` is where the simulation itself happens; `forward` wraps it in
    the Newton solve. The full algebra - station numbering, every component
    equation, symbol-to-field names - is in ``knowledge_base/math/equations.tex``.
    """

    def __init__(
        self,
        mech_yaml: JsonLikePath = DEFAULT_MECHANISM,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float64,
        debug: bool = False,
    ) -> None:
        super().__init__()

        self.debug = bool(debug)
        self.dtype = dtype
        # Canonicalize so device comparisons hold later: torch.device("mps") -> mps:0.
        requested_device = device if device is not None else torch.device("cpu")
        self.device = torch.empty(0, device=requested_device).device

        # Reads the Cantera mechanism once, here. Afterwards only `self.species`
        # (per-species constants) and `Yamb` are used; `self.gas` itself takes no
        # part in a solve.
        self.gas, _, self.Yamb = initialize_reactorch_gas(
            mech_yaml=Path(mech_yaml),
            device=self.device,
            dtype=self.dtype,
        )
        self._species = self.gas.species

        # Every registered component, keyed by name, plus the order compile()
        # will run them in - intake first, nozzle last.
        self.components = nn.ModuleDict()
        self.component_execution_order: list[str] = []
        self._compiled = False

        # Shaft number (as a string) -> Shaft. Created on demand, as rotating
        # components are added and declare which shaft they sit on.
        self.shafts = nn.ModuleDict()

        # The shape of the square system. Empty until compile() reads it off the
        # registered components; each binding says which module owns which entry.
        self.state_names: list[str] = []
        self.error_names: list[str] = []
        self._state_bindings: list[tuple[str, str]] = []
        self._error_bindings: list[tuple[str, str]] = []

        self._design_validated: bool = False
        self._ready_cached: bool = False

        # Gradient-carrying values recorded during the gas path, for probes.
        # Each station record holds the producing component's GasState under
        # "_gas" (T/P/W/h/s/rho are derived from it lazily, see
        # core/engine_probes.py) plus any extras (map outputs, throat area).
        self._live_stations: dict[int, dict[str, Any]] = {}
        self._live_system: dict[str, torch.Tensor] = {}


    # -------------------------
    # dtype / device movement
    # -------------------------
    def _apply(self, fn, recurse=True):
        """Override nn.Module._apply to sync plain attributes that .to()/.float()/etc. miss."""
        super()._apply(fn, recurse)
        sentinel = fn(torch.tensor(0.0, dtype=self.dtype, device=self.device))
        self.dtype = sentinel.dtype
        self.device = sentinel.device
        self.Yamb = fn(self.Yamb)
        self._species = self._species.to(device=self.device, dtype=self.dtype)
        # self.gas is only the construction-time mechanism loader, never touched
        # during a solve, so there is nothing to gain by moving it.
        if self._compiled:
            validate_state_dtypes_devices(
                self._state_bindings, self.dtype, self.device, self._state_owner
            )
        return self

    # -------------------------
    # API
    # -------------------------
    @property
    def species(self):
        """Per-species constants (molar masses, NASA-7 coefficients) from the
        mechanism. Immutable, and the only thing components need at runtime."""
        return self._species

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

        # A component is constructed before it knows its engine, so its buffers
        # defaulted to float64. Recast now that the backref exists.
        component.to(dtype=self.dtype, device=self.device)

        # The system's shape depends on who is registered, so adding invalidates it.
        self._compiled = False
        self._design_validated = False
        self._ready_cached = False

        self._attach_component_to_shaft(name, component)

        return self

    # -------------------------
    # Shaft Management
    # -------------------------
    def _attach_component_to_shaft(self, name: str, component: nn.Module) -> None:
        """Attach a component to its shaft if it declares shaft_nr."""
        shaft_nr = getattr(component, "shaft_nr", None)
        if shaft_nr is None:
            return

        shaft = self._ensure_shaft(shaft_nr)

        attach_fn = getattr(component, "_attach_to_shaft", None)
        if callable(attach_fn):
            attach_fn(shaft)

    def _ensure_shaft(self, shaft_nr: int) -> Shaft:
        """Get or create a shaft by number."""
        key = str(shaft_nr)
        if key not in self.shafts:
            shaft = Shaft(shaft_nr=shaft_nr)
            shaft.set_engine(self)
            shaft.to(dtype=self.dtype, device=self.device)  # see Engine.add() note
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
            Skip components absent from the design_payload instead of raising.
        """

        def _read_design_payload(design: Union[Dict[str, Any], JsonLikePath]) -> Dict[str, Any]:
            if isinstance(design, dict):
                design_payload = design
            else:
                path = Path(design)
                with path.open("r", encoding="utf-8") as handle:
                    design_payload = json.load(handle)

            if not isinstance(design_payload, dict):
                raise TypeError("Design JSON must contain a top-level object/dict.")
            return design_payload

        design_payload = _read_design_payload(design)

        for component_name, component in self.components.items():
            component_design = design_payload.get(component_name)

            if component_design is None:
                if ignore_missing_components:
                    continue
                raise KeyError(f"Design config missing component '{component_name}'.")

            if not isinstance(component_design, dict):
                raise TypeError(f"Design config for '{component_name}' must be a dict.")

            if not hasattr(component, "apply_design"):
                raise AttributeError(
                    f"Component '{component_name}' does not implement apply_design(). "
                    "Make it inherit Component or add apply_design()."
                )

            component.apply_design(strict=strict, allow_new=allow_new, **component_design)

        # Any design update invalidates prior validation.
        self._design_validated = False

        return self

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

        system = build_system_dict(
            operating_point, dtype=self.dtype, device=self.device, Yamb=self.Yamb
        )

        # Design sizing is a one-off calibration, not part of any gradient path.
        with torch.no_grad():
            self._run_gas_path(system, design=True)

        self._design_validated = True

        return self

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

        self.component_execution_order = list(exec_order)

        # An impossible topology (dangling inlet, two producers on one station,
        # a cycle) otherwise surfaces much later as mysterious non-convergence.
        # Catch it here, where the error can name the offending station.
        self.flow_graph = build_flow_graph(self.components)
        validate_flow_graph(self.flow_graph)
        validate_exec_order_topological(self.component_execution_order, self.flow_graph)
        validate_system_key_ordering(self.component_execution_order, self.components)
        validate_shaft_power_ordering(self.component_execution_order, self.components, self.shafts, self.flow_graph)

        state_names: List[str] = []
        state_bindings: List[Tuple[str, str]] = []

        # Shafts first (they own the speed states), then components in exec order.
        # This ordering is the contract that fixes what each column of s means.
        for shaft_number in sorted(self.shafts.keys()):
            shaft = self.shafts[shaft_number]
            component_state_names: List[str] = []

            if hasattr(shaft, "state_names") and callable(getattr(shaft, "state_names")):
                component_state_names = list(shaft.state_names())

            for state_name in component_state_names:
                owner_name = _shaft_owner_name(shaft_number)
                state_names.append(f"{owner_name}.{state_name}")
                state_bindings.append((owner_name, state_name))

        for component_name in self.component_execution_order:
            component = self.components[component_name]
            component_state_names: List[str] = []

            if hasattr(component, "state_names") and callable(getattr(component, "state_names")):
                component_state_names = list(component.state_names())

            for state_name in component_state_names:
                state_names.append(f"{component_name}.{state_name}")
                state_bindings.append((component_name, state_name))

        # Errors follow each component's @error declaration order, states
        # follow shaft-then-registration order, so state[i] and error[i] are
        # NOT the same component. Newton doesn't care (permuting r permutes
        # the rows of J with it); anything that does should read the pairing
        # off _state_bindings/_error_bindings instead of assuming it.
        error_names: List[str] = []
        error_bindings: List[Tuple[str, str]] = []
        for component_name in self.component_execution_order:
            component = self.components[component_name]
            component_error_names: List[str] = []

            if hasattr(component, "error_names") and callable(getattr(component, "error_names")):
                component_error_names = list(component.error_names())

            for error_name in component_error_names:
                error_names.append(f"{component_name}.{error_name}")
                error_bindings.append((component_name, error_name))

        self.state_names = state_names
        self.error_names = error_names
        self._state_bindings = state_bindings
        self._error_bindings = error_bindings

        # Newton needs as many equations as unknowns. A mismatch means a
        # component declared a state without the error that pins it (or vice
        # versa), so say which ones rather than failing later inside the solver.
        if len(self.state_names) != len(self.error_names):
            raise RuntimeError(
                "compile(): inconsistent solver structure: "
                f"n_states={len(self.state_names)} vs n_errors={len(self.error_names)}.\n"
                f"state_names={self.state_names}\n"
                f"error_names={self.error_names}"
            )

        self._compiled = True
        validate_state_dtypes_devices(
            self._state_bindings, self.dtype, self.device, self._state_owner
        )

        return self

    def topology_summary(self) -> str:
        """Human-readable summary of the compiled flow graph.

        Lists components in exec order with their gas ports, the edges
        between them (by station number), off-path components, and shafts
        with their members. Read-only introspection over `self.flow_graph`
        (set by `compile()`) — safe to call in notebooks or tests.
        """
        if not self._compiled or getattr(self, "flow_graph", None) is None:
            raise RuntimeError("topology_summary(): call compile() first.")

        graph = self.flow_graph
        lines: List[str] = ["Execution order:"]
        for i, component_name in enumerate(self.component_execution_order):
            component = self.components[component_name]
            inlets, outlets = component.gas_ports()
            if component_name in graph.off_path:
                lines.append(f"  {i}: {component_name} (off gas-path)")
            else:
                lines.append(
                    f"  {i}: {component_name}  inlets={inlets} outlets={outlets}"
                )

        lines.append("Edges (station: producer -> consumer):")
        for station in sorted(graph.station_producer):
            producer = graph.station_producer[station]
            for consumer in graph.station_consumers.get(station, []):
                lines.append(f"  {station}: {producer} -> {consumer}")

        off_path = sorted(graph.off_path)
        if off_path:
            lines.append(f"Off-path components: {off_path}")

        lines.append("Shafts:")
        for shaft_number in sorted(self.shafts.keys()):
            members = self.shafts[shaft_number].get_components()
            lines.append(f"  shaft_{shaft_number}: {members}")

        return "\n".join(lines)

    def physics_errors(
        self,
        operating_point: Dict[str, Any],
        s: Optional[torch.Tensor] = None,
        differentiable_bind: bool = False,
    ) -> torch.Tensor:
        """How far the off-design system is from closing, at state ``s``, without solving.

        Each entry is one component's conservation discrepancy: mass flow that
        does not match across a station, energy that does not balance, or shaft
        power that compressor and turbine do not agree on. An all-zero vector
        means the engine is matched - which is exactly what the Newton solver
        drives ``s`` towards.

        Binds ``s`` into the component states, walks the gas path once, and
        stacks what each component reports. This is the residual the solver
        calls; it is also the honest way to inspect a state by hand.

        Parameters
        ----------
        operating_point : dict
            Must contain Tsa, Psa, Mach. Wf optional.
            Values should be one entry per operating point (batch format).
        s : torch.Tensor, optional
            Global state vector ``(n_points, n_states)``. Defaults to current buffers.
        differentiable_bind : bool
            Preserve autograd through the state binding step.

        Returns
        -------
        torch.Tensor
            Error vector, shape ``(n_points, n_states)``.
        """

        if not self._ready_cached:
            self._ensure_ready(require_design=True)

        self._clear_state_bindings()

        if s is None:
            s0 = self._s0_from_current_state_buffers()      # (n_states,)
            n_points = _batch_size(operating_point)
            s = s0.unsqueeze(0).expand(n_points, -1).clone()  # (n_points, n_states)

        self._bind_states_from_s(s, detach=not differentiable_bind)

        system = build_system_dict(
            operating_point, dtype=self.dtype, device=self.device, Yamb=self.Yamb
        )

        self.clear_live()
        self._run_gas_path(system, design=False)

        # Components carry N as a fraction of design; the shaft owns the
        # physical rpm, so publish it here for probes and reporting.
        for shaft_number, shaft in self.shafts.items():
            system[f"N{shaft.shaft_nr}"] = shaft.N_physical

        # Bare "N" is ambiguous the moment there are two shafts, so it exists
        # only on single-shaft engines. Multi-shaft callers use N1/N2.
        if len(self.shafts) == 1:
            system["N"] = next(iter(self.shafts.values())).N_physical

        # Installed performance, assembled from what the components booked:
        # the nozzles' gross thrust against the inlets' ram drag, and the fuel
        # that bought the difference. Guarded rather than assumed - a partial
        # engine built without a nozzle or an inlet has neither term, and a
        # compressor rig has no fuel flow.
        if "FG" in system and "RD" in system:
            FN = system["FG"].reshape(-1) - system["RD"].reshape(-1)
            system["FN"] = FN
            if "Wf" in system:
                # g/s/kN, GSPy's unit: Wf is kg/s and thrust is kN.
                system["TSFC"] = system["Wf"].reshape(-1) / FN * 1000.0

        recorded_system_keys = ("N", "PW_comp", "PW_turb", "FG", "RD", "FN", "TSFC")
        for k in recorded_system_keys:
            if k in system and isinstance(system[k], torch.Tensor):
                self.record_system_live(k, system[k])

        for k in system:
            if k.startswith("N") and k[1:].isdigit() and isinstance(system[k], torch.Tensor):
                self.record_system_live(k, system[k])

        if "Wf" in system and isinstance(system["Wf"], torch.Tensor):
            self.record_system_live("Wf", system["Wf"])

        errors = self._collect_errors(is_batch=True)
        return errors


    # ---------------------------------------------------------------------------
    # Solver
    # ---------------------------------------------------------------------------
    def _solve(
        self,
        operating_point: Dict[str, Any],
        s0: torch.Tensor,
        tol: float,
        max_iter: int,
        jacobian: str = "autograd",
        verbose: bool = False,
        ift: bool = True,
    ) -> Dict[str, Any]:
        """Solve every operating point in the batch simultaneously, via batched Newton.

        Parameters
        ----------
        operating_point : dict
            Batch-format operating point (one value per point).
        s0 : torch.Tensor
            Initial guesses, shape ``(n_points, n_states)``.
        ift : bool
            Whether to run the post-loop IFT corrector (see
            :func:`batched_newton`). Callers that will read neither
            ``x_ift`` nor ``J`` from the result should pass ``False`` to
            skip an extra grad-enabled chain eval and its backward.

        Returns dict with keys: s, converged, fnorm, n_iter, f.
        """
        # Same operating point, every value as a tensor so it can be sliced by
        # row below. Values that are already tensors pass through untouched, so
        # a differentiable input (e.g. altitude) keeps its graph.
        operating_point_tensors = {
            name: (
                value if isinstance(value, torch.Tensor)
                else torch.as_tensor(value, dtype=self.dtype, device=self.device)
            )
            for name, value in operating_point.items()
        }

        def evaluate_errors(
            s: torch.Tensor, point_indices: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            # As points converge, batched_newton stops solving them and asks
            # only about the rest, identifying them by their original index.
            # The operating point has to be sliced the same way, or a point
            # gets solved against another point's inputs.
            point = (
                operating_point_tensors if point_indices is None
                else {
                    name: value.index_select(0, point_indices)
                    for name, value in operating_point_tensors.items()
                }
            )
            return self.physics_errors(
                operating_point=point,
                s=s,
                differentiable_bind=True,
            )

        solver_output = batched_newton(
            func=evaluate_errors,
            x0=s0,
            tol=tol,
            max_iter=max_iter,
            jacobian=jacobian,
            verbose=verbose,
            ift=ift,
        )
        solver_output["s"] = solver_output.pop("x")
        return solver_output

    def _check_map_domains(self) -> None:
        """Warn if the solved state ran any component map off its tabulated map domain.

        Interpolators record out-of-domain hits on every call; this is the one
        place that reports them. The record read here is always the settled
        state, not a mid-Newton excursion, because the solver's last act is a
        residual evaluation at the final iterate.
        """
        reports = []
        for name, module in self.named_modules():
            if isinstance(module, TorchCubicSplineMapInterpolator2D):
                report = module.oob_report()
                if report is not None:
                    reports.append(f"{name}: {report}")
        if reports:
            warnings.warn(
                "Component map extrapolation: the solved state queried one "
                "or more maps outside their tabulated domain -- "
                + "; ".join(reports)
                + ". Results may be unphysical or reflect degraded solver "
                "convergence; consider tightening the operating envelope "
                "or extending the map table.",
                stacklevel=2,
            )

    # ---------------------------------------------------------------------------
    # Main forward method
    # ---------------------------------------------------------------------------
    def forward(
        self,
        operating_point: Dict[str, Any],
        s0: Optional[torch.Tensor] = None,
        *,
        probe_keys: Optional[tuple[str, ...]] = None,
        capture_full: bool = False,
        tol: Optional[float] = None,
        max_iter: int = 10,
        jacobian: str = "autograd",
        verbose: bool = False,
    ) -> BatchResult:
        """Solve the engine at one or more operating points: find s where r(s, u) = 0.

        Accepts a single operating point (scalar values) or a batch
        (lists). A scalar input is treated as a batch of one.
        Every point in the batch is solved simultaneously, each with its own
        convergence status. Always returns a :class:`BatchResult`.

        Parameters
        ----------
        operating_point : dict
            Must contain Tsa, Psa, Mach (scalars or lists). Wf optional.
        s0 : torch.Tensor, optional
            Initial state guess ``(n_states,)`` or ``(n_points, n_states)``. Defaults to current
            component buffers.
        probe_keys : tuple of str, optional
            Station quantities to capture with gradients, e.g. ("T3", "P3").
        capture_full : bool
            Record a BatchRunContext at convergence (enables to_dataframe()).
        tol : float or None
            Convergence tolerance. When ``None`` (default), derived from
            the engine's dtype: ``1e-5`` for float64, looser for float32.
        max_iter : int
            Maximum Newton iterations.
        jacobian : {"autograd", "fd"}
            Solver Jacobian mode (see :func:`batched_newton`). "autograd"
            (default) is exact and needs one grad-enabled chain eval per
            iteration instead of 2n finite-difference evals.
        verbose : bool
            Print iteration diagnostics from the solver.
        """
        self._ensure_ready(require_design=True)

        if not isinstance(operating_point, dict):
            raise TypeError(f"operating_point must be a dict, got {type(operating_point)}")
        if len(operating_point) == 0:
            raise ValueError("operating_point is empty")

        operating_points = normalize_to_batch(operating_point)

        n_points = _batch_size(operating_points)
        n_states = self.n_states

        # Stale bindings would shadow the state buffers s0 is read from below.
        self._clear_state_bindings()

        # Newton needs a starting engine. Absent a caller-supplied one, that is
        # the design point, which is why run_design_point() must precede this.
        if s0 is None:
            s0_single = self._s0_from_current_state_buffers()
            s0_batch = s0_single.expand(n_points, n_states).clone()

            if "N1" in operating_points:
                self._apply_n1_initial_guess(s0_batch, operating_points)
        else:
            s0_batch = self._tensor(s0)
            if s0_batch.ndim == 1:
                s0_batch = s0_batch.reshape(1, -1).expand(n_points, n_states).clone()
            elif s0_batch.shape != (n_points, n_states):
                raise ValueError(
                    "s0 must be (n_points, n_states) or (n_states,), "
                    f"got {tuple(s0_batch.shape)}"
                )

        solve_out = self._solve(
            operating_point=operating_points,
            s0=s0_batch,
            tol=tol,
            max_iter=max_iter,
            jacobian=jacobian,
            verbose=verbose,
            ift=capture_full or probe_keys is not None,
        )

        S = solve_out["s"]
        S_ift = solve_out["x_ift"]  # IFT-corrected: value ≈ S, grad = −J⁻¹ ∂r/∂θ
        converged = solve_out["converged"]
        fnorm = solve_out["fnorm"]
        n_iter_arr = solve_out["n_iter"]

        # The solve ran under no_grad, so nothing above carries a gradient. To
        # read differentiable outputs the gas path is walked once more at the
        # settled state. S_ift is numerically S but carries the implicit term
        # ds*/dtheta, so this one pass yields the full dy/dtheta.
        probes: Optional[Dict[str, torch.Tensor]] = None
        batch_ctx: Optional[BatchRunContext] = None

        if capture_full or probe_keys is not None:
            # Run non-converged rows at s0 instead of their diverged final
            # iterate, which can be wild enough to produce NaN inside a
            # shared trainable map. Since 0 * NaN = NaN, one such row would
            # poison that map's batch-summed parameter gradient for every
            # other row too. NaN-ing the probe values below is too late by
            # then: the backward graph already exists.
            S_probe = torch.where(
                converged.unsqueeze(-1), S_ift, s0_batch.detach()
            )
            _ = self.physics_errors(
                operating_point=operating_points,
                s=S_probe,
                differentiable_bind=True,
            )

            if capture_full:
                batch_ctx = self._collect_batch_context(
                    operating_points=operating_points,
                    S=S,
                    final_errors=solve_out["f"],
                    converged=converged,
                )

            if probe_keys is not None:
                probes = {}
                for k in probe_keys:
                    if len(k) >= 2 and k[0] in {"T", "P", "W", "h", "s"} and k[1:].isdigit():
                        station = int(k[1:])
                        probes[k] = self.get_station(station)[k[0]]
                    else:
                        probes[k] = self.get_system(k)
                if not bool(converged.all()):
                    # A failed sample would otherwise hand back a finite,
                    # plausible-looking number that is not a solution. NaN is
                    # loud; converged rows keep their graph through torch.where.
                    probes = {
                        k: torch.where(converged, v, torch.full_like(v, float("nan")))
                        for k, v in probes.items()
                    }

        self._check_map_domains()

        n_converged = int(converged.sum().item())
        n_failed = n_points - n_converged
        convergence_rate = n_converged / max(n_points, 1)
        if n_failed > 0:
            failed_idx = (~converged).nonzero(as_tuple=True)[0].tolist()
            shown_indices = ", ".join(str(i) for i in failed_idx[:10])
            if len(failed_idx) > 10:
                shown_indices += ", ..."
            warnings.warn(
                f"{n_failed}/{n_points} operating points did not converge "
                f"(sample indices: {shown_indices}). Their probes and to_dataframe() "
                "rows are NaN by design. Inspect result.converged and "
                "result.fnorm, and check the corresponding operating-point "
                "values.",
                stacklevel=2,
            )
        converged_iters = n_iter_arr[converged]
        avg_n_iter = (
            float(converged_iters.float().mean().item())
            if converged_iters.numel() > 0 else float("nan")
        )
        max_n_iter = int(n_iter_arr.max().item()) if n_points > 0 else -1

        return BatchResult(
            S=S,
            converged=converged,
            fnorm=fnorm,
            n_iter=n_iter_arr,
            n_total=n_points,
            n_converged=n_converged,
            n_failed=n_failed,
            convergence_rate=convergence_rate,
            avg_n_iter=avg_n_iter,
            max_n_iter=max_n_iter,
            probes=probes,
            _batch_context=batch_ctx,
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


    def _ensure_ready(self, *, require_design: bool = False) -> None:
        """Compile if needed; optionally validate design-point data."""
        if not self._compiled:
            self.compile()

        if require_design and not self._design_validated:
            validate_design_point(self.components)
            self._design_validated = True

        self._ready_cached = True


    # ====================================================================================================
    # Runtime helpers
    # ====================================================================================================
    def _tensor(self, value, shape=None) -> torch.Tensor:
        """Create a tensor with the engine's dtype and device."""
        tensor = torch.as_tensor(value, dtype=self.dtype, device=self.device)
        return tensor.reshape(shape) if shape is not None else tensor

    def _zeros(self, *shape) -> torch.Tensor:
        """Create a zero tensor with the engine's dtype and device."""
        return torch.zeros(shape, dtype=self.dtype, device=self.device)

    def _ones(self, *shape) -> torch.Tensor:
        """Create a ones tensor with the engine's dtype and device."""
        return torch.ones(shape, dtype=self.dtype, device=self.device)

    def _run_gas_path(
        self, system: Dict[str, torch.Tensor], *, design: bool,
    ) -> None:
        """Walk the gas path once: every component, intake to nozzle, in exec order.

        This is the simulation itself. `run_design_point()` calls it once with
        ``design=True`` to size the engine; every Newton iteration calls it with
        ``design=False`` to evaluate the current guess.

        Gas hands off component to component through `self.station_gas`, keyed by
        station number. `compile()` has already proved the order is topological,
        so a component's inlet station is always filled by the time it runs.
        """
        n_points = system["Tsa"].shape[0]

        # Shafts re-accumulate PW from zero each pass. Component scratch
        # (self.W, self.PR, ...) is cleared here rather than at pass end so
        # it stays readable afterwards, and so a finished solve's autograd
        # graph stops being reachable as soon as the next pass begins.
        for shaft_number in self.shafts:
            self.shafts[shaft_number].reset_power(n_points)
        for component_name in self.component_execution_order:
            self.components[component_name].clear_forward_scratch()

        # Rebuilt every pass: reusing gas across Newton iterations would feed
        # the previous iterate's tensors (and graph) into this one.
        self.station_gas: Dict[int, GasState] = {}

        for component_name in self.component_execution_order:
            component = self.components[component_name]
            inlets, outlets = component.gas_ports()

            # A source (no inlet, e.g. Ambient) builds its own first GasState.
            gas_in = self.station_gas[inlets[0]] if inlets else None

            component._outlet_states = {}
            if design and hasattr(component, "forward_design") and callable(component.forward_design):
                gas_out = component.forward_design(gas_in, system=system)
            else:
                gas_out = component.forward(gas_in, system=system)

            if outlets:
                self.station_gas[component.stationout] = gas_out

            # Splitters publish extra outlets beyond stationout (e.g. the
            # fan's bypass duct exit).
            for station, outlet in component._outlet_states.items():
                self.station_gas[station] = GasState(
                    T=outlet["T"], P=outlet["P"], Y=outlet["Y"], W=outlet["W"],
                    species=self.species,
                )


    def _clear_state_bindings(self) -> None:
        """Clear all ParamStore bindings on shafts and components."""
        for owner_name, _ in self._state_bindings:
            self._state_owner(owner_name).states.clear_bindings()

    def _bind_states_from_s(self, s: torch.Tensor, *, detach: bool = False) -> None:
        """Bind the global state vector s into component state stores.

        Supports a single state vector (n_states,) and a batch (n_points, n_states).
        """
        if not self._compiled:
            raise RuntimeError("Engine must be compiled before binding states.")

        s = self._tensor(s)
        if detach:
            s = s.detach()

        n_states = len(self._state_bindings)

        if s.ndim == 1:
            if s.numel() != n_states:
                raise ValueError(
                    f"State vector length mismatch: got {s.numel()}, expected {n_states}"
                )
            for i, (owner_name, state_name) in enumerate(self._state_bindings):
                owner = self._state_owner(owner_name)
                owner.states.bind_unchecked(state_name, s[i].reshape(()))

        elif s.ndim == 2:
            if s.shape[1] != n_states:
                raise ValueError(
                    f"State vector width mismatch: got {s.shape[1]}, expected {n_states}"
                )
            for i, (owner_name, state_name) in enumerate(self._state_bindings):
                owner = self._state_owner(owner_name)
                owner.states.bind_unchecked(state_name, s[:, i:i+1])  # (n_points, 1)

        else:
            raise ValueError(f"s must be 1-D or 2-D, got ndim={s.ndim}")

    def _state_owner(self, owner_name: str):
        """Resolve a state-binding owner name to the shaft or component that owns it.

        Components are checked first, so a component legitimately named
        "shaft_something" resolves to itself rather than being mistaken for
        the prefixed name of a shaft (see `core/naming.py`).
        """
        if owner_name in self.components:
            return self.components[owner_name]
        if is_shaft_owner(owner_name):
            shaft_number = shaft_number_from_owner(owner_name)
            if shaft_number in self.shafts:
                return self.shafts[shaft_number]
        raise KeyError(
            f"No component or shaft owns state entries named '{owner_name}'. "
            f"Components: {list(self.components.keys())}; "
            f"shafts: {[_shaft_owner_name(k) for k in self.shafts.keys()]}."
        )

    def _collect_errors(self, *, is_batch: bool = False) -> torch.Tensor:
        """Concatenate component errors into the global error vector.

        Supports a single error vector (n_states,) and a batch (n_points, n_states).
        """
        error_values = []
        for component_name, error_name in self._error_bindings:
            component = self.components[component_name]
            if error_name not in component.errors:
                raise RuntimeError(
                    f"Missing error '{component_name}.{error_name}': "
                    f"{component_name}.errors does not contain key '{error_name}'."
                )
            error = component.errors[error_name].to(dtype=self.dtype)
            if is_batch:
                error_values.append(error.reshape(-1))   # (n_points,)
            else:
                error_values.append(error.reshape(()))   # scalar
        if not error_values:
            return self._zeros(0)

        if is_batch:
            return torch.stack(error_values, dim=-1)     # (n_points, n_states)
        return torch.stack(error_values, dim=0)          # (n_states,)


    def _collect_batch_context(
        self,
        operating_points: Dict[str, Any],
        S: torch.Tensor,
        final_errors: torch.Tensor,
        converged: Optional[torch.Tensor] = None,
    ) -> BatchRunContext:
        """Build a BatchRunContext from live probes, solver output, and component state.

        When ``converged`` is given, all result columns (states, thermo,
        system, errors) of non-converged samples are set to NaN - those rows
        are last-Newton-iterate values, not solutions. Input columns are kept
        so failing operating points remain identifiable; raw diagnostics live
        on the ``BatchResult`` itself (``S``, ``fnorm``, ``converged``).
        """
        n_points = S.shape[0]
        ctx = BatchRunContext(B=n_points, device=self.device)

        # --- Inputs from operating_points ---
        for key in ("Tsa", "Psa", "Mach", "Wf", "N1"):
            if key in operating_points:
                ctx.inputs[key] = self._tensor(operating_points[key]).reshape(-1).detach().clone()

        # --- States from solver output ---
        for i, (component_name, state_name) in enumerate(self._state_bindings):
            ctx.states[f"{component_name}.{state_name}"] = S[:, i].detach().clone()

        # --- Thermo + extras from live stations ---
        # get_station() derives h/s/rho from the recorded GasState here,
        # the one place a solve-wide capture actually reads them.
        for station in self._live_stations:
            station_data = self.get_station(station)
            for key, value in station_data.items():
                column = value.reshape(-1).detach().clone()
                # A design-point constant is the same for every point; widen it
                # so every column of the table has one row per point.
                if column.shape[0] == 1 and n_points > 1:
                    column = column.expand(n_points).clone()
                ctx.thermo[f"{key}{station}"] = column

        # --- System from live system ---
        for key, value in self._live_system.items():
            column = value.reshape(-1).detach().clone()
            if column.shape[0] == 1 and n_points > 1:
                column = column.expand(n_points).clone()
            ctx.system[key] = column

        # --- Errors from solver residuals ---
        for i, name in enumerate(self.error_names):
            ctx.errors[name] = final_errors[:, i].detach().clone()

        # --- Params (adapt_*) from components ---
        for component_name in self.component_execution_order:
            component = self.components[component_name]
            for attr_name in dir(component):
                if not attr_name.startswith("adapt_"):
                    continue
                attr = getattr(component, attr_name, None)
                if isinstance(attr, torch.nn.Parameter):
                    ctx.params[f"{component.name}.{attr_name}"] = attr.detach().clone()

        if converged is not None and not bool(converged.all()):
            failed = ~converged
            for column_group in (ctx.states, ctx.thermo, ctx.system, ctx.errors):
                for column in column_group.values():
                    if torch.is_floating_point(column):
                        column[failed] = float("nan")

        return ctx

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
        for i, (owner_name, state_name) in enumerate(self._state_bindings):
            owner = self._state_owner(owner_name)
            buffer = getattr(owner.states, state_name)
            if not isinstance(buffer, torch.Tensor) or buffer.numel() != 1:
                raise RuntimeError(
                    f"State buffer '{owner_name}.{state_name}' must be a scalar "
                    f"tensor; got {type(buffer)} shape={getattr(buffer, 'shape', None)}"
                )
            s0[i] = buffer.reshape(()).detach()
        return s0

    def _apply_n1_initial_guess(
        self,
        s0_batch: torch.Tensor,
        operating_points: Dict[str, Any],
    ) -> None:
        """Set per-sample initial guesses for N1-control mode (in-place).

        Uses the cube-law approximation: Wf/Wfdes ~ (N1/Ndes)^3 and
        sets the controlled shaft's N state to N1_target/Ndes_ref.
        """
        from .modules.fuel_control import FuelControl

        N1_targets = self._tensor(operating_points["N1"]).reshape(-1)

        fuel_control = None
        for component in self.components.values():
            if isinstance(component, FuelControl):
                fuel_control = component
                break
        if fuel_control is None:
            return

        controlled_shaft_nr = fuel_control.shaft_nr
        Ndes = fuel_control.shaft.Ndes_ref.to(self.dtype)
        n1_ratio = N1_targets / Ndes

        for i, (owner_name, state_name) in enumerate(self._state_bindings):
            if owner_name == fuel_control.name and state_name == "Wf":
                s0_batch[:, i] = n1_ratio ** 3
            elif owner_name == _shaft_owner_name(controlled_shaft_nr) and state_name == "N":
                s0_batch[:, i] = n1_ratio


    # ====================================================================================================
    # Training / adaptation (impl in core/engine_training.py)
    # ====================================================================================================
    freeze = _freeze
    unfreeze = _unfreeze
    trainable_parameters = _trainable_parameters
    _match_any = _match_any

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

        topology = extract_chain_topology(self)

        fig, ax = plt.subplots(figsize=figsize)
        plot_chain_topology(
            topology,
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


