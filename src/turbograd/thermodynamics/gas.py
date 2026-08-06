from __future__ import annotations
from pathlib import Path

import torch

from . import properties as props
from .properties import SpeciesData
from .thermo import Thermo


# copied from f_global, GSPy
Air_composition = [
    ("CO2", 0.00048469, 0.000412, 0.0020),
    ("O2",  0.2314151,  0.20946,  1.0000),
    ("Ar",  0.0129159,  0.00934,  0.0446),
    ("N2",  0.75518431, 0.78084,  3.7279),
]

# can be imported in other component modules
T_standard_ref = 298.15 # K
P_standard_ref = 101325.0 # Pa

# The only species that are ever nonzero here: dry air, plus the H2O that
# combustion produces. A full mechanism like jetsurf.yaml declares 348, and
# carrying 343 permanently-zero columns through every property matmul is
# pure width for no information.
#
# Safe because unknown names fail loudly: `SpeciesData.species_index()`
# raises rather than returning a zeroed column. A component that needs a new
# species will say so - add it here.
ACTIVE_SPECIES: tuple[str, ...] = ("O2", "CO2", "H2O", "Ar", "N2")


def build_air_mass_string() -> str:
    """Format Air_composition as a Cantera-style mass-fraction string."""
    s = ""
    for species, massfraction, molefraction, O2_norm_molefraction in Air_composition:
        if s != "":
            s += ", "
        s += f"{species}:{massfraction}"
    return s


def initialize_reactorch_gas(
    mech_yaml: str | Path,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float64,
):
    """Create a Thermo object initialised with standard air composition.

    Returns (sol, air_mass_string, Y_ambient).
    """
    mech_yaml = Path(mech_yaml)

    sol = Thermo(
            mech_yaml=mech_yaml,
            device=device,
            dtype=dtype,
            is_clip=False,
            is_norm=False,
        )

    nsp = sol.n_species

    # Initialize from mole fractions (the reliable atmospheric datum) and let
    # Cantera convert to mass fractions.  This matches GSPy's ambient, which
    # calls gas.TPX with mole fracs.  Using the hardcoded mass fractions in
    # Air_composition directly gives a wrong CO2 mass fraction (~0.000485
    # instead of the correct ~0.000626), causing h_air_initial to be ~1261
    # J/kg too high at compressor-exit temperatures and shifting T4 by ~1 K.
    sol.gas.TPX = T_standard_ref, P_standard_ref, {
        name: x for name, _, x, _ in Air_composition
    }
    Y = torch.tensor(sol.gas.Y.copy(), dtype=dtype, device=device).unsqueeze(0)

    # Narrow to the active species set (see ACTIVE_SPECIES above) -- except
    # on MPS. A narrow (5-wide) species dimension triggers a reproducible
    # MPS backend bug in backward (torch.AcceleratorError, garbage index
    # values) under a specific forward-then-backward call sequence; the
    # same code path at full (348) width does not trigger it, confirmed by
    # a standalone repro isolating width as the variable. This looks like
    # an upstream PyTorch/MPS kernel bug, not a bug in the pruning logic
    # itself, but MPS was never this optimization's target (it's a CPU
    # memory-bandwidth fix; see PERFORMANCE_PARALLELISM_2026-07-27.md) and
    # a working MPS float32 gradient path is a documented capability worth
    # not regressing. So: keep MPS engines on the full mechanism.
    #
    # Known gap: an engine constructed pruned (CPU/CUDA) and then moved to
    # MPS via `.to("mps")` still carries the narrow species set and could
    # hit the same bug -- only direct `Engine(device="mps", ...)`
    # construction is guarded here.
    if device.type != "mps":
        pruned_species, idx = sol.species.subset(ACTIVE_SPECIES)
        Y = Y.index_select(1, idx)
        sol.species = pruned_species
        sol.n_species = pruned_species.n_species

    s_air_composition_mass = build_air_mass_string()

    sol.mass_flow = torch.tensor([[1.0]], dtype=dtype, device=device)

    return sol, s_air_composition_mass, Y


def _solve_tol(dtype: torch.dtype) -> float:
    """Inner-Newton convergence tolerance, *relative to |target|*, derived
    from dtype.

    The residual is an entropy (~1e3 J/(kg K)) or enthalpy (~1e5-1e6 J/kg)
    difference, so a fixed absolute threshold sits at a wildly different
    fraction of that magnitude depending on dtype. A fixed absolute
    threshold can sit below the ~|target|*eps roundoff floor of the residual
    itself, in which case it can never be hit and every one of the `n_iter`
    iterations is silently burned on rows that were already converged.
    sqrt(eps) is the standard "half the achievable digits" relative-residual
    heuristic, and scaling it by |target| keeps that fraction consistent at
    any dtype.
    """
    eps = torch.finfo(dtype).eps
    return eps**0.5


def solve_T_at_P(
    T_init: torch.Tensor,
    P: torch.Tensor,
    Y: torch.Tensor,
    species: SpeciesData,
    target: torch.Tensor,
    mode: str = "entropy",
    n_iter: int = 10,
    tol: float | None = None,
) -> torch.Tensor:
    """Find the temperature at which the gas has a given entropy or enthalpy.

    This is called more often than any other function in the simulator. The
    NASA-7 fits give properties *from* temperature, but the physics almost
    always runs the other way. An isentropic expansion knows the entropy it
    must hold and needs the temperature that produces it, and an energy
    balance knows the enthalpy and needs the same thing. Both cases are
    handled by this function, differing only in `mode`.

    Batched, with each sample freezing as it converges, so one slow sample
    does not drag the rest through extra iterations.

    **Gradients.** The Newton runs under `no_grad()` and a single
    differentiable implicit-function-theorem step is applied at the end. The
    path to the root carries no information, only the root does, so
    unrolling ten iterations into the autograd graph would cost ten times
    the memory to compute the same derivative.

    **The idiom to copy.** P and Y are fixed throughout, so the shared
    intermediates are computed once outside the loop and threaded into each
    iteration's property calls. Any tight Newton loop here should follow the
    same pattern. Call `properties.*` directly with precomputed `mmw`/`X`
    passed in, and never build a fresh `GasState` per iteration. At
    component level, where the loop is not hot, use `GasState.replace()`
    instead, since it is far more readable.
    """
    if mode not in ("entropy", "enthalpy"):
        raise ValueError(f"Unknown mode '{mode}', use 'entropy' or 'enthalpy'.")

    if tol is None:
        tol = _solve_tol(T_init.dtype)

    P = P.reshape(-1, 1)
    Y = Y if Y.ndim == 2 else Y.reshape(1, -1)

    if not torch.is_tensor(target):
        target = torch.as_tensor(target, dtype=T_init.dtype, device=T_init.device)
    target = target.reshape(-1, 1)

    # P and Y are fixed while we iterate on T: compute the composition
    # intermediates once, outside the loop.
    mmw = props.mean_molecular_weight(Y, species)
    X = props.mole_fractions(Y, species, mmw=mmw)

    # Convergence check is on the residual relative to |target| (see
    # _solve_tol) -- entropy/enthalpy targets are never near zero for
    # physical gas states, so no floor is needed here. slope_guard is an
    # unrelated absolute safety floor against division by a near-zero
    # slope and stays dtype-scaled, not target-scaled.
    tol_abs = tol * target.abs()
    slope_guard = tol

    def _residual_and_slope(T_: torch.Tensor):
        # Both properties this evaluates are polynomials in the same T, so the
        # NASA-7 basis is built once here and threaded in -- same idiom as the
        # mmw/X hoist above, one level further in.
        basis = props._nasa_basis(T_)
        cp = props.cp_mass(
            T_, Y, species,
            cp_mole_v=props.cp_mole(T_, Y, species, X=X, basis=basis), mmw=mmw,
        )
        if mode == "entropy":
            r = props.entropy_mass(
                T_, P, Y, species,
                S=props._species_entropy_molar(T_, P, Y, species, X=X, basis=basis),
            ) - target
            slope = torch.clamp(cp / T_, min=slope_guard)
        else:
            r = props.enthalpy_mass(
                T_, Y, species, H=props._species_enthalpy_molar(T_, species, basis=basis),
            ) - target
            slope = torch.clamp(cp, min=slope_guard)
        return r, slope

    with torch.no_grad():
        T = T_init.clone().reshape(-1, 1)
        converged = torch.zeros_like(T, dtype=torch.bool)
        for _ in range(n_iter):
            f, slope = _residual_and_slope(T)
            converged = converged | (f.abs() < tol_abs)
            if bool(converged.all()):
                break
            # Freeze already-converged rows so a row's own result depends
            # only on its own residual path, never on how many more
            # iterations a slower row elsewhere in the batch still needs --
            # without this, a converged row keeps taking negligible-but-
            # nonzero updates while waiting for `.all()`, which is
            # cross-batch coupling a pure per-sample solve must not have
            # (tests/system/test_gradient_isolation.py pins this).
            T = torch.where(converged, T, T - f / slope)

    # Differentiable IFT corrector step from the converged (detached) T:
    # the value is unchanged (residual ~0) but the gradient w.r.t.
    # P/target/Y is now the exact implicit derivative dT*/dp = -g_p/g_T.
    g, g_T = _residual_and_slope(T)
    return T - g / g_T.detach()




    


