from __future__ import annotations
from pathlib import Path

import torch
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
            is_clip=False,
            is_norm=False,
        )

    nsp = sol.n_species
    Y = torch.zeros((1, nsp), dtype=dtype, device=device)

    for name, massfraction, _, _ in Air_composition:
        idx = sol.gas.species_index(name)
        Y[0, idx] = massfraction

    s_air_composition_mass = build_air_mass_string()

    sol.mass_flow = torch.tensor([[1.0]], dtype=dtype, device=device)

    return sol, s_air_composition_mass, Y


def solve_T_at_P_reactorch(
    sol: Thermo,
    P2: torch.Tensor,
    target: torch.Tensor,
    T_init: torch.Tensor,
    mode: str = "entropy",
    n_iter: int = 8,
    tol: float = 1e-8,
    debug: bool = False,
):
    """Newton solve for T at fixed P and Y matching a target entropy or enthalpy."""
    T = T_init.clone().reshape(1, 1)
    P2 = P2.reshape(1, 1)
    Y = sol.Y.reshape(1, -1)

    target = target.reshape(1) if torch.is_tensor(target) else torch.as_tensor(target, dtype=T.dtype, device=T.device).reshape(1)

    if debug:
        print(f"\n--- solve_T_at_P_reactorch (mode={mode}) ---")

    for k in range(n_iter):
        TPY = torch.cat([T, P2, Y], dim=1)
        sol.set_states(TPY)

        if mode == "entropy":
            s = sol.entropy_mass
            f = s - target

            if torch.max(torch.abs(f)).item() < tol:
                if debug:
                    print(f"  Converged at iter {k}: |s - s_target| = {f.item():.3e}")
                break

            cp = sol.cp_mass
            ds_dT = cp / T
            ds_dT = torch.clamp(ds_dT, min=1e-8)
            T_new = T - f / ds_dT

        elif mode == "enthalpy":
            h = sol.enthalpy_mass
            f = h - target

            if torch.max(torch.abs(f)).item() < tol:
                if debug:
                    print(f"  Converged at iter {k}: |h - h_target| = {f.item():.3e}")
                break

            cp = sol.cp_mass
            cp_safe = torch.clamp(cp, min=1e-8)
            T_new = T - f / cp_safe
        else:
            raise ValueError(f"Unknown mode '{mode}', use 'entropy' or 'enthalpy'.")

        if debug:
            print(f"  Iter {k}: T = {T.item():.4f} K, residual = {f.item():.6e}")

        T = T_new

    T_final = T.reshape(1, 1)
    TPY_final = torch.cat([T_final, P2, Y], dim=1)
    sol.set_states(TPY_final)

    return sol


    


