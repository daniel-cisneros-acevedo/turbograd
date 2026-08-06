"""ISA 1976 standard atmosphere, implemented differentiably in PyTorch.

Covers the troposphere (0–11 000 m) and lower stratosphere (11 000–20 000 m).
Constants match aerocalc.std_atm exactly so results are bit-for-bit compatible.
"""

from __future__ import annotations

import torch

# -------------------------------------------------------------------------
# ISA 1976 constants (from aerocalc.constants / ICAO Doc 7488)
# -------------------------------------------------------------------------
_T0 = 288.15       # K,     sea-level temperature
_L  = -0.0065      # K/m,   tropospheric lapse rate
_P0 = 101325.0     # Pa,    sea-level pressure
_g  = 9.80665      # m/s²,  standard gravity
_Rd = 287.05307    # J/(kg·K), dry air gas constant (aerocalc / ICAO 1976)

# Derived layer-boundary values (computed once at import time)
_T11 = _T0 + _L * 11_000.0            # 216.65 K at tropopause
_exp_tropo  = -_g / (_Rd * _L)        # 5.25588, troposphere pressure exponent
_P11 = _P0 * (_T11 / _T0) ** _exp_tropo   # Pa at tropopause
_exp_strato = -_g / (_Rd * _T11)      # –1.5769e-4 /m, stratosphere scale factor


def isa_tpsa(
    altitude_m,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ISA 1976 standard atmosphere: altitude → static temperature and pressure.

    Parameters
    ----------
    altitude_m:
        Geometric altitude in **metres**. Accepts any array-like (Python
        scalar, list, numpy array, or torch tensor). Valid range 0–20 000 m.
    dtype:
        Output dtype. Defaults to ``torch.float64`` so results stay
        bit-compatible with aerocalc.
    device:
        Output device. Defaults to ``altitude_m``'s device if it is already
        a tensor, otherwise CPU.

    Returns
    -------
    Tsa : torch.Tensor
        Static temperature [K], same shape as input.
    Psa : torch.Tensor
        Static pressure [Pa], same shape as input.

    Notes
    -----
    Both outputs are fully differentiable. ``torch.where`` selects the
    troposphere or stratosphere branch element-wise, so autograd flows
    through both layers without any if/else branching.
    """
    h = torch.as_tensor(altitude_m, dtype=dtype, device=device)

    # Troposphere: temperature falls linearly with height, which makes
    # pressure a power law in the temperature ratio.
    T_tropo = _T0 + _L * h
    P_tropo = _P0 * (T_tropo / _T0) ** _exp_tropo

    # Stratosphere: temperature stops falling and holds at -56.5 C, so with
    # nothing left varying, pressure decays plainly exponentially. Cruise
    # altitude sits right around this boundary.
    T_strato = torch.full_like(h, _T11)
    P_strato = _P11 * torch.exp(_exp_strato * (h - 11_000.0))

    # Both branches are evaluated for every sample and selected between,
    # rather than branched on: a batch can span the tropopause, and autograd
    # needs a graph that does not depend on which side a sample fell.
    in_tropo = h <= 11_000.0
    Tsa = torch.where(in_tropo, T_tropo, T_strato)
    Psa = torch.where(in_tropo, P_tropo, P_strato)

    return Tsa, Psa
