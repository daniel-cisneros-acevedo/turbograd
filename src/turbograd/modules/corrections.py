"""Thermodynamic correction factors for turbomachinery and inlet components."""

import torch

T_STD = 288.15       # Standard temperature [K]
P_STD = 101325.0     # Standard pressure [Pa]


def rotor_speed_correction_factor(T: torch.Tensor) -> torch.Tensor:
    """
    Rotor speed correction: N_corr = sqrt(T / T_std).

    Scales shaft speed based on inlet temperature relative to ISA sea-level.
    """
    return torch.sqrt(T / T_STD)


def flow_correction_factor(T: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """
    Corrected mass flow factor: F_corr = sqrt(T / T_std) / (P / P_std).

    Corrected flow Wc = W * F_corr.
    """
    return torch.sqrt(T / T_STD) / (P / P_STD)
