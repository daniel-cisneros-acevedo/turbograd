"""Corrected-parameter factors, referring flow and speed to standard sea-level conditions (T_STD, P_STD).

Used throughout the turbomachinery components to convert between
physical and corrected mass flow / rotor speed for map lookups.
"""

import torch

T_STD = 288.15       # ISA sea-level temperature [K]
P_STD = 101325.0     # ISA sea-level pressure [Pa]


def rotor_speed_correction_factor(T: torch.Tensor) -> torch.Tensor:
    """Divide physical rpm by this to get corrected speed.

    sqrt(T) scaling follows from sound speed ~ sqrt(T). Blade-speed-to-
    sound-speed ratio is what the map depends on, not absolute rpm.
    """
    return torch.sqrt(T / T_STD)


def flow_correction_factor(T: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Multiply physical mass flow by this to get corrected flow (Wc = W * this).

    The pressure term is in the denominator (density ~ P). The
    temperature term is sqrt(T), matching `rotor_speed_correction_factor`.
    """
    return torch.sqrt(T / T_STD) / (P / P_STD)
