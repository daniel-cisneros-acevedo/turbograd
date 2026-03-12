from __future__ import annotations

from dataclasses import dataclass

import cantera as ct
import torch
from ruamel.yaml import YAML


torch.set_default_dtype(torch.float64)


@dataclass
class Thermo:
    """PyTorch-native thermodynamic state using NASA-7 polynomials.

    Evaluates mixture cp, cv, h, s, density, and speed of sound from
    (T, P, Y). Cantera is used only for species metadata and ordering.
    Based on reactorch.Solution (https://github.com/DENG-MIT/reactorch).
    """

    mech_yaml: str
    device: torch.device = torch.device("cpu") #TODO: set global default
    is_clip: bool = False
    is_norm: bool = False

    def __post_init__(self):
        # Cantera object is retained primarily for:
        #  - species ordering
        #  - species_index(name)
        #  - molecular weights
        self.gas = ct.Solution(self.mech_yaml)

        self.Ru = torch.tensor(float(ct.gas_constant), dtype=torch.float64, device=self.device) 
        self.one_atm = torch.tensor(float(ct.one_atm), dtype=torch.float64, device=self.device)

        self.n_species = self.gas.n_species

        # Column vector [nsp, 1], kg/kmol
        self.molecular_weights = torch.tensor(
            self.gas.molecular_weights, dtype=torch.float64, device=self.device
        ).reshape(-1, 1)

        # Load NASA7 coefficients from YAML (same approach as reactorch/import_kinetics.set_nasa)
        self._load_nasa_coeffs_from_yaml(self.mech_yaml)

        # Default reference pressure (only used when TPY is [T, Y...])
        self.P_ref = torch.tensor(float(ct.one_atm), dtype=torch.float64, device=self.device)

        # State placeholders (initialized on first set_states call)
        self.T = None
        self.P = None
        self.Y = None

        # Initialize mass flow attribute for bookkeeping
        self.mass_flow = torch.tensor([[1.0]], dtype=torch.float64, device=self.device)

    # ----------------------------
    # YAML / NASA coefficient load
    # ----------------------------
    def _load_nasa_coeffs_from_yaml(self, mech_yaml: str) -> None:
        """Parse NASA-7 low/high coefficients from the mechanism YAML."""
        yaml = YAML()
        with open(mech_yaml, "r") as f:
            model_yaml = yaml.load(f)

        yaml_species = model_yaml["species"]
        yaml_species_names = [s["name"] for s in yaml_species]

        self.nasa_low = torch.zeros((self.n_species, 7), dtype=torch.float64, device=self.device)
        self.nasa_high = torch.zeros((self.n_species, 7), dtype=torch.float64, device=self.device)

        for i, sp in enumerate(self.gas.species_names):
            idx = yaml_species_names.index(sp)
            thermo_data = yaml_species[idx]["thermo"]["data"]
            self.nasa_low[i, :] = torch.tensor(thermo_data[0], dtype=torch.float64, device=self.device)
            self.nasa_high[i, :] = torch.tensor(thermo_data[1], dtype=torch.float64, device=self.device)

    # -------------
    # Public methods
    # -------------
    def set_pressure(self, P: float | torch.Tensor) -> None:
        """Set the reference pressure (used when TPY has no P column)."""
        P_t = torch.as_tensor(P, dtype=torch.float64, device=self.device)
        self.P_ref = P_t.reshape(1, 1)

    def set_states(self, TPY: torch.Tensor) -> None:
        """Update state from TPY (N, 2+nsp) or TY (N, 1+nsp) and recompute all properties."""
        TPY = TPY.to(dtype=torch.float64, device=self.device)
        if TPY.ndim != 2:
            raise ValueError(f"TPY must be rank-2, got shape {TPY.shape}")

        T = TPY[:, 0:1]
        T = torch.clamp(T, min=200.0)
        self.T = T
        self.logT = torch.log(self.T)

        if TPY.shape[1] == self.n_species + 2:
            self.P = TPY[:, 1:2]
            Y = TPY[:, 2:]
        elif TPY.shape[1] == self.n_species + 1:
            self.P = torch.ones_like(self.T) * self.P_ref
            Y = TPY[:, 1:]
        else:
            raise ValueError(
                f"TPY has wrong width {TPY.shape[1]}; expected {self.n_species+2} or {self.n_species+1}"
            )

        if self.is_clip:
            Y = torch.clamp(Y, min=0.0)
        if self.is_norm:
            Y = (Y.T / torch.clamp(Y.sum(dim=1), min=1e-30)).T

        self.Y = Y

        # Mixture mean molecular weight:  MW_mix = 1 / sum_i (Y_i / MW_i)
        inv_MW = 1.0 / self.molecular_weights  # [nsp,1]
        self.mean_molecular_weight = 1.0 / torch.mm(self.Y, inv_MW)  # [N,1], kg/kmol

        # Density (mass) from ideal gas: rho = P * MW / (Ru * T)
        self.density_mass = self.P / self.Ru / self.T * self.mean_molecular_weight  # [N,1]

        # Convert Y -> X and Y -> C (minimal "magic_function" subset)
        self._Y2X()
        self._Y2C()

        # Thermo properties (minimal "thermo.py" subset)
        self._cp_mole()
        self._cp_mass()
        self._cv_mass()
        self._enthalpy_mole()
        self._enthalpy_mass()
        self._entropy_mole()
        self._entropy_mass()

        # Speed of sound (ideal gas): a = sqrt(gamma * R_spec * T)
        self._sound_speed()

    # -------------------
    # Conversions (subset)
    # -------------------
    def _Y2X(self) -> None:
        """Mass fractions Y -> mole fractions X."""
        self.X = self.Y * self.mean_molecular_weight / self.molecular_weights.T  # [N,nsp]

    def _Y2C(self) -> None:
        """Mass fractions Y -> molar concentrations C [kmol/m^3]."""
        self.C = self.Y * self.density_mass / self.molecular_weights.T

    # -------------------------
    # Thermo (inlined from reactorch thermo.py)
    # -------------------------
    def _cp_mole(self) -> None:
        """Species and mixture molar cp from NASA-7 polynomials."""
        cp_T = torch.cat([self.T ** 0, self.T, self.T ** 2, self.T ** 3, self.T ** 4], dim=1)  # [N,5]

        low = torch.mm(cp_T, self.nasa_low[:, :5].T)
        high = torch.mm(cp_T, self.nasa_high[:, :5].T)
        mask = (self.T <= 1000.0).to(dtype=torch.int64)  # [N,1]
        self.cp = low * mask + high * (1 - mask)  # [N,nsp], cp/R

        # mixture cp_mole [J/(kmol*K)] = Ru * sum_i X_i * (cp_i/Ru)
        self.cp_mole = (self.Ru * self.cp * self.X).sum(dim=1)  # [N]

    def _cp_mass(self) -> None:
        """Mixture mass-specific cp [J/(kg K)]."""
        self.cp_mass = self.cp_mole / self.mean_molecular_weight.reshape(-1)  # [N]

    def _cv_mass(self) -> None:
        """Mixture mass-specific cv [J/(kg K)] = cp - R_specific."""
        R_spec = self.Ru.reshape(()) / self.mean_molecular_weight.reshape(-1)  # [N]
        self.cv_mass = self.cp_mass - R_spec  # [N]

    def _enthalpy_mole(self) -> None:
        """Species and mixture molar enthalpy from NASA-7 polynomials."""
        H_T = torch.cat(
            (
                self.T ** 0,
                self.T / 2.0,
                self.T ** 2 / 3.0,
                self.T ** 3 / 4.0,
                self.T ** 4 / 5.0,
                1.0 / self.T,
            ),
            dim=1,
        )  # [N,6]

        low = torch.mm(H_T, self.nasa_low[:, :6].T)
        high = torch.mm(H_T, self.nasa_high[:, :6].T)
        mask = (self.T <= 1000.0).to(dtype=torch.int64)
        H = low * mask + high * (1 - mask)  # [N,nsp]

        # species molar enthalpy [J/kmol] = Ru * T * (H/Ru/T form above)
        self.H = H * self.Ru * self.T  # [N,nsp]
        self.enthalpy_mole = (self.H * self.X).sum(dim=1)  # [N]

    def _enthalpy_mass(self) -> None:
        """Mixture mass-specific enthalpy [J/kg]."""
        h_i = self.H / self.molecular_weights.T  # [N,nsp]
        self.enthalpy_mass = (h_i * self.Y).sum(dim=1)  # [N]

    def _entropy_mole(self) -> None:
        """Species and mixture molar entropy including mixing and pressure terms."""
        S_T = torch.cat(
            (
                torch.log(self.T),
                self.T,
                self.T ** 2 / 2.0,
                self.T ** 3 / 3.0,
                self.T ** 4 / 4.0,
                self.T ** 0,
            ),
            dim=1,
        )  # [N,6]

        # NASA uses [a1..a5, a7] for entropy polynomial
        low = torch.mm(S_T, self.nasa_low[:, [0, 1, 2, 3, 4, 6]].T)
        high = torch.mm(S_T, self.nasa_high[:, [0, 1, 2, 3, 4, 6]].T)
        mask = (self.T <= 1000.0).to(dtype=torch.int64)
        S0 = low * mask + high * (1 - mask)  # [N,nsp]

        S0 = S0 * self.Ru

        # species entropy with mixing + pressure term 
        X_safe = torch.clamp(self.X, min=1e-30)
        self.S = S0 - self.Ru * torch.log(X_safe) - self.Ru * torch.log(self.P / self.one_atm)  # [N,nsp]
        self.entropy_mole = (self.S * self.X).sum(dim=1)  # [N]

    def _entropy_mass(self) -> None:
        """Mixture mass-specific entropy [J/(kg K)]."""
        s_i = self.S / self.molecular_weights.T  # [N,nsp], [J/(kg*K)]
        self.entropy_mass = (s_i * self.Y).sum(dim=1)  # [N]

    def _sound_speed(self) -> None:
        """Ideal-gas speed of sound: a = sqrt(gamma * R_specific * T)."""
        # gamma = cp/cv
        gamma = self.cp_mass / torch.clamp(self.cv_mass, min=1e-30)  # [N]
        R_spec = self.Ru.reshape(()) / self.mean_molecular_weight.reshape(-1)  # [N]
        self.sound_speed = torch.sqrt(torch.clamp(gamma * R_spec * self.T.reshape(-1), min=0.0))  # [N]
