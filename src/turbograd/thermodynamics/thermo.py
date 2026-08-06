from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cantera as ct
import torch
from ruamel.yaml import YAML

from . import properties as _props
from .properties import SpeciesData

# Parsed NASA-7 coefficient tensors, keyed by
# (resolved yaml path, mtime_ns, dtype, device) and holding
# (species_names, nasa_low, nasa_high). The tensors are never written to
# after construction, so Thermo instances can share them; the mtime key
# invalidates the entry if the mechanism file changes on disk. Only the
# parsed coefficients are cached — the ct.Solution is mutable state and
# must stay per-instance.
_NASA_COEFF_CACHE: dict[tuple, tuple[tuple[str, ...], torch.Tensor, torch.Tensor]] = {}


@dataclass
class Thermo:
    """Loads a mechanism, and holds one mutable gas state.

    Two jobs, and only the first one still matters at runtime. It reads the
    Cantera mechanism YAML and produces the `SpeciesData` an engine keeps,
    which is the only reason `engine.gas` exists. Once construction is over
    it is never touched again. The gas path runs entirely on `GasState`.

    Its second job, `set_states()`, is a mutable alternative to `GasState`
    kept for test oracles and external code. Both delegate to `properties.py`,
    so the two agree by construction. Do not reach for it on the component
    chain. Shared mutable state is exactly what `GasState` was introduced to
    remove.

    Based on reactorch.Solution (https://github.com/DENG-MIT/reactorch).
    """

    mech_yaml: str
    device: torch.device = torch.device("cpu") #TODO: set global default
    dtype: torch.dtype = torch.float64
    is_clip: bool = False
    is_norm: bool = False

    def __post_init__(self):
        # Cantera object is retained primarily for:
        #  - species ordering
        #  - species_index(name)
        #  - molecular weights
        self.gas = ct.Solution(self.mech_yaml)

        self.Ru = torch.tensor(float(ct.gas_constant), dtype=self.dtype, device=self.device)
        self.one_atm = torch.tensor(float(ct.one_atm), dtype=self.dtype, device=self.device)

        self.n_species = self.gas.n_species

        # Column vector [nsp, 1], kg/kmol
        self.molecular_weights = torch.tensor(
            self.gas.molecular_weights, dtype=self.dtype, device=self.device
        ).reshape(-1, 1)

        # Load NASA7 coefficients from YAML (same approach as reactorch/import_kinetics.set_nasa)
        self._load_nasa_coeffs_from_yaml(self.mech_yaml)

        # Bundle up "what the mechanism is", separate from any particular
        # (T, P, Y). This is what a GasState carries, and it is why the two
        # representations cannot disagree about the gas model.
        self.species = SpeciesData(
            molecular_weights=self.molecular_weights,
            nasa_low=self.nasa_low,
            nasa_high=self.nasa_high,
            Ru=self.Ru,
            one_atm=self.one_atm,
            species_names=tuple(self.gas.species_names),
            dtype=self.dtype,
            device=self.device,
        )

        # Default reference pressure (only used when TPY is [T, Y...])
        self.P_ref = torch.tensor(float(ct.one_atm), dtype=self.dtype, device=self.device)

        # State placeholders (initialized on first set_states call)
        self.T = None
        self.P = None
        self.Y = None

        # Initialize mass flow attribute for bookkeeping
        self.mass_flow = torch.tensor([[1.0]], dtype=self.dtype, device=self.device)

    # ----------------------------
    # YAML / NASA coefficient load
    # ----------------------------
    def _load_nasa_coeffs_from_yaml(self, mech_yaml: str) -> None:
        """Parse NASA-7 low/high coefficients from the mechanism YAML (cached across instances)."""
        path = Path(mech_yaml).resolve()
        key = (str(path), path.stat().st_mtime_ns, self.dtype, self.device)
        species_names = tuple(self.gas.species_names)

        cached = _NASA_COEFF_CACHE.get(key)
        if cached is not None and cached[0] == species_names:
            _, self.nasa_low, self.nasa_high = cached
            return

        yaml = YAML()
        with open(path, "r") as f:
            model_yaml = yaml.load(f)

        # First occurrence wins, matching the previous list.index() lookup.
        coeffs_by_name: dict[str, list] = {}
        for s in model_yaml["species"]:
            coeffs_by_name.setdefault(s["name"], s["thermo"]["data"])

        low_rows = [coeffs_by_name[sp][0] for sp in species_names]
        high_rows = [coeffs_by_name[sp][1] for sp in species_names]

        self.nasa_low = torch.tensor(low_rows, dtype=self.dtype, device=self.device)
        self.nasa_high = torch.tensor(high_rows, dtype=self.dtype, device=self.device)
        _NASA_COEFF_CACHE[key] = (species_names, self.nasa_low, self.nasa_high)

    # -------------
    # Public methods
    # -------------
    def set_pressure(self, P: float | torch.Tensor) -> None:
        """Set the reference pressure (used when TPY has no P column)."""
        P_t = torch.as_tensor(P, dtype=self.dtype, device=self.device)
        self.P_ref = P_t.reshape(1, 1)

    def set_states(self, TPY: torch.Tensor) -> None:
        """Update state from TPY (N, 2+nsp) or TY (N, 1+nsp) and recompute all properties."""
        TPY = TPY.to(dtype=self.dtype, device=self.device)
        if TPY.ndim != 2:
            raise ValueError(f"TPY must be rank-2, got shape {TPY.shape}")

        T = TPY[:, 0:1]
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

        # Every property comes from `properties.py`, the same code GasState
        # uses, so this oracle cannot drift from the chain it checks.
        # `compute_all` rather than one call per property: it builds each
        # shared intermediate once, where separate calls redo that work
        # about four times over.
        p = _props.compute_all(self.T, self.P, self.Y, self.species)
        self.mean_molecular_weight = p["mean_molecular_weight"]
        self.density_mass = p["density_mass"]
        self.X = p["X"]
        self.C = p["C"]

        self.cp = p["cp"]
        self.cp_mole = p["cp_mole"]
        self.cp_mass = p["cp_mass"]
        self.cv_mass = p["cv_mass"]

        self.H = p["H"]
        self.enthalpy_mole = p["enthalpy_mole"]
        self.enthalpy_mass = p["enthalpy_mass"]

        self.S = p["S"]
        self.entropy_mole = p["entropy_mole"]
        self.entropy_mass = p["entropy_mass"]

        self.sound_speed = p["sound_speed"]
