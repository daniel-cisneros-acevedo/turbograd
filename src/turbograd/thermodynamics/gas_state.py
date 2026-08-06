"""The gas state that flows from one component to the next.

A `GasState` is immutable, and that is the whole design. A component holding
a reference to the gas it was given can never have it change underneath, so
the classic simulator bug - a downstream component quietly mutating shared
state that an upstream one still depends on - cannot be written here.

It costs less than it sounds. Nothing is copied on a `replace()` except the
handful of changed tensors, and derived properties are computed once and
cached per instance, which is only safe *because* the state cannot change.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
from functools import cached_property

import torch

from . import properties as props
from .properties import SpeciesData

Tensor = torch.Tensor


@dataclass(frozen=True, eq=False)
class GasState:
    """Everything about the gas at one station, for a whole batch at once.

    Four things are stored - temperature, pressure, composition and mass flow
    - and everything else a component asks for (enthalpy, entropy, density,
    sound speed) is derived from them on demand and then cached.

    `eq=False` because the auto-generated `__eq__` would compare fields as a
    tuple, and `bool()` on a tensor raises. Two gas states are not meant to
    be compared directly anyway.
    """

    T: Tensor        # (n_points, 1) [K]
    P: Tensor        # (n_points, 1) [Pa]
    Y: Tensor        # (n_points, n_species), mass fractions
    W: Tensor        # (n_points, 1), mass flow [kg/s]
    species: SpeciesData

    def replace(self, **changes) -> "GasState":
        """A new state, same as this one but for the named fields.

        This is how every component applies its physics. `gas.replace(P=P_out)`
        is a duct, `gas.replace(T=T_out, P=P_out)` is a compressor. The result
        starts with an empty property cache, so nothing derived is inherited
        from conditions that no longer hold.
        """
        return _dc_replace(self, **changes)

    # Derived properties, computed once each on first access.
    #
    # Each one passes its already-cached siblings down as the precomputed
    # arguments `properties.py` accepts. That is what makes reading several
    # properties of one state cheap: the shared intermediates - mean
    # molecular weight, mole fractions, the NASA-7 polynomial tables - are
    # built once between them rather than once per property.
    @cached_property
    def mean_molecular_weight(self) -> Tensor:
        return props.mean_molecular_weight(self.Y, self.species)

    @cached_property
    def density_mass(self) -> Tensor:
        return props.density_mass(
            self.T, self.P, self.Y, self.species, mmw=self.mean_molecular_weight,
        )

    @cached_property
    def X(self) -> Tensor:
        return props.mole_fractions(self.Y, self.species, mmw=self.mean_molecular_weight)

    @cached_property
    def C(self) -> Tensor:
        return props.molar_concentrations(
            self.T, self.P, self.Y, self.species, rho=self.density_mass,
        )

    @cached_property
    def _nasa_basis(self) -> Tensor:
        """Powers of T the NASA-7 fits need, built once for cp, h and s alike.

        All three are polynomials in the same temperature, so the powers are
        the expensive part and the coefficients are cheap. Sharing the basis
        is why asking for enthalpy after cp costs almost nothing.
        """
        return props._nasa_basis(self.T)

    @cached_property
    def cp_mole(self) -> Tensor:
        return props.cp_mole(
            self.T, self.Y, self.species, X=self.X, basis=self._nasa_basis,
        )

    @cached_property
    def cp_mass(self) -> Tensor:
        return props.cp_mass(
            self.T, self.Y, self.species,
            cp_mole_v=self.cp_mole, mmw=self.mean_molecular_weight,
        )

    @cached_property
    def cv_mass(self) -> Tensor:
        return props.cv_mass(
            self.T, self.Y, self.species,
            cp_mass_v=self.cp_mass, mmw=self.mean_molecular_weight,
        )

    @cached_property
    def _species_H(self) -> Tensor:
        """Species molar enthalpy table [N,nsp] (shared by enthalpy_mole/_mass)."""
        return props._species_enthalpy_molar(
            self.T, self.species, basis=self._nasa_basis,
        )

    @cached_property
    def _species_S(self) -> Tensor:
        """Species molar entropy table [N,nsp] (shared by entropy_mole/_mass)."""
        return props._species_entropy_molar(
            self.T, self.P, self.Y, self.species, X=self.X, basis=self._nasa_basis,
        )

    @cached_property
    def enthalpy_mole(self) -> Tensor:
        return props.enthalpy_mole(
            self.T, self.Y, self.species, X=self.X, H=self._species_H,
        )

    @cached_property
    def enthalpy_mass(self) -> Tensor:
        return props.enthalpy_mass(self.T, self.Y, self.species, H=self._species_H)

    @cached_property
    def entropy_mole(self) -> Tensor:
        return props.entropy_mole(
            self.T, self.P, self.Y, self.species, X=self.X, S=self._species_S,
        )

    @cached_property
    def entropy_mass(self) -> Tensor:
        return props.entropy_mass(
            self.T, self.P, self.Y, self.species, S=self._species_S,
        )

    @cached_property
    def sound_speed(self) -> Tensor:
        return props.sound_speed(
            self.T, self.P, self.Y, self.species,
            cp_mass_v=self.cp_mass, cv_mass_v=self.cv_mass,
            mmw=self.mean_molecular_weight,
        )

