"""Where the gas equations live: enthalpy, entropy, cp, density, sound speed.

Every property is a pure function of (T, P, Y, species). This is the only
implementation of the math - `GasState`, the `solve_T_at_P` Newton, and the
`Thermo` test oracle all call these same functions, so the equations exist in
exactly one place and cannot drift between callers.

The model is NASA-7. Each species' heat capacity is a fitted polynomial in
temperature, from which enthalpy and entropy follow by integration. Two
coefficient sets per species cover a low and a high temperature range.

**The optional keyword arguments.** Nearly every function takes its
dependencies as optional kwargs (`cp_mass(..., cp_mole_v=..., mmw=...)`).
Omitting them makes the call self-contained. Passing them skips the shared
work. This exists because the inner Newton loops evaluate two or three
properties per iteration, thousands of times per solve, and would otherwise
rebuild the same mean molecular weight and polynomial tables every time.
Precompute once, thread through.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple, Sequence

import torch

Tensor = torch.Tensor


class _NasaTables(NamedTuple):
    """The NASA-7 coefficients, arranged so evaluating a property is one matmul.

    Rearranged once at load time rather than per call. The tables are laid
    out against the shared basis, contiguous and pre-transposed, so a
    property evaluation needs no slicing, gathering, or branching between
    the low and high temperature ranges.
    """

    cp: Tensor
    h: Tensor
    s: Tensor


@dataclass(frozen=True, eq=False)
class SpeciesData:
    """Describes which species exist in the mechanism and what their properties are.

    Read once from the mechanism YAML and shared by every `GasState` in an
    engine, since it is the same gas model throughout. Immutable, so sharing
    is free.

    `eq=False` for the same reason as `GasState`. The generated `__eq__`
    would call `bool()` on a tensor comparison. Identity comparison is the
    only kind that makes sense here.
    """

    molecular_weights: Tensor  # (nsp, 1), kg/kmol
    nasa_low: Tensor           # (nsp, 7)
    nasa_high: Tensor          # (nsp, 7)
    Ru: Tensor                 # scalar, J/(kmol K)
    one_atm: Tensor            # scalar, Pa
    species_names: tuple[str, ...]
    dtype: torch.dtype
    device: torch.device

    @property
    def n_species(self) -> int:
        return len(self.species_names)

    @cached_property
    def nasa_tables(self) -> _NasaTables:
        """The mechanism's NASA-7 coefficients rearranged once, at first use,
        into the shared-basis layout `_nasa_basis` expects (see that function
        for what the layout buys). Purely derived from `nasa_low`/`nasa_high`.

        This is a `cached_property` rather than a dataclass field because
        `to()` and `subset()` build a *new* `SpeciesData`, so the cache can
        never outlive the coefficients it was derived from, and no
        construction site has to know this exists. (It works on a frozen
        dataclass because `cached_property.__get__` writes straight into
        `__dict__`, bypassing the generated `__setattr__`.)
        """
        low = _shared_basis_coeffs(self.nasa_low)
        high = _shared_basis_coeffs(self.nasa_high)
        return _NasaTables(*(
            torch.cat([lo, hi], dim=0).contiguous()  # [2*ncol, nsp]
            for lo, hi in zip(low, high)
        ))

    def to(self, *, device=None, dtype=None) -> "SpeciesData":
        """Return a new SpeciesData with tensors moved to the given device/dtype."""
        d = device or self.device
        dt = dtype or self.dtype
        def _c(t):
            return t.to(device=d, dtype=dt) if isinstance(t, Tensor) else t
        return SpeciesData(
            molecular_weights=_c(self.molecular_weights),
            nasa_low=_c(self.nasa_low),
            nasa_high=_c(self.nasa_high),
            Ru=_c(self.Ru),
            one_atm=_c(self.one_atm),
            species_names=self.species_names,
            dtype=dt,
            device=d,
        )

    def subset(self, names: Sequence[str]) -> tuple["SpeciesData", Tensor]:
        """Return a new SpeciesData restricted to `names`, in that order,
        plus the index tensor used to select them (callers narrow their
        matching Y the same way: `Y.index_select(1, idx)`).

        `species_index()` on the result resolves only against the narrowed
        `species_names`. A caller needing a dropped species gets an
        immediate, loud `ValueError` instead of silently reading a
        zeroed-out column.
        """
        idx = torch.tensor(
            [self.species_index(n) for n in names],
            dtype=torch.long, device=self.device,
        )
        pruned = SpeciesData(
            molecular_weights=self.molecular_weights.index_select(0, idx),
            nasa_low=self.nasa_low.index_select(0, idx),
            nasa_high=self.nasa_high.index_select(0, idx),
            Ru=self.Ru,
            one_atm=self.one_atm,
            species_names=tuple(names),
            dtype=self.dtype,
            device=self.device,
        )
        return pruned, idx

    def species_index(self, name: str) -> int:
        """Index of a species by name, matching Cantera's case-insensitive
        resolution (`jetsurf.yaml` declares "AR" but callers say "Ar")."""
        try:
            return self.species_names.index(name)
        except ValueError:
            pass
        matches = [
            i for i, n in enumerate(self.species_names)
            if n.lower() == name.lower()
        ]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(
            f"Species '{name}' not found"
            + (" (ambiguous case-insensitive match)" if matches else "")
            + f"; available: {', '.join(self.species_names)}"
        )


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------
def mean_molecular_weight(Y: Tensor, species: SpeciesData) -> Tensor:
    """Mixture mean molecular weight [kg/kmol]: MW_mix = 1 / sum_i(Y_i/MW_i)."""
    inv_MW = 1.0 / species.molecular_weights  # [nsp,1]
    return 1.0 / torch.mm(Y, inv_MW)  # [N,1]


def mole_fractions(Y: Tensor, species: SpeciesData, *, mmw: Tensor | None = None) -> Tensor:
    """Mass fractions Y -> mole fractions X."""
    if mmw is None:
        mmw = mean_molecular_weight(Y, species)
    return Y * mmw / species.molecular_weights.T  # [N,nsp]


def molar_concentrations(
    T: Tensor, P: Tensor, Y: Tensor, species: SpeciesData, *, rho: Tensor | None = None,
) -> Tensor:
    """Mass fractions Y -> molar concentrations C [kmol/m^3]."""
    if rho is None:
        rho = density_mass(T, P, Y, species)
    return Y * rho / species.molecular_weights.T  # [N,nsp]


def density_mass(
    T: Tensor, P: Tensor, Y: Tensor, species: SpeciesData, *, mmw: Tensor | None = None,
) -> Tensor:
    """Ideal-gas mixture density [kg/m^3]: rho = P * MW / (Ru * T)."""
    if mmw is None:
        mmw = mean_molecular_weight(Y, species)
    return P / species.Ru / T * mmw  # [N,1]


# ---------------------------------------------------------------------------
# NASA-7 species-level polynomials (internal helpers)
#
# All three polynomials are linear combinations of the *same* seven functions
# of T, so they are evaluated against one shared basis rather than each
# rebuilding its own power chain:
#
#     [1, T, T^2, T^3, T^4, 1/T, ln T]
#
# The per-term rational factors that used to appear in the basis (H's
# 1/2..1/5, S's 1/2..1/4) are folded into the coefficients instead, once per
# mechanism (`SpeciesData.nasa_tables`), which is what makes the basis common.
#
# The two temperature branches are handled in the same move. Zeroing the basis
# outside a row's branch and stacking [low | high] side by side turns
# `low*mask + high*(1-mask)` — two matmuls plus a four-op blend, computing both
# branches and discarding one — into a single matmul against a pre-concatenated
# coefficient table, with the discarded branch contributing exact zeros.
# ---------------------------------------------------------------------------
_NASA_NCOL = 7
_NASA_T_SWITCH = 1000.0


def _shared_basis_coeffs(A: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """One NASA-7 block `[nsp,7]` (a1..a7) -> the (cp, H, S) coefficient tables
    as `[_NASA_NCOL, nsp]`, one row per shared-basis column. Runs once per
    mechanism, not per evaluation.

    Built row-wise from `A.T` rather than column-wise then transposed,
    because `cat` already returns a contiguous result in this orientation,
    so the tables reach `mm` without a transpose-materialize step.
    """
    At = A.T  # [7, nsp] view; the slices below are its rows
    a1, a2, a3, a4, a5, a6, a7 = (At[i:i + 1] for i in range(_NASA_NCOL))
    z = torch.zeros_like(a1)
    return (
        # Cp/Ru      = a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4
        torch.cat([a1, a2, a3, a4, a5, z, z], dim=0),
        # H/(Ru T)   = a1 + a2 T/2 + a3 T^2/3 + a4 T^3/4 + a5 T^4/5 + a6/T
        torch.cat([a1, a2 / 2.0, a3 / 3.0, a4 / 4.0, a5 / 5.0, a6, z], dim=0),
        # S/Ru       = a1 ln T + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a7
        torch.cat([a7, a2, a3 / 2.0, a4 / 3.0, a5 / 4.0, z, a1], dim=0),
    )


def _nasa_basis(T: Tensor) -> Tensor:
    """Branch-selected NASA-7 basis at `T`, shape `[N, 2*_NASA_NCOL]`.

    Columns `[:7]` hold the basis for rows below the 1000 K switch and zeros
    elsewhere. Columns `[7:]` hold the complement. Contract it with any
    table from `SpeciesData.nasa_tables` to get that polynomial, branch
    already resolved.

    Build this once per (T, callsite) and thread it into every polynomial
    evaluated at that same T. This is the same precomputed-intermediate
    idiom this module already uses for `mmw`/`X`. The inner Newton in
    `solve_T_at_P` evaluates two polynomials per iteration, so it pays there
    twice over.
    """
    one = torch.ones_like(T)
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    B = torch.cat([one, T, T2, T3, T4, 1.0 / T, torch.log(T)], dim=1)  # [N,7]
    B_low = B * (T <= _NASA_T_SWITCH)  # bool factor promotes to T's dtype
    return torch.cat([B_low, B - B_low], dim=1)


def _species_cp_over_R(
    T: Tensor, species: SpeciesData, *, basis: Tensor | None = None,
) -> Tensor:
    if basis is None:
        basis = _nasa_basis(T)
    return torch.mm(basis, species.nasa_tables.cp)  # [N,nsp], Cp_i/Ru


def _species_enthalpy_molar(
    T: Tensor, species: SpeciesData, *, basis: Tensor | None = None,
) -> Tensor:
    """Species molar enthalpy H_i [J/kmol]."""
    if basis is None:
        basis = _nasa_basis(T)
    H_over_RT = torch.mm(basis, species.nasa_tables.h)  # [N,nsp]
    return H_over_RT * species.Ru * T  # [N,nsp]


def _species_entropy_molar(
    T: Tensor, P: Tensor, Y: Tensor, species: SpeciesData, *,
    X: Tensor | None = None, basis: Tensor | None = None,
) -> Tensor:
    """Species molar entropy S_i [J/(kmol K)], including mixing + pressure terms."""
    if basis is None:
        basis = _nasa_basis(T)
    S0 = torch.mm(basis, species.nasa_tables.s) * species.Ru  # [N,nsp]

    if X is None:
        X = mole_fractions(Y, species)
    X_safe = torch.clamp(X, min=1e-30)
    return S0 - species.Ru * torch.log(X_safe) - species.Ru * torch.log(P / species.one_atm)


# ---------------------------------------------------------------------------
# Mixture properties
# ---------------------------------------------------------------------------
def cp_mole(
    T: Tensor, Y: Tensor, species: SpeciesData, *,
    X: Tensor | None = None, cp_over_R: Tensor | None = None,
    basis: Tensor | None = None,
) -> Tensor:
    """Mixture molar cp [J/(kmol K)]."""
    if X is None:
        X = mole_fractions(Y, species)
    if cp_over_R is None:
        cp_over_R = _species_cp_over_R(T, species, basis=basis)
    return (species.Ru * cp_over_R * X).sum(dim=1, keepdim=True)  # [N,1]


def cp_mass(
    T: Tensor, Y: Tensor, species: SpeciesData, *,
    cp_mole_v: Tensor | None = None, mmw: Tensor | None = None,
) -> Tensor:
    """Mixture mass-specific cp [J/(kg K)]."""
    if cp_mole_v is None:
        cp_mole_v = cp_mole(T, Y, species)
    if mmw is None:
        mmw = mean_molecular_weight(Y, species)
    return cp_mole_v / mmw


def cv_mass(
    T: Tensor, Y: Tensor, species: SpeciesData, *,
    cp_mass_v: Tensor | None = None, mmw: Tensor | None = None,
) -> Tensor:
    """Mixture mass-specific cv [J/(kg K)] = cp - R_specific."""
    if mmw is None:
        mmw = mean_molecular_weight(Y, species)
    if cp_mass_v is None:
        cp_mass_v = cp_mass(T, Y, species, mmw=mmw)
    R_spec = species.Ru / mmw
    return cp_mass_v - R_spec


def enthalpy_mole(
    T: Tensor, Y: Tensor, species: SpeciesData, *,
    X: Tensor | None = None, H: Tensor | None = None,
) -> Tensor:
    """Mixture molar enthalpy [J/kmol]."""
    if X is None:
        X = mole_fractions(Y, species)
    if H is None:
        H = _species_enthalpy_molar(T, species)
    return (H * X).sum(dim=1, keepdim=True)


def enthalpy_mass(
    T: Tensor, Y: Tensor, species: SpeciesData, *, H: Tensor | None = None,
) -> Tensor:
    """Mixture mass-specific enthalpy [J/kg]."""
    if H is None:
        H = _species_enthalpy_molar(T, species)
    h_i = H / species.molecular_weights.T
    return (h_i * Y).sum(dim=1, keepdim=True)


def entropy_mole(
    T: Tensor, P: Tensor, Y: Tensor, species: SpeciesData, *,
    X: Tensor | None = None, S: Tensor | None = None,
) -> Tensor:
    """Mixture molar entropy [J/(kmol K)], including mixing + pressure terms."""
    if X is None:
        X = mole_fractions(Y, species)
    if S is None:
        S = _species_entropy_molar(T, P, Y, species, X=X)
    return (S * X).sum(dim=1, keepdim=True)


def entropy_mass(
    T: Tensor, P: Tensor, Y: Tensor, species: SpeciesData, *, S: Tensor | None = None,
) -> Tensor:
    """Mixture mass-specific entropy [J/(kg K)], including mixing + pressure terms."""
    if S is None:
        S = _species_entropy_molar(T, P, Y, species)
    s_i = S / species.molecular_weights.T
    return (s_i * Y).sum(dim=1, keepdim=True)


def sound_speed(
    T: Tensor, P: Tensor, Y: Tensor, species: SpeciesData, *,
    cp_mass_v: Tensor | None = None, cv_mass_v: Tensor | None = None,
    mmw: Tensor | None = None,
) -> Tensor:
    """Ideal-gas speed of sound: a = sqrt(gamma * R_specific * T)."""
    if mmw is None:
        mmw = mean_molecular_weight(Y, species)
    if cp_mass_v is None:
        cp_mass_v = cp_mass(T, Y, species, mmw=mmw)
    if cv_mass_v is None:
        cv_mass_v = cv_mass(T, Y, species, cp_mass_v=cp_mass_v, mmw=mmw)
    gamma = cp_mass_v / torch.clamp(cv_mass_v, min=1e-30)
    R_spec = species.Ru / mmw
    return torch.sqrt(torch.clamp(gamma * R_spec * T, min=0.0))


# ---------------------------------------------------------------------------
# Bulk evaluation
# ---------------------------------------------------------------------------
def compute_all(T: Tensor, P: Tensor, Y: Tensor, species: SpeciesData) -> dict[str, Tensor]:
    """Compute every property of one (T, P, Y) state, sharing each
    intermediate (mmw, X, rho, the three NASA-7 polynomial tables) exactly
    once. Values are identical to calling the individual functions. This
    exists because `Thermo.set_states` needs all of them on every call and
    sits in the innermost loop of the FD-Newton solve, where the ~4x
    redundant work of independent calls dominates solve time.

    Keys match the `Thermo` attribute names (`cp`, `H`, `S` are the
    species-level [N,nsp] tables).
    """
    mmw = mean_molecular_weight(Y, species)
    rho = density_mass(T, P, Y, species, mmw=mmw)
    X = mole_fractions(Y, species, mmw=mmw)
    C = molar_concentrations(T, P, Y, species, rho=rho)

    basis = _nasa_basis(T)
    cp_over_R = _species_cp_over_R(T, species, basis=basis)
    cp_mole_v = cp_mole(T, Y, species, X=X, cp_over_R=cp_over_R)
    cp_mass_v = cp_mass(T, Y, species, cp_mole_v=cp_mole_v, mmw=mmw)
    cv_mass_v = cv_mass(T, Y, species, cp_mass_v=cp_mass_v, mmw=mmw)

    H = _species_enthalpy_molar(T, species, basis=basis)
    S = _species_entropy_molar(T, P, Y, species, X=X, basis=basis)

    return {
        "mean_molecular_weight": mmw,
        "density_mass": rho,
        "X": X,
        "C": C,
        "cp": cp_over_R,
        "cp_mole": cp_mole_v,
        "cp_mass": cp_mass_v,
        "cv_mass": cv_mass_v,
        "H": H,
        "enthalpy_mole": enthalpy_mole(T, Y, species, X=X, H=H),
        "enthalpy_mass": enthalpy_mass(T, Y, species, H=H),
        "S": S,
        "entropy_mole": entropy_mole(T, P, Y, species, X=X, S=S),
        "entropy_mass": entropy_mass(T, P, Y, species, S=S),
        "sound_speed": sound_speed(
            T, P, Y, species, cp_mass_v=cp_mass_v, cv_mass_v=cv_mass_v, mmw=mmw,
        ),
    }
