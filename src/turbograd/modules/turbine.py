from __future__ import annotations

from typing import Optional

import torch

from .turbomachinery import Turbomachinery
from .component import error
from .corrections import flow_correction_factor, rotor_speed_correction_factor
from ..thermodynamics import properties as props
from ..thermodynamics.gas import solve_T_at_P


class Turbine(Turbomachinery):
    """Turbine. Extracts work from the hot gas to drive the compressor(s) on its shaft.

    Owns the same `beta` unknown as `Compressor`, matched by the same
    `W_error`. It additionally closes the shaft power balance. `PW_error`
    requires that power produced equal power consumed by the compressors on
    that shaft. This determines shaft speed, and is why the turbine must
    execute last on its shaft - only then has every other member added its
    power to the sum.

    Design pressure ratio is not prescribed but solved
    (`solve_PR_for_power`). The turbine is sized to whatever expansion
    supplies exactly the power the compressor requires.
    """

    _FORWARD_SCRATCH_ATTRS = (
        "N", "Nc", "Ncmap", "betamap", "Wc", "PR", "Eta", "W", "PW",
        "_upstream_W", "_T_in", "_eta_mech",
    )

    def __init__(
        self,
        name: str,
        stationin: int,
        stationout: int,
        turbine_map=None,
        shaft_nr: int = 1,
        Ndes: float | None = None,
        Etades: float | None = None,
        Ncmapdes: float | None = None,
        betamapdes: float | None = None,
        Etamechdes: float | None = None,
        debug: bool = False,
    ) -> None:
        super().__init__(name=name, stationin=stationin, stationout=stationout, debug=debug)

        if turbine_map is None:
            raise ValueError(f"{self.name}: turbine_map must be provided.")
        self._init_turbomachinery(turbine_map, shaft_nr=shaft_nr)

        device = self._infer_device()

        # Prescribed design parameters
        self.design.reg_scalar("Ndes", Ndes, device=device)
        self.design.reg_scalar("Etades", Etades, device=device)
        self.design.reg_scalar("Ncmapdes", Ncmapdes, device=device)
        self.design.reg_scalar("betamapdes", betamapdes, device=device)
        self.design.reg_scalar("Etamechdes", Etamechdes, device=device)

        # Derived design parameters (computed in forward_design)
        self.design.reg_scalar("Wdes", None, device=device)
        self.design.reg_scalar("Wcdes", None, device=device)
        self.design.reg_scalar("Ncdes", None, device=device)
        self.design.reg_scalar("PRdes", None, device=device)
        self.design.reg_scalar("PWdes", None, device=device)
        self.design.reg_scalar("SFmap_Wc", None, device=device)
        self.design.reg_scalar("SFmap_PR", None, device=device)
        self.design.reg_scalar("SFmap_Eta", None, device=device)

    # -------------------------
    # Error equations
    # -------------------------
    @error("W_error")
    def _W_error(self) -> torch.Tensor:
        """Flow the map demands, against flow the upstream component delivers."""
        return (self.W - self._upstream_W) / self.design.Wdes

    @error("PW_error")
    def _PW_error(self) -> torch.Tensor:
        """Shaft power balance. Power produced equals power consumed.

        `PW_sum` is the sum of every shaft member's contribution (positive
        from compressors, negative from this turbine). It is zero exactly
        at steady-state shaft speed. Driving it to zero determines N.
        """
        return self.shaft.PW_sum / self.design.PWdes

    def set_design_point(self, *, Ndes, Etades, Ncmapdes, betamapdes, Etamechdes) -> None:
        """Choose the turbine's design point. Run forward_design() to size it."""
        with torch.no_grad():
            for name, value in dict(
                Ndes=Ndes, Etades=Etades, Ncmapdes=Ncmapdes,
                betamapdes=betamapdes, Etamechdes=Etamechdes,
            ).items():
                getattr(self.design, name).copy_(self._tensor(value))

    def _check_prescribed_ready(self) -> None:
        for name in ("Ndes", "Etades", "Ncmapdes", "betamapdes", "Etamechdes"):
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{name}' not set.")

    def _check_design_ready(self) -> None:
        self._check_prescribed_ready()
        for name in ("Wdes", "Wcdes", "Ncdes", "PRdes", "PWdes",
                   "SFmap_Wc", "SFmap_PR", "SFmap_Eta"):
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{name}' not computed. "
                    "Call forward_design() first."
                )

    def solve_PR_for_power(
        self, gas, PW_target, W, Eta,
        PR_init: float = 3.0, n_iter: int = 20, tol: float | None = None,
        debug: bool = False,
    ) -> torch.Tensor:
        """Find the pressure ratio at which this turbine delivers PW_target.

        Design-point sizing runs backwards from the rest of the engine.
        Total compressor power demand is known, and PR is solved for so the
        turbine supplies exactly that. Power rises monotonically with PR, so
        a scalar Newton with a finite-difference slope converges in a
        handful of steps.

        Design-point only and local. It is not part of the engine's square
        system. PR is stored as `PRdes` afterward.
        """
        _eps = torch.finfo(self._dtype).eps
        # Tolerances scale with the working precision, so a float32 engine
        # does not chase a residual below its own round-off.
        if tol is None:
            tol = 1e-6 if _eps < 1e-10 else _eps**0.5
        fd_rel = 1e-6 if _eps < 1e-10 else _eps**0.5
        slope_guard = 1e-12 if _eps < 1e-10 else _eps * 1e4

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Y_in = gas.Y.to(self._dtype)
        h_in = gas.enthalpy_mass.to(self._dtype)
        s_in = gas.entropy_mass.to(self._dtype)
        species = gas.species

        PR = self._tensor(PR_init)

        if debug:
            print(f"\n--- solve_PR_for_power ---")
            print(f"  PW_target = {float(PW_target):.2f} W")
            print(f"  W = {float(W):.4f} kg/s, Eta = {float(Eta):.4f}")

        def _shaft_power(P_out: torch.Tensor) -> torch.Tensor:
            T_is = solve_T_at_P(
                T_in, P_out, Y_in, species, s_in,
                mode="entropy", n_iter=10,
            )
            h_is = props.enthalpy_mass(T_is, Y_in, species).to(self._dtype)
            h_out = h_in - Eta * (h_in - h_is)
            return W * (h_out - h_in)

        for iteration in range(n_iter):
            PW = _shaft_power(P_in / PR)
            residual = PW - PW_target

            if debug:
                print(f"  Iter {iteration}: PR={float(PR):.4f}, PW={float(PW):.2f}, "
                      f"res={float(residual):.2e}")

            if torch.abs(residual) < tol:
                if debug:
                    print(f"  Converged at iter {iteration}")
                break

            dPR = PR * fd_rel
            PW_plus = _shaft_power(P_in / (PR + dPR))

            dPW_dPR = (PW_plus - PW) / dPR
            # A flat slope would send the Newton step to infinity; stop and
            # let the design-point check report the unconverged PR instead.
            if torch.abs(dPW_dPR) < slope_guard:
                if debug:
                    print(f"  Warning: near-zero derivative, stopping")
                break

            PR = PR - residual / dPW_dPR
            # Keep the iterate in the range a real turbine occupies, so one
            # bad step cannot walk into PR < 1 (a compressor) and stick.
            PR = torch.clamp(PR, min=1.01, max=20.0)

        return PR

    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Size this turbine to the power the rest of its shaft requires.

        Unlike the compressor (PR prescribed), the turbine's design PR is
        derived from the shaft power balance, so it must run after every
        compressor on its shaft has added its contribution to `PW_sum`.
        """
        system = system or {}
        self._check_prescribed_ready()

        self.PrintPerformance("Turbine Inlet Condition (DP)", gas)

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        Wdes = gas.W.to(self._dtype).reshape(())

        Ndes = self.design.Ndes.to(self._dtype)
        Etades = self.design.Etades.to(self._dtype)
        Etamechdes = self.design.Etamechdes.to(self._dtype)
        Ncmapdes = self.design.Ncmapdes.to(self._dtype)
        betamapdes = self.design.betamapdes.to(self._dtype)

        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)

        Wcdes = Wdes * flow_correction_factor(T_in, P_in)
        Ncdes = Ndes / rotor_speed_correction_factor(T_in)

        # Compressors have already added their demand to PW_sum as positive
        # power. Balance means the total is zero, so this turbine must produce
        # -PW_sum - and produce a little more than that, since only the
        # fraction Etamech of what it makes survives bearings and gearing.
        PWdes = -self.shaft.PW_sum.reshape(()) / Etamechdes
        PRdes = self.solve_PR_for_power(
            gas=gas, PW_target=PWdes, W=Wdes, Eta=Etades,
            PR_init=1.9, n_iter=20, debug=self.debug,
        )

        wcmap_raw, prmap_raw, etamap_raw = self._evaluate_map(Ncmapdes, betamapdes)
        SFmap_Wc = Wcdes / wcmap_raw.squeeze()
        SFmap_PR = (PRdes - 1.0) / (prmap_raw.squeeze() - 1.0)
        SFmap_Eta = Etades / etamap_raw.squeeze()

        self.N = Ndes
        self.Nc = Ncdes
        self.Wc = Wcdes
        self.W = Wdes
        self.PR = PRdes
        self.Eta = Etades

        P_out = P_in / PRdes
        outlet_gas, h_in, h_out = self._expansion(gas, P_out, Etades)

        # Negative: enthalpy falls across a turbine, so it gives power back.
        self.PW = Wdes * (h_out - h_in)
        outlet_gas = outlet_gas.replace(W=Wdes.reshape(1, 1))

        self.shaft.accumulate_power(Etamechdes * self.PW)

        with torch.no_grad():
            self.design.Wcdes.copy_(Wcdes.reshape(()))
            self.design.Ncdes.copy_(Ncdes.reshape(()))
            self.design.PRdes.copy_(PRdes.reshape(()))
            self.design.PWdes.copy_(PWdes.reshape(()))
            self.design.SFmap_Wc.copy_(SFmap_Wc.reshape(()))
            self.design.SFmap_PR.copy_(SFmap_PR.reshape(()))
            self.design.SFmap_Eta.copy_(SFmap_Eta.reshape(()))

        system["PW_turb"] = self.PW
        self.shaft.set_Ndes(Ndes)

        self.PrintPerformance("Turbine Outlet Condition (DP)", outlet_gas)

        self.record_station_auto(outlet_gas, station=self.stationout)
        return outlet_gas

    def _read_inlet(self, gas, system):
        """Inlet conditions, remembering the arriving flow for `W_error`."""
        self._eta_mech = self.design.Etamechdes.to(self._dtype)

        T_in = gas.T.to(self._dtype)
        P_in = gas.P.to(self._dtype)
        self._upstream_W = gas.W.to(self._dtype)
        return T_in, P_in

    def _apply_expansion(self, gas, T_in, P_in, system):
        """Expand the gas, then update flow, shaft power, and errors."""
        P_out = P_in / self.PR
        outlet_gas, h_in, h_out = self._expansion(gas, P_out, self.Eta)

        self.W = self.Wc / flow_correction_factor(T_in, P_in)
        self.PW = self.W * (h_out - h_in)

        # Order matters: PW_error reads shaft.PW_sum, so this turbine's own
        # power has to be in the sum before the errors are evaluated.
        # Reversing these two lines balances the shaft against a total that
        # is missing its only power source.
        self.shaft.accumulate_power(self._eta_mech * self.PW)
        self._set_errors()

        outlet_gas = outlet_gas.replace(W=self.W.reshape(-1, 1))
        system["PW_turb"] = self.PW
        return outlet_gas

    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Run the sized turbine at the solver's current iterate.

        Same structure as `Compressor.forward` (map lookup at speed/beta),
        plus the shaft power balance, so this contributes two errors.
        """
        self._check_design_ready()
        system = system or {}

        self.PrintPerformance("Turbine Inlet Condition", gas)

        T_in, P_in = self._read_inlet(gas, system)
        self._T_in = T_in

        state_N = self.shaft.states.N.to(self._dtype)
        state_beta = self.states.beta.to(self._dtype)

        Ncmap, betamap = self._compute_map_coordinates(state_N, state_beta)
        wcmap, prmap, etamap = self._evaluate_map(Ncmap, betamap)
        self._scale_map_outputs(wcmap, prmap, etamap)
        outlet_gas = self._apply_expansion(gas, T_in, P_in, system)

        self.PrintPerformance("Turbine Outlet Condition", outlet_gas)

        extras = {
            "Nc": self.Nc.reshape(-1),
            "Ncmap": self.Ncmap.reshape(-1),
            "betamap": self.betamap.reshape(-1),
            "Wc": self.Wc.reshape(-1),
            "PR": self.PR.reshape(-1),
            "Eta": self.Eta.reshape(-1),
        }
        self.record_station_auto(outlet_gas, station=self.stationout, extras=extras)
        return outlet_gas
