from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from .component import Component, error
from ..thermodynamics import properties as props
from ..thermodynamics.gas import solve_T_at_P

#: Floor on |V| when forming the analytic dV/dP = -1/(rho*V). Physical guard,
#: not a dtype-derived hyperparameter: V vanishes only as P_th -> P0, which is
#: the far end of the clamp range and nowhere near a throat. 1 m/s against a
#: throat velocity of order 500 m/s.
_V_FLOOR = 1.0


def _nozzle_tolerances(dtype: torch.dtype):
    """Tolerances for the nozzle's inner Newton solves, scaled to the precision.

    Returns (tol, tol_tight, fd_rel, slope_guard, cd_guard, tol_rel).

    `tol_rel` is the throat Newton's stopping test, measured relative to the
    local sound speed rather than absolutely. Its residual `V - a` is a
    velocity of order 500 m/s, so an absolute 1e-6 would be twelve significant
    digits - against an engine that is only asked to match its reference to
    0.15 %. Chasing it cost a whole extra iteration on half of all choked
    calls, for nothing.

    It sits one decade tighter than `tol`, and that gap matters in both
    directions. An inner solve looser than the outer one that consumes it
    injects noise the outer Newton can never converge through. A much
    tighter one just burns iterations. One decade is the working margin.
    """
    eps = torch.finfo(dtype).eps
    if eps < 1e-10:
        return 1e-6, 1e-8, 1e-4, 1e-12, 1e-12, 1e-7
    tol = eps**0.5
    tol_tight = eps**0.5
    fd_rel = eps ** (1 / 3)
    slope_guard = eps * 1e4
    cd_guard = eps * 1e4
    return tol, tol_tight, fd_rel, slope_guard, cd_guard, tol / 10.0


class ThroatResidual(NamedTuple):
    """One evaluation of the choking residual ``f(P) = V(P) - a(P)``.

    Carries everything the expansion was going to recompute anyway: the
    converged ``T`` (so the caller can warm-start the next evaluation), the
    analytic slope, and the three properties the choked exit state needs.
    """

    f: torch.Tensor
    T: torch.Tensor
    dfdP: torch.Tensor
    a: torch.Tensor
    rho: torch.Tensor
    h: torch.Tensor


class ExhaustNozzle(Component):
    """Convergent exhaust nozzle. Fixed throat area, sized at the design point.

    Closes the engine's system. Throat flow at current conditions must
    equal the flow arriving from upstream (`W_error`). This is the last
    constraint fixing the rest of the engine's operating point.

    Two flow regimes are selected per sample. Below approximately a 2:1
    pressure ratio, the gas expands fully to ambient (subsonic). Above it,
    the throat reaches sonic velocity and throat conditions no longer
    depend on ambient pressure (choked). See `_calculate_expansion_to_A`.

    Gross thrust is published as `system["FG"]`.
    """

    _FORWARD_SCRATCH_ATTRS = (
        "_upstream_W", "_outlet_W", "Athroat", "Athroat_geom",
        "Pthroat", "Tthroat", "Vthroat", "Mthroat", "FG",
    )

    def __init__(
        self,
        name: str,
        stationin: int,
        stationthroat: int,
        stationout: int,
        # ---- prescribed design parameters ----
        CXdes: float | None = None,
        CVdes: float | None = None,
        CDdes: float | None = None,
        debug: bool = False,
    ) -> None:
        super().__init__(name=name, stationin=stationin, stationout=stationout, debug=debug)

        self.stationthroat = int(stationthroat)

        device = self._infer_device()

        # Prescribed design parameters (user-provided)
        self.design.reg_scalar("CXdes", CXdes, device=device)
        self.design.reg_scalar("CVdes", CVdes, device=device)
        self.design.reg_scalar("CDdes", CDdes, device=device)

        # Derived design parameters (computed in forward_design)
        self.design.reg_scalar("Wdes", None, device=device)
        self.design.reg_scalar("Athroat_des", None, device=device)

    @error("W_error")
    def _W_error(self) -> torch.Tensor:
        """Flow the throat can pass, against flow arriving from upstream.

        Closes the engine's system. Bounds how much air the compressor can
        deliver to what the exhaust can physically pass.
        """
        return (self._upstream_W - self._outlet_W) / self.design.Wdes

    def set_design_point(self, *, CXdes, CVdes, CDdes) -> None:
        """Set the nozzle's loss coefficients. Run forward_design() to size it."""
        with torch.no_grad():
            for name, value in dict(
                CXdes=CXdes,
                CVdes=CVdes,
                CDdes=CDdes,
            ).items():
                getattr(self.design, name).copy_(self._tensor(value))

    def _check_prescribed_ready(self) -> None:
        required = ["CXdes", "CVdes", "CDdes"]
        for name in required:
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{name}' not set.")

    def _check_design_ready(self) -> None:
        self._check_prescribed_ready()
        derived = ["Wdes", "Athroat_des"]
        for name in derived:
            if torch.isnan(getattr(self.design, name)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{name}' not computed. "
                    "Call forward_design() first."
                )

    def _residual_A_expansion(self, Ps, h0, s0, T_init, Y, species, tol=None):
        """How far from choking the throat is at pressure Ps: f = V - a.

        Choking *is* the condition V = a, so the throat pressure is the root
        of this function and finding it is what the Newton above does. The
        flow accelerates as pressure drops while the sound speed falls only
        slowly, so f rises monotonically and the root is well behaved.

        Returns a `ThroatResidual` carrying the converged T (to warm-start
        the next evaluation), the analytic slope, and the properties the
        caller would otherwise recompute.
        """
        Ps = Ps.reshape(-1, 1)

        T = solve_T_at_P(
            T_init, Ps, Y, species, s0, mode="entropy", n_iter=8, tol=tol,
        )

        # `sound_speed` needs mmw, cp and cv anyway and then discards them, so
        # threading them through here makes the analytic slope below free.
        mmw = props.mean_molecular_weight(Y, species)
        cp = props.cp_mass(T, Y, species, mmw=mmw)
        cv = props.cv_mass(T, Y, species, cp_mass_v=cp, mmw=mmw)
        a_th = props.sound_speed(
            T, Ps, Y, species, cp_mass_v=cp, cv_mass_v=cv, mmw=mmw,
        )
        rho_th = props.density_mass(T, Ps, Y, species, mmw=mmw)
        h_th = props.enthalpy_mass(T, Y, species)

        dh_th = h0 - h_th
        V_th = torch.where(
            dh_th >= 0.0,
            torch.sqrt(torch.clamp(2.0 * dh_th, min=0.0)),
            -torch.sqrt(torch.clamp(2.0 * (-dh_th), min=0.0)),
        )

        f = V_th - a_th

        # Analytic df/dP along the isentrope, replacing a finite-difference
        # probe that cost a second full T-solve on every iteration:
        #   dh/dP = 1/rho  and  V = sqrt(2(h0 - h))   =>  dV/dP = -1/(rho*V)
        #   a^2 = gamma*R*T,  T ~ P^((gamma-1)/gamma) =>  da/dP = a(g-1)/(2*g*P)
        #
        # Both terms are needed. It is tempting to drop da/dP as second-order,
        # but at the throat V = a exactly, which puts the two in the ratio
        # (gamma-1)/2 ~ 0.165. Dropping it leaves the slope a consistent 15 %
        # short, and Newton degrades from quadratic to linear - more
        # iterations than the saved evaluation ever bought. With it, the
        # analytic slope is within 0.7 % of the finite difference.
        gamma = cp / torch.clamp(cv, min=1e-30)
        dV_dP = -1.0 / (rho_th * torch.clamp(V_th, min=_V_FLOOR))
        da_dP = a_th * (gamma - 1.0) / (2.0 * gamma * Ps)

        return ThroatResidual(
            f=f, T=T, dfdP=dV_dP - da_dP, a=a_th, rho=rho_th, h=h_th,
        )

    def _calculate_expansion_to_A(self, gas, pressure_ratio, A, max_iter=20,
                                  tol=None, tol_rel=None):
        """Expand the gas through a throat of area A. Returns exit conditions.

        Regime is decided per sample. In the subsonic case, gas expands
        fully to ambient and exit pressure is known directly. In the choked
        case, the throat is at sonic velocity with exit pressure above
        ambient, solved for via `_residual_A_expansion`.

        The subsonic solution is computed for every sample first and used
        as a fallback. The Newton then runs only on rows that are actually
        choked. A batch is usually all one regime or the other, so the
        all-subsonic case skips the Newton entirely.

        Returns (P_exit, T_exit, V_exit, m_dot, h0, h_exit).
        """
        _tol, _, _, _slope_guard, _, _tol_rel = _nozzle_tolerances(gas.T.dtype)
        if tol is None:
            tol = _tol
        if tol_rel is None:
            tol_rel = _tol_rel

        P0 = gas.P                  # (n_points, 1)
        T0 = gas.T                  # (n_points, 1)
        Y0 = gas.Y                  # (n_points, nsp)
        species = gas.species
        h0 = gas.enthalpy_mass      # (n_points, 1)
        s0 = gas.entropy_mass       # (n_points, 1)

        # --- Subsonic path: isentropic expansion to P_exit ---
        P_exit_sub = P0 / pressure_ratio   # (n_points, 1)

        T_exit_sub = solve_T_at_P(
            T0, P_exit_sub, Y0, species, s0, mode="entropy", n_iter=8, tol=tol,
        )                                        # (n_points, 1)

        h_exit_sub = props.enthalpy_mass(T_exit_sub, Y0, species)
        rho_exit_sub = props.density_mass(T_exit_sub, P_exit_sub, Y0, species)
        a_exit_sub = props.sound_speed(T_exit_sub, P_exit_sub, Y0, species)

        dh_sub = h0 - h_exit_sub
        V_exit_sub = torch.where(
            dh_sub >= 0.0,
            torch.sqrt(torch.clamp(2.0 * dh_sub, min=0.0)),
            -torch.sqrt(torch.clamp(2.0 * (-dh_sub), min=0.0)),
        )
        M_exit = V_exit_sub / a_exit_sub

        # Subsonic mass flow
        m_dot_sub = A * V_exit_sub * rho_exit_sub  # (n_points, 1)

        # If the subsonic answer comes out supersonic, it is not physical: the
        # throat cannot exceed Mach 1, so that sample is choked instead.
        is_choked = (M_exit >= 1.0)

        if not is_choked.any():
            return P_exit_sub, T_exit_sub, V_exit_sub, m_dot_sub, h0, h_exit_sub

        # Only the choked rows enter the Newton below. Membership is fixed
        # here and never changes, and the select at the end throws away every
        # non-choked row's result anyway - on a turbofan envelope only ~15 %
        # of a batch is choked, so carrying the rest would waste most of
        # every residual evaluation.
        #
        # Safe because rows are independent: `solve_T_at_P` freezes a
        # converged row instead of letting it drift, so no row's trajectory
        # depends on who else is in the batch. Not bit-identical, though -
        # property evaluations sum over species, and a narrower batch sums in
        # a different order, moving results by ~1e-14 relative. Convergence
        # flags and iteration counts do match exactly; anything larger than
        # that in the probes is a bug, not noise.
        n_points = is_choked.shape[0]
        choked_indices = is_choked.reshape(-1).nonzero(as_tuple=True)[0]

        def _choked_rows(t):
            """Broadcast `t` to full batch height, then keep the choked rows."""
            return t.expand(n_points, t.shape[-1]).index_select(0, choked_indices)

        def _to_full_batch(sub, value):
            """Fills the full batch width: `value` on choked rows, the subsonic state elsewhere.

            Those rows are discarded by the `torch.where` below. Filling
            them with a real state keeps every downstream expression
            finite, rather than relying on that discard.
            """
            return sub.expand(n_points, sub.shape[-1]).clone().index_copy_(0, choked_indices, value)

        P0_c = _choked_rows(P0)
        h0_c, s0_c, T0_c, Y0_c = (
            _choked_rows(h0), _choked_rows(s0), _choked_rows(T0), _choked_rows(Y0),
        )

        # 1.9 is close to the critical pressure ratio for these gases, so the
        # first guess already sits near the root.
        P_th = P0_c / 1.9

        residual = self._residual_A_expansion(
            P_th, h0_c, s0_c, T0_c, Y0_c, species, tol=tol,
        )

        # Converged rows freeze rather than leaving the loop, so the whole
        # batch stays one tensor. See `_nozzle_tolerances` for why the test is
        # relative to the sound speed.
        converged_mask = residual.f.abs() < tol_rel * residual.a
        for _ in range(max_iter):
            if converged_mask.all():
                break

            # A zero step is how a frozen or flat-sloped row stays put.
            active = (~converged_mask) & (residual.dfdP.abs() > _slope_guard)
            step = torch.where(active, residual.f / residual.dfdP, torch.zeros_like(residual.f))
            P_new = P_th - step.reshape(-1, 1)
            # Throat pressure cannot exceed the inlet's, and driving it to
            # zero would send the isentropic T-solve somewhere unrecoverable.
            P_th = torch.clamp(P_new, min=P0_c * 1e-3, max=P0_c)

            # Warm-start T from the previous iterate: consecutive throat
            # pressures are close, so the inner solve needs a step or two.
            residual = self._residual_A_expansion(
                P_th, h0_c, s0_c, residual.T, Y0_c, species, tol=tol,
            )
            converged_mask = converged_mask | (residual.f.abs() < tol_rel * residual.a)

        # The final residual was evaluated at the accepted P_th, so it already
        # carries the throat properties - no need to recompute them.
        P_th = _to_full_batch(P_exit_sub, P_th)           # (n_points, 1)
        T_throat_chk = _to_full_batch(T_exit_sub, residual.T)  # (n_points, 1)
        a_throat_chk = _to_full_batch(a_exit_sub, residual.a)
        rho_throat_chk = _to_full_batch(rho_exit_sub, residual.rho)
        h_exit_chk = _to_full_batch(h_exit_sub, residual.h)

        V_throat_chk = a_throat_chk                # (n_points, 1)
        m_dot_chk = A * a_throat_chk * rho_throat_chk  # (n_points, 1)

        # Every sample now has both answers; keep the one its regime calls for.
        choked = is_choked.reshape(-1, 1)

        P_exit = torch.where(choked, P_th, P_exit_sub)
        T_exit = torch.where(choked, T_throat_chk, T_exit_sub)
        V_exit = torch.where(choked, V_throat_chk, V_exit_sub)
        m_dot = torch.where(choked, m_dot_chk, m_dot_sub)
        h_exit = torch.where(choked, h_exit_chk, h_exit_sub)

        return P_exit, T_exit, V_exit, m_dot, h0, h_exit

    def _solve_A_for_massflow(self, gas, W_target, pressure_ratio,
                              A_init=0.01, n_iter=20, tol=None, debug=False):
        """Find the throat area that passes exactly W_target.

        Design-point sizing, the inverse of the off-design pass. There,
        area is fixed and flow follows from it. Here, flow is given and
        area is solved for. Monotonic (larger throat, more flow), so Newton
        with a finite-difference slope is sufficient. Each residual costs a
        full expansion solve.
        """
        device = gas.T.device
        dtype = gas.T.dtype
        _tol, _tol_tight, _fd_rel, _slope_guard, _, _ = _nozzle_tolerances(dtype)
        if tol is None:
            tol = _tol
        W_target = W_target.reshape(())

        A = torch.tensor(A_init, dtype=dtype, device=device)

        if debug:
            print(f"\n--- solve_A_for_massflow ---")
            print(f"  W_target = {float(W_target):.4f} kg/s")
            print(f"  pressure_ratio = {float(pressure_ratio):.4f}")

        is_choked = False
        M_throat = torch.zeros((), dtype=dtype, device=device)
        V_throat = torch.zeros((), dtype=dtype, device=device)

        for iteration in range(n_iter):
            P_throat, T_throat_k, V_throat_k, W_computed, _, _ = self._calculate_expansion_to_A(
                gas=gas, pressure_ratio=pressure_ratio, A=A, max_iter=15, tol=_tol_tight,
            )

            f = W_computed - W_target

            if debug:
                print(f"  Iter {iteration}: A = {float(A):.6f} m², W = {float(W_computed):.4f}, residual = {float(f):.2e}")

            if torch.abs(f) < tol:
                if debug:
                    print(f"  Converged at iter {iteration}")
                V_throat = V_throat_k
                a_throat = props.sound_speed(
                    T_throat_k.reshape(1, 1), P_throat.reshape(1, 1),
                    gas.Y, gas.species,
                )
                M_throat = V_throat / a_throat
                is_choked = (M_throat > 0.99).item()
                break

            dA = A * _fd_rel
            A_plus = A + dA

            _, _, _, W_plus, _, _ = self._calculate_expansion_to_A(
                gas=gas, pressure_ratio=pressure_ratio, A=A_plus, max_iter=15, tol=_tol_tight,
            )

            dW_dA = (W_plus - W_computed) / dA

            if torch.abs(dW_dA) < _slope_guard:
                if debug:
                    print(f"  Warning: near-zero derivative, stopping")
                break

            A = A - f / dW_dA
            A = torch.clamp(A, min=1e-6, max=10.0)

        return A, M_throat, V_throat, is_choked

    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Size the throat so it passes exactly the design flow.

        Fixes throat area, the one piece of nozzle geometry the off-design
        model depends on. Every off-design behavior follows from it.
        """
        system = system or {}

        self._check_prescribed_ready()

        # Unlike every other component, the nozzle needs to know what it is
        # exhausting into - the pressure it can expand down to.
        if "Pamb" in system:
            Pamb = system["Pamb"]
        elif "Psa" in system:
            Pamb = system["Psa"]
        else:
            raise RuntimeError(
                f"{self.name}: missing ambient pressure. Provide system['Pamb'] (preferred) "
                "or system['Psa']."
            )

        self.PrintPerformance("Inlet Condition (DP)", gas)

        # Inlet conditions
        P_in = gas.P.to(self._dtype)
        Pamb = Pamb.to(self._dtype)

        # Wdes from upstream (turbine outlet)
        Wdes = gas.W.to(self._dtype).reshape(())

        # Prescribed coefficients
        CXdes = self.design.CXdes.to(self._dtype)
        CVdes = self.design.CVdes.to(self._dtype)
        CDdes = self.design.CDdes.to(self._dtype)

        # Store Wdes
        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)

        # How much expansion is available. Past roughly 1.9 the nozzle chokes.
        pressure_ratio = P_in / Pamb

        Athroat_des, _, _, is_choked = self._solve_A_for_massflow(
            gas=gas,
            W_target=Wdes,
            pressure_ratio=pressure_ratio,
            A_init=0.01,
            n_iter=20,
            debug=self.debug,
        )

        with torch.no_grad():
            self.design.Athroat_des.copy_(Athroat_des.reshape(()))

        self.Athroat = Athroat_des

        # Two different areas. `Athroat` is effective flow area, what the
        # physics uses. `Athroat_geom` is the hole an engineer would machine,
        # larger by 1/CD because the flow separates from the walls and does
        # not fill the opening.
        _, _, _, _, cd_guard, _ = _nozzle_tolerances(self._dtype)
        eps = self._tensor(cd_guard)
        CD_safe = torch.where(CDdes.abs() < eps, eps, CDdes)
        self.Athroat_geom = self.Athroat / CD_safe

        P_throat, T_throat, V_throat_isentropic, W_throat, _, _ = self._calculate_expansion_to_A(
            gas=gas,
            pressure_ratio=pressure_ratio,
            A=self.Athroat,
        )

        throat_gas = gas.replace(
            T=T_throat.reshape(1, 1),
            P=P_throat.reshape(1, 1),
            W=W_throat.reshape(1, 1),
        )

        self.Pthroat = P_throat
        self.Tthroat = T_throat
        # CV is the velocity coefficient: a real jet leaves slightly slower
        # than the isentropic calculation says, from friction and swirl.
        self.Vthroat = V_throat_isentropic * CVdes

        a_throat = throat_gas.sound_speed.to(self._dtype)
        self.Mthroat = self.Vthroat / a_throat

        self.record_station_auto(throat_gas, station=self.stationthroat)

        # Convergent nozzle, so the throat is the exit: the gas is labelled at
        # ambient pressure but is not expanded any further.
        outlet_gas = throat_gas.replace(P=Pamb.reshape(1, 1))

        self.PrintPerformance("Outlet Condition (DP)", outlet_gas)

        # Two sources of thrust. Momentum, W * V, is the main one. Pressure
        # thrust, A * (P_throat - Pamb), only appears when choked: the jet
        # then leaves above ambient and pushes on the throat area itself.
        # /1000 puts it in kN. CX is the overall thrust coefficient.
        self.FG = CXdes * (outlet_gas.W * self.Vthroat + self.Athroat * (self.Pthroat - Pamb)) / 1000.0

        # Summed, not assigned: a turbofan has a core and a bypass nozzle.
        system["FG"] = system.get("FG", self._tensor(0.0)) + self.FG

        self.record_station_auto(outlet_gas, station=self.stationout)

        return outlet_gas

    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Compute flow through the fixed throat and resulting thrust.

        Inverse of the design pass. Area is fixed, flow follows from it.
        Whether that flow matches what arrives from upstream is the
        engine's final equation.
        """
        self._check_design_ready()
        system = system or {}

        if "Pamb" in system:
            Pamb = system["Pamb"]
        elif "Psa" in system:
            Pamb = system["Psa"]
        else:
            raise RuntimeError(
                f"{self.name}: missing ambient pressure. Provide system['Pamb'] (preferred) "
                "or system['Psa']."
            )

        self.PrintPerformance("Inlet Condition", gas)

        P_in = gas.P.to(self._dtype)
        Pamb = Pamb.to(self._dtype)

        self._upstream_W = gas.W.to(self._dtype)

        Athroat_des = self.design.Athroat_des.to(self._dtype)
        CXdes = self.design.CXdes.to(self._dtype)
        CVdes = self.design.CVdes.to(self._dtype)
        CDdes = self.design.CDdes.to(self._dtype)

        # Fixed geometry: the throat is whatever the design point built, and
        # that is precisely what constrains the engine off design.
        self.Athroat = Athroat_des

        _, _, _, _, cd_guard, _ = _nozzle_tolerances(self._dtype)
        eps = self._tensor(cd_guard)
        CD_safe = torch.where(CDdes.abs() < eps, eps, CDdes)
        self.Athroat_geom = self.Athroat / CD_safe

        pressure_ratio = P_in / Pamb

        P_throat, T_throat, V_throat_isentropic, W_throat, _, _ = self._calculate_expansion_to_A(
            gas=gas,
            pressure_ratio=pressure_ratio,
            A=self.Athroat,
        )

        throat_gas = gas.replace(
            T=T_throat.reshape(-1, 1),
            P=P_throat.reshape(-1, 1),
            W=W_throat.reshape(-1, 1),
        )

        self.Pthroat = P_throat
        self.Tthroat = T_throat
        # CV: a real jet leaves slightly slower than isentropic.
        self.Vthroat = V_throat_isentropic * CVdes

        a_throat = throat_gas.sound_speed.to(self._dtype)
        # Sits at 1.0 whenever the nozzle is choked - a useful thing to plot,
        # since it shows where in an envelope the regime changes.
        self.Mthroat = self.Vthroat / a_throat

        throat_extras = {
            "Mach": self.Mthroat,
            "V": self.Vthroat,
            "A": self.Athroat,
            "A_geom": self.Athroat_geom,
        }
        self.record_station_auto(throat_gas, station=self.stationthroat, extras=throat_extras)

        # Convergent nozzle: the throat is the exit, no further expansion.
        outlet_gas = throat_gas.replace(P=Pamb.reshape(-1, 1))

        self.PrintPerformance("Outlet Condition", outlet_gas)

        # Momentum thrust W*V, plus pressure thrust that only appears when
        # choked and the jet leaves above ambient. /1000 gives kN.
        self.FG = CXdes * (outlet_gas.W * self.Vthroat + self.Athroat * (self.Pthroat - Pamb)) / 1000.0

        # Summed, not assigned: a turbofan has a core and a bypass nozzle.
        system["FG"] = system.get("FG", self._tensor(0.0)) + self.FG

        outlet_extras = {"FG_exhaustnozzle": self.FG}

        # W_error compares this against what arrived; the difference is what
        # the solver drives to zero.
        self._outlet_W = outlet_gas.W.to(self._dtype)

        self._set_errors()

        self.record_station_auto(outlet_gas, station=self.stationout, extras=outlet_extras)

        return outlet_gas
