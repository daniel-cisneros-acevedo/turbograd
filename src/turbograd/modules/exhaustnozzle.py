from __future__ import annotations

from typing import Optional

import torch

from .component import Component, error
from ..thermodynamics.gas import solve_T_at_P_reactorch


class ExhaustNozzle(Component):
    """Convergent exhaust nozzle with choking-aware area matching.

    Contributes a mass-flow conservation error. Computes thrust and
    exposes it via system["FG"]. Athroat_des is solved at design point.
    """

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

        dev = self._infer_device()

        # Prescribed design parameters (user-provided)
        self.design.reg_scalar("CXdes", CXdes, device=dev)
        self.design.reg_scalar("CVdes", CVdes, device=dev)
        self.design.reg_scalar("CDdes", CDdes, device=dev)

        # Derived design parameters (computed in forward_design)
        self.design.reg_scalar("Wdes", None, device=dev)
        self.design.reg_scalar("Athroat_des", None, device=dev)

    # -------------------------
    # Error declarations (auto-discovered by Engine.compile())
    # -------------------------
    @error("W_error")
    def _W_error(self) -> torch.Tensor:
        """Mass flow continuity error (normalised by Wdes)."""
        return (self._upstream_W - self._outlet_W) / self.design.Wdes

    def set_design_point(self, *, CXdes, CVdes, CDdes) -> None:
        """Set prescribed nozzle coefficients. Call forward_design() after."""
        with torch.no_grad():
            for k, v in dict(
                CXdes=CXdes,
                CVdes=CVdes,
                CDdes=CDdes,
            ).items():
                obj = getattr(self.design, k)
                obj.copy_(self._tensor(v))

    def _check_prescribed_ready(self) -> None:
        """Check that prescribed design parameters are set."""
        required = ["CXdes", "CVdes", "CDdes"]
        for k in required:
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(f"{self.name}: prescribed design parameter '{k}' not set.")

    def _check_dp_ready(self) -> None:
        """Check that all design parameters (prescribed + derived) are ready for OD."""
        self._check_prescribed_ready()
        derived = ["Wdes", "Athroat_des"]
        for k in derived:
            if torch.isnan(getattr(self.design, k)).any():
                raise RuntimeError(
                    f"{self.name}: derived design parameter '{k}' not computed. "
                    "Call forward_design() first."
                )

    # ------------------------------------------------------------------
    # Nozzle physics helpers (static — no dependence on instance state)
    # ------------------------------------------------------------------
    def _residual_A_expansion(self, gas, Ps, h0, s0, T_exit, tol=1e-6):
        """Residual f(P) = V(P) - a(P) at constant entropy for choking solver."""
        gas_local = solve_T_at_P_reactorch(
            sol=gas, P2=Ps, target=s0, mode="entropy",
            T_init=T_exit, n_iter=8, tol=tol,
        )

        h_th = gas_local.enthalpy_mass
        a_th = gas_local.sound_speed

        dh_th = h0 - h_th
        V_th = torch.where(
            dh_th >= 0.0,
            torch.sqrt(torch.clamp(2.0 * dh_th, min=0.0)),
            -torch.sqrt(torch.clamp(2.0 * (-dh_th), min=0.0)),
        )

        f = V_th - a_th
        return f, gas_local

    def _calculate_expansion_to_A(self, gas, pressure_ratio, A, max_iter=20, tol=1e-6):
        """Expand gas through area A. Returns (P_exit, T_exit, V_exit, m_dot, h0, h_exit)."""
        P0 = gas.P
        h0 = gas.enthalpy_mass
        s0 = gas.entropy_mass

        P_exit = P0 / pressure_ratio

        gas = solve_T_at_P_reactorch(
            sol=gas, P2=P_exit, target=s0, mode="entropy",
            T_init=gas.T, n_iter=8, tol=tol,
        )

        h_exit = gas.enthalpy_mass
        rho_exit = gas.density_mass
        a_exit = gas.sound_speed
        T_exit = gas.T

        dh = h0 - h_exit
        V_exit = torch.where(
            dh >= 0.0,
            torch.sqrt(torch.clamp(2.0 * dh, min=0.0)),
            -torch.sqrt(torch.clamp(2.0 * (-dh), min=0.0)),
        )
        M_exit = V_exit / a_exit

        if (M_exit < 1.0).item():
            m_dot = A * V_exit * rho_exit
            return P_exit, T_exit, V_exit, m_dot, h0, h_exit

        # Choked: solve V(P) - a(P) = 0
        P_th = P0 / 1.9

        gas_throat = gas
        f_th, gas_throat = self._residual_A_expansion(gas, P_th, h0, s0, gas.T, tol=tol)

        for _ in range(max_iter):
            if torch.abs(f_th) < tol:
                break

            dP = torch.clamp(0.01 * P_th, min=1.0)
            f_plus, _ = self._residual_A_expansion(gas, P_th + dP, h0, s0, gas_throat.T, tol=tol)
            df_dP = (f_plus - f_th) / dP

            if torch.abs(df_dP) < 1e-12:
                break

            P_new = P_th - f_th / df_dP
            P_new = torch.clamp(P_new, min=P0 * 1e-3, max=P0)
            P_th = P_new

            f_th, gas_throat = self._residual_A_expansion(gas, P_th, h0, s0, gas_throat.T, tol=tol)

        T_throat = gas_throat.T
        a_throat = gas_throat.sound_speed
        rho_throat = gas_throat.density_mass

        V_throat = a_throat
        m_dot = A * a_throat * rho_throat

        return P_th, T_throat, V_throat, m_dot, h0, gas_throat.enthalpy_mass

    def _solve_A_for_massflow(self, gas, W_target, pressure_ratio,
                              A_init=0.01, n_iter=20, tol=1e-6, debug=False):
        """Newton solve for throat area that passes a given mass flow."""
        T_in = gas.T.clone()
        P_in = gas.P.clone()
        Y_in = gas.Y.clone()

        device = T_in.device
        dtype = T_in.dtype
        W_target = W_target.reshape(())

        A = torch.tensor(A_init, dtype=dtype, device=device)

        if debug:
            print(f"\n--- solve_A_for_massflow ---")
            print(f"  W_target = {float(W_target):.4f} kg/s")
            print(f"  pressure_ratio = {float(pressure_ratio):.4f}")

        is_choked = False
        M_throat = torch.zeros((), dtype=dtype, device=device)
        V_throat = torch.zeros((), dtype=dtype, device=device)

        for k in range(n_iter):
            TPY = torch.cat([T_in.reshape(1, 1), P_in.reshape(1, 1), Y_in.reshape(1, -1)], dim=1)
            gas.set_states(TPY)

            P_throat, T_throat_k, V_throat_k, W_computed, _, _ = self._calculate_expansion_to_A(
                gas=gas, pressure_ratio=pressure_ratio, A=A, max_iter=15, tol=1e-8,
            )

            f = W_computed - W_target

            if debug:
                print(f"  Iter {k}: A = {float(A):.6f} m², W = {float(W_computed):.4f}, residual = {float(f):.2e}")

            if torch.abs(f) < tol:
                if debug:
                    print(f"  Converged at iter {k}")
                V_throat = V_throat_k
                TPY = torch.cat([T_throat_k.reshape(1, 1), P_throat.reshape(1, 1), Y_in.reshape(1, -1)], dim=1)
                gas.set_states(TPY)
                a_throat = gas.sound_speed
                M_throat = V_throat / a_throat
                is_choked = (M_throat > 0.99).item()
                break

            dA = A * 1e-4
            A_plus = A + dA

            TPY = torch.cat([T_in.reshape(1, 1), P_in.reshape(1, 1), Y_in.reshape(1, -1)], dim=1)
            gas.set_states(TPY)

            _, _, _, W_plus, _, _ = self._calculate_expansion_to_A(
                gas=gas, pressure_ratio=pressure_ratio, A=A_plus, max_iter=15, tol=1e-8,
            )

            dW_dA = (W_plus - W_computed) / dA

            if torch.abs(dW_dA) < 1e-12:
                if debug:
                    print(f"  Warning: near-zero derivative, stopping")
                break

            A = A - f / dW_dA
            A = torch.clamp(A, min=1e-6, max=10.0)

        TPY = torch.cat([T_in.reshape(1, 1), P_in.reshape(1, 1), Y_in.reshape(1, -1)], dim=1)
        gas.set_states(TPY)

        return A, M_throat, V_throat, is_choked

    # ----------------------------------------------------------------------
    # Design-point forward pass
    # ----------------------------------------------------------------------
    def forward_design(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Design-point pass. Solves Athroat_des to pass upstream mass flow."""
        system = system or {}

        self._check_prescribed_ready()

        # Ambient pressure required
        if "Pamb" in system:
            pamb = system["Pamb"]
        elif "Psa" in system:
            pamb = system["Psa"]
        else:
            raise RuntimeError(
                f"{self.name}: missing ambient pressure. Provide system['Pamb'] (preferred) "
                "or system['Psa']."
            )

        # Log inlet station
        self.log_station_auto(gas, self.stationin)
        self.PrintPerformance("Inlet Condition (DP)", gas)

        # Inlet conditions
        P_in = gas.P.to(self._dtype)
        T_in = gas.T.to(self._dtype)
        pamb = pamb.to(self._dtype)

        # Wdes from upstream (turbine outlet)
        Wdes = gas.mass_flow.to(self._dtype).reshape(())

        # Prescribed coefficients
        cxdes = self.design.CXdes.to(self._dtype)
        cvdes = self.design.CVdes.to(self._dtype)
        cddes = self.design.CDdes.to(self._dtype)

        # Store Wdes
        with torch.no_grad():
            self.design.Wdes.copy_(Wdes)

        # ---------------------------------------------------------
        # Compute nozzle pressure ratio and solve for throat area
        # ---------------------------------------------------------
        pressure_ratio = P_in / pamb

        # Solve for Athroat_des that passes Wdes
        # This handles both subsonic and choked cases
        Athroat_des, _, _, is_choked = self._solve_A_for_massflow(
            gas=gas,
            W_target=Wdes,
            pressure_ratio=pressure_ratio,
            A_init=0.01,
            n_iter=20,
            tol=1e-6,
            debug=self.debug,
        )

        # Store derived throat area
        with torch.no_grad():
            self.design.Athroat_des.copy_(Athroat_des.reshape(()))

        # ---------------------------------------------------------
        # Now run the full nozzle calculation at design point
        # ---------------------------------------------------------
        # Reset gas to inlet state and run through nozzle physics
        Y_in = gas.Y.clone()
        TPY = torch.cat([T_in.reshape(1, 1), P_in.reshape(1, 1), Y_in], dim=1)
        gas.set_states(TPY)
        gas.mass_flow = Wdes.reshape(1, 1)

        # Use the validated solver with the computed throat area
        self.Athroat = Athroat_des

        # Geometry (guard CDdes -> 0)
        eps = self._tensor(1e-12)
        cd_safe = torch.where(cddes.abs() < eps, eps, cddes)
        self.Athroat_geom = self.Athroat / cd_safe

        # Main physics: validated solver
        p_throat, t_throat, v_throat_iso, massflow_out, _, _ = self._calculate_expansion_to_A(
            gas=gas,
            pressure_ratio=pressure_ratio,
            A=self.Athroat,
        )

        # Set gas state to throat state
        y_throat = gas.Y
        t_throat_ = t_throat.reshape(1, 1)
        p_throat_ = p_throat.reshape(1, 1)
        tpy_throat = torch.cat([t_throat_, p_throat_, y_throat], dim=1).requires_grad_(True)
        gas.set_states(tpy_throat)
        gas.mass_flow = massflow_out.reshape(1, 1)

        # Store throat properties
        self.Pthroat = p_throat
        self.Tthroat = t_throat
        self.Vthroat = v_throat_iso * cvdes  # Apply CVdes

        # Mach number
        a_throat = gas.sound_speed.to(self._dtype)
        self.Mthroat = self.Vthroat / a_throat

        # Log throat station
        self.log_station_auto(
            gas,
            self.stationthroat,
            extras={
                "Mach": self.Mthroat,
                "V": self.Vthroat,
                "A": self.Athroat,
                "A_geom": self.Athroat_geom,
                "is_choked": is_choked,
            },
        )

        # Record for live probes
        self.record_station_auto(gas, station=self.stationthroat)

        # Update outlet gas state (assume no further expansion after throat)
        p_gasout = pamb.reshape(1, 1)
        t_gasout = t_throat_
        y_gasout = y_throat
        tpy_out = torch.cat([t_gasout, p_gasout, y_gasout], dim=1).requires_grad_(True)
        gas.set_states(tpy_out)
        gas.mass_flow = massflow_out.reshape(1, 1)

        self.PrintPerformance("Outlet Condition (DP)", gas)

        # Gross thrust:
        # FG = CXdes * ( W * V_exit + A * (P_exit - Pamb) ) / 1000
        self.FG = cxdes * (gas.mass_flow * self.Vthroat + self.Athroat * (self.Pthroat - pamb)) / 1000.0

        # Expose thrust to system
        system["FG"] = self.FG

        # Log outlet station
        self.log_station_auto(
            gas,
            self.stationout,
            extras={"FG_exhaustnozzle": self.FG},
        )

        # Record for live probes
        self.record_station_auto(gas, station=self.stationout)

        return gas

    # ----------------------------------------------------------------------
    # Off-design forward pass
    # ----------------------------------------------------------------------
    def forward(self, gas, system: Optional[dict[str, torch.Tensor]] = None):
        """Off-design pass."""
        self._check_dp_ready()
        system = system or {}

        # Ambient pressure required
        if "Pamb" in system:
            pamb = system["Pamb"]
        elif "Psa" in system:
            pamb = system["Psa"]
        else:
            raise RuntimeError(
                f"{self.name}: missing ambient pressure. Provide system['Pamb'] (preferred) "
                "or system['Psa']."
            )

        # -------- Inlet performance printout --------
        self.PrintPerformance("Inlet Condition", gas)

        p_in = gas.P.to(self._dtype)
        pamb = pamb.to(self._dtype)

        # Store upstream mass flow for error computation
        self._upstream_W = gas.mass_flow.to(self._dtype)

        # Design refs
        athroat_des = self.design.Athroat_des.to(self._dtype)
        cxdes = self.design.CXdes.to(self._dtype)
        cvdes = self.design.CVdes.to(self._dtype)
        cddes = self.design.CDdes.to(self._dtype)

        # Off-design nozzle uses design throat area
        self.Athroat = athroat_des

        # Geometry (guard CDdes -> 0)
        eps = self._tensor(1e-12)
        cd_safe = torch.where(cddes.abs() < eps, eps, cddes)
        self.Athroat_geom = self.Athroat / cd_safe

        # Nozzle pressure ratio PR = Pin/Pamb
        pr = p_in / pamb

        # Main physics: validated solver
        p_throat, t_throat, v_throat_iso, massflow_out, _, _ = self._calculate_expansion_to_A(
            gas=gas,
            pressure_ratio=pr,
            A=self.Athroat,
        )

        # Set the state of 'gas' to the throat state
        y_throat = gas.Y
        t_throat_ = t_throat.reshape(1, 1)
        p_throat_ = p_throat.reshape(1, 1)
        tpy_throat = torch.cat([t_throat_, p_throat_, y_throat], dim=1).requires_grad_(True)
        gas.set_states(tpy_throat)
        gas.mass_flow = massflow_out.reshape(1, 1)

        # Store throat properties
        self.Pthroat = p_throat
        self.Tthroat = t_throat
        self.Vthroat = v_throat_iso * cvdes  # apply CVdes

        # Mach number
        a_throat = gas.sound_speed.to(self._dtype)
        self.Mthroat = self.Vthroat / a_throat

        # Log throat station
        self.log_station_auto(
            gas,
            self.stationthroat,
            extras={
                "Mach": self.Mthroat,
                "V": self.Vthroat,
                "A": self.Athroat,
                "A_geom": self.Athroat_geom,
            },
        )

        # Live (differentiable) recording
        self.record_station_auto(gas, station=self.stationthroat) 

        # -------- Update outlet gas state --------
        # Assume no further expansion after throat
        p_gasout = pamb.reshape(1, 1)
        t_gasout = t_throat_
        y_gasout = y_throat
        tpy_out = torch.cat([t_gasout, p_gasout, y_gasout], dim=1).requires_grad_(True)
        gas.set_states(tpy_out)
        gas.mass_flow = massflow_out.reshape(1, 1)

        # -------- Outlet printout --------
        self.PrintPerformance("Outlet Condition", gas)

        # Gross thrust:
        # FG = CXdes * ( W * V_exit + A * (P_exit - Pamb) ) / 1000
        self.FG = cxdes * (gas.mass_flow * self.Vthroat + self.Athroat * (self.Pthroat - pamb)) / 1000.0

        # Expose thrust to system for targets/diagnostics
        system["FG"] = self.FG

        # Log out station
        self.log_station_auto(
            gas,
            self.stationout,
            extras={"FG_exhaustnozzle": self.FG},
        )

        # Store outlet mass flow for error computation
        self._outlet_W = gas.mass_flow.to(self._dtype)

        # Compute errors via decorated methods
        self._set_errors()

        # Live (differentiable) recording
        self.record_station_auto(gas, station=self.stationout)

        return gas
