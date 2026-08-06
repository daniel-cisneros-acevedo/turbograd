from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..engine import Engine

from .component import Component, error


class FuelControl(Component):
    """Makes fuel flow an unknown so the engine can be commanded by shaft speed instead of fuel flow.

    In N1 mode (`N1` in the operating point), the constraint equation is
    measured shaft speed equals target. The solver finds the fuel flow
    that achieves it. In Wf mode, the constraint is fuel flow equals the
    requested value - physically a no-op, but it keeps the system square
    so either mode can run without rebuilding the engine.

    This component is not on the gas path. It neither receives nor produces gas, and
    couples to the engine only by writing `system["Wf"]`, so it must run
    before the combustor.

    Parameters
    ----------
    name : str
        Component name (used as key in ``engine.components``).
    shaft_nr : int
        Which shaft's speed to control in N1 mode.
    Wfdes : float, optional
        Design-point fuel flow [kg/s].  Can also be set via
        ``load_design_point()`` with a ``"fuel_control"`` section.
    """

    # `_mode` is a plain str holding no graph, and is rewritten on every pass
    # before it is read, so it does not need clearing.
    _FORWARD_SCRATCH_ATTRS = ("_N1_target", "_Wf_target_norm")

    def __init__(
        self,
        name: str = "fuel_control",
        shaft_nr: int = 1,
        Wfdes: Optional[float] = None,
    ) -> None:
        super().__init__(name, stationin=0, stationout=0)

        self.shaft_nr = int(shaft_nr)
        self._shaft = None

        # Fuel flow as a multiple of design, made an unknown so the solver
        # can search over it.
        self.reg_state("Wf", init=1.0)

        device = self._infer_device()
        self.design.reg_scalar("Wfdes", Wfdes, device=device)

        self._mode: str = "Wf"
        self._N1_target: Optional[torch.Tensor] = None
        self._Wf_target_norm: Optional[torch.Tensor] = None

    def _attach_to_shaft(self, shaft) -> None:
        self._shaft = shaft
        shaft.add_component(self.name)

    @property
    def shaft(self):
        return self._shaft

    def gas_ports(self) -> tuple[list[int], list[int]]:
        """Not on the gas path. Couples to the engine via `system["Wf"]`."""
        return [], []

    def system_provides(self) -> list[str]:
        return ["Wf"]

    def forward_design(self, gas=None, system: Optional[dict] = None):
        """Publish the design fuel flow. Returns `gas` untouched - nothing flows here."""
        system = system or {}
        Wfdes = self.design.Wfdes.to(self._dtype)
        system["Wf"] = Wfdes.reshape(-1, 1)
        return gas

    def forward(self, gas=None, system: Optional[dict] = None):
        """Publish the fuel flow from the solver's current iterate.

        Regardless of active mode, the combustor downstream only reads
        `system["Wf"]`.
        """
        system = system or {}
        Wfdes = self.design.Wfdes.to(self._dtype)

        # Mode is chosen per pass from what the operating point supplies, so
        # one engine can be swept on speed and then on fuel without rebuilding.
        if "N1_target" in system:
            self._mode = "N1"
            self._N1_target = system["N1_target"].to(self._dtype)
        elif "Wf" in system:
            self._mode = "Wf"
            self._Wf_target_norm = system["Wf"].to(self._dtype) / Wfdes
        else:
            raise RuntimeError(
                f"{self.name}: need either 'Wf' or 'N1' in operating point"
            )

        # Overwrite whatever the operating point put here with the state's
        # value. In Wf mode the error below drives the two together anyway.
        system["Wf"] = (self.states.Wf.to(self._dtype) * Wfdes).reshape(-1, 1)

        self._set_errors()
        return gas

    @error("control_error")
    def _control_error(self) -> torch.Tensor:
        """Whichever target the operating point set, as a normalised miss."""
        if self._mode == "N1":
            # Divided by design speed so an rpm error lands in the same
            # magnitude range as the flow and power errors sharing the solver's
            # single tolerance.
            Ndes = self.shaft.Ndes_ref.to(self._dtype)
            return (
                self._N1_target.reshape(-1) - self.shaft.N_physical.reshape(-1)
            ) / Ndes
        else:
            # Already normalised: both sides are multiples of Wfdes.
            return (
                self.states.Wf.to(self._dtype) - self._Wf_target_norm
            ).reshape(-1)
