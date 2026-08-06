"""A two-shaft turbofan, built and sized, that you can run deteriorated."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, Optional, TYPE_CHECKING

import torch

from ..engine import Engine
from ..core.operating_point import normalize_to_batch
from ..helpers.adaptive_map import AdaptiveMap
from ..helpers.component_map import ComponentMap
from ..modules.ambient import Ambient
from ..modules.combustor import Combustor
from ..modules.compressor import Compressor
from ..modules.duct import Duct
from ..modules.exhaustnozzle import ExhaustNozzle
from ..modules.fan import Fan
from ..modules.fuel_control import FuelControl
from ..modules.inlet import Inlet
from ..modules.turbine import Turbine

if TYPE_CHECKING:
    import pandas as pd

DATA = Path(__file__).resolve().parent / "data"

#: Turbomachines that can deteriorate, and the map type each one reads.
ROLES = {
    "fan_core": "compressor",
    "fan_duct": "compressor",
    "hpc": "compressor",
    "hpt": "turbine",
    "lpt": "turbine",
}

#: Bundled maps, used when the caller supplies none.
DEFAULT_MAPS = {role: DATA / "maps" / f"{role}.json" for role in ROLES}
DEFAULT_DESIGN_POINT = DATA / "turbofan_design_point.json"

#: Health knobs: user-facing name -> `AdaptiveMap.override` keyword.
KNOBS = {"Wc": "wc", "eta": "eta"}

#: What `run()` reports -> what `to_dataframe(flat_columns=True)` calls it.
#: rpm, kg/s, K, Pa, kN, g/(kN*s).
OBSERVABLES = {
    "N1": "system.N1", "N2": "system.N2", "W2": "W2",
    "T25": "T25", "P25": "P25",
    "T3": "T3", "P3": "P3", "T4": "T4",
    "T45": "T45", "P45": "P45", "T5": "T5", "P5": "P5",
    "BPR": "BPR25",
    "FG": "system.FG", "FN": "system.FN", "TSFC": "system.TSFC",
    # Solved, not echoed: under N1 control the fuel flow is an output. Under
    # Wf control it equals the input, so reporting it costs nothing.
    "Wf": "system.Wf",
}


class Turbofan:
    """Fan (core+duct, shaft 1) -> HPC -> Combustor -> HPT -> LPT -> two nozzles.

        turbofan = Turbofan()
        turbofan({"altitude": [0, 3000, 6000], "Mach": [0.0, 0.3, 0.6], "Wf": 1.1},
                 health={"hpc": {"eta": 0.97, "Wc": 0.98}})

    Ambient + control in, health in, one DataFrame row per operating point out.
    Health values are multipliers on the healthy engine: 1.0 is new, 0.97 is a
    3 % loss. One health state applies to the whole batch.

    Throttle it on fuel flow (`Wf`) or on LP shaft speed (`N1`) - a
    `FuelControl` makes fuel flow an unknown, so either can be the input.

    With the bundled maps this is the engine from
    `tests/system/conftest.py::turbofan_n1control_engine`, validated against
    GSPy to 0.15 %. Every map is wrapped in `AdaptiveMap` to carry health, and
    the engine is sized before any health is applied - `SFmap_*` would
    otherwise absorb the scaling and cancel it out exactly.

    The maps are tabulated, not extrapolated. This engine stays inside them up
    to roughly 6000 m with Wf between 0.9 and 1.2. Outside that TurboGrad warns
    by name. Design point is Wf 1.109 kg/s at N1 4880 rpm.

    Building one costs a few seconds (mechanism parse plus the design point),
    so build it once and reuse it. Solving is dominated by a fixed per-call
    cost, so pass the whole batch at once. One call with 512 points is ~200x
    the throughput of 512 calls with one point.
    """

    def __init__(
        self,
        maps: Optional[Mapping[str, str | Path]] = None,
        design_point: Optional[str | Path] = None,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        """maps: {role: path to a component map}, `.json` or GSPy `.map`.
        Roles left out use the bundled map. A map and the design point that
        sizes it belong together, so supplying maps requires a design_point
        too - the bundled one describes the bundled maps and nothing else."""
        for role in maps or {}:
            if role not in ROLES:
                raise KeyError(f"unknown component '{role}'; expected {list(ROLES)}")
        if maps and design_point is None:
            raise ValueError(
                "custom maps need their own design_point: the bundled one sizes "
                "the bundled maps, and pairing it with a different machine gives "
                "a silently mis-sized engine rather than an error"
            )

        paths = {**DEFAULT_MAPS, **(maps or {})}
        self.maps = {
            role: AdaptiveMap(ComponentMap(paths[role], map_type=map_type), dtype=dtype)
            for role, map_type in ROLES.items()
        }

        engine = Engine(device=torch.device(device), dtype=dtype)
        # Makes Wf an unknown, so the engine can be commanded on fuel flow or
        # on N1. Off the gas path; must run before the combustor reads Wf.
        engine.add(FuelControl(name="fuel_control", shaft_nr=1))
        engine.add(Ambient(name="ambient", station=0))
        engine.add(Inlet(name="inlet", stationin=0, stationout=2))
        engine.add(Fan(name="fan_lpc", stationin=2, stationout_core=25, stationout_duct=21,
                       core_map=self.maps["fan_core"], duct_map=self.maps["fan_duct"],
                       shaft_nr=1))
        engine.add(Compressor(name="hpc", stationin=25, stationout=3,
                              turbomap=self.maps["hpc"], shaft_nr=2))
        engine.add(Combustor(name="combustor", stationin=3, stationout=4))
        engine.add(Turbine(name="hpt", stationin=4, stationout=45,
                           turbine_map=self.maps["hpt"], shaft_nr=2))
        engine.add(Turbine(name="lpt", stationin=45, stationout=5,
                           turbine_map=self.maps["lpt"], shaft_nr=1))
        engine.add(Duct(name="duct_hot", stationin=5, stationout=7))
        engine.add(ExhaustNozzle(name="nozzle_hot", stationin=7, stationthroat=8, stationout=9))
        engine.add(Duct(name="duct_cold", stationin=21, stationout=23))
        engine.add(ExhaustNozzle(name="nozzle_cold", stationin=23, stationthroat=18, stationout=19))

        engine.load_design_point(str(design_point or DEFAULT_DESIGN_POINT))
        engine.compile()
        engine.run_design_point({"Tsa": 288.15, "Psa": 101325, "Mach": 0.0})

        #: The underlying `Engine`, for anything this wrapper does not cover -
        #: gradients, probe selection, training.
        self.engine = engine
        # Solve from the design point every time, so a result depends only on
        # its own arguments and not on whatever the previous call left behind.
        self._s0 = engine._s0_from_current_state_buffers().clone()

    def run(
        self,
        operating_point: Mapping[str, Any],
        health: Optional[Mapping[str, Mapping[str, float]]] = None,
        **solver_kwargs: Any,
    ) -> "pd.DataFrame":
        """Simulate and return one row per operating point.

        operating_point : `altitude` [m] (or `Tsa`/`Psa`), `Mach`, and one
                          throttle handle - `Wf` [kg/s] or `N1` [rpm], not
                          both. Scalars broadcast against lists.
        health          : {role: {knob: multiplier}}, e.g.
                          {"hpc": {"eta": 0.97}}. Roles are fan_core, fan_duct,
                          hpc, hpt, lpt. Knobs are Wc and eta. Anything left
                          out stays at 1.0.

        A point that fails to solve comes back with NaN observables and
        converged = False.
        """
        import pandas as pd

        health = self._check(health)

        with ExitStack() as stack:
            for role, knobs in health.items():
                stack.enter_context(self.maps[role].override(
                    **{KNOBS[knob]: value for knob, value in knobs.items()}
                ))
            result = self.engine(dict(operating_point), s0=self._s0,
                                 capture_full=True, **solver_kwargs)

        frame = result.to_dataframe(flat_columns=True)
        out = pd.DataFrame({
            name: [float(v) for v in value]
            for name, value in normalize_to_batch(dict(operating_point)).items()
            # Wf and N1 are both a throttle handle and an observable; keep the
            # solved copy, so a Wf-mode and an N1-mode frame have one shape.
            if name not in OBSERVABLES
        })
        for role in ROLES:
            for knob in KNOBS:
                value = health.get(role, {}).get(knob, 1.0)
                out[f"health.{role}.{knob}"] = float(
                    value.detach() if torch.is_tensor(value) else value
                )
        for name, column in OBSERVABLES.items():
            out[name] = frame[column].to_numpy()
        out["converged"] = result.converged.cpu().numpy()
        return out

    #: `turbofan(operating_point, health)` reads better in a loop than
    #: `turbofan.run(...)`, and both are the same call.
    __call__ = run

    @staticmethod
    def _check(health):
        """Reject typos here - unknown keys would otherwise silently do nothing."""
        for role, knobs in (health or {}).items():
            if role not in ROLES:
                raise KeyError(f"unknown component '{role}'; expected {list(ROLES)}")
            for knob in knobs:
                if knob not in KNOBS:
                    raise KeyError(
                        f"unknown knob '{knob}' for '{role}'; expected {list(KNOBS)}"
                    )
        return dict(health or {})
