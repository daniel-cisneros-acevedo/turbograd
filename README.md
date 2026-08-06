# TurboGrad

TurboGrad is a differentiable aeroengine performance model built on PyTorch.
It solves the same steady-state conservation equations a conventional gas turbine performance code does, but the whole solve is a PyTorch graph: you can take gradients of any output with respect to any input, map parameter, or health scalar, and you can run thousands of operating points in a single batched call.

It is a research tool, developed for physics-informed machine learning applied to aeroengine condition monitoring.
Steady-state performance is validated against [GSPy](https://github.com/wvisser1958/GSPy) to within 0.15 % across the operating envelope.

## Installation

TurboGrad is not on PyPI.
Install from a clone with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/daniel-cisneros-acevedo/turbograd.git
cd turbograd
uv sync
```

**Python:** `requires-python` is `>=3.10,<3.14` (3.10 through 3.13).
CI runs the full test suite on all four versions on every push to `main`.

To depend on it from another project, point uv at your clone:

```toml
# pyproject.toml
dependencies = ["turbograd"]

[tool.uv.sources]
turbograd = { path = "../turbograd", editable = true }
```

## Quick start

The fastest way in is a preset: a reference engine that is already built, sized, and pinned by the test suite.

```python
from turbograd.presets import Turbofan

turbofan = Turbofan()

turbofan({"altitude": [0, 3000, 6000], "Mach": [0.0, 0.3, 0.6], "Wf": 1.1})
```

```
 altitude  Mach  Wf      N1       N2     T3     T45     FN  TSFC  converged
      0.0   0.0 1.1 4464.69 13980.09 793.67 1151.21 109.17 10.08       True
   3000.0   0.3 1.1 4861.38 14341.02 820.83 1247.73  80.67 13.64       True
   6000.0   0.6 1.1 5117.35 14591.18 852.98 1348.61  64.33 17.10       True
```

You get a `pandas.DataFrame` back, one row per operating point.
Scalars broadcast against lists, so the `Wf` above applies to all three points.
Ambient conditions come from the ISA 1976 model when you pass `altitude`; pass `Tsa` and `Psa` directly instead if you have them.

Throttle on shaft speed instead of fuel flow by passing `N1` in place of `Wf`.
The frame has the same columns either way, with `Wf` becoming a solved output rather than an input.

```python
turbofan({"altitude": 3000, "Mach": 0.3, "N1": 4800})
```

Full worked example: `examples/turbofan_preset.py`.

### Deterioration

Health is an argument, not engine state.
It applies for one call and does not persist.

```python
turbofan({"altitude": 3000, "Mach": 0.3, "Wf": 1.1},
         health={"hpc": {"eta": 0.97, "Wc": 0.98}})
```

Each entry is a multiplier on a component map output.
Roles are `fan_core`, `fan_duct`, `hpc`, `hpt`, `lpt`; knobs are `eta` (isentropic efficiency) and `Wc` (corrected mass flow capacity).
Anything you leave out stays at 1.0.
The returned frame carries a `health.<role>.<knob>` column for every combination, so a batch of results stays self-describing.

Health is applied *after* the design point has sized the engine.
This matters: the design point anchors each map by `SFmap_Wc = Wcdes / wcmap(design_coord)`, so a scaling present while it runs would cancel exactly and leave you with a healthy engine that merely has different map numbers.

## Batching is where the speed is

The per-call cost is fixed and substantial, and the marginal cost of a point is small.
Measured on the bundled turbofan, CPU, float64, `tol=1e-6`:

| points per call | throughput | per point |
| --- | --- | --- |
| 1 | 18 pts/s | 55 ms |
| 512 | 1 752 pts/s | 0.57 ms |
| 2 048 | 4 050 pts/s | 0.25 ms |
| 32 768 | 9 614 pts/s | 0.10 ms |

One call with 2 048 points is roughly 225x the throughput of 2 048 calls with one point each.
If you are sampling an operating envelope, running an MCMC chain, or sweeping health parameters, batch the points and pass them as lists.
Calling in a Python loop leaves almost all of the performance on the table.

There is no forward-only fast path to reach for: the Newton solve already runs under `torch.no_grad()`, so wrapping a call in `no_grad` changes nothing measurable.

## Gradients

The solver is a black box to autograd by design, but the converged state is corrected by the implicit function theorem before probes are read, so gradients through a solve are exact rather than merely available.

```python
import torch
from turbograd.presets import Turbofan

turbofan = Turbofan()
eta = torch.tensor(0.97, dtype=torch.float64, requires_grad=True)

with turbofan.maps["hpc"].override(eta=eta):
    result = turbofan.engine({"altitude": 3000, "Mach": 0.3, "Wf": 1.1},
                             probe_keys=("TSFC",))

grad, = torch.autograd.grad(result.probes["TSFC"].sum(), eta)
# dTSFC/d(hpc eta) = -3.118
```

Note the two-level access: `turbofan(...)` returns a DataFrame of plain floats, which is the right thing for reporting and the wrong thing for backpropagation.
`turbofan.engine` is the underlying `Engine`, and `probe_keys` gives you tensors that are still attached to the graph.

Gradient correctness is checked against finite differences of the full solve in the development test suite.

## Building your own engine

Presets are validated reference engines, not a configuration system.
A different topology is a build of your own:

```python
import turbograd as tg
from turbograd.modules import (
    Ambient, Inlet, Compressor, Combustor, Turbine, ExhaustNozzle,
)
from turbograd.helpers.component_map import ComponentMap

engine = tg.Engine()   # the jetsurf mechanism ships with the package

engine.add(Ambient(name="ambient", station=0))
engine.add(Inlet(name="inlet", stationin=0, stationout=2))
engine.add(Compressor(name="compressor", stationin=2, stationout=3,
                      turbomap=ComponentMap("compmap.map"), shaft_nr=1))
engine.add(Combustor(name="combustor", stationin=3, stationout=4))
engine.add(Turbine(name="turbine", stationin=4, stationout=5,
                   turbine_map=ComponentMap("turbimap.map", map_type="turbine"),
                   shaft_nr=1))
engine.add(ExhaustNozzle(name="nozzle", stationin=5, stationthroat=8, stationout=9))

engine.load_design_point("design_point.json")
engine.compile()
engine.run_design_point({"Tsa": 288.15, "Psa": 101325, "Mach": 0.0})

result = engine({"Tsa": 280.0, "Psa": 95000, "Mach": 0.3, "Wf": 0.45})
```

The registry key is `component.name`, and it must match the keys in your design-point JSON.
`compile()` builds a flow graph from each component's inlet and outlet stations and validates it, so duplicate producers, unfed inlets, cycles, and bad execution order raise there rather than surfacing later as solver non-convergence.
`engine.topology_summary()` prints the compiled graph.

Component maps load from either the legacy GSPy `.map` format or JSON; the suffix decides.
A map can equally be a `torch.nn.Module`, which is how neural network maps enter the model.

Read results off the engine by station: `engine.T3`, `engine.P5`, `engine.W2`, or `engine.get_station(3)` for all of them.
For differentiable output pass `probe_keys=(...)` to the call; for a full DataFrame pass `capture_full=True` and use `result.to_dataframe()`.

The engine is dtype- and device-agnostic: `tg.Engine(dtype=torch.float32)` works, as does `engine.to("mps")`.
Apple GPU is supported as a capability rather than a speedup, and CPU is substantially faster for this workload, since the system per point is small and the solver synchronises every Newton iteration.

## Components

Components live in `turbograd.modules`.
Each is a differentiable `torch.nn.Module` that transforms the gas-path state and optionally contributes conservation equations to the system.

| Component | Description |
| --- | --- |
| [**Ambient**](src/turbograd/modules/ambient.py) | Boundary node; stagnation properties from static ambient conditions |
| [**Inlet**](src/turbograd/modules/inlet.py) | Corrected to actual mass flow at a fixed pressure ratio |
| [**Compressor**](src/turbograd/modules/compressor.py) | Axial compressor with an interpolated or neural network map |
| [**Fan**](src/turbograd/modules/fan.py) | Splitting fan feeding a core and a bypass duct |
| [**Duct**](src/turbograd/modules/duct.py) | Pressure-loss duct |
| [**Combustor**](src/turbograd/modules/combustor.py) | Lower-heating-value energy balance |
| [**Turbine**](src/turbograd/modules/turbine.py) | Map-based expansion with an inner pressure-ratio solve |
| [**ExhaustNozzle**](src/turbograd/modules/exhaustnozzle.py) | Convergent nozzle with choking-aware area matching |
| [**Shaft**](src/turbograd/modules/shaft.py) | Mechanical shaft; couples turbomachines through a shared speed state and a power balance |
| [**FuelControl**](src/turbograd/modules/fuel_control.py) | Off-gas-path controller that solves for the fuel flow holding a demanded shaft speed |

`Component` and `Turbomachinery` are the base classes, providing state and error-equation registration and map evaluation.

## How it works

The engine is a square nonlinear system `r(s, u; θ) = 0`, where `s` holds the shaft speeds and map beta coordinates, `u` is the operating point, and `θ` is anything trainable.
A call binds `s` into the components, runs the gas path in compiled order, stacks the residuals, and hands them to a batched Newton solver with per-sample line search.
Outputs are then read from the converged state as `ŷ = g(s*, u; θ)`.

Two consequences worth knowing.
Samples converge independently, so one bad point in a batch of ten thousand comes back with `converged = False` and NaN observables instead of failing the call.
And because the solve itself carries no gradient, differentiability rests entirely on the implicit correction applied to `s*` before probes are read.

## Acknowledgements

TurboGrad is based on the Python Gas turbine Simulation Program (GSPy) by Dr. Wilfried Visser and Oscar Kogenhop, licensed under the Apache License 2.0.

## Authors

Daniel Cisneros Acevedo
Faculty of Aerospace Engineering
Operations & Environment
Delft University of Technology
Netherlands

## License

MIT. See [LICENSE](LICENSE).
