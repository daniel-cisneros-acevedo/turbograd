# TurboGrad

TurboGrad is a differentiable aeroengine performance model built with PyTorch. The model can be automatically differentiated through PyTorch’s autograd, which supports physics-informed ML research for aeroengine condition monitoring.

## Installation

TurboGrad is not on PyPI—install from source with **uv**.

**From a local clone** (editable install):

```bash
git clone <repo-url>
cd turbograd   # or your clone directory name
uv sync
```

**Python:** `requires-python` is `>=3.10,<3.11` (3.10.x only). Newer Python versions are untested and may not resolve with the pinned stack.

**In another project** that depends on TurboGrad, point uv at the local path:

```toml
# pyproject.toml
dependencies = ["turbograd", ...]

[tool.uv.sources]
turbograd = { path = "../turbograd", editable = true }   # path to clone
```

Then `uv sync` in that project.

## Quick Start

Components are registered with `engine.add(component)`; the registry key is
`component.name` (must match design-point JSON keys).

```python
import torch
import turbograd as tg
from turbograd.modules import (
    Ambient, Inlet, Compressor,
    Combustor, Turbine, ExhaustNozzle,
)

compressor_map = torch.jit.load("compressor_map_nn.pt")
turbine_map = torch.jit.load("turbine_map_nn.pt")

engine = tg.Engine(mech_yaml="jetsurf.yaml")

engine.add(Ambient(name="ambient", station=0))
engine.add(Inlet(name="inlet", stationin=0, stationout=2))
engine.add(Compressor(name="compressor", stationin=2, stationout=3,
                      turbomap=compressor_map, shaft_nr=1))
engine.add(Combustor(name="combustor", stationin=3, stationout=4))
engine.add(Turbine(name="turbine", stationin=4, stationout=5,
                   turbine_map=turbine_map, shaft_nr=1))
engine.add(ExhaustNozzle(name="nozzle", stationin=5, stationthroat=8, stationout=9))

engine.load_design_point("design_point.json")
engine.compile()
engine.run_design_point({"Tsa": 288.15, "Psa": 101325, "Mach": 0.0})

result = engine({"Tsa": 280.0, "Psa": 95000, "Mach": 0.3, "Wf": 0.45})
```

See `examples/tutorial.ipynb` for a full walkthrough.

## Components

Aeroengine components live in `turbograd.modules`. Each component is a differentiable `torch.nn.Module` that transforms the gas-path state and (optionally) contributes conservation equations to the system.


| Component | Description |
| ---- | --- |
| [**Ambient**](src/turbograd/modules/ambient.py) | Boundary-condition node; computes stagnation properties from static ambient conditions (Tsa, Psa, Mach) |
| [**Inlet**](src/turbograd/modules/inlet.py) | Inlet model; converts corrected mass flow to actual mass flow with a fixed pressure ratio |
| [**Compressor**](src/turbograd/modules/compressor.py) | Axial compressor with neural-network or interpolated performance map |
| [**Combustor**](src/turbograd/modules/combustor.py) | Combustor model based on a lower-heating-value energy balance |
| [**Turbine**](src/turbograd/modules/turbine.py) | Turbine expansion model with map-based off-design performance |
| [**ExhaustNozzle**](src/turbograd/modules/exhaustnozzle.py) | Convergent exhaust nozzle with choking-aware area matching |
| [**Shaft**](src/turbograd/modules/shaft.py) | Mechanical shaft linking compressor and turbine via shared speed state |

Base classes `Component` and `Turbomachinery` provide the registration of conservation error equations/states and map-evaluation used by the components above.

## Acknowledgements

TurboGrad is based on the python Gas turbine Simulation Program (GSPy) by Dr. Wilfried Visser and Oscar Kogenhop, licensed under the Apache License 2.0.

## Authors

Daniel Cisneros Acevedo   
Faculty of Aerospace Engineering   
Operations & Environment   
Delft University of Technology   
Netherlands
