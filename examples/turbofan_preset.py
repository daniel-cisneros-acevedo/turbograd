"""The bundled turbofan preset, healthy and deteriorated.

Run it: uv run python examples/turbofan_preset.py
"""

from __future__ import annotations

import pandas as pd

from turbograd.presets import Turbofan

# Three flight conditions, throttled on fuel flow.
INPUT_WF = {
    "altitude": [0.0, 3000.0, 6000.0],
    "Mach": [0.0, 0.3, 0.6],
    "Wf": 1.1,
}

# The same three, throttled on LP shaft speed instead.
INPUT_N1 = {
    "altitude": [0.0, 3000.0, 6000.0],
    "Mach": [0.0, 0.3, 0.6],
    "N1": [4400.0, 4800.0, 5100.0],
}

OUTPUTS = ["N1", "N2", "T3", "P3", "T45", "FN", "TSFC"]

DEGRADED_HPC = {"hpc": {"eta": 0.97, "Wc": 0.98}}

# A whole engine off by about a percent. Compressors lose flow capacity as
# they lose efficiency; turbines gain it, since what wears open is the nozzle
# throat area.
DEGRADED_ENGINE = {
    "fan_core": {"eta": 0.990, "Wc": 0.995},
    "fan_duct": {"eta": 0.990, "Wc": 0.995},
    "hpc":      {"eta": 0.985, "Wc": 0.990},
    "hpt":      {"eta": 0.985, "Wc": 1.010},
    "lpt":      {"eta": 0.990, "Wc": 1.005},
}


def main() -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 40)

    turbofan = Turbofan()

    # Or pass your own maps and design point.
    # turbofan = Turbofan(maps={"hpc": "my_hpc.map"}, design_point="my_design.json")

    print("A healthy engine\n")
    healthy = turbofan(INPUT_WF)
    print(healthy[["altitude", "Mach", "Wf", *OUTPUTS, "converged"]].round(2))

    print("\n\nThe same flight with a degraded HPC: 3 % efficiency, 2 % flow capacity\n")
    degraded = turbofan(INPUT_WF, health=DEGRADED_HPC)
    print(degraded[["altitude", "health.hpc.eta", "health.hpc.Wc", *OUTPUTS]].round(2))

    print("\n\nThrottled on N1 instead of Wf: the fuel flow becomes the answer\n")
    healthy_n1 = turbofan(INPUT_N1)
    print(healthy_n1[["altitude", "Mach", "N1", "Wf", "T3", "T45", "FN", "converged"]].round(2))

    print("\nand the same shaft speeds degraded: to hold N1, it burns more\n")
    degraded_n1 = turbofan(INPUT_N1, health=DEGRADED_HPC)
    print(pd.DataFrame({
        "altitude": healthy_n1["altitude"],
        "N1": healthy_n1["N1"],
        "Wf healthy": healthy_n1["Wf"],
        "Wf degraded": degraded_n1["Wf"],
        "dWf %": (degraded_n1["Wf"] - healthy_n1["Wf"]) / healthy_n1["Wf"] * 100,
        "dT45 K": degraded_n1["T45"] - healthy_n1["T45"],
    }).round(3))

    print("\n\nEvery component degraded at once, roughly a percent each\n")
    degraded_all = turbofan(INPUT_N1, health=DEGRADED_ENGINE)
    health_columns = [c for c in degraded_all.columns if c.startswith("health.")]
    print(degraded_all[health_columns].iloc[0].to_string())

    print("\nchange vs healthy at the same N1, in %\n")
    held = ["Wf", "N2", "T3", "P3", "T45", "FN", "TSFC"]
    print(((degraded_all[held] - healthy_n1[held]) / healthy_n1[held] * 100).round(2))


if __name__ == "__main__":
    main()
