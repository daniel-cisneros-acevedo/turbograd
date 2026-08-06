# Changelog

All notable changes to this project will be documented in this file.

## [3.10.0] - 2026-08-06

### Added

- **Presets.** `turbograd.presets.Turbofan`, a sized two-shaft turbofan with maps and design point included. Validated against GSPy to 0.15 %.
- **Map Modifiers.** Adaptation to component flow capacity and efficiency. Usable as input to the preset model.
- **Batched solves.** Thousands of operating points in one call, each converging independently. About 4 000 points/s on CPU at batch 2 048, against 18 at batch 1. Maximum recorded is around 8000-9000 pts/s solves at larger batch sizes.

### Changed

- Widened Python support 3.10, 3.11, 3.12, and 3.13.
- `pandas` is a required dependency; it was an optional extra the main API needed.

## [1.0.0] - 2026-03-10

Initial release: differentiable turbojet, component-based assembly, Newton solver.
