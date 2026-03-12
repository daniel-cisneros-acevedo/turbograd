# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

## [1.0.0] - 2026-03-10

### Added

- **Differentiable turbojet engine** — Reverse-mode automatic differentiation via PyTorch
- **Compile** — Assemble arbitrary engine configurations from components
- **Core components**: `Ambient`, `Inlet`, `Compressor`, `Combustor`, `Turbine`, `ExhaustNozzle`, `Shaft`
- **Steady-state solver** — Newton-method (root finding) with Scipy `krylov`
- **Docs** — Development and install instructions use uv (`uv sync`, `uv run pytest`); README documents path-based install via `[tool.uv.sources]`.

