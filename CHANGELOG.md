# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-22

### Added

- Phase-, imbalance-, and live-macro-line-aware NN3U evaluation scaling.
- Forced-trap detection and a `TARGET_FREE` quiescence guard for custom positions.
- Build version tracking in the `make` build process.
- Retry logic for NN3U neural network downloads.
- Link to Ultimate3x3GUI in the README.

### Changed

- Tightened Late Move Reductions (LMR), Reverse Futility Pruning (RFP), razoring, Null-Move Pruning (NMP), Late Move Pruning (LMP), futility pruning, history pruning, IIR, and mild root LMR.
- Scaled quiescence search and extensions by game phase to balance opening and middlegame control with deep endgame searches.
- Improved PV move ordering on aspiration retries and widened aspiration windows for lopsided scores.
- Refined macro-danger detection to differentiate immediate local threats from distant global ones, resolving slowdowns on custom boards.
- Switched to depth-preserving TT replacement for same-generation entries and more selective writes to reduce TT churn.
- Refined clock allocation with safety reserves, smoother phase/moves-left scaling, dynamic soft-time adjustments (based on move stability, score drops, and root-move node share), and early stops on single legal moves, forced wins, or unfinishable iterations.
- Updated benchmark positions and upgraded GitHub Actions workflows to Ubuntu 26.04 and add new ARM architecture artifacts in releases.

### Fixed

- Fixed NN3U network download failures by adding automatic retries.
- Fixed GitHub release workflow issues.
- Fixed inconsistent links in the README.

### Removed
- Removed unused `calibrate_k` dead code from search logic.

**Full changelog:** [0.2.0][0.2.0-compare]

## [0.1.0][0.1.0] - 2026-12-14

### Added

- First official release of the QuantumOX Ultimate Tic-Tac-Toe engine.
- Full U3P protocol support for standard game controls, engine options, evaluation, and benchmarking.
- Support for 3x3, 4x4, and 5x5 Ultimate Tic-Tac-Toe boards, including board state import and export (UTTTN).
- Built-in neural network evaluation (NN3U) with support for downloadable or custom evaluation files.
- Multi-threaded search featuring configurable memory limits and multi-line analysis (MultiPV).
- Built-in training and testing utilities, including data generation, opening book seeding, and performance benchmarks.

[0.2.0]: https://github.com/official-quantumox/QuantumOX/releases/tag/qox_0.2.0
[0.2.0-compare]: https://github.com/official-quantumox/QuantumOX/compare/qox_0.1.0...qox_0.2.0
[0.1.0]: https://github.com/official-quantumox/QuantumOX/releases/tag/qox_0.1.0