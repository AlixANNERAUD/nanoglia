# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.3](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.3.2...nanoglia-core-v0.3.3) - 2026-12-29

### Documentation

- keep the documentation of the backend module in one place ([#159](https://github.com/AlixANNERAUD/nanoglia/pull/159))
- TensorFlow Lite Micro rounds once by default since 2026-12-16 ([#158](https://github.com/AlixANNERAUD/nanoglia/pull/158))

## [0.3.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.3.1...nanoglia-core-v0.3.2) - 2026-12-23

### Fixed

- *(kernels)* refuse windows and multiplier shifts that overflow ([#139](https://github.com/AlixANNERAUD/nanoglia/pull/139))

## [0.3.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.3.0...nanoglia-core-v0.3.1) - 2026-12-15

### Added

- add a fused kernel for the scaled dot product attention composite ([#103](https://github.com/AlixANNERAUD/nanoglia/pull/103))
- fuse the scaled dot product attention composite at load ([#108](https://github.com/AlixANNERAUD/nanoglia/pull/108))

## [0.3.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.2.1...nanoglia-core-v0.3.0) - 2026-12-13

### Added

- add the EMBEDDING_LOOKUP operator ([#79](https://github.com/AlixANNERAUD/nanoglia/pull/79))
- add the BROADCAST_TO operator ([#80](https://github.com/AlixANNERAUD/nanoglia/pull/80))
- read the signatures and composite options of a model ([#81](https://github.com/AlixANNERAUD/nanoglia/pull/81))
- add the SIN and COS operators for float32 ([#89](https://github.com/AlixANNERAUD/nanoglia/pull/89))
- add the DYNAMIC_UPDATE_SLICE operator ([#90](https://github.com/AlixANNERAUD/nanoglia/pull/90))
- *(core)* [**breaking**] declare in-place pairs in the kernel interface ([#94](https://github.com/AlixANNERAUD/nanoglia/pull/94))
- merge declared in-place pairs in the memory planner ([#95](https://github.com/AlixANNERAUD/nanoglia/pull/95))
- hold a graph input and output in one state buffer ([#97](https://github.com/AlixANNERAUD/nanoglia/pull/97))

### Fixed

- accept tensors without elements that no operator produces ([#91](https://github.com/AlixANNERAUD/nanoglia/pull/91))

### Miscellaneous

- lower the minimum Rust version to 1.85 ([#75](https://github.com/AlixANNERAUD/nanoglia/pull/75))

## [0.2.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.2.0...nanoglia-core-v0.2.1) - 2026-11-14

### Added

- add float BATCH_MATMUL, GELU and L2_NORMALIZATION ([#57](https://github.com/AlixANNERAUD/nanoglia/pull/57))

## [0.2.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.1.2...nanoglia-core-v0.2.0) - 2026-11-11

### Added

- [**breaking**] add one Cargo feature per operator, to link only the kernels a firmware needs ([#48](https://github.com/AlixANNERAUD/nanoglia/pull/48))

## [0.1.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.1.1...nanoglia-core-v0.1.2) - 2026-11-10

### Added

- reductions, layout ops, PRELU, unary and binary math, comparisons, SELECT_V2 and CAST ([#35](https://github.com/AlixANNERAUD/nanoglia/pull/35))
- check whether a model runs, with every kernel and the memory needed ([#42](https://github.com/AlixANNERAUD/nanoglia/pull/42))

## [0.1.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-core-v0.1.0...nanoglia-core-v0.1.1) - 2026-11-04

### Added

- decode the options of ARG_MAX, ARG_MIN, RESIZE_* and TRANSPOSE_CONV

## [0.1.0](https://github.com/AlixANNERAUD/nanoglia/releases/tag/nanoglia-core-v0.1.0) - 2026-11-04

### Added

- [**breaking**] make kernels traits borrowed from their backend
- implement standard traits on tensors, graphs and plain values
- [**breaking**] run inferences step by step, asynchronously, or until a deadline
- decode the options of STRIDED_SLICE, GATHER, SPLIT and SPLIT_V

### Changed

- [**breaking**] rename the project to nanoglia and license it under Apache-2.0

### Documentation

- add badges and docs.rs settings
- rewrite the crate READMEs for crates.io and docs.rs
- document stateful backends, observers and the new graph sizes

### Miscellaneous

- add the CI, coverage and PR title workflows
