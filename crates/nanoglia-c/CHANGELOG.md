# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.5](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.4.4...nanoglia-c-v0.4.5) - 2026-12-29

### Miscellaneous

- updated the following local packages: nanoglia

## [0.4.4](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.4.3...nanoglia-c-v0.4.4) - 2026-12-23

### Miscellaneous

- updated the following local packages: nanoglia

## [0.4.3](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.4.2...nanoglia-c-v0.4.3) - 2026-12-23

### Miscellaneous

- updated the following local packages: nanoglia

## [0.4.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.4.1...nanoglia-c-v0.4.2) - 2026-12-15

### Miscellaneous

- updated the following local packages: nanoglia

## [0.4.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.4.0...nanoglia-c-v0.4.1) - 2026-12-15

### Miscellaneous

- updated the following local packages: nanoglia

## [0.4.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.3.0...nanoglia-c-v0.4.0) - 2026-12-15

### Added

- add a fused kernel for the scaled dot product attention composite ([#103](https://github.com/AlixANNERAUD/nanoglia/pull/103))
- *(c)* [**breaking**] expose the fusion switch in the C API and the check tool ([#110](https://github.com/AlixANNERAUD/nanoglia/pull/110))

### Fixed

- *(c)* give the CMake package the version of the crate ([#118](https://github.com/AlixANNERAUD/nanoglia/pull/118))

## [0.3.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.2.1...nanoglia-c-v0.3.0) - 2026-12-13

### Added

- pin graph inputs so that a state stays in the execution context ([#70](https://github.com/AlixANNERAUD/nanoglia/pull/70))
- add the EMBEDDING_LOOKUP operator ([#79](https://github.com/AlixANNERAUD/nanoglia/pull/79))
- add the BROADCAST_TO operator ([#80](https://github.com/AlixANNERAUD/nanoglia/pull/80))
- [**breaking**] name the signature in the C API and nanoglia check ([#83](https://github.com/AlixANNERAUD/nanoglia/pull/83))
- add the SIN and COS operators for float32 ([#89](https://github.com/AlixANNERAUD/nanoglia/pull/89))
- add the DYNAMIC_UPDATE_SLICE operator ([#90](https://github.com/AlixANNERAUD/nanoglia/pull/90))
- *(c)* [**breaking**] hold states and forbid in-place pairs in the load options ([#99](https://github.com/AlixANNERAUD/nanoglia/pull/99))

### Miscellaneous

- lower the minimum Rust version to 1.85 ([#75](https://github.com/AlixANNERAUD/nanoglia/pull/75))

## [0.2.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.2.0...nanoglia-c-v0.2.1) - 2026-11-14

### Added

- add float BATCH_MATMUL, GELU and L2_NORMALIZATION ([#57](https://github.com/AlixANNERAUD/nanoglia/pull/57))

## [0.2.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.1.2...nanoglia-c-v0.2.0) - 2026-11-11

### Added

- [**breaking**] add one Cargo feature per operator, to link only the kernels a firmware needs ([#48](https://github.com/AlixANNERAUD/nanoglia/pull/48))

## [0.1.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.1.1...nanoglia-c-v0.1.2) - 2026-11-10

### Miscellaneous

- updated the following local packages: nanoglia

## [0.1.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-c-v0.1.0...nanoglia-c-v0.1.1) - 2026-11-04

### Miscellaneous

- updated the following local packages: nanoglia

## [0.1.0](https://github.com/AlixANNERAUD/nanoglia/releases/tag/nanoglia-c-v0.1.0) - 2026-11-04

### Added

- add a C API in the nanoglia-c crate

### Miscellaneous

- add a CMake project, C tests and an example for the C API
- cross build the C library and check it never needs a heap
