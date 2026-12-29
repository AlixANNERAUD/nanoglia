# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.5](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.3.4...nanoglia-cmsis-nn-v0.3.5) - 2026-12-29

### Documentation

- TensorFlow Lite Micro rounds once by default since 2026-12-16 ([#158](https://github.com/AlixANNERAUD/nanoglia/pull/158))

## [0.3.4](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.3.3...nanoglia-cmsis-nn-v0.3.4) - 2026-12-23

### Added

- *(cmsis-nn)* remove the workarounds that CMSIS-NN v8.1.0 makes unnecessary ([#152](https://github.com/AlixANNERAUD/nanoglia/pull/152))

### Fixed

- *(cmsis-nn)* refuse convolutions whose scratch size overflows ([#154](https://github.com/AlixANNERAUD/nanoglia/pull/154))

## [0.3.3](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.3.2...nanoglia-cmsis-nn-v0.3.3) - 2026-12-23

### Fixed

- *(kernels)* refuse windows and multiplier shifts that overflow ([#139](https://github.com/AlixANNERAUD/nanoglia/pull/139))

## [0.3.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.3.1...nanoglia-cmsis-nn-v0.3.2) - 2026-12-15

### Performance

- *(cmsis-nn)* leave the int16 code out of int8-only builds ([#126](https://github.com/AlixANNERAUD/nanoglia/pull/126))

## [0.3.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.3.0...nanoglia-cmsis-nn-v0.3.1) - 2026-12-15

### Miscellaneous

- updated the following local packages: nanoglia-core

## [0.3.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.2.1...nanoglia-cmsis-nn-v0.3.0) - 2026-12-13

### Added

- *(core)* [**breaking**] declare in-place pairs in the kernel interface ([#94](https://github.com/AlixANNERAUD/nanoglia/pull/94))

### Miscellaneous

- lower the minimum Rust version to 1.85 ([#75](https://github.com/AlixANNERAUD/nanoglia/pull/75))

## [0.2.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.2.0...nanoglia-cmsis-nn-v0.2.1) - 2026-11-14

### Miscellaneous

- updated the following local packages: nanoglia-core

## [0.2.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.1.2...nanoglia-cmsis-nn-v0.2.0) - 2026-11-11

### Added

- [**breaking**] add one Cargo feature per operator, to link only the kernels a firmware needs ([#48](https://github.com/AlixANNERAUD/nanoglia/pull/48))

## [0.1.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.1.1...nanoglia-cmsis-nn-v0.1.2) - 2026-11-10

### Added

- int16 DEPTHWISE_CONV_2D, pooling, LOGISTIC and TANH ([#33](https://github.com/AlixANNERAUD/nanoglia/pull/33))

### Fixed

- *(cmsis-nn)* bound the 16x8 CONV_2D and FULLY_CONNECTED accumulators ([#39](https://github.com/AlixANNERAUD/nanoglia/pull/39))

## [0.1.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-v0.1.0...nanoglia-cmsis-nn-v0.1.1) - 2026-11-04

### Added

- run int8 TRANSPOSE_CONV on CMSIS-NN

### Documentation

- document ARG_MAX, ARG_MIN, RESIZE_* and TRANSPOSE_CONV

## [0.1.0](https://github.com/AlixANNERAUD/nanoglia/releases/tag/nanoglia-cmsis-nn-v0.1.0) - 2026-11-04

### Added

- *(cmsis-nn)* expose the int8 kernels
- [**breaking**] make kernels traits borrowed from their backend

### Changed

- [**breaking**] rename the project to nanoglia and license it under Apache-2.0

### Documentation

- add badges and docs.rs settings
- *(cmsis-nn)* correct the supported-operator table and two comments
- rewrite the crate READMEs for crates.io and docs.rs
