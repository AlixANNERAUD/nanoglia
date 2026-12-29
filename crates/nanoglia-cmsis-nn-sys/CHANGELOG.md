# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.5](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-sys-v0.1.4...nanoglia-cmsis-nn-sys-v0.1.5) - 2026-12-29

### Documentation

- TensorFlow Lite Micro rounds once by default since 2026-12-16 ([#158](https://github.com/AlixANNERAUD/nanoglia/pull/158))

## [0.1.4](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-sys-v0.1.3...nanoglia-cmsis-nn-sys-v0.1.4) - 2026-12-23

### Added

- *(cmsis-nn)* remove the workarounds that CMSIS-NN v8.1.0 makes unnecessary ([#152](https://github.com/AlixANNERAUD/nanoglia/pull/152))

### Miscellaneous

- *(cmsis-nn-sys)* move CMSIS-NN to v8.1.0 ([#151](https://github.com/AlixANNERAUD/nanoglia/pull/151))

## [0.1.3](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-sys-v0.1.2...nanoglia-cmsis-nn-sys-v0.1.3) - 2026-12-13

### Miscellaneous

- lower the minimum Rust version to 1.85 ([#75](https://github.com/AlixANNERAUD/nanoglia/pull/75))

## [0.1.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-sys-v0.1.1...nanoglia-cmsis-nn-sys-v0.1.2) - 2026-11-10

### Miscellaneous

- run the golden cases under emulation on Cortex-M4F, M33, M0+ and riscv32imc ([#41](https://github.com/AlixANNERAUD/nanoglia/pull/41))

## [0.1.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-cmsis-nn-sys-v0.1.0...nanoglia-cmsis-nn-sys-v0.1.1) - 2026-11-04

### Added

- run int8 TRANSPOSE_CONV on CMSIS-NN

## [0.1.0](https://github.com/AlixANNERAUD/nanoglia/releases/tag/nanoglia-cmsis-nn-sys-v0.1.0) - 2026-11-04

### Changed

- [**breaking**] rename the project to nanoglia and license it under Apache-2.0

### Documentation

- add badges and docs.rs settings

### Fixed

- *(cmsis-nn-sys)* use DSP on Armv8-M only when the target enables it

### Miscellaneous

- *(cmsis-nn-sys)* track CMSIS-NN as a git submodule

### Performance

- vectorize the C kernels with SIMD128 whenever Rust does
