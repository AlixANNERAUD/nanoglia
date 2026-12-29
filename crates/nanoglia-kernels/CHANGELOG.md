# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.4](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.3.3...nanoglia-kernels-v0.3.4) - 2026-12-29

### Miscellaneous

- updated the following local packages: nanoglia-core

## [0.3.3](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.3.2...nanoglia-kernels-v0.3.3) - 2026-12-23

### Fixed

- *(kernels)* refuse windows and multiplier shifts that overflow ([#139](https://github.com/AlixANNERAUD/nanoglia/pull/139))

## [0.3.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.3.1...nanoglia-kernels-v0.3.2) - 2026-12-15

### Fixed

- refuse zero points outside the range of their type ([#122](https://github.com/AlixANNERAUD/nanoglia/pull/122))

## [0.3.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.3.0...nanoglia-kernels-v0.3.1) - 2026-12-15

### Added

- add a fused kernel for the scaled dot product attention composite ([#103](https://github.com/AlixANNERAUD/nanoglia/pull/103))
- fuse the scaled dot product attention composite at load ([#108](https://github.com/AlixANNERAUD/nanoglia/pull/108))

## [0.3.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.2.1...nanoglia-kernels-v0.3.0) - 2026-12-13

### Added

- add the hybrid FULLY_CONNECTED kernel ([#72](https://github.com/AlixANNERAUD/nanoglia/pull/72))
- add the EMBEDDING_LOOKUP operator ([#79](https://github.com/AlixANNERAUD/nanoglia/pull/79))
- add the BROADCAST_TO operator ([#80](https://github.com/AlixANNERAUD/nanoglia/pull/80))
- add the SIN and COS operators for float32 ([#89](https://github.com/AlixANNERAUD/nanoglia/pull/89))
- add the DYNAMIC_UPDATE_SLICE operator ([#90](https://github.com/AlixANNERAUD/nanoglia/pull/90))
- *(core)* [**breaking**] declare in-place pairs in the kernel interface ([#94](https://github.com/AlixANNERAUD/nanoglia/pull/94))

### Documentation

- *(kernels)* explain the two dot product calls in the hybrid kernel ([#77](https://github.com/AlixANNERAUD/nanoglia/pull/77))

### Miscellaneous

- lower the minimum Rust version to 1.85 ([#75](https://github.com/AlixANNERAUD/nanoglia/pull/75))

### Performance

- *(kernels)* run RESHAPE, SQUEEZE, EXPAND_DIMS and DYNAMIC_UPDATE_SLICE in place ([#96](https://github.com/AlixANNERAUD/nanoglia/pull/96))

## [0.2.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.2.0...nanoglia-kernels-v0.2.1) - 2026-11-14

### Added

- add float BATCH_MATMUL, GELU and L2_NORMALIZATION ([#57](https://github.com/AlixANNERAUD/nanoglia/pull/57))

### Fixed

- iterate the concatenation chunks without indexing ([#55](https://github.com/AlixANNERAUD/nanoglia/pull/55))

### Performance

- read the right-hand side of BATCH_MATMUL in memory order ([#58](https://github.com/AlixANNERAUD/nanoglia/pull/58))
- sum eight outputs of BATCH_MATMUL side by side with adj_y ([#59](https://github.com/AlixANNERAUD/nanoglia/pull/59))

## [0.2.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.1.2...nanoglia-kernels-v0.2.0) - 2026-11-11

### Added

- [**breaking**] add one Cargo feature per operator, to link only the kernels a firmware needs ([#48](https://github.com/AlixANNERAUD/nanoglia/pull/48))

## [0.1.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.1.1...nanoglia-kernels-v0.1.2) - 2026-11-10

### Added

- int16 DEPTHWISE_CONV_2D, pooling, LOGISTIC and TANH ([#33](https://github.com/AlixANNERAUD/nanoglia/pull/33))
- reductions, layout ops, PRELU, unary and binary math, comparisons, SELECT_V2 and CAST ([#35](https://github.com/AlixANNERAUD/nanoglia/pull/35))

## [0.1.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-kernels-v0.1.0...nanoglia-kernels-v0.1.1) - 2026-11-04

### Added

- add ARG_MAX and ARG_MIN to the Rust backend
- add RESIZE_NEAREST_NEIGHBOR and RESIZE_BILINEAR to the Rust backend
- add TRANSPOSE_CONV to the Rust backend

### Documentation

- document ARG_MAX, ARG_MIN, RESIZE_* and TRANSPOSE_CONV

## [0.1.0](https://github.com/AlixANNERAUD/nanoglia/releases/tag/nanoglia-kernels-v0.1.0) - 2026-11-04

### Added

- [**breaking**] make kernels traits borrowed from their backend
- add TRANSPOSE, SLICE and STRIDED_SLICE to the Rust backend
- add GATHER to the Rust backend
- add SPLIT and SPLIT_V to the Rust backend

### Changed

- [**breaking**] rename the project to nanoglia and license it under Apache-2.0

### Documentation

- add badges and docs.rs settings
- rewrite the crate READMEs for crates.io and docs.rs
- document TRANSPOSE, SLICE, STRIDED_SLICE, GATHER, SPLIT and SPLIT_V

### Fixed

- *(kernels)* never panic on int32 overflow when requantizing
- *(kernels)* require TFLite's output zero point for quantized LOGISTIC

### Miscellaneous

- build for browsers and run the tests under WASI
