# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.5](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.4.4...nanoglia-tools-v0.4.5) - 2026-12-29

### Miscellaneous

- updated the following local packages: nanoglia-cmsis-nn, nanoglia-esp-nn, nanoglia, nanoglia-kernels, nanoglia-tflite

## [0.4.4](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.4.3...nanoglia-tools-v0.4.4) - 2026-12-23

### Miscellaneous

- update Cargo.lock dependencies

## [0.4.3](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.4.2...nanoglia-tools-v0.4.3) - 2026-12-23

### Miscellaneous

- updated the following local packages: nanoglia-cmsis-nn, nanoglia-esp-nn, nanoglia-kernels, nanoglia, nanoglia-tflite

## [0.4.2](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.4.1...nanoglia-tools-v0.4.2) - 2026-12-15

### Miscellaneous

- update Cargo.lock dependencies

## [0.4.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.4.0...nanoglia-tools-v0.4.1) - 2026-12-15

### Miscellaneous

- updated the following local packages: nanoglia-cmsis-nn, nanoglia-kernels, nanoglia-tflite, nanoglia, nanoglia-esp-nn

## [0.4.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.3.0...nanoglia-tools-v0.4.0) - 2026-12-15

### Added

- add a fused kernel for the scaled dot product attention composite ([#103](https://github.com/AlixANNERAUD/nanoglia/pull/103))
- fuse the scaled dot product attention composite at load ([#108](https://github.com/AlixANNERAUD/nanoglia/pull/108))
- *(c)* [**breaking**] expose the fusion switch in the C API and the check tool ([#110](https://github.com/AlixANNERAUD/nanoglia/pull/110))

### Documentation

- name the versions of the coming release in the dependency examples ([#119](https://github.com/AlixANNERAUD/nanoglia/pull/119))

### Miscellaneous

- write the models of the check tests in one rename ([#116](https://github.com/AlixANNERAUD/nanoglia/pull/116))

### Performance

- share the graph block bytes of the planner working memory and the kernel parameters ([#101](https://github.com/AlixANNERAUD/nanoglia/pull/101))

## [0.3.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.2.1...nanoglia-tools-v0.3.0) - 2026-12-13

### Added

- add the EMBEDDING_LOOKUP operator ([#79](https://github.com/AlixANNERAUD/nanoglia/pull/79))
- add the BROADCAST_TO operator ([#80](https://github.com/AlixANNERAUD/nanoglia/pull/80))
- load the entry subgraph of a signature ([#82](https://github.com/AlixANNERAUD/nanoglia/pull/82))
- [**breaking**] name the signature in the C API and nanoglia check ([#83](https://github.com/AlixANNERAUD/nanoglia/pull/83))
- inline STABLEHLO_COMPOSITE operators at load ([#86](https://github.com/AlixANNERAUD/nanoglia/pull/86))
- explain why a composite operator is not inlined ([#87](https://github.com/AlixANNERAUD/nanoglia/pull/87))
- add the SIN and COS operators for float32 ([#89](https://github.com/AlixANNERAUD/nanoglia/pull/89))
- add the DYNAMIC_UPDATE_SLICE operator ([#90](https://github.com/AlixANNERAUD/nanoglia/pull/90))
- *(tools)* add the options --states and --without-in-place to check ([#100](https://github.com/AlixANNERAUD/nanoglia/pull/100))

### Miscellaneous

- lower the minimum Rust version to 1.85 ([#75](https://github.com/AlixANNERAUD/nanoglia/pull/75))

## [0.2.1](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.2.0...nanoglia-tools-v0.2.1) - 2026-11-14

### Added

- add float BATCH_MATMUL, GELU and L2_NORMALIZATION ([#57](https://github.com/AlixANNERAUD/nanoglia/pull/57))

## [0.2.0](https://github.com/AlixANNERAUD/nanoglia/compare/nanoglia-tools-v0.1.0...nanoglia-tools-v0.2.0) - 2026-11-11

### Added

- [**breaking**] add one Cargo feature per operator, to link only the kernels a firmware needs ([#48](https://github.com/AlixANNERAUD/nanoglia/pull/48))

### Documentation

- depend on the published crates ([#50](https://github.com/AlixANNERAUD/nanoglia/pull/50))

## [0.1.0](https://github.com/AlixANNERAUD/nanoglia/releases/tag/nanoglia-tools-v0.1.0) - 2026-11-10

### Added

- check whether a model runs, with every kernel and the memory needed ([#42](https://github.com/AlixANNERAUD/nanoglia/pull/42))
