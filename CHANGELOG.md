# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.5](https://github.com/AlixANNERAUD/nanoglia/compare/v0.5.4...v0.5.5) - 2026-12-29

### Documentation

- keep the documentation of the backend module in one place ([#159](https://github.com/AlixANNERAUD/nanoglia/pull/159))
- TensorFlow Lite Micro rounds once by default since 2026-12-16 ([#158](https://github.com/AlixANNERAUD/nanoglia/pull/158))

## [0.5.4](https://github.com/AlixANNERAUD/nanoglia/compare/v0.5.3...v0.5.4) - 2026-12-23

### Added

- *(cmsis-nn)* remove the workarounds that CMSIS-NN v8.1.0 makes unnecessary ([#152](https://github.com/AlixANNERAUD/nanoglia/pull/152))

### Fixed

- *(cmsis-nn)* refuse convolutions whose scratch size overflows ([#154](https://github.com/AlixANNERAUD/nanoglia/pull/154))

### Miscellaneous

- *(cmsis-nn-sys)* move CMSIS-NN to v8.1.0 ([#151](https://github.com/AlixANNERAUD/nanoglia/pull/151))

## [0.5.3](https://github.com/AlixANNERAUD/nanoglia/compare/v0.5.2...v0.5.3) - 2026-12-23

### Fixed

- *(kernels)* refuse windows and multiplier shifts that overflow ([#139](https://github.com/AlixANNERAUD/nanoglia/pull/139))

## [0.5.2](https://github.com/AlixANNERAUD/nanoglia/compare/v0.5.1...v0.5.2) - 2026-12-15

### Performance

- *(tflite)* store compact spans and offsets in the model reader ([#132](https://github.com/AlixANNERAUD/nanoglia/pull/132))
- *(tflite)* make the model reader smaller ([#131](https://github.com/AlixANNERAUD/nanoglia/pull/131))

## [0.5.1](https://github.com/AlixANNERAUD/nanoglia/compare/v0.5.0...v0.5.1) - 2026-12-15

### Fixed

- refuse zero points outside the range of their type ([#122](https://github.com/AlixANNERAUD/nanoglia/pull/122))

### Performance

- *(cmsis-nn)* leave the int16 code out of int8-only builds ([#126](https://github.com/AlixANNERAUD/nanoglia/pull/126))
- make the loader smaller ([#125](https://github.com/AlixANNERAUD/nanoglia/pull/125))

## [0.5.0](https://github.com/AlixANNERAUD/nanoglia/compare/v0.4.0...v0.5.0) - 2026-12-15

### Added

- add a fused kernel for the scaled dot product attention composite ([#103](https://github.com/AlixANNERAUD/nanoglia/pull/103))
- let loading keep a composite operator as one fused operator ([#105](https://github.com/AlixANNERAUD/nanoglia/pull/105))
- recognize the decomposition of the attention composite ([#107](https://github.com/AlixANNERAUD/nanoglia/pull/107))
- fuse the scaled dot product attention composite at load ([#108](https://github.com/AlixANNERAUD/nanoglia/pull/108))
- *(c)* [**breaking**] expose the fusion switch in the C API and the check tool ([#110](https://github.com/AlixANNERAUD/nanoglia/pull/110))

### Documentation

- name the versions of the coming release in the dependency examples ([#119](https://github.com/AlixANNERAUD/nanoglia/pull/119))

### Performance

- share the graph block bytes of the planner working memory and the kernel parameters ([#101](https://github.com/AlixANNERAUD/nanoglia/pull/101))

## [0.4.0](https://github.com/AlixANNERAUD/nanoglia/compare/v0.3.1...v0.4.0) - 2026-12-13

### Added

- read the signatures and composite options of a model ([#81](https://github.com/AlixANNERAUD/nanoglia/pull/81))
- pin graph inputs so that a state stays in the execution context ([#70](https://github.com/AlixANNERAUD/nanoglia/pull/70))
- add the hybrid FULLY_CONNECTED kernel ([#72](https://github.com/AlixANNERAUD/nanoglia/pull/72))
- add the EMBEDDING_LOOKUP operator ([#79](https://github.com/AlixANNERAUD/nanoglia/pull/79))
- add the BROADCAST_TO operator ([#80](https://github.com/AlixANNERAUD/nanoglia/pull/80))
- load the entry subgraph of a signature ([#82](https://github.com/AlixANNERAUD/nanoglia/pull/82))
- inline STABLEHLO_COMPOSITE operators at load ([#86](https://github.com/AlixANNERAUD/nanoglia/pull/86))
- explain why a composite operator is not inlined ([#87](https://github.com/AlixANNERAUD/nanoglia/pull/87))
- add the SIN and COS operators for float32 ([#89](https://github.com/AlixANNERAUD/nanoglia/pull/89))
- add the DYNAMIC_UPDATE_SLICE operator ([#90](https://github.com/AlixANNERAUD/nanoglia/pull/90))
- add a recipe that exports a small language model ([#93](https://github.com/AlixANNERAUD/nanoglia/pull/93))
- *(core)* [**breaking**] declare in-place pairs in the kernel interface ([#94](https://github.com/AlixANNERAUD/nanoglia/pull/94))
- merge declared in-place pairs in the memory planner ([#95](https://github.com/AlixANNERAUD/nanoglia/pull/95))
- hold a graph input and output in one state buffer ([#97](https://github.com/AlixANNERAUD/nanoglia/pull/97))
- *(c)* [**breaking**] hold states and forbid in-place pairs in the load options ([#99](https://github.com/AlixANNERAUD/nanoglia/pull/99))

### Changed

- number the tensors of a graph across subgraphs ([#85](https://github.com/AlixANNERAUD/nanoglia/pull/85))

### Documentation

- *(kernels)* explain the two dot product calls in the hybrid kernel ([#77](https://github.com/AlixANNERAUD/nanoglia/pull/77))
- run the language model with its caches as states ([#98](https://github.com/AlixANNERAUD/nanoglia/pull/98))

### Fixed

- accept tensors without elements that no operator produces ([#91](https://github.com/AlixANNERAUD/nanoglia/pull/91))

### Miscellaneous

- cover composite inlining and check it against LiteRT ([#88](https://github.com/AlixANNERAUD/nanoglia/pull/88))
- lower the minimum Rust version to 1.85 ([#75](https://github.com/AlixANNERAUD/nanoglia/pull/75))

### Performance

- *(kernels)* run RESHAPE, SQUEEZE, EXPAND_DIMS and DYNAMIC_UPDATE_SLICE in place ([#96](https://github.com/AlixANNERAUD/nanoglia/pull/96))

## [0.3.1](https://github.com/AlixANNERAUD/nanoglia/compare/v0.3.0...v0.3.1) - 2026-11-14

### Added

- add float BATCH_MATMUL, GELU and L2_NORMALIZATION ([#57](https://github.com/AlixANNERAUD/nanoglia/pull/57))

### Fixed

- iterate the concatenation chunks without indexing ([#55](https://github.com/AlixANNERAUD/nanoglia/pull/55))

### Performance

- read the right-hand side of BATCH_MATMUL in memory order ([#58](https://github.com/AlixANNERAUD/nanoglia/pull/58))
- sum eight outputs of BATCH_MATMUL side by side with adj_y ([#59](https://github.com/AlixANNERAUD/nanoglia/pull/59))

## [0.3.0](https://github.com/AlixANNERAUD/nanoglia/compare/v0.2.0...v0.3.0) - 2026-11-11

### Added

- [**breaking**] add one Cargo feature per operator, to link only the kernels a firmware needs ([#48](https://github.com/AlixANNERAUD/nanoglia/pull/48))

## [0.2.0](https://github.com/AlixANNERAUD/nanoglia/compare/v0.1.1...v0.2.0) - 2026-11-10

### Added

- int16 DEPTHWISE_CONV_2D, pooling, LOGISTIC and TANH ([#33](https://github.com/AlixANNERAUD/nanoglia/pull/33))
- reductions, layout ops, PRELU, unary and binary math, comparisons, SELECT_V2 and CAST ([#35](https://github.com/AlixANNERAUD/nanoglia/pull/35))
- [**breaking**] support owned models and graph-owning execution contexts ([#37](https://github.com/AlixANNERAUD/nanoglia/pull/37))
- check whether a model runs, with every kernel and the memory needed ([#42](https://github.com/AlixANNERAUD/nanoglia/pull/42))

### Fixed

- *(cmsis-nn)* bound the 16x8 CONV_2D and FULLY_CONNECTED accumulators ([#39](https://github.com/AlixANNERAUD/nanoglia/pull/39))

### Miscellaneous

- run the golden cases under emulation on Cortex-M4F, M33, M0+ and riscv32imc ([#41](https://github.com/AlixANNERAUD/nanoglia/pull/41))

## [0.1.1](https://github.com/AlixANNERAUD/nanoglia/compare/v0.1.0...v0.1.1) - 2026-11-04

### Added

- add RESIZE_NEAREST_NEIGHBOR and RESIZE_BILINEAR to the Rust backend
- add TRANSPOSE_CONV to the Rust backend
- run int8 TRANSPOSE_CONV on CMSIS-NN
- decode the options of ARG_MAX, ARG_MIN, RESIZE_* and TRANSPOSE_CONV
- add ARG_MAX and ARG_MIN to the Rust backend

### Documentation

- document ARG_MAX, ARG_MIN, RESIZE_* and TRANSPOSE_CONV

## [0.1.0](https://github.com/AlixANNERAUD/nanoglia/releases/tag/v0.1.0) - 2026-11-04

### Added

- compute the memory a model needs without loading it
- add the esp-nn feature
- [**breaking**] make kernels traits borrowed from their backend
- observe each operator with ExecutionContext::compute_with
- implement standard traits on tensors, graphs and plain values
- [**breaking**] run inferences step by step, asynchronously, or until a deadline

### Changed

- [**breaking**] rename the project to nanoglia and license it under Apache-2.0

### Documentation

- add badges and docs.rs settings
- add runnable examples to the main API
- rewrite the crate READMEs for crates.io and docs.rs
- document stateful backends, observers and the new graph sizes
- explain how to run long inferences without blocking

### Fixed

- check constant alignment when computing memory requirements
- saturate MemoryRequirements::arena_bytes instead of overflowing

### Miscellaneous

- export a PyTorch model with litert-torch and run it with nanoglia

### Performance

- add an MLPerf Tiny benchmark for the host and wasm32
