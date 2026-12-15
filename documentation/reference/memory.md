# Memory

What nanoglia allocates, when, from where, and how much the MLPerf Tiny
models need. To size a buffer for your own model, follow
[Size the memory](../how-to-guides/size-memory.md).

## The contract

nanoglia has no allocator of its own. Every byte of dynamic memory comes
from the allocator your application passes, and the number of
allocations is fixed:

| Call | Allocations | Size |
| --- | --- | --- |
| `Graph::load_in` (and `load`, `load_with`, `load_with_options`) | 1, kept until the graph is dropped | `graph_bytes()` |
| `Graph::init_execution_context_in` (and `init_execution_context`) | 1 per context, kept until the context is dropped | `context_bytes()` |
| `ExecutionContext::compute` (and `compute_with`) | none (an `Observer` may allocate on its own) | — |
| `ExecutionContext::set_input`, `input_mut`, `output`, `output_by_name` | none | — |
| `MemoryRequirements::compute_in` (and `compute`, `compute_with`, `compute_with_options`) | 1, freed before returning | the planner's working memory: 20 bytes per tensor of the graph (the tensors of the entry subgraph, plus those of each inlined `STABLEHLO_COMPOSITE` decomposition) |
| `ModelReport::check_in` (and `check`, `check_with`, `check_with_options`) | 1, freed before returning (the closure it calls may allocate on its own) | the planner's working memory, rounded up to 16 bytes, plus the largest prepared parameters of an operator: each kernel is prepared there in turn |

The CMSIS-NN C code calls no `malloc`: `mise run no-malloc` checks that
the C libraries built for the Arm and RISC-V targets reference no C heap
function. `crates/nanoglia/tests/memory.rs` counts the allocations of a
graph, a context and two `compute` calls; `crates/nanoglia/tests/check.rs`
those of a check, and that the sizes it reports are those a graph and a
context then allocate.

The C API (`nanoglia-c`) keeps the same contract with one buffer from
the caller: `nanoglia_load()` places its handle (the graph and one
context, 784 bytes on a 64-bit host, 224 on `thumbv7em-none-eabihf`
measured on 2026-11-04 and not measured again)
there, followed by an `Arena` holding the two blocks, so it needs
`arena_bytes(1)` plus the handle
([Use nanoglia from C](../how-to-guides/use-from-c.md#the-memory)).

### Owning models and execution contexts

`OwnedGraph::load_in(model, encoding, target, allocator)` takes an aligned
`Block` containing model bytes, without copying them. It makes the same prepared-graph
allocation as `Graph::load_in`; the model allocation is supplied by the caller and is
released after the prepared graph. Model views borrow the owner, including constant outputs.
The owning loader uses the default static kernel registry; borrowed registries still use
`Graph::load_with`.

`GraphExecutionContext::new_in(handle, allocator)` retains a stable graph handle and
makes one arena allocation, just like the original borrowed `ExecutionContext`.
Handles may be borrowed graphs, graphs moved by value, `OwnedGraph`, or (`alloc`)
`alloc::sync::Arc` handles shared between contexts on targets with pointer atomics.
Custom shared pointers can implement the unsafe `GraphHandle` contract: every borrow
must refer to the same immutable prepared graph and model. Creating the `Arc` is the caller's
allocation; cloning it does not allocate. The borrowed `ExecutionContext` alias remains available
without `alloc` and adds no ownership wrapper. `graph()` is available on every context;
its graph and model views borrow the context. Unlike the previous borrowed-only accessor,
these views cannot be retained past dropping the context, even if its graph lives longer.
Borrow the original graph directly when that longer lifetime is required. The handle cannot switch graphs while
its arena exists.

For a file-loaded model, allocate one aligned `Block`, read the file into its mutable
slice, then move it into `OwnedGraph`. This avoids an intermediate file-sized buffer.
Each execution context owns independent activations and scratch space; immutable model
bytes and prepared parameters can be shared. `input_mut` and `output` access tensor
storage directly; adapters need not allocate staging tensors.

Inputs must be written before every inference: memory planning can reuse their storage.
Pinned inputs ([below](#pinned-inputs)) and [states](#states) are the exception. After a failed `compute`, the
outputs are not valid.

### Allocators

Any type implementing `allocator_api2::alloc::Allocator` (re-exported as
`nanoglia::Allocator`) works, and so does a shared reference to one:

- `Global`, the Rust global allocator, with feature `alloc`
  (`Graph::load`, `init_execution_context` and
  `MemoryRequirements::compute` use it);
- your own allocator, for example over a memory pool of an embedded OS;
- `Arena`, a bump allocator over a buffer you own, usually a `static`.
  Pass `&arena` to every call.

`Arena::new(&mut buffer)` (or `Arena::new_uninit` for a
`[MaybeUninit<u8>]`) hands out blocks from the start of the buffer.
Freeing the most recent block gives its memory back (stack order);
other frees are ignored until `Arena::reset`, which needs `&mut` access,
so nothing allocated from the arena can still be alive.
`Arena::used()` reports the bytes handed out so far, alignment padding
included, and `Arena::capacity()` the buffer size.

### Alignment

Every block nanoglia allocates is aligned on `nanoglia::core::ALIGN` = 16
bytes, enough for every scalar type and for the vector loads of CMSIS-NN
(Helium). Every activation tensor and the scratch area inside a context
start on a 16-byte boundary too. `graph_bytes` and `context_bytes` are
multiples of 16.

With an `Arena`, the first block may lose up to 15 bytes to reach a
16-byte boundary. `MemoryRequirements::arena_bytes(n)` counts them:

```text
arena_bytes(n) = 15 + graph_bytes + n × context_bytes
```

so a buffer of that size is enough whatever its own alignment.

### Model bytes

The graph borrows the model (`Graph<'m, A>`): weights and other constant
tensors are read where they are, in flash or RAM, and never copied. The
model bytes must outlive the graph, and each execution context borrows
its graph. A graph loaded with `Graph::load_with` also borrows the
backends of its `Registry` for the same lifetime `'m` (the default
registry is `'static`).

Constant buffers are read as typed arrays, so each must be aligned for
its element type (4 bytes for int32 biases, 8 for int64 ones); loading
fails with `Detail::Misaligned` otherwise. Their alignment in memory
depends on where the first byte of the model is: place it on a 16-byte
boundary, as the tests and examples do:

```rust
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!("model.tflite"));
// Pass `&MODEL.0` to Graph::load_in.
```

A `Vec<u8>` filled from a file has no such guarantee.

### Inputs are rewritten before each compute

The memory plan places activations whose lifetimes do not overlap at the
same offsets. Once an operator has consumed a model input, later
operators may write their outputs over it. Write every input
(`set_input` or `input_mut`) before each `compute`, even when it has not
changed. Outputs stay valid until the next call that borrows the context
mutably (`input_mut`, `set_input`, `compute`).

### Pinned inputs

Some models carry a state from one inference to the next as an input:
the key/value cache of a language model decoded one token at a time, or
the hidden state of a recurrent network exported in streaming form. To
keep such a state in the context instead of in a copy of your own, pin
the input when the graph is loaded:

```rust
let options = LoadOptions::new().with_pinned_inputs(&[2, 3]);
let graph = Graph::load_with_options(
    &Registry::default(), &[&MODEL.0], Encoding::Autodetect, Target::Auto, options, &arena,
)?;
```

(`OwnedGraph::load_with_options`, and `nanoglia_load_with_options()` in
C, take the same options.) The memory plan then keeps a pinned input
alive for the whole inference, like a graph output: no other tensor is
placed in its memory, and no operator writes it. Its contents stay
unchanged across `compute`, `step` and `compute_async` calls, and after
a failed inference, until your application writes them. A new context
starts with zeros in its pinned inputs. Write only the part of the state
that changes, through `input_mut`.

The price is the memory that other tensors can no longer share: each
context is usually larger, by about the size of the pinned inputs. The
planner does not guarantee a bound, because its placement is greedy.
Read the outputs you need, such as the new cache rows, before you write an
input that is not pinned: an output can share memory with such an input.
In Rust, copy them to a temporary buffer first, because an output and
`input_mut` cannot be borrowed at the same time.
Compute the sizes with the same options
(`MemoryRequirements::compute_with_options`,
`nanoglia_memory_requirements_with_options()`). `ModelReport` and
`nanoglia check` report the sizes without pinned inputs.

Measured on 2026-12-09 on x86-64 Linux (64-bit build, default features)
with the ignored test `a_key_value_cache_written_one_row_per_token` of
`crates/nanoglia/tests/pinned_inputs.rs`, for the decode step of the
llama2.c `stories260K` language model (260,000 parameters) exported as
float32 with a cache of 128 positions: two caches of 81,920 bytes as
inputs, the new rows as outputs. Bytes per context; the graph block does
not change:

| Export of the attention | Context, caches written before each compute | Copy of the caches outside the context | Context, caches pinned |
| --- | ---: | ---: | ---: |
| `FULLY_CONNECTED` with the cache as weights | 214,848 | 163,840 | 215,072 |
| `MUL` with broadcasting, then `SUM` | 239,200 | 163,840 | 239,424 |
| `BATCH_MATMUL` (TensorFlow converter) | 246,208 | 163,840 | 320,640 |

Pinned inputs do not cover state that the model keeps itself (variable
tensors, `VAR_HANDLE`, `READ_VARIABLE`, `ASSIGN_VARIABLE`): such models
are still refused at load.

### States

A state is a graph input and a graph output that carry one value from
an inference to the next, such as the key and value caches of a
language model: each cache is an input and an output of the same type,
shape and quantization, and the model writes the row of the new token into it with
`DYNAMIC_UPDATE_SLICE`. Declare each pair (indices in the order of
`Graph::input` and `Graph::output`) when the graph is loaded:

```rust
let states = [StatePair { input: 2, output: 1 }, StatePair { input: 3, output: 2 }];
let options = LoadOptions::new().with_states(&states);
```

The context holds each pair in one buffer, the state buffer: the input
(`set_input`, `input_mut`) and the output (`output`) of the pair are
views of it. A new context starts with zeros in it. Write it to set or
reset the state. Loading fails with `IndexOutOfRange` or `InvalidState`
for a pair that cannot hold a state ([Errors](errors.md)). An input
that is also pinned follows the rules of its state.

The planner gives each state one of two modes (`Graph::states`,
`StateInfo::in_place`):

- **In place.** Each operator from the input to the output runs in
  place: the planner merges its [in-place pair](#in-place-pairs). The
  first operator of this chain must be the last one that reads the
  input of the state, and each operator the last one that reads the
  tensor before it. The operators write the state buffer directly (one
  row for `DYNAMIC_UPDATE_SLICE`), and no other tensor uses it. The
  output takes no memory of its own.
- **Copy.** Any other pair, for example when an operator of the chain
  declares no in-place pair, or when an operator after the chain reads
  the input. The output has its own memory, alive until after the last
  operator. No other tensor takes the memory of the state buffer during
  the inference. When the last operator succeeds, `compute`, `step` and
  `compute_async` copy the output into the state buffer.

In copy mode, the state changes only at the end of a successful
inference: after an inference that fails, that the application cancels
(`cancel`, a dropped `compute_async` future) or that an `Observer`
interrupts, the state is the one before it. In place, the operators
write the state while they run: such an inference can leave the state
partly updated, and no copy protects it. To retry an inference, keep a
copy of the state yourself, or load with `without_in_place()`: every
state is then in copy mode.

`MemoryRequirements` counts the state buffers in `context_bytes`:
compute the sizes with the same options. `MemoryBreakdown::state_bytes`
gives the bytes of the state buffers, and `copied_state_bytes` the
bytes copied after each inference. In C, `nanoglia_load_options` has the
fields `states` and `state_count`, and `nanoglia_state_info()` reports
each state ([Use nanoglia from C](../how-to-guides/use-from-c.md#hold-a-state-in-one-buffer)).
`nanoglia check` declares states with
`--states` ([Check whether a model runs](../how-to-guides/check-whether-a-model-runs.md#4-declare-states)).

Measured on 2026-12-14 on aarch64 Linux (64-bit build, default
features, on top of commit `acbd6b8` with the fusion of the attention
composites) with `cargo test -p nanoglia --test language_model --
--nocapture`, for `testdata/language-model` with its four key and value
caches (8192 bytes in total). Its two attention composites run with
the fused kernel `rust/attention_f32`
([Fused composites](supported-operators.md#fused-composites)), except
in the last row. Bytes per context:

| Options | Context | `state_bytes` | `copied_state_bytes` |
| --- | ---: | ---: | ---: |
| No option (the application writes the caches before each compute) | 9936 | 0 | 0 |
| Caches pinned | 17952 | 0 | 0 |
| Caches as states | 9936 | 8192 | 0 |
| Caches as states, `without_in_place()` | 17952 | 8192 | 8192 |
| Caches as states, `without_fusion()` | 21008 | 8192 | 0 |

In place, the states cost no memory beyond the caches of the model
itself: the context is as large as without any option, and no
application copy is needed. In copy mode, the context holds the output
of each cache as well as its state buffer.

### Several contexts

A graph is immutable after loading. Create one execution context per
inference that may run at the same time: each has its own
activations and scratch memory, and they share the graph block.

## What the blocks hold

The graph block, in this order (`crates/nanoglia/src/graph.rs`):

1. the operator table: for each operator, its kernel (a `&dyn Kernel`
   borrowed from its backend, two pointers), the place of its parameters
   and of its inputs and outputs: 32 bytes per operator on a 64-bit
   target, 24 on a 32-bit one;
2. the location of each tensor: constant (offset in the model bytes),
   activation (offset in the context) or unused;
3. the tensor indices of every operator's inputs and outputs;
4. the instances: for each subgraph that the graph runs, its index in
   the model and the number of its first tensor, 8 bytes per instance;
5. the segments: for each run of consecutive operators of one
   subgraph, the index of its first operator in the graph and in the
   subgraph, and the index of the subgraph, 12 bytes per segment;
6. the states ([below](#states)): for each pair, the index of its input
   and of its output and its mode, 12 bytes per state;
7. the memory planner's working memory, 20 bytes per tensor of the
   graph: a lifetime interval (16 bytes) and an ordering slot (4 bytes);
8. the prepared parameters of each operator (multipliers, shifts,
   shapes, lookup tables), each rounded up to 16 bytes.

Items 7 and 8 start at the same byte. Loading reads item 7 for the
last time when it writes the locations of the tensors (item 2), before it
prepares the first kernel, and the graph never keeps it. Loading zeroes
the bytes of item 7 that item 8 takes, because a kernel expects a zeroed
region to prepare in. The graph block ends after the larger of the two
items, so item 7 adds its size to the block only when it is larger than
item 8: this is the case for a model of a few operators without
parameters, not for the models below. `persistent_bytes` stays the size
of item 8.

Items 4 and 5 are empty when the entry subgraph is the only subgraph
that the graph runs.

The size of items 1 to 3 depends on the pointer width, so a 32-bit
target needs a little less than a 64-bit host.

A model with `STABLEHLO_COMPOSITE` operators runs the operators of their
decomposition subgraphs, inlined at load
([Composite operators](supported-operators.md#composite-operators)),
or, for a composite that loading fuses, one operator with a fused kernel
([Fused composites](supported-operators.md#fused-composites)). A fused
composite counts as one operator, and its decomposition adds no tensor
and no instance. The sizes of such a model thus depend on the backends
and features of the registry, and on `LoadOptions::without_fusion()` (in C,
`forbid_fusion` in `nanoglia_load_options`; `nanoglia check` has the
option `--without-fusion`). Each call of a decomposition is an instance with tensors of its own, so
items 1 to 3 and 7 count the operators and tensors of the inlined graph,
and items 4 and 5 let an `Observer` find the code and the tensors of each
operator. A model without composite operator has neither table: its
graph block keeps the size it had before inlining existed. The constants
of a decomposition stay in the model bytes, shared by all its instances.

The context block holds the activation tensors, placed by a greedy
planner (largest tensors first, each at the lowest offset that does not
overlap a tensor alive at the same time, the strategy of TensorFlow Lite
Micro's `GreedyMemoryPlanner`), then the scratch area shared by all
operators: the largest scratch any kernel asks for.

### In-place pairs

A kernel can declare that one of its outputs may take the memory of one
of its inputs (`KernelPlan::with_in_place`). The planner merges the pair,
so that the two tensors use one buffer, only if all of these hold:

- the input is not omitted, not constant, and an operator produces it or
  it is a graph input;
- the operator is the last one that reads the input: an input that a
  later operator reads, a graph output and a pinned input keep their
  memory;
- the input is at no other input position of the operator;
- the input and the output have the same number of bytes, more than
  zero.

The planner ignores a declaration that fails one of these conditions,
and the kernel then writes its output into memory of its own. Pairs are
merged in operator order, so a chain of operators that each declare a
pair uses the memory of the first input only. A merged output can take
the memory of a graph input that is not pinned: read the outputs before
you write the inputs again. The input of a [state](#states) follows the
rules of its state.

`LoadOptions::without_in_place()` turns the merges off. Compute the
sizes with the same options (`MemoryRequirements::compute_with_options`,
`ModelReport::check_with_options`). In C, set `forbid_in_place` in
`nanoglia_load_options`. `nanoglia check` has the option
`--without-in-place`.

The kernels of `RESHAPE`, `SQUEEZE`, `EXPAND_DIMS` and
`DYNAMIC_UPDATE_SLICE` declare the pair of their first input and their
output. No other bundled kernel declares a pair. A model needs less
memory only when a merged pair is at its memory peak: for
`testdata/language-model` the execution context goes from 10960 to 9936
bytes with its attention fused (`cargo run -p nanoglia-tools -- check
testdata/language-model/model.tflite`, with and without
`--without-in-place`, aarch64 Linux, 64-bit build, 2026-12-14, on top of
commit `acbd6b8` with the fusion), and from 23024 to 21008 bytes with
its attention inlined (before fusion existed). The sizes of the MLPerf Tiny
models below do not change: `cargo test -p nanoglia --test memory --
--nocapture` printed the same sizes with and without the merges, also with
feature `esp-nn` (2026-12-13, aarch64 Linux, 64-bit build, default
features, on top of commit `29c082d`).

A hybrid `FULLY_CONNECTED` (f32 activations, int8 weights) with
per-channel weights keeps one f32 scale per output channel in item 8 of
the graph block, and asks for one input row of scratch (`depth` bytes).
A hybrid `EMBEDDING_LOOKUP` (int8 or uint8 table, f32 output) with one scale per
row of the table keeps one f32 scale per row in item 8 of the graph block, and
asks for no scratch.

`ModelReport` reports these sizes for a model without loading it, as a
`MemoryBreakdown`
([Check whether a model runs](../how-to-guides/check-whether-a-model-runs.md)):

| Field | Contents |
| --- | --- |
| `graph_bytes` | The graph block, as `Graph::graph_bytes()`: items 1 to 6, then the larger of items 7 and 8. |
| `persistent_bytes` | Item 8 of the graph block: the prepared parameters. For keyword spotting, 5984 of the 7008 bytes on a 64-bit host. |
| `context_bytes` | The context block, as `Graph::context_bytes()`: `activation_bytes + scratch_bytes`. |
| `activation_bytes` | The activation tensors as the planner packs them, rounded up to 16 bytes (16000 for keyword spotting). |
| `scratch_bytes` | The scratch area, rounded up to 16 bytes (160 for keyword spotting, with CMSIS-NN's portable C code). |
| `state_bytes` | Part of `activation_bytes`: the buffers of the [states](#states), each counted once (0 without states). |
| `copied_state_bytes` | The bytes that each successful inference copies into the buffers of the states in copy mode (0 when every state is in place). |

`requirements()` gives the `MemoryRequirements` (`graph_bytes` and
`context_bytes`). Each operator's `SelectedKernel::plan` holds what its
kernel asks for: `persistent` (rounded up to 16 bytes in the graph
block) and `scratch`. (Numbers: `cargo run -p nanoglia-tools -- check
testdata/mlperf-tiny/kws_ref_model.tflite` on a Linux aarch64 host,
2026-11-10, with the change that added `ModelReport`, on top of commit
`136ee56`.)

## MLPerf Tiny footprints

The four int8 reference models of `testdata/mlperf-tiny/`. Graph and
context sizes measured with `Graph::graph_bytes()` and
`context_bytes()` on 2026-12-14 with the change that made items 7 and 8
of the graph block share their bytes (on top of commit `3b1405e`), default
features:

- 64-bit: Linux aarch64 host, printed by the test
  `requirements_match_the_loaded_graph` of
  `crates/nanoglia/tests/memory.rs`
  (`cargo test -p nanoglia --test memory -- --nocapture`);
- 32-bit: the same test built for `wasm32-wasip1` and run under
  wasmtime 50.0.0 (`cargo test -p nanoglia --test memory --target
  wasm32-wasip1 --release -- --nocapture`, with the environment of
  `mise run test-wasip1`).

| Model | File | Operators | Graph, 64-bit | Context, 64-bit | `arena_bytes(1)`, 64-bit | Graph, 32-bit | Context, 32-bit | `arena_bytes(1)`, 32-bit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kws_ref_model` (keyword spotting, DS-CNN) | 53936 B | 13 | 7008 B | 16160 B | 23183 B | 6912 B | 16160 B | 23087 B |
| `vww_96_int8` (visual wake words, MobileNetV1) | 333288 B | 31 | 27744 B | 64624 B | 92383 B | 27488 B | 64624 B | 92127 B |
| `pretrainedResnet_quant` (image classification, ResNet-8) | 98496 B | 16 | 5440 B | 51456 B | 56911 B | 5312 B | 51456 B | 56783 B |
| `ad01_int8` (anomaly detection, FC autoencoder) | 276976 B | 10 | 15680 B | 768 B | 16463 B | 15600 B | 768 B | 16383 B |

Before that change the graph blocks were 704 (keyword spotting), 1776
(visual wake words), 752 (ResNet-8) and 608 bytes (anomaly detection)
larger on 64 bits: the working memory of the planner, 20 bytes per
tensor, lay beside the prepared parameters. For
`testdata/language-model` the graph block goes from 30000 to 24880 bytes
(`cargo run -p nanoglia-tools -- check
testdata/language-model/model.tflite`, aarch64 Linux, 64-bit build,
2026-12-14, on top of commit `3b1405e` with that change; the model needs 14576 bytes of parameters).
With its two attention composites fused, the same command gives a graph
block of 20592 bytes, of which 12720 bytes of parameters (2026-12-14, on
top of commit `acbd6b8` with the fusion).

The 32-bit `arena_bytes(1)` column is computed with the formula above.
With an `Arena` whose buffer starts on a 16-byte boundary, `Arena::used()`
after loading and creating one context is `graph_bytes + context_bytes`
(23072 B for keyword spotting on 32-bit).

With feature `esp-nn`, each operator ESP-NN runs keeps the parameters of
both ESP-NN and its CMSIS-NN fallback in the graph block, and the scratch
area fits the larger of the two. On the same host, with default features
plus `esp-nn` (ESP-NN's ANSI C kernels):

| Model | Graph | Context | `arena_bytes(1)` |
| --- | ---: | ---: | ---: |
| `kws_ref_model` | 12960 B | 16160 B | 29135 B |
| `vww_96_int8` | 53280 B | 64624 B | 117919 B |
| `pretrainedResnet_quant` | 9712 B | 51456 B | 61183 B |
| `ad01_int8` | 16320 B | 768 B | 17103 B |

(`cargo test -p nanoglia --features esp-nn --test memory -- --nocapture`.)
On the ESP32-S3, ESP-NN's optimized kernels may ask for other scratch
sizes.

These sizes come from the portable C code of CMSIS-NN. On Arm targets
with the DSP or Helium extension, CMSIS-NN may ask for different scratch
sizes, so `context_bytes` can differ: compute the requirements for your
target ([Size the memory](../how-to-guides/size-memory.md)), or read
them on the device (the Nano 33 BLE example prints them).

## Code size

What nanoglia adds to the flash depends on the Cargo features
([Cargo features](features.md)): the backends, the float32 and int16
kernels (`float`, `int16`), and the operators (`all-ops`, or the `op-*`
features of your models,
[Reduce the code size](../how-to-guides/reduce-code-size.md)).

The firmware of `examples/nano33ble` (`thumbv7em-none-eabihf`,
`target-cpu=cortex-m4`, CMSIS-NN with its DSP code paths, `opt-level =
"s"`, fat LTO, one codegen unit, `defmt` over RTT), which loads one
model from flash and runs it. `text` of `arm-none-eabi-size`, in bytes:
code and constants, **the model included**; `data` is 56 bytes and `bss`
33808 bytes (the 32 KiB arena) in every row.

| `nanoglia` features, besides `cmsis-nn`, `kernels`, `defmt` | Keyword spotting (model: 53936 B) | Gesture classifier (model: 5048 B) |
| --- | ---: | ---: |
| `all-ops`, `float`, `int16` (the default operators and types) | 342968 | 294088 |
| `all-ops` (int8 only, every operator) | 276916 | 228036 |
| the operators of the model, `float`, `int16` | 173196 | 120468 |
| the operators of the model (int8 only) | 136776 | 91000 |

- The operators of the keyword-spotting model
  (`testdata/mlperf-tiny/kws_ref_model.tflite`): `op-conv-2d`,
  `op-depthwise-conv-2d`, `op-average-pool-2d`, `op-reshape`,
  `op-fully-connected`, `op-softmax`. This last row is the example as
  committed.
- The operators of the gesture classifier
  (`examples/train-to-device/reference/model.tflite`, built into the same
  firmware in place of the keyword-spotting model): `op-conv-2d`,
  `op-max-pool-2d`, `op-mean`, `op-fully-connected`, `op-softmax`.
- Listing the operators of the model saves 140140 bytes of an int8-only
  keyword-spotting firmware (276916 to 136776) and 137036 bytes of the
  gesture one (228036 to 91000). Without the model, 82840 bytes remain
  for keyword spotting: the firmware's own code (startup, `defmt`), the model
  verifier, the memory planner, and the kernels of six operators.
- The C kernels go too: the int8-only keyword-spotting firmware links 48
  CMSIS-NN functions with every operator and 33 with the operators of the
  model (`arm-none-eabi-nm` on the two files, symbols `arm_*`). Those
  that leave are the kernels of the other operators:
  `arm_elementwise_add_s8`, `arm_elementwise_mul_s8`, `arm_maximum_s8`,
  `arm_minimum_s8`, `arm_max_pool_s8`, `arm_pad_s8`,
  `arm_transpose_conv_s8` and their helpers.
- Every cell of the previous version of this table was larger than at the
  measurement of 2026-12-09 (on a Linux
  x86-64 host, commit `00a9cc8` with the change that added the hybrid
  `FULLY_CONNECTED` kernel). The rows of the operators of the model are
  4884 to 7296 bytes larger. The `all-ops` rows are 9396 bytes (int8
  only) and 26016 bytes (`float`, `int16`) larger: they also link the
  operators added since. The growth per operator was not measured.
- The host does not cause the growth. The int8-only keyword-spotting
  firmware built again at `00a9cc8` on the Linux aarch64 host of the
  previous version of this table is 138556 bytes, 48 bytes fewer than the
  figure of 2026-12-09 (Linux x86-64 host). That build does
  not have the hybrid `FULLY_CONNECTED` change, which adds a float32
  kernel that an int8-only firmware does not link.
- The growth is in the code that loads a model, which every firmware
  links: since 2026-12-09 loading gained signatures, the inlining of
  composite operators, in-place pairs and states. In the int8-only
  keyword-spotting firmware at `70d0a8c`, the symbols of the `nanoglia`
  and `nanoglia-core` crates are 12240 bytes (5486 bytes at `00a9cc8`),
  and those of `nanoglia-tflite` 16482 bytes (14056 bytes at `00a9cc8`)
  (`arm-none-eabi-nm --size-sort -S -C`, the symbols whose name holds
  the path of the crate; code inlined into other crates is not
  counted). The CMSIS-NN C code is 18864 bytes (the symbols `arm_*`; the
  previous version of this table gave 19908 bytes, and the earlier
  measurement at `00a9cc8` 20010 bytes). With the change that makes the
  reader smaller, the same symbols are 12276 bytes for `nanoglia` and
  `nanoglia-core`, 10620 bytes for `nanoglia-tflite` and 18864 bytes for
  CMSIS-NN. These figures are from the x86-64 host of the measurement
  below, built the same way as the table.
- On 2026-12-15, at `e180f06`, the int8-only keyword-spotting firmware
  was 157696 bytes. Two changes followed: the loader and the state copy
  were made 11096 bytes smaller, and the CMSIS-NN backend 3112 bytes
  smaller. A firmware without `int16` does not link the checks of the
  int16 kernels of this backend any more. The chain gives 143488 bytes
  (157696 less 11096 less 3112), the figure of the previous version of
  this table, which was measured on a Linux aarch64 host. The same
  firmware at `70d0a8c` is 143168 bytes on the Linux x86-64 host of the
  measurement below, 320 bytes fewer. A size depends on the host and on
  the commit: compare only figures from one host and one toolchain. The
  cause of the 320 bytes was not measured.
- On 2026-12-15, at `70d0a8c` (after those two changes), the same
  firmware was 143168 bytes on the host of the measurement below. The
  change that makes the `.tflite` reader smaller (`nanoglia-tflite`:
  compact table spans, an error type of one `usize` inside the reader,
  option errors collected in one place, a table of the option fields to
  verify) removes 6392 to 6408 bytes in each of the eight cells of the
  table: 136776 bytes for the int8-only keyword-spotting firmware. The
  reader returns the same values and the same errors as before.
- Before the `op-*` features (commit `6825380`, release 0.2.0) the same
  firmware measured 313872 bytes with `float` and `int16` and 274920
  bytes without, for keyword spotting; 264992 and 226040 bytes for the
  gesture classifier.

Measured on 2026-12-15, on the change that makes the `.tflite` reader
smaller on top of commit `70d0a8c`, on a Linux x86-64 host with rustc
1.100.0 and `arm-none-eabi-gcc` 14.2.1 (Arm GNU Toolchain 14.2.Rel1):
for each cell, the `features` of `nanoglia` in
`examples/nano33ble/Cargo.toml` set to the row's, the model of
`src/main.rs` to the column's, then
`cargo build --release` in `examples/nano33ble` and `arm-none-eabi-size
target/thumbv7em-none-eabihf/release/nanoglia-example-nano33ble`
(`mise run example-nano33ble` does both for the committed example).
Earlier versions of this table were measured on a Linux aarch64 host.
Measured again at `35de947`, which only refreshes lockfiles, the
int8-only keyword-spotting cells do not change: 143168 bytes without the
change, 136776 bytes with it.
These are sizes of a linked firmware; this example has not run on a
board (the test bench below has,
[issue #2](https://github.com/AlixANNERAUD/nanoglia/issues/2)). The
sizes of a firmware compared with other engines are in
[Performance](performance.md#keyword-spotting-firmware).

## The Nano 33 BLE test bench

The firmware that runs the golden cases on an Arduino Nano 33 BLE
(`hardware/nano33ble`,
[Run the golden cases on a board](../how-to-guides/run-the-golden-cases-on-a-board.md))
links every kernel family (`cmsis-nn`, `kernels`, `float`, `int16`,
`all-ops`) and a USB stack, at `opt-level = 3` with fat LTO, and keeps
the MLPerf Tiny models in flash, where they run in place. The five
models (837216 bytes) and the code do not fit together in the 983040
bytes of flash after the bootloader: two images are built. `text` of
`arm-none-eabi-size`, in bytes, models included; `data` is 0 and `bss`
332 in each:

| Image | Models in flash | `text` | Left of 983040 |
| --- | --- | ---: | ---: |
| none | — | 433756 | 549284 |
| 1 | `kws_ref_model`, `pretrainedResnet_quant`, `ad01_int8` | 863276 | 119764 |
| 2 | `vww_96_int8`, `str_ww_ref_model` | 841668 | 141372 |

With the model in flash, a case needs RAM for its inputs and for the
arena (the graph and context blocks) only. Of the 262144 bytes of RAM,
the firmware keeps the last 256 for the message of a crash, 24576
below them for the stack, and 160 for its static data; the rest, 237152
bytes, receives the inputs and holds the arena. What each model takes
of it, measured on the board, and on the same runner under emulation
(`hardware/emulated`: the same memory layout, without static data):

| Model | Inputs | Graph | Context | Arena used | Peak stack, board | Peak stack, emulated | Inputs + arena, of 237152 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kws_ref_model` | 490 | 7616 | 16256 | 23872 | 10272 | 8208 | 24362 |
| `pretrainedResnet_quant` | 3072 | 6064 | 51456 | 57520 | 10272 | 8208 | 60592 |
| `str_ww_ref_model` | 1200 | 9248 | 10496 | 19744 | 10000 | 7936 | 20944 |
| `ad01_int8` | 640 | 16208 | 768 | 16976 | 10000 | 7936 | 17616 |
| `vww_96_int8` | 27648 | 29280 | 65536 | 94816 | 10272 | 8208 | 122464 |

The inputs, graph, context and arena are the same on the board as under
emulation, to the byte. The stack is 2064 bytes deeper on the board for
each of the five models, presumably because the board's firmware reaches the runner through
its USB loop and serves the USB and timer interrupts, where the emulated
one reads memory-mapped registers (which frames make up the difference
has not been measured). All five run: the largest, visual wake words,
takes about half of what is free. The graphs are those of the 32-bit
column of the [footprints](#mlperf-tiny-footprints) as measured at
commit `d98b750`, to the byte (7616 for keyword spotting), before the
working memory of the planner shared its bytes with the prepared
parameters. The board has not run the smaller graph blocks of the table
above. The contexts differ from it where CMSIS-NN's DSP
kernels ask
for other scratch sizes than its portable C code (keyword spotting,
visual wake words). The single-operator cases of `testdata/ops/` are
received into the same RAM with their model: the largest model is 7648
bytes, the largest arena 4352 bytes, and the deepest stack over every
golden case is 10500 bytes of the 24576 on the board (8444 under
emulation).

Measured on 2026-11-10, with the change that added `hardware/`, on top
of commit `d98b750`, on a Linux aarch64 host with rustc 1.99.1,
`arm-none-eabi-gcc` 14.2.1 and Unicorn 2.1.4: the sizes with `mise run
build-hardware-nano33ble` (and `cargo build --release --target
thumbv7em-none-eabihf -p nanoglia-hardware-nano33ble` for the image
without model); the RAM with `mise run test-hardware`, from
`hardware/target/results/emulated.json` (fields `inputs_bytes`,
`graph_bytes`, `context_bytes`, `arena_used`, `stack_peak`). The stack
is measured by painting it. The board's column comes from one Arduino
Nano 33 BLE, on 2026-11-10, running the two images CI built at commit
`2fd26df`: `stack_peak` and the other fields of
`hardware/results/nano33ble/nano33ble-repeat-5.json`, printed by
`python3 -I hardware/results/nano33ble/summarize.py
hardware/results/nano33ble/nano33ble-repeat-5.json`
([the results](../../hardware/results/nano33ble/README.md)). The sizes
of the images are those of the build above, not of CI's.
