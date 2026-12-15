# Errors

Every fallible function of nanoglia returns `nanoglia::Result<T>`, whose
error is `nanoglia::Error` (defined in `nanoglia-core`, re-exported by
`nanoglia`):

```rust
pub struct Error {
    pub code: ErrorCode,
    pub detail: Detail,
}
```

`Error` is `Copy`, `PartialEq`, `Eq`, `Hash` and `Debug`, never allocates, and
implements `Display` and `core::error::Error`. `Display` prints the code,
then the detail when there is one: `too large: OutOfMemory { requested:
16160 }`. With feature `defmt`, `Error`, `ErrorCode` and `Detail`
implement `defmt::Format`.

## ErrorCode

The category of the error. The variants are those of the `error-code`
enum of [wasi-nn](https://github.com/WebAssembly/wasi-nn), so a wasi-nn
host built on nanoglia can forward them unchanged. `ErrorCode` is
`Copy`, `Eq` and `Hash`; its `Display` text is in the last column.

| Variant | Meaning | `Display` |
| --- | --- | --- |
| `InvalidArgument` | The caller passed an invalid argument (wrong tensor index, type, shape or size), or a constant buffer is misaligned. | invalid argument |
| `InvalidEncoding` | The bytes are not a valid model of the requested encoding. | invalid encoding |
| `Timeout` | An operation, typically on an accelerator, timed out. Not returned yet. | timeout |
| `RuntimeError` | A kernel library failed while computing. | runtime error |
| `UnsupportedOperation` | The model uses an operator, type or structure no enabled backend supports. | unsupported operation |
| `TooLarge` | The allocator could not provide the memory the graph or context needs. | too large |
| `NotFound` | No input or output has the requested name. | not found |
| `Security` | The operation is not allowed, or a hardware feature cannot be accessed. Not returned yet. | security |
| `Unknown` | Unspecified failure (an internal inconsistency). | unknown |

## Detail

The precise reason, with the indices that locate it in the model.
`Detail` is `Copy`, `Eq` and `Hash`, and `#[non_exhaustive]`: match it
with a `_` arm.

| Variant | Usual code | Meaning |
| --- | --- | --- |
| `None` | any | No further detail. |
| `MalformedModel { offset }` | `InvalidEncoding` | The model failed verification at this byte offset (0 for errors in the dataflow of the graph, and for a `STABLEHLO_COMPOSITE` operator whose decomposition calls itself or the entry subgraph, or has another number of inputs or outputs than the operator). The reader refuses a composite operator without composite options, an omitted operator output and a `-1` in the inputs or outputs of a subgraph at their byte offset. |
| `UnsupportedSchema { version }` | `UnsupportedOperation` | The TFLite schema version is not 3. |
| `UnknownEncoding` | `InvalidEncoding` | The bytes do not carry the `TFL3` identifier. |
| `UnsupportedStructure` | `UnsupportedOperation` | Several subgraphs and no single signature to select one (or no subgraph), variable tensors, more than 16 inputs or 8 outputs on an operator, more than `u32::MAX` operators or tensors, or a `STABLEHLO_COMPOSITE` operator that cannot be inlined: nested deeper than 4, beyond the inlining budget, with tensor ids above `i32::MAX`, with an omitted input, or whose decomposition inputs and outputs differ from its tensors ([conditions](supported-operators.md#composite-operators)). |
| `Misaligned { tensor }` | `InvalidArgument` | A constant buffer is not aligned for its element type. `tensor` is `u32::MAX` when the buffer is not a tensor of the model (a typed view, the scratch buffer). |
| `UnsupportedOp { op_index, opcode }` | `UnsupportedOperation` | No backend supports this operator with these parameters; `opcode` is the TFLite builtin code (`32` for a custom operator). |
| `UnsupportedType { tensor }` | `UnsupportedOperation` or `InvalidArgument` | The model reader cannot represent the tensor, a kernel rejects the tensor type or its quantization parameters, or a typed view was asked for the wrong element type. |
| `ShapeMismatch { tensor }` | `UnsupportedOperation` or `InvalidArgument` | A tensor has a dynamic shape, or not the shape an operator expects. |
| `SizeMismatch { expected, actual }` | `InvalidArgument` | A buffer does not have the expected size, in bytes. |
| `IndexOutOfRange { index }` | `InvalidArgument` | An input, output, tensor, operator or subgraph index is out of range, or a `GATHER` or `EMBEDDING_LOOKUP` index read while computing (`index` is then its position in the indices tensor). |
| `InvalidState { pair }` | `InvalidArgument` | The state at position `pair` of `LoadOptions::states` pairs a constant tensor, tensors of different types, shapes or quantization, a tensor of another state, an output that is a graph input other than the input of its pair, or an input that is also another graph output (unless the output of its pair is the input itself). |
| `OutOfMemory { requested }` | `TooLarge` | The allocator refused an allocation of `requested` bytes (`usize::MAX` when a size computation overflowed). |
| `TensorNotFound` | `NotFound` | No input or output has the requested name. |
| `Interrupted { op_index }` | `Timeout` | An `Observer` returned `ControlFlow::Break` before operator `op_index`, which did not run. |
| `Backend { backend, status }` | `RuntimeError` | A C kernel library returned a failure status (`backend` is `"cmsis-nn"`). |

## Which function returns what

### Loading: `Graph::load`, `load_in`, `load_with`, `load_with_options`, and `MemoryRequirements::compute`, `compute_in`, `compute_with`, `compute_with_options`

| Error | When | What to do |
| --- | --- | --- |
| `InvalidArgument` / `None` | `builders` does not hold exactly one buffer. | Pass `&[model_bytes]`. |
| `InvalidEncoding` / `UnknownEncoding` | Not a TFLite flatbuffer (with `Encoding::Autodetect` or `Encoding::TensorFlowLite`). | Check that you pass the `.tflite` file. |
| `InvalidEncoding` / `MalformedModel` | The flatbuffer is truncated or corrupted, or the graph consumes a tensor before producing it, produces it twice, or writes a constant. A tensor without elements (a dimension of 0) that an operator reads and no operator produces is accepted: it needs no data, and the kernels see an activation without elements. | Re-export the model; compare the bytes with the file. |
| `UnsupportedOperation` / `UnsupportedSchema` | Schema version other than 3. | Convert with a current LiteRT converter. |
| `UnsupportedOperation` / `UnsupportedStructure` | See the table above. | Name the signature to load (`LoadOptions::with_signature`) if the model has several subgraphs. Export a model without state (no control flow, no variables). |
| `NotFound` / `None` | No signature of the model has the key of `LoadOptions::with_signature`. | Use a key that the model has: `nanoglia check` lists them. |
| `UnsupportedOperation` / `UnsupportedType` | A tensor type nanoglia cannot represent (string, complex, resource...), rank above 6, sparse tensor, data in an external file, non-affine quantization. | Change the export. |
| `UnsupportedOperation` / `UnsupportedOp` | No backend claims operator `op_index`. The operator, types, shapes, quantization parameters or options are outside [Supported operators](supported-operators.md), or a required [Cargo feature](features.md) is off. For example, a quantized operator refuses a zero point outside the range of the tensor type. Option values the reader does not know give the same error. | Check the matrix. Enable the feature or change the model. |
| `UnsupportedOperation` / `ShapeMismatch` | An activation tensor has a dynamic (negative) dimension. | Export with static shapes. |
| `UnsupportedOperation` / `None` | `Target::Npu` and no operator runs on an NPU backend. | Use `Target::Auto` or `Target::Cpu`. |
| `InvalidArgument` / `IndexOutOfRange` | An index of `LoadOptions::pinned_inputs` is not below the number of inputs (`index` is that index, saturated at `u32::MAX`). | Pin only inputs of the model (`Graph::input_count`). |
| `InvalidArgument` / `IndexOutOfRange` | The input of a pair of `LoadOptions::states` is not below the number of inputs, or its output not below the number of outputs (`index` is that index, saturated at `u32::MAX`). The pairs are checked in order, after the pinned inputs. | Pair inputs and outputs of the model (`Graph::input_count`, `Graph::output_count`). |
| `InvalidArgument` / `InvalidState { pair }` | The pair at position `pair` of `LoadOptions::states` cannot hold a state (see the table above). | Pair an input and an output of the same type, shape and quantization, each tensor in one pair ([Memory](memory.md#states)). `nanoglia check --states` reports the refused pair with the names of its input and output. |
| `InvalidArgument` / `Misaligned` | A constant buffer of the model is not aligned for its type. | Place the model bytes on a 16-byte boundary ([Memory](memory.md#model-bytes)). |
| `TooLarge` / `OutOfMemory` | The allocator refused the graph block (`load*`) or the planner's working memory (`compute*`). | Give a larger arena ([Size the memory](../how-to-guides/size-memory.md)). |

A kernel's `prepare` can also fail while loading (for example
`InvalidArgument` / `SizeMismatch` when a bias buffer is shorter than its
shape says). `MemoryRequirements::compute*` does not run `prepare`, so only
`load*` reports these.

Loading selects and plans the kernels several times. A backend of your
own that selects or plans differently in a later pass (a kernel asking
for more scratch memory or more parameter bytes than in the first pass,
or declaring another in-place pair than when the memory was planned, so
that an output would share memory with an input or an output that is not
its pair) makes `load*` fail with `Unknown` / `None`. Only `load*` finds
the second case: `MemoryRequirements` and `ModelReport::check` do not
prepare the kernels, so they can report success for such a backend.
`select` and `plan` must be deterministic.

### Checking: `ModelReport::check`, `check_in`, `check_with`, `check_with_options`

A check returns an error only when it cannot list the operators; the
closure is not called then. A model that parses but does not run is not
an error of the check: the reasons are in the report.

| Where | Error | When |
| --- | --- | --- |
| returned by `check*` | `InvalidArgument` / `None`; `InvalidEncoding` / `UnknownEncoding`, `MalformedModel`; `UnsupportedOperation` / `UnsupportedSchema` | As for loading: the bytes are not one verified TFLite model. |
| returned by `check*` | `UnsupportedOperation` / `UnsupportedStructure` | The model has several subgraphs and no single signature to select one, or no subgraph. |
| returned by `check_with_options` | `NotFound` / `None` | No signature of the model has the key of `LoadOptions::with_signature`. |
| returned by `check*` | `TooLarge` / `OutOfMemory { requested }` | The allocator refused the working memory, `requested` bytes ([Memory](memory.md#the-contract)). |
| `OperatorReport::kernel` | `UnsupportedOperation` / `UnsupportedOp`, `UnsupportedType`, `UnsupportedStructure` (a variable tensor, more than 16 inputs or 8 outputs, a composite operator that cannot be inlined); `InvalidEncoding` / `MalformedModel` (a composite operator whose decomposition calls itself or the entry subgraph, or does not match its counts) | The error loading returns for this operator, as in the table above. An operator whose options cannot be decoded is still described (code, version, tensors). |
| `OperatorReport::kernel` | any | The kernel selected for the operator refused it in `plan` or `prepare`. |
| `OperatorReport::input`, `output` | `InvalidArgument` / `IndexOutOfRange` | `i` is not below `input_count()` / `output_count()`. An omitted optional input is `Ok(None)`. |
| `OperatorReport::input`, `output` | `UnsupportedOperation` / `UnsupportedType` | The tensor cannot be represented (see loading). |
| `ModelReport::memory` | as loading | The error `Graph::load_with_options` returns for the model with the same registry, target and options, given enough memory: the error of the first operator without a kernel, or one that belongs to the whole model (`Misaligned`, `MalformedModel` for a graph that consumes a tensor before producing it, `ShapeMismatch` for a dynamic dimension, `None` for `Target::Npu` without an NPU operator), or else the error of the first kernel that failed in `prepare`. |

`crates/nanoglia/tests/check.rs` damages every byte of a small model in
turn and checks that `ModelReport::memory` and `Graph::load_in` agree on
each.

### Creating a context: `Graph::init_execution_context`, `init_execution_context_in`

| Error | When |
| --- | --- |
| `TooLarge` / `OutOfMemory { requested }` | The allocator could not provide `context_bytes()` bytes. |

### Graph queries

| Function | Error |
| --- | --- |
| `Graph::input`, `Graph::output` | `InvalidArgument` / `IndexOutOfRange` |
| `Graph::input_index`, `Graph::output_index` | `NotFound` / `TensorNotFound` |

### Execution context

| Function | Error | When |
| --- | --- | --- |
| `input_mut` | `InvalidArgument` / `IndexOutOfRange` | No such input, or the input is not an activation (a constant or unused tensor). |
| `set_input` | as `input_mut`, and `InvalidArgument` / `SizeMismatch` | The data length differs from the tensor size in bytes. |
| `output` | `InvalidArgument` / `IndexOutOfRange` | No such output. |
| `output_by_name` | `NotFound` / `TensorNotFound` | No output has this name. |
| `compute`, `compute_with` | `RuntimeError` / `Backend` | CMSIS-NN returned a failure status. |
| `compute`, `compute_with` | `InvalidArgument` / `IndexOutOfRange` | A `GATHER` index computed by the model is negative or not below the size of the gathered axis, or an `EMBEDDING_LOOKUP` index is negative or not below the number of rows of the table (as in TFLite); `index` is its position in the indices tensor. |
| `compute`, `compute_with` | `InvalidArgument` / `None` | An int8 `RSQRT` input is below its zero point (a negative value), or an int32 `DIV` denominator is zero, as TFLite fails; nothing is written then. |
| `compute`, `compute_with` | `InvalidArgument` / `SizeMismatch`, `Misaligned` | A kernel found buffers that do not match its prepared parameters. This does not happen with buffers laid out by `Graph`. |
| `compute`, `compute_with` | `Unknown` / `None` | The output of a state in copy mode and its state buffer overlap or are not in the arena, so the copy that ends the inference is not possible. This does not happen with the memory plan that `Graph` makes. |
| `compute`, `compute_with` | any | A kernel of your own failed. `compute_with` passes the error to `Observer::after`, then returns it. |
| `compute_with`, `step_with`, `compute_async_with` | `Timeout` / `Interrupted` | The observer stopped the computation ([Run long inferences](../how-to-guides/run-long-inferences.md)). |
| `step`, `step_with`, `compute_async*` | as `compute` | The same errors as `compute`, for the operator that ran; the inference is then abandoned. |

### Observed operators: `OpInfo`

| Function | Error | When |
| --- | --- | --- |
| `OpInfo::input`, `OpInfo::output` | `InvalidArgument` / `IndexOutOfRange` | `i` is not below `input_count()` / `output_count()`. |
| `OpInfo::input` | `NotFound` / `TensorNotFound` | The input is an omitted optional input. |
| `OpInfo::opcode` | as `Graph::load` | Never on a loaded graph: loading decoded every operator from the same bytes. |

### Tensor views: `TensorRef::as_slice`, `TensorMut::as_mut_slice`

| Error | When |
| --- | --- |
| `InvalidArgument` / `UnsupportedType { tensor }` | The Rust element type does not match the tensor's `DataType` (for example `as_slice::<f32>()` on an int8 output). |
| `InvalidArgument` / `Misaligned { tensor: u32::MAX }` | The bytes are not aligned for the element type. Arena tensors are always 16-byte aligned. |

## Handling errors

```rust
use nanoglia::{Detail, ErrorCode};

match nanoglia::Graph::load(&[model], nanoglia::Encoding::Autodetect, nanoglia::Target::Auto) {
    Ok(graph) => { /* ... */ }
    Err(e) if e.code == ErrorCode::UnsupportedOperation => {
        if let Detail::UnsupportedOp { op_index, opcode } = e.detail {
            // Report which operator of the model is not supported.
        }
    }
    Err(e) => { /* `e` implements Display */ }
}
```

## In the C API

The functions of `nanoglia-c` return a `nanoglia_status`:
`NANOGLIA_STATUS_OK` (0), then one value per `ErrorCode`, in the order
of the `ErrorCode` table (`NANOGLIA_STATUS_INVALID_ARGUMENT` = 1 to
`NANOGLIA_STATUS_UNKNOWN` = 9). The C API adds its own
`NANOGLIA_STATUS_INVALID_ARGUMENT` cases: a null pointer, a handle that
is not a live one, and a model that does not start on a 16-byte
boundary. A `nanoglia_error` carries the `Detail` as a `nanoglia_detail`
value (`NANOGLIA_DETAIL_NONE` = 0 to `NANOGLIA_DETAIL_BACKEND` = 14, in the
order of the `Detail` table without `InvalidState`; `UnsupportedOp` is
`NANOGLIA_DETAIL_UNSUPPORTED_OPERATOR`). `InvalidState` is
`NANOGLIA_DETAIL_INVALID_STATE` = 15, and its `pair` is the `index` field.
`NANOGLIA_DETAIL_UNKNOWN` = -1 stands for a detail the C API does not know;
its value does not change when details are added.
The fields are `index`, `code`, `size`, `actual` and `backend`. See
[Use nanoglia from C](../how-to-guides/use-from-c.md#errors).
