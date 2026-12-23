# Supported operators

Every TFLite builtin operator nanoglia runs, for which tensor types, on
which backend, and under which conditions. The conditions come from the
`select` and `plan` functions of the backends
(`crates/nanoglia-esp-nn/src/*.rs`, `crates/nanoglia-cmsis-nn/src/*.rs`
and `crates/nanoglia-kernels/src/*.rs`): an operator that does not meet them
is not claimed, and loading fails with `Detail::UnsupportedOp`
([Errors](errors.md)).

To know what a given model gets, operator by operator, run `nanoglia
check` on it
([Check whether a model runs](../how-to-guides/check-whether-a-model-runs.md)).

## How a kernel is chosen

`Graph::load_in` asks the backends of the registry in order, operator by
operator; the first backend whose `select` returns a kernel wins. The
default registry (`Registry::default()`) holds, in this order:

1. `esp-nn` (feature `esp-nn`, off by default): ESP-NN v1.4.2, with its
   optimized kernels on the ESP32-S3 and its ANSI C kernels elsewhere
   (see [ESP-NN](#esp-nn) below).
2. `cmsis-nn` (feature `cmsis-nn`): CMSIS-NN v8.1.0, with the DSP or
   Helium code paths on Arm Cortex-M and its portable C code on every
   other target.
3. `rust` (feature `kernels`): pure Rust kernels.

Inside the `rust` backend, a few operators have several kernels, tried
in the order of the tables below. `Graph::kernel_name(index)` returns the
name of the kernel chosen for an operator (the names are in the tables).

Which kernels exist also depends on the Cargo features
([Cargo features](features.md)):

- every operator has a feature of its own, its name in lower case with
  dashes after `op-`: `op-conv-2d` for `CONV_2D`, `op-padv2` for
  `PADV2` (`BuiltinOp::feature()`; the list is in
  [Operator features](features.md#operator-features)). They are all on
  by default (`all-ops`). Without the feature of an operator, none of
  the three backends claims it, whatever its types. One exception:
  `op-stablehlo-composite` holds only the fused kernels of composites
  and the code that selects them, and loading inlines a composite
  without it ([Composite operators](#composite-operators));
- kernels marked *float* also need feature `float`, kernels marked
  *int16* feature `int16` (the Feature column of the tables below).

## Conditions shared by all kernels

- One subgraph runs: the only subgraph of the model, or the entry
  subgraph of a signature (`LoadOptions::with_signature`; a model with
  several subgraphs and one signature loads that signature).
  `STABLEHLO_COMPOSITE` operators are replaced by the operators of their
  decomposition subgraphs, or run with a fused kernel
  ([Composite operators](#composite-operators)).
  Other operators that call a subgraph, such as `WHILE` and `IF`, have no
  kernel. No variable tensors, at most 16 inputs and 8
  outputs per operator, static shapes of rank 6 at most. Element counts
  must fit an `i32`, as in TFLite.
- Quantized activations use per-tensor quantization with a finite,
  positive scale. The zero point must fit the tensor's element type.
  Int16 activations use zero point 0 (the 16x8 scheme of TFLite).
  `QUANTIZE` also accepts other in-range int16 zero points for
  conversions between different types.
- Quantized weights are symmetric (zero point 0), quantized per tensor or
  per output channel, with finite, non-negative scales.
- The scales of a quantized operator must give requantization multipliers
  with a shift from -31 to 30 (`MEAN` checks the shift after it folds the
  element count into the multiplier). For every operator except `MEAN`, a
  ratio of scales of 2^30 or more has a larger shift: no kernel runs the
  operator (`Detail::UnsupportedOp` or
  `Detail::UnsupportedType`). TFLite does not check this, and its
  reference kernel then shifts an `int32_t` by 31 bits or more. The shift
  -31 (a ratio from 2^-32 to 2^-31) is correct in the C kernels of
  CMSIS-NN and ESP-NN only because the compilers wrap `(1 << 31) - 1`,
  which is undefined in C
  ([issue #140](https://github.com/AlixANNERAUD/nanoglia/issues/140)).
- A window of `CONV_2D`, `DEPTHWISE_CONV_2D` and the pooling operators
  (float kernels) must have the coordinates it reads in an `i32`:
  `(output size - 1) * stride + (filter size - 1) * dilation` along each
  axis, at most 2147483647. A model with `SAME` padding and a very large
  dilation or filter size has no kernel (`Detail::ShapeMismatch`).
- Fused activations of the quantized and float kernels: `NONE`, `RELU`,
  `RELU6`, `RELU_N1_TO_1`. Other fused activations (`TANH`, `SIGN_BIT`)
  are refused.
- Constant buffers must be aligned for their element type in memory
  (`Detail::Misaligned` otherwise); a model placed on a 16-byte boundary
  meets this, see [Memory](memory.md#model-bytes).

## Composite operators

A `STABLEHLO_COMPOSITE` operator (builtin code 206) names an operation,
such as `odml.rms_norm` or `odml.scaled_dot_product_attention` in models
exported with litert-torch, and calls its decomposition subgraph: the
inputs of the subgraph receive the inputs of the operator in order, and
its outputs give the outputs of the operator. LiteRT's reference kernel
runs this subgraph. nanoglia replaces the operator by the operators of
the subgraph when it loads the model, recursively, and runs them with
the kernels of the table below. The result is the same as LiteRT's: the
same operators in the same order. A composite whose decomposition is one
that loading recognizes runs with one fused kernel instead
([Fused composites](#fused-composites)). No kernel is selected by the
name of the composite, and the attributes of the operator are not read
(the reference kernel does not read them either). These golden cases pin
this result against LiteRT ([Test data](../../testdata/README.md)). The
eight `composite_sdpa_*` cases run fused, and `golden.rs` runs them again
inlined. `composite_rms_norm_f32` and `composite_attention_unrecognized_f32`
run inlined:

- `composite_rms_norm_f32`;
- `composite_sdpa_decode_gqa_f32`;
- `composite_sdpa_prefill_f32`;
- `composite_sdpa_all_masked_f32`;
- `composite_sdpa_batched_f32` (two batches, a mask of rank 2);
- `composite_sdpa_multi_head_f32` (as many key and value heads as query
  heads);
- `composite_sdpa_nested_f32` (two attentions in the decomposition of
  another composite);
- `composite_sdpa_other_constants_f32` (an `int64` shape of
  `BROADCAST_TO`, a scale of shape `[1]`, a mask of rank 3);
- `composite_sdpa_vector_mask_f32` (a mask of rank 1);
- `composite_attention_unrecognized_f32` (the `MUL` of the key after its
  `TRANSPOSE`: the same values, a decomposition that loading does not
  recognize).

The `odml.scaled_dot_product_attention` cases have the structure of
the decompositions that litert-torch 0.10.0 writes, with shapes of their
own. The decode decomposition (19 operators) is the one in
`testdata/language-model`. The prefill decomposition (21 operators) is
observed in an export of the same configuration with a prefill length of 5,
which is not committed.

Each call is a separate instance: the tensors of the decomposition get
new indices in the graph, after those of the entry subgraph (the memory
planner reuses their memory as for any tensor), and its constants are
read from the model bytes, never copied. `OperatorReport::composite`
names the innermost composite an operator comes from, and
`nanoglia check` shows it as `MUL v1 in odml.rms_norm`. Operator
indices (`OperatorReport::index`, `OpInfo::index`,
`Graph::kernel_name`, `Detail::UnsupportedOp`) count the operators of
the inlined graph in execution order. A fused composite is one operator
of this graph, the `STABLEHLO_COMPOSITE` operator itself.

The reader refuses the whole model, with `MalformedModel` at the byte
offset of the fault, if a `STABLEHLO_COMPOSITE` operator has no
`StableHLOCompositeOptions` or names a subgraph that the model does not
have, if an operator has an omitted output (`-1`), or if a subgraph has
`-1` in its list of inputs or outputs. Loading then checks each
composite operator, in this order (the last condition for each input,
then for each output, in turn):

- a decomposition does not call itself, directly or through other
  decompositions, nor the entry subgraph; `MalformedModel` otherwise,
  also for a cycle longer than the depth limit below;
- at most 4 nested composite operators (a composite operator of the
  entry subgraph is at depth 1); `UnsupportedStructure` otherwise;
- the operator has at most 16 inputs and 8 outputs;
  `UnsupportedStructure` otherwise;
- the decomposition has as many inputs and outputs as the operator;
  `MalformedModel` otherwise;
- inlining adds at most 65,535 units to the graph (see below);
  `UnsupportedStructure` otherwise;
- the tensor ids of the inlined graph, up to the end of this instance,
  are at most 2,147,483,647 (`i32::MAX`, as tensor indices in the
  model); `UnsupportedStructure` otherwise;
- no input of the operator is omitted (`-1`); each input and output of
  the decomposition appears once in its lists, is not a constant nor a
  variable, and has the type, shape and quantization of the tensor of
  the operator at the same position; `UnsupportedStructure` otherwise.

These two `MalformedModel` errors have the offset 0.

The budget bounds the cost of loading a model whose decompositions call
each other many times. Each instance counts 1 unit, plus 1 unit for each
operator and for each tensor of its subgraph. The inlined graph thus has
at most 65,535 operators and tensors more than the entry subgraph.
Loading walks the inlined graph a few times, each walk linear in its
size. In the graph block
([What the blocks hold](memory.md#what-the-blocks-hold)), each
additional tensor takes 12 bytes (its location), plus 20 bytes of planner
working memory that share their bytes with the prepared parameters, and
each additional operator takes 32 bytes on a
64-bit target (24 on a 32-bit one) plus 4 bytes for each of its inputs
and outputs, plus its prepared parameters. Each instance takes 8 bytes
and each run of consecutive operators of one subgraph 12 bytes. The
activations of the decompositions take context memory as any other
activation.

`ModelReport` reports a composite operator that does not meet a
condition of loading (the list above) as an operator without a kernel,
with the reason, and skips its decomposition. A refusal of the reader
fails the whole model: `ModelReport` returns the `MalformedModel` error
and reports no operator.

An input of the decomposition is the tensor of the operator, not a copy
of it. LiteRT copies the tensors of the operator into the inputs of the
subgraph, so an operator of the decomposition that writes to one of its
inputs leaves the tensor of the caller unchanged. In nanoglia, this
write produces the tensor of the caller a second time. Loading refuses
the model with `MalformedModel` (offset 0), as for any tensor that is
produced twice. `ModelReport` reports the operators with their kernels
and gives this error in `ModelReport::memory`.

### Fused composites

Loading first checks a composite operator as for inlining (the list
above). If inlining accepts it, loading reads its decomposition subgraph
and compares it with the operations that it recognizes. If the
decomposition is one of them, and a backend of the registry selects and
plans a kernel for the operator with the options
`OpOptions::FusedComposite`, the operator runs with this kernel: it is
one operator of the inlined graph, and its decomposition is not entered.
It uses the units of the inlining budget that its instance would use,
so the same composites fit the budget with and without fusion.
Otherwise loading inlines it. Loading recognizes no decomposition that
it would refuse once inlined, for its structure, its types or the size
of a tensor. Two differences remain. The memory planner refuses an
arena of more than `u32::MAX` bytes, and the tensors of an inlined
decomposition can make the arena that large where the fused operator
does not. Fusion does not need the features of the operators of the
decomposition ([Features](features.md)). The fused kernel computes the same bytes
as the decomposition. The tests compare the payloads of NaN results only
on the targets that run them, the host and `wasm32-wasip1`: Rust does not
guarantee these payloads.

`LoadOptions::without_fusion()` inlines every composite. In C, set
`forbid_fusion` in `nanoglia_load_options`. `nanoglia check` has the option
`--without-fusion`, and shows a fused operator as `STABLEHLO_COMPOSITE v1
fused <name of the composite>`, with ` in <name of the outer composite>` added
when an inlined composite holds it. Compute the
sizes with the same options (`MemoryRequirements::compute_with_options`,
`ModelReport::check_with_options`). Fusion changes the number of
operators, their indices and the memory, and these depend on the
registry and on its features: a registry without the fused kernel, or a
build without `op-stablehlo-composite` or `float`, inlines the composite.

Loading recognizes one operation: `odml.scaled_dot_product_attention`
as litert-torch 0.10.0 writes it, run by `rust/attention_f32` (features
`op-stablehlo-composite` and `float`). It reads the decomposition by
dataflow, not by operator index, and ignores the name, the attributes
and the version of the composite. With `B` the batch, `T` the query
length, `H` the query heads, `S` the key length, `K` the key heads and
`D` the head size,
the decomposition must have these properties, or loading inlines it:

- 4 inputs, the query `[B, T, H, D]`, the key and the value `[B, S, K,
  D]` with `H` a multiple of `K`, and the mask, of rank 1 to 4; 1
  output, of the shape of the query; all `f32`, not quantized; at most
  64 tensors, each readable, and each constant aligned for its type;
- these steps, each once, with each activation read by one operator:
  `TRANSPOSE` `[0, 2, 1, 3]` of the key and of the value; `RESHAPE` to
  `[B, K, 1, S, D]` and `BROADCAST_TO` `[B, K, H / K, S, D]` of each;
  `RESHAPE` of the key to `[B, H, S, D]`; `MUL` of the key by a constant;
  `TRANSPOSE` `[0, 1, 3, 2]`; `RESHAPE` to `[B * H, D, S]`; `MUL` of the
  query by a constant, then `RESHAPE` to `[B * H, T, D]` (`T` or `H` is
  1) or `TRANSPOSE` `[0, 2, 1, 3]` and `RESHAPE`; `BATCH_MATMUL` of the
  query and the key; `ADD` of the mask; `SOFTMAX`; `RESHAPE` to `[B * H,
  T, S]`; `RESHAPE` of the value to `[B * H, S, D]`; `BATCH_MATMUL`;
  `RESHAPE` to the output shape (`T` or `H` is 1) or to `[B, H, T, D]`
  and `TRANSPOSE` `[0, 2, 1, 3]`;
- each permutation of `TRANSPOSE` and shape of `BROADCAST_TO` is a
  constant vector (`int32`, or `int32` or `int64` for `BROADCAST_TO`); the
  shape input of a `RESHAPE` is omitted or constant; no constant is a
  variable;
- every tensor that a step makes is `f32`, not quantized, not constant,
  not a variable, with the shape of its step, and at most `u32::MAX`
  bytes, the limit of loading for one tensor (the largest have
  `B * H * T * S` or `B * H * S * D` elements);
- each `MUL` reads the tensor first and a constant `f32` scalar second,
  and `ADD` the scores first and the mask second, as the export writes
  them. `MUL` and `ADD` have no fused activation, `BATCH_MATMUL` no
  adjoint. The kernel takes the two constants and the `beta` of
  `SOFTMAX` from the decomposition;
- each axis of the mask is 1 or the axis of the scores `[B * H, T, S]`,
  aligned from the last axis, and a mask of rank 4 has 1 on its first
  axis. With several batches, the mask is 1 on the axis of the heads
  too: `ADD` reads it for `B * H` heads, the kernel for `H` heads.

## Matrix

"int8" means int8 activations and, for operators with weights, int8
weights and int32 bias. "16x8" means int16 activations, int8 weights and
int64 bias.

| Operator | Types | Backend: kernel | Feature |
| --- | --- | --- | --- |
| `CONV_2D` | int8 | `cmsis-nn/conv2d_s8` | — |
| | 16x8, constant bias, bounded accumulators | `cmsis-nn/conv2d_s16` | int16 |
| | f32 | `rust/conv_2d_f32` | float |
| `TRANSPOSE_CONV` | int8, configurations CMSIS-NN computes exactly | `cmsis-nn/transpose_conv_s8` | — |
| | int8, otherwise | `rust/transpose_conv_s8` | — |
| | f32 | `rust/transpose_conv_f32` | float |
| `DEPTHWISE_CONV_2D` | int8 | `cmsis-nn/depthwise_conv2d_s8` | — |
| | 16x8, constant bias, bounded accumulators | `cmsis-nn/depthwise_conv2d_s16` | int16 |
| | f32 | `rust/depthwise_conv_2d_f32` | float |
| `FULLY_CONNECTED` | int8 | `cmsis-nn/fully_connected_s8` | — |
| | 16x8, per-tensor weights, small shift, constant bias, bounded accumulators | `cmsis-nn/fully_connected_s16` | int16 |
| | 16x8, otherwise | `rust/fully_connected_16x8` | int16 |
| | f32 | `rust/fully_connected_f32` | float |
| | f32 activations, int8 weights (hybrid) | `rust/fully_connected_hybrid` | float |
| `AVERAGE_POOL_2D` | int8 | `cmsis-nn/average_pool2d_s8` | — |
| | int16 | `cmsis-nn/average_pool2d_s16` | int16 |
| | f32 | `rust/pool_f32` | float |
| `MAX_POOL_2D` | int8 | `cmsis-nn/max_pool2d_s8` | — |
| | int16 | `cmsis-nn/max_pool2d_s16` | int16 |
| | f32 | `rust/pool_f32` | float |
| `SOFTMAX` | int8 | `cmsis-nn/softmax_s8` | — |
| | int16 | `rust/softmax_i16` | int16 |
| | f32 | `rust/softmax_f32` | float |
| `ADD`, `MUL` | int8, same shapes | `cmsis-nn/add_s8`, `cmsis-nn/mul_s8` | — |
| | int16, same shapes | `cmsis-nn/add_s16`, `cmsis-nn/mul_s16` | int16 |
| | int8, int16, broadcasting | `rust/binary_q` | — |
| | f32 | `rust/binary` | — |
| `SUB` | int8, int16 | `rust/binary_q` | — |
| | f32 | `rust/binary` | — |
| `MAXIMUM`, `MINIMUM` | int8, same shapes or one single value, rank ≤ 4 | `cmsis-nn/maximum_s8`, `cmsis-nn/minimum_s8` | — |
| | f32, int8, uint8, int16, int32, int64 | `rust/binary` | — |
| `PAD`, `PADV2` | int8, rank 1 to 4 | `cmsis-nn/pad_s8` | — |
| | any whole-byte type | `rust/pad` | — |
| `RESHAPE`, `SQUEEZE`, `EXPAND_DIMS` | any type | `rust/reshape` | — |
| `CONCATENATION` | any whole-byte type | `rust/concatenation` | — |
| `TRANSPOSE` | any type of 1, 2, 4 or 8 bytes | `rust/transpose` | — |
| `SLICE` | any type of 1, 2, 4 or 8 bytes | `rust/slice` | — |
| `STRIDED_SLICE` | any type of 1, 2, 4 or 8 bytes | `rust/strided_slice` | — |
| `BROADCAST_TO` | any type of 1, 2, 4 or 8 bytes | `rust/broadcast_to` | — |
| `DYNAMIC_UPDATE_SLICE` | any type of 1, 2, 4 or 8 bytes | `rust/dynamic_update_slice` | - |
| `GATHER` | f32, f16, bf16, int8, uint8, int16, int32, int64, bool | `rust/gather` | — |
| `EMBEDDING_LOOKUP` | any type of 1, 2, 4 or 8 bytes, same type for the table and the output | `rust/embedding_lookup` | — |
| | int8, uint8 table → f32 (hybrid) | `rust/embedding_lookup_hybrid` | float |
| `SPLIT`, `SPLIT_V` | f32, int8, uint8, int16, int32, int64 | `rust/split` | — |
| `ARG_MAX`, `ARG_MIN` | f32, int8, uint8, int16, int32, bool → int32, int64 | `rust/arg_min_max` | — |
| `RESIZE_NEAREST_NEIGHBOR` | f32, int8, uint8, int16, int32, bool | `rust/resize_nearest_neighbor` | — |
| `RESIZE_BILINEAR` | f32 | `rust/resize_bilinear_f32` | float |
| | int8, uint8, int16 | `rust/resize_bilinear_q` | — |
| `QUANTIZE` | f32 → int8, uint8, int16 | `rust/quantize` | — |
| | int8, uint8 → int8, uint8, int16; int16 → int8, int16; int32 → int8, int16 | `rust/requantize` | — |
| `DEQUANTIZE` | int8, uint8, int16, f16 → f32 | `rust/dequantize` | — |
| `MEAN` | f32, int8, uint8, int16 | `rust/mean` | — |
| `SUM` | f32, int8, uint8, int16, int32, int64 | `rust/sum` | — |
| `REDUCE_MAX`, `REDUCE_MIN` | f32, int8, uint8, int16, int32, int64 | `rust/reduce_min_max` | — |
| `PACK` | f32, int8, uint8, int16, int32, uint32, int64 | `rust/pack` | — |
| `UNPACK` | f32, f16, bf16, int8, uint8, int16, int32, bool | `rust/unpack` | — |
| `SPACE_TO_DEPTH` | f32, int8, uint8, int32, int64 | `rust/space_to_depth` | — |
| `DEPTH_TO_SPACE` | f32, int8, uint8, int32, int64 | `rust/depth_to_space` | — |
| `SPACE_TO_BATCH_ND` | f32, int8, uint8, int16, int32, int64 | `rust/space_to_batch_nd` | — |
| `BATCH_TO_SPACE_ND` | f32, int8, uint8, int16, int32, int64 | `rust/batch_to_space_nd` | — |
| `PRELU` | f32 | `rust/prelu_f32` | float |
| | int8, uint8, int16 (int8 `alpha`) | `rust/prelu_q` | — |
| `ABS`, `NEG`, `SQRT`, `RSQRT`, `EXP`, `LOG`, `SIN`, `COS` | f32 | `rust/unary_f32` | float |
| `ABS` | int8, int16 | `rust/unary_q` | — |
| | int32, int16 without quantization | `rust/unary_int` | — |
| `NEG` | int32, int64 | `rust/unary_int` | — |
| `RSQRT` | int8 | `rust/unary_q` | — |
| `DIV` | f32, int32 | `rust/binary` | — |
| `SQUARED_DIFFERENCE` | f32, int32 | `rust/binary` | — |
| | int8, int16 | `rust/binary_q` | — |
| `EQUAL`, `NOT_EQUAL` | f32, int32, int64, bool; int8, uint8 (rescaled) → bool | `rust/comparison` | — |
| `LESS`, `LESS_EQUAL`, `GREATER`, `GREATER_EQUAL` | f32, int32, int64; int8, uint8 (rescaled) → bool | `rust/comparison` | — |
| `SELECT_V2` | f32, bool, int8, uint8, int16, int32, uint32, int64 | `rust/select_v2` | — |
| `CAST` | between bool, int8, uint8, int16, int32, uint32, int64, f32 | `rust/cast` | — |
| `RELU`, `RELU6`, `RELU_N1_TO_1` | f32 | `rust/relu_f32` | float |
| | int8, uint8, int16 | `rust/relu_q` | — |
| `LEAKY_RELU` | f32 | `rust/leaky_relu_f32` | float |
| | int8, uint8, int16 | `rust/leaky_relu_q` | — |
| `LOGISTIC` | f32 | `rust/logistic_f32` | float |
| | int8, uint8 | `rust/lut_q` | — |
| | int16 | `rust/logistic_i16` | int16 |
| `TANH` | f32 | `rust/tanh_f32` | float |
| | int8, uint8 | `rust/lut_q` | — |
| | int16 | `rust/tanh_i16` | int16 |
| `HARD_SWISH` | f32 | `rust/hard_swish_f32` | float |
| | int8, uint8 | `rust/hard_swish_q` | — |
| `GELU` | f32 | `rust/gelu_f32` | float |
| `BATCH_MATMUL` | f32 | `rust/batch_matmul_f32` | float |
| `L2_NORMALIZATION` | f32 | `rust/l2_normalization_f32` | float |
| `STABLEHLO_COMPOSITE` | f32, `odml.scaled_dot_product_attention` that loading recognizes ([Fused composites](#fused-composites)) | `rust/attention_f32` | float |

Any other operator, any custom operator, and any type not listed (for
example int16 `TRANSPOSE_CONV` or `HARD_SWISH`, uint8 `ADD`, int4 weights,
quantized `GELU`, `BATCH_MATMUL` or `L2_NORMALIZATION`, hybrid
`BATCH_MATMUL`) is unsupported.

## ESP-NN

With feature `esp-nn`, the `esp-nn` backend is asked first. It claims an
int8 operator only when ESP-NN computes it exactly like TFLite **and**
the CMSIS-NN kernel of the matrix above claims it too: while another
context (thread, task, interrupt handler or core) is running ESP-NN,
whose scratch buffers are global variables, the operator runs that
CMSIS-NN kernel instead, with the same result. Otherwise the operator
goes to CMSIS-NN or the Rust kernels as in the matrix.

| Operator | Kernel | Conditions beyond the CMSIS-NN kernel's |
| --- | --- | --- |
| `CONV_2D` (int8) | `esp-nn/conv2d_s8` | no dilation; strides and paddings up to 32767 |
| `DEPTHWISE_CONV_2D` (int8) | `esp-nn/depthwise_conv2d_s8` | no dilation; strides and paddings up to 32767 |
| `FULLY_CONNECTED` (int8) | `esp-nn/fully_connected_s8` | input and output depths up to 65535 |
| `AVERAGE_POOL_2D`, `MAX_POOL_2D` (int8) | `esp-nn/average_pool2d_s8`, `esp-nn/max_pool2d_s8` | strides, filter sizes and paddings up to 32767 |
| `SOFTMAX` (int8) | `esp-nn/softmax_s8` | input scaling left shift up to 30 (31 for CMSIS-NN) |
| `ADD`, `MUL` (int8, same shapes) | `esp-nn/add_s8`, `esp-nn/mul_s8` | — |

The backend claims nothing when the `single-rounding` feature is on
(ESP-NN only rounds twice), nor on targets without atomic
compare-and-swap, such as Cortex-M0 and `riscv32imc` (its lock needs
them). On targets other than the ESP32-S3, ESP-NN runs its ANSI C
kernels, which are slower than CMSIS-NN's portable C: enable `esp-nn`
there only to test the backend.

## Restrictions per operator

### CONV_2D

All kernels: input `[batches, height, width, channels]` and output of
rank 4, filter `[output channels, height, width, input channels / groups]`,
bias (optional) of one value per output channel, any stride, dilation
and `SAME`/`VALID` padding, and the output size TFLite computes from
them.

- `cmsis-nn/conv2d_s8`: weights per tensor or per output channel (axis 0);
  grouped convolutions (input channels a multiple of the filter's, output
  channels a multiple of the group count). Every dimension in
  `1..=65535`, strides and dilations in `1..=32767` (CMSIS-NN keeps them
  in 16-bit variables).
- `cmsis-nn/conv2d_s16`: as above, but no groups, input and output zero
  points 0, an int64 bias (int32 biases are refused: LiteRT reads the
  bias as int64 by default and nanoglia does not decode the
  `quantized_bias_type` option), at most 511 filter values per output
  channel (`height × width × input channels`; CMSIS-NN accumulates some
  outputs in 32 bits before adding the bias), a requantization shift
  below 8 for every channel, and a constant bias (or none) with bounded
  accumulators, as for [`depthwise_conv2d_s16`](#depthwise_conv_2d).
- `rust/conv_2d_f32`: grouped convolutions included.

int16 convolutions outside these conditions are unsupported: there is no
Rust kernel for them, so the model does not load.

### TRANSPOSE_CONV

All kernels: inputs `output_shape`, weights, input and an optional bias,
as in TFLite. `output_shape` is a constant int32 vector of four values
equal to the output tensor's shape; input `[batches, height, width,
channels]`, weights `[output channels, height, width, input channels]`,
bias of one value per output channel, every dimension positive. The input
must have the size the forward convolution computes from the output
(`SAME` or `VALID`, strides in `1..=32767`), whose padding must fit an
int16. The fused activation comes from the options (operator version 4;
absent before). int16 (16x8) transpose convolutions and hybrid ones (f32
input, int8 weights) are refused.

For int8, the input and output zero points must fit int8.

- `cmsis-nn/transpose_conv_s8`: weights per tensor or per output channel
  (axis 0), int32 bias with zero point 0, every dimension in `1..=65535`.
  The fused activation is applied, as in LiteRT's reference kernel
  (TensorFlow Lite Micro's CMSIS-NN kernel ignores it). CMSIS-NN
  convolves the upsampled input with the reversed filter for strides up
  to 2 and more than 16 input channels: every output size, with the
  upsampled height and width up to 65535. Otherwise it runs
  `arm_transpose_conv_s8`, claimed only when `in_h × stride_h ≥ pad_h`,
  `in_h × stride_h + max(filter_h - stride_h, 0) ≥ pad_h + out_h`, and
  `pad_w + out_w ≤ (in_w - 1) × stride_w + max(filter_w, stride_w)`.
  Outside these bounds, CMSIS-NN v8.1.0 misplaces output rows, leaves
  output rows unwritten or reads past the columns of its buffer
  ([#23](https://github.com/AlixANNERAUD/nanoglia/issues/23)), for
  example for the largest `VALID` output of a filter larger than the
  stride. The size of its buffer must also fit an `int32_t`.
- `rust/transpose_conv_s8`: what `cmsis-nn/transpose_conv_s8` refuses
  (or every int8 transpose convolution without the `cmsis-nn` feature),
  same weights and bias; one `i32` of scratch per output value.
- `rust/transpose_conv_f32`: f32 weights and bias.

### DEPTHWISE_CONV_2D

- `cmsis-nn/depthwise_conv2d_s8`: filter `[1, height, width, output
  channels]`, output channels a multiple of input channels (the depth
  multiplier is derived from the shapes, as LiteRT does), weights per
  tensor or per channel along axis 3, int32 bias. Same dimension, stride
  and dilation limits as `conv2d_s8`, plus `(output height - 1) ×
  stride_h - padding_h` and the same for the width at most 32767, with
  paddings up to 32767: CMSIS-NN keeps the window origin in an `int16_t`.
- `cmsis-nn/depthwise_conv2d_s16`: as `depthwise_conv2d_s8`, with input
  and output zero points 0 and an int64 bias (int32 biases are refused, as
  for `conv2d_s16`), plus two conditions under which CMSIS-NN computes
  LiteRT's reference result exactly:
  - a requantization shift below 8 for every channel;
  - a constant bias (or none), small enough that the largest possible
    accumulator of each channel, `2^15 × Σ|weight| + |bias|` over the
    channel's constant weights (each weight computed at run time counts
    as 128), multiplied by the 16-bit multiplier CMSIS-NN derives from the
    channel's multiplier, stays below
    `2^min(45 - shift, 62) - 2^(14 - shift)`, with the accumulator
    itself below `2^62`.
    CMSIS-NN v8.0.0 keeps `product >> (14 - shift)` in an `int32_t` and
    adds 1 to it, where TFLite keeps 64 bits
    ([#38](https://github.com/AlixANNERAUD/nanoglia/issues/38)); beyond
    this bound, saturated outputs can take the wrong sign. For example, a
    channel whose shift is -9 (effective scale between 2^-10 and 2^-9)
    accepts accumulators up to about 2^39. The same bound applies to
    `conv2d_s16` and `fully_connected_s16`.

  Depth multiplier 1, no dilation and fewer than 512 filter values per
  channel run `arm_depthwise_conv_fast_s16` (its DSP or Helium code on
  Cortex-M, its generic code elsewhere), the other configurations
  `arm_depthwise_conv_s16`.
- `rust/depthwise_conv_2d_f32`: same shapes.

int16 depthwise convolutions outside these conditions are unsupported:
there is no Rust kernel for them, nor for int8.

### FULLY_CONNECTED

All kernels: the default weights format (shuffled weights are refused),
weights of rank 2 `[units, depth]`, an output whose last dimension is
`units`, an input of `batches × depth` elements (it is flattened),
`keep_num_dims` either way, optional bias. A non-standard quantization
contract (`FullyConnectedOptions.quant_spec`) is refused by the reader.

- `cmsis-nn/fully_connected_s8`: weights per tensor or per channel
  (axis 0), int32 bias. Outputs of rank 3 or more whose input depth is a
  multiple of 4 run as a 1×1 convolution, the others through CMSIS-NN's
  fully-connected kernel.
- `cmsis-nn/fully_connected_s16`: per-tensor weights only (as TensorFlow
  Lite Micro), int64 bias, input and output zero points 0, requantization
  shift below 8, and a constant bias (or none) with bounded accumulators
  (`2^15 × Σ|weight| + |bias|` for each output), as for
  [`depthwise_conv2d_s16`](#depthwise_conv_2d). With a depth of 512 or
  more, the weights must be constant and no row may start with 512
  weights of -128: CMSIS-NN's DSP and Helium code sums the first 512
  products of a row in an `int32_t`, which those rows overflow.
- `rust/fully_connected_16x8`: what `fully_connected_s16` refuses: weights
  per tensor or per channel (axis 0), int64 bias, zero points 0, shift up
  to 14.
- `rust/fully_connected_f32`: f32 weights and bias.
- `rust/fully_connected_hybrid`: the layer of TFLite's dynamic range
  quantization. The input, the output and the optional bias are f32; the
  weights are int8 with zero point 0, with one finite, non-negative scale
  per tensor or per output channel (axis 0). `asymmetric_quantize_inputs`
  may be set or not. The kernel quantizes one input row at a time into the
  scratch buffer (`depth` bytes) and sums the products in `int32_t`, as
  LiteRT's `EvalHybridDense`; a layer with per-channel weights keeps a copy
  of its scales (4 bytes per output channel) in the graph block. Weights
  with a non-zero zero point are refused (LiteRT ignores it, so such a
  model has no defined result). The kernel follows LiteRT's portable C
  code (`portable_tensor_utils.cc`). LiteRT's x86 SIMD build differs when a
  weight is -128: its dot product negates a weight for a negative input,
  and the negation of -128 wraps in int8, so that product has the wrong
  sign in the 32- and 16-column blocks.
  [LiteRT pull request 8426](https://github.com/google-ai-edge/LiteRT/pull/8426)
  (not merged on 2026-12-09) removes this negation. LiteRT's AArch64 (NEON)
  build may fuse the last multiply-add, which can change the last bits of
  an output there: not checked. The golden cases use weights in [-127, 127]
  and scales for which all builds give the same bits. NaN inputs give
  unspecified values. A NaN bias gives the same result as in LiteRT: 0 with
  ReLU and ReLU6, -1 with ReLU N1 to 1, NaN without an activation.

### AVERAGE_POOL_2D, MAX_POOL_2D

- `cmsis-nn/*_pool2d_s8`: rank-4 input and output, input and output
  sharing their quantization (scales within 1e-6, equal zero points),
  filter sizes and strides in `1..=32767`.
- `cmsis-nn/*_pool2d_s16`: the same with int16 tensors and zero points 0.
  Average pooling rounds half away from zero (`(sum ± count / 2) /
  count`), like LiteRT's reference int16 kernel, and is claimed for at
  most 65535 values per window (`filter_h × filter_w`), so that the 32-bit
  sum and its rounding cannot overflow.
- `rust/pool_f32`: rank-4 f32.

### SOFTMAX

Over the last dimension, input and output of the same shape.

- `cmsis-nn/softmax_s8`: output zero point -128 and scale 1/256 (within
  0.1 %), finite `beta`.
- `rust/softmax_i16`: input zero point 0, output zero point 0 and scale
  1/32768 (within 0.1 %). CMSIS-NN's int16 softmax is not used: it does
  not clamp its result and can overflow.
- `rust/softmax_f32`.

### ADD, SUB, MUL

Two inputs of the output's type, optional fused activation.

- `cmsis-nn/add_s8`, `mul_s8`, `add_s16`, `mul_s16`: both inputs and the
  output of exactly the same shape; no broadcasting. `SUB` has no
  CMSIS-NN kernel.
- `rust/binary_q`: broadcasting up to rank 6, int8 zero points in
  `-128..=127`, int16 zero points 0.
- `rust/binary`: f32, broadcasting up to rank 6.
- int16 `ADD` and `SUB` are refused by both backends when all three
  scales are powers of two: TFLite then runs another, power-of-two kernel
  selected by the `pot_scale_int16` option, which nanoglia does not
  decode.

### MAXIMUM, MINIMUM

Values are compared without requantization, as in LiteRT and TensorFlow
Lite Micro. Inputs and output of the same type.

- `cmsis-nn/maximum_s8`, `minimum_s8`: rank 4 at most, both inputs of the
  output's shape, or one of them a single value.
- `rust/binary`: broadcasting up to rank 6.

### PAD, PADV2

Paddings are a constant `[rank, 2]` int32 or int64 tensor of non-negative
values; the output shape must match. Without a constant value input,
quantized tensors are padded with the output zero point, others with
zero bits.

- `cmsis-nn/pad_s8`: rank 1 to 4; the `PADV2` value is a constant int8
  single value whose zero point is the output's.
- `rust/pad`: rank up to 6; the `PADV2` value has the input's type, one
  element, the output's scale and zero point when quantized, and may be
  computed at run time.

### RESHAPE, SQUEEZE, EXPAND_DIMS

The output shape is read from the output tensor (it must be static); the
input and output have the same type and element count. The bytes are
copied unchanged. The shape input of `RESHAPE` is not read. A shape input
without elements, for a scalar output, needs no data buffer.

The kernel declares the pair of the input and the output. It runs in place,
and copies nothing, when the memory planner merges the two tensors (see
[In-place pairs](memory.md#in-place-pairs)). Otherwise it copies the input
to the output.

### CONCATENATION

Up to 16 inputs of the output's type, matching on every axis but the
concatenation axis, no fused activation. Quantized inputs must have the
output's scale and zero point (the reference kernel refuses the other
case too).

### TRANSPOSE, SLICE, STRIDED_SLICE, GATHER, SPLIT, SPLIT_V

These operators only move bytes. Neither LiteRT nor TensorFlow Lite Micro
checks the quantization of their tensors, and nanoglia does not either:
quantized values are copied unchanged (converters give the input and the
outputs the same quantization). Ranks go up to 6, and every output tensor
must have the shape TFLite computes from the inputs and options (TFLite
resizes the output; nanoglia plans its memory from the model, so a
different declared shape is refused).

- `rust/transpose`: a constant int32 permutation with one value per input
  dimension, in `-rank..rank` (negative values wrap). Each axis must appear
  once: TFLite does not check it and reads outside the input otherwise.
  Rank 1 or more.
- `rust/slice`: constant `begin` and `size` vectors, both int32 or both
  int64, one value per dimension; `begin` in `0..=dim`, `size` -1 (to the
  end of the axis) or at most `dim - begin`.
- `rust/strided_slice`: constant int32 `begin`, `end` and `strides` of the
  same length (at most 31), with the `begin_mask`, `end_mask`,
  `ellipsis_mask`, `new_axis_mask`, `shrink_axis_mask` and `offset`
  options, negative indices and strides. Refused: a zero or `INT32_MIN`
  stride, several ellipsis bits, a shrunk axis that selects no element
  (TFLite would leave the output unwritten), and an `offset` slice whose
  output shape TFLite computes differently from what its loop writes (sizes
  overrunning the input, or an ellipsis, new axes or fewer indices than
  dimensions, where TFLite reads `end` at another index).
- `rust/gather`: the `axis` and `batch_dims` options (negative values
  wrap; TFLite's range checks), int16, int32 or int64 indices, constant or
  computed at run time. An index that is negative or not below the size of
  the gathered axis makes `compute` fail with `InvalidArgument` /
  `IndexOutOfRange` (`index` is its position in the indices tensor), as
  TFLite fails; nothing is copied then.
- `rust/split`: a constant int32 axis tensor of one element (negative
  values wrap), `num_splits` equal to the number of outputs, at most 8.
  `SPLIT` divides the axis evenly; `SPLIT_V` takes constant int32 or
  int64 sizes, at most one of them -1 (the rest of the axis), the others
  non-negative and summing to the axis.

### DYNAMIC_UPDATE_SLICE

The operator writes its second input, the update, into a copy of its first
input, the operand, at the positions that its third input, the start
indices, gives. Like `TRANSPOSE`, it only copies bytes: the quantization of
the tensors does not matter, and `rust/dynamic_update_slice` runs any type of
1, 2, 4 or 8 bytes. The operand, the update and the output must have the
same type, and the output must have the shape of the operand. The operator
has no options. A decoding model uses it to write one new position into the
key and value cache of an attention layer.

- The start indices are an int32 or int64 vector with one value per
  dimension of the operand. They can be a constant or computed at run
  time, for example by `PACK`. The kernel reads them at each `compute`.
- The update has the rank of the operand, and no dimension larger than the
  matching dimension of the operand. Ranks go up to 6.
- Each start index is clamped to `0..=operand dimension - update dimension`,
  so that the update always fits, as LiteRT does. A value that is
  negative, or that does not fit an int32, clamps like the others. No
  start index makes `compute` fail.
- An update that has as many elements as the operand replaces it.
  An update without elements changes nothing.
- The kernel declares the pair of the operand and the output. It runs in
  place when the memory planner merges the two tensors (see
  [In-place pairs](memory.md#in-place-pairs)): the output already holds the
  operand, and the kernel writes the update only. Otherwise it copies the
  operand to the output first.

nanoglia refuses what LiteRT refuses, and these cases:

- a rank above 6;
- packed int4 tensors, which LiteRT handles with a separate path;
- an output whose declared shape or type differs from the operand's
  (LiteRT resizes the output);
- dynamic (`-1`) dimensions;
- a constant start vector that is not aligned for its type;
- an operand or update with more than `i32::MAX` elements, or of 4 GiB or
  more.

The kernel needs no scratch memory and 68 bytes of persistent memory for
its parameters.

### EMBEDDING_LOOKUP

The first input holds the indices: an int32 vector, constant or computed
at run time. The second input is the table, of rank 2 or more. The output
has the shape `[number of indices, table dimensions after the first]`;
another declared shape is refused. An index that is negative or not
below the number of rows of the table makes `compute` fail with
`InvalidArgument` / `IndexOutOfRange` (`index` is its position in the
indices tensor), as LiteRT fails. As in LiteRT, the rows before the bad
index are already in the output then. With no row in the table, every
index is out of range. There LiteRT's row copy returns success without
writing the output: nanoglia returns the error instead, so that your
application never reads an output that nothing wrote. The operator has no
options.

- `rust/embedding_lookup`: the table and the output have the same type
  (any type of 1, 2, 4 or 8 bytes) and the rows are copied unchanged,
  whatever the quantization of the tensors. LiteRT refuses a table
  quantized per axis here, and so does nanoglia. Packed int4 tables are
  refused.
- `rust/embedding_lookup_hybrid`: the layer of TFLite's dynamic range
  quantization. The table is int8 or uint8 and the output is f32. Each
  value is `q * scale` in f32, with the scale of the table, or the scale
  of its row when the table has one scale per row (quantized dimension 0,
  as many scales as rows; a table with several scales and any other
  quantized dimension is refused). The first zero point must be 0, as in
  LiteRT, which ignores the zero points. A table without quantization or
  without a zero point is refused: LiteRT multiplies by a scale of 0 in the
  first case and reads outside the zero points in the second. A table with
  one scale per row keeps a copy of its scales (4 bytes per row) in the
  graph block. LiteRT reads a uint8 table as `int8_t`, so its values above
  127 give negative results; nanoglia gives LiteRT's bytes. f16 outputs
  and int4 or int2 tables are not implemented and are refused.

### BROADCAST_TO

The operator repeats its input along the axes where the input has one
element, up to the shape of the second input. Like `TRANSPOSE`, it only
copies bytes: the type and the quantization of the tensors do not matter,
and `rust/broadcast_to` runs any type of 1, 2, 4 or 8 bytes. The input and
the output must have the same type. The operator has no options.

The shape input is a constant int32 or int64 vector with one value per
output dimension. The output tensor of the model must have exactly that
shape. As in LiteRT, the output has at least as many dimensions as the
input, and each input dimension, aligned with the last output dimensions,
is 1 or equal to the output dimension. The extra leading dimensions of the
output repeat the whole input. nanoglia refuses what LiteRT refuses, and
four more cases:

- A shape that is computed at run time. LiteRT accepts it, but nanoglia
  plans its memory from the shapes of the model.
- A rank above 6, the limit of every nanoglia tensor. The reference kernel
  of LiteRT has no limit.
- An output tensor whose declared shape differs from the shape tensor.
  LiteRT resizes the output from the shape tensor and ignores the declared
  shape; nanoglia plans its memory from the declared shapes.
- An int64 value that does not fit in an int32. LiteRT keeps its low 32
  bits.

A negative value in the shape is refused, as LiteRT refuses it when it
resizes the output.

The copy is the strided copy of `TRANSPOSE` and `SLICE`, with a step of 0 on
each repeated axis. It needs no scratch memory and 64 bytes of persistent
memory for its parameters.

### ARG_MAX, ARG_MIN

- `rust/arg_min_max`: a constant int32 or int64 axis tensor of one element
  (negative values wrap) over a non-empty axis; the output has the input
  dimensions without the axis and the type of the `output_type` option,
  int32 or int64 (the schema default, float32, is refused like in
  TFLite). Ties give the first index; f32 NaN values are skipped (an
  all-NaN slice gives 0), as in the reference comparison. Quantized
  inputs are compared as raw integers, as in TFLite. TFLite has no int16
  version; nanoglia compares int16 values the same way.

### RESIZE_NEAREST_NEIGHBOR, RESIZE_BILINEAR

Input and output of rank 4 and of the same type; the size is a constant
int32 vector of two values, the output height and width, in
`0..=1048576` like the input's (so that the fixed-point coordinates fit
an `i32`). The `align_corners` and `half_pixel_centers` options are
supported. Like LiteRT and TensorFlow Lite Micro, these operators do not
look at quantization: values are resized as raw integers, so the input and
the output share their quantization in converted models. An empty input
with a non-empty output is refused (TFLite would read before the input).

- `rust/resize_nearest_neighbor`: any combination of the options; copies
  whole pixels.
- `rust/resize_bilinear_f32`, `rust/resize_bilinear_q`: a size of at least
  1, and not both options (TFLite refuses them together). f32 and uint8
  are interpolated in `float` (uint8 adds 0.5 and truncates), int8 and
  int16 in 1/1024 fixed point (`ResizeBilinearInteger`), as LiteRT's
  reference registration runs them. The float path reproduces the fused
  multiply-adds Clang compiles LiteRT with (on AArch64, where the golden
  data comes from): without them, uint8 results differ by one on some
  values. TensorFlow Lite Micro compiled by another compiler may fuse
  differently.

### QUANTIZE, DEQUANTIZE

- `rust/quantize`: per-tensor output quantization.
- `rust/requantize`: per-tensor quantization on both sides; int16 to
  int16 needs zero points 0.
- `rust/dequantize`: int8 and uint8 per tensor or per channel, int16 per
  tensor with zero point 0, f16. Each integer zero point must fit the
  input's element type.

### MEAN, SUM, REDUCE_MAX, REDUCE_MIN

The axes are a constant int32 or int64 tensor (negative axes wrap,
duplicates are ignored); input and output of the same type, a non-empty
input, an output with the element count of the kept dimensions
(`keep_dims` either way); int16 needs zero points 0.

- `rust/mean`, `rust/sum`: quantized inputs are summed in an `i32` minus
  their zero point, then requantized in fixed point with
  `QuantizeMultiplier(input_scale / output_scale)` (computed in `f64`;
  `MEAN` folds the division by the element count into it), as TensorFlow
  Lite Micro does. Refused when that multiplier shifts left by more than
  30 bits. f32, int32 and int64 sums add the inputs in order; integer sums
  wrap around. TensorFlow Lite Micro has `SUM` on f32, int8 and int16
  only; the uint8, int32 and int64 versions follow LiteRT's reference
  kernel.
- `rust/reduce_min_max`: quantized inputs and output must share their
  scale and zero point (values are compared as integers, as TensorFlow
  Lite Micro requires). Each output starts from the lowest (highest)
  finite value of the type and takes the next input only if it compares
  greater (smaller): f32 NaN inputs are skipped, and a slice of `-inf`
  (`+inf`) gives the lowest (highest) finite f32, as in TensorFlow Lite
  Micro (LiteRT's reference kernel starts a reduction over every axis from
  the first input instead). TensorFlow Lite Micro has f32 and int8 only;
  the other types follow LiteRT's reference kernel.

### PACK, UNPACK

`PACK` stacks `values_count` inputs of the same shape along a new axis
of the output (`axis` in `-rank - 1..=rank` of the inputs, negative values
wrap), at most 16 inputs; `UNPACK` splits the `num` slices of an input
axis into as many outputs, which drop that axis, at most 8 outputs; the
input must not be empty. Every tensor has the same type, scale and zero
point (LiteRT refuses the other cases), and the declared output shapes
must be the ones TFLite computes. TensorFlow Lite Micro has f32, int8,
int16, int32 and int64 `PACK`, f32, int8, int16 and int32 `UNPACK`; the
other types follow LiteRT's reference kernels.

### SPACE_TO_DEPTH, DEPTH_TO_SPACE, SPACE_TO_BATCH_ND, BATCH_TO_SPACE_ND

These operators only move bytes; the declared output shape must be the
one TFLite computes. TensorFlow Lite Micro has f32 and int8 only; the
other types follow LiteRT's reference kernels.

- `rust/space_to_depth`, `rust/depth_to_space`: rank 4, a `block_size`
  of at least 1 that divides the input height and width
  (`SPACE_TO_DEPTH`), or whose square divides the input depth
  (`DEPTH_TO_SPACE`). As in TFLite, quantization is not checked: values
  are copied unchanged.
- `rust/space_to_batch_nd`, `rust/batch_to_space_nd`: rank 3 or 4 (a
  rank 3 tensor has one spatial dimension), a constant int32 block shape
  of one value per spatial dimension, each at least 1, and constant int32
  paddings or crops of shape `[spatial dimensions, 2]`, non-negative.
  Padded (uncropped) sizes must fit an `i32`, and the crops must leave a
  non-negative size. Quantized inputs and outputs share their scale and
  zero point (int16: zero point 0). `SPACE_TO_BATCH_ND` pads 8-bit
  tensors with the byte of the output zero point and other types with
  zeros, as the reference kernel's `memset` does.

### PRELU

`alpha` broadcasts to the input (up to rank 6), whose shape the output
has; `alpha` may be a constant or computed at run time.

- `rust/prelu_q`: int8 and uint8 take an `alpha` of their type, int16 an
  int8 one; zero points in the range of their type, 0 for int16
  activations. Non-negative inputs are requantized with
  `input_scale / output_scale`, negative ones (times `alpha`) with
  `input_scale × alpha_scale / output_scale`, both computed in `f64` as
  in TensorFlow Lite Micro (LiteRT divides in `f32` first; the golden
  cases check that both agree on their data). TensorFlow Lite Micro has
  no uint8 `PRELU`: uint8 uses the same `f64` formula, so on a rounding
  tie its output can differ by 1 from LiteRT's, the only uint8 reference.
  Refused when a multiplier shifts left by more than 30 bits.
- `rust/prelu_f32`: `x >= 0 ? x : x * alpha`.

### ABS, NEG, SQRT, RSQRT, EXP, LOG, SIN, COS

Input and output of the same type and shape.

- `rust/unary_f32`: `EXP` matches glibc's `expf` bit for bit; `LOG` uses
  `libm`'s `logf`, within the float tolerance of glibc's; `SQRT` and
  `RSQRT` (`1 / sqrt(x)`) are correctly rounded square roots. `SIN` and
  `COS` match glibc 2.41's `sinf` and `cosf` bit for bit on all 2^32 inputs
  (LiteRT has no quantized version of them). They compute in `f64` and fuse
  the multiply-adds as glibc does on AArch64, so they cost more than `f32`
  code on a core without a double-precision FPU.
- `rust/unary_q`: zero points in the range of their type, 0 for int16.
  `ABS` (int8, int16) rescales `|x - input_zero_point|` with
  `input_scale / output_scale` when the scales differ. `RSQRT` (int8)
  computes `1 / sqrt(x - input_zero_point)` with TFLite's fixed-point
  `GetInvSqrtQuantizedMultiplierExp` and requantizes with
  `1 / (sqrt(input_scale) × output_scale)`; an input equal to the zero
  point gives 127, and an input below it (a negative value) makes
  `compute` fail with `InvalidArgument` ([Errors](errors.md)), as TFLite
  fails. Multipliers are computed in `f64` as in TensorFlow Lite Micro
  (LiteRT computes the ratios in `f32`), and refused when they would
  shift by more than 30 bits left or 31 right.
- `rust/unary_int`: LiteRT's `ABS` on int32 and on int16 tensors without
  quantization, `NEG` on int32 and int64; the most negative value maps to
  itself. TensorFlow Lite Micro has none of them.

### DIV, SQUARED_DIFFERENCE

Two inputs of the output's type, broadcasting up to rank 6.

- `rust/binary`: f32 `DIV` with an optional fused activation (a zero
  denominator gives an infinity or NaN, which the activation range clamps
  as in TFLite: `x / 0` becomes the largest finite float of its sign);
  int32 `DIV` without quantization, truncating like C++, where any zero in
  the second input makes `compute` fail with `InvalidArgument`
  ([Errors](errors.md)), as TFLite fails; `SQUARED_DIFFERENCE` on f32 and
  int32 (wrapping around), without activation.
- `rust/binary_q`: `SQUARED_DIFFERENCE` as TensorFlow Lite Micro computes
  it: both inputs rescaled to twice the larger input scale with
  `left_shift = 7` (int8) or `0` (int16), the difference squared in
  `i32`, then requantized. LiteRT has no int16 version (unit tests cover
  it).
- Quantized `DIV` is refused: TensorFlow Lite Micro's `DivElementwise`
  shifts right by more than 31 bits when the quotient is small, which
  C++ leaves undefined and Cortex-M, AArch64 and x86 compute differently,
  so no result is bit-exact with "TFLite" there.

### EQUAL, NOT_EQUAL, LESS, LESS_EQUAL, GREATER, GREATER_EQUAL, SELECT_V2, CAST

- `rust/comparison`: two inputs of the same type, broadcasting up to
  rank 6, a bool output. int8 and uint8 inputs are rescaled to their own
  scale before comparing, as in TFLite: `(x - zero_point) << 8` times
  `QuantizeMultiplierSmallerThanOneExp(scale)`, so each scale must be
  below 1 (TensorFlow Lite Micro requires it) and each zero point in the
  range of its type. bool supports `EQUAL` and `NOT_EQUAL` only. int16 is
  refused: TensorFlow Lite Micro computes int16 `GREATER` without its
  rescaling parameters, and LiteRT compares int16 raw or rescaled
  depending on the operator. TensorFlow Lite Micro has no uint8 version.
- `rust/select_v2`: a bool condition and two value inputs of the
  output's type, all three broadcast to the output's shape (up to rank
  6). Values are copied unchanged, whatever their quantization, as in
  TFLite. `SELECT` (version 1, with its row semantics) is not supported.
- `rust/cast`: input and output of the same shape. Integers convert like
  C++'s `static_cast` (narrowing keeps the low bits), to bool as `x != 0`;
  f32 converts to integers with TensorFlow Lite Micro's `SafeCast`
  (truncation toward zero, saturation, NaN to 0; LiteRT 2.3 maps NaN to
  the largest value instead). Quantization is not looked at: raw values
  are converted. TensorFlow Lite Micro has no uint8 or int64 version.

### Activations

For quantized `RELU`, `RELU6`, `RELU_N1_TO_1`, `LEAKY_RELU`, `LOGISTIC`,
`TANH` and `HARD_SWISH`, the input and output zero points must fit their
element types.

- `rust/relu_q`: int16 needs zero points 0 and is not supported for
  `RELU_N1_TO_1`.
- `rust/leaky_relu_q`: int16 needs zero points 0.
- `rust/lut_q`: a 256-entry table, as TFLite; `LOGISTIC` needs an output
  scale of exactly 1/256.
- `rust/logistic_i16`, `rust/tanh_i16`: TFLite's int16 path
  (`reference_integer_ops::Logistic` and `Tanh`), which interpolates a
  256-entry sigmoid table. Zero points 0 and an output scale of 2^-15
  (TFLite's `CheckedLog2`, within 0.07 %; exactly 1/32768 for `LOGISTIC`,
  as LiteRT's reference kernel requires, where TensorFlow Lite Micro only
  checks the power of two). Any input scale from about 3.8e-14 to 5.33: a power of
  two that TFLite treats specially (2^-12, and 2^-11 for `TANH`) uses the
  multiplier 3; other scales get the multiplier and shift TFLite computes in
  `double`. Outside this range TFLite's multiplier truncates to 0 or the
  product `input × multiplier` overflows an `int32_t`, both undefined in
  C.
- `rust/hard_swish_q`: refused when the requantization multipliers fall
  outside the range of TFLite's fixed-point implementation.
- `rust/gelu_f32`: f32 input and output of the same shape; both the exact
  function (`approximate` false, the default: `0.5 * x * erfc(-x /
  sqrt(2))`) and its tanh approximation (`approximate` true). LiteRT
  evaluates them with Eigen's own `erfc` and `tanh` approximations, not
  the C library's, and so does the kernel
  (`crates/nanoglia-kernels/src/eigen.rs`), bit for bit
  with LiteRT's AArch64 build: Eigen's `erfc` gives slightly different
  results in its packets of four values and in the scalar code that
  finishes the last `len % 4` ones, and the kernel follows that split too.
  Quantized `GELU` (a lookup table in TFLite) is not supported.

### BATCH_MATMUL

- `rust/batch_matmul_f32`: two f32 inputs and an f32 output, the inputs
  of rank 2 to 6 (TFLite: 2 to 5), their batch dimensions (all but the
  last two) broadcasting against each other, the output of shape
  `[broadcast batch dimensions, rows, columns]`. `adj_x` and `adj_y`
  transpose the last two dimensions of an input; either input may be a
  constant or computed at run time. The inputs are read in place, without
  the transposed copies TFLite makes, and without scratch memory. Each
  output sums its products in increasing order, rounding as LiteRT's
  AArch64 build does: the products of the first multiple of eight terms
  rounded then added, the remaining terms with a fused multiply-add.
  Quantized (int8, int16) and hybrid (f32 input, int8 weights) products
  are refused; `asymmetric_quantize_inputs` only concerns hybrid products
  and is ignored, as in TFLite.

### L2_NORMALIZATION

- `rust/l2_normalization_f32`: f32 input and output of the same shape, of
  rank 1 or more; each vector along the last dimension is divided by its
  L2 norm, or by `1e-6` when the norm is smaller (an all-zero vector gives
  zeros). The sum of squares rounds as in `BATCH_MATMUL`. A fused
  activation other than `NONE` is refused, as TFLite does; quantized
  (int8, uint8) `L2_NORMALIZATION` is not supported.

## Coverage by tests

The golden cases of `testdata/` exercise `CONV_2D`, `DEPTHWISE_CONV_2D`,
`FULLY_CONNECTED`, `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `SOFTMAX`, `ADD`,
`SUB`, `MUL`, `MAXIMUM`, `MINIMUM`, `RESHAPE`, `PAD`, `MEAN`, `SUM`,
`REDUCE_MAX`, `REDUCE_MIN`, `PACK`, `UNPACK`, `SPACE_TO_DEPTH`,
`DEPTH_TO_SPACE`, `SPACE_TO_BATCH_ND`, `BATCH_TO_SPACE_ND`, `PRELU`, `ABS`, `NEG`, `SQRT`, `RSQRT`, `EXP`, `LOG`, `SIN`, `COS`,
`DIV`, `SQUARED_DIFFERENCE`, `EQUAL`, `NOT_EQUAL`, `LESS`, `LESS_EQUAL`, `GREATER`,
`GREATER_EQUAL`, `SELECT_V2`, `CAST`, `LOGISTIC`,
`TANH`, `RELU`, `RELU6`, `CONCATENATION`, `QUANTIZE`, `DEQUANTIZE`,
`TRANSPOSE`, `SLICE`, `STRIDED_SLICE`, `GATHER`, `EMBEDDING_LOOKUP`, `BROADCAST_TO`, `DYNAMIC_UPDATE_SLICE`, `SPLIT`, `SPLIT_V`,
`ARG_MAX`, `ARG_MIN`, `RESIZE_NEAREST_NEIGHBOR`, `RESIZE_BILINEAR`,
`TRANSPOSE_CONV`, `BATCH_MATMUL`, `GELU` and `L2_NORMALIZATION` against
LiteRT (see `testdata/README.md`; the last three, `SIN` and `COS` without tolerance, bit
for bit), and checks that
the int16 cases of `CONV_2D`, `DEPTHWISE_CONV_2D` and pooling run the
CMSIS-NN kernels and those of `LOGISTIC` and `TANH` the Rust ones; the other kernels have unit
tests in `crates/nanoglia-kernels/src/tests/` (int16 `ARG_MAX` / `ARG_MIN`
among them: LiteRT has no int16 version to compare with), and
`crates/nanoglia-cmsis-nn/tests/kernels/` compares every CMSIS-NN kernel,
`transpose_conv_s8` over a sweep of strides, filters, paddings and output
sizes, with ports of the reference kernels. The golden cases also run
with the `esp-nn` backend first (its ANSI C kernels on the host), and
`crates/nanoglia-esp-nn/tests/kernels/` checks its kernels against a
TFLite reference. Host tests run the portable C code of CMSIS-NN and
ESP-NN. `mise run test-emulated` runs the golden cases with CMSIS-NN's
DSP code paths (Cortex-M4F, M33) under an emulator, and the hardware
test bench ran them once on one Cortex-M4F, an Arduino Nano 33 BLE
([run the golden cases on a board](../how-to-guides/run-the-golden-cases-on-a-board.md#what-has-run-on-a-board));
its Helium code paths and the ESP32-S3 kernels of ESP-NN have not run,
and no other chip has (issue #2).
