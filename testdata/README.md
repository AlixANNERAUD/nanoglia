# Test data

Models and golden outputs for the bit-exact tests of nanoglia. The golden outputs
are computed by the LiteRT interpreter with its reference kernels
(`OpResolverType.BUILTIN_REF`), which give the same results as TensorFlow Lite
Micro built with double rounding, with
[some exceptions](../documentation/explanation/bit-exactness.md#where-litert-and-tensorflow-lite-micro-disagree).

```
testdata/
├── ops/<case>/                         one operator per model
│   ├── model.tflite
│   ├── input_<i>.bin, output_<i>.bin
│   └── case.json
├── mlperf-tiny/
│   ├── *.tflite                        MLPerf Tiny reference models (see its README)
│   └── golden/<model>/sample_<k>/      3 random inputs per model
│       ├── input_<i>.bin, output_<i>.bin
│       └── case.json
└── language-model/                     a small language model with random weights
    ├── model.tflite, model.json        written by tools/llm-export/export.py
    ├── greedy.json, greedy_logits.bin  16 greedy steps computed by LiteRT
    ├── tok512.bin, tok512.bin.license  the vocabulary of stories260K (MIT)
    └── step_5/                         one step: input_<i>.bin, output_<i>.bin, case.json
```

## Cases

Every case directory holds:

- `input_<i>.bin` / `output_<i>.bin`: the raw little-endian bytes of the
  subgraph input / output tensor `i`, in the order of the model's subgraph
  inputs and outputs;
- `case.json`:

  ```json
  {
    "model": "testdata/ops/conv2d_3x3_same_int8/model.tflite",
    "inputs": [
      {"name": "input", "dtype": "int8", "shape": [1, 8, 8, 4], "scale": 0.01557568833231926, "zero_point": -65}
    ],
    "outputs": [
      {"name": "output", "dtype": "int8", "shape": [1, 8, 8, 8], "scale": 0.05364882946014404, "zero_point": 18}
    ],
    "tolerance": 0
  }
  ```

  - `model`: path of the model, relative to the repository root;
  - `dtype`: one of `int8`, `int16`, `uint8`, `int32`, `uint32`, `int64`
    (indices fed to `GATHER`, indices computed by `ARG_MAX` / `ARG_MIN`),
    `bool` (comparisons, `SELECT_V2`, `CAST`), `float32`;
  - `scale`, `zero_point`: per-tensor quantization of the tensor; `0.0` and `0`
    for a tensor that is not quantized (float);
  - `tolerance`: how far an output may be from the golden one. For quantized
    outputs, the maximum absolute difference in quantized units: always `0`,
    the outputs must be bit-exact. For float outputs, a relative bound:
    `|actual - expected| <= tolerance * max(1, |expected|)` (`1e-5`; `0` for
    `dequantize_int8_f32`, whose result is a single correctly rounded product,
    for the data-movement operators below, which copy floats unchanged, and for
    the `BATCH_MATMUL`, `GELU`, `L2_NORMALIZATION`, `SIN`, `COS` and
    `STABLEHLO_COMPOSITE` cases and the language model, which must match bit
    for bit).

## Per-op cases

`ops/` has one case per operator configuration, named
`<operator>_<variant>_<type>`:

- `_int8`: int8 activations with asymmetric quantization (nonzero zero points),
  int8 weights with symmetric per-channel quantization (zero point 0; per-tensor
  in `fully_connected_per_tensor_int8`), int32 biases with scale
  `input_scale * weight_scale`. Output ranges are calibrated on the float model,
  as a converter would.
- `_int16`: 16x8 quantization: int16 activations with zero point 0, int8
  weights, int64 biases. The int16 `LOGISTIC` and `TANH` cases fix the input
  scale instead of calibrating it, to take each path of TFLite's prepare step
  (power-of-two scales, a multiplier doubled up to the table's scale, scales
  above 16383.5 / 12288 without a shift, a tiny scale) on inputs that cover the
  whole int16 range; their output scale is 2^-15.
- `_f32`: float32 everything.

The variants of a case share their float data: `conv2d_3x3_same_int8` is the
quantized version of `conv2d_3x3_same_f32`.

The data-movement operators (`TRANSPOSE`, `SLICE`, `STRIDED_SLICE`, `GATHER`,
`SPLIT`, `SPLIT_V`) only copy bytes: their cases cover several ranks (up to 6),
element types (`_f32`, `_int8`, `_uint8`, `_int16`, `_int32`; quantized inputs
and outputs share one quantization, as converters write them) and options
(negative axes and permutations, int64 indices, `size = -1`, the masks and
`offset` of `STRIDED_SLICE`, `batch_dims`, `SPLIT_V` sizes with -1). The oracle
also checks each of their LiteRT outputs against NumPy. LiteRT 2.3's reference
resolver registers `STRIDED_SLICE` versions 1 to 4 only, all with the same
kernel: the ellipsis, new-axis and offset cases declare version 4 instead of
the 6 or 8 a converter would write.

`EMBEDDING_LOOKUP` has cases of the row copy (`embedding_lookup_f32`, `_int32`,
`_int8`, a rank-3 table, one index) and of the hybrid lookup, which dequantizes an
int8 or uint8 table to float32 (`embedding_lookup_hybrid_*`, per tensor and per row, with
a rank-3 table). The indices repeat and reach the first and the last row. They all have
tolerance 0. LiteRT reads a uint8 table through `int8_t` pointers, so the uint8 cases hold
values above 127 that come out negative: nanoglia does the same. LiteRT fails on an index
outside the table, so no case has one: the unit tests of `nanoglia-kernels` check it.

`BROADCAST_TO` has cases of the repetition of the heads of grouped-query attention (float32
and int8, a rank-5 shape), a rank increase, several broadcast axes, the first and the last
axis, rank 6, elements of 1, 2, 4 and 8 bytes, an int64 shape tensor, a scalar input, a shape
that changes nothing and an empty output. They all have tolerance 0. LiteRT 2.3's reference
resolver registers versions 2 to 4 only, so the cases declare version 2 (3 for int16): the
version does not change the kernel.

`DYNAMIC_UPDATE_SLICE` has cases of the update of a key and value cache (`[1, 128, 4, 8]` float32 and
int8, one position of `[1, 1, 4, 8]`), a block in the middle and a block at the end, start indices
that clamp (negative, past the end, int64 values and the extremes of int32), an update as large as
the input, and elements of 1, 2, 4 and 8 bytes up to rank 6. The start indices are a model input, so
that LiteRT does not fold them. They all have tolerance 0. The oracle checks each LiteRT output
against NumPy.

The vision operators:

- `ARG_MAX` / `ARG_MIN` (`_f32`, `_int8`, `_uint8`, `_int32` inputs; LiteRT
  2.3 has no int16 version) draw their values from nine levels so that ties
  are frequent, over several ranks and axes (negative, int64), with int32 or
  int64 indices; the oracle checks them against NumPy's `argmax` / `argmin`.
- `RESIZE_NEAREST_NEIGHBOR` and `RESIZE_BILINEAR` (`_f32`, `_int8`,
  `_uint8`, `_int16`; `_int32` for nearest neighbor) upscale and downscale odd
  sizes with every combination of `align_corners` and `half_pixel_centers`
  that LiteRT accepts; input and output share one quantization. The oracle
  checks nearest neighbor and the fixed-point bilinear path (int8, int16)
  exactly against NumPy, the float bilinear path (f32, uint8) within a
  rounding.
- `TRANSPOSE_CONV` (`_int8` per-channel or per-tensor, `_f32`) covers strides
  1 to 3, `SAME` and `VALID`, odd output sizes, the largest `VALID` output,
  more and fewer than 16 input channels (the two CMSIS-NN paths), two batches,
  fused activations (version 4), with, without and with an omitted bias.

The reductions `SUM`, `REDUCE_MAX` and `REDUCE_MIN` (`_f32`, `_int8`, `_uint8`,
`_int16`, `_int32`) cover several ranks, negative and duplicate axes,
`keep_dims`, reductions over every axis and a saturated int8 sum.
`REDUCE_MAX` / `REDUCE_MIN` keep the input quantization (TFLite requires it)
and the oracle checks them against NumPy. LiteRT 2.3's reference `SUM` reads
int8 and int16 data as uint8 bytes, so its int8 and int16 outputs are wrong:
the golden outputs of these cases come from the equivalent uint8 model (data
and zero points plus 128), which LiteRT computes right, shifted back. The
int16 cases keep their inputs in the int8 range and their sums from saturating
in uint8 for that, and declare `SUM` version 2 (LiteRT 2.3 registers versions
1 and 2 only).

The layout operators `PACK`, `UNPACK`, `SPACE_TO_DEPTH`, `DEPTH_TO_SPACE`,
`SPACE_TO_BATCH_ND` and `BATCH_TO_SPACE_ND` (`_f32`, `_int8`, `_uint8`,
`_int16`, `_int32`, `_int64`) cover negative axes, scalars, rank 3 and 4,
several block sizes, paddings (quantized ones with the zero point) and crops;
the oracle checks them against NumPy. LiteRT 2.3's reference resolver
registers `DEPTH_TO_SPACE` version 1 only: its int8 case declares version 1
instead of 2.

`PRELU` (`_f32`, `_int8`, `_uint8`, `_int16` with an int8 `alpha`) covers a
per-channel `alpha`, an `alpha` of the input's shape fed at run time, and a
saturated output. LiteRT computes the two requantization ratios in float,
TensorFlow Lite Micro in double: the oracle checks each quantized output
against TFLM's formula (a Python port of its fixed-point requantization), so
that the golden data holds for both in double rounding. LiteRT 2.3's
reference resolver registers `PRELU` version 1 only, which every case declares.

The unary operators `ABS`, `NEG`, `SQRT`, `RSQRT`, `EXP` and `LOG` (`_f32`
with zeros, infinities and values that make `LOG` return `-inf`; quantized
`ABS` on int8 and int16, with and without rescaling; int8 `RSQRT` with an
input at the zero point; `ABS` and `NEG` on raw integers). LiteRT computes the
quantized `ABS` and `RSQRT` ratios in float, TensorFlow Lite Micro in double:
these cases use scales whose ratios both compute to the same multiplier (the
oracle checks it), so that the golden data holds for both in double rounding.

`DIV` (`_f32` with broadcasting, a fused activation, zero denominators and
`0 / 0`; `_int32` with and without activation) and `SQUARED_DIFFERENCE`
(`_f32`, `_int32`, `_int8`, with broadcasting). LiteRT 2.3 has no int16
`SQUARED_DIFFERENCE`, and quantized `DIV` is not supported by nanoglia.

The comparisons (`_f32`, `_int32`, `_int64`, `_bool`, and quantized `_int8`
and `_uint8` inputs of different scales, with broadcasting) draw their values
from a few levels so that ties are frequent; `SELECT_V2` (`_f32`, `_int8`,
`_int16`, `_int32`) broadcasts its three inputs, one case with a scalar
condition; `CAST` covers every conversion family (float to integer with
truncation and saturation, integer narrowing and widening, bool, uint32), with
no NaN input (TensorFlow Lite Micro converts NaN to 0, LiteRT 2.3 to the
largest value). The oracle checks them against NumPy, except the rescaled
quantized comparisons and the saturating casts.

The transformer operators, all `_f32` and compared without tolerance:
`BATCH_MATMUL` covers ranks 2 to 5, batch dimensions broadcasting both ways
and inputs of different ranks, `adj_x`, `adj_y` and both (also with more
than eight columns, which the kernel sums eight at a time), non-square
matrices, constant right-hand sides (one with a batch of one, which TFLite
merges into the rows of the left-hand side), and depths below, at and past a
multiple of eight (LiteRT's AArch64 build rounds the products of the first
multiple of eight terms, then fuses the multiply-adds of the others). `GELU`
covers both variants on zeros, signed zeros, tiny and subnormal values,
values of the transition (|x| < 12), large values and infinities, with
lengths that leave 0 to 3 values after the last group of four (Eigen computes
those in scalar code), and inputs for which Eigen's two `erfc` round
differently, in a group of four and after it. `L2_NORMALIZATION` covers ranks 1 to 4, all-zero
vectors and norms below the epsilon (`1e-6`).

Operators covered: `CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`,
`AVERAGE_POOL_2D`, `MAX_POOL_2D`, `SOFTMAX`, `ADD`, `SUB`, `MUL`, `MAXIMUM`,
`MINIMUM`, `RESHAPE`, `PAD`, `MEAN`, `LOGISTIC`, `TANH`, `RELU`, `RELU6`,
`CONCATENATION`, `QUANTIZE`, `DEQUANTIZE`, `TRANSPOSE`, `SLICE`, `STRIDED_SLICE`,
`GATHER`, `EMBEDDING_LOOKUP`, `BROADCAST_TO`, `SPLIT`, `SPLIT_V`, `ARG_MAX`, `ARG_MIN`, `RESIZE_NEAREST_NEIGHBOR`,
`RESIZE_BILINEAR`, `TRANSPOSE_CONV`, `SUM`, `REDUCE_MAX`, `REDUCE_MIN`, `PACK`, `UNPACK`,
`SPACE_TO_DEPTH`, `DEPTH_TO_SPACE`, `SPACE_TO_BATCH_ND`, `BATCH_TO_SPACE_ND`, `PRELU`, `ABS`, `NEG`, `SQRT`,
`RSQRT`, `EXP`, `LOG`, `DIV`, `SQUARED_DIFFERENCE`, `EQUAL`, `NOT_EQUAL`, `LESS`,
`LESS_EQUAL`, `GREATER`, `GREATER_EQUAL`, `SELECT_V2`, `CAST`, `BATCH_MATMUL`,
`SIN`, `COS`, `GELU`, `L2_NORMALIZATION`, `DYNAMIC_UPDATE_SLICE`, `STABLEHLO_COMPOSITE`.

`SIN` and `COS` have two `_f32` cases each, compared without tolerance. LiteRT calls the C
library's `sinf` and `cosf`; nanoglia ports glibc 2.41's. `sin_f32` and `cos_f32` take values in
[-10, 10] and the arguments where glibc changes its range reduction (zeros, subnormal and tiny
values, multiples of pi / 2, and values around 120). `sin_large_f32` and `cos_large_f32` take values
of random sign whose magnitude goes from 1 to 1e38, with the largest `float32`.

`STABLEHLO_COMPOSITE` has ten cases. LiteRT runs the decomposition subgraph for
each call; nanoglia inlines it at load, or runs the composite with one fused
kernel when it recognizes the decomposition
([Fused composites](../documentation/reference/supported-operators.md#fused-composites)).
The eight `composite_sdpa_*` cases run fused, and `golden.rs` runs them again
inlined; `composite_rms_norm_f32` and `composite_attention_unrecognized_f32` run
inlined. Each model has a signature
`serving_default` for its entry subgraph, as the converters write it: nanoglia
loads a model of several subgraphs only through a signature. LiteRT refuses a
composite operator without `composite_attributes`; its reference kernel does not
read them.

- `composite_rms_norm_f32`: two calls of one `odml.rms_norm` decomposition
  (`MUL`, `MEAN`, `ADD`, `RSQRT`, `MUL`, `MUL` over the last axis), whose weight
  is a constant of the entry subgraph. The oracle writes the attribute
  `epsilon`.
- `composite_sdpa_decode_gqa_f32`, `composite_sdpa_prefill_f32`,
  `composite_sdpa_all_masked_f32`, `composite_sdpa_batched_f32`,
  `composite_sdpa_multi_head_f32`, `composite_sdpa_nested_f32`,
  `composite_sdpa_other_constants_f32`, `composite_sdpa_vector_mask_f32` and
  `composite_attention_unrecognized_f32`: `odml.scaled_dot_product_attention`
  composites. The composite has `version` 0 and the attribute `scale`, `1 / sqrt(head size)`
  as a float32, as litert-torch 0.10.0 (the version that `tools/llm-export` pins) writes them.
  The oracle writes the structure of two decompositions that litert-torch 0.10.0 wrote:
  the operators, their operands, their options and the role of their constants. The shapes
  are those of each case (head size 8 or 13, key length 11), not those of the exports. The
  constant `sqrt(scale)` is the float32 square root of the float32 scale: `f037183f` for
  head size 8, the bytes in `testdata/language-model`, and computed by the oracle for head
  size 13.
  - The decode decomposition has 19 operators: `TRANSPOSE`, `RESHAPE` and `BROADCAST_TO`
    for the repetition of the key and value heads, `MUL` of the query and of the key by
    `sqrt(scale)`, `TRANSPOSE` of the key, `RESHAPE` of the query and of the key,
    `BATCH_MATMUL`, `ADD` of the mask, `SOFTMAX`, `RESHAPE`, `RESHAPE`, `BATCH_MATMUL`,
    `RESHAPE`. It is observed in `testdata/language-model` (subgraph 2).
  - The prefill decomposition has 21 operators. It is observed in an export with
    litert-torch 0.10.0 on x86_64 Linux, of the configuration of `testdata/language-model`
    with a prefill length of 5. That model is not committed. Two operators are added to the decode
    decomposition: a `TRANSPOSE` `[0, 2, 1, 3]` of the query, after its `MUL` and before the
    `MUL` of the key, and a `TRANSPOSE` `[0, 2, 1, 3]` of the output, after the last
    `RESHAPE`. The last `RESHAPE` gives `[1, heads, query length, head size]`.
  - `sdpa_decomposition` in `tools/oracle/generate.py` writes these decompositions, with
    the tensor order of the observed ones.
  - The query is `[1, query length, heads, head size]`, the key and the value are
    `[1, 11, 2, head size]`, the mask is `[1, 1, query length, 11]` and is added to the
    scores `[heads, query length, 11]`. Four query heads share two key and value heads. The
    key length 11 is not a multiple of 8.
  - `composite_sdpa_decode_gqa_f32` (query length 1, head size 8, decode decomposition): two
    calls that share one decomposition subgraph and one mask, each with its own key and
    value. The case covers the sharing of a subgraph by two calls. The converter writes one
    decomposition subgraph for each call; `testdata/language-model` covers that. The mask
    hides the keys 8 to 10 and the key 3 (`-inf`), and gives the keys 1 and 6 a bias of
    -0.75.
  - `composite_sdpa_prefill_f32` (query length 5, head size 13, prefill decomposition): one
    call, a mask that lets each query see one more key than the previous one (the first sees
    7 keys, the last sees 11), with the same hidden key and biases.
  - `composite_sdpa_all_masked_f32` (query length 1, head size 8, decode decomposition):
    every key is masked with `-inf`. LiteRT's `ADD` clamps `-inf` to the lowest float32, so
    `SOFTMAX` sees equal scores and the output is the mean of the values over the keys, not
    NaN. The oracle checks this.
  - The six cases below have the decode or the prefill decomposition, changed into a form
    that the export of a language model does not write.
  - `composite_sdpa_batched_f32` (two batches, query length 3, head size 8, prefill
    decomposition): every shape has 2 in its first axis, and the scores are `[8, 3, 11]`. The
    mask `[3, 11]` has rank 2 and is shared by the batches and the heads.
  - `composite_sdpa_multi_head_f32` (query length 5, head size 8, prefill decomposition): four
    key and value heads, as many as the query heads. `BROADCAST_TO` repeats each head once.
  - `composite_sdpa_nested_f32` (query length 1, head size 8, decode decomposition): the two
    calls of `composite_sdpa_decode_gqa_f32` are in the decomposition (subgraph 1) of a
    composite `odml.attention_block` of the entry subgraph. The attention decomposition is
    subgraph 2.
  - `composite_sdpa_other_constants_f32` (query length 1, head size 8, decode decomposition):
    the shape of `BROADCAST_TO` is an int64 constant, `sqrt(scale)` has the shape `[1]`, and
    the mask `[4, 1, 11]` has rank 3: head `h` sees the first `7 + h` keys.
  - `composite_sdpa_vector_mask_f32` (query length 5, head size 13, prefill decomposition):
    the mask `[11]` has rank 1 and is shared by every query and head.
  - `composite_attention_unrecognized_f32` (query length 1, head size 8, decode
    decomposition): the `MUL` of the key by `sqrt(scale)` comes after its `TRANSPOSE`
    `[0, 1, 3, 2]`. The values are the same, but the dataflow is not the one that
    litert-torch writes.

Not covered: int8 `CONCATENATION` with different input and output
quantization, which the reference kernel rejects (as TensorFlow Lite Micro does).

## Pending cases

`pending.json` lists the cases expected to fail for now, each with the
reason (`{"case": "<path under testdata/>", "reason": "..."}`). Every
runner reads it: `crates/nanoglia/tests/golden.rs` on the host, and
`emulation/tools/golden.py` for `emulation/tools/run.py` under the
emulator and `hardware/tools` on a board. A listed case that passes
fails the run, so the list never goes stale.

## MLPerf Tiny golden outputs

`mlperf-tiny/golden/<model>/sample_<k>/` runs `mlperf-tiny/<model>.tflite` on
inputs drawn uniformly over the whole int8 range.

## Language model

`language-model/` holds a decoder-only language model with random weights,
exported by the recipe of `tools/llm-export` (see
[Export a small language model](../documentation/how-to-guides/export-a-small-language-model.md)):
dimension 32, 2 layers, 4 query heads, 2 key and value heads, a vocabulary of
128 tokens, a feed-forward size of 96, a cache of 32 positions, seed 0. Its
weights are int8 and its activations float32; it has one signature, `decode`,
which computes one token, and the key and value caches are its inputs and
outputs. `model.json` describes its inputs and outputs.

`golden.py` runs 16 greedy steps with LiteRT's reference kernels, from token 1
at position 0 with empty caches, each step feeding the token with the largest
logit and the caches of the step before:

- `step_5/` is the golden case of step 5 (position 5, caches filled by the 5
  steps before), with tolerance 0. Its inputs and outputs follow the order of
  the subgraph: `tokens`, `input_pos`, the caches, `mask`; then `logits` and
  the caches;
- `greedy.json` (the tokens) and `greedy_logits.bin` (the logits of every
  step, little-endian float32) are read by `crates/nanoglia/tests/language_model.rs`,
  which runs the 16 steps with nanoglia, with the caches as states (in place
  and in copy mode) and as pinned inputs, and compares every logit bit for bit.

`tok512.bin` is not the vocabulary of this model, which has none: it is the vocabulary of
stories260K, a model of llama2.c, in the llama2.c `tokenizer.bin` format (6227 bytes, SHA-256
`037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312`). It comes unchanged from
`stories260K/tok512.bin` of the [tinyllamas](https://huggingface.co/karpathy/tinyllamas)
repository at revision `0bd21da7698eaf29a0d7de3992de8a46ef624add`, under the MIT license;
`tok512.bin.license` holds the notice of [llama2.c](https://github.com/karpathy/llama2.c), the
project of the same author. The tests of `examples/nano33ble-language-model` compare their
encoder with llama2.c's on it. The task below does not write it.

Regenerate it with `mise run oracle-language-model` (x86_64 Linux or macOS
arm64, where litert-torch's converter has wheels). The export and the golden
data are deterministic: CI runs the task on ubuntu x86_64 and fails if a file
changes. The committed files come from x86_64 Linux: LiteRT's float kernels may
round differently on another architecture, so regenerate there.

## Regenerating

```sh
mise run oracle
```

This runs `tools/oracle/generate.py` (a [uv](https://docs.astral.sh/uv/)
project) which writes the per-op models with `tools/oracle/tflite_builder.py`,
a small `.tflite` writer built on the `flatbuffers` package, and runs every
case through LiteRT. Generation is deterministic: every case seeds its own
random generator from its name, and re-running the script rewrites identical
files on the same platform. The committed files come from LiteRT's Linux
AArch64 wheel: its float kernels round differently on another architecture
(vectorized sums, Eigen's NEON `tanh` and `erfc`), so regenerate on Linux
AArch64 only. It deletes and rewrites `ops/` and `mlperf-tiny/golden/`.

## A PyTorch export

`mise run pytorch-export` (x86_64 Linux or macOS arm64, where litert-torch's
converter has wheels; CI runs it on ubuntu) exports the small classifier of
`tools/oracle/pytorch_export.py` to a fully int8 model with litert-torch,
writes cases in the format above into `target/pytorch-export/sample_<k>/`
(with an absolute `model` path when it lies outside the repository), and runs
them with `NANOGLIA_GOLDEN_DIR` pointing there: `golden.rs` then runs that
directory instead of `testdata/`. These cases are not committed, as the
converted model may change with the versions of torch and litert-torch.
