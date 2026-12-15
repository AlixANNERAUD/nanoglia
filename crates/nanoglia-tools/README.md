# nanoglia-tools

**Check on your computer whether [nanoglia](https://github.com/AlixANNERAUD/nanoglia) runs a TensorFlow Lite model, before flashing anything.** The `nanoglia` command lists every operator of a `.tflite` file with the kernel that runs it, or the reason no kernel does, and the memory the model needs. Loading a model stops at the first operator it cannot run; the check reports them all.

```console
$ nanoglia check testdata/mlperf-tiny/kws_ref_model.tflite --ram 256k
model: testdata/mlperf-tiny/kws_ref_model.tflite (53936 bytes)
checked with: backends cmsis-nn, kernels; features float, int16, all-ops

 #  operator              inputs                    outputs          kernel
 0  CONV_2D v3            int8[1,49,10,1] +2 const  int8[1,25,5,64]  cmsis-nn/conv2d_s8
 1  DEPTHWISE_CONV_2D v3  int8[1,25,5,64] +2 const  int8[1,25,5,64]  cmsis-nn/depthwise_conv2d_s8
[...]
10  RESHAPE v1            int8[1,1,1,64] +1 const   int8[1,64]       rust/reshape
11  FULLY_CONNECTED v4    int8[1,64] +2 const       int8[1,12]       cmsis-nn/fully_connected_s8
12  SOFTMAX v2            int8[1,12]                int8[1,12]       cmsis-nn/softmax_s8

RUNS: 13 of 13 operators have a kernel.

memory (bytes):
  graph block             7008  of which prepared kernel parameters 5984
  execution context      16160  activations 16000 + scratch 160
  one arena for both     23183  MemoryRequirements::arena_bytes(1)
  RAM budget            262144  fits, 238961 bytes left
  model                  53936  borrowed where it is stored, never copied
```

(MLPerf Tiny keyword spotting, on a Linux aarch64 computer, 2026-11-10; the sizes of the memory section, 2026-12-14; the lines cut here and the closing notes are in the guide.)

Install the `nanoglia` command from crates.io with `cargo install nanoglia-tools` (a C compiler is needed: the tool builds CMSIS-NN and ESP-NN), then run `nanoglia check <MODEL.tflite>`. From a clone of the repository (`mise run submodules` first), `cargo run -p nanoglia-tools -- check <MODEL.tflite>` runs it without installing it.

## Usage

```text
nanoglia check [OPTIONS] <MODEL.tflite>
```

| Option | Meaning |
| --- | --- |
| `--backends <LIST>` | The backends of your firmware: a comma-separated list of `cmsis-nn`, `esp-nn` and `kernels`, the Cargo features of `nanoglia` with the same names. Default: `cmsis-nn,kernels`, the default features. They are tried in the order of `Registry::default()` (ESP-NN, CMSIS-NN, the Rust kernels), whatever the order of the list. |
| `--ram <SIZE>` | RAM budget for the graph and one execution context, in bytes or with a binary suffix (`256k`, `1M`). The check fails when `MemoryRequirements::arena_bytes(1)` is larger. The model bytes are not counted: nanoglia borrows them where they are. |
| `--signature <KEY>` | Check the entry subgraph of the signature with this key, as a firmware that loads this signature runs it. Without it, the check walks the only subgraph of the model, or the entry subgraph of the only signature of a model with several subgraphs. The output lists the signatures of the model in both cases. |
| `--states <LIST>` | Hold graph inputs and outputs in state buffers, as a firmware that loads the model with `LoadOptions::with_states` does. `auto` pairs every graph input with the graph output of the same name, for the names that exactly one input and one output have. A comma-separated list of names pairs only those tensors, each of which must be both an input and an output (the names of the signature that the check walks, if any: exit status 2 otherwise). The memory table then has a line for the states: their bytes, which are part of the execution context, and the bytes copied after each inference. Without the option, no state is declared. |
| `--without-in-place` | Merge no in-place pair of kernels, as a firmware that loads the model with `LoadOptions::without_in_place`. Every state is then in copy mode, unless its output is its input tensor itself. |
| `--without-fusion` | Fuse no composite operator, as a firmware that loads the model with `LoadOptions::without_fusion`: each `STABLEHLO_COMPOSITE` operator is replaced by the operators of its decomposition. Without the option, the table shows a composite that loading fuses as one operator, `STABLEHLO_COMPOSITE v1 fused odml.scaled_dot_product_attention`, with its fused kernel. A fused composite inside an inlined composite also shows the name of the outer one: `STABLEHLO_COMPOSITE v1 fused odml.scaled_dot_product_attention in odml.attention_block`. |
| `--json` | One JSON document instead of the table. |
| `-h`, `--help`; `-V`, `--version` | Help; version. |

| Exit status | Meaning |
| ---: | --- |
| 0 | The model runs, and fits the budget if one is given. |
| 1 | It does not: an operator has no kernel, the model cannot be loaded (not a TFLite model, several subgraphs and not exactly one signature...), or it needs more than the budget. |
| 2 | Wrong arguments, a `--signature` key that the model does not have, a `--states` name that is not both an input and an output, that several inputs or outputs share or that the list gives twice, or the file cannot be read (message on the standard error). |

## States

A model that carries a value from one inference to the next, such as the key and value caches of a language model, has a graph input and a graph output for each value. A firmware holds each pair in one buffer with `LoadOptions::with_states`. `--states auto` declares the same pairs in the check:

```console
$ nanoglia check testdata/language-model/model.tflite --states auto
model: testdata/language-model/model.tflite (130792 bytes)
signature decode (checked): subgraph 0, inputs tokens, input_pos, kv_cache_k_0, kv_cache_v_0, kv_cache_k_1, kv_cache_v_1, mask; outputs logits, kv_cache_k_0, kv_cache_v_0, kv_cache_k_1, kv_cache_v_1
checked with: backends cmsis-nn, kernels; features float, int16, all-ops
[...]

RUNS: 121 of 121 operators have a kernel.

memory (bytes):
  graph block            20640  of which prepared kernel parameters 12720
  execution context       9936  activations 9776 + scratch 160
  states in context       8192  4 states, all in place, 0 bytes copied after each inference
  one arena for both     30591  MemoryRequirements::arena_bytes(1)
  model                 130792  borrowed where it is stored, never copied
[...]
```

(The language model of `testdata/language-model`, on a Linux aarch64 computer, 2026-12-13, on top of commit `49a287d` with the change that added the option; run again on 2026-12-14, on top of commit `acbd6b8` with the change that fuses its two attention composites; the lines cut here and the closing notes are in the guide.) The caches are updated in place: 8192 bytes of states, nothing copied, and the context has the size it has without states. With `--without-in-place`, the context is 17952 bytes and each inference copies 8192 bytes. `ModelReport` gives the bytes of the states, not a mode for each state, so the line says "all in place" or "all copied" only when the two sums decide it.

## What is checked, and with what

The tool calls `nanoglia::ModelReport::check_with_options`, which selects, plans and prepares the kernel of every operator as `Graph::load_with_options` does: a model that passes loads, given the memory. The verdict depends on what the firmware is built with, and the first lines of the output say what the tool used:

- **backends**: chosen at run time with `--backends`;
- **features**: `float`, `int16`, `single-rounding`, `all-ops` and the `op-*` features (one per operator) are Cargo features of the tool, as they are features of `nanoglia`. `float`, `int16` and `all-ops` are on by default, like in `nanoglia`; for an int8-only firmware, run `cargo run -p nanoglia-tools --no-default-features --features all-ops -- check <MODEL.tflite>`. For a firmware built with some operators only, name its `op-*` features in place of `all-ops`: the other operators are then reported without a kernel.

The check runs on your computer, not on the microcontroller:

- The kernels are those the firmware selects: selection is Rust code that does not depend on the target. One exception: ESP-NN claims no operator on targets without atomic compare-and-swap (Cortex-M0+, `riscv32imc`), where CMSIS-NN or the Rust kernels run its operators.
- Inside a kernel, the code differs: on the computer CMSIS-NN runs its portable C code and ESP-NN its ANSI C code; the Arm DSP and Helium paths and ESP-NN's ESP32-S3 kernels are built for those targets only.
- The sizes are those of the computer's build. On a 32-bit target the graph block is a little smaller (it holds pointers), and CMSIS-NN with DSP or Helium, or ESP-NN on an ESP32-S3, may ask for another scratch size: confirm the sizes on the device ([Size the memory](https://github.com/AlixANNERAUD/nanoglia/blob/main/documentation/how-to-guides/size-memory.md)).

## JSON output

| Field | Value |
| --- | --- |
| `model` | `path` and size in `bytes` of the file. |
| `backends` | The backends, in the order they are tried. |
| `features` | `float`, `int16`, `single-rounding`: whether the tool was built with each. |
| `signatures` | One object per signature of the model: `key`, `subgraph` (the index of the entry subgraph), `inputs` and `outputs` (the names that `Graph::input` and `Graph::output` give, in the order of the entry subgraph: the name of the signature, or the tensor name for an input or output that the signature does not name or names with an empty name). Empty for a model without signatures. |
| `states` | With `--states`, one object per state: `input` and `output` (names) and `input_index` and `output_index` (positions in `Graph::input` and `Graph::output`). `null` without `--states`. |
| `without_in_place` | Whether `--without-in-place` is given. |
| `without_fusion` | Whether `--without-fusion` is given. |
| `signature` | The key of the signature whose entry subgraph is checked. `null` when the check walks the only subgraph of the model without a signature, and when the model has several subgraphs, no `--signature` is given, and the model has no signature or several (the model then does not load). |
| `pointer_bits` | Pointer width of the build the sizes come from. |
| `passes` | Whether the exit status is 0. |
| `runs` | Whether the model loads. |
| `unsupported` | Number of operators without a kernel; `null` when the operators could not be listed. |
| `error` | Why the model does not load when no operator is to blame, else `null`: `code` (the wasi-nn name of the `ErrorCode`) and a `message`. |
| `memory` | When the model runs: `graph_bytes`, `context_bytes`, `persistent_bytes` (part of the graph block), `activation_bytes` and `scratch_bytes` (the two parts of a context), `state_bytes` (part of `activation_bytes`: the state buffers; 0 without states), `copied_state_bytes` (bytes that each inference copies into the states in copy mode), `arena_bytes` (`arena_bytes(1)`). Else `null`. |
| `ram_budget_bytes`, `fits` | The budget and whether `arena_bytes` fits it; `null` without `--ram` (and `fits` when the model does not run). |
| `operators` | One object per operator: `index`, `opcode` (TFLite builtin code, 32 for a custom operator), `name`, `custom`, `version`, `subgraph` (the index of the subgraph that holds the operator: the entry subgraph, or the decomposition subgraph it was inlined from), `composite` (the name of the innermost `STABLEHLO_COMPOSITE` operator whose decomposition holds the operator, `null` for an operator of the entry subgraph), `fused_composite` (the name of the composite, such as `odml.scaled_dot_product_attention`, for a `STABLEHLO_COMPOSITE` operator that loading fuses; `null` for any other operator), `inputs` and `outputs` (`tensor` index, `type`, `shape`, `constant`; `null` for an omitted optional input; for an operator of a decomposition, `tensor` is the tensor id of the inlined graph, not the index in its subgraph), then `kernel`, `backend`, `persistent_bytes` and `scratch_bytes`, or `null` for these four and an `error` as above. |

The guide [Check whether a model runs](https://github.com/AlixANNERAUD/nanoglia/blob/main/documentation/how-to-guides/check-whether-a-model-runs.md) shows the outputs and how to act on them.

## Dependencies

Only the nanoglia crates: the arguments (one command, a few options) and the JSON document are handled by hand. The three backends are always built, into a registry of the tool's own, so building the workspace with the tool does not change the features of the library the other crates are tested with.

## Versions

The tool is released with the libraries, under its own version number, and checks with the kernels of the `nanoglia` release it was built on (its `nanoglia` dependency on crates.io). Use a release of the tool built on the `nanoglia` version of your firmware: `nanoglia-tools` 0.4 is built on `nanoglia` 0.5, 0.3 on `nanoglia` 0.4, 0.2 on `nanoglia` 0.3, and 0.1 on `nanoglia` 0.2 (before the `op-*` features). Install a given release with `cargo install nanoglia-tools --version <VERSION>`.
