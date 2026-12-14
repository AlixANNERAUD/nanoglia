# Reduce the code size

nanoglia loads models at run time, so the linker cannot know which
kernels your firmware needs and keeps them all. This guide links only
the kernels of the operators your models use, with the `op-*` Cargo
features. The sizes this saves on a Cortex-M4F firmware are in
[Memory](../reference/memory.md#code-size).

You need the `.tflite` files of every model the firmware will load. A
model that uses an operator you left out fails to load.

## 1. List the operators of your models

Run `nanoglia check` on each model
([Check whether a model runs](check-whether-a-model-runs.md)); from a
clone of the repository:

```sh
cargo run -p nanoglia-tools -- check testdata/mlperf-tiny/kws_ref_model.tflite
```

The `operator` column names the operator of each line, and the `kernel`
column the backend that runs it:

```text
 #  operator              inputs                    outputs          kernel
 0  CONV_2D v3            int8[1,49,10,1] +2 const  int8[1,25,5,64]  cmsis-nn/conv2d_s8
 1  DEPTHWISE_CONV_2D v3  int8[1,25,5,64] +2 const  int8[1,25,5,64]  cmsis-nn/depthwise_conv2d_s8
...
 9  AVERAGE_POOL_2D v2    int8[1,25,5,64]           int8[1,1,1,64]   cmsis-nn/average_pool2d_s8
10  RESHAPE v1            int8[1,1,1,64] +1 const   int8[1,64]       rust/reshape
11  FULLY_CONNECTED v4    int8[1,64] +2 const       int8[1,12]       cmsis-nn/fully_connected_s8
12  SOFTMAX v2            int8[1,12]                int8[1,12]       cmsis-nn/softmax_s8
```

This model uses six operators: `CONV_2D`, `DEPTHWISE_CONV_2D`,
`AVERAGE_POOL_2D`, `RESHAPE`, `FULLY_CONNECTED` and `SOFTMAX`. Take the
union over all your models. A later version of the tool will print the
list of features itself.

A `STABLEHLO_COMPOSITE` operator is not in the list: loading replaces
it by the operators of its decomposition, and the check shows them in
its place, as `MUL v1 in odml.rms_norm`. Name the features of these
operators. A model runs without the feature `op-stablehlo-composite`: it
adds the fused kernels of some composites
([Fused composites](../reference/supported-operators.md#fused-composites)).
With it (and `float`), `nanoglia check` lists an attention composite as
one `STABLEHLO_COMPOSITE` operator with the kernel `rust/attention_f32`,
and the operators of its decomposition do not run: their features are
needed only by the other operators of the model.

## 2. Name their features

The feature of an operator is its name in lower case, with dashes in
place of underscores, after `op-`: `CONV_2D` gives `op-conv-2d`,
`RELU_N1_TO_1` gives `op-relu-n1-to-1`. In a program,
`BuiltinOp::feature()` returns it. The table of
[Cargo features](../reference/features.md#operator-features) lists them
all.

## 3. Turn the default features off and list yours

The default features include `all-ops`, every operator. Turn them off
and name the backends, the types and the operators:

```toml
[dependencies]
nanoglia = { version = "0.3", default-features = false, features = [
  "cmsis-nn",
  "kernels",
  "op-average-pool-2d",
  "op-conv-2d",
  "op-depthwise-conv-2d",
  "op-fully-connected",
  "op-reshape",
  "op-softmax",
] }
```

- **Backends.** Keep the backends of the `kernel` column: `cmsis-nn`
  for `cmsis-nn/...`, `kernels` for `rust/...`, and `esp-nn` if you use
  it. An operator feature reaches every backend you enable.
- **Types.** The model above is int8, so `float` and `int16` are left
  out. Add `float` if a model computes in float32 and `int16` if it is
  a 16x8 model: an operator feature covers every type, but its float32
  and int16 kernels are only built with these features
  ([Cargo features](../reference/features.md)).
- **Operators.** One `op-*` feature per operator of step 1.

`examples/nano33ble/Cargo.toml` is this configuration, and
`examples/train-to-device/Cargo.toml` the one of the gesture classifier
of the [tutorial](../tutorials/train-and-deploy.md).

From C, the CMake project takes the operator names instead
([Use nanoglia from C](use-from-c.md)):

```sh
cmake -S crates/nanoglia-c -B build-firmware -DNANOGLIA_CARGO_TARGET=thumbv7em-none-eabihf \
      -DNANOGLIA_INT8_ONLY=ON \
      "-DNANOGLIA_OPERATORS=CONV_2D;DEPTHWISE_CONV_2D;AVERAGE_POOL_2D;RESHAPE;FULLY_CONNECTED;SOFTMAX"
```

## 4. Check that your models still load

Load every model with the new features before flashing: in a host test
of your crate, or with the tool built with the same features, which
then reports an operator you forgot without a kernel:

```sh
cargo run -p nanoglia-tools --no-default-features \
    --features op-average-pool-2d,op-conv-2d,op-depthwise-conv-2d,op-fully-connected,op-reshape,op-softmax \
    -- check testdata/mlperf-tiny/kws_ref_model.tflite
```

It must end with `RUNS: 13 of 13 operators have a kernel.` On the
device, a model with an operator that was left out fails in
`Graph::load_in` with `Detail::UnsupportedOp { op_index, opcode }`,
which names the operator ([Errors](../reference/errors.md)); it never
panics. `BuiltinOp(opcode).name()` and `.feature()` give its name and
the feature to add.

## 5. Measure

Compare the sizes before and after:

```sh
cargo build --release
arm-none-eabi-size target/thumbv7em-none-eabihf/release/your-firmware
```

`text` is the flash used by code and constants, your model included if
it is a constant of the program.

## What stays

- Code that does not depend on the operators: the model verifier and
  reader, the memory planner, the interpreter.
- Code shared by several operators, when one of them is on: for
  example the Rust `ADD` kernel also computes `SUB`, `MUL` and `DIV`.
  The backend still refuses the operators whose feature is off.
- When a firmware must run models it does not know yet, keep `all-ops`:
  a model received later may use any operator.

Other savings: `opt-level = "s"` or `"z"`, `lto = "fat"` and
`codegen-units = 1` in the release profile, as in
`examples/nano33ble/Cargo.toml`.

`opt-level = "s"` or `"z"` also compiles CMSIS-NN for size, and its
kernels are then much slower: on a Nano 33 BLE, an MLPerf Tiny model
takes 14.5 % to 71 % longer than at `opt-level = 3`. Compile CMSIS-NN at
`-O2` and keep the rest for size:

```toml
[profile.release.package.nanoglia-cmsis-nn-sys]
opt-level = 2
```

This gives the time of `opt-level = 3` within 3.7 % for 1.5 % more code
on that board. The figures are in
[Performance](../reference/performance.md#optimization-level).
