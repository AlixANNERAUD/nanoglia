# Export a small language model

This guide exports a small decoder-only language model to a `.tflite`
file that nanoglia runs, then runs it one token at a time. The recipe is
`tools/llm-export` in this repository. It takes a
[llama2.c](https://github.com/karpathy/llama2.c) checkpoint, or a model
with random weights, and calls the generative converter of
[litert-torch](https://github.com/google-ai-edge/litert-torch).

The recipe was checked with stories260K, a model of 260 thousand
parameters trained on the TinyStories data set: nanoglia gives the
logits of LiteRT's reference kernels bit for bit over 32 greedy steps
(sections 2 to 5 of this guide, on an x86_64 Linux computer on 2026-12-13,
at commit `4363391`, before states existed: the caches were pinned
inputs). The model of the golden case
`testdata/language-model` comes from the same recipe with random
weights. The golden case also passes on the emulated Cortex-M4F, M33,
M0+ and riscv32imc cores of `mise run test-emulated`, but no board has
run a language model (issue #2).

## What the recipe writes

The model is a Llama-style transformer: RMS normalization,
grouped-query attention with rotary position embeddings, a SwiGLU
feed-forward block and an output layer. The export has these
properties:

- **One signature, `decode`**, which computes one token. There is no
  prefill signature: the application feeds the prompt one token at a
  time.
- **The key and value caches are inputs and outputs.** Each step reads
  the caches and returns them with one more row written.
- **The attention mask is an input** (`mask_as_input`). Without it, the
  converter builds the mask inside the model with `GATHER_ND`, `SELECT`,
  `LOGICAL_AND`, `REDUCE_ALL` and an int32 `ADD`, which nanoglia does
  not run.
- **int8 weights, float32 activations** (dynamic int8 quantization):
  the linear layers are hybrid `FULLY_CONNECTED` operators and the
  embedding is a hybrid `EMBEDDING_LOOKUP`.
- The normalizations and the attention are `STABLEHLO_COMPOSITE`
  operators (`odml.rms_norm`, `odml.scaled_dot_product_attention`).
  nanoglia replaces each one by the operators of its decomposition
  when it loads the model, except an attention that it fuses: with the
  features `op-stablehlo-composite` and `float`, it runs with the
  kernel `rust/attention_f32`
  ([Fused composites](../reference/supported-operators.md#fused-composites)),
  which needs less memory.

The inputs and outputs of `decode` are:

| Name | Direction | Type and shape | Contents |
| --- | --- | --- | --- |
| `tokens` | input | int32 `[1, 1]` | The token of this step |
| `input_pos` | input | int32 `[1]` | Its position, from 0 |
| `kv_cache_k_<layer>`, `kv_cache_v_<layer>` | input and output | float32 `[1, cache length, key and value heads, head size]` | The keys and values of each layer, one row per position. Zeros before the first step |
| `mask` | input | float32 `[1, 1, 1, cache length]` | 0 for the positions from 0 to `input_pos`, minus infinity after |
| `logits` | output | float32 `[1, 1, vocabulary]` | The score of each token for the next position |

The cache length is fixed when you export: the model computes at most
that many positions.

## 1. Install the requirements

- [uv](https://docs.astral.sh/uv/), or `mise install` in the repository,
  which installs it.
- **Linux on x86_64, or macOS on Apple silicon.** litert-converter, a
  dependency of litert-torch, ships wheels for these two systems only.
  The recipe has run on Linux x86_64 only; `uv.lock` holds the macOS
  arm64 wheels, but no macOS computer has run it.

`tools/llm-export` is its own uv project. Its `uv.lock` pins torch
2.14.1 (CPU wheels), litert-torch 0.10.0 and ai-edge-litert 2.3.0, the
LiteRT version of the golden data of nanoglia. It also installs
TensorFlow 2.22.0: litert-torch 0.10.0 imports it without declaring it
(issue #92).

## 2. Export a model

From a llama2.c checkpoint, here stories260K from
[karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K):

```sh
cd tools/llm-export
curl -LO https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/stories260K.pt
echo "eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1  stories260K.pt" | sha256sum -c
uv run --locked python -I export.py --checkpoint stories260K.pt --cache-length 128 --output stories260K.tflite
```

The script reads the dimensions from the checkpoint and writes
`stories260K.tflite` (506768 bytes) and `stories260K.json`.

With random weights, give a seed and the dimensions. These are the
values of the golden case. They are also the defaults, except
`--cache-length` (default 128):

```sh
uv run --locked python -I export.py --random --seed 0 --dim 32 --layers 2 --heads 4 --key-value-heads 2 --vocabulary 128 --hidden 96 --cache-length 32 --output random.tflite
```

| Option | Meaning |
| --- | --- |
| `--checkpoint <file.pt>` | A llama2.c checkpoint (`model_args` and `model`, as `train.py` saves them) |
| `--random` | Random weights instead, drawn from `--seed` |
| `--output <file.tflite>` | The model to write. The JSON description goes next to it, with the suffix `.json` |
| `--cache-length <n>` | Positions in the caches (default 128). At most the maximum sequence length of the checkpoint |
| `--dim`, `--layers`, `--heads`, `--key-value-heads`, `--vocabulary`, `--hidden` | The dimensions of a random model: embedding size, layers, query heads, key and value heads, tokens, feed-forward size |

The JSON file lists the inputs and outputs in the order of nanoglia's
indices (`Graph::input`, `Graph::output`), with their signature names,
types and shapes, then the dimensions of the model and the cache length:

```json
{
  "signature": "decode",
  "configuration": {"dim": 32, "layers": 2, "heads": 4, "key_value_heads": 2, "vocabulary": 128, "hidden": 96, "max_sequence_length": 32, "norm_epsilon": 1e-05, "head_size": 8},
  "cache_length": 32,
  "mask": {"visible": 0.0, "masked": "-inf"},
  "inputs": [
    {"index": 0, "name": "tokens", "dtype": "int32", "shape": [1, 1]},
    {"index": 1, "name": "input_pos", "dtype": "int32", "shape": [1]},
    {"index": 2, "name": "kv_cache_k_0", "dtype": "float32", "shape": [1, 32, 2, 8]},
    ...
```

The file of the golden case is `testdata/language-model/model.json`.

## 3. Check that nanoglia runs it

```sh
cargo run -p nanoglia-tools -- check stories260K.tflite
```

```text
model: stories260K.tflite (506768 bytes)
signature decode (checked): subgraph 0, inputs tokens, input_pos, kv_cache_k_0, kv_cache_v_0, kv_cache_k_1, kv_cache_v_1, kv_cache_k_2, kv_cache_v_2, kv_cache_k_3, kv_cache_v_3, kv_cache_k_4, kv_cache_v_4, mask; outputs logits, kv_cache_k_0, kv_cache_v_0, kv_cache_k_1, kv_cache_v_1, kv_cache_k_2, kv_cache_v_2, kv_cache_k_3, kv_cache_v_3, kv_cache_k_4, kv_cache_v_4
checked with: backends cmsis-nn, kernels; features float, int16, all-ops
[...]
RUNS: 367 of 367 operators have a kernel.

memory (bytes):
  graph block            77280  of which prepared kernel parameters 42160
  execution context     279776  activations 279600 + scratch 176
  one arena for both    357071  MemoryRequirements::arena_bytes(1)
  model                 506768  borrowed where it is stored, never copied
```

The memory figures of the two models, from `nanoglia check` (64-bit
build; see [Check whether a model runs](check-whether-a-model-runs.md)).
The row of stories260K comes from an x86_64 Linux computer on
2026-12-13, at commit `a54ff97`:

| Model | Model file | Graph block | Execution context | One arena for both |
| --- | --- | --- | --- | --- |
| stories260K, 5 layers, cache of 128 | 506768 | 77280 | 279776 | 357071 |
| `testdata/language-model`, 2 layers, cache of 32 | 130792 | 20592 | 9936 | 30543 |

The row of `testdata/language-model` comes from `nanoglia check` on an
aarch64 Linux computer on 2026-12-13, with the tree of commit `5d40c8c`, with the kernels of `DYNAMIC_UPDATE_SLICE`, `RESHAPE`, `SQUEEZE`
and `EXPAND_DIMS` running in place (the planner merges their input and
output, see [In-place pairs](../reference/memory.md#in-place-pairs)). Before
that change the execution context took 23024 bytes and one arena 53039
bytes. The graph block and the arena of this row were run again on
2026-12-14, on the same computer, with the change that made the planner's
working memory share its bytes with the prepared parameters (on top of commit
`3b1405e`): the graph block went from 30000 to 24880 bytes. The row was
run again on 2026-12-14, on the same computer, with the change that fuses
the two attention composites (on top of commit `acbd6b8`): the graph
block went from 24880 to 20592 bytes, the execution context from 21008
to 9936 bytes and one arena from 45903 to 30543 bytes. The row of
stories260K comes from a build before these changes and has not been
measured again. With the four caches
declared as states (`nanoglia check testdata/language-model/model.tflite
--states auto`, on the same computer on 2026-12-14, on top of commit
`acbd6b8` with the fusion), the execution context
stays at 9936 bytes and the check reports 8192 bytes of states with
nothing copied after an inference. The graph block grows to 20640 bytes
(it holds the table of the states) and one arena to 30591. The planner does not merge a
pinned input, so pinned caches would still be copied by
`DYNAMIC_UPDATE_SLICE`; the caches of step 4 are states, which the planner
does merge.

The caches take most of the execution context: in stories260K, each of
the 10 cache inputs holds 128 × 4 × 8 float32 values (16 KiB), and each
cache output as many.

## 4. Run it with nanoglia

The model has several subgraphs (the decompositions of its composite
operators) and one signature: `Graph::load_in` and `Graph::load_with`
load the signature `decode` without a key. Find the inputs and outputs
by their names.

At each step, the application:

1. writes the token, its position and the mask;
2. runs `compute`;
3. reads the logits and chooses the next token (here the largest
   logit).

It does not touch the caches. Declare each cache as a state when you
load the graph (`LoadOptions::with_states`): a state is a cache input and
the cache output of the same name, held in one buffer of the execution
context. `DYNAMIC_UPDATE_SLICE` writes the new row of each cache into
this buffer, in place, and the next step reads it. A new context starts
with zeros in its states: create a new context to start a new text.

The tokenizer is not part of the model: the application turns text into
token numbers and back. For stories260K, the tokenizer is
`tok512.model` (SentencePiece) next to the checkpoint, or `tok512.bin`,
the same vocabulary in the format of llama2.c, and token 1 starts a
text. The library of
[`examples/nano33ble-language-model`](../../examples/nano33ble-language-model)
has a `no_std` port of llama2.c's encoder and decoder for `tok512.bin`.

This is the loop of `crates/nanoglia/tests/language_model.rs`, shortened.
It builds the `StatePair`s from the names of the inputs. It loads with
`Global`, which needs the `alloc` feature of nanoglia
(`nanoglia = { version = "...", features = ["alloc"] }`):

```rust
use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{Encoding, Graph, LoadOptions, Registry, StatePair, Target};

fn generate(model: &[u8], first_token: i32, steps: usize) -> Vec<i32> {
    // The caches are the inputs named `kv_cache_...` and the outputs of the same names.
    // A first load without options gives the indices.
    let probe = Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, Global).unwrap();
    let states: Vec<StatePair> = probe
        .inputs()
        .enumerate()
        .filter(|(_, input)| input.name.starts_with("kv_cache_"))
        .map(|(input, desc)| StatePair {
            input,
            output: probe.output_index(desc.name).unwrap(),
        })
        .collect();

    let options = LoadOptions::new().with_states(&states);
    let registry = Registry::default();
    let graph = Graph::load_with_options(
        &registry, &[model], Encoding::Autodetect, Target::Auto, options, Global,
    )
    .unwrap();
    assert!(graph.states().all(|state| state.in_place));
    let mut context = graph.init_execution_context_in(Global).unwrap();
    let input = |name: &str| graph.input_index(name).unwrap();
    let logits_output = graph.output_index("logits").unwrap();
    // The mask has one float32 value per position of the caches.
    let length = graph.input(input("mask")).unwrap().byte_len().unwrap() / 4;

    let mut token = first_token;
    let mut tokens = Vec::new();
    for step in 0..steps.min(length) {
        context.set_input(input("tokens"), &token.to_le_bytes()).unwrap();
        context.set_input(input("input_pos"), &(step as i32).to_le_bytes()).unwrap();
        let mut mask = context.input_mut(input("mask")).unwrap();
        for (i, value) in mask.as_mut_slice::<f32>().unwrap().iter_mut().enumerate() {
            *value = if i <= step { 0.0 } else { f32::NEG_INFINITY };
        }
        context.compute().unwrap();

        let logits = context.output(logits_output).unwrap();
        let logits = logits.as_slice::<f32>().unwrap();
        let mut best = 0;
        for (i, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = i;
            }
        }
        token = best as i32;
        tokens.push(token);
    }
    tokens
}
```

The test runs the same loop three times and compares the logits of each
step with LiteRT's bit for bit: with the caches as states in place, as
states in copy mode, and as pinned inputs (below).

In a firmware, load into an `Arena` instead of `Global` (see
[Size the memory](size-memory.md)), and size it with the same options:
`MemoryRequirements::compute_with_options` with the same states. The
memory of the caches is in the execution context. For
`testdata/language-model`, the context takes 9936 bytes with the four
caches as states in place, the same as without any option, and 17952
bytes with the caches pinned
([Memory](../reference/memory.md#states) gives the figures, with the
machine, the date and the commit).

### If a step fails

In place, the operators write each cache while they run. A step that
fails (an error from `compute`, a cancellation, an `Observer` that
interrupts it) can leave a cache with a row half written. If the
application retries a step, it can load with `without_in_place()`
(`LoadOptions::without_in_place`): every state is then in copy mode, the
model writes the new cache into a buffer of its own, and `compute` copies
it into the state only when the step succeeds. The context is larger:
17952 bytes for `testdata/language-model`, and the end of each step
copies 8192 bytes ([Memory](../reference/memory.md#states)). From C, set
`states`, `state_count` and `forbid_in_place` in `nanoglia_load_options`
([Use nanoglia from C](use-from-c.md)).
`nanoglia check --states auto --without-in-place` shows these sizes
([Check whether a model runs](check-whether-a-model-runs.md#4-declare-states)).

### Pinned inputs instead

If you cannot declare states, pin the cache inputs
(`LoadOptions::with_pinned_inputs`). Their contents then stay in the
execution context from one step to the next, and the application copies
only the row that the step wrote, after each `compute`: the model writes
the new cache into the output, not into the input. The C API has this
option (see [Use nanoglia from C](use-from-c.md)). In the code above,
load with `LoadOptions::new().with_pinned_inputs(&pinned)` instead of
`with_states`, where `pinned` holds the `input` of each `StatePair`, and
remove the assertion on `graph.states()`. After `context.compute()`, call
`copy_new_rows(&mut context, &states, step, length)`:

```rust
use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{ExecutionContext, StatePair};

// `pairs` holds the `StatePair`s of the code above, `length` the number of positions.
fn copy_new_rows(
    context: &mut ExecutionContext<'_, '_, Global, Global>,
    pairs: &[StatePair],
    step: usize,
    length: usize,
) {
    // The step wrote the row of `step` in each cache output: copy that row only.
    for pair in pairs {
        let bytes = context.output(pair.output).unwrap().bytes();
        let row = bytes.len() / length;
        let written = bytes[step * row..(step + 1) * row].to_vec();
        let mut cache = context.input_mut(pair.input).unwrap();
        cache.bytes_mut()[step * row..(step + 1) * row].copy_from_slice(&written);
    }
}
```

Pinning has a cost that states do not have. A pinned input shares its
memory with no other tensor, so the execution context grows. For
stories260K, measured with `MemoryRequirements::compute_with_options` on
the same computer, date and commit as the table of section 3, the
execution context takes 427440 bytes with the 10 cache inputs pinned,
against 279776 bytes without.

Without pinned inputs and without states, an output can share memory
with an input that is not pinned: writing one cache input can overwrite
a cache output that you have not read yet. After each `compute`, first
copy every cache output into buffers of your own, then write the cache
inputs from them with `set_input`. The contexts are smaller, but each
step copies every cache twice.

With stories260K, the 32 tokens after token 1 decode to "Once upon a
time, there was a little girl named Lily. She loved to play outside in
the park. One" (same computer, date and commit as the introduction,
with the caches pinned).

## 5. Check the output against LiteRT

`golden.py` runs greedy decoding with LiteRT's reference kernels and
writes the tokens and the logits of each step:

```sh
uv run --locked python -I golden.py stories260K.tflite stories260K-golden --steps 32
```

It writes into `stories260K-golden/`:

- `greedy.json` (the first token, the number of steps and the token of
  each step) and `greedy_logits.bin` (the logits of every step,
  little-endian float32);
- `step_5/`, a golden case of one step in the format of
  [`testdata/`](../../testdata/README.md): the inputs LiteRT received at
  step 5, caches included, and the outputs it computed.

Compare your outputs with `greedy_logits.bin` bit for bit, as
`crates/nanoglia/tests/language_model.rs` does. This test reads another
directory from `NANOGLIA_LANGUAGE_MODEL_DIR`: give it a directory with
the model, its JSON description and the files of `golden.py`:

```sh
mkdir -p stories260K-golden
cp stories260K.tflite stories260K-golden/model.tflite
cp stories260K.json stories260K-golden/model.json
NANOGLIA_LANGUAGE_MODEL_DIR=$PWD/stories260K-golden cargo test -p nanoglia --test language_model
```

Or run the case of one step with the golden test:

```sh
NANOGLIA_GOLDEN_DIR=$PWD/stories260K-golden cargo test -p nanoglia --test golden -- --nocapture
```

`golden.py` refuses a model that holds an int8 weight of -128: for this
value, the hybrid `FULLY_CONNECTED` of LiteRT 2.3 on x86 gives a wrong
result (issue #73), so LiteRT's output would not be a reference. The
converter writes weights from -127 to 127.

## Limits

- **int8 weights only.** The recipe uses dynamic int8 quantization;
  the activations are float32, so the model needs the `float` feature
  of nanoglia. nanoglia has no kernel for the int4 weights in blocks of
  litert-torch's int4 recipe, so the recipe does not offer it.
- **Decode only.** There is no prefill signature: a prompt of n tokens
  takes n steps.
- **The caches are inputs and outputs of the model.** Declared as
  states in place, they live in one buffer each and cost no copy. A failed step
  can leave a cache partly written: load with `without_in_place()` if
  the application retries a step (see step 4). `nanoglia check
  --states auto` sizes the states. The C API has states too.
- **A fixed cache length.** The model computes at most the number of
  positions given to `--cache-length`.
- **Tensor names take room.** The converter gives each tensor a long
  name (a module path or a location of the compiler): in the
  130792-byte model of the golden case, the names take 61831 bytes and
  the int8 weights 32768 (counted with the flatbuffer schema of
  ai-edge-litert 2.3.0). nanoglia reads the names in place and does not
  copy them.
- **Host only.** No board has run a language model (issue #2). On a
  microcontroller, float32 arithmetic is slow without a floating-point
  unit. [`examples/nano33ble-language-model`](../../examples/nano33ble-language-model)
  is a firmware for the Arduino Nano 33 BLE that embeds an export of this
  recipe and its vocabulary, and talks to the user over the USB serial
  port; no board has run it yet.

## See also

- [Check whether a model runs](check-whether-a-model-runs.md): the
  signatures and the memory of a model.
- [Size the memory](size-memory.md): a static arena for a firmware.
- [Convert a PyTorch model](convert-a-pytorch-model.md): full-integer
  models of other kinds.
- [`testdata/README.md`](../../testdata/README.md): the golden case of
  the language model.
