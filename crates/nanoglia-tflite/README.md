# nanoglia-tflite

**Read TensorFlow Lite / LiteRT `.tflite` models in `no_std` Rust, without allocating, copying or trusting them.** A zero-copy, panic-free flatbuffer verifier and reader for microcontrollers and WebAssembly, fuzzed in CI. Most applications depend on [`nanoglia`](https://crates.io/crates/nanoglia) instead, which enables this crate through its Cargo features.

A reader for TensorFlow Lite (`.tflite`) models, used by [nanoglia](https://github.com/AlixANNERAUD/nanoglia):

- **zero-copy**: tensor shapes, quantization parameters, operator inputs and constant data are views into the model bytes;
- **allocation-free**: `#![no_std]`, no `alloc`, a small flatbuffer reader of its own instead of the `flatbuffers` crate;
- **panic-free on untrusted input**: [`Model::parse`] verifies the whole flatbuffer once (offsets, vtables, vectors, strings, indices), and every accessor stays bounds-checked afterwards;
- **no alignment assumption**: metadata is read byte by byte, so the model can live anywhere in flash or RAM.

Tensors and operators are converted into the [`nanoglia_core`] vocabulary: [`TensorDesc`](nanoglia_core::TensorDesc),
[`OpCode`](nanoglia_core::OpCode) and [`OpOptions`](nanoglia_core::OpOptions).

A model can have several subgraphs ([`Model::subgraph`]) and signatures ([`Model::signature`]): named entry points, such
as `decode` in a language model, each with an entry subgraph and names for its inputs and outputs. The options of a
`STABLEHLO_COMPOSITE` operator ([`CompositeOptions`](nanoglia_core::CompositeOptions)) give the name of the operation
and the index of its decomposition subgraph; the attributes stay raw FlexBuffer bytes.

```rust,no_run
# fn main() -> nanoglia_core::Result<()> {
# let bytes: &[u8] = &[];
use nanoglia_tflite::Model;

let model = Model::parse(bytes)?;
let graph = model.subgraph(0)?;
for i in 0..graph.operator_count() {
    let op = graph.operator(i)?;
    for input in op.inputs.iter().filter(|&t| t >= 0) {
        let tensor = graph.tensor(input as usize)?;
        let _ = (tensor.dtype, tensor.dims, tensor.data);
    }
}
# Ok(())
# }
```
