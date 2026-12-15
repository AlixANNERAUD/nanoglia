//! Runs the whole loading path on arbitrary bytes: the model report, the memory requirements,
//! `Graph::load_with_options` (with and without fusion, with and without in-place pairs, with a
//! pinned input, with a state, by each signature name), and, for some of these loads, one
//! execution context and two inferences.
//!
//! An error is a valid result. A panic, an overflow, a sanitizer report or an out-of-memory is a
//! bug, and so is a disagreement between the functions that must agree: the report, the memory
//! requirements and the loaded graph describe the same memory.
//!
//! The inference cost is bounded, but not exactly: the target runs an inference only for the
//! base options of each signature, for the options with a state, and for the default registry,
//! and only for a graph of at most `MAX_INFERENCE_OPERATORS` operators and
//! `MAX_INFERENCE_CONTEXT` bytes of context. A valid model that is still slow (a large
//! convolution) can make libFuzzer report a timeout: that is not a bug of nanoglia. Check the
//! reported input with `cargo fuzz run load <file>` before you call it a failure.

#![no_main]

use core::ops::ControlFlow;
use libfuzzer_sys::fuzz_target;
use nanoglia::core::backend::Backend;
use nanoglia::{
    Allocator, Arena, Detail, Encoding, Global, Graph, LoadOptions, MemoryRequirements,
    ModelReport, Observer, OpInfo, OperatorReport, Registry, StatePair, Target,
};
use nanoglia_tflite::Model;

/// The largest arena (graph block and one execution context) that the target allocates. A model
/// that needs more is only checked and sized: it would make every run slow.
const ARENA_CAP: usize = 1 << 20;
/// The most operators of a graph that the target runs.
const MAX_INFERENCE_OPERATORS: usize = 256;
/// The largest execution context, in bytes, of a graph that the target runs.
const MAX_INFERENCE_CONTEXT: usize = 256 << 10;
/// Size of the arena for a model that the report refuses: loading must fail, never run.
const REFUSED_ARENA: usize = 64 << 10;
/// The number of signatures that the target loads by name.
const MAX_SIGNATURES: usize = 4;

/// The registry without ESP-NN: the CMSIS-NN kernels are tried first, and run for the operators
/// that ESP-NN would take with the default registry.
static CMSIS_BACKENDS: &[&dyn Backend] = &[&nanoglia_cmsis_nn::BACKEND, &nanoglia_kernels::BACKEND];

/// A copy of the model bytes with the alignment of a real model in flash.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Chunk([u8; 16]);

struct Aligned {
    chunks: Vec<Chunk>,
    len: usize,
}

impl Aligned {
    fn new(bytes: &[u8]) -> Self {
        let mut chunks = vec![Chunk([0; 16]); bytes.len().div_ceil(16)];
        // SAFETY: `Chunk` is `repr(C)` and holds 16 bytes without padding: the vector is
        // `16 * chunks.len()` initialised bytes.
        let view = unsafe {
            core::slice::from_raw_parts_mut(chunks.as_mut_ptr().cast::<u8>(), chunks.len() * 16)
        };
        view[..bytes.len()].copy_from_slice(bytes);
        Self {
            chunks,
            len: bytes.len(),
        }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: as in `new`; `len` is at most `16 * chunks.len()`.
        unsafe { core::slice::from_raw_parts(self.chunks.as_ptr().cast::<u8>(), self.len) }
    }
}

/// Fills `bytes` with xorshift output: every bit pattern, so float inputs hold NaN and infinity.
fn fill(bytes: &mut [u8], state: &mut u64) {
    for byte in bytes {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *byte = *state as u8;
    }
}

/// Reads everything that a report exposes for one operator.
fn visit_report(op: &OperatorReport<'_>) {
    let _ = (op.index(), op.subgraph(), op.version(), op.opcode());
    let _ = op.composite().map(|options| options.name.len());
    let _ = op.fused_composite().map(|options| options.name.len());
    for i in 0..=op.input_count() {
        let _ = op.input(i);
    }
    for i in 0..=op.output_count() {
        let _ = op.output(i);
    }
    if let Ok(kernel) = op.kernel() {
        let _ = (kernel.name, kernel.backend, kernel.kind, kernel.plan);
    }
    let _ = format!("{op:?}");
}

/// Reads every tensor of every operator while the inference runs.
struct Reader;

impl Observer for Reader {
    fn before(&mut self, op: &OpInfo<'_>) -> ControlFlow<()> {
        let _ = (op.index(), op.kernel_name(), op.opcode());
        for i in 0..op.input_count() {
            if let Ok(tensor) = op.input(i) {
                let _ = tensor.bytes().first();
            }
        }
        ControlFlow::Continue(())
    }

    fn after(&mut self, op: &OpInfo<'_>, result: &nanoglia::Result<()>) {
        if result.is_ok() {
            for i in 0..op.output_count() {
                if let Ok(tensor) = op.output(i) {
                    let _ = tensor.bytes().last();
                }
            }
        }
    }
}

/// Checks, sizes and loads `model` with `options`, and runs it if `infer` is `true` and the graph
/// is small enough. Returns a pair of an input and an
/// output of the graph that have the same type and shape, if the model loaded.
fn exercise<'m>(
    registry: &Registry<'m>,
    model: &'m [u8],
    options: LoadOptions<'_>,
    infer: bool,
    seed: u64,
) -> Option<StatePair> {
    let report = ModelReport::check_with_options(
        registry,
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        options,
        Global,
        |op| visit_report(op),
    );
    let required = MemoryRequirements::compute_with_options(
        registry,
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        options,
        Global,
    );
    let Ok(report) = report else {
        // The report refuses the bytes as a model: so does the sizing, and so does loading.
        let mut buffer = vec![0u8; REFUSED_ARENA];
        let arena = Arena::new(&mut buffer);
        assert!(required.is_err());
        assert!(load(registry, model, options, &arena).is_err());
        return None;
    };
    let size = match &report.memory {
        Ok(memory) => {
            assert_eq!(required, Ok(memory.requirements()));
            let size = memory.requirements().arena_bytes(1);
            if size > ARENA_CAP {
                return None;
            }
            size
        }
        Err(_) => {
            assert!(required.is_err());
            REFUSED_ARENA
        }
    };
    let mut buffer = vec![0u8; size];
    let arena = Arena::new(&mut buffer);
    let graph = match load(registry, model, options, &arena) {
        Ok(graph) => graph,
        Err(error) => {
            match &report.memory {
                // A model whose memory the report refuses fails to load with the same error,
                // unless the small arena of a refused model is too small.
                Err(expected) => {
                    if !matches!(error.detail, Detail::OutOfMemory { .. }) {
                        assert_eq!(&error, expected);
                    }
                }
                // The arena has the size that the report gives: running out of it means that
                // the sizing and the loader disagree.
                Ok(_) => assert!(
                    !matches!(error.detail, Detail::OutOfMemory { .. }),
                    "the arena of arena_bytes(1) is too small to load: {error:?}"
                ),
            }
            return None;
        }
    };
    let memory = report
        .memory
        .expect("a model that loads runs, as the report says");
    assert_eq!(graph.memory_requirements(), memory.requirements());
    assert_eq!(graph.operator_count(), report.operators);
    for i in 0..=graph.operator_count() {
        let _ = graph.kernel_name(i);
    }
    let _ = graph.signature_key();
    let _ = graph.states().count();
    for i in 0..=graph.input_count() {
        let _ = graph.input(i);
    }
    for i in 0..=graph.output_count() {
        let _ = graph.output(i);
    }
    let mut pair = None;
    for (i, input) in graph.inputs().enumerate() {
        let _ = graph.input_index(input.name);
        for (o, output) in graph.outputs().enumerate() {
            if pair.is_none() && input.dtype == output.dtype && input.dims == output.dims {
                pair = Some(StatePair {
                    input: i,
                    output: o,
                });
            }
        }
    }
    for output in graph.outputs() {
        let _ = graph.output_index(output.name);
    }

    if !infer
        || graph.operator_count() > MAX_INFERENCE_OPERATORS
        || graph.context_bytes() > MAX_INFERENCE_CONTEXT
    {
        return pair;
    }
    let mut context = graph
        .init_execution_context_in(&arena)
        .expect("the arena holds the graph and one context");
    let mut state = seed | 1;
    for round in 0..2 {
        for i in 0..graph.input_count() {
            if let Ok(mut input) = context.input_mut(i) {
                fill(input.bytes_mut(), &mut state);
            }
        }
        let result = if round == 0 {
            context.compute()
        } else {
            context.compute_with(&mut Reader)
        };
        if result.is_ok() {
            for i in 0..graph.output_count() {
                if let Ok(output) = context.output(i) {
                    let _ = (output.bytes().first(), output.bytes().last());
                    let _ = context.output_by_name(output.name());
                }
            }
        }
    }
    pair
}

fn load<'m, A: Allocator>(
    registry: &Registry<'m>,
    model: &'m [u8],
    options: LoadOptions<'_>,
    alloc: A,
) -> nanoglia::Result<Graph<'m, A>> {
    Graph::load_with_options(
        registry,
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        options,
        alloc,
    )
}

fuzz_target!(|bytes: &[u8]| {
    let aligned = Aligned::new(bytes);
    let model = aligned.bytes();
    let seed = bytes
        .iter()
        .take(4096)
        .fold(bytes.len() as u64, |hash, &b| {
            (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });

    // The bytes at an odd address: the allocator returns an aligned buffer, so its byte 1 is at an
    // odd address. A constant that is misaligned for its type is an error, not a panic.
    let mut shifted = vec![0u8; bytes.len() + 1];
    shifted[1..].copy_from_slice(bytes);
    let _ = ModelReport::check_in(
        &[&shifted[1..]],
        Encoding::Autodetect,
        Target::Auto,
        Global,
        |op| visit_report(op),
    );

    // The signature keys, to load each subgraph by name.
    let keys: Vec<&str> = Model::parse(model)
        .map(|parsed| {
            (0..parsed.signature_count().min(MAX_SIGNATURES))
                .filter_map(|i| parsed.signature(i).ok())
                .map(|signature| signature.key())
                .collect()
        })
        .unwrap_or_default();

    let cmsis = Registry::new(CMSIS_BACKENDS);
    let mut variants = vec![LoadOptions::new()];
    variants.extend(
        keys.iter()
            .map(|key| LoadOptions::new().with_signature(key)),
    );
    for base in variants {
        let pair = exercise(&cmsis, model, base, true, seed);
        exercise(&cmsis, model, base.without_fusion(), false, seed);
        exercise(&cmsis, model, base.without_in_place(), false, seed);
        exercise(&cmsis, model, base.with_pinned_inputs(&[0]), false, seed);
        if let Some(pair) = pair {
            let pairs = [pair];
            exercise(&cmsis, model, base.with_states(&pairs), true, seed);
            exercise(
                &cmsis,
                model,
                base.with_states(&pairs).without_in_place(),
                false,
                seed,
            );
        }
    }
    // The default registry: ESP-NN first.
    let default = Registry::default();
    exercise(&default, model, LoadOptions::new(), true, seed);
    exercise(
        &default,
        model,
        LoadOptions::new().without_fusion(),
        false,
        seed,
    );
});
