//! States (`LoadOptions::with_states`): a graph input and a graph output held in one buffer that
//! persists between inferences, updated in place by `DYNAMIC_UPDATE_SLICE` or copied at the end.

#![cfg(feature = "float")]

use core::alloc::Layout;
use core::ops::ControlFlow;
use core::pin::pin;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicUsize, Ordering};
use nanoglia::core::allocator_api2::alloc::{AllocError, Allocator, Global};
use nanoglia::{
    Arena, Detail, Encoding, Error, ErrorCode, Graph, LoadOptions, MemoryBreakdown,
    MemoryRequirements, ModelReport, Observer, OpInfo, Registry, StatePair, Step, Target,
};
use signature_models::{ABS, DYNAMIC_UPDATE_SLICE, graph_with, model_with, set_int32};
use std::task::{Context, Poll, Waker};

mod common;
mod signature_models;

const STATE: StatePair = StatePair {
    input: 0,
    output: 0,
};

/// A state `[8, 4]`, an update `[1, 4]` and two start indices `[2]` (int32) as inputs.
/// `DYNAMIC_UPDATE_SLICE` writes the update at the first index, then, with `second` as the
/// second operator, at the second index (in place), or `ABS` takes the absolute value of the
/// result (not in place). `extra` adds an input `[8, 4]` that is also an output and a constant
/// input, for the errors.
fn model(second: u32, extra: bool) -> common::Aligned {
    let mut tensors: Vec<(&str, &[i32], u32)> = vec![
        ("state", &[8, 4], 0),
        ("update", &[1, 4], 0),
        ("start", &[2], 0),
        ("next", &[2], 0),
        ("partial", &[8, 4], 0),
        ("new_state", &[8, 4], 0),
    ];
    let mut inputs = vec![0, 1, 2, 3];
    let mut outputs = vec![5];
    if extra {
        tensors.extend([("other", &[8, 4][..], 0), ("constant", &[4][..], 1)]);
        inputs.extend([6, 7]);
        outputs.extend([6, 7]);
    }
    let second = if second == DYNAMIC_UPDATE_SLICE {
        (DYNAMIC_UPDATE_SLICE, &[4, 1, 3][..], &[5][..])
    } else {
        (second, &[4][..], &[5][..])
    };
    let operators = [(DYNAMIC_UPDATE_SLICE, &[0, 1, 2][..], &[4][..]), second];
    let mut subgraph = graph_with(&tensors, &inputs, &outputs, &operators, &[]);
    set_int32(&mut subgraph, 2);
    set_int32(&mut subgraph, 3);
    common::Aligned::copy(&model_with(vec![subgraph], &[[1.0; 4]]))
}

fn load<'m>(model: &'m [u8], options: LoadOptions<'_>) -> nanoglia::Result<Graph<'m, Global>> {
    load_in(model, options, Global)
}

fn load_in<'m, A: Allocator>(
    model: &'m [u8],
    options: LoadOptions<'_>,
    alloc: A,
) -> nanoglia::Result<Graph<'m, A>> {
    let (registry, encoding, target) =
        (Registry::default(), Encoding::TensorFlowLite, Target::Auto);
    Graph::load_with_options(&registry, &[model], encoding, target, options, alloc)
}

/// What `ModelReport` reports for the model, after checking that `MemoryRequirements` agrees.
fn breakdown(model: &[u8], options: LoadOptions<'_>) -> Result<MemoryBreakdown, Error> {
    let registry = Registry::default();
    let (encoding, target) = (Encoding::TensorFlowLite, Target::Auto);
    let needs = MemoryRequirements::compute_with_options(
        &registry,
        &[model],
        encoding,
        target,
        options,
        Global,
    );
    let report = ModelReport::check_with_options(
        &registry,
        &[model],
        encoding,
        target,
        options,
        Global,
        |_| {},
    )
    .unwrap();
    assert_eq!(report.memory.map(|memory| memory.requirements()), needs);
    report.memory
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
        .collect()
}

fn update(step: usize) -> Vec<u8> {
    (0..4)
        .flat_map(|i| ((step * 4 + i) as f32 - 5.5).to_le_bytes())
        .collect()
}

fn index(row: usize) -> Vec<u8> {
    [(row as i32).to_le_bytes(), [0; 4]].concat()
}

/// Writes the inputs of step `step` but the state: the update at rows `2 * step` and
/// `2 * step + 1`.
fn write_step<G: nanoglia::GraphHandle, B: Allocator>(
    ctx: &mut nanoglia::GraphExecutionContext<G, B>,
    step: usize,
) {
    ctx.set_input(1, &update(step)).unwrap();
    ctx.set_input(2, &index(2 * step)).unwrap();
    ctx.set_input(3, &index(2 * step + 1)).unwrap();
}

/// The state after three steps of `model`, with the state as a state of `options`, from an
/// arena of exactly `arena_bytes(1)`; checks at each step that the output is the state.
fn run_with_states(model: &[u8], options: LoadOptions<'_>) -> Vec<Vec<u8>> {
    let needs = breakdown(model, options).unwrap().requirements();
    let mut memory = vec![0u8; needs.arena_bytes(1)];
    let arena = Arena::new(&mut memory);
    let graph = load_in(model, options, &arena).unwrap();
    let mut ctx = graph.init_execution_context_in(&arena).unwrap();
    assert_eq!(ctx.input_mut(0).unwrap().bytes_mut(), [0; 128]);
    (0..3)
        .map(|step| {
            write_step(&mut ctx, step);
            ctx.compute().unwrap();
            let state = ctx.output(0).unwrap().bytes().to_vec();
            assert_eq!(ctx.input_mut(0).unwrap().bytes_mut(), &state[..]);
            state
        })
        .collect()
}

/// The state after three steps of `model` without states: the test copies the output into the
/// input after each step.
fn run_by_hand(model: &[u8]) -> Vec<Vec<u8>> {
    let graph = load(model, LoadOptions::new()).unwrap();
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    let mut state = vec![0u8; 128];
    (0..3)
        .map(|step| {
            ctx.set_input(0, &state).unwrap();
            write_step(&mut ctx, step);
            ctx.compute().unwrap();
            state = ctx.output(0).unwrap().bytes().to_vec();
            state.clone()
        })
        .collect()
}

#[test]
fn a_chain_of_dynamic_update_slice_holds_the_state_in_place() {
    let model = model(DYNAMIC_UPDATE_SLICE, false);
    let options = LoadOptions::new().with_states(&[STATE]);
    let graph = load(model.bytes(), options).unwrap();
    let states: Vec<_> = graph.states().collect();
    assert_eq!(states.len(), 1);
    assert_eq!((states[0].input, states[0].output), (0, 0));
    assert_eq!((states[0].bytes, states[0].in_place), (128, true));

    let memory = breakdown(model.bytes(), options).unwrap();
    assert_eq!((memory.state_bytes, memory.copied_state_bytes), (128, 0));
    // Held once: as without any option, where the input and both results share one buffer.
    // Pinned, the input needs its own buffer.
    let plain = breakdown(model.bytes(), LoadOptions::new()).unwrap();
    let pinned = breakdown(model.bytes(), LoadOptions::new().with_pinned_inputs(&[0])).unwrap();
    assert_eq!(memory.context_bytes, plain.context_bytes);
    assert_eq!(pinned.context_bytes, memory.context_bytes + 128);

    let states = run_with_states(model.bytes(), options);
    assert_eq!(states, run_by_hand(model.bytes()));
    // Each step wrote two rows and kept the rows of the steps before.
    let last = floats(&states[2]);
    for row in 0..8 {
        let expected = if row < 6 {
            floats(&update(row / 2))
        } else {
            vec![0.0; 4]
        };
        assert_eq!(last[row * 4..row * 4 + 4], expected[..], "row {row}");
    }
}

#[test]
fn an_operator_that_does_not_run_in_place_copies_the_state() {
    let model = model(ABS, false);
    let options = LoadOptions::new().with_states(&[STATE]);
    let graph = load(model.bytes(), options).unwrap();
    assert!(!graph.states().next().unwrap().in_place);
    let memory = breakdown(model.bytes(), options).unwrap();
    assert_eq!((memory.state_bytes, memory.copied_state_bytes), (128, 128));
    assert_eq!(
        run_with_states(model.bytes(), options),
        run_by_hand(model.bytes())
    );
}

#[test]
fn without_in_place_every_state_is_copied() {
    let model = model(DYNAMIC_UPDATE_SLICE, false);
    let options = LoadOptions::new().with_states(&[STATE]);
    let copied = options.without_in_place();
    let graph = load(model.bytes(), copied).unwrap();
    assert!(!graph.states().next().unwrap().in_place);
    let memory = breakdown(model.bytes(), copied).unwrap();
    assert_eq!((memory.state_bytes, memory.copied_state_bytes), (128, 128));
    assert_eq!(
        run_with_states(model.bytes(), copied),
        run_with_states(model.bytes(), options)
    );
}

#[test]
fn every_invalid_state_is_refused_the_same_way_everywhere() {
    let model = model(DYNAMIC_UPDATE_SLICE, true);
    let pair = |input, output| StatePair { input, output };
    let invalid = |pair| Error::new(ErrorCode::InvalidArgument, Detail::InvalidState { pair });
    let out_of_range = |index| Error::invalid_argument(Detail::IndexOutOfRange { index });
    let cases = [
        (vec![pair(6, 0)], out_of_range(6)),
        (vec![pair(0, 3)], out_of_range(3)),
        (
            vec![pair(0, 0), pair(usize::MAX, 0)],
            out_of_range(u32::MAX),
        ),
        // A constant input, a constant output.
        (vec![pair(5, 2)], invalid(0)),
        (vec![pair(0, 2)], invalid(0)),
        // Another type, another shape.
        (vec![pair(2, 0)], invalid(0)),
        (vec![pair(1, 0)], invalid(0)),
        // A tensor in two pairs.
        (vec![pair(0, 0), pair(0, 1)], invalid(1)),
        (vec![pair(0, 0), pair(4, 0)], invalid(1)),
        // An output that is another input.
        (vec![pair(0, 1)], invalid(0)),
    ];
    for (states, error) in cases {
        let options = LoadOptions::new().with_states(&states);
        assert_eq!(
            load(model.bytes(), options).unwrap_err(),
            error,
            "{states:?}"
        );
        assert_eq!(breakdown(model.bytes(), options), Err(error), "{states:?}");
    }

    // An output that is its own input is a state in place without any operator; a pinned
    // input may be in a pair.
    let states = [STATE, pair(4, 1)];
    let options = LoadOptions::new()
        .with_states(&states)
        .with_pinned_inputs(&[0, 4]);
    let graph = load(model.bytes(), options).unwrap();
    assert!(graph.states().all(|state| state.in_place));
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    ctx.set_input(4, &[3; 128]).unwrap();
    write_step(&mut ctx, 0);
    ctx.compute().unwrap();
    assert_eq!(ctx.output(1).unwrap().bytes(), [3; 128]);
    assert_eq!(
        &floats(ctx.output(0).unwrap().bytes())[..4],
        &floats(&update(0))[..]
    );
}

/// Stops the inference before operator 1.
struct StopAtSecond;

impl Observer for StopAtSecond {
    fn before(&mut self, op: &OpInfo<'_>) -> ControlFlow<()> {
        if op.index() == 1 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
    }
}

#[test]
fn a_state_in_copy_mode_changes_only_at_the_end_of_a_successful_inference() {
    let model = model(ABS, false);
    let graph = load(model.bytes(), LoadOptions::new().with_states(&[STATE])).unwrap();
    let expected = run_by_hand(model.bytes());
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    write_step(&mut ctx, 0);
    ctx.compute().unwrap();
    assert_eq!(ctx.output(0).unwrap().bytes(), &expected[0][..]);

    // Interrupted after the first operator: the state is the one before the inference.
    write_step(&mut ctx, 1);
    let error = ctx.compute_with(&mut StopAtSecond).unwrap_err();
    assert_eq!(error.detail, Detail::Interrupted { op_index: 1 });
    assert_eq!(ctx.output(0).unwrap().bytes(), &expected[0][..]);

    // Step by step: copied by the step that runs the last operator.
    write_step(&mut ctx, 1);
    assert_eq!(ctx.step().unwrap(), Step::Pending);
    assert_eq!(ctx.input_mut(0).unwrap().bytes_mut(), &expected[0][..]);
    assert_eq!(ctx.step().unwrap(), Step::Done);
    assert_eq!(ctx.output(0).unwrap().bytes(), &expected[1][..]);

    write_step(&mut ctx, 2);
    block_on(ctx.compute_async()).unwrap();
    assert_eq!(ctx.output(0).unwrap().bytes(), &expected[2][..]);
}

#[test]
fn an_interrupted_inference_leaves_a_state_in_place_partly_updated() {
    let model = model(DYNAMIC_UPDATE_SLICE, false);
    let graph = load(model.bytes(), LoadOptions::new().with_states(&[STATE])).unwrap();
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    write_step(&mut ctx, 0);
    ctx.compute_with(&mut StopAtSecond).unwrap_err();
    // The first operator wrote row 0, not row 1: as documented, no copy protects the state.
    let state = floats(ctx.output(0).unwrap().bytes());
    assert_eq!(state[..4], floats(&update(0))[..]);
    assert_eq!(state[4..], [0.0; 28]);
}

#[derive(Default)]
struct Counting(AtomicUsize);

// SAFETY: forwards to the global allocator.
unsafe impl Allocator for Counting {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Global.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: allocated by `Global` with this layout in `allocate`.
        unsafe { Global.deallocate(ptr, layout) }
    }
}

#[test]
fn states_keep_one_allocation_per_graph_and_context() {
    for second in [DYNAMIC_UPDATE_SLICE, ABS] {
        let model = model(second, false);
        let (counting, options) = (
            Counting::default(),
            LoadOptions::new().with_states(&[STATE]),
        );
        let graph = load_in(model.bytes(), options, &counting).unwrap();
        assert_eq!(counting.0.load(Ordering::SeqCst), 1);
        let mut ctx = graph.init_execution_context_in(&counting).unwrap();
        for step in 0..3 {
            write_step(&mut ctx, step);
            ctx.compute().unwrap();
        }
        assert_eq!(counting.0.load(Ordering::SeqCst), 2);
    }
}

/// The language model of `testdata/language-model` with its key and value caches as states: the
/// application writes no cache, and every step gives the logits of LiteRT bit for bit (see
/// `language_model.rs`, which copies the new rows into pinned inputs).
#[test]
fn the_caches_of_a_language_model_as_states_give_the_reference_logits() {
    let directory = common::repo_root().join("testdata/language-model");
    let model = common::Aligned::read(&directory.join("model.tflite"));
    let greedy = std::fs::read_to_string(directory.join("greedy.json")).unwrap();
    let greedy: serde_json::Value = serde_json::from_str(&greedy).unwrap();
    let expected = std::fs::read(directory.join("greedy_logits.bin")).unwrap();

    let plain = load(model.bytes(), LoadOptions::new()).unwrap();
    let states: Vec<StatePair> = plain
        .inputs()
        .enumerate()
        .filter(|(_, input)| input.name.starts_with("kv_cache_"))
        .map(|(input, desc)| StatePair {
            input,
            output: plain.output_index(desc.name).unwrap(),
        })
        .collect();
    let caches: Vec<usize> = states.iter().map(|state| state.input).collect();
    let options = LoadOptions::new().with_states(&states);
    let graph = load(model.bytes(), options).unwrap();
    assert!(graph.states().all(|state| state.in_place));
    let memory = breakdown(model.bytes(), options).unwrap();
    let pinned = breakdown(
        model.bytes(),
        LoadOptions::new().with_pinned_inputs(&caches),
    )
    .unwrap();
    let copied = breakdown(model.bytes(), options.without_in_place()).unwrap();
    println!(
        "{} caches as states: context {} bytes, state {} bytes, copied {} bytes; without in \
         place: context {} bytes, copied {} bytes; pinned: context {} bytes; no option: context \
         {} bytes",
        states.len(),
        memory.context_bytes,
        memory.state_bytes,
        memory.copied_state_bytes,
        copied.context_bytes,
        copied.copied_state_bytes,
        pinned.context_bytes,
        plain.context_bytes()
    );
    assert_eq!(memory.copied_state_bytes, 0);

    let tokens = greedy["tokens"].as_array().unwrap();
    let row = expected.len() / tokens.len();
    let length = graph
        .input(graph.input_index("mask").unwrap())
        .unwrap()
        .byte_len()
        .unwrap()
        / 4;
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    let mut token = greedy["first_token"].as_i64().unwrap() as i32;
    for (step, next) in tokens.iter().enumerate() {
        let input = |name| graph.input_index(name).unwrap();
        ctx.set_input(input("tokens"), &token.to_le_bytes())
            .unwrap();
        ctx.set_input(input("input_pos"), &(step as i32).to_le_bytes())
            .unwrap();
        let mask: Vec<u8> = (0..length)
            .map(|i| if i <= step { 0.0 } else { f32::NEG_INFINITY })
            .flat_map(f32::to_le_bytes)
            .collect();
        ctx.set_input(input("mask"), &mask).unwrap();
        ctx.compute().unwrap();
        // Bit for bit: the bytes of the float32 logits.
        let logits = ctx.output(graph.output_index("logits").unwrap()).unwrap();
        let reference = &expected[step * row..(step + 1) * row];
        assert_eq!(logits.bytes(), reference, "step {step}");
        token = next.as_i64().unwrap() as i32;
    }
}
