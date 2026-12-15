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
use signature_models::{ABS, DYNAMIC_UPDATE_SLICE, graph_with, model_with, set_int8, set_int32};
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

/// A state in copy mode whose input the first planning pass gave to `DYNAMIC_UPDATE_SLICE` (the
/// second pass refuses it), next to a state in place: each keeps its mode and its values.
#[test]
fn a_state_in_copy_mode_keeps_the_other_state_in_place() {
    let tensors: Vec<(&str, &[i32], u32)> = vec![
        ("state", &[8, 4], 0),
        ("update", &[1, 4], 0),
        ("start", &[2], 0),
        ("next", &[2], 0),
        ("partial", &[8, 4], 0),
        ("new_state", &[8, 4], 0),
        ("other", &[8, 4], 0),
        ("new_other", &[8, 4], 0),
    ];
    let operators = [
        (DYNAMIC_UPDATE_SLICE, &[0, 1, 2][..], &[4][..]),
        (ABS, &[4][..], &[5][..]),
        (DYNAMIC_UPDATE_SLICE, &[6, 1, 3][..], &[7][..]),
    ];
    let mut subgraph = graph_with(&tensors, &[0, 1, 2, 3, 6], &[5, 7], &operators, &[]);
    set_int32(&mut subgraph, 2);
    set_int32(&mut subgraph, 3);
    let model = common::Aligned::copy(&model_with(vec![subgraph], &[]));
    let states = [
        STATE,
        StatePair {
            input: 4,
            output: 1,
        },
    ];
    let options = LoadOptions::new().with_states(&states);
    let graph = load(model.bytes(), options).unwrap();
    let modes: Vec<bool> = graph.states().map(|state| state.in_place).collect();
    assert_eq!(modes, [false, true]);
    let memory = breakdown(model.bytes(), options).unwrap();
    assert_eq!((memory.state_bytes, memory.copied_state_bytes), (256, 128));

    let plain = load(model.bytes(), LoadOptions::new()).unwrap();
    let mut by_hand = plain.init_execution_context_in(Global).unwrap();
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    let mut expected = [vec![0u8; 128], vec![0u8; 128]];
    for step in 0..3 {
        by_hand.set_input(0, &expected[0]).unwrap();
        by_hand.set_input(4, &expected[1]).unwrap();
        write_step(&mut by_hand, step);
        by_hand.compute().unwrap();
        expected = [0, 1].map(|o| by_hand.output(o).unwrap().bytes().to_vec());
        write_step(&mut ctx, step);
        ctx.compute().unwrap();
        assert_eq!(ctx.input_mut(0).unwrap().bytes_mut(), &expected[0][..]);
        assert_eq!(ctx.input_mut(4).unwrap().bytes_mut(), &expected[1][..]);
    }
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
        // An output that is another input, an input that is another output.
        (vec![pair(0, 1)], invalid(0)),
        (vec![pair(4, 0)], invalid(0)),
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

    // Another quantization.
    for (scale, zero_point, refused) in [(0.25, 0, true), (0.5, 1, true), (0.5, 0, false)] {
        let tensors = [("in", &[4][..], 0), ("out", &[4][..], 0)];
        let mut subgraph = graph_with(&tensors, &[0], &[1], &[(ABS, &[0], &[1])], &[]);
        set_int8(&mut subgraph, 0, 0.5, 0);
        set_int8(&mut subgraph, 1, scale, zero_point);
        let model = common::Aligned::copy(&model_with(vec![subgraph], &[]));
        let options = LoadOptions::new().with_states(&[STATE]);
        let error = load(model.bytes(), options).err();
        assert_eq!(error, refused.then(|| invalid(0)));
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

/// A defect of a model or of its load options. The variants are in the order in which loading
/// reports them.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
enum Defect {
    /// An operator reads a tensor that no operator produces.
    Dataflow,
    /// A graph output that no operator produces.
    Output,
    /// A pinned input that is not an input.
    Pinned,
    /// A state whose input is not an input.
    State,
    /// A graph input whose size in bytes cannot be computed.
    Size,
}

/// What loading and `ModelReport` return for `ABS` from a state `[8, 4]` to its new value,
/// loaded with the state and a pinned input, with these defects.
fn load_with_defects(defects: &[Defect]) -> Error {
    let has = |defect| defects.contains(&defect);
    let tensors = [
        ("state", &[8, 4][..], 0),
        ("new_state", &[8, 4][..], 0),
        ("orphan", &[8, 4][..], 0),
        ("from_orphan", &[8, 4][..], 0),
        ("huge", &[1 << 16; 4][..], 0),
    ];
    let mut inputs = vec![0];
    let mut outputs = vec![1];
    let mut operators = vec![(ABS, &[0][..], &[1][..])];
    if has(Defect::Dataflow) {
        operators.push((ABS, &[2], &[3]));
    }
    if has(Defect::Output) {
        outputs.push(2);
    }
    if has(Defect::Size) {
        inputs.push(4);
    }
    let subgraph = graph_with(&tensors, &inputs, &outputs, &operators, &[]);
    let model = common::Aligned::copy(&model_with(vec![subgraph], &[]));
    let pinned = [0, if has(Defect::Pinned) { 9 } else { 0 }];
    let not_an_input = StatePair {
        input: 7,
        output: 0,
    };
    let states = [STATE, not_an_input];
    let states = &states[..if has(Defect::State) { 2 } else { 1 }];
    let options = LoadOptions::new()
        .with_pinned_inputs(&pinned)
        .with_states(states);
    let error = load(model.bytes(), options).map(|_| ()).unwrap_err();
    assert_eq!(breakdown(model.bytes(), options), Err(error), "{defects:?}");
    error
}

#[test]
fn a_model_with_two_defects_gets_the_error_of_the_first_check() {
    use Defect::{Dataflow, Output, Pinned, Size, State};
    let malformed = Error::new(
        ErrorCode::InvalidEncoding,
        Detail::MalformedModel { offset: 0 },
    );
    let out_of_range = |index| Error::invalid_argument(Detail::IndexOutOfRange { index });
    let size = Error::unsupported(Detail::ShapeMismatch { tensor: 4 });
    let defects = [
        (Dataflow, malformed),
        (Output, malformed),
        (Pinned, out_of_range(9)),
        (State, out_of_range(7)),
        (Size, size),
    ];
    for (first, error) in defects {
        assert_eq!(load_with_defects(&[first]), error, "{first:?}");
        for (second, _) in defects {
            if first < second {
                let both = load_with_defects(&[first, second]);
                assert_eq!(both, error, "{first:?} and {second:?}");
            }
        }
    }
}
