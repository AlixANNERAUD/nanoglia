//! In-place pairs: a kernel that declares one runs on the memory of its input, gives the same
//! results as without the merge, and the context is smaller.

use core::ops::ControlFlow;
use core::sync::atomic::{AtomicUsize, Ordering};
use nanoglia::core::OpDesc;
use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::core::backend::{Backend, EvalCtx, FnKernel, Kernel, KernelPlan};
use nanoglia::{
    Arena, Encoding, Graph, LoadOptions, MemoryRequirements, ModelReport, Observer, OpInfo,
    Registry, Result, Target,
};
use signature_models::{ABS, ADD, NEG, graph_with, model_with};

mod signature_models;

/// Adds one to every float32 value. It declares its input and output as an in-place pair, and
/// adds in the output: over the input when the planner merged them, over a copy otherwise.
static ADD_ONE: FnKernel = FnKernel {
    name: "test/add-one",
    plan: |_| Ok(KernelPlan::new(0, 0).with_in_place(0, 0)),
    prepare: |_, _| Ok(()),
    eval: add_one,
};

fn add_one(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    if !ctx.shares_input(0) {
        let input: &[u8] = ctx.inputs[0];
        ctx.output(0).copy_from_slice(input);
    }
    for value in ctx.output_as::<f32>(0)? {
        *value += 1.0;
    }
    Ok(())
}

/// The number of times [`CROSS`] ran with its pair merged.
static CROSS_IN_PLACE: AtomicUsize = AtomicUsize::new(0);

/// Two inputs, two outputs: output 0 is input 1 plus one, output 1 is input 0 plus ten. It
/// declares input 1 and output 0 as an in-place pair, so that a swap of the two slot numbers
/// gives wrong values or an input that is not empty.
static CROSS: FnKernel = FnKernel {
    name: "test/cross",
    plan: |_| Ok(KernelPlan::new(0, 0).with_in_place(1, 0)),
    prepare: |_, _| Ok(()),
    eval: cross,
};

fn cross(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    let first: &[u8] = ctx.inputs[0];
    assert!(!first.is_empty());
    let second: &[u8] = ctx.inputs[1];
    if ctx.shares_input(0) {
        assert!(second.is_empty());
        assert!(!ctx.shares_input(1));
        CROSS_IN_PLACE.fetch_add(1, Ordering::Relaxed);
    } else {
        assert!(ctx.in_place.is_none());
        ctx.output(0).copy_from_slice(second);
    }
    ctx.output(1).copy_from_slice(first);
    for value in ctx.output_as::<f32>(0)? {
        *value += 1.0;
    }
    for value in ctx.output_as::<f32>(1)? {
        *value += 10.0;
    }
    Ok(())
}

/// Writes 7 in its output. It declares input 2; the test model omits its input 1.
static FILL: FnKernel = FnKernel {
    name: "test/fill",
    plan: |_| Ok(KernelPlan::new(0, 0).with_in_place(2, 0)),
    prepare: |_, _| Ok(()),
    eval: |ctx| {
        ctx.output_as::<f32>(0)?.fill(7.0);
        Ok(())
    },
};

/// Writes its input plus one and plus two in its two outputs. It declares output 5, which does
/// not exist.
static BEYOND: FnKernel = FnKernel {
    name: "test/beyond",
    plan: |_| Ok(KernelPlan::new(0, 0).with_in_place(0, 5)),
    prepare: |_, _| Ok(()),
    eval: |ctx| {
        assert!(ctx.in_place.is_none());
        let input: &[u8] = ctx.inputs[0];
        for output in 0..2 {
            ctx.output(output).copy_from_slice(input);
            for value in ctx.output_as::<f32>(output)? {
                *value += 1.0 + output as f32;
            }
        }
        Ok(())
    },
};

struct InPlace;

impl Backend for InPlace {
    fn name(&self) -> &'static str {
        "in-place"
    }

    fn select<'s>(&'s self, op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel> {
        match (op.inputs.len(), op.outputs.len()) {
            (2, _) => Some(&CROSS),
            (3, _) => Some(&FILL),
            (1, 2) => Some(&BEYOND),
            _ => Some(&ADD_ONE),
        }
    }
}

const BACKENDS: [&dyn Backend; 1] = [&InPlace];

/// Three operators in a chain, on `[64]` float32 tensors (256 bytes).
fn chain() -> Vec<u8> {
    let tensors: [(&str, &[i32], u32); 4] = [
        ("a", &[64], 0),
        ("b", &[64], 0),
        ("c", &[64], 0),
        ("d", &[64], 0),
    ];
    let operators = [
        (ABS, &[0][..], &[1][..]),
        (NEG, &[1], &[2]),
        (ABS, &[2], &[3]),
    ];
    model_with(vec![graph_with(&tensors, &[0], &[3], &operators, &[])], &[])
}

fn input(run: usize) -> Vec<u8> {
    (0..64)
        .flat_map(|i| ((i * 3 + run * 7) as f32 - 50.0).to_le_bytes())
        .collect()
}

/// The output of each run, on a graph and a context taken from an arena of exactly the size
/// that `MemoryRequirements` computes for these options.
fn run(bytes: &[u8], options: LoadOptions<'_>) -> (MemoryRequirements, Vec<Vec<u8>>) {
    let registry = Registry::new(&BACKENDS);
    let (encoding, target) = (Encoding::TensorFlowLite, Target::Auto);
    let mut planning = [0u8; 1024];
    let needs = MemoryRequirements::compute_with_options(
        &registry,
        &[bytes],
        encoding,
        target,
        options,
        Arena::new(&mut planning),
    )
    .unwrap();
    let report = ModelReport::check_with_options(
        &registry,
        &[bytes],
        encoding,
        target,
        options,
        Arena::new(&mut planning),
        |_| {},
    )
    .unwrap();
    assert_eq!(report.memory.unwrap().requirements(), needs);

    let mut memory = vec![0u8; needs.arena_bytes(1)];
    let arena = Arena::new(&mut memory);
    let graph =
        Graph::load_with_options(&registry, &[bytes], encoding, target, options, &arena).unwrap();
    assert_eq!(graph.memory_requirements(), needs);
    let mut ctx = graph.init_execution_context_in(&arena).unwrap();
    let outputs = (0..3)
        .map(|run| {
            ctx.set_input(0, &input(run)).unwrap();
            ctx.compute().unwrap();
            ctx.output(0).unwrap().bytes().to_vec()
        })
        .collect();
    (needs, outputs)
}

#[test]
fn in_place_gives_the_same_results_in_less_memory() {
    let bytes = chain();
    let (merged, results) = run(&bytes, LoadOptions::new());
    let (separate, expected) = run(&bytes, LoadOptions::new().without_in_place());
    assert_eq!(results, expected);
    for (run, output) in expected.iter().enumerate() {
        let values = output
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()));
        let inputs = input(run);
        let inputs = inputs
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()));
        for (value, input) in values.zip(inputs) {
            assert_eq!(value, input + 3.0);
        }
    }
    // One tensor of 256 bytes instead of two.
    assert_eq!(merged.context_bytes, 256);
    assert_eq!(separate.context_bytes, 512);
}

/// The bytes of input 0 and output 0 of every operator, after it ran.
#[derive(Default)]
struct After(Vec<(Vec<u8>, Vec<u8>)>);

impl Observer for After {
    fn before(&mut self, _op: &OpInfo<'_>) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }

    fn after(&mut self, op: &OpInfo<'_>, _result: &Result<()>) {
        let input = op.input(0).unwrap().bytes().to_vec();
        let output = op.output(0).unwrap().bytes().to_vec();
        self.0.push((input, output));
    }
}

#[test]
fn the_observer_sees_the_output_in_an_input_that_ran_in_place() {
    let bytes = chain();
    let registry = Registry::new(&BACKENDS);
    for options in [LoadOptions::new(), LoadOptions::new().without_in_place()] {
        let graph = Graph::load_with_options(
            &registry,
            &[&bytes],
            Encoding::TensorFlowLite,
            Target::Auto,
            options,
            Global,
        )
        .unwrap();
        let mut ctx = graph.init_execution_context_in(Global).unwrap();
        ctx.set_input(0, &input(0)).unwrap();
        let mut after = After::default();
        ctx.compute_with(&mut after).unwrap();
        assert_eq!(after.0.len(), 3);
        for (input, output) in &after.0 {
            // In place, the kernel wrote over its input.
            assert_eq!(input == output, !options.forbid_in_place);
        }
    }
}

/// `ADD_ONE(a) -> b`, `CROSS(x, b) -> (c, d)`, `CROSS(d, d) -> (e, f)`: the first two pairs
/// merge, the third does not, because `d` is at both input slots.
fn crossed() -> Vec<u8> {
    let tensors: [(&str, &[i32], u32); 7] = [
        ("a", &[64], 0),
        ("x", &[64], 0),
        ("b", &[64], 0),
        ("c", &[64], 0),
        ("d", &[64], 0),
        ("e", &[64], 0),
        ("f", &[64], 0),
    ];
    let operators = [
        (ABS, &[0][..], &[2][..]),
        (ADD, &[1, 2], &[3, 4]),
        (ADD, &[4, 4], &[5, 6]),
    ];
    model_with(
        vec![graph_with(&tensors, &[0, 1], &[3, 5, 6], &operators, &[])],
        &[],
    )
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
        .collect()
}

#[test]
fn a_pair_of_other_slots_merges_and_a_tensor_at_two_slots_does_not() {
    let bytes = crossed();
    let registry = Registry::new(&BACKENDS);
    let a = input(0);
    let x = input(1);
    let mut results = Vec::new();
    for options in [LoadOptions::new(), LoadOptions::new().without_in_place()] {
        let graph = Graph::load_with_options(
            &registry,
            &[&bytes],
            Encoding::TensorFlowLite,
            Target::Auto,
            options,
            Global,
        )
        .unwrap();
        let mut ctx = graph.init_execution_context_in(Global).unwrap();
        ctx.set_input(0, &a).unwrap();
        ctx.set_input(1, &x).unwrap();
        let before = CROSS_IN_PLACE.load(Ordering::Relaxed);
        ctx.compute().unwrap();
        // Only the first CROSS runs in place.
        let merged = CROSS_IN_PLACE.load(Ordering::Relaxed) - before;
        assert_eq!(merged, usize::from(!options.forbid_in_place));
        let outputs: Vec<Vec<f32>> = (0..3)
            .map(|i| floats(ctx.output(i).unwrap().bytes()))
            .collect();
        results.push(outputs);
    }
    assert_eq!(results[0], results[1]);
    // b = a + 1, c = b + 1, d = x + 10, e = d + 1, f = d + 10.
    let (a, x) = (floats(&a), floats(&x));
    for i in 0..64 {
        assert_eq!(results[0][0][i], a[i] + 2.0);
        assert_eq!(results[0][1][i], x[i] + 11.0);
        assert_eq!(results[0][2][i], x[i] + 20.0);
    }
}

/// `FILL(a, omitted, x) -> b` merges `x` and `b` next to an omitted input; `BEYOND(b) -> (c, d)`
/// declares an output that does not exist and does not merge.
#[test]
fn an_omitted_input_or_a_missing_output_is_handled() {
    let tensors: [(&str, &[i32], u32); 5] = [
        ("a", &[64], 0),
        ("x", &[64], 0),
        ("b", &[64], 0),
        ("c", &[64], 0),
        ("d", &[64], 0),
    ];
    let operators = [(ABS, &[0, -1, 1][..], &[2][..]), (NEG, &[2], &[3, 4])];
    let bytes = model_with(
        vec![graph_with(&tensors, &[0, 1], &[3, 4], &operators, &[])],
        &[],
    );
    let registry = Registry::new(&BACKENDS);
    let mut results = Vec::new();
    for options in [LoadOptions::new(), LoadOptions::new().without_in_place()] {
        let graph = Graph::load_with_options(
            &registry,
            &[&bytes],
            Encoding::TensorFlowLite,
            Target::Auto,
            options,
            Global,
        )
        .unwrap();
        let mut ctx = graph.init_execution_context_in(Global).unwrap();
        ctx.set_input(0, &input(0)).unwrap();
        ctx.set_input(1, &input(1)).unwrap();
        ctx.compute().unwrap();
        let c = floats(ctx.output(0).unwrap().bytes());
        let d = floats(ctx.output(1).unwrap().bytes());
        assert_eq!(c, [8.0; 64]);
        assert_eq!(d, [9.0; 64]);
        results.push(graph.memory_requirements().context_bytes);
    }
    // `x` and `b` share their memory, but the peak is at `BEYOND`, where `b`, `c` and `d` are
    // alive in both plans.
    assert_eq!(results, [768, 768]);
}
