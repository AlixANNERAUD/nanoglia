//! `STABLEHLO_COMPOSITE` operators, inlined at load: each is replaced by the operators of its
//! decomposition subgraph. Every model that loads gives the same bits as the same operators
//! written as one subgraph.
#![cfg(feature = "float")]

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{
    BuiltinOp, Detail, Encoding, Error, ErrorCode, Graph, MemoryRequirements, ModelReport,
    Observer, OpCode, OpInfo, Target,
};

#[allow(dead_code)]
mod common;
mod signature_models;

use common::Aligned;
use signature_models::{
    ABS, ADD, COMPOSITE, Fields, NEG, Tensor, graph_with, model_with, set_int8, tensor_mut,
};

/// The constant of the decompositions, buffer 1.
const K: [f32; 4] = [0.5, 0.25, -1.0, 8.0];

/// `[4]` tensors with these names; the tensor named `k` is the constant [`K`].
fn tensors<'a>(names: &[&'a str]) -> Vec<Tensor<'a>> {
    let buffer = |name| u32::from(name == "k");
    names
        .iter()
        .map(|&name| (name, &[4][..], buffer(name)))
        .collect()
}

/// A decomposition `c = NEG(a) + K`.
fn negate_add() -> Fields {
    let operators = [(NEG, &[0][..], &[1][..]), (ADD, &[1, 2], &[3])];
    graph_with(&tensors(&["a", "b", "k", "c"]), &[0], &[3], &operators, &[])
}

/// A subgraph `y = COMPOSITE(x)` calling `decomposition`.
fn call(decomposition: i32) -> Fields {
    let operators = [(COMPOSITE, &[0][..], &[1][..])];
    graph_with(
        &tensors(&["x", "y"]),
        &[0],
        &[1],
        &operators,
        &[(0, decomposition)],
    )
}

/// A model of one subgraph of these tensors and operators, with the constant [`K`].
fn flat(names: &[&str], output: i32, operators: &[signature_models::Operator]) -> Aligned {
    let subgraph = graph_with(&tensors(names), &[0], &[output], operators, &[]);
    Aligned::copy(&model_with(vec![subgraph], &[K]))
}

fn load(model: &[u8]) -> nanoglia::Result<Graph<'_, Global>> {
    Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, Global)
}

/// The operators of a graph, as an observer sees them: the operator code and the output bits.
#[derive(Default)]
struct Trace(Vec<(BuiltinOp, Vec<u32>)>);

impl Observer for Trace {
    fn after(&mut self, op: &OpInfo<'_>, result: &nanoglia::Result<()>) {
        result.unwrap();
        let OpCode::Builtin(code) = op.opcode().unwrap() else {
            unreachable!()
        };
        self.0
            .push((code, bits(op.output(0).unwrap().as_slice().unwrap())));
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Runs `model` on `[-1, 2, -3, 4]`: the bits of each output, the trace and the kernel names.
fn run(model: &[u8]) -> (Vec<Vec<u32>>, Trace, Vec<&'static str>) {
    let graph = load(model).unwrap();
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    ctx.set_input(0, bytemuck_f32(&[-1.0, 2.0, -3.0, 4.0]))
        .unwrap();
    let mut trace = Trace::default();
    ctx.compute_with(&mut trace).unwrap();
    let output = (0..graph.output_count())
        .map(|i| bits(ctx.output(i).unwrap().as_slice().unwrap()))
        .collect();
    let kernels = (0..graph.operator_count())
        .map(|i| graph.kernel_name(i).unwrap())
        .collect();
    (output, trace, kernels)
}

fn bytemuck_f32(values: &[f32]) -> &[u8] {
    // SAFETY: an `f32` slice is a valid byte slice of four times its length.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 4) }
}

/// Checks that `composite` and `flat` give the same bits, the same operators and the same
/// kernels, and that loading, sizing and checking agree on the memory.
fn assert_same_as_flat(composite: &[u8], flat: &[u8]) {
    let (output, trace, kernels) = run(composite);
    let (flat_output, flat_trace, flat_kernels) = run(flat);
    assert_eq!(output, flat_output);
    assert_eq!(trace.0, flat_trace.0);
    assert_eq!(kernels, flat_kernels);

    let graph = load(composite).unwrap();
    let needs =
        MemoryRequirements::compute_in(&[composite], Encoding::Autodetect, Target::Auto, Global);
    assert_eq!(needs, Ok(graph.memory_requirements()));
    let (report, _) = report(composite);
    assert_eq!(report.operators, graph.operator_count());
    let memory = report.memory.unwrap().requirements();
    assert_eq!(memory, graph.memory_requirements());
}

/// What the check reports for each operator: its index, subgraph, composite name, code and the
/// tensor ids of its inputs (`u32::MAX` for an omitted one) and outputs.
type Reported = (usize, usize, Option<String>, BuiltinOp, Vec<u32>, Vec<u32>);

fn report(model: &[u8]) -> (ModelReport, Vec<Reported>) {
    let mut ops = Vec::new();
    let report =
        ModelReport::check_in(&[model], Encoding::Autodetect, Target::Auto, Global, |op| {
            let OpCode::Builtin(code) = op.opcode() else {
                unreachable!()
            };
            let inputs = (0..op.input_count())
                .map(|i| op.input(i).unwrap().map_or(u32::MAX, |desc| desc.index))
                .collect();
            let outputs = (0..op.output_count())
                .map(|i| op.output(i).unwrap().index)
                .collect();
            let composite = op.composite().map(|options| options.name.to_owned());
            ops.push((op.index(), op.subgraph(), composite, code, inputs, outputs));
        })
        .unwrap();
    (report, ops)
}

#[test]
fn a_composite_runs_its_decomposition() {
    // y = NEG(ABS(x)) + K, the NEG and ADD in a composite.
    let operators = [(ABS, &[0][..], &[1][..]), (COMPOSITE, &[1], &[2])];
    let entry = graph_with(
        &tensors(&["x", "h", "y"]),
        &[0],
        &[2],
        &operators,
        &[(1, 1)],
    );
    let composite = Aligned::copy(&model_with(vec![entry, negate_add()], &[K]));
    let operators = [
        (ABS, &[0][..], &[1][..]),
        (NEG, &[1], &[2]),
        (ADD, &[2, 3], &[4]),
    ];
    let flat = flat(&["x", "h", "b", "k", "y"], 4, &operators);
    assert_same_as_flat(composite.bytes(), flat.bytes());
    let (output, _, _) = run(composite.bytes());
    assert_eq!(output, [bits(&[-0.5, -1.75, -4.0, 4.0])]);

    // The tensors of the instance follow the three of the entry subgraph: `b` is 3 + 1, `k`
    // 3 + 2; `a` and `c` stand for `h` (1) and `y` (2).
    let name = Some("test.1".to_owned());
    let (_, ops) = report(composite.bytes());
    assert_eq!(
        ops,
        [
            (0, 0, None, BuiltinOp::ABS, vec![0], vec![1]),
            (1, 1, name.clone(), BuiltinOp::NEG, vec![1], vec![4]),
            (2, 1, name, BuiltinOp::ADD, vec![4, 5], vec![2]),
        ]
    );
}

#[test]
fn each_call_is_a_separate_instance() {
    // y = NEG(NEG(x) + K) + K: two calls of the same decomposition.
    let operators = [(COMPOSITE, &[0][..], &[1][..]), (COMPOSITE, &[1], &[2])];
    let composites = [(0, 1), (1, 1)];
    let entry = graph_with(
        &tensors(&["x", "h", "y"]),
        &[0],
        &[2],
        &operators,
        &composites,
    );
    let composite = Aligned::copy(&model_with(vec![entry, negate_add()], &[K]));
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (ADD, &[1, 2], &[3]),
        (NEG, &[3], &[4]),
        (ADD, &[4, 2], &[5]),
    ];
    let flat = flat(&["x", "b1", "k", "h", "b2", "y"], 5, &operators);
    assert_same_as_flat(composite.bytes(), flat.bytes());

    // Instance 1 has the ids 3 to 6, instance 2 the ids 7 to 10: the intermediate `b` is 4,
    // then 8; the constant is described once per instance, from the same model bytes.
    let (_, ops) = report(composite.bytes());
    let ids: Vec<_> = ops.iter().map(|op| (op.4.clone(), op.5.clone())).collect();
    assert_eq!(
        ids,
        [
            (vec![0], vec![4]),
            (vec![4, 5], vec![1]),
            (vec![1], vec![8]),
            (vec![8, 9], vec![2]),
        ]
    );
}

#[test]
fn a_composite_inside_a_decomposition_is_inlined_too() {
    // Subgraph 1: c = ABS(COMPOSITE(a)), the composite calling subgraph 2.
    let operators = [(COMPOSITE, &[0][..], &[1][..]), (ABS, &[1], &[2])];
    let outer = graph_with(
        &tensors(&["a", "b", "c"]),
        &[0],
        &[2],
        &operators,
        &[(0, 2)],
    );
    let composite = Aligned::copy(&model_with(vec![call(1), outer, negate_add()], &[K]));
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (ADD, &[1, 2], &[3]),
        (ABS, &[3], &[4]),
    ];
    let flat = flat(&["x", "b", "k", "c", "y"], 4, &operators);
    assert_same_as_flat(composite.bytes(), flat.bytes());

    // The innermost composite names the operator; ABS follows the inner decomposition.
    let (_, ops) = report(composite.bytes());
    let names: Vec<_> = ops.iter().map(|op| (op.1, op.2.clone())).collect();
    let (inner, outer) = (Some("test.2".to_owned()), Some("test.1".to_owned()));
    assert_eq!(names, [(2, inner.clone()), (2, inner), (1, outer)]);
}

/// A chain of `depth` nested composites: subgraph `i` calls subgraph `i + 1`, the last one
/// computes `NEG(a) + K`.
fn chain(depth: usize) -> Vec<u8> {
    let mut subgraphs: Vec<Fields> = (1..=depth).map(|i| call(i as i32)).collect();
    subgraphs.push(negate_add());
    model_with(subgraphs, &[K])
}

/// Checks that loading, sizing and checking `model` fail with `error`, and returns what the check
/// reports.
fn assert_fails(model: &[u8], error: Error) -> (ModelReport, Vec<Reported>) {
    let model = Aligned::copy(model);
    let model = model.bytes();
    assert_eq!(load(model).unwrap_err(), error);
    let needs =
        MemoryRequirements::compute_in(&[model], Encoding::Autodetect, Target::Auto, Global);
    assert_eq!(needs, Err(error));
    let (report, ops) = report(model);
    assert_eq!(report.memory, Err(error));
    (report, ops)
}

/// Checks that `model` fails with `error` although the check inlines every composite operator
/// and finds a kernel for every operator: the fault is in the dataflow of the inlined graph.
fn assert_inlined_but_fails(model: &[u8], error: Error) {
    let (report, ops) = assert_fails(model, error);
    assert_eq!(report.unsupported, 0);
    assert!(ops.iter().all(|op| op.3 != BuiltinOp::STABLEHLO_COMPOSITE));
}

/// Checks that loading, sizing and checking `model` fail with `error`, the check at operator
/// `index`.
fn assert_refused(model: &[u8], error: Error, index: usize) {
    let (_, ops) = assert_fails(model, error);
    let refused: Vec<_> = ops
        .iter()
        .filter(|op| op.3 == BuiltinOp::STABLEHLO_COMPOSITE)
        .map(|op| op.0)
        .collect();
    assert_eq!(refused.first(), Some(&index));
}

fn malformed() -> Error {
    Error::malformed(0)
}

fn unsupported() -> Error {
    Error::unsupported(Detail::UnsupportedStructure)
}

#[test]
fn nesting_is_limited_to_four_composites() {
    let four = Aligned::copy(&chain(4));
    let (output, _, _) = run(four.bytes());
    assert_eq!(output, [bits(&[1.5, -1.75, 2.0, 4.0])]);
    assert_refused(&chain(5), unsupported(), 0);
}

#[test]
fn a_decomposition_that_calls_itself_is_malformed() {
    // Subgraph 1 calls itself.
    assert_refused(&model_with(vec![call(1), call(1)], &[]), malformed(), 0);
    // Subgraph 1 calls 2, which calls 1.
    let model = model_with(vec![call(1), call(2), call(1)], &[]);
    assert_refused(&model, malformed(), 0);
    // A decomposition calls the entry subgraph.
    assert_refused(&model_with(vec![call(1), call(0)], &[]), malformed(), 0);
    // A cycle 1, 2, 3, 4, 1 reaches the depth limit before it closes: it is malformed too.
    let model = model_with(vec![call(1), call(2), call(3), call(4), call(1)], &[]);
    assert_refused(&model, malformed(), 0);
}

#[test]
fn a_call_must_match_its_decomposition() {
    let call_with = |inputs: &'static [i32]| {
        let operators = [(COMPOSITE, inputs, &[1][..])];
        graph_with(&tensors(&["x", "y"]), &[0], &[1], &operators, &[(0, 1)])
    };
    // Two inputs, one parameter.
    let model = model_with(vec![call_with(&[0, 0]), negate_add()], &[K]);
    assert_refused(&model, malformed(), 0);
    // An omitted input.
    let model = model_with(vec![call_with(&[-1]), negate_add()], &[K]);
    assert_refused(&model, unsupported(), 0);

    // One output, two results.
    let operators = [(NEG, &[0][..], &[1][..]), (ABS, &[0], &[2])];
    let two = graph_with(&tensors(&["a", "b", "c"]), &[0], &[1, 2], &operators, &[]);
    assert_refused(&model_with(vec![call(1), two], &[]), malformed(), 0);

    // A parameter of another shape.
    let other = [("a", &[2, 2][..], 0), ("b", &[2, 2], 0)];
    let other = graph_with(&other, &[0], &[1], &[(NEG, &[0], &[1])], &[]);
    assert_refused(&model_with(vec![call(1), other], &[]), unsupported(), 0);

    // A decomposition that passes its input through as its output.
    let through = graph_with(&tensors(&["a"]), &[0], &[0], &[], &[]);
    assert_refused(&model_with(vec![call(1), through], &[]), unsupported(), 0);
}

#[test]
fn inlining_adds_at_most_65535_units() {
    // Each call of the decomposition costs 1 + 1 operator + 1000 tensors = 1002 units: the
    // budget holds 65 calls, and refuses the 66th.
    let names: Vec<String> = (0..1000).map(|i| format!("t{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let decomposition = graph_with(&tensors(&names), &[0], &[1], &[(NEG, &[0], &[1])], &[]);

    let calls = 100;
    let entry_names: Vec<String> = (0..=calls).map(|i| format!("x{i}")).collect();
    let entry_names: Vec<&str> = entry_names.iter().map(String::as_str).collect();
    let entry_ids: Vec<[i32; 2]> = (0..calls as i32).map(|i| [i, i + 1]).collect();
    let entry_ops: Vec<_> = entry_ids
        .iter()
        .map(|pair| (COMPOSITE, &pair[..1], &pair[1..]))
        .collect();
    let composites: Vec<(usize, i32)> = (0..calls).map(|i| (i, 1)).collect();
    let entry = graph_with(
        &tensors(&entry_names),
        &[0],
        &[calls as i32],
        &entry_ops,
        &composites,
    );
    let model = model_with(vec![entry, decomposition], &[]);
    assert_refused(&model, unsupported(), 65);
}

/// Builds the models of the subgraphs `composite` and of the subgraph `flat`, with the
/// constants `constants`, and checks them as [`assert_same_as_flat`].
fn assert_models_agree(composite: Vec<Fields>, flat: Fields, constants: &[[f32; 4]]) {
    let composite = Aligned::copy(&model_with(composite, constants));
    let flat = Aligned::copy(&model_with(vec![flat], constants));
    assert_same_as_flat(composite.bytes(), flat.bytes());
}

/// A decomposition of inputs `[a, b]` and outputs `[ABS(a), NEG(b)]`, whose parameters are not
/// in the order of its tensors: `a` is tensor 3, `b` tensor 1, the outputs tensors 2 and 0. It
/// computes `NEG(b)` first.
fn swap() -> Fields {
    let operators = [(NEG, &[1][..], &[0][..]), (ABS, &[3], &[2])];
    let names = ["nb", "b", "aa", "a"];
    graph_with(&tensors(&names), &[3, 1], &[2, 0], &operators, &[])
}

#[test]
fn parameters_map_by_position() {
    // h = NEG(x); (p, q) = COMPOSITE(x, h) = (ABS(x), NEG(h)), NEG first.
    let names = ["x", "h", "p", "q"];
    let operators = [(NEG, &[0][..], &[1][..]), (COMPOSITE, &[0, 1], &[2, 3])];
    let entry = graph_with(&tensors(&names), &[0], &[2, 3], &operators, &[(1, 1)]);
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (NEG, &[1], &[3]),
        (ABS, &[0], &[2]),
    ];
    let flat = graph_with(&tensors(&names), &[0], &[2, 3], &operators, &[]);
    assert_models_agree(vec![entry.clone(), swap()], flat, &[]);
    let composite = Aligned::copy(&model_with(vec![entry, swap()], &[]));
    let (output, _, _) = run(composite.bytes());
    let expected = [bits(&[1.0, 2.0, 3.0, 4.0]), bits(&[-1.0, 2.0, -3.0, 4.0])];
    assert_eq!(output, expected);

    // Subgraph 1 calls subgraph 2 with its inputs and outputs swapped: (d, c) = COMPOSITE(b, a)
    // = (ABS(b), NEG(a)), so (p, q) = (c, d) = (NEG(x), ABS(h)), NEG first.
    let operators = [(COMPOSITE, &[1, 0][..], &[3, 2][..])];
    let middle = graph_with(
        &tensors(&["a", "b", "c", "d"]),
        &[0, 1],
        &[2, 3],
        &operators,
        &[(0, 2)],
    );
    let operators = [(NEG, &[0][..], &[1][..]), (COMPOSITE, &[0, 1], &[2, 3])];
    let entry = graph_with(&tensors(&names), &[0], &[2, 3], &operators, &[(1, 1)]);
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (NEG, &[0], &[2]),
        (ABS, &[1], &[3]),
    ];
    let flat = graph_with(&tensors(&names), &[0], &[2, 3], &operators, &[]);
    assert_models_agree(vec![entry.clone(), middle.clone(), swap()], flat, &[]);
    let composite = Aligned::copy(&model_with(vec![entry, middle, swap()], &[]));
    let (output, _, _) = run(composite.bytes());
    let expected = [bits(&[1.0, -2.0, 3.0, -4.0]), bits(&[1.0, 2.0, 3.0, 4.0])];
    assert_eq!(output, expected);
}

#[test]
fn a_constant_argument_stays_in_the_model() {
    // y = COMPOSITE(x, K), K given as the weight of `odml.rms_norm` is: the decomposition
    // computes a + NEG(w), which changes if its inputs are swapped.
    let operators = [(NEG, &[1][..], &[2][..]), (ADD, &[0, 2], &[3])];
    let names = ["a", "w", "n", "c"];
    let decomposition = graph_with(&tensors(&names), &[0, 1], &[3], &operators, &[]);
    let operators = [(COMPOSITE, &[0, 1][..], &[2][..])];
    let entry = graph_with(
        &tensors(&["x", "k", "y"]),
        &[0],
        &[2],
        &operators,
        &[(0, 1)],
    );
    let operators = [(NEG, &[1][..], &[2][..]), (ADD, &[0, 2], &[3])];
    let flat = graph_with(&tensors(&["x", "k", "n", "y"]), &[0], &[3], &operators, &[]);
    assert_models_agree(vec![entry.clone(), decomposition.clone()], flat, &[K]);
    let composite = Aligned::copy(&model_with(vec![entry, decomposition], &[K]));
    let (output, _, _) = run(composite.bytes());
    assert_eq!(output, [bits(&[-1.5, 1.75, -2.0, -4.0])]);
}

#[test]
fn one_tensor_can_be_two_arguments() {
    // y = COMPOSITE(x, x) = ABS(a) + b: two parameters for the same tensor of the caller.
    let operators = [(ABS, &[0][..], &[2][..]), (ADD, &[2, 1], &[3])];
    let names = ["a", "b", "m", "c"];
    let decomposition = graph_with(&tensors(&names), &[0, 1], &[3], &operators, &[]);
    let operators = [(COMPOSITE, &[0, 0][..], &[1][..])];
    let entry = graph_with(&tensors(&["x", "y"]), &[0], &[1], &operators, &[(0, 1)]);
    let operators = [(ABS, &[0][..], &[1][..]), (ADD, &[1, 0], &[2])];
    let flat = graph_with(&tensors(&["x", "m", "y"]), &[0], &[2], &operators, &[]);
    assert_models_agree(vec![entry, decomposition], flat, &[]);
}

#[test]
fn an_argument_lives_after_the_composite() {
    // h = COMPOSITE(x) = NEG(x) + K; y = h + x: x is read again after the composite.
    let operators = [(COMPOSITE, &[0][..], &[1][..]), (ADD, &[1, 0], &[2])];
    let entry = graph_with(
        &tensors(&["x", "h", "y"]),
        &[0],
        &[2],
        &operators,
        &[(0, 1)],
    );
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (ADD, &[1, 2], &[3]),
        (ADD, &[3, 0], &[4]),
    ];
    let names = ["x", "b", "k", "h", "y"];
    let flat = graph_with(&tensors(&names), &[0], &[4], &operators, &[]);
    assert_models_agree(vec![entry, negate_add()], flat, &[K]);
}

#[test]
fn a_dead_tensor_in_a_decomposition_is_computed() {
    // c = NEG(a), and ABS(a) goes nowhere.
    let operators = [(ABS, &[0][..], &[1][..]), (NEG, &[0], &[2])];
    let decomposition = graph_with(&tensors(&["a", "u", "c"]), &[0], &[2], &operators, &[]);
    let flat = graph_with(&tensors(&["x", "u", "y"]), &[0], &[2], &operators, &[]);
    assert_models_agree(vec![call(1), decomposition], flat, &[]);
}

#[test]
fn an_unused_result_of_a_composite_is_computed() {
    // h = NEG(x); (p, u) = COMPOSITE(x, h) = (ABS(x), NEG(h)); y = NEG(p): nothing reads u.
    let names = ["x", "h", "p", "u", "y"];
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (COMPOSITE, &[0, 1], &[2, 3]),
        (NEG, &[2], &[4]),
    ];
    let entry = graph_with(&tensors(&names), &[0], &[4], &operators, &[(1, 1)]);
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (NEG, &[1], &[3]),
        (ABS, &[0], &[2]),
        (NEG, &[2], &[4]),
    ];
    let flat = graph_with(&tensors(&names), &[0], &[4], &operators, &[]);
    assert_models_agree(vec![entry, swap()], flat, &[]);
}

#[test]
fn a_decomposition_without_operators_adds_none() {
    // h = NEG(x); COMPOSITE() of no tensor; y = NEG(h).
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (COMPOSITE, &[], &[]),
        (NEG, &[1], &[2]),
    ];
    let names = ["x", "h", "y"];
    let entry = graph_with(&tensors(&names), &[0], &[2], &operators, &[(1, 1)]);
    let empty = graph_with(&[], &[], &[], &[], &[]);
    let operators = [(NEG, &[0][..], &[1][..]), (NEG, &[1], &[2])];
    let flat = graph_with(&tensors(&names), &[0], &[2], &operators, &[]);
    assert_models_agree(vec![entry, empty], flat, &[]);
}

#[test]
fn a_result_can_be_read_inside_its_decomposition() {
    // (p, q) = COMPOSITE(x) = (c, d), with c = NEG(a) and d = ABS(c).
    let operators = [(NEG, &[0][..], &[1][..]), (ABS, &[1], &[2])];
    let decomposition = graph_with(&tensors(&["a", "c", "d"]), &[0], &[1, 2], &operators, &[]);
    let operators = [(COMPOSITE, &[0][..], &[1, 2][..])];
    let names = ["x", "p", "q"];
    let entry = graph_with(&tensors(&names), &[0], &[1, 2], &operators, &[(0, 1)]);
    let operators = [(NEG, &[0][..], &[1][..]), (ABS, &[1], &[2])];
    let flat = graph_with(&tensors(&names), &[0], &[1, 2], &operators, &[]);
    assert_models_agree(vec![entry, decomposition], flat, &[]);
}

#[test]
fn a_decomposition_that_writes_to_its_input_is_malformed() {
    // a = ADD(a, K); c = NEG(a). LiteRT copies the argument into `a` and writes to the copy;
    // inlined, the ADD would write to the tensor of the caller, which is already produced.
    let operators = [(ADD, &[0, 1][..], &[0][..]), (NEG, &[0], &[2])];
    let writer = graph_with(&tensors(&["a", "k", "c"]), &[0], &[2], &operators, &[]);
    // h = COMPOSITE(x); y = ADD(h, x): the argument is a graph input.
    let operators = [(COMPOSITE, &[0][..], &[1][..]), (ADD, &[1, 0], &[2])];
    let names = ["x", "h", "y"];
    let entry = graph_with(&tensors(&names), &[0], &[2], &operators, &[(0, 1)]);
    let model = model_with(vec![entry, writer.clone()], &[K]);
    assert_inlined_but_fails(&model, malformed());
    // g = NEG(x); h = COMPOSITE(g); y = ADD(h, g): an argument that an operator produces.
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (COMPOSITE, &[1], &[2]),
        (ADD, &[2, 1], &[3]),
    ];
    let names = ["x", "g", "h", "y"];
    let entry = graph_with(&tensors(&names), &[0], &[3], &operators, &[(1, 1)]);
    assert_inlined_but_fails(&model_with(vec![entry, writer], &[K]), malformed());
}

/// `y = COMPOSITE(x)` calling subgraph 1, then `decomposition` as subgraph 1, with the constant
/// [`K`].
fn called(decomposition: Fields) -> Vec<u8> {
    model_with(vec![call(1), decomposition], &[K])
}

#[test]
fn each_parameter_must_match_its_argument() {
    // An int8 parameter for a float32 argument: another type and a quantization.
    let mut decomposition = negate_add();
    set_int8(&mut decomposition, 0, 0.5, 0);
    assert_refused(&called(decomposition), unsupported(), 0);
    // An int32 parameter without quantization: only the type differs.
    let mut decomposition = negate_add();
    let tensor_type = signature_models::flatbuffer::id::tensor::TYPE;
    for (field, value) in tensor_mut(&mut decomposition, 0).iter_mut() {
        if *field == tensor_type {
            // `TensorType.INT32`.
            *value = signature_models::flatbuffer::Field::I8(2);
        }
    }
    assert_refused(&called(decomposition), unsupported(), 0);

    // int8 on both sides, (scale, zero point) 0.5 and 0 in the entry subgraph. The decomposition
    // has another input zero point, another input scale, or another output zero point.
    let mut entry = call(1);
    set_int8(&mut entry, 0, 0.5, 0);
    set_int8(&mut entry, 1, 0.5, 0);
    for (input, output) in [
        ((0.5, 1), (0.5, 0)),
        ((0.25, 0), (0.5, 0)),
        ((0.5, 0), (0.5, 1)),
    ] {
        let mut decomposition =
            graph_with(&tensors(&["a", "c"]), &[0], &[1], &[(NEG, &[0], &[1])], &[]);
        set_int8(&mut decomposition, 0, input.0, input.1);
        set_int8(&mut decomposition, 1, output.0, output.1);
        assert_refused(
            &model_with(vec![entry.clone(), decomposition], &[]),
            unsupported(),
            0,
        );
    }
    // The same quantization: the int8 ABS of the decomposition runs.
    let mut decomposition =
        graph_with(&tensors(&["a", "c"]), &[0], &[1], &[(ABS, &[0], &[1])], &[]);
    set_int8(&mut decomposition, 0, 0.5, 0);
    set_int8(&mut decomposition, 1, 0.5, 0);
    let model = Aligned::copy(&model_with(vec![entry, decomposition], &[]));
    assert_eq!(
        load(model.bytes()).map(|graph| graph.operator_count()),
        Ok(1)
    );

    // A constant parameter.
    let constant = graph_with(&tensors(&["k", "c"]), &[0], &[1], &[(NEG, &[0], &[1])], &[]);
    assert_refused(&called(constant), unsupported(), 0);

    // A variable parameter.
    let mut variable = graph_with(&tensors(&["a", "c"]), &[0], &[1], &[(NEG, &[0], &[1])], &[]);
    let is_variable = signature_models::flatbuffer::id::tensor::IS_VARIABLE;
    tensor_mut(&mut variable, 0).push((is_variable, signature_models::flatbuffer::Field::U8(1)));
    assert_refused(&called(variable), unsupported(), 0);

    // A parameter listed twice: both inputs of the operator would be the same tensor.
    let operators = [(NEG, &[0][..], &[1][..]), (COMPOSITE, &[0, 1], &[2])];
    let entry = graph_with(
        &tensors(&["x", "h", "y"]),
        &[0],
        &[2],
        &operators,
        &[(1, 1)],
    );
    let twice = graph_with(
        &tensors(&["a", "c"]),
        &[0, 0],
        &[1],
        &[(ADD, &[0, 0], &[1])],
        &[],
    );
    assert_refused(&model_with(vec![entry, twice], &[]), unsupported(), 1);
}

#[test]
fn an_operator_has_at_most_16_inputs_and_8_outputs() {
    let names: Vec<String> = (0..18).map(|i| format!("t{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let ids: Vec<i32> = (0..18).collect();
    // 17 inputs, then 9 outputs.
    for (inputs, outputs) in [(&ids[..17], &ids[17..]), (&ids[..1], &ids[1..10])] {
        let operators = [(COMPOSITE, inputs, outputs)];
        let entry = graph_with(&tensors(&names), &[0], &outputs[..1], &operators, &[(0, 1)]);
        assert_refused(
            &model_with(vec![entry, negate_add()], &[K]),
            unsupported(),
            0,
        );
    }

    // Exactly 16 inputs and 8 outputs: h = NEG(x), then r_j = ADD(i_2j, i_2j+1) in a composite
    // whose arguments are x, h and K in turn.
    let arguments: Vec<i32> = (0..16).map(|i| i % 3).collect();
    let results: Vec<i32> = (3..11).collect();
    let entry_names: Vec<String> = ["x", "h", "k"]
        .into_iter()
        .map(str::to_owned)
        .chain((0..8).map(|j| format!("o{j}")))
        .collect();
    let entry_names: Vec<&str> = entry_names.iter().map(String::as_str).collect();
    let operators = [
        (NEG, &[0][..], &[1][..]),
        (COMPOSITE, &arguments[..], &results[..]),
    ];
    let entry = graph_with(
        &tensors(&entry_names),
        &[0],
        &results,
        &operators,
        &[(1, 1)],
    );
    let names: Vec<String> = (0..16)
        .map(|i| format!("i{i}"))
        .chain((0..8).map(|j| format!("r{j}")))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let adds: Vec<[i32; 3]> = (0..8).map(|j| [2 * j, 2 * j + 1, 16 + j]).collect();
    let operators: Vec<_> = adds.iter().map(|t| (ADD, &t[..2], &t[2..])).collect();
    let (inputs, outputs): (Vec<i32>, Vec<i32>) = ((0..16).collect(), (16..24).collect());
    let decomposition = graph_with(&tensors(&names), &inputs, &outputs, &operators, &[]);
    let adds: Vec<[i32; 3]> = adds
        .iter()
        .map(|t| {
            [
                arguments[t[0] as usize],
                arguments[t[1] as usize],
                t[2] - 13,
            ]
        })
        .collect();
    let mut operators = vec![(NEG, &[0][..], &[1][..])];
    operators.extend(adds.iter().map(|t| (ADD, &t[..2], &t[2..])));
    let flat = graph_with(&tensors(&entry_names), &[0], &results, &operators, &[]);
    assert_models_agree(vec![entry, decomposition], flat, &[K]);
}

#[test]
fn each_output_of_a_decomposition_is_an_operator_result() {
    // A constant output.
    let constant = graph_with(&tensors(&["a", "k"]), &[0], &[1], &[], &[]);
    assert_refused(&called(constant), unsupported(), 0);
    // An omitted output of the operator, or `-1` in the outputs of the decomposition: the
    // reader refuses both before loading inlines anything.
    // y = NEG(x) is the output of the graph, so that only the `-1` is wrong.
    let operators = [(COMPOSITE, &[0][..], &[-1][..]), (NEG, &[0], &[1])];
    let entry = graph_with(&tensors(&["x", "y"]), &[0], &[1], &operators, &[(0, 1)]);
    let omitted = graph_with(&tensors(&["a", "c"]), &[0], &[-1], &[], &[]);
    for model in [model_with(vec![entry, negate_add()], &[K]), called(omitted)] {
        let model = Aligned::copy(&model);
        let error = load(model.bytes()).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidEncoding);
        assert!(matches!(error.detail, Detail::MalformedModel { offset } if offset > 0));
    }
    // A result that no operator produces: the composite is inlined, and the planner finds that
    // the output of the graph is never written.
    let unproduced = graph_with(&tensors(&["a", "c"]), &[0], &[1], &[], &[]);
    assert_inlined_but_fails(&called(unproduced.clone()), malformed());
    // y = COMPOSITE(x); z = NEG(y): an operator reads the result that is never written.
    let operators = [(COMPOSITE, &[0][..], &[1][..]), (NEG, &[1], &[2])];
    let entry = graph_with(
        &tensors(&["x", "y", "z"]),
        &[0],
        &[2],
        &operators,
        &[(0, 1)],
    );
    assert_inlined_but_fails(&model_with(vec![entry, unproduced], &[]), malformed());
    // (y, z) = COMPOSITE(x) = (NEG(a), c), c never written; w = ADD(y, z).
    let one = graph_with(
        &tensors(&["a", "b", "c"]),
        &[0],
        &[1, 2],
        &[(NEG, &[0], &[1])],
        &[],
    );
    let operators = [(COMPOSITE, &[0][..], &[1, 2][..]), (ADD, &[1, 2], &[3])];
    let names = ["x", "y", "z", "w"];
    let entry = graph_with(&tensors(&names), &[0], &[3], &operators, &[(0, 1)]);
    assert_inlined_but_fails(&model_with(vec![entry, one], &[]), malformed());
}

#[test]
fn the_golden_case_inlines_two_calls_of_six_operators() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/ops/composite_rms_norm_f32/model.tflite"
    );
    let model = Aligned::read(std::path::Path::new(path));
    let operators = load(model.bytes()).map(|graph| graph.operator_count());
    assert_eq!(operators, Ok(12));
}
