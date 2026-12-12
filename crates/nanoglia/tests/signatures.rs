//! Models with several subgraphs and signatures (`LoadOptions::with_signature`): the subgraph
//! that loading selects, and the names of its inputs and outputs.

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{
    BuiltinOp, Detail, Encoding, Error, ErrorCode, Graph, LoadOptions, MemoryRequirements,
    ModelReport, OpCode, Registry, Target,
};

mod signature_models;

use signature_models::flatbuffer::{Field, s};
use signature_models::{
    ABS, ADD, COMPOSITE, Fields, NEG, graph, model, signature, signature_maps, subgraph,
    two_signatures,
};

fn load<'m>(model: &'m [u8], options: LoadOptions<'_>) -> nanoglia::Result<Graph<'m, Global>> {
    Graph::load_with_options(
        &Registry::default(),
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        options,
        Global,
    )
}

/// Computes `graph` on `[-1, 2, -3, 4]`.
fn compute(graph: &Graph<'_, Global>) -> Vec<f32> {
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    ctx.input_mut(0)
        .unwrap()
        .as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&[-1.0, 2.0, -3.0, 4.0]);
    ctx.compute().unwrap();
    ctx.output_by_name("logits")
        .unwrap()
        .as_slice::<f32>()
        .unwrap()
        .to_vec()
}

const UNSUPPORTED_STRUCTURE: Error = Error::new(
    ErrorCode::UnsupportedOperation,
    Detail::UnsupportedStructure,
);

#[test]
fn loads_the_named_signature() {
    let bytes = two_signatures();
    let decode = load(&bytes, LoadOptions::new().with_signature("decode")).unwrap();
    assert_eq!(decode.signature_key(), Some("decode"));
    assert_eq!(decode.operator_count(), 1);
    assert_eq!(compute(&decode), [1.0, 2.0, 3.0, 4.0]);

    let prefill = load(&bytes, LoadOptions::new().with_signature("prefill")).unwrap();
    assert_eq!(prefill.signature_key(), Some("prefill"));
    assert_eq!(compute(&prefill), [1.0, -2.0, 3.0, -4.0]);

    let error = load(&bytes, LoadOptions::new().with_signature("verify")).unwrap_err();
    assert_eq!(error, Error::new(ErrorCode::NotFound, Detail::None));
}

#[test]
fn names_come_from_the_signature() {
    let bytes = two_signatures();
    let graph = load(&bytes, LoadOptions::new().with_signature("prefill")).unwrap();
    assert_eq!(graph.input(0).unwrap().name, "tokens");
    assert_eq!(graph.output(0).unwrap().name, "logits");
    assert_eq!(graph.input_index("tokens").unwrap(), 0);
    assert_eq!(graph.output_index("logits").unwrap(), 0);
    // The tensor names are hidden behind the names of the signature.
    let error = graph.input_index("prefill_tokens:0").unwrap_err();
    assert_eq!(error.detail, Detail::TensorNotFound);
    let ctx = graph.init_execution_context_in(Global).unwrap();
    assert_eq!(ctx.output(0).unwrap().name(), "logits");
}

#[test]
fn selects_the_subgraph_without_a_name() {
    // Several subgraphs and several signatures: the application must choose.
    let bytes = two_signatures();
    assert_eq!(
        load(&bytes, LoadOptions::new()).unwrap_err(),
        UNSUPPORTED_STRUCTURE
    );

    // Several subgraphs and one signature: that one.
    let bytes = model(
        vec![
            subgraph(["x", "y"], ABS, None),
            subgraph(["a", "b"], NEG, None),
        ],
        vec![signature("prefill", 1, "tokens", "logits")],
    );
    let graph = load(&bytes, LoadOptions::new()).unwrap();
    assert_eq!(graph.signature_key(), Some("prefill"));
    assert_eq!(compute(&graph), [1.0, -2.0, 3.0, -4.0]);

    // Several subgraphs and no signature.
    let bytes = model(
        vec![
            subgraph(["x", "y"], ABS, None),
            subgraph(["a", "b"], NEG, None),
        ],
        vec![],
    );
    assert_eq!(
        load(&bytes, LoadOptions::new()).unwrap_err(),
        UNSUPPORTED_STRUCTURE
    );
    // No subgraph.
    let bytes = model(vec![], vec![]);
    assert_eq!(
        load(&bytes, LoadOptions::new()).unwrap_err(),
        UNSUPPORTED_STRUCTURE
    );
}

#[test]
fn one_subgraph_keeps_its_tensor_names() {
    let bytes = model(
        vec![subgraph(["serving_default_x:0", "Identity:0"], ABS, None)],
        vec![signature("serving_default", 0, "x", "logits")],
    );
    // Without a name: as before signatures were read, the names of the tensors.
    let graph = load(&bytes, LoadOptions::new()).unwrap();
    assert_eq!(graph.signature_key(), None);
    assert_eq!(graph.input(0).unwrap().name, "serving_default_x:0");
    assert_eq!(graph.input_index("serving_default_x:0").unwrap(), 0);
    assert_eq!(graph.output_index("Identity:0").unwrap(), 0);

    // Named: the names of the signature.
    let graph = load(&bytes, LoadOptions::new().with_signature("serving_default")).unwrap();
    assert_eq!(graph.input(0).unwrap().name, "x");
    assert_eq!(compute(&graph), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn a_composite_operator_has_no_kernel() {
    let composite = vec![
        (0, s("odml.rms_norm")),
        // The decomposition: subgraph 1.
        (1, Field::I32(1)),
    ];
    let bytes = model(
        vec![
            subgraph(["x", "y"], COMPOSITE, Some(composite)),
            subgraph(["a", "b"], ABS, None),
        ],
        vec![signature("decode", 0, "tokens", "logits")],
    );
    let unsupported = Error::unsupported(Detail::UnsupportedOp {
        op_index: 0,
        opcode: BuiltinOp::STABLEHLO_COMPOSITE.0,
    });
    assert_eq!(load(&bytes, LoadOptions::new()).unwrap_err(), unsupported);

    let options = LoadOptions::new().with_signature("decode");
    let mut opcodes = Vec::new();
    let report = ModelReport::check_with_options(
        &Registry::default(),
        &[&bytes],
        Encoding::Autodetect,
        Target::Auto,
        options,
        Global,
        |op| opcodes.push((op.opcode(), op.kernel().map(|_| ()))),
    )
    .unwrap();
    assert_eq!(
        opcodes,
        [(
            OpCode::Builtin(BuiltinOp::STABLEHLO_COMPOSITE),
            Err(unsupported)
        )]
    );
    assert_eq!((report.operators, report.unsupported), (1, 1));
    assert_eq!(report.memory, Err(unsupported));
}

#[test]
fn checks_and_sizes_the_same_signature() {
    let bytes = two_signatures();
    for key in ["decode", "prefill"] {
        let pinned = [0];
        let options = LoadOptions::new()
            .with_signature(key)
            .with_pinned_inputs(&pinned);
        let graph = load(&bytes, options).unwrap();
        let needs = MemoryRequirements::compute_with_options(
            &Registry::default(),
            &[&bytes],
            Encoding::Autodetect,
            Target::Auto,
            options,
            Global,
        )
        .unwrap();
        assert_eq!(graph.memory_requirements(), needs);

        let report = ModelReport::check_with_options(
            &Registry::default(),
            &[&bytes],
            Encoding::Autodetect,
            Target::Auto,
            options,
            Global,
            |_| {},
        )
        .unwrap();
        assert_eq!(report.memory.unwrap().requirements(), needs);
    }

    let error =
        MemoryRequirements::compute_in(&[&bytes], Encoding::Autodetect, Target::Auto, Global)
            .unwrap_err();
    assert_eq!(error, UNSUPPORTED_STRUCTURE);
    let error = ModelReport::check_with_options(
        &Registry::default(),
        &[&bytes],
        Encoding::Autodetect,
        Target::Auto,
        LoadOptions::new().with_signature("verify"),
        Global,
        |_| {},
    )
    .unwrap_err();
    assert_eq!(error.code, ErrorCode::NotFound);
}

/// One subgraph `y = abs(x0) + x1`: inputs `x0` and `x1` (tensors 0 and 1, or the names
/// `tensors` gives), intermediate tensor 2, output `y` (tensor 3); and the signatures
/// `signatures`.
fn two_inputs(tensors: [&str; 4], signatures: Vec<Fields>) -> Vec<u8> {
    model(
        vec![graph(
            &tensors,
            &[0, 1],
            &[3],
            &[(ABS, &[0], &[2]), (ADD, &[2, 1], &[3])],
        )],
        signatures,
    )
}

const TENSORS: [&str; 4] = ["x0", "x1", "t2", "y"];

fn main_signature() -> LoadOptions<'static> {
    LoadOptions::new().with_signature("main")
}

fn input_names<'m>(graph: &Graph<'m, Global>) -> Vec<&'m str> {
    graph.inputs().map(|input| input.name).collect()
}

fn not_found(error: Error) {
    assert_eq!(error.code, ErrorCode::NotFound, "{error}");
    assert_eq!(error.detail, Detail::TensorNotFound, "{error}");
}

#[test]
fn unnamed_inputs_keep_their_tensor_names() {
    // The signature names one input of two, and tensor 2, which is not an input: that name is
    // ignored.
    let bytes = two_inputs(
        TENSORS,
        vec![signature_maps(
            "main",
            0,
            &[("b", 1), ("t", 2)],
            &[("out", 3)],
        )],
    );
    let graph = load(&bytes, main_signature()).unwrap();
    assert_eq!(input_names(&graph), ["x0", "b"]);
    assert_eq!(graph.output(0).unwrap().name, "out");
    assert_eq!(graph.input_index("x0").unwrap(), 0);
    assert_eq!(graph.input_index("b").unwrap(), 1);
    // A tensor name hidden by a name of the signature, and a name for a tensor that is not an
    // input.
    not_found(graph.input_index("x1").unwrap_err());
    not_found(graph.input_index("t").unwrap_err());
    not_found(graph.output_index("y").unwrap_err());
}

#[test]
fn signature_names_come_before_tensor_names() {
    // Input 0 is not in the signature, and its tensor has the name the signature gives input 1.
    let bytes = two_inputs(
        ["b", "x1", "t2", "y"],
        vec![signature_maps("main", 0, &[("b", 1)], &[("out", 3)])],
    );
    let graph = load(&bytes, main_signature()).unwrap();
    assert_eq!(input_names(&graph), ["b", "b"]);
    assert_eq!(graph.input_index("b").unwrap(), 1);

    // Without the signature, the names of the tensors only.
    let graph = load(&bytes, LoadOptions::new()).unwrap();
    assert_eq!(input_names(&graph), ["b", "x1"]);
    assert_eq!(graph.input_index("b").unwrap(), 0);
}

#[test]
fn an_empty_name_keeps_the_tensor_name() {
    let bytes = two_inputs(
        TENSORS,
        vec![signature_maps("main", 0, &[("", 0), ("b", 1)], &[("", 3)])],
    );
    let graph = load(&bytes, main_signature()).unwrap();
    assert_eq!(input_names(&graph), ["x0", "b"]);
    assert_eq!(graph.output(0).unwrap().name, "y");
    assert_eq!(graph.input_index("x0").unwrap(), 0);
    assert_eq!(graph.output_index("y").unwrap(), 0);
    not_found(graph.input_index("").unwrap_err());
    let ctx = graph.init_execution_context_in(Global).unwrap();
    assert_eq!(ctx.output_by_name("y").unwrap().name(), "y");
}

#[test]
fn duplicate_keys_and_names_take_the_first() {
    let bytes = model(
        vec![
            graph(
                &TENSORS,
                &[0, 1],
                &[3],
                &[(ABS, &[0], &[2]), (ADD, &[2, 1], &[3])],
            ),
            subgraph(["p", "q"], NEG, None),
        ],
        vec![
            // Tensor 0 named twice, and two inputs named `a`.
            signature_maps("main", 0, &[("a", 0), ("c", 0), ("a", 1)], &[("out", 3)]),
            signature("main", 1, "p", "q"),
        ],
    );
    let graph = load(&bytes, main_signature()).unwrap();
    assert_eq!(graph.operator_count(), 2);
    assert_eq!(input_names(&graph), ["a", "a"]);
    assert_eq!(graph.input_index("a").unwrap(), 0);
    not_found(graph.input_index("c").unwrap_err());
}

#[test]
fn pinned_indices_are_positions_in_the_subgraph() {
    // The signature lists the inputs in the reverse order of the subgraph.
    let bytes = two_inputs(
        TENSORS,
        vec![signature_maps(
            "main",
            0,
            &[("b", 1), ("a", 0)],
            &[("out", 3)],
        )],
    );
    let a = [1.0, 2.0, 3.0, 4.0];
    let b = [10.0, 20.0, 30.0, 40.0];
    let run = |pinned: &[usize]| {
        let graph = load(&bytes, main_signature().with_pinned_inputs(pinned)).unwrap();
        assert_eq!(input_names(&graph), ["a", "b"]);
        let mut ctx = graph.init_execution_context_in(Global).unwrap();
        for (index, values) in [(0, &a), (1, &b)] {
            ctx.input_mut(index)
                .unwrap()
                .as_mut_slice::<f32>()
                .unwrap()
                .copy_from_slice(values);
        }
        ctx.compute().unwrap();
        let output = ctx.output(0).unwrap().as_slice::<f32>().unwrap().to_vec();
        assert_eq!(output, [11.0, 22.0, 33.0, 44.0]);
        let input = ctx
            .input_mut(0)
            .unwrap()
            .as_mut_slice::<f32>()
            .unwrap()
            .to_vec();
        input == a
    };
    // Index 0 is `a`, input 0 of the subgraph, not `b`, input 0 of the signature: pinned, it
    // keeps its values.
    assert!(run(&[0]));
    // Not pinned, the output takes the memory of `a` once `abs` has read it.
    assert!(
        !run(&[1]),
        "the planner no longer reuses the memory of input 0: change the model"
    );
}

#[test]
fn a_key_needs_a_signature() {
    // One subgraph and no signature: a key names nothing.
    let bytes = model(vec![subgraph(["x", "y"], ABS, None)], vec![]);
    let error = load(&bytes, LoadOptions::new().with_signature("serving_default")).unwrap_err();
    assert_eq!(error, Error::new(ErrorCode::NotFound, Detail::None));
}

#[test]
fn a_check_without_options_selects_the_only_signature() {
    let bytes = model(
        vec![
            subgraph(["x", "y"], ABS, None),
            subgraph(["a", "b"], NEG, None),
        ],
        vec![signature("prefill", 1, "tokens", "logits")],
    );
    let mut opcodes = Vec::new();
    let report = ModelReport::check_in(
        &[&bytes],
        Encoding::Autodetect,
        Target::Auto,
        Global,
        |op| opcodes.push(op.opcode()),
    )
    .unwrap();
    assert_eq!(opcodes, [OpCode::Builtin(BuiltinOp::NEG)]);
    assert_eq!((report.operators, report.unsupported), (1, 0));
    assert!(report.memory.is_ok());

    let bytes = two_signatures();
    let error = ModelReport::check_in(
        &[&bytes],
        Encoding::Autodetect,
        Target::Auto,
        Global,
        |_| {},
    )
    .unwrap_err();
    assert_eq!(error, UNSUPPORTED_STRUCTURE);
}
