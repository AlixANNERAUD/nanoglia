//! Models with several subgraphs and signatures (`LoadOptions::with_signature`): the subgraph
//! that loading selects, and the names of its inputs and outputs.
//!
//! The models are built by hand: LiteRT writes models with several signatures only from the
//! TensorFlow converter, which the oracle does not use.

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{
    BuiltinOp, Detail, Encoding, Error, ErrorCode, Graph, LoadOptions, MemoryRequirements,
    ModelReport, OpCode, Registry, Target,
};

#[path = "../../nanoglia-tflite/tests/common/mod.rs"]
mod flatbuffer;

use flatbuffer::{Field, Value, finish, id, ints, s, table, tables};

type Fields = Vec<(u16, Field)>;

/// A subgraph of two `[4]` float32 tensors and one operator from the first to the second.
fn subgraph(tensors: [&str; 2], opcode: u32, options: Option<Fields>) -> Fields {
    let tensor = |name: &str| {
        vec![
            (id::tensor::SHAPE, ints(&[4])),
            (id::tensor::TYPE, Field::I8(0)),
            (id::tensor::NAME, s(name)),
        ]
    };
    let mut operator = vec![
        (id::operator::OPCODE_INDEX, Field::U32(opcode)),
        (id::operator::INPUTS, ints(&[0])),
        (id::operator::OUTPUTS, ints(&[1])),
    ];
    if let Some(options) = options {
        // `StableHLOCompositeOptions`.
        operator.push((id::operator::BUILTIN_OPTIONS_2_TYPE, Field::U8(21)));
        operator.push((id::operator::BUILTIN_OPTIONS_2, table(options)));
    }
    vec![
        (
            id::subgraph::TENSORS,
            tables(vec![tensor(tensors[0]), tensor(tensors[1])]),
        ),
        (id::subgraph::INPUTS, ints(&[0])),
        (id::subgraph::OUTPUTS, ints(&[1])),
        (id::subgraph::OPERATORS, tables(vec![operator])),
    ]
}

fn signature(key: &str, entry: u32, input: &str, output: &str) -> Fields {
    let map = |name: &str, tensor: u32| {
        tables(vec![vec![
            (id::tensor_map::NAME, s(name)),
            (id::tensor_map::TENSOR_INDEX, Field::U32(tensor)),
        ]])
    };
    vec![
        (id::signature_def::INPUTS, map(input, 0)),
        (id::signature_def::OUTPUTS, map(output, 1)),
        (id::signature_def::SIGNATURE_KEY, s(key)),
        (id::signature_def::SUBGRAPH_INDEX, Field::U32(entry)),
    ]
}

/// Operator codes of the models: index 0 `ABS`, 1 `NEG`, 2 `STABLEHLO_COMPOSITE`.
fn model(subgraphs: Vec<Fields>, signatures: Vec<Fields>) -> Vec<u8> {
    let opcode = |code: BuiltinOp| {
        vec![
            (
                id::opcode::DEPRECATED_BUILTIN_CODE,
                Field::I8(code.0.min(127) as i8),
            ),
            (id::opcode::VERSION, Field::I32(1)),
            (id::opcode::BUILTIN_CODE, Field::I32(code.0)),
        ]
    };
    finish(&Value::Table(vec![
        (id::model::VERSION, Field::U32(3)),
        (
            id::model::OPERATOR_CODES,
            tables(vec![
                opcode(BuiltinOp::ABS),
                opcode(BuiltinOp::NEG),
                opcode(BuiltinOp::STABLEHLO_COMPOSITE),
            ]),
        ),
        (id::model::SUBGRAPHS, tables(subgraphs)),
        (id::model::BUFFERS, tables(vec![vec![]])),
        (id::model::SIGNATURE_DEFS, tables(signatures)),
    ]))
}

/// Two subgraphs, `ABS` then `NEG`, each the entry of a signature: `decode` and `prefill`.
fn two_signatures() -> Vec<u8> {
    model(
        vec![
            subgraph(["serving_tokens:0", "Identity:0"], 0, None),
            subgraph(["prefill_tokens:0", "Identity_1:0"], 1, None),
        ],
        vec![
            signature("decode", 0, "tokens", "logits"),
            signature("prefill", 1, "tokens", "logits"),
        ],
    )
}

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
        vec![subgraph(["x", "y"], 0, None), subgraph(["a", "b"], 1, None)],
        vec![signature("prefill", 1, "tokens", "logits")],
    );
    let graph = load(&bytes, LoadOptions::new()).unwrap();
    assert_eq!(graph.signature_key(), Some("prefill"));
    assert_eq!(compute(&graph), [1.0, -2.0, 3.0, -4.0]);

    // Several subgraphs and no signature.
    let bytes = model(
        vec![subgraph(["x", "y"], 0, None), subgraph(["a", "b"], 1, None)],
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
        vec![subgraph(["serving_default_x:0", "Identity:0"], 0, None)],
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
            subgraph(["x", "y"], 2, Some(composite)),
            subgraph(["a", "b"], 0, None),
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
