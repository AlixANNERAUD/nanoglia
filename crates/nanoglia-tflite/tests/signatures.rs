//! Signatures, several subgraphs and `STABLEHLO_COMPOSITE` options, on models built by hand.

mod common;

use common::{Field, Value, finish, finish_shared, id, ints, s, table, tables};
use nanoglia_core::{BuiltinOp, Detail, ErrorCode, OpCode, OpOptions};
use nanoglia_tflite::{Model, TensorMap};

type Fields = Vec<(u16, Field)>;

/// `BuiltinOptions2` union type of `StableHLOCompositeOptions`.
const COMPOSITE: u8 = 21;

/// A model with an entry subgraph of two tensors that calls its decomposition subgraph of
/// three tensors through a `STABLEHLO_COMPOSITE` operator, and a signature for each subgraph.
struct Spec {
    /// The options of the composite operator: union type and table, or the union type without
    /// a table.
    options: Option<(u8, Option<Fields>)>,
    /// The opcode of the operator of the entry subgraph.
    entry_opcode: u32,
    /// Whether the model has the decomposition subgraph (subgraph 1).
    decomposition: bool,
    signatures: Vec<Fields>,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            options: Some((COMPOSITE, Some(composite_options(1)))),
            entry_opcode: 0,
            decomposition: true,
            signatures: vec![
                signature("decode", 0, &[("x", 0)], &[("y", 1)]),
                signature("norm", 1, &[("a", 0)], &[("b", 1)]),
            ],
        }
    }
}

fn composite_options(decomposition: i32) -> Fields {
    vec![
        (id::composite::NAME, s("odml.rms_norm")),
        (
            id::composite::DECOMPOSITION_SUBGRAPH_INDEX,
            Field::I32(decomposition),
        ),
        (
            id::composite::COMPOSITE_ATTRIBUTES,
            Field::Ref(Value::Bytes(vec![1, 2, 3])),
        ),
        (id::composite::COMPOSITE_ATTRIBUTES_FORMAT, Field::I8(0)),
        (id::composite::VERSION, Field::I32(2)),
    ]
}

fn signature(key: &str, entry: u32, inputs: &[(&str, u32)], outputs: &[(&str, u32)]) -> Fields {
    let maps = |maps: &[(&str, u32)]| {
        tables(
            maps.iter()
                .map(|&(name, tensor)| {
                    vec![
                        (id::tensor_map::NAME, s(name)),
                        (id::tensor_map::TENSOR_INDEX, Field::U32(tensor)),
                    ]
                })
                .collect(),
        )
    };
    vec![
        (id::signature_def::INPUTS, maps(inputs)),
        (id::signature_def::OUTPUTS, maps(outputs)),
        (id::signature_def::SIGNATURE_KEY, s(key)),
        (id::signature_def::SUBGRAPH_INDEX, Field::U32(entry)),
    ]
}

/// A subgraph of float tensors and one operator from the first to the second.
fn subgraph(
    name: &str,
    tensors: &[&str],
    opcode: u32,
    options: Option<(u8, Option<Fields>)>,
) -> Fields {
    let tensor = |name: &str| {
        vec![
            (id::tensor::SHAPE, ints(&[1, 4])),
            (id::tensor::TYPE, Field::I8(0)),
            (id::tensor::NAME, s(name)),
        ]
    };
    let mut operator = vec![
        (id::operator::OPCODE_INDEX, Field::U32(opcode)),
        (id::operator::INPUTS, ints(&[0])),
        (id::operator::OUTPUTS, ints(&[1])),
    ];
    if let Some((ty, options)) = options {
        operator.push((id::operator::BUILTIN_OPTIONS_2_TYPE, Field::U8(ty)));
        if let Some(options) = options {
            operator.push((id::operator::BUILTIN_OPTIONS_2, table(options)));
        }
    }
    vec![
        (
            id::subgraph::TENSORS,
            tables(tensors.iter().map(|&name| tensor(name)).collect()),
        ),
        (id::subgraph::INPUTS, ints(&[0])),
        (id::subgraph::OUTPUTS, ints(&[1])),
        (id::subgraph::OPERATORS, tables(vec![operator])),
        (id::subgraph::NAME, s(name)),
    ]
}

impl Spec {
    fn bytes(&self) -> Vec<u8> {
        let opcode = |code: i32| {
            vec![
                (
                    id::opcode::DEPRECATED_BUILTIN_CODE,
                    Field::I8(code.min(127) as i8),
                ),
                (id::opcode::VERSION, Field::I32(1)),
                (id::opcode::BUILTIN_CODE, Field::I32(code)),
            ]
        };
        let mut subgraphs = vec![subgraph(
            "decode",
            &["serving_x:0", "y:0"],
            self.entry_opcode,
            self.options.clone(),
        )];
        if self.decomposition {
            subgraphs.push(subgraph("norm", &["a:0", "b:0", "c:0"], 1, None));
        }
        finish(&Value::Table(vec![
            (id::model::VERSION, Field::U32(3)),
            (
                id::model::OPERATOR_CODES,
                tables(vec![
                    opcode(BuiltinOp::STABLEHLO_COMPOSITE.0),
                    opcode(BuiltinOp::ABS.0),
                ]),
            ),
            (id::model::SUBGRAPHS, tables(subgraphs)),
            (id::model::BUFFERS, tables(vec![vec![]])),
            (id::model::SIGNATURE_DEFS, tables(self.signatures.clone())),
        ]))
    }
}

fn malformed(bytes: &[u8]) {
    let err = Model::parse(bytes).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidEncoding, "{err}");
    assert!(matches!(err.detail, Detail::MalformedModel { .. }), "{err}");
}

#[test]
fn reads_subgraphs_and_signatures() {
    let bytes = Spec::default().bytes();
    let model = Model::parse(&bytes).unwrap();
    assert_eq!(model.subgraph_count(), 2);
    assert_eq!(model.subgraph(1).unwrap().name(), "norm");
    assert_eq!(model.signature_count(), 2);

    let decode = model.signature(0).unwrap();
    assert_eq!(decode.key(), "decode");
    assert_eq!(decode.subgraph_index(), 0);
    assert_eq!((decode.input_count(), decode.output_count()), (1, 1));
    assert_eq!(
        decode.input(0).unwrap(),
        TensorMap {
            name: "x",
            tensor: 0
        }
    );
    assert_eq!(
        decode.output(0).unwrap(),
        TensorMap {
            name: "y",
            tensor: 1
        }
    );
    assert_eq!(
        decode.input(1).unwrap_err().detail,
        Detail::IndexOutOfRange { index: 1 }
    );
    assert_eq!(
        decode.output(1).unwrap_err().detail,
        Detail::IndexOutOfRange { index: 1 }
    );

    let norm = model.signature_by_key("norm").unwrap().unwrap();
    assert_eq!(norm.subgraph_index(), 1);
    assert_eq!(norm.input(0).unwrap().name, "a");
    assert!(model.signature_by_key("prefill").unwrap().is_none());
    assert_eq!(
        model.signature(2).unwrap_err().detail,
        Detail::IndexOutOfRange { index: 2 }
    );
}

#[test]
fn models_without_signatures() {
    let spec = Spec {
        signatures: Vec::new(),
        ..Spec::default()
    };
    let bytes = spec.bytes();
    let model = Model::parse(&bytes).unwrap();
    assert_eq!(model.signature_count(), 0);
    assert!(model.signature_by_key("").unwrap().is_none());

    // A signature without key or names: empty strings, entry subgraph 0.
    let spec = Spec {
        signatures: vec![vec![]],
        ..Spec::default()
    };
    let bytes = spec.bytes();
    let model = Model::parse(&bytes).unwrap();
    let signature = model.signature_by_key("").unwrap().unwrap();
    assert_eq!(
        (signature.subgraph_index(), signature.input_count()),
        (0, 0)
    );
}

#[test]
fn single_subgraph_with_a_signature() {
    // The usual export of a model with one function.
    let mut spec = Spec {
        options: None,
        entry_opcode: 1,
        decomposition: false,
        signatures: vec![signature(
            "serving_default",
            0,
            &[("input", 0)],
            &[("output", 1)],
        )],
    };
    let bytes = spec.bytes();
    let model = Model::parse(&bytes).unwrap();
    assert_eq!((model.subgraph_count(), model.signature_count()), (1, 1));
    let serving = model.signature_by_key("serving_default").unwrap().unwrap();
    assert_eq!(serving.subgraph_index(), 0);
    assert_eq!(serving.input(0).unwrap().name, "input");
    assert_eq!(serving.output(0).unwrap().tensor, 1);

    // Subgraph 1 does not exist.
    spec.signatures[0] = signature("serving_default", 1, &[], &[]);
    malformed(&spec.bytes());
}

#[test]
fn decodes_composite_options() {
    let bytes = Spec::default().bytes();
    let model = Model::parse(&bytes).unwrap();
    let op = model.subgraph(0).unwrap().operator(0).unwrap();
    assert_eq!(op.code, OpCode::Builtin(BuiltinOp::STABLEHLO_COMPOSITE));
    let OpOptions::Composite(options) = op.options else {
        panic!("{:?}", op.options);
    };
    assert_eq!(options.name, "odml.rms_norm");
    assert_eq!(options.decomposition_subgraph, 1);
    assert_eq!(options.attributes, &[1, 2, 3]);
    assert_eq!(options.attributes_format, 0);
    assert_eq!(options.version, 2);

    // Composite options on another operator are verified but not decoded.
    let spec = Spec {
        entry_opcode: 1,
        ..Spec::default()
    };
    let bytes = spec.bytes();
    let model = Model::parse(&bytes).unwrap();
    let op = model.subgraph(0).unwrap().operator(0).unwrap();
    assert_eq!(op.options, OpOptions::None);
}

#[test]
fn rejects_composites_without_options() {
    // No default exists for the decomposition subgraph: a composite operator without options
    // is malformed, whatever is missing.
    for options in [
        // Neither union type nor table.
        None,
        // Union type set, table absent.
        Some((COMPOSITE, None)),
        // Union type NONE with a table.
        Some((0, Some(composite_options(1)))),
    ] {
        let spec = Spec {
            options,
            ..Spec::default()
        };
        malformed(&spec.bytes());
    }
}

#[test]
fn rejects_out_of_range_indices() {
    // Entry subgraph of a signature.
    let mut spec = Spec::default();
    spec.signatures[1] = signature("norm", 2, &[], &[]);
    malformed(&spec.bytes());
    spec.signatures[1] = signature("norm", u32::MAX, &[], &[]);
    malformed(&spec.bytes());

    // Tensors of a signature: tensors of its entry subgraph. Tensor 2 exists in subgraph 1
    // only.
    let mut spec = Spec::default();
    spec.signatures[1] = signature("norm", 1, &[("a", 0), ("c", 2)], &[("b", 1)]);
    let bytes = spec.bytes();
    let model = Model::parse(&bytes).unwrap();
    let norm = model.signature_by_key("norm").unwrap().unwrap();
    assert_eq!(
        norm.input(1).unwrap(),
        TensorMap {
            name: "c",
            tensor: 2
        }
    );
    spec.signatures[0] = signature("decode", 0, &[("x", 2)], &[]);
    malformed(&spec.bytes());
    spec.signatures[0] = signature("decode", 0, &[], &[("y", u32::MAX)]);
    malformed(&spec.bytes());

    // Decomposition subgraph of a composite operator, whatever the operator.
    for decomposition in [2, -1, i32::MAX, i32::MIN] {
        for entry_opcode in [0, 1] {
            let spec = Spec {
                options: Some((COMPOSITE, Some(composite_options(decomposition)))),
                entry_opcode,
                ..Spec::default()
            };
            malformed(&spec.bytes());
        }
    }
    // The subgraph that holds the operator is a valid index: the reader does not look for
    // cycles.
    let spec = Spec {
        options: Some((COMPOSITE, Some(composite_options(0)))),
        ..Spec::default()
    };
    assert!(Model::parse(&spec.bytes()).is_ok());
}

#[test]
fn rejects_malformed_signatures_and_options() {
    // A composite operator with the options of another operator.
    let spec = Spec {
        options: Some((1, Some(vec![]))),
        ..Spec::default()
    };
    malformed(&spec.bytes());

    // Fields that do not fit their table: a byte where an int is expected.
    let mut options = composite_options(1);
    options[1] = (id::composite::DECOMPOSITION_SUBGRAPH_INDEX, Field::U8(1));
    options.truncate(2);
    let spec = Spec {
        options: Some((COMPOSITE, Some(options))),
        ..Spec::default()
    };
    malformed(&spec.bytes());

    // Strings must be UTF-8.
    let mut spec = Spec::default();
    spec.signatures[0][2] = (
        id::signature_def::SIGNATURE_KEY,
        Field::Ref(Value::Str(vec![0xff])),
    );
    malformed(&spec.bytes());
    let mut options = composite_options(1);
    options[0] = (id::composite::NAME, Field::Ref(Value::Str(vec![0xc3])));
    let spec = Spec {
        options: Some((COMPOSITE, Some(options))),
        ..Spec::default()
    };
    malformed(&spec.bytes());
}

/// A model whose entry subgraph has `count` composite operators that share one name of `len`
/// bytes.
fn shared_name(count: usize, len: usize) -> Vec<u8> {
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
    let operator = vec![
        (id::operator::OPCODE_INDEX, Field::U32(0)),
        (id::operator::INPUTS, ints(&[0])),
        (id::operator::OUTPUTS, ints(&[1])),
        (id::operator::BUILTIN_OPTIONS_2_TYPE, Field::U8(COMPOSITE)),
        (
            id::operator::BUILTIN_OPTIONS_2,
            table(vec![
                (id::composite::NAME, Field::Shared(0)),
                (id::composite::DECOMPOSITION_SUBGRAPH_INDEX, Field::I32(1)),
            ]),
        ),
    ];
    let mut entry = subgraph("decode", &["x", "y"], 0, None);
    entry[3] = (id::subgraph::OPERATORS, tables(vec![operator; count]));
    let root = Value::Table(vec![
        (id::model::VERSION, Field::U32(3)),
        (
            id::model::OPERATOR_CODES,
            tables(vec![
                opcode(BuiltinOp::STABLEHLO_COMPOSITE),
                opcode(BuiltinOp::ABS),
            ]),
        ),
        (
            id::model::SUBGRAPHS,
            tables(vec![entry, subgraph("norm", &["a", "b"], 1, None)]),
        ),
        (id::model::BUFFERS, tables(vec![vec![]])),
    ]);
    finish_shared(&root, &[Value::Str(vec![b'n'; len])])
}

#[test]
fn shared_composite_names_spend_the_budget() {
    // The verifier checks the name once for each operator that points to it. A few operators
    // stay within the budget (twice the size of the model).
    let bytes = shared_name(2, 64 * 1024);
    let model = Model::parse(&bytes).unwrap();
    let op = model.subgraph(0).unwrap().operator(1).unwrap();
    let OpOptions::Composite(options) = op.options else {
        panic!("{:?}", op.options);
    };
    assert_eq!(options.name.len(), 64 * 1024);

    // Many operators that share one long name exhaust the budget: 256 checks of 64 KiB for a
    // model of about 80 KiB.
    let bytes = shared_name(256, 64 * 1024);
    assert!(bytes.len() < 128 * 1024, "{}", bytes.len());
    malformed(&bytes);
}
