//! Models with several subgraphs and signatures, built by hand for the tests: LiteRT writes
//! models with several signatures only from the TensorFlow converter, which the oracle does not
//! use.

#![allow(dead_code)]

#[path = "../../../nanoglia-tflite/tests/common/mod.rs"]
pub mod flatbuffer;

use flatbuffer::{Field, Value, finish, id, ints, s, table, tables};
use nanoglia::BuiltinOp;

pub type Fields = Vec<(u16, Field)>;

/// Operator codes of the models.
pub const ABS: u32 = 0;
pub const NEG: u32 = 1;
pub const COMPOSITE: u32 = 2;
pub const ADD: u32 = 3;

/// An operator: its opcode index, its input and output tensors.
pub type Operator<'a> = (u32, &'a [i32], &'a [i32]);

/// A subgraph of `[4]` float32 tensors named `tensors`.
pub fn graph(tensors: &[&str], inputs: &[i32], outputs: &[i32], operators: &[Operator]) -> Fields {
    let tensor = |name: &str| {
        vec![
            (id::tensor::SHAPE, ints(&[4])),
            (id::tensor::TYPE, Field::I8(0)),
            (id::tensor::NAME, s(name)),
        ]
    };
    let operator = |&(opcode, inputs, outputs): &Operator| {
        vec![
            (id::operator::OPCODE_INDEX, Field::U32(opcode)),
            (id::operator::INPUTS, ints(inputs)),
            (id::operator::OUTPUTS, ints(outputs)),
        ]
    };
    vec![
        (
            id::subgraph::TENSORS,
            tables(tensors.iter().map(|&name| tensor(name)).collect()),
        ),
        (id::subgraph::INPUTS, ints(inputs)),
        (id::subgraph::OUTPUTS, ints(outputs)),
        (
            id::subgraph::OPERATORS,
            tables(operators.iter().map(operator).collect()),
        ),
    ]
}

/// A subgraph of two tensors and one operator from the first to the second, with the
/// `StableHLOCompositeOptions` `options` if any.
pub fn subgraph(tensors: [&str; 2], opcode: u32, options: Option<Fields>) -> Fields {
    let mut fields = graph(&tensors, &[0], &[1], &[(opcode, &[0], &[1])]);
    if let Some(options) = options {
        let (_, Field::Ref(Value::Tables(operators))) = &mut fields[3] else {
            unreachable!()
        };
        let Value::Table(operator) = &mut operators[0] else {
            unreachable!()
        };
        operator.push((id::operator::BUILTIN_OPTIONS_2_TYPE, Field::U8(21)));
        operator.push((id::operator::BUILTIN_OPTIONS_2, table(options)));
    }
    fields
}

/// A signature with these names for the tensors of its inputs and outputs.
pub fn signature_maps(
    key: &str,
    entry: u32,
    inputs: &[(&str, u32)],
    outputs: &[(&str, u32)],
) -> Fields {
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

/// A signature that names tensor 0 `input` and tensor 1 `output`.
pub fn signature(key: &str, entry: u32, input: &str, output: &str) -> Fields {
    signature_maps(key, entry, &[(input, 0)], &[(output, 1)])
}

/// A model of these subgraphs and signatures, with the operator codes [`ABS`], [`NEG`],
/// [`COMPOSITE`] (`STABLEHLO_COMPOSITE`) and [`ADD`].
pub fn model(subgraphs: Vec<Fields>, signatures: Vec<Fields>) -> Vec<u8> {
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
                opcode(BuiltinOp::ADD),
            ]),
        ),
        (id::model::SUBGRAPHS, tables(subgraphs)),
        (id::model::BUFFERS, tables(vec![vec![]])),
        (id::model::SIGNATURE_DEFS, tables(signatures)),
    ]))
}

/// Two subgraphs, `ABS` then `NEG`, each the entry of a signature: `decode` and `prefill`.
pub fn two_signatures() -> Vec<u8> {
    model(
        vec![
            subgraph(["serving_tokens:0", "Identity:0"], ABS, None),
            subgraph(["prefill_tokens:0", "Identity_1:0"], NEG, None),
        ],
        vec![
            signature("decode", 0, "tokens", "logits"),
            signature("prefill", 1, "tokens", "logits"),
        ],
    )
}
