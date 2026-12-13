//! Tensors without elements. Such a tensor needs no data: LiteRT loads a model that reads one
//! that has no data (the shape input of a `RESHAPE` to a scalar is a constant `int32` tensor of
//! shape `[0]`), and so does nanoglia. A tensor that has elements and no data is still refused
//! when an operator reads it before another produces it.

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{BuiltinOp, Detail, Encoding, Graph, MemoryRequirements, ModelReport, Target};

#[allow(dead_code)]
mod common;
#[path = "../../nanoglia-tflite/tests/common/mod.rs"]
mod flatbuffer;

use common::Aligned;
use flatbuffer::{Field, Value, finish, id, ints, s, tables};

/// `TensorType.FLOAT32` and `TensorType.INT32`.
const F32: i8 = 0;
const I32: i8 = 2;

/// A tensor: its name, type, shape and buffer.
type Tensor<'a> = (&'a str, i8, &'a [i32], u32);

/// A model of one subgraph with these tensors and `RESHAPE` operators, each given as its input
/// and output tensors. Buffer 0 is the empty sentinel. Buffer 1 has no data field and buffer 2 has
/// a data field of zero bytes.
fn model(
    tensors: &[Tensor],
    inputs: &[i32],
    outputs: &[i32],
    operators: &[(&[i32], &[i32])],
) -> Aligned {
    model_of(BuiltinOp::RESHAPE, tensors, inputs, outputs, operators)
}

/// The same model with operators of the builtin `op`, which takes no options.
fn model_of(
    op: BuiltinOp,
    tensors: &[Tensor],
    inputs: &[i32],
    outputs: &[i32],
    operators: &[(&[i32], &[i32])],
) -> Aligned {
    let tensor = |&(name, dtype, shape, buffer): &Tensor| {
        vec![
            (id::tensor::SHAPE, ints(shape)),
            (id::tensor::TYPE, Field::I8(dtype)),
            (id::tensor::BUFFER, Field::U32(buffer)),
            (id::tensor::NAME, s(name)),
        ]
    };
    let operator = |&(inputs, outputs): &(&[i32], &[i32])| {
        vec![
            (id::operator::OPCODE_INDEX, Field::U32(0)),
            (id::operator::INPUTS, ints(inputs)),
            (id::operator::OUTPUTS, ints(outputs)),
        ]
    };
    let subgraph = vec![
        (
            id::subgraph::TENSORS,
            tables(tensors.iter().map(tensor).collect()),
        ),
        (id::subgraph::INPUTS, ints(inputs)),
        (id::subgraph::OUTPUTS, ints(outputs)),
        (
            id::subgraph::OPERATORS,
            tables(operators.iter().map(operator).collect()),
        ),
    ];
    let opcode = vec![
        (id::opcode::DEPRECATED_BUILTIN_CODE, Field::I8(op.0 as i8)),
        (id::opcode::VERSION, Field::I32(1)),
        (id::opcode::BUILTIN_CODE, Field::I32(op.0)),
    ];
    let buffers = vec![
        vec![],
        vec![],
        vec![(id::buffer::DATA, Field::Ref(Value::Bytes(vec![])))],
    ];
    let model = Value::Table(vec![
        (id::model::VERSION, Field::U32(3)),
        (id::model::OPERATOR_CODES, tables(vec![opcode])),
        (id::model::SUBGRAPHS, tables(vec![subgraph])),
        (id::model::BUFFERS, tables(buffers)),
    ]);
    Aligned::copy(&finish(&model))
}

fn load(model: &[u8]) -> nanoglia::Result<Graph<'_, Global>> {
    Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, Global)
}

/// `RESHAPE` of a `float32` tensor `[1]` to a scalar, with this shape tensor.
fn to_scalar(shape: Tensor) -> Aligned {
    let tensors = [("x", F32, &[1][..], 0), shape, ("y", F32, &[][..], 0)];
    model(&tensors, &[0], &[2], &[(&[0, 1], &[2])])
}

/// Checks that `model` loads, is reported as running and copies its input to its output.
fn assert_runs_as_a_copy(model: &Aligned) {
    let report = ModelReport::check_in(
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        Global,
        |_| {},
    )
    .unwrap();
    assert!(report.runs(), "{:?}", report.memory);
    assert_eq!(report.operators, 1);
    assert_eq!(report.unsupported, 0);
    MemoryRequirements::compute_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, Global)
        .unwrap();

    let graph = load(model.bytes()).unwrap();
    let mut context = graph.init_execution_context_in(Global).unwrap();
    context.set_input(0, &3.5f32.to_le_bytes()).unwrap();
    context.compute().unwrap();
    assert_eq!(context.output(0).unwrap().bytes(), 3.5f32.to_le_bytes());
}

#[test]
fn an_empty_shape_without_buffer_gives_a_scalar() {
    assert_runs_as_a_copy(&to_scalar(("shape", I32, &[0], 0)));
}

#[test]
fn an_empty_shape_in_a_buffer_without_data_gives_a_scalar() {
    assert_runs_as_a_copy(&to_scalar(("shape", I32, &[0], 1)));
}

#[test]
fn an_empty_shape_in_a_buffer_of_zero_bytes_gives_a_scalar() {
    assert_runs_as_a_copy(&to_scalar(("shape", I32, &[0], 2)));
}

#[test]
fn a_tensor_with_elements_and_no_data_is_refused() {
    // The shape `[1]` has one element, and no operator produces it.
    for buffer in [0, 1, 2] {
        let model = to_scalar(("shape", I32, &[1], buffer));
        assert_eq!(
            load(model.bytes()).unwrap_err().detail,
            Detail::MalformedModel { offset: 0 }
        );
        let report = ModelReport::check_in(
            &[model.bytes()],
            Encoding::Autodetect,
            Target::Auto,
            Global,
            |_| {},
        )
        .unwrap();
        assert!(!report.runs());
    }
}

#[test]
fn an_empty_tensor_produced_after_it_is_read_is_refused() {
    // Operator 0 reads tensor 1, operator 1 produces it from graph input 3.
    let tensors = [
        ("x", F32, &[1][..], 0),
        ("empty", I32, &[0][..], 0),
        ("y", F32, &[][..], 0),
        ("source", I32, &[0][..], 0),
    ];
    let model = model(&tensors, &[0, 3], &[2], &[(&[0, 1], &[2]), (&[3], &[1])]);
    assert_eq!(
        load(model.bytes()).unwrap_err().detail,
        Detail::MalformedModel { offset: 0 }
    );
}

#[test]
fn an_empty_tensor_produced_before_it_is_read_still_runs() {
    // x [0] -> a [0, 1] -> y [1, 0]: operators that produce and read tensors without elements.
    let tensors = [
        ("x", F32, &[0][..], 0),
        ("a", F32, &[0, 1][..], 0),
        ("y", F32, &[1, 0][..], 0),
    ];
    let model = model(&tensors, &[0], &[2], &[(&[0], &[1]), (&[1], &[2])]);
    let graph = load(model.bytes()).unwrap();
    let mut context = graph.init_execution_context_in(Global).unwrap();
    context.set_input(0, &[]).unwrap();
    context.compute().unwrap();
    assert!(context.output(0).unwrap().bytes().is_empty());
}

#[test]
fn a_typed_kernel_reads_an_empty_tensor_that_nothing_produces() {
    // `MAXIMUM` reads both inputs as `f32` slices, which must be aligned even when empty.
    for buffer in [0, 1, 2] {
        let tensors = [
            ("x", F32, &[0][..], 0),
            ("empty", F32, &[0][..], buffer),
            ("y", F32, &[0][..], 0),
        ];
        let model = model_of(BuiltinOp::MAXIMUM, &tensors, &[0], &[2], &[(&[0, 1], &[2])]);
        let graph = load(model.bytes()).unwrap();
        let mut context = graph.init_execution_context_in(Global).unwrap();
        context.set_input(0, &[]).unwrap();
        context.compute().unwrap();
        assert!(context.output(0).unwrap().bytes().is_empty());
    }
}

#[test]
fn an_empty_tensor_read_twice_then_produced_is_refused() {
    // Operators 0 and 1 read tensor 1, operator 2 produces it from graph input 4.
    let tensors = [
        ("x", F32, &[1][..], 0),
        ("empty", I32, &[0][..], 0),
        ("y", F32, &[][..], 0),
        ("z", F32, &[][..], 0),
        ("source", I32, &[0][..], 0),
    ];
    let model = model(
        &tensors,
        &[0, 4],
        &[2, 3],
        &[(&[0, 1], &[2]), (&[0, 1], &[3]), (&[4], &[1])],
    );
    assert_eq!(
        load(model.bytes()).unwrap_err().detail,
        Detail::MalformedModel { offset: 0 }
    );
}
