//! Unit tests of the instance and segment tables, which loading builds for one instance only.

use super::*;
use crate::signature_models::{ABS, ADD, NEG, graph, model};
use nanoglia_core::{BuiltinOp as Op, DataType, OpCode::Builtin};

#[test]
fn operators_and_tensors_are_found_by_segment_and_instance() {
    let bytes = model(
        vec![
            graph(&["a", "b"], &[0], &[1], &[(ABS, &[0], &[1])]),
            graph(&["p", "q"], &[0], &[1], &[(ADD, &[0], &[1])]),
            graph(&["u", "v"], &[0], &[1], &[(NEG, &[0], &[1])]),
        ],
        vec![],
    );
    let source = Model::parse(&bytes).unwrap();
    let segments = [0, 1, 2].map(|i| Segment {
        start: i,
        op: 0,
        subgraph: i,
    });
    let instances = [(0, 0), (1, 2), (2, 4)].map(|(subgraph, base)| Instance { subgraph, base });
    let graph = GraphTensors {
        source: &source,
        entry: 0,
        instances: &instances,
        segments: &segments,
        locations: &[Location::Arena { offset: 0, len: 4 }; 6],
        model: &bytes,
    };
    for (index, op) in [Op::ABS, Op::ADD, Op::NEG].into_iter().enumerate() {
        assert_eq!(graph.opcode(index).unwrap(), Builtin(op));
    }
    for (raw, name) in ["a", "b", "p", "q", "u", "v"].into_iter().enumerate() {
        assert_eq!(graph.view(raw as i32, &[0; 4]).unwrap().name(), name);
    }
    let errors = [
        graph.opcode(3).unwrap_err(),
        graph.view(6, &[0; 4]).unwrap_err(),
    ];
    let expected = [
        Detail::IndexOutOfRange { index: 1 },
        Detail::MalformedModel { offset: 0 },
    ];
    assert_eq!(errors.map(|error| error.detail), expected);
    let outside = tensor_with_id(&source.subgraph(0).unwrap(), 9, 9).unwrap_err();
    assert_eq!(outside.detail, Detail::IndexOutOfRange { index: 9 });
}

#[test]
fn an_unaligned_constant_is_refused() {
    let bytes = [0u8; 12];
    let start = bytes.as_ptr().align_offset(4) + 1;
    let mut desc = NO_TENSOR;
    desc.index = 3;
    desc.dtype = DataType::F32;
    desc.data = Some(&bytes[start..start + 4]);
    let error = check_aligned(&desc).unwrap_err();
    assert_eq!(error.detail, Detail::Misaligned { tensor: 3 });
}

#[cfg(all(feature = "float", feature = "op-abs"))]
#[test]
fn a_model_with_a_tensor_that_no_operator_uses_loads() {
    let float32 = graph(&["a", "b", "c"], &[0], &[1], &[(ABS, &[0], &[1])]);
    let bytes = model(vec![float32], vec![]);
    let alloc = nanoglia_core::allocator_api2::alloc::Global;
    assert!(Graph::load_in(&[&bytes], Encoding::TensorFlowLite, Target::Auto, alloc).is_ok());
}
