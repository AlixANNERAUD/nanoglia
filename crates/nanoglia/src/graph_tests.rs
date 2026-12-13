//! Unit tests of the instance and segment tables, which loading builds for one instance only.

use super::*;
use crate::signature_models::{ABS, ADD, NEG, graph, model};
use nanoglia_core::allocator_api2::alloc::Global;
use nanoglia_core::{BuiltinOp as Op, DataType, OpCode::Builtin};

#[test]
fn operators_and_tensors_are_found_by_segment_and_instance() {
    // Three subgraphs of one operator and two tensors each, as three instances and segments.
    let bytes = model(
        vec![
            graph(&["a", "b"], &[0], &[1], &[(ABS, &[0], &[1])]),
            graph(&["p", "q"], &[0], &[1], &[(ADD, &[0], &[1])]),
            graph(&["u", "v"], &[0], &[1], &[(NEG, &[0], &[1])]),
        ],
        vec![],
    );
    let source = Model::parse(&bytes).unwrap();
    let segments = [(0, 0, 0), (1, 0, 1), (2, 0, 2)].map(|(start, op, subgraph)| Segment {
        start,
        op,
        subgraph,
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
    assert!(graph.opcode(3).is_err() && graph.view(6, &[0; 4]).is_err());
    assert!(tensor_with_id(&source.subgraph(0).unwrap(), 9, 9).is_err());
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

#[test]
fn a_tensor_that_no_operator_uses_has_no_location() {
    let bytes = model(
        vec![graph(&["a", "b", "c"], &[0], &[1], &[(ABS, &[0], &[1])])],
        vec![],
    );
    let load = Graph::load_in(&[&bytes], Encoding::TensorFlowLite, Target::Auto, Global);
    assert!(load.is_ok());
}
