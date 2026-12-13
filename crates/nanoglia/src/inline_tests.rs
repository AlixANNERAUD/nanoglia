//! Unit tests of scopes of several instances, which loading does not build yet.

use super::*;
use crate::signature_models::{ABS, graph, model};

/// The scope of the innermost of `frames`, each `(subgraph, base, call)`, the entry first.
fn scope<'m>(model: Model<'m>, frames: &[(u32, u32, u32)]) -> Scope<'m> {
    let mut all = [Frame::default(); MAX_COMPOSITE_DEPTH + 1];
    for (i, &(subgraph, base, call)) in frames.iter().enumerate() {
        all[i].subgraph = subgraph;
        all[i].base = base;
        all[i].call = call;
    }
    Scope {
        model,
        frames: all,
        depth: frames.len() - 1,
    }
}

/// The tensor id of tensor `raw` of the subgraph of `scope`.
fn id(scope: &Scope<'_>, raw: i32) -> Result<Option<u32>> {
    scope.tensor(raw).map(|t| t.map(|t| t.index))
}

#[test]
fn parameters_stand_for_the_tensors_of_their_callers() {
    // The operator of each subgraph is the call of the next: its operands are the tensors that
    // the parameters of the next subgraph stand for.
    let bytes = model(
        vec![
            graph(&["x", "y"], &[0], &[1], &[(ABS, &[0, -1], &[1])]),
            graph(&["p", "q", "r"], &[0, 1], &[2], &[(ABS, &[0], &[2])]),
            graph(&["u", "v", "c"], &[0], &[1], &[(ABS, &[0], &[1])]),
        ],
        vec![],
    );
    let model = Model::parse(&bytes).unwrap();
    // `u` is `p`, which is `x`. `v` is `r`, which is `y`. `c` is a tensor of subgraph 2.
    let inner = scope(model, &[(0, 0, 0), (1, 2, 0), (2, 5, 0)]);
    assert_eq!(inner.subgraph_index(), 2);
    for (raw, expected) in [(0, Some(0)), (1, Some(1)), (2, Some(7)), (-1, None)] {
        assert_eq!(id(&inner, raw).unwrap(), expected);
    }
    // A scope of one frame is the entry subgraph: its tensors keep their indices.
    let entry = scope(model, &[(0, 0, 0)]);
    assert_eq!(id(&entry, 1).unwrap(), Some(1));
    // The call of subgraph 1 does not exist, and `q` is its omitted operand.
    let missing = scope(model, &[(0, 0, 0), (1, 2, 9)]);
    assert_eq!(
        id(&missing, 0).unwrap_err().detail,
        Detail::IndexOutOfRange { index: 9 }
    );
    let middle = scope(model, &[(0, 0, 0), (1, 2, 0)]);
    assert_eq!(
        id(&middle, 1).unwrap_err().detail,
        Detail::UnsupportedStructure
    );
}
