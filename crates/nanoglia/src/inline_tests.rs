//! Unit tests of scopes built by hand: scopes of several instances, which loading does not build
//! yet, and requests that the walk never makes.

use super::*;
use crate::signature_models::{ABS, graph, model};

/// The scope of the innermost of `frames`, each `(subgraph, base, call)`, the entry first.
fn scope<'m>(model: Model<'m>, frames: &[(u32, u32, u32)]) -> Scope<'m> {
    let mut all = [Frame::default(); MAX_COMPOSITE_DEPTH + 1];
    for (frame, &(subgraph, base, call)) in all.iter_mut().zip(frames) {
        (frame.subgraph, frame.base, frame.call) = (subgraph, base, call);
    }
    Scope {
        model,
        frames: all,
        depth: frames.len() - 1,
    }
}

fn id(scope: &Scope<'_>, raw: i32) -> Result<Option<u32>> {
    scope.tensor(raw).map(|t| t.map(|t| t.index))
}

#[test]
fn parameters_stand_for_the_tensors_of_their_callers() {
    // The operator of each subgraph calls the next, with the operands its parameters stand for.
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
    assert_eq!(inner.subgraph_index(), Ok(2));
    for (raw, expected) in [(0, Some(0)), (1, Some(1)), (2, Some(7)), (-1, None)] {
        assert_eq!(id(&inner, raw).unwrap(), expected);
    }
    // A scope of one frame is the entry subgraph: its tensors keep their indices.
    let entry = scope(model, &[(0, 0, 0)]);
    assert_eq!(id(&entry, 1).unwrap(), Some(1));
    // The call of subgraph 1 does not exist, and `q` is its omitted operand.
    let missing = scope(model, &[(0, 0, 0), (1, 2, 9)]);
    let middle = scope(model, &[(0, 0, 0), (1, 2, 0)]);
    let details = [id(&missing, 0), id(&middle, 1)].map(|r| r.unwrap_err().detail);
    assert_eq!(details[0], Detail::IndexOutOfRange { index: 9 });
    assert_eq!(details[1], Detail::UnsupportedStructure);
}

#[test]
fn only_a_composite_operator_runs_fused() {
    // The walk fuses composite operators only. Another operator with a fused operation is a
    // malformed request, refused before any backend is asked.
    let bytes = model(
        vec![graph(&["a", "b"], &[0], &[1], &[(ABS, &[0], &[1])])],
        vec![],
    );
    let entry = scope(Model::parse(&bytes).unwrap(), &[(0, 0, 0)]);
    let options = nanoglia_core::AttentionOptions::new(1.0, 1.0, 1.0);
    let kind = FusedComposite::ScaledDotProductAttention(options);
    let registry = Registry::new(&[]);
    let chosen = graph::choose(&registry, Target::Auto, &entry, 0, 0, Some(kind), None);
    assert_eq!(chosen.err(), Some(graph::malformed()));
}
