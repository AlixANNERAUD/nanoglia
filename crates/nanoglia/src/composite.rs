//! Recognition of the composite operations that a backend may run with one fused kernel.
//!
//! A `STABLEHLO_COMPOSITE` operator names an operation and calls a decomposition subgraph that
//! computes it. The name alone proves nothing: loading runs a fused kernel only for a
//! decomposition that it reads and verifies, operator by operator ([`recognize`]). The options of
//! the fused kernel come from the constants of the decomposition, not from the attributes of the
//! composite.

// The attention matcher serves a `float32` kernel only: a build without `float` (an int8
// firmware) links no matcher.
#[cfg(all(feature = "op-stablehlo-composite", feature = "float"))]
mod attention;
#[cfg(all(feature = "op-stablehlo-composite", feature = "float"))]
mod decomposition;

use nanoglia_core::{BuiltinOp, FusedComposite, OpCode};
use nanoglia_tflite::SubGraph;

/// A matcher: the fused operation that a decomposition subgraph computes, if it is one that the
/// matcher recognizes.
type Matcher = for<'a, 'm> fn(&'a SubGraph<'m>) -> Option<FusedComposite>;

/// The matchers of this build, tried in order. Each fused operation has the Cargo feature of
/// its operator, and the type features of its kernel: a build without them has no matcher for
/// it.
const MATCHERS: &[Matcher] = &[
    #[cfg(all(feature = "op-stablehlo-composite", feature = "float"))]
    attention::recognize,
    #[cfg(test)]
    recognize_for_tests,
];

/// The fused operation that decomposition subgraph `callee` computes, or `None` if it is none of
/// them. The name and the attributes of the composite are not read.
///
/// A decomposition that holds a composite operator is never recognized. Inlining then adds the
/// same operators and tensors to the budget as fusion: those of the decomposition, and no
/// other instance.
pub(crate) fn recognize(callee: &SubGraph<'_>) -> Option<FusedComposite> {
    if MATCHERS.is_empty() {
        return None;
    }
    let composite = OpCode::Builtin(BuiltinOp::STABLEHLO_COMPOSITE);
    // A header that cannot be read is treated as a composite operator: a doubt refuses fusion.
    let nested = (0..callee.operator_count()).any(|op| {
        callee
            .operator_header(op)
            .map_or(true, |header| header.code == composite)
    });
    if nested {
        return None;
    }
    MATCHERS.iter().find_map(|matcher| matcher(callee))
}

/// The matcher of the unit tests: a decomposition subgraph named `test.fused` is an attention.
/// The unit tests build such subgraphs on purpose; no other build has this matcher.
#[cfg(test)]
fn recognize_for_tests(callee: &SubGraph<'_>) -> Option<FusedComposite> {
    let options = nanoglia_core::AttentionOptions::new(1.0, 1.0, 1.0);
    (callee.name() == "test.fused").then_some(FusedComposite::ScaledDotProductAttention(options))
}
