//! The reader of decomposition subgraphs that the matchers use: a trait, so that their unit tests
//! can give them decompositions that no converter writes.

use nanoglia_core::{OpCode, OpOptions, TensorDesc};

/// The most inputs of an operator that a matcher reads.
pub(crate) const MAX_NODE_INPUTS: usize = 2;

/// An operator of a decomposition, as a matcher reads it: an operator of one output and at most
/// [`MAX_NODE_INPUTS`] inputs. An operator with more inputs or outputs is `None`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Node<'m> {
    pub code: OpCode<'m>,
    pub options: OpOptions<'m>,
    /// The tensor indices of the inputs, `-1` for an omitted one. Only the first
    /// `input_count` are inputs.
    pub inputs: [i32; MAX_NODE_INPUTS],
    pub input_count: usize,
    /// The tensor index of the output.
    pub output: i32,
}

impl Node<'_> {
    /// The tensor index of input `i`, `None` if the operator has no input `i`.
    pub(crate) fn input(&self, i: usize) -> Option<i32> {
        self.inputs[..self.input_count].get(i).copied()
    }
}

/// A decomposition subgraph, as a matcher reads it. Every method returns `None` for what it
/// cannot read: the matcher then refuses the decomposition, and loading inlines it.
pub(crate) trait Decomposition<'m> {
    /// The tensor indices of the inputs and of the outputs of the subgraph, `None` unless it
    /// has `I` inputs and `O` outputs.
    fn parameters<const I: usize, const O: usize>(&self) -> Option<([i32; I], [i32; O])>;
    /// The number of operators.
    fn node_count(&self) -> usize;
    /// Operator `op`.
    fn node(&self, op: usize) -> Option<Node<'m>>;
    /// The number of tensors.
    fn tensor_total(&self) -> usize;
    /// Tensor `t`, and whether it is a variable. A constant that is not aligned for its type is
    /// `None`: inlining refuses it ([`Detail::Misaligned`](nanoglia_core::Detail::Misaligned)).
    fn tensor_desc(&self, t: usize) -> Option<(TensorDesc<'m>, bool)>;
}
