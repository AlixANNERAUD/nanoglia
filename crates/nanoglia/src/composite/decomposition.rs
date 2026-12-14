//! The reader of decomposition subgraphs that the matchers use: a trait, so that their unit tests
//! can give them decompositions that no converter writes.

use nanoglia_core::{OpCode, OpOptions, TensorDesc, le::LeSlice};
use nanoglia_tflite::SubGraph;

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

impl<'m> Decomposition<'m> for SubGraph<'m> {
    fn parameters<const I: usize, const O: usize>(&self) -> Option<([i32; I], [i32; O])> {
        Some((indices(self.inputs())?, indices(self.outputs())?))
    }

    fn node_count(&self) -> usize {
        self.operator_count()
    }

    fn node(&self, op: usize) -> Option<Node<'m>> {
        let operator = self.operator(op).ok()?;
        let input_count = operator.inputs.len();
        if input_count > MAX_NODE_INPUTS || operator.outputs.len() != 1 {
            return None;
        }
        let mut inputs = [-1; MAX_NODE_INPUTS];
        for (slot, raw) in inputs.iter_mut().zip(operator.inputs.iter()) {
            *slot = raw;
        }
        Some(Node {
            code: operator.code,
            options: operator.options,
            inputs,
            input_count,
            output: operator.outputs.iter().next()?,
        })
    }

    fn tensor_total(&self) -> usize {
        self.tensor_count()
    }

    fn tensor_desc(&self, t: usize) -> Option<(TensorDesc<'m>, bool)> {
        let desc = self.tensor(t).ok()?;
        if let Some(data) = desc.data {
            if data.as_ptr().align_offset(desc.dtype.size().unwrap_or(1)) != 0 {
                return None;
            }
        }
        Some((desc, self.tensor_is_variable(t).ok()?))
    }
}

/// The `N` tensor indices of `list`, `None` unless it has `N`.
fn indices<const N: usize>(list: LeSlice<'_, i32>) -> Option<[i32; N]> {
    let mut out = [0; N];
    if list.len() != N {
        return None;
    }
    for (slot, raw) in out.iter_mut().zip(list.iter()) {
        *slot = raw;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::Decomposition;
    use crate::signature_models::{ADD, graph_with, model_with};
    use nanoglia_tflite::Model;

    #[test]
    fn an_operator_of_three_inputs_and_a_misaligned_constant_are_not_read() {
        let tensors = [("a", &[4][..], 0), ("k", &[4], 1), ("b", &[4], 0)];
        let operators = [(ADD, &[0, 1][..], &[2][..]), (ADD, &[0, 1, 0], &[2])];
        let subgraph = graph_with(&tensors, &[0], &[2], &operators, &[]);
        let bytes = model_with(vec![subgraph], &[[1.0; 4]]);
        // The constant is at a multiple of 16 bytes from the start of the model: a copy that
        // starts one byte after a multiple of 16 misaligns it.
        let mut buffer = vec![0; bytes.len() + 17];
        for shift in [0, 1] {
            let start = buffer.as_ptr().align_offset(16) + shift;
            let copy = &mut buffer[start..start + bytes.len()];
            copy.copy_from_slice(&bytes);
            let subgraph = Model::parse(copy).unwrap().subgraph(0).unwrap();
            assert!(subgraph.node(0).is_some() && subgraph.node(1).is_none());
            assert_eq!(subgraph.tensor_desc(1).is_some(), shift == 0);
        }
    }
}
