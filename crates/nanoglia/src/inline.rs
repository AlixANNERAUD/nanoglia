//! The *inlined graph*: the graph that loading builds from the entry subgraph, walked in
//! execution order, with one numbering of its operators and tensors across subgraphs.
//!
//! The inlined graph is made of *instances* of subgraphs: the entry subgraph, and the subgraphs
//! that its operators call. Today the entry subgraph is the only instance. The tensors of the
//! inlined graph have one numbering, the *tensor ids*: the tensors of the entry subgraph keep
//! their indices, then each instance takes the next range of ids, one id per tensor of its
//! subgraph, in the order in which the walk enters the instances. The inputs and outputs of a
//! called subgraph are not tensors of their own: they stand for the tensors of the operator
//! that calls it, so their ids in the range of the instance stay unused. The operators of the
//! inlined graph have one index each, in execution order.

use crate::graph::{malformed, tensor_index, tensor_with_id};
use nanoglia_core::le::LeSlice;
use nanoglia_core::{Detail, Error, Result, TensorDesc};
use nanoglia_tflite::{Model, SubGraph};

/// The deepest nesting of composite operators that loading inlines: a composite operator of the
/// entry subgraph is at depth 1, a composite operator of its decomposition at depth 2.
pub(crate) const MAX_COMPOSITE_DEPTH: usize = 4;

fn unsupported() -> Error {
    Error::unsupported(Detail::UnsupportedStructure)
}

/// A subgraph being walked: the entry subgraph, or an instance of a decomposition subgraph.
#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    /// Index of the subgraph in the model.
    subgraph: u32,
    /// Id of tensor 0 of the subgraph.
    base: u32,
    /// Index of the instance, `0` for the entry subgraph.
    instance: u32,
    /// Index of the composite operator in the subgraph of the frame below; `0` for the entry.
    call: u32,
}

/// Where an operator of the inlined graph comes from: its subgraph, and the chain of composite
/// operators that called it. It maps the tensor indices of the subgraph to tensor ids.
#[derive(Clone, Copy)]
pub(crate) struct Scope<'m> {
    model: Model<'m>,
    frames: [Frame; MAX_COMPOSITE_DEPTH + 1],
    /// Index of the innermost frame in `frames`.
    depth: usize,
}

impl<'m> Scope<'m> {
    fn frame(&self) -> Frame {
        self.frames[self.depth]
    }

    fn subgraph_at(&self, level: usize) -> Result<SubGraph<'m>> {
        self.model.subgraph(self.frames[level].subgraph as usize)
    }

    /// The subgraph of the operator.
    pub(crate) fn subgraph(&self) -> Result<SubGraph<'m>> {
        self.subgraph_at(self.depth)
    }

    /// Index of the subgraph of the operator in the model.
    pub(crate) fn subgraph_index(&self) -> usize {
        self.frame().subgraph as usize
    }

    /// The tensor that `raw`, a tensor index of the subgraph (`-1` for an omitted optional
    /// input), stands for: the level of the frame that holds it and its index there.
    fn owner(&self, raw: i32) -> Result<Option<(usize, usize)>> {
        let mut level = self.depth;
        let mut subgraph = self.subgraph_at(level)?;
        let Some(mut t) = tensor_index(raw, subgraph.tensor_count())? else {
            return Ok(None);
        };
        while level > 0 {
            // An input or output of a decomposition stands for the tensor of the composite
            // operator at the same position.
            let parameters = [subgraph.inputs(), subgraph.outputs()];
            let Some((list, i)) = parameters
                .iter()
                .enumerate()
                .find_map(|(list, parameters)| position(*parameters, t).map(|i| (list, i)))
            else {
                break;
            };
            let caller = self.subgraph_at(level - 1)?;
            let call = caller.operator_header(self.frames[level].call as usize)?;
            let arguments = if list == 0 { call.inputs } else { call.outputs };
            let raw = arguments.get(i).ok_or_else(malformed)?;
            t = tensor_index(raw, caller.tensor_count())?.ok_or_else(unsupported)?;
            level -= 1;
            subgraph = caller;
        }
        Ok(Some((level, t)))
    }

    /// The description of tensor `raw` of the subgraph, with [`TensorDesc::index`] set to its
    /// tensor id; `None` for `-1`. The input or output of a decomposition is described as the
    /// tensor of the composite operator that it stands for.
    pub(crate) fn tensor(&self, raw: i32) -> Result<Option<TensorDesc<'m>>> {
        let Some((level, t)) = self.owner(raw)? else {
            return Ok(None);
        };
        let id = self.frames[level].base + t as u32;
        tensor_with_id(&self.subgraph_at(level)?, t, id).map(Some)
    }

    /// Whether tensor `raw` of the subgraph is a variable.
    pub(crate) fn is_variable(&self, raw: i32) -> Result<bool> {
        match self.owner(raw)? {
            Some((level, t)) => self.subgraph_at(level)?.tensor_is_variable(t),
            None => Ok(false),
        }
    }
}

/// The position of tensor `t` in `list`.
fn position(list: LeSlice<'_, i32>, t: usize) -> Option<usize> {
    list.iter().position(|raw| usize::try_from(raw) == Ok(t))
}

/// What [`walk`] meets, in execution order.
pub(crate) enum Visit<'s, 'm> {
    /// An instance of a subgraph starts: its tensors take the ids from `base`. The entry
    /// subgraph is instance 0, visited first.
    Instance { subgraph: usize, base: u32 },
    /// Operator `op` of the subgraph of `scope`, at `index` in the inlined graph. `segment` is
    /// true when the operator does not follow the previous operator of the inlined graph in the
    /// same instance: it starts a new run of consecutive operators of one subgraph.
    Operator {
        index: usize,
        scope: &'s Scope<'m>,
        op: usize,
        segment: bool,
    },
}

/// The size of the inlined graph.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Counts {
    /// Operators.
    pub operators: usize,
    /// Tensor ids.
    pub tensors: usize,
    /// Instances, the entry subgraph included.
    pub instances: usize,
    /// Runs of consecutive operators of one instance ([`Visit::Operator::segment`]).
    pub segments: usize,
}

/// Walks the inlined graph of subgraph `entry` of `model`, in execution order, and calls `visit`
/// for each instance and each operator. An error of `visit` stops the walk and is returned.
pub(crate) fn walk<'m>(
    model: Model<'m>,
    entry: usize,
    mut visit: impl FnMut(Visit<'_, 'm>) -> Result<()>,
) -> Result<Counts> {
    let entry_subgraph = model.subgraph(entry)?;
    let mut scope = Scope {
        model,
        frames: [Frame::default(); MAX_COMPOSITE_DEPTH + 1],
        depth: 0,
    };
    scope.frames[0].subgraph = u32::try_from(entry).map_err(|_| unsupported())?;
    // The index of the next operator in the subgraph of each frame.
    let mut next = [0usize; MAX_COMPOSITE_DEPTH + 1];
    let mut counts = Counts {
        tensors: entry_subgraph.tensor_count(),
        instances: 1,
        ..Counts::default()
    };
    // The instance and the operator index of the previous operator.
    let mut previous: Option<(u32, usize)> = None;
    visit(Visit::Instance {
        subgraph: entry,
        base: 0,
    })?;
    let mut subgraph = entry_subgraph;
    loop {
        let level = scope.depth;
        let op = next[level];
        if op >= subgraph.operator_count() {
            if level == 0 {
                break;
            }
            scope.depth -= 1;
            subgraph = scope.subgraph()?;
            continue;
        }
        next[level] += 1;
        let index = counts.operators;
        counts.operators = index.checked_add(1).ok_or_else(unsupported)?;
        let instance = scope.frame().instance;
        let segment = previous != Some((instance, op.wrapping_sub(1)));
        previous = Some((instance, op));

        counts.segments += usize::from(segment);
        visit(Visit::Operator {
            index,
            scope: &scope,
            op,
            segment,
        })?;
    }
    Ok(counts)
}
#[cfg(test)]
#[path = "inline_tests.rs"]
mod tests;
