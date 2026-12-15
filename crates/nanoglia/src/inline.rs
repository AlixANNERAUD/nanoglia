//! The inlined graph: the operators of the entry subgraph, in which each `STABLEHLO_COMPOSITE`
//! operator is replaced by the operators of its decomposition subgraph, recursively.
//!
//! LiteRT's reference kernel of `STABLEHLO_COMPOSITE` runs the decomposition subgraph: the
//! inputs of the subgraph receive the inputs of the operator, in order, and the outputs of the
//! subgraph give the outputs of the operator. Inlining runs the same operators in the same
//! order, with the kernels that already exist. It never reads the name of the composite.
//!
//! Before it inlines a composite operator, the walk tries to *fuse* it: if its decomposition is
//! one of the [`FusedComposite`] operations ([`composite::recognize`]), and a backend of the
//! registry selects and plans a kernel for the operator with [`OpOptions::FusedComposite`], the
//! operator stays one operator of the inlined graph and its decomposition is skipped. The
//! decision depends on the registry, the target and
//! [`LoadOptions::forbid_fusion`](crate::LoadOptions::forbid_fusion): every walk of one load
//! gets the same ones, so all of them make the same decisions.
//!
//! Each composite operator that is inlined gives an *instance* of its decomposition subgraph.
//! The tensors of the inlined graph have one numbering, the *tensor ids*: the tensors of the
//! entry subgraph keep their indices, then each instance takes the next range of ids, one id per
//! tensor of its subgraph, in the order in which the walk enters the instances. The inputs and
//! outputs of a decomposition subgraph are not tensors of their own: they stand for the tensors
//! of the composite operator, so their ids in the range of the instance stay unused. The
//! operators of the inlined graph have one index each, in execution order.

use crate::composite;
use crate::graph::{self, Opened, malformed, tensor_index, tensor_with_id};
use crate::{Registry, Target};
use nanoglia_core::le::LeSlice;
use nanoglia_core::{
    BuiltinOp, CompositeOptions, Detail, Error, FusedComposite, MAX_OP_INPUTS, MAX_OP_OUTPUTS,
    OpCode, OpOptions, Result, TensorDesc,
};
use nanoglia_tflite::{Model, OperatorHeader, SubGraph};

/// The deepest nesting of composite operators that loading inlines: a composite operator of the
/// entry subgraph is at depth 1, a composite operator of its decomposition at depth 2.
pub(crate) const MAX_COMPOSITE_DEPTH: usize = 4;

/// The most that inlining adds to a graph, in units: each instance counts 1, plus the number of
/// operators and the number of tensors of its subgraph. It bounds the work and the memory of
/// loading a model whose decompositions call each other many times.
pub(crate) const MAX_INLINED: usize = 65_535;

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
    fn frame(&self) -> Result<Frame> {
        self.frames.get(self.depth).copied().ok_or_else(unsupported)
    }

    fn subgraph_at(&self, level: usize) -> Result<SubGraph<'m>> {
        let frame = self.frames.get(level).ok_or_else(unsupported)?;
        self.model.subgraph(frame.subgraph as usize)
    }

    /// The subgraph of the operator.
    pub(crate) fn subgraph(&self) -> Result<SubGraph<'m>> {
        self.subgraph_at(self.depth)
    }

    /// Index of the subgraph of the operator in the model.
    pub(crate) fn subgraph_index(&self) -> Result<usize> {
        Ok(self.frame()?.subgraph as usize)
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
            let call_op = self.frames.get(level).ok_or_else(unsupported)?.call as usize;
            let call = caller.operator_header(call_op)?;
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
        self.tensor_inner(raw, false)
    }

    /// As [`Self::tensor`], refusing variable tensors with [`Detail::UnsupportedStructure`].
    pub(crate) fn input_tensor(&self, raw: i32) -> Result<Option<TensorDesc<'m>>> {
        self.tensor_inner(raw, true)
    }

    fn tensor_inner(&self, raw: i32, reject_variable: bool) -> Result<Option<TensorDesc<'m>>> {
        let Some((level, t)) = self.owner(raw)? else {
            return Ok(None);
        };
        let base = self.frames.get(level).ok_or_else(unsupported)?.base;
        let subgraph = self.subgraph_at(level)?;
        if reject_variable && subgraph.tensor_is_variable(t)? {
            return Err(unsupported());
        }
        let id = base + t as u32;
        tensor_with_id(&subgraph, t, id).map(Some)
    }

    /// The options of the innermost composite operator the operator was inlined from, `None`
    /// for an operator of the entry subgraph.
    pub(crate) fn composite(&self) -> Option<CompositeOptions<'m>> {
        if self.depth == 0 {
            return None;
        }
        let caller = self.subgraph_at(self.depth - 1).ok()?;
        match caller
            .operator(self.frame().ok()?.call as usize)
            .ok()?
            .options
        {
            OpOptions::Composite(options) => Some(options),
            _ => None,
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
    ///
    /// `fused` is set for a composite operator that runs as one fused operation: its
    /// description has the options [`OpOptions::FusedComposite`] with this kind (see
    /// [`graph::choose`]), and its decomposition is skipped.
    Operator {
        index: usize,
        scope: &'s Scope<'m>,
        op: usize,
        segment: bool,
        fused: Option<FusedComposite>,
    },
    /// Composite operator `op` of the subgraph of `scope` cannot be inlined, for the reason
    /// `error`. It takes index `index` in the inlined graph, and its decomposition is skipped.
    Refused {
        index: usize,
        scope: &'s Scope<'m>,
        op: usize,
        error: Error,
    },
}

/// The size of the inlined graph.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Counts {
    /// Operators, refused and fused composite operators included.
    pub operators: usize,
    /// Tensor ids.
    pub tensors: usize,
    /// Instances, the entry subgraph included.
    pub instances: usize,
    /// Runs of consecutive operators of one instance ([`Visit::Operator::segment`]).
    pub segments: usize,
}

/// Walks the inlined graph of the entry subgraph of `opened`, in execution order, and calls
/// `visit` for each instance and each operator. An error of `visit` stops the walk and is
/// returned. The composite operators are fused with the kernels of `registry` for `target`,
/// unless the options of `opened` forbid it.
///
/// The work is proportional to the size of the inlined graph, at most the operators of the
/// entry subgraph plus [`MAX_INLINED`] units. A fused composite operator counts the units of
/// the instance it replaces: the same composite operators fit the budget with and without
/// fusion. The matchers refuse a decomposition whose inlined tensors loading would refuse for
/// their size, so fusion loads no model that inlining refuses, except for the size of the whole
/// arena and for the features of the operators of a decomposition.
pub(crate) fn walk<'m>(
    opened: &Opened<'m>,
    registry: &Registry<'_>,
    target: Target,
    mut visit: impl FnMut(Visit<'_, 'm>) -> Result<()>,
) -> Result<Counts> {
    walk_dyn(opened, registry, target, &mut visit)
}

fn walk_dyn<'m>(
    opened: &Opened<'m>,
    registry: &Registry<'_>,
    target: Target,
    visit: &mut dyn FnMut(Visit<'_, 'm>) -> Result<()>,
) -> Result<Counts> {
    let (model, entry) = (opened.model, opened.entry);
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
    let mut inlined = 0usize;
    // The instance and the operator index of the previous operator.
    let mut previous: Option<(u32, usize)> = None;
    visit(Visit::Instance {
        subgraph: entry,
        base: 0,
    })?;
    let mut subgraph = entry_subgraph;
    loop {
        let level = scope.depth;
        let op = match next.get(level) {
            Some(&op) => op,
            None => return Err(unsupported()),
        };
        if op >= subgraph.operator_count() {
            if level == 0 {
                break;
            }
            scope.depth -= 1;
            subgraph = scope.subgraph()?;
            continue;
        }
        *next.get_mut(level).ok_or_else(unsupported)? += 1;
        let index = counts.operators;
        counts.operators = index.checked_add(1).ok_or_else(unsupported)?;
        let instance = scope.frame()?.instance;
        let segment = previous != Some((instance, op.wrapping_sub(1)));
        previous = Some((instance, op));

        let header = subgraph.operator_header(op)?;
        if header.code != OpCode::Builtin(BuiltinOp::STABLEHLO_COMPOSITE) {
            counts.segments += usize::from(segment);
            visit(Visit::Operator {
                index,
                scope: &scope,
                op,
                segment,
                fused: None,
            })?;
            continue;
        }
        let entered = enter(&scope, &subgraph, op, &header, inlined, counts.tensors);
        // A composite operator that inlining accepts may run as one fused operator instead. It
        // is then an operator of its subgraph, and its decomposition is not entered.
        let fused = match &entered {
            Ok((_, callee, _)) if !opened.forbid_fusion => {
                composite::recognize(callee).filter(|&kind| {
                    graph::choose(registry, target, &scope, op, index, Some(kind), None).is_ok()
                })
            }
            _ => None,
        };
        if let (Some(_), Ok((_, _, charge))) = (fused, &entered) {
            // The fused operator takes the part of the budget that its instance would take, so
            // that fusion loads no model that inlining refuses for its budget. `recognize`
            // accepts no decomposition that holds a composite operator: inlining would take
            // nothing more.
            inlined += charge;
            counts.segments += usize::from(segment);
            visit(Visit::Operator {
                index,
                scope: &scope,
                op,
                segment,
                fused,
            })?;
            continue;
        }
        match entered {
            Ok((frame, callee, charge)) => {
                // The composite operator does not run: its index goes to the first operator of
                // the decomposition, and the operator after it starts a new segment.
                counts.operators = index;
                previous = None;
                inlined += charge;
                let frame = Frame {
                    instance: u32::try_from(counts.instances).map_err(|_| unsupported())?,
                    ..frame
                };
                counts.instances += 1;
                counts.tensors += callee.tensor_count();
                visit(Visit::Instance {
                    subgraph: frame.subgraph as usize,
                    base: frame.base,
                })?;
                scope.depth += 1;
                let slots = (scope.frames.get_mut(scope.depth), next.get_mut(scope.depth));
                let (Some(frame_slot), Some(next_slot)) = slots else {
                    return Err(unsupported());
                };
                *frame_slot = frame;
                *next_slot = 0;
                subgraph = callee;
            }
            Err(error) => visit(Visit::Refused {
                index,
                scope: &scope,
                op,
                error,
            })?,
        }
    }
    Ok(counts)
}

/// Checks that composite operator `op` of `subgraph`, the innermost subgraph of `scope`, can be
/// inlined, and returns the frame of its instance (without its instance index), its
/// decomposition subgraph and the units it adds to the [`MAX_INLINED`] budget.
///
/// `inlined` is what the instances before it used of the budget, `tensors` the number of tensor
/// ids before it.
// Not inlined: a firmware is smaller when this function stays out of `walk_dyn` (measured for
// `thumbv7em-none-eabihf` with `opt-level = "s"`).
#[inline(never)]
fn enter<'m>(
    scope: &Scope<'m>,
    subgraph: &SubGraph<'m>,
    op: usize,
    header: &OperatorHeader<'m>,
    inlined: usize,
    tensors: usize,
) -> Result<(Frame, SubGraph<'m>, usize)> {
    let OpOptions::Composite(options) = subgraph.operator(op)?.options else {
        return Err(malformed());
    };
    let target = options.decomposition_subgraph;
    // A decomposition that calls itself, directly or through other decompositions, never ends.
    // The cycle is checked before the depth: a cycle longer than the depth limit is a malformed
    // model too.
    if scope
        .frames
        .iter()
        .take(scope.depth + 1)
        .any(|frame| frame.subgraph as usize == target)
    {
        return Err(malformed());
    }
    if scope.depth >= MAX_COMPOSITE_DEPTH {
        return Err(unsupported());
    }
    let callee = scope.model.subgraph(target)?;
    if header.inputs.len() > MAX_OP_INPUTS || header.outputs.len() > MAX_OP_OUTPUTS {
        return Err(unsupported());
    }
    if callee.inputs().len() != header.inputs.len()
        || callee.outputs().len() != header.outputs.len()
    {
        return Err(malformed());
    }
    let charge = callee
        .operator_count()
        .checked_add(callee.tensor_count())
        .and_then(|units| units.checked_add(1))
        .filter(|&charge| charge <= MAX_INLINED - inlined)
        .ok_or_else(unsupported)?;
    let base = u32::try_from(tensors).map_err(|_| unsupported())?;
    // Tensor ids are `i32` in the operator tables, as in the model.
    if tensors
        .checked_add(callee.tensor_count())
        .is_none_or(|end| end > i32::MAX as usize)
    {
        return Err(unsupported());
    }
    // Each parameter of the decomposition is a distinct activation tensor that matches the
    // tensor it stands for. LiteRT copies the bytes, type and shape of each tensor of the
    // composite operator to the parameter, and the parameter keeps its own quantization: a
    // parameter that is described in another way is refused.
    let parameters = [
        (callee.inputs(), header.inputs),
        (callee.outputs(), header.outputs),
    ];
    for (list, arguments) in parameters {
        for i in 0..list.len() {
            let parameter = list.get(i).ok_or_else(malformed)?;
            let argument = arguments.get(i).ok_or_else(malformed)?;
            let t = tensor_index(parameter, callee.tensor_count())?.ok_or_else(malformed)?;
            let uses = position_count(callee.inputs(), t) + position_count(callee.outputs(), t);
            let argument = scope.tensor(argument)?.ok_or_else(unsupported)?;
            // `t` is below the tensor count of the callee, and the check of `tensors + tensor
            // count` above keeps `base + t` below `i32::MAX`.
            let id = u32::try_from(t)
                .ok()
                .and_then(|t| base.checked_add(t))
                .ok_or_else(unsupported)?;
            let parameter = tensor_with_id(&callee, t, id)?;
            if uses != 1
                || parameter.is_constant()
                || callee.tensor_is_variable(t)?
                || !same_tensor(&parameter, &argument)
            {
                return Err(unsupported());
            }
        }
    }
    let frame = Frame {
        subgraph: u32::try_from(target).map_err(|_| unsupported())?,
        base,
        instance: 0,
        call: u32::try_from(op).map_err(|_| unsupported())?,
    };
    Ok((frame, callee, charge))
}

/// How many times tensor `t` is in `list`.
fn position_count(list: LeSlice<'_, i32>, t: usize) -> usize {
    list.iter()
        .filter(|&raw| usize::try_from(raw) == Ok(t))
        .count()
}

/// Whether two tensors have the same type, shape and quantization.
pub(crate) fn same_tensor(a: &TensorDesc<'_>, b: &TensorDesc<'_>) -> bool {
    a.dtype == b.dtype
        && a.dims == b.dims
        && a.quant.scale == b.quant.scale
        && a.quant.zero_point == b.quant.zero_point
        && a.quant.axis == b.quant.axis
}
#[cfg(test)]
#[path = "inline_tests.rs"]
mod tests;
