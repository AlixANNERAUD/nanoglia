//! The matcher of the scaled dot-product attention that litert-torch exports as the composite
//! `odml.scaled_dot_product_attention`, for the fused kernel `rust/attention_f32`.
//!
//! The decomposition has four inputs (query, key, value, mask) and one output. litert-torch
//! 0.10.0 writes these operators (19 for one query position, 21 for several):
//!
//! 1. `TRANSPOSE` `[0, 2, 1, 3]` of the key and of the value, to `[batch, key_heads, key_length,
//!    head_size]`.
//! 2. For each of them, `RESHAPE` to `[batch, key_heads, 1, key_length, head_size]` and
//!    `BROADCAST_TO` `[batch, key_heads, groups, key_length, head_size]`: each key head repeats
//!    for its `groups = query_heads / key_heads` query heads.
//! 3. `RESHAPE` of the repeated key to `[batch, query_heads, key_length, head_size]`.
//! 4. `MUL` of the query (as it is in the input) by a scalar constant, then, for several query
//!    positions only, `TRANSPOSE` `[0, 2, 1, 3]` to `[batch, query_heads, query_length,
//!    head_size]`. `MUL` of the key from step 3 by a scalar constant, then `TRANSPOSE` `[0, 1, 3,
//!    2]`.
//! 5. `RESHAPE` of the query, of the transposed key and, later, of the repeated value to three
//!    dimensions, `BATCH_MATMUL` of the query and the key, `ADD` of the mask, `SOFTMAX`,
//!    `RESHAPE` to three dimensions, `BATCH_MATMUL` with the value.
//! 6. `RESHAPE` to the output shape; for several query positions, `RESHAPE` to `[batch,
//!    query_heads, query_length, head_size]` and `TRANSPOSE` `[0, 2, 1, 3]`.
//!
//! The matcher follows the data, not the operator indices: it gives each tensor a role (the
//! query, the transposed key...), and accepts an operator only if it makes the next role of the
//! sequence above from the role of its input. The operators that do not depend on each other can
//! come in any order. Every tensor that an operator makes must have the type and the shape of
//! its role, and every activation is read once. The decomposition is accepted only if its output
//! has the last role: then every step ran once, and no operator is left over.
//!
//! The matcher refuses what the fused kernel does not compute the same way: a step in another
//! place (for example the `MUL` of the key after its `TRANSPOSE`), a missing `MUL`, a fused
//! activation, an operand order other than the one of the export (the kernel copies it, for the
//! bits of NaN results), or a mask that the kernel would read in another way than `ADD` does.

use super::decomposition::{Decomposition, Node};
use nanoglia_core::le::{self, LeSlice};
use nanoglia_core::{Activation, AttentionOptions, BuiltinOp, DataType, Dims, FusedComposite};
use nanoglia_core::{OpCode, OpOptions, TensorDesc};
use nanoglia_tflite::SubGraph;

/// The most tensors of a decomposition that the matcher reads. The decompositions of
/// litert-torch have about 35.
const MAX_TENSORS: usize = 64;

/// The permutation that swaps the sequence and the head axes.
const HEADS_FIRST: [i32; 4] = [0, 2, 1, 3];
/// The permutation that swaps the last two axes.
const SWAP_LAST: [i32; 4] = [0, 1, 3, 2];

/// The options of `MUL` and `ADD` in the template: no fused activation.
const PLAIN: OpOptions<'static> = OpOptions::Elementwise {
    activation: Activation::None,
};
/// The options of `BATCH_MATMUL` in the template: no adjoint.
const PRODUCT: OpOptions<'static> = OpOptions::BatchMatMul {
    adj_x: false,
    adj_y: false,
    asymmetric_quantize_inputs: false,
};

/// [`attention`] as a matcher of [`super::MATCHERS`].
pub(super) fn recognize(callee: &SubGraph<'_>) -> Option<FusedComposite> {
    attention(callee).map(FusedComposite::ScaledDotProductAttention)
}

/// What a tensor of the decomposition holds, in the order of the steps above. The comments give
/// the shape, with `B` the batches, `T` the query length, `H` the query heads, `S` the key
/// length, `K` the key heads, `G` the groups `H / K` and `D` the head size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// A constant, or a tensor that no operator has made yet.
    None,
    /// `[B, T, H, D]`, the input.
    Query,
    /// `[B, T, H, D]`.
    QueryScaled,
    /// `[B, H, T, D]`.
    QueryHeads,
    /// `[B * H, T, D]`.
    QueryBatch,
    /// `[B, S, K, D]`, the input.
    Key,
    /// `[B, K, S, D]`.
    KeyHeads,
    /// `[B, K, 1, S, D]`.
    KeyGrouped,
    /// `[B, K, G, S, D]`.
    KeyRepeated,
    /// `[B, H, S, D]`.
    KeyWide,
    /// `[B, H, S, D]`.
    KeyScaled,
    /// `[B, H, D, S]`.
    KeyTransposed,
    /// `[B * H, D, S]`.
    KeyBatch,
    /// `[B, S, K, D]`, the input.
    Value,
    /// `[B, K, S, D]`.
    ValueHeads,
    /// `[B, K, 1, S, D]`.
    ValueGrouped,
    /// `[B, K, G, S, D]`.
    ValueRepeated,
    /// `[B * H, S, D]`.
    ValueBatch,
    /// The input.
    Mask,
    /// `[B * H, T, S]`.
    Scores,
    /// The shape of `Scores` plus `Mask` ([`Shapes::new`]).
    Masked,
    /// The shape of `Masked`.
    Probabilities,
    /// `[B * H, T, S]`.
    ProbabilitiesBatch,
    /// `[B * H, T, D]`.
    Context,
    /// `[B, H, T, D]`.
    ContextHeads,
    /// `[B, T, H, D]`, the output.
    Output,
}

/// The sizes of the attention, from the inputs of the decomposition.
struct Shapes {
    batches: i32,
    query_length: i32,
    heads: i32,
    key_length: i32,
    key_heads: i32,
    head_size: i32,
    /// The shape of `Role::Masked`.
    masked: Dims,
}

impl Shapes {
    /// The sizes, `None` unless the inputs and the output have the shapes that the fused kernel
    /// accepts.
    fn new(query: &Dims, key: &Dims, value: &Dims, mask: &Dims, output: &Dims) -> Option<Self> {
        let [batches, query_length, heads, head_size] = positive4(query)?;
        let [key_batches, key_length, key_heads, key_head_size] = positive4(key)?;
        if key_batches != batches
            || key_head_size != head_size
            || heads % key_heads != 0
            || value != key
            || output != query
        {
            return None;
        }
        let batch_heads = batches.checked_mul(heads)?;
        // Broadcasting aligns the last axes: a mask of rank below 4 is read as if it had ones
        // in front of its axes. Both `ADD` and the fused kernel read it so.
        let rank = mask.rank();
        if rank == 0 || rank > 4 {
            return None;
        }
        let mut padded = [1; 4];
        for (dim, &given) in padded[4 - rank..].iter_mut().zip(mask.as_slice()) {
            *dim = given;
        }
        // `ADD` adds the mask to the scores `[B * H, T, S]`, which are `[1, B * H, T, S]` in rank
        // 4. Each axis of the mask must be 1 (the mask repeats along it) or the axis of the
        // scores: otherwise the result has more elements than the scores, and the
        // decomposition is not the attention. The first axis of the mask is thus 1.
        let scores = [1, batch_heads, query_length, key_length];
        let mut masked = [0; 4];
        for ((out, &m), &s) in masked.iter_mut().zip(&padded).zip(&scores) {
            if m != s && m != 1 {
                return None;
            }
            *out = s;
        }
        // The fused kernel reads the mask as `[B, H, T, S]`, `ADD` as `[1, B * H, T, S]`. With
        // one batch the two are the same. With several batches, a second axis of `B * H` would
        // give mask `b * H + h` to batch `b` and head `h` in `ADD`, but mask `h` in the kernel:
        // only a second axis of 1 is read in the same way.
        if batches > 1 && padded[1] != 1 {
            return None;
        }
        // The result of `ADD` has the rank of its larger operand. The scores have rank 3, so
        // a mask of rank 1 or 2 gives a result of rank 3, and a mask of rank 4 one of rank 4.
        let masked = Dims::new(&masked[4 - rank.max(3)..])?;
        // Loading refuses a tensor of more than `u32::MAX` bytes (`set_size`), and the kernels of
        // the decomposition a tensor of more than `i32::MAX` elements: the fused kernel must not
        // accept what inlining refuses. The tensors that the steps make have three sizes:
        // `B * T * H * D` (the query and the context roles), `B * H * T * S` (the scores, the
        // masked scores and the probabilities; the mask repeats to that size) and `B * H * S *
        // D` (the repeated, wide and batch roles of the key and of the value; the heads and the
        // grouped roles have `K <= H` heads).
        let size = |dims: [i32; 3]| {
            let elements = dims.iter().try_fold(1u64, |product, &dim| {
                product.checked_mul(u64::try_from(dim).ok()?)
            })?;
            let bytes = elements.checked_mul(core::mem::size_of::<f32>() as u64)?;
            (elements <= i32::MAX as u64 && bytes <= u64::from(u32::MAX)).then_some(())
        };
        size([batch_heads, query_length, head_size])?;
        size([batch_heads, query_length, key_length])?;
        size([batch_heads, key_length, head_size])?;
        Some(Self {
            batches,
            query_length,
            heads,
            key_length,
            key_heads,
            head_size,
            masked,
        })
    }

    /// The shape of a tensor of role `role` that an operator makes (see [`Role`]).
    fn dims(&self, role: Role) -> Option<Dims> {
        let (b, t, h, s) = (self.batches, self.query_length, self.heads, self.key_length);
        let (k, d) = (self.key_heads, self.head_size);
        // `new` checks that `B * H` fits.
        let (bh, g) = (b * h, h / k);
        match role {
            Role::QueryScaled | Role::Output => Dims::new(&[b, t, h, d]),
            Role::QueryHeads | Role::ContextHeads => Dims::new(&[b, h, t, d]),
            Role::QueryBatch | Role::Context => Dims::new(&[bh, t, d]),
            Role::KeyHeads | Role::ValueHeads => Dims::new(&[b, k, s, d]),
            Role::KeyGrouped | Role::ValueGrouped => Dims::new(&[b, k, 1, s, d]),
            Role::KeyRepeated | Role::ValueRepeated => Dims::new(&[b, k, g, s, d]),
            Role::KeyWide | Role::KeyScaled => Dims::new(&[b, h, s, d]),
            Role::KeyTransposed => Dims::new(&[b, h, d, s]),
            Role::KeyBatch => Dims::new(&[bh, d, s]),
            Role::ValueBatch => Dims::new(&[bh, s, d]),
            Role::Scores | Role::ProbabilitiesBatch => Dims::new(&[bh, t, s]),
            Role::Masked | Role::Probabilities => Some(self.masked),
            Role::None | Role::Query | Role::Key | Role::Value | Role::Mask => None,
        }
    }

    /// Whether `[B, T, H, D]` and `[B * H, T, D]` hold the elements in the same order.
    fn heads_follow_batch(&self) -> bool {
        self.query_length == 1 || self.heads == 1
    }
}

/// The four dimensions of `dims`, `None` unless it has rank 4 and no dimension below 1.
fn positive4(dims: &Dims) -> Option<[i32; 4]> {
    let dims = <[i32; 4]>::try_from(dims.as_slice()).ok()?;
    dims.iter().all(|&dim| dim > 0).then_some(dims)
}

/// Whether `desc` is a `f32` tensor without quantization.
fn plain_f32(desc: &TensorDesc<'_>) -> bool {
    desc.dtype == DataType::F32 && !desc.quant.is_quantized()
}

/// What the matcher knows of the decomposition while it reads the operators.
struct Matcher<'d, D> {
    decomposition: &'d D,
    shapes: Shapes,
    /// The role of each tensor.
    roles: [Role; MAX_TENSORS],
    /// Bit `t` is set when an operator has read activation `t`.
    read: u64,
    query_scale: Option<f32>,
    key_scale: Option<f32>,
    softmax_beta: Option<f32>,
}

/// The options of the fused attention kernel if `decomposition` computes the attention, `None`
/// otherwise.
pub(super) fn attention<'m>(decomposition: &impl Decomposition<'m>) -> Option<AttentionOptions> {
    let ([query, key, value, mask], [output]) = decomposition.parameters::<4, 1>()?;
    let count = decomposition.tensor_total();
    if count > MAX_TENSORS {
        return None;
    }
    // Inlining reads every tensor: one that it cannot read makes it fail.
    for t in 0..count {
        decomposition.tensor_desc(t)?;
    }
    let parameter = |raw: i32| -> Option<(usize, Dims)> {
        let t = usize::try_from(raw).ok()?;
        let (desc, variable) = decomposition.tensor_desc(t)?;
        (plain_f32(&desc) && !desc.is_constant() && !variable).then_some((t, desc.dims))
    };
    let (q, q_dims) = parameter(query)?;
    let (k, k_dims) = parameter(key)?;
    let (v, v_dims) = parameter(value)?;
    let (m, m_dims) = parameter(mask)?;
    let (o, o_dims) = parameter(output)?;
    let mut matcher = Matcher {
        decomposition,
        shapes: Shapes::new(&q_dims, &k_dims, &v_dims, &m_dims, &o_dims)?,
        roles: [Role::None; MAX_TENSORS],
        read: 0,
        query_scale: None,
        key_scale: None,
        softmax_beta: None,
    };
    let roles = [Role::Query, Role::Key, Role::Value, Role::Mask];
    for (t, role) in [q, k, v, m].into_iter().zip(roles) {
        if matcher.roles[t] != Role::None {
            return None;
        }
        matcher.roles[t] = role;
    }
    for op in 0..decomposition.node_count() {
        matcher.step(&decomposition.node(op)?)?;
    }
    if matcher.roles[o] != Role::Output {
        return None;
    }
    let (query_scale, key_scale) = (matcher.query_scale?, matcher.key_scale?);
    Some(AttentionOptions::new(
        query_scale,
        key_scale,
        matcher.softmax_beta?,
    ))
}

impl<'m, D: Decomposition<'m>> Matcher<'_, D> {
    /// Reads one operator: gives its output the next role, or returns `None`.
    fn step(&mut self, node: &Node<'m>) -> Option<()> {
        let OpCode::Builtin(code) = node.code else {
            return None;
        };
        let role = match code {
            BuiltinOp::TRANSPOSE => self.transpose(node)?,
            BuiltinOp::RESHAPE => self.reshape(node)?,
            BuiltinOp::BROADCAST_TO => self.broadcast(node)?,
            BuiltinOp::MUL => self.scale(node)?,
            BuiltinOp::BATCH_MATMUL => self.product(node)?,
            BuiltinOp::ADD => self.mask(node)?,
            BuiltinOp::SOFTMAX => self.softmax(node)?,
            _ => return None,
        };
        // The output is a new activation with the shape of its role.
        let out = usize::try_from(node.output).ok()?;
        let (desc, variable) = self.decomposition.tensor_desc(out)?;
        let fresh = *self.roles.get(out)? == Role::None && !desc.is_constant() && !variable;
        if !fresh || !plain_f32(&desc) || Some(desc.dims) != self.shapes.dims(role) {
            return None;
        }
        self.roles[out] = role;
        Some(())
    }

    /// The role of activation `raw`, which the operator reads: `None` if it is not an activation
    /// with a role, or if an operator has read it already.
    fn take(&mut self, raw: Option<i32>) -> Option<Role> {
        let t = usize::try_from(raw?).ok()?;
        let role = *self.roles.get(t)?;
        let bit = 1u64 << t;
        if role == Role::None || self.read & bit != 0 {
            return None;
        }
        self.read |= bit;
        Some(role)
    }

    /// Constant `raw`, `None` if it is not a constant. A constant marked variable is `None`
    /// too: loading refuses an operator that reads a variable tensor.
    fn constant(&self, raw: Option<i32>) -> Option<TensorDesc<'m>> {
        let t = usize::try_from(raw?).ok()?;
        let (desc, variable) = self.decomposition.tensor_desc(t)?;
        (desc.is_constant() && !variable).then_some(desc)
    }

    /// The `i32` values of constant `raw`, `None` unless it is an `i32` vector of `len` values,
    /// as the kernel of `TRANSPOSE` requires of its permutation.
    fn ints(&self, raw: Option<i32>, len: usize) -> Option<LeSlice<'m, i32>> {
        let desc = self.constant(raw)?;
        let values = LeSlice::<i32>::new(desc.data?);
        let vector = desc.dims.as_slice() == [i32::try_from(len).ok()?];
        (desc.dtype == DataType::I32 && vector && values.len() == len).then_some(values)
    }

    fn transpose(&mut self, node: &Node<'m>) -> Option<Role> {
        if node.input_count != 2 {
            return None;
        }
        let perm = self.ints(node.input(1), 4)?;
        let perm = [perm.get(0)?, perm.get(1)?, perm.get(2)?, perm.get(3)?];
        match (self.take(node.input(0))?, perm) {
            (Role::Key, HEADS_FIRST) => Some(Role::KeyHeads),
            (Role::Value, HEADS_FIRST) => Some(Role::ValueHeads),
            (Role::QueryScaled, HEADS_FIRST) => Some(Role::QueryHeads),
            (Role::ContextHeads, HEADS_FIRST) => Some(Role::Output),
            (Role::KeyScaled, SWAP_LAST) => Some(Role::KeyTransposed),
            _ => None,
        }
    }

    fn reshape(&mut self, node: &Node<'m>) -> Option<Role> {
        // The kernel of `RESHAPE` takes the shape of its output and ignores the shape input.
        if !matches!(node.input(1), None | Some(-1)) {
            self.constant(node.input(1))?;
        }
        let out = usize::try_from(node.output).ok()?;
        let (desc, _) = self.decomposition.tensor_desc(out)?;
        let to_output = Some(desc.dims) == self.shapes.dims(Role::Output);
        // The context `[B * H, T, D]` is reshaped either to the output `[B, T, H, D]` (one query
        // position or one head, where the two orders are the same) or to `[B, H, T, D]` before
        // the last `TRANSPOSE`. The shape of the result chooses between the two, so the first
        // arm comes before the second. When `T == H`, the two shapes are equal: the first arm
        // then also requires `T == 1` or `H == 1`, and the other case goes to the `TRANSPOSE`.
        match self.take(node.input(0))? {
            Role::KeyHeads => Some(Role::KeyGrouped),
            Role::ValueHeads => Some(Role::ValueGrouped),
            Role::KeyRepeated => Some(Role::KeyWide),
            Role::ValueRepeated => Some(Role::ValueBatch),
            Role::QueryHeads => Some(Role::QueryBatch),
            Role::QueryScaled if self.shapes.heads_follow_batch() => Some(Role::QueryBatch),
            Role::KeyTransposed => Some(Role::KeyBatch),
            Role::Probabilities => Some(Role::ProbabilitiesBatch),
            Role::Context if to_output && self.shapes.heads_follow_batch() => Some(Role::Output),
            Role::Context => Some(Role::ContextHeads),
            _ => None,
        }
    }

    fn broadcast(&mut self, node: &Node<'m>) -> Option<Role> {
        if node.input_count != 2 {
            return None;
        }
        // The shape constant is a vector of the dimensions of the output, as the kernel of
        // `BROADCAST_TO` requires. `step` checks the output.
        let shape = self.constant(node.input(1))?;
        let data = shape.data?;
        let expected = self.shapes.dims(Role::KeyRepeated)?;
        let dims = expected.as_slice().iter().map(|&d| i64::from(d));
        if shape.dims.as_slice() != [i32::try_from(dims.len()).ok()?] {
            return None;
        }
        let same = match shape.dtype {
            DataType::I32 => LeSlice::<i32>::new(data).iter().map(i64::from).eq(dims),
            DataType::I64 => LeSlice::<i64>::new(data).iter().eq(dims),
            _ => false,
        };
        if !same {
            return None;
        }
        match self.take(node.input(0))? {
            Role::KeyGrouped => Some(Role::KeyRepeated),
            Role::ValueGrouped => Some(Role::ValueRepeated),
            _ => None,
        }
    }

    /// `MUL` of the query or of the key by a scalar constant: the tensor first, the constant
    /// second, and no fused activation.
    fn scale(&mut self, node: &Node<'m>) -> Option<Role> {
        if node.input_count != 2 || node.options != PLAIN {
            return None;
        }
        let constant = self.constant(node.input(1))?;
        let rank_fits = constant.dims.rank() <= 4;
        if !plain_f32(&constant) || constant.dims.num_elements() != Some(1) || !rank_fits {
            return None;
        }
        let scale = le::read::<f32>(constant.data?, 0)?;
        // `take` reads each activation once, so each of the two arms runs at most once.
        match self.take(node.input(0))? {
            Role::Query => {
                self.query_scale = Some(scale);
                Some(Role::QueryScaled)
            }
            Role::KeyWide => {
                self.key_scale = Some(scale);
                Some(Role::KeyScaled)
            }
            _ => None,
        }
    }

    /// `BATCH_MATMUL` of the query and the key, or of the probabilities and the value, without
    /// adjoint.
    fn product(&mut self, node: &Node<'m>) -> Option<Role> {
        if node.input_count != 2 || node.options != PRODUCT {
            return None;
        }
        match (self.take(node.input(0))?, self.take(node.input(1))?) {
            (Role::QueryBatch, Role::KeyBatch) => Some(Role::Scores),
            (Role::ProbabilitiesBatch, Role::ValueBatch) => Some(Role::Context),
            _ => None,
        }
    }

    /// `ADD` of the scores and the mask, in this order, without fused activation.
    fn mask(&mut self, node: &Node<'m>) -> Option<Role> {
        if node.input_count != 2 || node.options != PLAIN {
            return None;
        }
        match (self.take(node.input(0))?, self.take(node.input(1))?) {
            (Role::Scores, Role::Mask) => Some(Role::Masked),
            _ => None,
        }
    }

    fn softmax(&mut self, node: &Node<'m>) -> Option<Role> {
        let OpOptions::Softmax { beta } = node.options else {
            return None;
        };
        if node.input_count != 1 || self.take(node.input(0))? != Role::Masked {
            return None;
        }
        self.softmax_beta = Some(beta);
        Some(Role::Probabilities)
    }
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
