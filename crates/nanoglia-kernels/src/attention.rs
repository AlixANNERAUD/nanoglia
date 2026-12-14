//! Fused scaled dot-product attention on `f32`: the kernel of the composite
//! `odml.scaled_dot_product_attention` that litert-torch exports.
//!
//! The decomposition of the composite runs these operators: `TRANSPOSE` of the keys and values,
//! `RESHAPE` and `BROADCAST_TO` for grouped-query attention, `MUL` of the query and of the keys by
//! a constant, `TRANSPOSE` of the keys, `BATCH_MATMUL`, `ADD` of the mask, `SOFTMAX`,
//! `BATCH_MATMUL`. It materializes the repeated keys and values, the scaled keys and the
//! transposed keys, each as large as the keys of all the heads. This kernel does not: it
//! computes the output one row at a time, for each batch, query position and query head, with
//! `(head_size + key_length) * 4` bytes of scratch memory.
//!
//! The output is bit-exact with the decomposition: each row runs the same `f32` operations on the
//! same values in the same order, with the same operand order. The tests also compare the payloads
//! of NaN values on the targets that run them (the host and `wasm32-wasip1`). Rust does not
//! guarantee these payloads, and WebAssembly does not keep the payload of a product of two NaNs:
//! the test of the operand order with two NaNs runs on the host only. The order mirrors the
//! kernels of the decomposition:
//!
//! 1. The query is multiplied by `query_scale` and clamped to `[f32::MIN, f32::MAX]` (`MUL`,
//!    `elementwise.rs`: the tensor first, the constant second).
//! 2. For each key, each element is multiplied by `key_scale` and clamped in the same way. The
//!    score is the sum of the products `key * query` of the head, rounded as
//!    [`dot_by_eight`] does (`BATCH_MATMUL`, `batch_matmul.rs`). The sum plus the mask is clamped
//!    (`ADD`: the score first, the mask second). The clamp turns `-inf` into `f32::MIN`, so a row
//!    whose keys are all masked with `-inf` gives a uniform softmax and not NaN.
//! 3. The softmax runs on the row as `softmax.rs` does: the maximum starts at `f32::MIN`, then
//!    `expf((score - max) * beta)`, then a division by the sum.
//! 4. The output is the sum of the products `value * probability`, key by key, rounded for the
//!    first `key_length - key_length % 8` keys and fused (`mul_add`) for the others (the second
//!    `BATCH_MATMUL`).
//!
//! The test of this kernel runs the decomposition with the kernels of the other modules and
//! compares the bytes.
//!
//! The kernel scales each key for each query position and query head. The decomposition scales
//! each key once for each query head. For decoding (one query position) the work is the same;
//! for a query of length N the kernel scales N times as many values.
//!
//! The kernel claims an operator only with [`OpOptions::FusedComposite`] and the attention
//! variant, which the loader of `nanoglia` passes after it verifies the decomposition
//! (`crates/nanoglia/src/composite/attention.rs`). Inputs:
//! `[query, key, value, mask]`. The query and the output are `[batch, query_length, query_heads,
//! head_size]`, the key and the value `[batch, key_length, key_heads, head_size]` with
//! `query_heads` a multiple of `key_heads`, and the mask has rank 1 to 4 and broadcasts to
//! `[batch, query_heads, query_length, key_length]`. All are `f32`, not quantized, with no zero
//! dimension. Query head `h` reads the key head `h / (query_heads / key_heads)`.

use crate::math::{dot_by_eight, expf, mul_add};
use crate::util::{
    check_aligned, clamp_f32, cmax, elements, expect_arity, expect_type, in_slice, input,
    out_slice, output, pod_struct, shape_mismatch, size_mismatch, unsupported, unsupported_type,
};
use nanoglia_core::backend::{EvalCtx, FnKernel, KernelPlan};
use nanoglia_core::pod::{self, cast_slice_mut};
use nanoglia_core::{DataType, FusedComposite, OpDesc, OpOptions, Result, TensorDesc};

/// The rank of the query, the key, the value and the output, and the greatest rank of the mask.
const RANK: usize = 4;

pod_struct! {
    /// Parameters of a fused attention.
    pub(crate) struct AttentionParams {
        batches: u32,
        query_length: u32,
        query_heads: u32,
        key_heads: u32,
        key_length: u32,
        head_size: u32,
        /// Element strides of the mask along the batch, the query head, the query position and
        /// the key (0 when the mask broadcasts along the axis).
        mask_batch_stride: u32,
        mask_head_stride: u32,
        mask_query_stride: u32,
        mask_key_stride: u32,
        /// Numbers of elements of the mask, of the query and of the key.
        mask_elements: u32,
        query_elements: u32,
        key_elements: u32,
        query_scale: f32,
        key_scale: f32,
        softmax_beta: f32,
    }
}

/// The dimensions of `tensor`, which must have rank `RANK` and no zero or negative dimension.
fn dims4(tensor: &TensorDesc<'_>) -> Result<[u32; RANK]> {
    let mut dims = [0u32; RANK];
    let given = tensor.dims.as_slice();
    if given.len() != RANK {
        return Err(shape_mismatch(tensor));
    }
    for (dim, &given) in dims.iter_mut().zip(given) {
        *dim = u32::try_from(given)
            .ok()
            .filter(|&d| d > 0)
            .ok_or_else(|| shape_mismatch(tensor))?;
    }
    elements(tensor)?;
    Ok(dims)
}

/// Fails unless `tensor` is a `f32` tensor without quantization, aligned for `f32`.
fn expect_plain_f32(tensor: &TensorDesc<'_>) -> Result<()> {
    expect_type(tensor, DataType::F32)?;
    if tensor.quant.is_quantized() {
        return Err(unsupported_type(tensor));
    }
    check_aligned(tensor, 4)
}

fn attention_params(op: &OpDesc<'_, '_>) -> Result<AttentionParams> {
    let OpOptions::FusedComposite {
        kind: FusedComposite::ScaledDotProductAttention(options),
        ..
    } = op.options
    else {
        return Err(unsupported(op));
    };
    expect_arity(op, 4, 1)?;
    let (query, key, value, mask) = (input(op, 0)?, input(op, 1)?, input(op, 2)?, input(op, 3)?);
    let out = output(op, 0)?;
    for tensor in [query, key, value, mask, out] {
        expect_plain_f32(tensor)?;
    }
    let q = dims4(query)?;
    let k = dims4(key)?;
    if value.dims != key.dims {
        return Err(shape_mismatch(value));
    }
    if out.dims != query.dims {
        return Err(shape_mismatch(out));
    }
    let [batches, query_length, query_heads, head_size] = q;
    let [key_batches, key_length, key_heads, key_head_size] = k;
    if key_batches != batches || key_head_size != head_size || query_heads % key_heads != 0 {
        return Err(shape_mismatch(key));
    }

    // The mask, left-padded with ones to `[batch, query heads, query length, key length]`: each
    // dimension is 1 (the mask broadcasts, stride 0) or the dimension of the scores.
    let given = mask.dims.as_slice();
    if given.is_empty() || given.len() > RANK {
        return Err(shape_mismatch(mask));
    }
    let mut padded = [1u32; RANK];
    for (dim, &given) in padded[RANK - given.len()..].iter_mut().zip(given) {
        *dim = u32::try_from(given)
            .ok()
            .filter(|&d| d > 0)
            .ok_or_else(|| shape_mismatch(mask))?;
    }
    let mask_elements = elements(mask)?;
    let scores = [batches, query_heads, query_length, key_length];
    let mut strides = [0u32; RANK];
    let mut stride = 1u32;
    for axis in (0..RANK).rev() {
        if padded[axis] != 1 && padded[axis] != scores[axis] {
            return Err(shape_mismatch(mask));
        }
        if padded[axis] != 1 {
            strides[axis] = stride;
        }
        // The product of the dimensions is the number of elements, which fits an `i32`.
        stride = stride.saturating_mul(padded[axis]);
    }
    Ok(AttentionParams {
        batches,
        query_length,
        query_heads,
        key_heads,
        key_length,
        head_size,
        mask_batch_stride: strides[0],
        mask_head_stride: strides[1],
        mask_query_stride: strides[2],
        mask_key_stride: strides[3],
        mask_elements: mask_elements as u32,
        query_elements: elements(query)? as u32,
        key_elements: elements(key)? as u32,
        query_scale: options.query_scale,
        key_scale: options.key_scale,
        softmax_beta: options.softmax_beta,
    })
}

/// The scratch memory: the scaled query of a row, then its scores, as `f32`.
fn scratch_bytes(p: &AttentionParams) -> Option<usize> {
    (p.head_size as usize)
        .checked_add(p.key_length as usize)?
        .checked_mul(core::mem::size_of::<f32>())
}

fn attention_plan(op: &OpDesc<'_, '_>) -> Result<KernelPlan> {
    let p = attention_params(op)?;
    let out = output(op, 0)?;
    let scratch = scratch_bytes(&p).ok_or_else(|| shape_mismatch(out))?;
    Ok(KernelPlan::new(
        core::mem::size_of::<AttentionParams>(),
        scratch,
    ))
}

fn attention_eval(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    let p: AttentionParams = *pod::read(ctx.persist)?;
    let (batches, query_length) = (p.batches as usize, p.query_length as usize);
    let (query_heads, key_heads) = (p.query_heads as usize, p.key_heads as usize);
    let (key_length, head_size) = (p.key_length as usize, p.head_size as usize);
    let query = in_slice::<f32>(ctx.inputs, 0, p.query_elements as usize)?;
    let key = in_slice::<f32>(ctx.inputs, 1, p.key_elements as usize)?;
    let value = in_slice::<f32>(ctx.inputs, 2, p.key_elements as usize)?;
    let mask = in_slice::<f32>(ctx.inputs, 3, p.mask_elements as usize)?;
    let out = out_slice::<f32>(ctx.outputs, 0, p.query_elements as usize)?;
    let need = scratch_bytes(&p).ok_or_else(|| size_mismatch(usize::MAX, ctx.scratch.len()))?;
    let available = ctx.scratch.len();
    let scratch = ctx
        .scratch
        .get_mut(..need)
        .ok_or_else(|| size_mismatch(need, available))?;
    let (scaled_query, scores) = cast_slice_mut::<f32>(scratch)?.split_at_mut(head_size);

    let group = query_heads / key_heads;
    // The keys whose products are rounded before being added (see `dot_by_eight`).
    let rounded = key_length - key_length % 8;
    for batch in 0..batches {
        for position in 0..query_length {
            for head in 0..query_heads {
                let key_head = head / group;
                let row = ((batch * query_length + position) * query_heads + head) * head_size;
                for (scaled, &x) in scaled_query.iter_mut().zip(&query[row..row + head_size]) {
                    *scaled = clamp_f32(x * p.query_scale, f32::MIN, f32::MAX);
                }
                let mask_row = batch * p.mask_batch_stride as usize
                    + head * p.mask_head_stride as usize
                    + position * p.mask_query_stride as usize;
                for (k, score) in scores.iter_mut().enumerate() {
                    let start = ((batch * key_length + k) * key_heads + key_head) * head_size;
                    let key_row = &key[start..start + head_size];
                    let dot = dot_by_eight(head_size, |i| {
                        (
                            clamp_f32(key_row[i] * p.key_scale, f32::MIN, f32::MAX),
                            scaled_query[i],
                        )
                    });
                    let masked = mask[mask_row + k * p.mask_key_stride as usize];
                    *score = clamp_f32(dot + masked, f32::MIN, f32::MAX);
                }

                let max = scores.iter().fold(f32::MIN, |m, &v| cmax(m, v));
                let mut sum = 0.0f32;
                for score in scores.iter_mut() {
                    let e = expf((*score - max) * p.softmax_beta);
                    *score = e;
                    sum += e;
                }
                scores.iter_mut().for_each(|score| *score /= sum);

                let out_row = &mut out[row..row + head_size];
                out_row.fill(0.0);
                for (k, &probability) in scores.iter().enumerate() {
                    let start = ((batch * key_length + k) * key_heads + key_head) * head_size;
                    let value_row = &value[start..start + head_size];
                    if k < rounded {
                        for (y, &v) in out_row.iter_mut().zip(value_row) {
                            *y += v * probability;
                        }
                    } else {
                        for (y, &v) in out_row.iter_mut().zip(value_row) {
                            *y = mul_add(v, probability, *y);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Fused scaled dot-product attention on `f32`.
pub(crate) static ATTENTION_F32: FnKernel = FnKernel {
    name: "rust/attention_f32",
    plan: attention_plan,
    prepare: |op, persist| pod::write(persist, attention_params(op)?),
    eval: attention_eval,
};
