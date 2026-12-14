//! Fused attention: the bytes it writes against those of the chain of kernels of the
//! decomposition that litert-torch exports, and what the kernel refuses.
//!
//! The chain is built here from the other kernels of the backend, one `run` for each operator,
//! exactly as the decomposition lists them: `TRANSPOSE`, `RESHAPE` and `BROADCAST_TO` of the keys
//! and values, `MUL` of the query and of the keys by a constant (the tensor first), `TRANSPOSE`
//! of the keys, `BATCH_MATMUL`, `ADD` of the mask (the scores first), `SOFTMAX`, `BATCH_MATMUL`.
//! The test lives with the kernels, not in `crates/nanoglia/tests`, because each operator of the
//! chain is one call of the helpers of this module and no model is needed. The query and the
//! output are moved between `[batch, position, head, size]` and `[batch, head, position, size]`
//! with `TRANSPOSE`, as the decomposition does when the query has more than one position.

use super::*;
use crate::attention::ATTENTION_F32;
use nanoglia_core::{Activation, AttentionOptions, CompositeOptions, ErrorCode, FusedComposite};

fn f32s(index: u32, dims: &[i32]) -> TensorDesc<'static> {
    t(index, DataType::F32, dims)
}

/// Runs one operator of the decomposition. `inputs` are its tensors in order, constants with
/// their data and the others filled from `activations`.
fn step(
    code: BuiltinOp,
    options: OpOptions<'static>,
    inputs: &[TensorDesc<'static>],
    out: &[i32],
    activations: &[&[f32]],
) -> Vec<f32> {
    let inputs: Vec<_> = inputs.iter().copied().map(Some).collect();
    let op = op(code, options, &inputs, &[f32s(9, out)]);
    let activations: Vec<&[u8]> = activations.iter().map(|a| &*buf(a)).collect();
    run1(&op, &activations)
}

fn transpose(x: &[f32], dims: &[i32], perm: &[i32]) -> Vec<f32> {
    let out: Vec<i32> = perm.iter().map(|&p| dims[p as usize]).collect();
    let perm = konst(t(1, DataType::I32, &[perm.len() as i32]), perm);
    let inputs = [f32s(0, dims), perm];
    step(BuiltinOp::TRANSPOSE, OpOptions::None, &inputs, &out, &[x])
}

fn reshape(x: &[f32], dims: &[i32], out: &[i32]) -> Vec<f32> {
    step(
        BuiltinOp::RESHAPE,
        OpOptions::None,
        &[f32s(0, dims)],
        out,
        &[x],
    )
}

fn broadcast_to(x: &[f32], dims: &[i32], out: &[i32]) -> Vec<f32> {
    let shape = konst(t(1, DataType::I32, &[out.len() as i32]), out);
    let inputs = [f32s(0, dims), shape];
    step(BuiltinOp::BROADCAST_TO, OpOptions::None, &inputs, out, &[x])
}

/// `MUL` with the activation `None`, as the model has it.
fn binary(code: BuiltinOp, inputs: &[TensorDesc<'static>], out: &[i32], x: &[&[f32]]) -> Vec<f32> {
    let options = OpOptions::Elementwise {
        activation: Activation::None,
    };
    step(code, options, inputs, out, x)
}

/// `x * constant`, the tensor first and the scalar constant second, as in the model.
fn multiply_by(x: &[f32], dims: &[i32], constant: f32) -> Vec<f32> {
    let inputs = [f32s(0, dims), konst(f32s(1, &[]), &[constant])];
    binary(BuiltinOp::MUL, &inputs, dims, &[x])
}

fn batch_matmul(lhs: &[f32], l: &[i32], rhs: &[f32], r: &[i32], out: &[i32]) -> Vec<f32> {
    let options = OpOptions::BatchMatMul {
        adj_x: false,
        adj_y: false,
        asymmetric_quantize_inputs: false,
    };
    let inputs = [f32s(0, l), f32s(1, r)];
    step(BuiltinOp::BATCH_MATMUL, options, &inputs, out, &[lhs, rhs])
}

/// `scores + mask`, the scores first.
fn add(scores: &[f32], dims: &[i32], mask: &[f32], mask_dims: &[i32]) -> Vec<f32> {
    let inputs = [f32s(0, dims), f32s(1, mask_dims)];
    binary(BuiltinOp::ADD, &inputs, dims, &[scores, mask])
}

fn softmax(x: &[f32], dims: &[i32], beta: f32) -> Vec<f32> {
    let options = OpOptions::Softmax { beta };
    step(BuiltinOp::SOFTMAX, options, &[f32s(0, dims)], dims, &[x])
}

/// The shape of an attention and its constants.
#[derive(Clone, Debug)]
struct Case {
    /// `[batch, query length, query heads, head size]`.
    query: [i32; 4],
    /// `[batch, key length, key heads, head size]`.
    key: [i32; 4],
    mask: Vec<i32>,
    options: AttentionOptions,
}

impl Case {
    /// A case with the constants of a model: the square root of `1 / sqrt(head_size)` twice, and
    /// a mask of the same shape as the scores.
    fn new(batch: i32, tq: i32, (hq, hkv): (i32, i32), tk: i32, d: i32) -> Self {
        let scale = (1.0 / (d as f32).sqrt()).sqrt();
        Self {
            query: [batch, tq, hq, d],
            key: [batch, tk, hkv, d],
            mask: vec![batch, hq, tq, tk],
            options: AttentionOptions::new(scale, scale, 1.0),
        }
    }

    fn with_mask(mut self, dims: &[i32]) -> Self {
        self.mask = dims.to_vec();
        self
    }

    fn with_options(mut self, query_scale: f32, key_scale: f32, beta: f32) -> Self {
        self.options = AttentionOptions::new(query_scale, key_scale, beta);
        self
    }

    /// The fused operator.
    fn fused(&self) -> OpDesc<'static, 'static> {
        let composite = CompositeOptions::new("odml.scaled_dot_product_attention", 1, &[], 0, 1);
        let kind = FusedComposite::ScaledDotProductAttention(self.options);
        let inputs = [
            Some(f32s(0, &self.query)),
            Some(f32s(1, &self.key)),
            Some(f32s(2, &self.key)),
            Some(f32s(3, &self.mask)),
        ];
        let options = OpOptions::FusedComposite { composite, kind };
        op(
            BuiltinOp::STABLEHLO_COMPOSITE,
            options,
            &inputs,
            &[f32s(4, &self.query)],
        )
    }

    /// The output of the decomposition, run with the other kernels.
    fn decomposed(&self, q: &[f32], k: &[f32], v: &[f32], mask: &[f32]) -> Vec<f32> {
        let ([b, tq, hq, d], [_, tk, hkv, _]) = (self.query, self.key);
        let group = hq / hkv;
        // The keys or the values: `[b, tk, hkv, d]` to `[b, hq, tk, d]`, each head repeated.
        let repeat = |x: &[f32]| {
            let x = transpose(x, &[b, tk, hkv, d], &[0, 2, 1, 3]);
            let x = reshape(&x, &[b, hkv, tk, d], &[b, hkv, 1, tk, d]);
            let x = broadcast_to(&x, &[b, hkv, 1, tk, d], &[b, hkv, group, tk, d]);
            reshape(&x, &[b, hkv, group, tk, d], &[b, hq, tk, d])
        };
        let q = transpose(q, &[b, tq, hq, d], &[0, 2, 1, 3]);
        let q = multiply_by(&q, &[b, hq, tq, d], self.options.query_scale);
        let q = reshape(&q, &[b, hq, tq, d], &[b * hq, tq, d]);
        let k = multiply_by(&repeat(k), &[b, hq, tk, d], self.options.key_scale);
        let k = transpose(&k, &[b, hq, tk, d], &[0, 1, 3, 2]);
        let k = reshape(&k, &[b, hq, d, tk], &[b * hq, d, tk]);
        let (q_dims, k_dims, scores_dims) = ([b * hq, tq, d], [b * hq, d, tk], [b * hq, tq, tk]);
        let scores = batch_matmul(&q, &q_dims, &k, &k_dims, &scores_dims);
        let scores = reshape(&scores, &scores_dims, &[b, hq, tq, tk]);
        let scores = add(&scores, &[b, hq, tq, tk], mask, &self.mask);
        let probabilities = softmax(&scores, &[b, hq, tq, tk], self.options.softmax_beta);
        let probabilities = reshape(&probabilities, &[b, hq, tq, tk], &scores_dims);
        let v = reshape(&repeat(v), &[b, hq, tk, d], &[b * hq, tk, d]);
        let context = batch_matmul(&probabilities, &scores_dims, &v, &[b * hq, tk, d], &q_dims);
        let context = reshape(&context, &q_dims, &[b, hq, tq, d]);
        transpose(&context, &[b, hq, tq, d], &[0, 2, 1, 3])
    }

    /// Asserts that the fused kernel and the decomposition write the same bits.
    #[track_caller]
    fn assert_equivalent(&self, q: &[f32], k: &[f32], v: &[f32], mask: &[f32]) -> Vec<f32> {
        let op = self.fused();
        assert_eq!(select(&op).unwrap().name(), "rust/attention_f32");
        let fused: Vec<f32> = run1(&op, &[buf(q), buf(k), buf(v), buf(mask)]);
        assert_bits(&fused, &self.decomposed(q, k, v, mask));
        fused
    }

    /// Random inputs in `(-amplitude, amplitude)` and a mask with `-inf` entries.
    fn inputs(&self, seed: u32, amplitude: f32) -> [Vec<f32>; 4] {
        let len = |dims: &[i32]| dims.iter().product::<i32>() as usize;
        [
            random(len(&self.query), seed, amplitude),
            random(len(&self.key), seed + 1, amplitude),
            random(len(&self.key), seed + 2, amplitude),
            random_mask(len(&self.mask), seed + 3),
        ]
    }
}

/// `len` pseudo-random values in `(-amplitude, amplitude)`.
fn random(len: usize, seed: u32, amplitude: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
            let unit = (state >> 8) as f32 / (1u32 << 24) as f32;
            (unit * 2.0 - 1.0) * amplitude
        })
        .collect()
}

/// A mask of `len` values: about a quarter `-inf`, a quarter small numbers, the rest zero.
fn random_mask(len: usize, seed: u32) -> Vec<f32> {
    random(len, seed, 1.0)
        .into_iter()
        .map(|x| match (x * 4.0) as i32 {
            0 | 1 => 0.0,
            -1 | 2 => x * 3.0,
            _ => f32::NEG_INFINITY,
        })
        .collect()
}

/// The shapes a mask may have: each rank from 1 to 4, with and without broadcasting.
fn mask_shapes(b: i32, hq: i32, tq: i32, tk: i32) -> Vec<Vec<i32>> {
    vec![
        vec![tk],
        vec![1, tk],
        vec![tq, tk],
        vec![1, tq, tk],
        vec![hq, 1, tk],
        vec![hq, tq, tk],
        vec![1, 1, tq, tk],
        vec![1, hq, 1, tk],
        vec![b, 1, tq, tk],
        vec![b, hq, tq, tk],
    ]
}

#[test]
fn matches_the_decomposition_on_every_shape() {
    // Head sizes and key lengths on both sides of 8 and of its multiples: the depth sums of both
    // matrix products round the products of their first multiple of 8 terms and fuse the others.
    // The heads: grouped-query, multi-head and multi-query attention, and a group of 3.
    let mut count = 0;
    for head_size in [4, 8, 13] {
        for key_length in [5, 8, 11, 32] {
            for heads in [(4, 2), (3, 3), (4, 1), (6, 2)] {
                for batches in [1, 2] {
                    for query_length in [1, 4] {
                        // Each case takes the next shape of the mask: all of them run many times.
                        let shapes = mask_shapes(batches, heads.0, query_length, key_length);
                        let case = Case::new(batches, query_length, heads, key_length, head_size)
                            .with_mask(&shapes[count % shapes.len()]);
                        count += 1;
                        let [q, k, v, mask] = case.inputs(count as u32, 3.0);
                        let out = case.assert_equivalent(&q, &k, &v, &mask);
                        assert!(out.iter().all(|x| x.is_finite()), "{case:?}");
                    }
                }
            }
        }
    }
    assert_eq!(count, 192);
}

#[test]
fn a_row_with_every_key_masked_is_uniform() {
    // LiteRT's `ADD` clamps `-inf` to `f32::MIN`: the row of scores is then all equal and the
    // softmax is uniform, not NaN. The second position masks all but its last key.
    let case = Case::new(1, 2, (2, 1), 5, 4).with_mask(&[2, 5]);
    let [q, k, v, _] = case.inputs(7, 1.0);
    let mut mask = vec![f32::NEG_INFINITY; 10];
    mask[9] = 0.0;
    let out = case.assert_equivalent(&q, &k, &v, &mask);
    assert!(out.iter().all(|x| x.is_finite()));
    // Position 0 holds the mean of the values of its head: each probability is 1 / 5.
    for head in 0..2 {
        for d in 0..4 {
            let mean = (0..5).map(|k_i| v[k_i * 4 + d]).sum::<f32>() / 5.0;
            let got = out[head * 4 + d];
            assert!((got - mean).abs() < 1e-5, "head {head}: {got} != {mean}");
        }
    }
    // All the keys masked, with the other values of the mask.
    let mask = vec![f32::NEG_INFINITY; 10];
    case.assert_equivalent(&q, &k, &v, &mask);
}

#[test]
fn matches_on_infinities_overflow_and_nan() {
    let case = Case::new(2, 4, (4, 2), 11, 13);
    let nan = |bits| f32::from_bits(bits);
    let nans = [
        nan(0x7fc0_1234),
        nan(0xffc0_0001),
        nan(0x7f80_0001),
        f32::NAN,
    ];
    let infinities = [f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN];
    let mut nan_outputs = 0;
    for special in [&nans, &infinities] {
        for seed in 0..4 {
            let [mut q, mut k, mut v, mut mask] = case.inputs(200 + seed, 2.0);
            // Special values in every input, at places that differ for each seed.
            for (n, x) in special.iter().enumerate() {
                let n = n * 7 + seed as usize;
                let (qi, ki, vi, mi) = (
                    n * 3 % q.len(),
                    n * 5 % k.len(),
                    n * 11 % v.len(),
                    n * 13 % mask.len(),
                );
                q[qi] = *x;
                k[ki] = *x;
                v[vi] = *x;
                mask[mi] = *x;
                // The same value in the query and in the key of the same head.
                q[n % 13] = *x;
                k[n % 13] = special[(n + 1) % 4];
            }
            let out = case.assert_equivalent(&q, &k, &v, &mask);
            nan_outputs += out.iter().filter(|x| x.is_nan()).count();
        }
    }
    // The test is useful only if the special values reach the outputs.
    assert!(nan_outputs > 0);
    // Overflow in the products by the constants, in the scores and in the mask.
    for (query_scale, key_scale) in [
        (4.0, 4.0),
        (f32::MAX, 0.5),
        (-3.0e38, 3.0e38),
        (0.0, f32::INFINITY),
    ] {
        let case = Case::new(1, 4, (4, 2), 8, 8).with_options(query_scale, key_scale, 1.0);
        let [q, k, v, mut mask] = case.inputs(300, 1.0e37);
        mask[3] = f32::INFINITY;
        mask[4] = f32::MAX;
        case.assert_equivalent(&q, &k, &v, &mask);
    }
}

#[test]
fn matches_with_other_constants() {
    // With a finite mask, a negative or odd beta keeps the softmax finite: the product by beta and
    // the subtraction of the maximum must round in the order of the softmax kernel. With the
    // `-inf` mask, the extreme betas overflow.
    for beta in [0.0, 0.5, 2.0, -0.7, 1.3, 3.1, -2.9, 1.0e30, f32::NAN] {
        let case = Case::new(2, 4, (4, 2), 11, 8).with_options(0.3, -1.7, beta);
        let [q, k, v, mask] = case.inputs(400, 3.0);
        case.assert_equivalent(&q, &k, &v, &mask);
        let mask = random(mask.len(), 401, 2.0);
        let out = case.assert_equivalent(&q, &k, &v, &mask);
        assert!(
            !beta.is_finite() || beta.abs() > 100.0 || out.iter().all(|x| x.is_finite()),
            "beta {beta}"
        );
    }
}

#[test]
#[cfg_attr(
    target_family = "wasm",
    ignore = "WebAssembly does not keep the payload of a product of two NaNs"
)]
fn matches_when_a_nan_meets_a_nan_in_a_product() {
    // One constant is NaN, with another payload than the NaN inputs it multiplies: the payload
    // of the output tells the order of the operands of the product. Only the tensor of that
    // constant holds NaNs, so that no other product hides the payload.
    let nan = |bits| f32::from_bits(bits);
    for query in [true, false] {
        let (query_scale, key_scale) = if query {
            (nan(0x7fc0_0777), 0.5)
        } else {
            (0.5, nan(0xffc0_0555))
        };
        let case = Case::new(1, 2, (2, 1), 5, 4).with_options(query_scale, key_scale, 1.0);
        let [mut q, mut k, v, mask] = case.inputs(460, 1.0);
        if query {
            q.iter_mut().step_by(3).for_each(|x| *x = nan(0x7fc0_0123));
        } else {
            k.iter_mut().step_by(2).for_each(|x| *x = nan(0xffc0_0321));
        }
        let out = case.assert_equivalent(&q, &k, &v, &mask);
        assert!(out.iter().any(|x| x.is_nan()));
    }
}

#[test]
fn plans_the_parameters_and_the_scratch_memory() {
    let case = Case::new(2, 4, (4, 2), 11, 13);
    let op = case.fused();
    let plan = select(&op).unwrap().plan(&op).unwrap();
    assert_eq!(plan.persistent, 64);
    // A row of the scaled query and the scores of a row, as `f32`.
    assert_eq!(plan.scratch, (13 + 11) * 4);
    assert_eq!(plan.in_place, None);
}

#[test]
fn eval_refuses_buffers_that_are_too_small() {
    let case = Case::new(1, 2, (2, 1), 5, 4);
    let op = case.fused();
    let plan = ATTENTION_F32.plan(&op).unwrap();
    let persist = zeroed(plan.persistent);
    ATTENTION_F32.prepare(&op, persist).unwrap();
    let persist: &[u8] = persist;
    let [q, k, v, mask] = case.inputs(1, 1.0);
    let (q, k, v, mask): (&[u8], &[u8], &[u8], &[u8]) = (buf(&q), buf(&k), buf(&v), buf(&mask));
    let eval_into = |inputs: &[&[u8]], scratch: usize, output: usize| {
        let mut outputs: Vec<&mut [u8]> = vec![zeroed(output)];
        let mut ctx = EvalCtx {
            inputs,
            outputs: &mut outputs,
            persist,
            scratch: zeroed(scratch),
            in_place: None,
        };
        ATTENTION_F32.eval(&mut ctx)
    };
    let eval = |inputs: &[&[u8]], scratch: usize| eval_into(inputs, scratch, 2 * 2 * 4 * 4);
    assert!(eval(&[q, k, v, mask], plan.scratch).is_ok());
    assert!(eval_into(&[q, k, v, mask], plan.scratch, 2 * 2 * 4 * 4 - 4).is_err());
    assert!(eval(&[q, k, v, mask], plan.scratch - 4).is_err());
    assert!(eval(&[q, k, &v[..8], mask], plan.scratch).is_err());
    assert!(eval(&[q, k, v], plan.scratch).is_err());
    assert!(eval(&[q, k, v, &mask[..4]], plan.scratch).is_err());
}

/// Asserts that no kernel claims `op` and that planning it fails.
#[track_caller]
fn assert_refused(op: &OpDesc<'static, 'static>) {
    assert!(select(op).is_none(), "{op:?}");
    assert!(ATTENTION_F32.plan(op).is_err(), "{op:?}");
}

/// The operator of `case` with the tensor at `position` (0 to 3 the inputs, 4 the output)
/// replaced.
fn with(case: &Case, position: usize, tensor: TensorDesc<'static>) -> OpDesc<'static, 'static> {
    let fused = case.fused();
    let (mut inputs, mut outputs) = (fused.inputs.to_vec(), fused.outputs.to_vec());
    match position {
        4 => outputs[0] = tensor,
        p => inputs[p] = Some(tensor),
    }
    op(fused.builtin().unwrap(), fused.options, &inputs, &outputs)
}

#[test]
fn refuses_what_it_does_not_compute() {
    let case = Case::new(2, 4, (4, 2), 11, 13);
    let fused = case.fused();
    assert!(select(&fused).is_some());

    // Other types and quantization, on every tensor.
    for position in 0..5 {
        let tensor = [
            fused.inputs[0],
            fused.inputs[1],
            fused.inputs[2],
            fused.inputs[3],
        ]
        .into_iter()
        .chain(fused.outputs.first().copied().map(Some))
        .nth(position)
        .flatten()
        .unwrap();
        for dtype in [DataType::I32, DataType::F16, DataType::I8] {
            assert_refused(&with(&case, position, TensorDesc { dtype, ..tensor }));
        }
        assert_refused(&with(&case, position, q(tensor, 0.1, 0)));
    }

    // Shapes: ranks, tensors that disagree, a mask that does not broadcast to `[batch, heads,
    // positions, keys]`, and zero dimensions. The case is `[2, 4, 4, 13]` over `[2, 11, 2, 13]`.
    let shapes: &[(usize, &[i32])] = &[
        (0, &[2, 4, 4]),
        (0, &[2, 4, 4, 13, 1]),
        (3, &[]),
        (3, &[1, 2, 4, 4, 11]),
        (1, &[2, 11, 3, 13]),
        (1, &[3, 11, 2, 13]),
        (1, &[2, 11, 2, 12]),
        (2, &[2, 12, 2, 13]),
        (4, &[2, 4, 4, 12]),
        (4, &[2, 4, 2, 13]),
        (3, &[2, 4, 4, 10]),
        (3, &[2, 4, 3, 11]),
        (3, &[2, 3, 4, 11]),
        (3, &[3, 4, 4, 11]),
        (3, &[2, 4, 11, 4]),
        (0, &[2, 0, 4, 13]),
        (3, &[0, 11]),
        (1, &[2, 0, 2, 13]),
    ];
    for &(position, dims) in shapes {
        assert_refused(&with(&case, position, f32s(position as u32, dims)));
    }
    // A number of query heads that the key heads do not divide.
    assert_refused(&Case::new(2, 4, (3, 2), 11, 13).fused());

    // Another number of inputs and outputs, an omitted input.
    let code = fused.builtin().unwrap();
    assert_refused(&op(code, fused.options, &fused.inputs[..3], fused.outputs));
    let outputs = [fused.outputs[0], fused.outputs[0]];
    assert_refused(&op(code, fused.options, fused.inputs, &outputs));
    let mut inputs = fused.inputs.to_vec();
    inputs[3] = None;
    assert_refused(&op(code, fused.options, &inputs, fused.outputs));

    // Options of another operator, and a composite that the loader has not verified.
    let composite = CompositeOptions::new("odml.scaled_dot_product_attention", 1, &[], 0, 1);
    for options in [
        OpOptions::None,
        OpOptions::Softmax { beta: 1.0 },
        OpOptions::Composite(composite),
    ] {
        assert_refused(&op(code, options, fused.inputs, fused.outputs));
    }
}

#[test]
fn refuses_sizes_that_overflow() {
    // The query, the key or one dimension holds more than an `i32` counts, as in TFLite.
    for case in [
        Case::new(1 << 16, 1 << 16, (1, 1), 1, 1).with_mask(&[1]),
        Case::new(1, 1, (1 << 16, 1 << 16), 1 << 16, 1).with_mask(&[1]),
    ] {
        assert_refused(&case.fused());
    }
    let huge = nanoglia_core::Dims::new(&[1, i32::MAX, i32::MAX, 1]).unwrap();
    let case = Case::new(1, 1, (1, 1), 1, 1);
    assert_refused(&with(
        &case,
        1,
        TensorDesc {
            dims: huge,
            ..f32s(1, &[])
        },
    ));
}

#[test]
fn refuses_a_misaligned_constant() {
    let case = Case::new(1, 1, (1, 1), 1, 1).with_mask(&[1]);
    let bytes: &'static [u8] = buf(&[0.0f32, 0.0]);
    let mut mask = f32s(3, &[1]);
    mask.data = Some(&bytes[1..5]);
    let op = with(&case, 3, mask);
    assert!(select(&op).is_none());
    let error = ATTENTION_F32.plan(&op).unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidArgument);
    assert_eq!(error.detail, Detail::Misaligned { tensor: 3 });
}

#[test]
fn a_constant_mask_is_accepted() {
    // The kernel reads each input in place: the mask may be a constant of the model.
    let case = Case::new(1, 2, (2, 1), 5, 4).with_mask(&[2, 5]);
    let [q, k, v, mask] = case.inputs(9, 1.0);
    let mut op = case.fused();
    let mut inputs = op.inputs.to_vec();
    inputs[3] = Some(konst(f32s(3, &[2, 5]), &mask));
    op.inputs = Box::leak(inputs.into_boxed_slice());
    let constant: Vec<f32> = run1(&op, &[buf(&q), buf(&k), buf(&v)]);
    assert_bits(&constant, &case.decomposed(&q, &k, &v, &mask));
}
