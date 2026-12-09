//! `FULLY_CONNECTED` on `f32` (TFLite reference `FullyConnected`), on 16x8
//! (`reference_integer_ops::FullyConnected` and `FullyConnectedPerChannel` with int16
//! activations, int8 weights and an int64 bias) and the hybrid layer (float32 activations, int8
//! weights; LiteRT's `EvalHybridDense`).
//!
//! The 16x8 kernel requantizes the 64-bit accumulator in fixed point (64-bit
//! `MultiplyByQuantizedMultiplier`), like TensorFlow Lite Micro and CMSIS-NN. LiteRT's reference
//! kernel requantizes in floating point (`round(acc * scale)`), which differs on rare ties.
//! int32 biases are refused: LiteRT reads the bias according to its `quantized_bias_type`
//! option, which nanoglia does not decode, and as int64 by default.

use crate::math::mul_add;
use crate::util::{
    check_aligned, clamp_f32, cmax, cmin, elements, expect_type, fixed_kernel, float_activation,
    in_slice, input, out_slice, output, per_tensor, pod_struct, quantized_activation,
    shape_mismatch, size_mismatch, unsupported, unsupported_type,
};
use nanoglia_core::backend::{EvalCtx, FnKernel, KernelPlan};
use nanoglia_core::pod::{self, Layout, Region, cast_slice_mut};
use nanoglia_core::quant::{self, Multiplier};
use nanoglia_core::{Activation, DataType, OpDesc, OpOptions, Result, TensorDesc};

/// Checks the sizes of a fully-connected layer: the input holds `batches * depth` values and
/// constant weights hold `units * depth` values. The two products can overflow `usize` on a
/// 32-bit target: they are checked here, so that `eval` can compute them.
fn check_sizes(
    input: &TensorDesc<'_>,
    weights: &TensorDesc<'_>,
    batches: usize,
    depth: usize,
) -> Result<()> {
    // `units * depth` is the number of elements of the weights.
    elements(weights)?;
    if weights
        .data
        .is_some_and(|data| Some(data.len()) < weights.byte_len())
    {
        return Err(shape_mismatch(weights));
    }
    if batches.checked_mul(depth) != Some(elements(input)?) {
        return Err(shape_mismatch(input));
    }
    Ok(())
}

pod_struct! {
    /// Parameters of a float fully-connected layer.
    pub(crate) struct FullyConnectedParams {
        batches: u32,
        /// Input values per batch.
        depth: u32,
        /// Output values per batch.
        units: u32,
        has_bias: u32,
        min: f32,
        max: f32,
    }
}

fn fc_params(op: &OpDesc<'_, '_>) -> Result<FullyConnectedParams> {
    let OpOptions::FullyConnected(o) = op.options else {
        return Err(unsupported(op));
    };
    if !o.default_weights_format || !(2..=3).contains(&op.inputs.len()) || op.outputs.len() != 1 {
        return Err(unsupported(op));
    }
    let (input, weights, output) = (input(op, 0)?, input(op, 1)?, output(op, 0)?);
    for t in [input, weights, output] {
        expect_type(t, DataType::F32)?;
    }
    check_aligned(weights, 4)?;
    let w = weights.dims.as_slice();
    if w.len() != 2 || w[0] <= 0 || w[1] <= 0 {
        return Err(shape_mismatch(weights));
    }
    let (units, depth) = (w[0] as usize, w[1] as usize);
    let out_len = elements(output)?;
    if output.dims.as_slice().last().copied() != Some(w[0]) {
        return Err(shape_mismatch(output));
    }
    let batches = out_len / units;
    check_sizes(input, weights, batches, depth)?;
    let has_bias = match op.input(2) {
        Some(bias) => {
            expect_type(bias, DataType::F32)?;
            check_aligned(bias, 4)?;
            if elements(bias)? != units {
                return Err(shape_mismatch(bias));
            }
            true
        }
        None => false,
    };
    let (min, max) = float_activation(op, o.activation)?;
    Ok(FullyConnectedParams {
        batches: batches as u32,
        depth: depth as u32,
        units: units as u32,
        has_bias: u32::from(has_bias),
        min,
        max,
    })
}

fn fc_eval(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    let p: FullyConnectedParams = *pod::read(ctx.persist)?;
    let (batches, depth, units) = (p.batches as usize, p.depth as usize, p.units as usize);
    let input = in_slice::<f32>(ctx.inputs, 0, batches * depth)?;
    let weights = in_slice::<f32>(ctx.inputs, 1, units * depth)?;
    let bias = if p.has_bias != 0 {
        Some(in_slice::<f32>(ctx.inputs, 2, units)?)
    } else {
        None
    };
    let output = out_slice::<f32>(ctx.outputs, 0, batches * units)?;
    for b in 0..batches {
        let x = &input[b * depth..(b + 1) * depth];
        for c in 0..units {
            let w = &weights[c * depth..(c + 1) * depth];
            let mut total = 0.0f32;
            for (a, b) in x.iter().zip(w) {
                total = mul_add(*a, *b, total);
            }
            let bias = bias.map_or(0.0, |b| b[c]);
            output[b * units + c] = clamp_f32(total + bias, p.min, p.max);
        }
    }
    Ok(())
}

fixed_kernel!(
    /// `FULLY_CONNECTED` on `f32`.
    FULLY_CONNECTED_F32,
    "rust/fully_connected_f32",
    fc_params,
    fc_eval
);

pod_struct! {
    /// Parameters of a 16x8 fully-connected layer, followed by one multiplier per output.
    pub(crate) struct FullyConnected16x8Params {
        batches: u32,
        /// Input values per batch.
        depth: u32,
        /// Output values per batch.
        units: u32,
        has_bias: u32,
        min: i32,
        max: i32,
    }
}

/// The persistent buffer of a 16x8 fully-connected layer with `units` outputs.
fn fc_16x8_layout(units: usize) -> (Region<FullyConnected16x8Params>, Region<Multiplier>, usize) {
    let mut layout = Layout::new();
    let params = layout.push::<FullyConnected16x8Params>(1);
    let multipliers = layout.push::<Multiplier>(units);
    (params, multipliers, layout.size())
}

/// The scale of output channel `c` of `weights`, quantized per tensor or per channel.
fn weight_scale(weights: &TensorDesc<'_>, c: usize) -> f32 {
    let scales = weights.quant.scale;
    scales
        .get(if scales.len() == 1 { 0 } else { c })
        .unwrap_or(0.0)
}

/// Validates a 16x8 `FULLY_CONNECTED`: its parameters and the requantization of each output.
fn fc_16x8_params(
    op: &OpDesc<'_, '_>,
    mut multiplier: impl FnMut(usize, Multiplier),
) -> Result<FullyConnected16x8Params> {
    let OpOptions::FullyConnected(o) = op.options else {
        return Err(unsupported(op));
    };
    if !o.default_weights_format || !(2..=3).contains(&op.inputs.len()) || op.outputs.len() != 1 {
        return Err(unsupported(op));
    }
    let (input, weights, output) = (input(op, 0)?, input(op, 1)?, output(op, 0)?);
    expect_type(input, DataType::I16)?;
    expect_type(weights, DataType::I8)?;
    expect_type(output, DataType::I16)?;
    let w = weights.dims.as_slice();
    if w.len() != 2 || w[0] <= 0 || w[1] <= 0 {
        return Err(shape_mismatch(weights));
    }
    let (units, depth) = (w[0] as usize, w[1] as usize);
    let out_len = elements(output)?;
    if output.dims.as_slice().last().copied() != Some(w[0]) {
        return Err(shape_mismatch(output));
    }
    let batches = out_len / units;
    check_sizes(input, weights, batches, depth)?;
    let has_bias = match op.input(2) {
        Some(bias) => {
            expect_type(bias, DataType::I64)?;
            check_aligned(bias, 8)?;
            if elements(bias)? != units {
                return Err(shape_mismatch(bias));
            }
            true
        }
        None => false,
    };
    let (input_scale, input_zero_point) = per_tensor(input)?;
    let output_quant = per_tensor(output)?;
    if input_zero_point != 0 {
        return Err(unsupported_type(input));
    }
    if output_quant.1 != 0 {
        return Err(unsupported_type(output));
    }
    // Symmetric weights, per tensor or per output channel.
    let q = &weights.quant;
    let scales = q.scale.len();
    if !(scales == 1 || (scales == units && q.axis == 0))
        || !q.zero_point.iter().all(|z| z == 0)
        || !q.scale.iter().all(|s| s.is_finite() && s >= 0.0)
    {
        return Err(unsupported_type(weights));
    }
    for c in 0..units {
        let real =
            quant::conv_effective_scale(input_scale, weight_scale(weights, c), output_quant.0);
        let m = quant::quantize_multiplier(real);
        // The 64-bit `MultiplyByQuantizedMultiplier` shifts right by `15 - shift`.
        if m.shift > 14 {
            return Err(unsupported(op));
        }
        multiplier(c, m);
    }
    let (min, max) = quantized_activation(op, o.activation, output, output_quant)?;
    Ok(FullyConnected16x8Params {
        batches: batches as u32,
        depth: depth as u32,
        units: units as u32,
        has_bias: u32::from(has_bias),
        min,
        max,
    })
}

fn fc_16x8_plan(op: &OpDesc<'_, '_>) -> Result<KernelPlan> {
    let p = fc_16x8_params(op, |_, _| {})?;
    Ok(KernelPlan {
        persistent: fc_16x8_layout(p.units as usize).2,
        scratch: 0,
    })
}

fn fc_16x8_prepare(op: &OpDesc<'_, '_>, persist: &mut [u8]) -> Result<()> {
    let units = output(op, 0)?.dims.as_slice().last().copied().unwrap_or(0);
    let (header, multipliers, _) = fc_16x8_layout(units.max(0) as usize);
    let table = multipliers.get_mut(persist)?;
    let mut fits = true;
    let p = fc_16x8_params(op, |c, m| match table.get_mut(c) {
        Some(entry) => *entry = m,
        None => fits = false,
    })?;
    if !fits {
        return Err(shape_mismatch(output(op, 0)?));
    }
    header.get_mut(persist)?[0] = p;
    Ok(())
}

fn fc_16x8_eval(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    let header = fc_16x8_layout(0).0;
    let p = header.get(ctx.persist)?[0];
    let (batches, depth, units) = (p.batches as usize, p.depth as usize, p.units as usize);
    if depth == 0 || units == 0 {
        return Ok(());
    }
    let multipliers = fc_16x8_layout(units).1.get(ctx.persist)?;
    let input = in_slice::<i16>(ctx.inputs, 0, batches * depth)?;
    let weights = in_slice::<i8>(ctx.inputs, 1, units * depth)?;
    let bias = if p.has_bias != 0 {
        Some(in_slice::<i64>(ctx.inputs, 2, units)?)
    } else {
        None
    };
    let output = out_slice::<i16>(ctx.outputs, 0, batches * units)?;
    for (x, y) in input
        .chunks_exact(depth)
        .zip(output.chunks_exact_mut(units))
    {
        for (c, (o, w)) in y.iter_mut().zip(weights.chunks_exact(depth)).enumerate() {
            let mut acc: i64 = x
                .iter()
                .zip(w)
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum();
            if let Some(bias) = bias {
                acc = acc.wrapping_add(bias[c]);
            }
            let scaled = quant::multiply_by_quantized_multiplier_i64(acc, multipliers[c]);
            *o = scaled.max(p.min).min(p.max) as i16;
        }
    }
    Ok(())
}

/// `FULLY_CONNECTED` with int16 activations, int8 weights and an int64 bias.
pub(crate) static FULLY_CONNECTED_16X8: FnKernel = FnKernel {
    name: "rust/fully_connected_16x8",
    plan: fc_16x8_plan,
    prepare: fc_16x8_prepare,
    eval: fc_16x8_eval,
};

pod_struct! {
    /// Parameters of a hybrid fully-connected layer, followed by one weight scale per output
    /// channel when the weights are quantized per channel.
    pub(crate) struct FullyConnectedHybridParams {
        batches: u32,
        /// Input values per batch.
        depth: u32,
        /// Output values per batch.
        units: u32,
        has_bias: u32,
        /// Whether each input row is quantized with a zero point (`asymmetric_quantize_inputs`).
        asymmetric: u32,
        /// Whether the weight scales follow this header, one per output channel.
        per_channel: u32,
        min: f32,
        max: f32,
        /// The scale of the weights when they are quantized per tensor.
        weight_scale: f32,
    }
}

/// The persistent buffer of a hybrid fully-connected layer whose weights have `scales` scales.
fn fc_hybrid_layout(scales: usize) -> (Region<FullyConnectedHybridParams>, Region<f32>, usize) {
    let mut layout = Layout::new();
    let params = layout.push::<FullyConnectedHybridParams>(1);
    let scales = layout.push::<f32>(scales);
    (params, scales, layout.size())
}

/// Validates a hybrid `FULLY_CONNECTED`: f32 input, output and bias, int8 weights with a zero
/// point of 0, quantized per tensor or per output channel (axis 0).
///
/// LiteRT ignores the zero point of hybrid weights, so a layer that has one has no defined
/// result: it is refused. So is a weight scale that is negative or not finite.
fn fc_hybrid_params(op: &OpDesc<'_, '_>) -> Result<FullyConnectedHybridParams> {
    let OpOptions::FullyConnected(o) = op.options else {
        return Err(unsupported(op));
    };
    if !o.default_weights_format || !(2..=3).contains(&op.inputs.len()) || op.outputs.len() != 1 {
        return Err(unsupported(op));
    }
    let (input, weights, output) = (input(op, 0)?, input(op, 1)?, output(op, 0)?);
    expect_type(input, DataType::F32)?;
    expect_type(weights, DataType::I8)?;
    expect_type(output, DataType::F32)?;
    let w = weights.dims.as_slice();
    if w.len() != 2 || w[0] <= 0 || w[1] <= 0 {
        return Err(shape_mismatch(weights));
    }
    let (units, depth) = (w[0] as usize, w[1] as usize);
    let out_len = elements(output)?;
    if output.dims.as_slice().last().copied() != Some(w[0]) {
        return Err(shape_mismatch(output));
    }
    let batches = out_len / units;
    check_sizes(input, weights, batches, depth)?;
    let has_bias = match op.input(2) {
        Some(bias) => {
            expect_type(bias, DataType::F32)?;
            check_aligned(bias, 4)?;
            if elements(bias)? != units {
                return Err(shape_mismatch(bias));
            }
            true
        }
        None => false,
    };
    let q = &weights.quant;
    let scales = q.scale.len();
    let per_channel = scales > 1;
    if !(scales == 1 || (scales == units && q.axis == 0))
        || !q.zero_point.iter().all(|z| z == 0)
        || !q.scale.iter().all(|s| s.is_finite() && s >= 0.0)
    {
        return Err(unsupported_type(weights));
    }
    let (mut min, mut max) = float_activation(op, o.activation)?;
    // LiteRT's `ApplyActivationToVector` has no bound that the activation does not name.
    if o.activation == Activation::None {
        min = f32::NEG_INFINITY;
    }
    if matches!(o.activation, Activation::None | Activation::Relu) {
        max = f32::INFINITY;
    }
    Ok(FullyConnectedHybridParams {
        batches: batches as u32,
        depth: depth as u32,
        units: units as u32,
        has_bias: u32::from(has_bias),
        asymmetric: u32::from(o.asymmetric_quantize_inputs),
        per_channel: u32::from(per_channel),
        min,
        max,
        weight_scale: if per_channel { 0.0 } else { q.scale() },
    })
}

fn fc_hybrid_plan(op: &OpDesc<'_, '_>) -> Result<KernelPlan> {
    let p = fc_hybrid_params(op)?;
    let scales = if p.per_channel != 0 { p.units } else { 0 };
    Ok(KernelPlan {
        persistent: fc_hybrid_layout(scales as usize).2,
        // One input row, quantized to int8.
        scratch: p.depth as usize,
    })
}

fn fc_hybrid_prepare(op: &OpDesc<'_, '_>, persist: &mut [u8]) -> Result<()> {
    let p = fc_hybrid_params(op)?;
    let scales = if p.per_channel != 0 { p.units } else { 0 };
    let (header, table, _) = fc_hybrid_layout(scales as usize);
    for (entry, scale) in table
        .get_mut(persist)?
        .iter_mut()
        .zip(input(op, 1)?.quant.scale.iter())
    {
        *entry = scale;
    }
    header.get_mut(persist)?[0] = p;
    Ok(())
}

/// Quantizes `row` to symmetric int8 values in `quantized`, as LiteRT's
/// `PortableSymmetricQuantizeFloats`. Returns the scaling factor.
fn quantize_symmetric(row: &[f32], quantized: &mut [i8]) -> f32 {
    let (mut min, mut max) = (0.0f32, 0.0f32);
    if let Some(&first) = row.first() {
        (min, max) = (first, first);
    }
    for &x in row {
        if x < min {
            min = x;
        }
        if max < x {
            max = x;
        }
    }
    let range = cmax(min.abs(), max.abs());
    if range == 0.0 {
        quantized.fill(0);
        return 1.0;
    }
    let inverse = 127.0 / range;
    for (q, &x) in quantized.iter_mut().zip(row) {
        *q = (quant::round_f32(x * inverse) as i32).clamp(-127, 127) as i8;
    }
    range / 127.0
}

/// Quantizes `row` to asymmetric int8 values in `quantized`, as LiteRT's
/// `PortableAsymmetricQuantizeFloats` (the range is computed in double precision). Returns the
/// scaling factor and the zero point.
fn quantize_asymmetric(row: &[f32], quantized: &mut [i8]) -> (f32, i32) {
    let (mut min, mut max) = (0.0f32, 0.0f32);
    if let Some(&first) = row.first() {
        (min, max) = (first, first);
    }
    for &x in row {
        if x < min {
            min = x;
        }
        if max < x {
            max = x;
        }
    }
    // `std::min(0.0f, min)` and `std::max(0.0f, max)`: the range contains zero.
    let min = f64::from(if min < 0.0 { min } else { 0.0 });
    let max = f64::from(if 0.0 < max { max } else { 0.0 });
    if min == max {
        quantized.fill(0);
        return (1.0, 0);
    }
    let scale = (max - min) / 255.0;
    let from_min = -128.0 - min / scale;
    let from_max = 127.0 - max / scale;
    let error_min = 128.0 + (min / scale).abs();
    let error_max = 127.0 + (max / scale).abs();
    let zero_point = if error_min < error_max {
        from_min
    } else {
        from_max
    };
    let offset: i32 = if zero_point <= -128.0 {
        -128
    } else if zero_point >= 127.0 {
        127
    } else {
        quant::round_f64(zero_point) as i32
    };
    let factor = scale as f32;
    let inverse = 1.0f32 / factor;
    for (q, &x) in quantized.iter_mut().zip(row) {
        let value = quant::round_f32(offset as f32 + x * inverse) as i32;
        *q = value.clamp(-128, 127) as i8;
    }
    (factor, offset)
}

/// The int32 dot product of the weights `w` and the quantized row `x` without its zero point
/// `offset`, wrapping like the C++ accumulator. It equals LiteRT's `dot(w, x) - offset * sum(w)`
/// and reads the weights once.
#[inline(always)]
fn dot_i8(w: &[i8], x: &[i8], offset: i32) -> i32 {
    w.iter().zip(x).fold(0i32, |sum, (&w, &x)| {
        sum.wrapping_add(i32::from(w) * (i32::from(x) - offset))
    })
}

/// The fused activation of the hybrid kernel. The argument order is that of LiteRT's
/// `ApplyActivationToVector`: a NaN becomes 0 with ReLU and ReLU6 and -1 with ReLU N1 to 1.
/// Without an activation (`min` is minus infinity), the value does not change.
#[inline(always)]
fn hybrid_activation(x: f32, min: f32, max: f32) -> f32 {
    if min == f32::NEG_INFINITY {
        x
    } else {
        cmax(min, cmin(x, max))
    }
}

fn fc_hybrid_eval(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    let header = fc_hybrid_layout(0).0;
    let p = header.get(ctx.persist)?[0];
    let (batches, depth, units) = (p.batches as usize, p.depth as usize, p.units as usize);
    let scales = fc_hybrid_layout(if p.per_channel != 0 { units } else { 0 })
        .1
        .get(ctx.persist)?;
    let input = in_slice::<f32>(ctx.inputs, 0, batches * depth)?;
    let weights = in_slice::<i8>(ctx.inputs, 1, units * depth)?;
    let bias = if p.has_bias != 0 {
        Some(in_slice::<f32>(ctx.inputs, 2, units)?)
    } else {
        None
    };
    let output = out_slice::<f32>(ctx.outputs, 0, batches * units)?;
    let scratch_len = ctx.scratch.len();
    let quantized = ctx
        .scratch
        .get_mut(..depth)
        .ok_or_else(|| size_mismatch(depth, scratch_len))?;
    let quantized = cast_slice_mut::<i8>(quantized)?;
    let bias_of = |c: usize| bias.and_then(|b| b.get(c)).copied().unwrap_or(0.0);
    // LiteRT skips the products when the whole input is zero.
    if input.iter().all(|&x| x == 0.0) {
        for y in output.chunks_exact_mut(units) {
            for (c, o) in y.iter_mut().enumerate() {
                *o = hybrid_activation(bias_of(c), p.min, p.max);
            }
        }
        return Ok(());
    }
    for (x, y) in input
        .chunks_exact(depth)
        .zip(output.chunks_exact_mut(units))
    {
        let (factor, offset) = if p.asymmetric != 0 {
            quantize_asymmetric(x, quantized)
        } else {
            (quantize_symmetric(x, quantized), 0)
        };
        for (c, (o, w)) in y.iter_mut().zip(weights.chunks_exact(depth)).enumerate() {
            // Two calls, so that the compiler can drop the offset subtraction on the symmetric
            // path. With one call, a 128x64 symmetric layer runs 17.5 % more instructions per
            // channel at `opt-level = 3` with overflow checks off, while the example firmware at
            // `opt-level = "s"` gets at most 56 bytes smaller or larger (Cortex-M4F, issue #74).
            let dot = if p.asymmetric != 0 {
                dot_i8(w, quantized, offset)
            } else {
                dot_i8(w, quantized, 0)
            };
            let scale = factor * scales.get(c).copied().unwrap_or(p.weight_scale);
            *o = hybrid_activation(bias_of(c) + dot as f32 * scale, p.min, p.max);
        }
    }
    Ok(())
}

/// `FULLY_CONNECTED` with f32 activations and int8 weights (LiteRT's "hybrid" kernel): each input
/// row is quantized to int8 on the fly, the products accumulate in int32 and the sum is scaled
/// back to f32.
pub(crate) static FULLY_CONNECTED_HYBRID: FnKernel = FnKernel {
    name: "rust/fully_connected_hybrid",
    plan: fc_hybrid_plan,
    prepare: fc_hybrid_prepare,
    eval: fc_hybrid_eval,
};
