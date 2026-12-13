//! Hybrid `FULLY_CONNECTED` (float32 activations, int8 weights): the kernel name, hand-computed
//! results (the rounding of the quantized input, both quantization modes, a zero input), the
//! memory it plans and what the backend refuses. Golden cases cover the results against LiteRT.

use super::*;
use nanoglia_core::Activation;
use nanoglia_core::backend::EvalCtx;
use nanoglia_core::{ErrorCode, FullyConnectedOptions};

fn options(activation: Activation, asymmetric: bool) -> OpOptions<'static> {
    OpOptions::FullyConnected(FullyConnectedOptions {
        activation,
        default_weights_format: true,
        keep_num_dims: false,
        asymmetric_quantize_inputs: asymmetric,
    })
}

/// A `[batches, depth] x [units, depth]` hybrid layer. `scales` and `zero_points` describe the
/// weights (`axis` 0 for per-channel scales).
fn hybrid_op(
    weights: &[i8],
    units: i32,
    depth: i32,
    batches: i32,
    (scales, zero_points, axis): (&[f32], &[i64], i32),
    bias: Option<&[f32]>,
    options: OpOptions<'static>,
) -> OpDesc<'static, 'static> {
    let weights = konst(
        qc(
            t(1, DataType::I8, &[units, depth]),
            scales,
            zero_points,
            axis,
        ),
        weights,
    );
    let bias = bias.map(|b| konst(t(2, DataType::F32, &[units]), b));
    op(
        BuiltinOp::FULLY_CONNECTED,
        options,
        &[
            Some(t(0, DataType::F32, &[batches, depth])),
            Some(weights),
            bias,
        ],
        &[t(3, DataType::F32, &[batches, units])],
    )
}

/// Two output channels of depth four: the second is the negation of the first.
const WEIGHTS: [i8; 8] = [1, 2, 3, 4, -1, -2, -3, -4];

#[test]
fn symmetric_input_rounds_half_away_from_zero() {
    // The largest magnitude is 127, so the scaling factor is 1 and the quantized row is the row
    // rounded half away from zero: [127, 0, -64, 32] (-63.5 and 31.5 are ties).
    let op = hybrid_op(
        &WEIGHTS,
        2,
        4,
        1,
        (&[0.5], &[0], 0),
        Some(&[1.0, -2.0]),
        options(Activation::None, false),
    );
    assert_eq!(select(&op).unwrap().name(), "rust/fully_connected_hybrid");
    let out = run1::<f32>(&op, &[buf(&[127.0f32, 0.0, -63.5, 31.5])]);
    // 1 * 127 + 3 * -64 + 4 * 32 = 63, scaled by 0.5.
    assert_bits(&out, &[1.0 + 31.5, -2.0 - 31.5]);
}

#[test]
fn per_channel_scales_multiply_each_output() {
    let op = hybrid_op(
        &WEIGHTS,
        2,
        4,
        1,
        (&[0.5, 0.25], &[0, 0], 0),
        None,
        options(Activation::None, false),
    );
    let out = run1::<f32>(&op, &[buf(&[127.0f32, 0.0, -63.5, 31.5])]);
    assert_bits(&out, &[31.5, -15.75]);
}

#[test]
fn asymmetric_input_uses_a_zero_point() {
    // The row spans [0, 255]: the scaling factor is 1 and the zero point -128. The quantized row
    // is [-128, 127, -28, -127] (100.5 is a tie), the weights sum to 4, so the dot product is
    // -156 - 4 * -128 = 356 = 0 + 255 + 100 + 1.
    let op = hybrid_op(
        &[1, 1, 1, 1],
        1,
        4,
        1,
        (&[1.0], &[0], 0),
        None,
        options(Activation::None, true),
    );
    let out = run1::<f32>(&op, &[buf(&[0.0f32, 255.0, 100.5, 1.0])]);
    assert_bits(&out, &[356.0]);
}

#[test]
fn an_all_negative_asymmetric_row_has_zero_point_127() {
    // The range is [-255, 0]: the scaling factor is 1 and the zero point 127. The quantized row
    // is [-128, 27, 126, 72], and the products of the zero point cancel: the result is the dot
    // product of the float row.
    let op = hybrid_op(
        &[1, 2, 3, 4],
        1,
        4,
        1,
        (&[1.0], &[0], 0),
        None,
        options(Activation::None, true),
    );
    let out = run1::<f32>(&op, &[buf(&[-255.0f32, -100.0, -1.0, -55.0])]);
    assert_bits(&out, &[-255.0 - 200.0 - 3.0 - 220.0]);
}

#[test]
fn a_weight_of_minus_128_keeps_its_sign() {
    // LiteRT's portable result. 40 columns: more than one block of a vectorized loop.
    for (asymmetric, input) in [(false, -127.0f32), (true, -255.0)] {
        let op = hybrid_op(
            &[-128; 40],
            1,
            40,
            1,
            (&[1.0], &[0], 0),
            None,
            options(Activation::None, asymmetric),
        );
        let out = run1::<f32>(&op, &[buf(&[input; 40])]);
        assert_bits(&out, &[40.0 * -128.0 * input]);
    }
}

#[test]
fn a_nan_bias_follows_the_activation_of_litert() {
    // `std::max(lo, std::min(x, hi))`: a NaN gives the lower bound. Without an activation LiteRT
    // does not change the value.
    for (activation, expected) in [
        (Activation::Relu, Some(0.0f32)),
        (Activation::Relu6, Some(0.0)),
        (Activation::ReluN1To1, Some(-1.0)),
        (Activation::None, None),
    ] {
        let op = hybrid_op(
            &WEIGHTS,
            2,
            4,
            1,
            (&[0.5], &[0], 0),
            Some(&[f32::NAN; 2]),
            options(activation, false),
        );
        // A zero input takes the early return, the other the dot products.
        for input in [[0.0f32; 4], [1.0, 0.0, 0.0, 0.0]] {
            let out = run1::<f32>(&op, &[buf(&input)]);
            match expected {
                Some(value) => assert_bits(&out, &[value; 2]),
                None => assert!(out.iter().all(|y| y.is_nan())),
            }
        }
    }
}

#[test]
fn sizes_that_do_not_fit_are_refused() {
    let none = options(Activation::None, false);
    // 65536 rows of 65537 values: 65536 more than 2^32, which a 32-bit product wraps to the
    // number of values of the input. Only a 32-bit target, such as the wasm32-wasip1 CI job,
    // tests the fix: a 64-bit product does not wrap, so the old check also refuses this shape.
    let weights = konst(
        qc(t(1, DataType::I8, &[1, 65537]), &[1.0], &[0], 0),
        &vec![0i8; 65537],
    );
    let hybrid = op(
        BuiltinOp::FULLY_CONNECTED,
        none,
        &[Some(t(0, DataType::F32, &[65536])), Some(weights)],
        &[t(2, DataType::F32, &[65536, 1])],
    );
    assert!(select(&hybrid).is_none());
    let float = op(
        BuiltinOp::FULLY_CONNECTED,
        none,
        &[
            Some(t(0, DataType::F32, &[65536])),
            Some(t(1, DataType::F32, &[1, 65537])),
        ],
        &[t(2, DataType::F32, &[65536, 1])],
    );
    assert!(select(&float).is_none());
    // Constant weights with fewer than `units * depth` values.
    for (dtype, data) in [(DataType::I8, 7), (DataType::F32, 28)] {
        let mut weights = qc(t(1, dtype, &[2, 4]), &[1.0], &[0], 0);
        weights.data = Some(&buf(&[0u8; 32])[..data]);
        let short = op(
            BuiltinOp::FULLY_CONNECTED,
            none,
            &[Some(t(0, DataType::F32, &[1, 4])), Some(weights)],
            &[t(2, DataType::F32, &[1, 2])],
        );
        assert!(select(&short).is_none());
    }
}

#[test]
fn rows_are_quantized_one_by_one() {
    // A second row with a different range does not change the first.
    let op = hybrid_op(
        &WEIGHTS,
        2,
        4,
        2,
        (&[0.5], &[0], 0),
        None,
        options(Activation::None, false),
    );
    let out = run1::<f32>(
        &op,
        &[buf(&[
            127.0f32, 0.0, -63.5, 31.5, 2.0, 0.0, 0.0, 0.0, // range 2: scaling factor 2 / 127
        ])],
    );
    let factor = 2.0f32 / 127.0;
    // The second row quantizes to [127, 0, 0, 0]: the dot products are 127 and -127.
    assert_bits(
        &out,
        &[31.5, -31.5, 127.0 * (factor * 0.5), -127.0 * (factor * 0.5)],
    );
}

#[test]
fn a_zero_input_gives_the_bias_and_the_activation() {
    let zero = buf(&[0.0f32; 8]);
    let bias = [1.0, -2.0];
    for asymmetric in [false, true] {
        let op = hybrid_op(
            &WEIGHTS,
            2,
            4,
            2,
            (&[0.5], &[0], 0),
            Some(&bias),
            options(Activation::Relu, asymmetric),
        );
        assert_bits(&run1::<f32>(&op, &[zero]), &[1.0, 0.0, 1.0, 0.0]);
    }
}

#[test]
fn the_activation_clamps_the_result() {
    for (activation, expected) in [
        (Activation::Relu, [31.5, 0.0]),
        (Activation::Relu6, [6.0, 0.0]),
        (Activation::ReluN1To1, [1.0, -1.0]),
    ] {
        let op = hybrid_op(
            &WEIGHTS,
            2,
            4,
            1,
            (&[0.5], &[0], 0),
            None,
            options(activation, false),
        );
        let out = run1::<f32>(&op, &[buf(&[127.0f32, 0.0, -63.5, 31.5])]);
        assert_bits(&out, &expected);
    }
}

#[test]
fn the_plan_holds_one_input_row_and_the_scales_of_a_per_channel_layer() {
    let plan = |scales: &[f32], zero_points: &[i64]| {
        let op = hybrid_op(
            &WEIGHTS,
            2,
            4,
            3,
            (scales, zero_points, 0),
            None,
            options(Activation::None, false),
        );
        select(&op).unwrap().plan(&op).unwrap()
    };
    // Nine 4-byte fields; the scratch buffer holds one quantized row (`depth` bytes).
    let per_tensor = plan(&[0.5], &[0]);
    assert_eq!((per_tensor.persistent, per_tensor.scratch), (36, 4));
    let per_channel = plan(&[0.5, 0.25], &[0, 0]);
    assert_eq!(
        (per_channel.persistent, per_channel.scratch),
        (36 + 2 * 4, 4)
    );
}

#[test]
fn what_the_kernel_refuses() {
    let layer = |quantization: (&[f32], &[i64], i32), options| {
        hybrid_op(&WEIGHTS, 2, 4, 1, quantization, None, options)
    };
    let none = options(Activation::None, false);
    assert!(select(&layer((&[0.5], &[0], 0), none)).is_some());
    assert!(select(&layer((&[0.5, 0.25], &[0, 0], 0), none)).is_some());
    // LiteRT ignores the zero point of hybrid weights: no defined result.
    assert!(select(&layer((&[0.5], &[3], 0), none)).is_none());
    assert!(select(&layer((&[0.5, 0.25], &[0, 1], 0), none)).is_none());
    // Scales that are negative or not finite, or that do not match the output channels.
    assert!(select(&layer((&[-0.5], &[0], 0), none)).is_none());
    assert!(select(&layer((&[f32::NAN], &[0], 0), none)).is_none());
    assert!(select(&layer((&[f32::INFINITY, 0.5], &[0, 0], 0), none)).is_none());
    assert!(select(&layer((&[0.5, 0.5, 0.5], &[0, 0, 0], 0), none)).is_none());
    // Per-channel scales along the wrong axis.
    assert!(select(&layer((&[0.5, 0.25], &[0, 0], 1), none)).is_none());
    // Weights without quantization parameters.
    assert!(select(&layer((&[], &[], 0), none)).is_none());
    // Activations that LiteRT does not fuse into the float32 kernel here.
    assert!(select(&layer((&[0.5], &[0], 0), options(Activation::Tanh, false))).is_none());
    // An int32 bias belongs to the int8 kernels.
    let mut int32_bias = layer((&[0.5], &[0], 0), none);
    let bias = konst(t(2, DataType::I32, &[2]), &[0i32; 2]);
    int32_bias.inputs =
        Box::leak(vec![int32_bias.inputs[0], int32_bias.inputs[1], Some(bias)].into_boxed_slice());
    assert!(select(&int32_bias).is_none());
    // The shuffled weights format.
    let shuffled = OpOptions::FullyConnected(FullyConnectedOptions {
        activation: Activation::None,
        default_weights_format: false,
        keep_num_dims: false,
        asymmetric_quantize_inputs: false,
    });
    assert!(select(&layer((&[0.5], &[0], 0), shuffled)).is_none());
}

#[test]
fn eval_rejects_a_scratch_buffer_that_is_too_short() {
    let op = hybrid_op(
        &WEIGHTS,
        2,
        4,
        1,
        (&[0.5], &[0], 0),
        None,
        options(Activation::None, false),
    );
    let kernel = select(&op).unwrap();
    let plan = kernel.plan(&op).unwrap();
    let persist = zeroed(plan.persistent);
    kernel.prepare(&op, persist).unwrap();
    let input = buf(&[1.0f32, 2.0, 3.0, 4.0]);
    let weights = op.inputs[1].unwrap().data.unwrap();
    let inputs: [&[u8]; 2] = [input, weights];
    let output = zeroed(8);
    let mut outputs: [&mut [u8]; 1] = [&mut output[..]];
    let scratch = zeroed(plan.scratch - 1);
    let mut ctx = EvalCtx {
        inputs: &inputs,
        outputs: &mut outputs,
        persist,
        scratch,
        in_place: None,
    };
    assert_eq!(
        kernel.eval(&mut ctx).unwrap_err().code,
        ErrorCode::InvalidArgument
    );
}
