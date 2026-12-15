//! Decoding of the `builtin_options` and `builtin_options_2` of the operators nanoglia knows
//! into [`OpOptions`].

use nanoglia_core::le::LeScalar;
use nanoglia_core::{
    Activation, BuiltinOp, CompositeOptions, Conv2DOptions, DataType, DepthwiseConv2DOptions,
    Detail, Error, FullyConnectedOptions, OpOptions, Padding, Pool2DOptions, Result,
    StridedSliceOptions, TransposeConvOptions,
};

use crate::fb::{FbResult, Malformed, Table};
use crate::schema::{
    arg_min_max, builtin_options as ty, concatenation, conv_2d, depthwise_conv_2d, elementwise,
    fully_connected, gather, leaky_relu, operator, pool_2d, reducer, resize_bilinear,
    resize_nearest_neighbor, softmax, split, squeeze, strided_slice, transpose_conv,
};
use crate::schema::{batch_mat_mul, block_size, gelu, l2_norm, pack, unpack};
use crate::schema::{builtin_options_2 as ty2, stablehlo_composite};

const fn op_entry(op: BuiltinOp, ty: u8) -> (u8, u8) {
    assert!(op.0 >= 0 && op.0 <= u8::MAX as i32);
    (op.0 as u8, ty)
}

const EXPECTED_TYPES: &[(u8, u8)] = &[
    op_entry(BuiltinOp::CONV_2D, ty::CONV_2D),
    op_entry(BuiltinOp::DEPTHWISE_CONV_2D, ty::DEPTHWISE_CONV_2D),
    op_entry(BuiltinOp::FULLY_CONNECTED, ty::FULLY_CONNECTED),
    op_entry(BuiltinOp::AVERAGE_POOL_2D, ty::POOL_2D),
    op_entry(BuiltinOp::MAX_POOL_2D, ty::POOL_2D),
    op_entry(BuiltinOp::ADD, ty::ADD),
    op_entry(BuiltinOp::SUB, ty::SUB),
    op_entry(BuiltinOp::MUL, ty::MUL),
    op_entry(BuiltinOp::DIV, ty::DIV),
    op_entry(BuiltinOp::SOFTMAX, ty::SOFTMAX),
    op_entry(BuiltinOp::CONCATENATION, ty::CONCATENATION),
    op_entry(BuiltinOp::MEAN, ty::REDUCER),
    op_entry(BuiltinOp::SUM, ty::REDUCER),
    op_entry(BuiltinOp::REDUCE_MAX, ty::REDUCER),
    op_entry(BuiltinOp::REDUCE_MIN, ty::REDUCER),
    op_entry(BuiltinOp::REDUCE_PROD, ty::REDUCER),
    op_entry(BuiltinOp::LEAKY_RELU, ty::LEAKY_RELU),
    op_entry(BuiltinOp::SQUEEZE, ty::SQUEEZE),
    op_entry(BuiltinOp::STRIDED_SLICE, ty::STRIDED_SLICE),
    op_entry(BuiltinOp::GATHER, ty::GATHER),
    op_entry(BuiltinOp::SPLIT, ty::SPLIT),
    op_entry(BuiltinOp::SPLIT_V, ty::SPLIT_V),
    op_entry(BuiltinOp::ARG_MAX, ty::ARG_MAX),
    op_entry(BuiltinOp::ARG_MIN, ty::ARG_MIN),
    op_entry(BuiltinOp::RESIZE_BILINEAR, ty::RESIZE_BILINEAR),
    op_entry(
        BuiltinOp::RESIZE_NEAREST_NEIGHBOR,
        ty::RESIZE_NEAREST_NEIGHBOR,
    ),
    op_entry(BuiltinOp::TRANSPOSE_CONV, ty::TRANSPOSE_CONV),
    op_entry(BuiltinOp::PACK, ty::PACK),
    op_entry(BuiltinOp::UNPACK, ty::UNPACK),
    op_entry(BuiltinOp::SPACE_TO_DEPTH, ty::SPACE_TO_DEPTH),
    op_entry(BuiltinOp::DEPTH_TO_SPACE, ty::DEPTH_TO_SPACE),
    op_entry(BuiltinOp::L2_NORMALIZATION, ty::L2_NORM),
    op_entry(BuiltinOp::BATCH_MATMUL, ty::BATCH_MAT_MUL),
    op_entry(BuiltinOp::GELU, ty::GELU),
];

/// The `BuiltinOptions` union type carried by `op`, for the operators whose options are decoded.
pub(crate) fn expected_type(op: BuiltinOp) -> Option<u8> {
    let code = u8::try_from(op.0).ok()?;
    for &(entry, ty) in EXPECTED_TYPES {
        if entry == code {
            return Some(ty);
        }
    }
    None
}

/// The `BuiltinOptions2` union type carried by `op`, for the operators whose options are decoded.
pub(crate) fn expected_type_2(op: BuiltinOp) -> Option<u8> {
    match op {
        BuiltinOp::STABLEHLO_COMPOSITE => Some(ty2::STABLEHLO_COMPOSITE),
        _ => None,
    }
}

/// Checks the fields of fixed size `decode` reads from an options table of `BuiltinOptions2`
/// union type `ty`, and returns the decomposition subgraph index of composite options.
///
/// Only reads a fixed amount of data. The caller checks the name of composite options as a
/// string, with a cost against its work budget, because operators can share one long name. The
/// caller also checks that the index is a subgraph of the model. Tables of other types are only
/// checked as tables by the caller: nanoglia never reads them.
pub(crate) fn verify_2(ty: u8, table: &Table<'_>) -> FbResult<Option<i32>> {
    if ty != ty2::STABLEHLO_COMPOSITE {
        return Ok(None);
    }
    table.bytes(stablehlo_composite::COMPOSITE_ATTRIBUTES)?;
    table.scalar::<i8>(stablehlo_composite::COMPOSITE_ATTRIBUTES_FORMAT, 0)?;
    table.scalar::<i32>(stablehlo_composite::VERSION, 0)?;
    table
        .scalar(stablehlo_composite::DECOMPOSITION_SUBGRAPH_INDEX, 0)
        .map(Some)
}

/// Checks that the fields `decode` reads from an options table of union type `ty` are in bounds.
///
/// Tables of other types are only checked as tables by the caller: nanoglia never reads them.
pub(crate) fn verify(ty: u8, table: &Table<'_>) -> FbResult<()> {
    const BYTE: u8 = 1;
    const INT: u8 = 4;
    const fn f(id: u16, size: u8) -> (u8, u8) {
        assert!(id <= u8::MAX as u16);
        (id as u8, size)
    }
    let scalars: &[(u8, u8)] = match ty {
        ty::CONV_2D => &[
            f(conv_2d::PADDING, BYTE),
            f(conv_2d::STRIDE_W, INT),
            f(conv_2d::STRIDE_H, INT),
            f(conv_2d::FUSED_ACTIVATION_FUNCTION, BYTE),
            f(conv_2d::DILATION_W_FACTOR, INT),
            f(conv_2d::DILATION_H_FACTOR, INT),
            f(conv_2d::QUANTIZED_BIAS_TYPE, BYTE),
        ],
        ty::DEPTHWISE_CONV_2D => &[
            f(depthwise_conv_2d::PADDING, BYTE),
            f(depthwise_conv_2d::STRIDE_W, INT),
            f(depthwise_conv_2d::STRIDE_H, INT),
            f(depthwise_conv_2d::DEPTH_MULTIPLIER, INT),
            f(depthwise_conv_2d::FUSED_ACTIVATION_FUNCTION, BYTE),
            f(depthwise_conv_2d::DILATION_W_FACTOR, INT),
            f(depthwise_conv_2d::DILATION_H_FACTOR, INT),
        ],
        ty::POOL_2D => &[
            f(pool_2d::PADDING, BYTE),
            f(pool_2d::STRIDE_W, INT),
            f(pool_2d::STRIDE_H, INT),
            f(pool_2d::FILTER_WIDTH, INT),
            f(pool_2d::FILTER_HEIGHT, INT),
            f(pool_2d::FUSED_ACTIVATION_FUNCTION, BYTE),
        ],
        ty::FULLY_CONNECTED => &[
            f(fully_connected::FUSED_ACTIVATION_FUNCTION, BYTE),
            f(fully_connected::WEIGHTS_FORMAT, BYTE),
            f(fully_connected::KEEP_NUM_DIMS, BYTE),
            f(fully_connected::ASYMMETRIC_QUANTIZE_INPUTS, BYTE),
            f(fully_connected::QUANTIZED_BIAS_TYPE, BYTE),
        ],
        ty::SOFTMAX => &[f(softmax::BETA, INT)],
        ty::CONCATENATION => &[
            f(concatenation::AXIS, INT),
            f(concatenation::FUSED_ACTIVATION_FUNCTION, BYTE),
        ],
        ty::ADD | ty::SUB => &[
            f(elementwise::FUSED_ACTIVATION_FUNCTION, BYTE),
            f(elementwise::POT_SCALE_INT16, BYTE),
        ],
        ty::MUL | ty::DIV => &[f(elementwise::FUSED_ACTIVATION_FUNCTION, BYTE)],
        ty::REDUCER => &[f(reducer::KEEP_DIMS, BYTE)],
        ty::LEAKY_RELU => &[f(leaky_relu::ALPHA, INT)],
        ty::STRIDED_SLICE => &[
            f(strided_slice::BEGIN_MASK, INT),
            f(strided_slice::END_MASK, INT),
            f(strided_slice::ELLIPSIS_MASK, INT),
            f(strided_slice::NEW_AXIS_MASK, INT),
            f(strided_slice::SHRINK_AXIS_MASK, INT),
            f(strided_slice::OFFSET, BYTE),
        ],
        ty::GATHER => &[f(gather::AXIS, INT), f(gather::BATCH_DIMS, INT)],
        ty::SPLIT | ty::SPLIT_V => &[f(split::NUM_SPLITS, INT)],
        ty::ARG_MAX | ty::ARG_MIN => &[f(arg_min_max::OUTPUT_TYPE, BYTE)],
        ty::RESIZE_BILINEAR => &[
            f(resize_bilinear::ALIGN_CORNERS, BYTE),
            f(resize_bilinear::HALF_PIXEL_CENTERS, BYTE),
        ],
        ty::RESIZE_NEAREST_NEIGHBOR => &[
            f(resize_nearest_neighbor::ALIGN_CORNERS, BYTE),
            f(resize_nearest_neighbor::HALF_PIXEL_CENTERS, BYTE),
        ],
        ty::TRANSPOSE_CONV => &[
            f(transpose_conv::PADDING, BYTE),
            f(transpose_conv::STRIDE_W, INT),
            f(transpose_conv::STRIDE_H, INT),
            f(transpose_conv::FUSED_ACTIVATION_FUNCTION, BYTE),
            f(transpose_conv::QUANTIZED_BIAS_TYPE, BYTE),
        ],
        ty::PACK => &[f(pack::VALUES_COUNT, INT), f(pack::AXIS, INT)],
        ty::UNPACK => &[f(unpack::NUM, INT), f(unpack::AXIS, INT)],
        ty::SPACE_TO_DEPTH | ty::DEPTH_TO_SPACE => &[f(block_size::BLOCK_SIZE, INT)],
        ty::L2_NORM => &[f(l2_norm::FUSED_ACTIVATION_FUNCTION, BYTE)],
        ty::BATCH_MAT_MUL => &[
            f(batch_mat_mul::ADJ_X, BYTE),
            f(batch_mat_mul::ADJ_Y, BYTE),
            f(batch_mat_mul::ASYMMETRIC_QUANTIZE_INPUTS, BYTE),
        ],
        ty::GELU => &[f(gelu::APPROXIMATE, BYTE)],
        _ => &[],
    };
    for &(id, size) in scalars {
        table.field(u16::from(id), usize::from(size))?;
    }
    match ty {
        ty::FULLY_CONNECTED => {
            table.bytes(fully_connected::QUANT_SPEC)?;
        }
        ty::SQUEEZE => {
            table.slice::<i32>(squeeze::SQUEEZE_DIMS)?;
        }
        _ => {}
    }
    Ok(())
}

/// Error recorded while decoding the fields of an options table.
#[derive(Clone, Copy)]
enum FieldError {
    Malformed(usize),
    Unsupported,
}

/// Reads the fields of an options table, falling back to the schema defaults when the table or
/// a field is absent. Records the first error so callers check once after decoding all fields.
struct Fields<'m> {
    table: Option<Table<'m>>,
    error: Option<FieldError>,
}

impl<'m> Fields<'m> {
    fn set_unsupported(&mut self) {
        if self.error.is_none() {
            self.error = Some(FieldError::Unsupported);
        }
    }

    // Not inlined: a firmware is smaller when this function stays out of its callers (measured
    // for `thumbv7em-none-eabihf` with `opt-level = "s"`).
    #[inline(never)]
    fn scalar<T: LeScalar>(&mut self, id: u16, default: T) -> T {
        if self.error.is_some() {
            return default;
        }
        match &self.table {
            Some(table) => match table.scalar(id, default) {
                Ok(value) => value,
                Err(Malformed(pos)) => {
                    self.error = Some(FieldError::Malformed(pos));
                    default
                }
            },
            None => default,
        }
    }

    #[inline(never)]
    fn i32(&mut self, id: u16) -> i32 {
        self.i32_or(id, 0)
    }

    #[inline(never)]
    fn i32_or(&mut self, id: u16, default: i32) -> i32 {
        self.scalar(id, default)
    }

    fn f32(&mut self, id: u16) -> f32 {
        f32::from_bits(self.i32(id) as u32)
    }

    #[inline(never)]
    fn i8(&mut self, id: u16) -> i8 {
        self.scalar(id, 0)
    }

    fn flag(&mut self, id: u16) -> bool {
        self.i8(id) != 0
    }

    #[inline(never)]
    fn padding(&mut self, id: u16) -> Padding {
        match self.i8(id) {
            0 => Padding::Same,
            1 => Padding::Valid,
            _ => {
                self.set_unsupported();
                Padding::Same
            }
        }
    }

    #[inline(never)]
    fn activation(&mut self, id: u16) -> Activation {
        match Activation::from_tflite(self.i8(id)) {
            Some(activation) => activation,
            None => {
                self.set_unsupported();
                Activation::None
            }
        }
    }
}

/// Decodes the options of the builtin operator `op` stored in the `Operator` table `operator`.
///
/// Errors: [`Error::malformed`] if the options table has the type of another operator,
/// [`Detail::UnsupportedOp`] for enum values or fields nanoglia does not know.
pub(crate) fn decode<'m>(
    op: BuiltinOp,
    operator: &Table<'m>,
    op_index: u32,
) -> Result<OpOptions<'m>> {
    if let Some(expected) = expected_type_2(op) {
        return Ok(decode_2(expected, operator)?);
    }
    let Some(expected) = expected_type(op) else {
        return Ok(OpOptions::None);
    };
    let (actual, value) = operator.union(operator::BUILTIN_OPTIONS_TYPE)?;
    let table = match actual {
        0 => None,
        actual if actual == expected => value,
        _ => return Err(Error::malformed(operator.pos())),
    };
    let mut f = Fields { table, error: None };
    let options = match expected {
        ty::CONV_2D => OpOptions::Conv2D(Conv2DOptions {
            padding: f.padding(conv_2d::PADDING),
            stride_w: f.i32(conv_2d::STRIDE_W),
            stride_h: f.i32(conv_2d::STRIDE_H),
            dilation_w: f.i32_or(conv_2d::DILATION_W_FACTOR, 1),
            dilation_h: f.i32_or(conv_2d::DILATION_H_FACTOR, 1),
            activation: f.activation(conv_2d::FUSED_ACTIVATION_FUNCTION),
        }),
        ty::DEPTHWISE_CONV_2D => OpOptions::DepthwiseConv2D(DepthwiseConv2DOptions {
            padding: f.padding(depthwise_conv_2d::PADDING),
            stride_w: f.i32(depthwise_conv_2d::STRIDE_W),
            stride_h: f.i32(depthwise_conv_2d::STRIDE_H),
            depth_multiplier: f.i32(depthwise_conv_2d::DEPTH_MULTIPLIER),
            dilation_w: f.i32_or(depthwise_conv_2d::DILATION_W_FACTOR, 1),
            dilation_h: f.i32_or(depthwise_conv_2d::DILATION_H_FACTOR, 1),
            activation: f.activation(depthwise_conv_2d::FUSED_ACTIVATION_FUNCTION),
        }),
        ty::FULLY_CONNECTED => {
            // A non-standard quantization contract must be rejected by runtimes that do not
            // understand it (see the schema).
            if let Some(table) = &f.table {
                if !table.bytes(fully_connected::QUANT_SPEC)?.is_empty() {
                    f.set_unsupported();
                }
            }
            let activation = f.activation(fully_connected::FUSED_ACTIVATION_FUNCTION);
            let default_weights_format = match f.i8(fully_connected::WEIGHTS_FORMAT) {
                0 => true,  // DEFAULT
                1 => false, // SHUFFLED4x16INT8
                _ => {
                    f.set_unsupported();
                    true
                }
            };
            OpOptions::FullyConnected(FullyConnectedOptions {
                activation,
                default_weights_format,
                keep_num_dims: f.flag(fully_connected::KEEP_NUM_DIMS),
                asymmetric_quantize_inputs: f.flag(fully_connected::ASYMMETRIC_QUANTIZE_INPUTS),
            })
        }
        ty::POOL_2D => OpOptions::Pool2D(Pool2DOptions {
            padding: f.padding(pool_2d::PADDING),
            stride_w: f.i32(pool_2d::STRIDE_W),
            stride_h: f.i32(pool_2d::STRIDE_H),
            filter_w: f.i32(pool_2d::FILTER_WIDTH),
            filter_h: f.i32(pool_2d::FILTER_HEIGHT),
            activation: f.activation(pool_2d::FUSED_ACTIVATION_FUNCTION),
        }),
        ty::ADD | ty::SUB | ty::MUL | ty::DIV => OpOptions::Elementwise {
            activation: f.activation(elementwise::FUSED_ACTIVATION_FUNCTION),
        },
        ty::SOFTMAX => OpOptions::Softmax {
            beta: f.f32(softmax::BETA),
        },
        ty::CONCATENATION => OpOptions::Concatenation {
            axis: f.i32(concatenation::AXIS),
            activation: f.activation(concatenation::FUSED_ACTIVATION_FUNCTION),
        },
        ty::REDUCER => OpOptions::Reducer {
            keep_dims: f.flag(reducer::KEEP_DIMS),
        },
        ty::LEAKY_RELU => OpOptions::LeakyRelu {
            alpha: f.f32(leaky_relu::ALPHA),
        },
        ty::SQUEEZE => OpOptions::Squeeze {
            dims: match &f.table {
                Some(table) => table.slice(squeeze::SQUEEZE_DIMS)?,
                None => nanoglia_core::le::LeSlice::EMPTY,
            },
        },
        ty::STRIDED_SLICE => OpOptions::StridedSlice(StridedSliceOptions {
            begin_mask: f.i32(strided_slice::BEGIN_MASK),
            end_mask: f.i32(strided_slice::END_MASK),
            ellipsis_mask: f.i32(strided_slice::ELLIPSIS_MASK),
            new_axis_mask: f.i32(strided_slice::NEW_AXIS_MASK),
            shrink_axis_mask: f.i32(strided_slice::SHRINK_AXIS_MASK),
            offset: f.flag(strided_slice::OFFSET),
        }),
        ty::GATHER => OpOptions::Gather {
            axis: f.i32(gather::AXIS),
            batch_dims: f.i32(gather::BATCH_DIMS),
        },
        ty::SPLIT | ty::SPLIT_V => OpOptions::Split {
            num_splits: f.i32(split::NUM_SPLITS),
        },
        ty::ARG_MAX | ty::ARG_MIN => {
            let output_type = match DataType::from_tflite(f.i8(arg_min_max::OUTPUT_TYPE)) {
                Some(dtype) => dtype,
                None => {
                    f.set_unsupported();
                    DataType::F32
                }
            };
            OpOptions::ArgMinMax { output_type }
        }
        ty::RESIZE_BILINEAR => OpOptions::Resize {
            align_corners: f.flag(resize_bilinear::ALIGN_CORNERS),
            half_pixel_centers: f.flag(resize_bilinear::HALF_PIXEL_CENTERS),
        },
        ty::RESIZE_NEAREST_NEIGHBOR => OpOptions::Resize {
            align_corners: f.flag(resize_nearest_neighbor::ALIGN_CORNERS),
            half_pixel_centers: f.flag(resize_nearest_neighbor::HALF_PIXEL_CENTERS),
        },
        ty::TRANSPOSE_CONV => OpOptions::TransposeConv(TransposeConvOptions {
            padding: f.padding(transpose_conv::PADDING),
            stride_w: f.i32(transpose_conv::STRIDE_W),
            stride_h: f.i32(transpose_conv::STRIDE_H),
            activation: f.activation(transpose_conv::FUSED_ACTIVATION_FUNCTION),
        }),
        ty::PACK => OpOptions::Pack {
            values_count: f.i32(pack::VALUES_COUNT),
            axis: f.i32(pack::AXIS),
        },
        ty::UNPACK => OpOptions::Unpack {
            num: f.i32(unpack::NUM),
            axis: f.i32(unpack::AXIS),
        },
        ty::SPACE_TO_DEPTH | ty::DEPTH_TO_SPACE => OpOptions::BlockSize {
            block_size: f.i32(block_size::BLOCK_SIZE),
        },
        ty::L2_NORM => OpOptions::L2Norm {
            activation: f.activation(l2_norm::FUSED_ACTIVATION_FUNCTION),
        },
        ty::BATCH_MAT_MUL => OpOptions::BatchMatMul {
            adj_x: f.flag(batch_mat_mul::ADJ_X),
            adj_y: f.flag(batch_mat_mul::ADJ_Y),
            asymmetric_quantize_inputs: f.flag(batch_mat_mul::ASYMMETRIC_QUANTIZE_INPUTS),
        },
        ty::GELU => OpOptions::Gelu {
            approximate: f.flag(gelu::APPROXIMATE),
        },
        _ => OpOptions::None,
    };
    match f.error {
        None => Ok(options),
        Some(FieldError::Malformed(pos)) => Err(Error::malformed(pos)),
        Some(FieldError::Unsupported) => Err(Error::unsupported(Detail::UnsupportedOp {
            op_index,
            opcode: op.0,
        })),
    }
}

/// Decodes the `builtin_options_2` of type `expected` stored in the `Operator` table `operator`.
///
/// Errors: [`Error::malformed`] if the options table is absent, has the type of another
/// operator or holds a negative subgraph index. The verifier rejects these models first.
fn decode_2<'m>(expected: u8, operator: &Table<'m>) -> FbResult<OpOptions<'m>> {
    let (actual, table) = operator.union(operator::BUILTIN_OPTIONS_2_TYPE)?;
    let table = table
        .filter(|_| actual == expected)
        .ok_or(Malformed(operator.pos()))?;
    let index: i32 = table.scalar(stablehlo_composite::DECOMPOSITION_SUBGRAPH_INDEX, 0)?;
    Ok(OpOptions::Composite(CompositeOptions::new(
        table.str(stablehlo_composite::NAME)?.unwrap_or(""),
        usize::try_from(index).map_err(|_| Malformed(table.pos()))?,
        table.bytes(stablehlo_composite::COMPOSITE_ATTRIBUTES)?,
        table.scalar(stablehlo_composite::COMPOSITE_ATTRIBUTES_FORMAT, 0)?,
        table.scalar(stablehlo_composite::VERSION, 0)?,
    )))
}
