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

/// The `BuiltinOptions` union type carried by `op`, for the operators whose options are decoded.
pub(crate) fn expected_type(op: BuiltinOp) -> Option<u8> {
    Some(match op {
        BuiltinOp::CONV_2D => ty::CONV_2D,
        BuiltinOp::DEPTHWISE_CONV_2D => ty::DEPTHWISE_CONV_2D,
        BuiltinOp::FULLY_CONNECTED => ty::FULLY_CONNECTED,
        BuiltinOp::AVERAGE_POOL_2D | BuiltinOp::MAX_POOL_2D => ty::POOL_2D,
        BuiltinOp::ADD => ty::ADD,
        BuiltinOp::SUB => ty::SUB,
        BuiltinOp::MUL => ty::MUL,
        BuiltinOp::DIV => ty::DIV,
        BuiltinOp::SOFTMAX => ty::SOFTMAX,
        BuiltinOp::CONCATENATION => ty::CONCATENATION,
        BuiltinOp::MEAN
        | BuiltinOp::SUM
        | BuiltinOp::REDUCE_MAX
        | BuiltinOp::REDUCE_MIN
        | BuiltinOp::REDUCE_PROD => ty::REDUCER,
        BuiltinOp::LEAKY_RELU => ty::LEAKY_RELU,
        BuiltinOp::SQUEEZE => ty::SQUEEZE,
        BuiltinOp::STRIDED_SLICE => ty::STRIDED_SLICE,
        BuiltinOp::GATHER => ty::GATHER,
        BuiltinOp::SPLIT => ty::SPLIT,
        BuiltinOp::SPLIT_V => ty::SPLIT_V,
        BuiltinOp::ARG_MAX => ty::ARG_MAX,
        BuiltinOp::ARG_MIN => ty::ARG_MIN,
        BuiltinOp::RESIZE_BILINEAR => ty::RESIZE_BILINEAR,
        BuiltinOp::RESIZE_NEAREST_NEIGHBOR => ty::RESIZE_NEAREST_NEIGHBOR,
        BuiltinOp::TRANSPOSE_CONV => ty::TRANSPOSE_CONV,
        BuiltinOp::PACK => ty::PACK,
        BuiltinOp::UNPACK => ty::UNPACK,
        BuiltinOp::SPACE_TO_DEPTH => ty::SPACE_TO_DEPTH,
        BuiltinOp::DEPTH_TO_SPACE => ty::DEPTH_TO_SPACE,
        BuiltinOp::L2_NORMALIZATION => ty::L2_NORM,
        BuiltinOp::BATCH_MATMUL => ty::BATCH_MAT_MUL,
        BuiltinOp::GELU => ty::GELU,
        _ => return None,
    })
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
    const BYTE: usize = 1;
    const INT: usize = 4;
    let scalars: &[(u16, usize)] = match ty {
        ty::CONV_2D => &[
            (conv_2d::PADDING, BYTE),
            (conv_2d::STRIDE_W, INT),
            (conv_2d::STRIDE_H, INT),
            (conv_2d::FUSED_ACTIVATION_FUNCTION, BYTE),
            (conv_2d::DILATION_W_FACTOR, INT),
            (conv_2d::DILATION_H_FACTOR, INT),
            (conv_2d::QUANTIZED_BIAS_TYPE, BYTE),
        ],
        ty::DEPTHWISE_CONV_2D => &[
            (depthwise_conv_2d::PADDING, BYTE),
            (depthwise_conv_2d::STRIDE_W, INT),
            (depthwise_conv_2d::STRIDE_H, INT),
            (depthwise_conv_2d::DEPTH_MULTIPLIER, INT),
            (depthwise_conv_2d::FUSED_ACTIVATION_FUNCTION, BYTE),
            (depthwise_conv_2d::DILATION_W_FACTOR, INT),
            (depthwise_conv_2d::DILATION_H_FACTOR, INT),
        ],
        ty::POOL_2D => &[
            (pool_2d::PADDING, BYTE),
            (pool_2d::STRIDE_W, INT),
            (pool_2d::STRIDE_H, INT),
            (pool_2d::FILTER_WIDTH, INT),
            (pool_2d::FILTER_HEIGHT, INT),
            (pool_2d::FUSED_ACTIVATION_FUNCTION, BYTE),
        ],
        ty::FULLY_CONNECTED => &[
            (fully_connected::FUSED_ACTIVATION_FUNCTION, BYTE),
            (fully_connected::WEIGHTS_FORMAT, BYTE),
            (fully_connected::KEEP_NUM_DIMS, BYTE),
            (fully_connected::ASYMMETRIC_QUANTIZE_INPUTS, BYTE),
            (fully_connected::QUANTIZED_BIAS_TYPE, BYTE),
        ],
        ty::SOFTMAX => &[(softmax::BETA, INT)],
        ty::CONCATENATION => &[
            (concatenation::AXIS, INT),
            (concatenation::FUSED_ACTIVATION_FUNCTION, BYTE),
        ],
        ty::ADD | ty::SUB => &[
            (elementwise::FUSED_ACTIVATION_FUNCTION, BYTE),
            (elementwise::POT_SCALE_INT16, BYTE),
        ],
        ty::MUL | ty::DIV => &[(elementwise::FUSED_ACTIVATION_FUNCTION, BYTE)],
        ty::REDUCER => &[(reducer::KEEP_DIMS, BYTE)],
        ty::LEAKY_RELU => &[(leaky_relu::ALPHA, INT)],
        ty::STRIDED_SLICE => &[
            (strided_slice::BEGIN_MASK, INT),
            (strided_slice::END_MASK, INT),
            (strided_slice::ELLIPSIS_MASK, INT),
            (strided_slice::NEW_AXIS_MASK, INT),
            (strided_slice::SHRINK_AXIS_MASK, INT),
            (strided_slice::OFFSET, BYTE),
        ],
        ty::GATHER => &[(gather::AXIS, INT), (gather::BATCH_DIMS, INT)],
        ty::SPLIT | ty::SPLIT_V => &[(split::NUM_SPLITS, INT)],
        ty::ARG_MAX | ty::ARG_MIN => &[(arg_min_max::OUTPUT_TYPE, BYTE)],
        ty::RESIZE_BILINEAR => &[
            (resize_bilinear::ALIGN_CORNERS, BYTE),
            (resize_bilinear::HALF_PIXEL_CENTERS, BYTE),
        ],
        ty::RESIZE_NEAREST_NEIGHBOR => &[
            (resize_nearest_neighbor::ALIGN_CORNERS, BYTE),
            (resize_nearest_neighbor::HALF_PIXEL_CENTERS, BYTE),
        ],
        ty::TRANSPOSE_CONV => &[
            (transpose_conv::PADDING, BYTE),
            (transpose_conv::STRIDE_W, INT),
            (transpose_conv::STRIDE_H, INT),
            (transpose_conv::FUSED_ACTIVATION_FUNCTION, BYTE),
            (transpose_conv::QUANTIZED_BIAS_TYPE, BYTE),
        ],
        ty::PACK => &[(pack::VALUES_COUNT, INT), (pack::AXIS, INT)],
        ty::UNPACK => &[(unpack::NUM, INT), (unpack::AXIS, INT)],
        ty::SPACE_TO_DEPTH | ty::DEPTH_TO_SPACE => &[(block_size::BLOCK_SIZE, INT)],
        ty::L2_NORM => &[(l2_norm::FUSED_ACTIVATION_FUNCTION, BYTE)],
        ty::BATCH_MAT_MUL => &[
            (batch_mat_mul::ADJ_X, BYTE),
            (batch_mat_mul::ADJ_Y, BYTE),
            (batch_mat_mul::ASYMMETRIC_QUANTIZE_INPUTS, BYTE),
        ],
        ty::GELU => &[(gelu::APPROXIMATE, BYTE)],
        _ => &[],
    };
    for &(id, size) in scalars {
        table.field(id, size)?;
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

/// Reads the fields of an options table, falling back to the schema defaults when the table or
/// a field is absent.
struct Fields<'m> {
    table: Option<Table<'m>>,
    /// The error returned for enum values nanoglia does not know.
    unsupported: Error,
}

impl<'m> Fields<'m> {
    // Not inlined: a firmware is smaller when this function stays out of its callers (measured
    // for `thumbv7em-none-eabihf` with `opt-level = "s"`).
    #[inline(never)]
    fn scalar<T: LeScalar>(&self, id: u16, default: T) -> FbResult<T> {
        match &self.table {
            Some(table) => table.scalar(id, default),
            None => Ok(default),
        }
    }

    fn flag(&self, id: u16) -> FbResult<bool> {
        Ok(self.scalar::<u8>(id, 0)? != 0)
    }

    fn padding(&self, id: u16) -> Result<Padding> {
        match self.scalar::<i8>(id, 0)? {
            0 => Ok(Padding::Same),
            1 => Ok(Padding::Valid),
            _ => Err(self.unsupported),
        }
    }

    fn activation(&self, id: u16) -> Result<Activation> {
        Activation::from_tflite(self.scalar(id, 0)?).ok_or(self.unsupported)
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
    let f = Fields {
        table,
        unsupported: Error::unsupported(Detail::UnsupportedOp {
            op_index,
            opcode: op.0,
        }),
    };
    Ok(match expected {
        ty::CONV_2D => OpOptions::Conv2D(Conv2DOptions {
            padding: f.padding(conv_2d::PADDING)?,
            stride_w: f.scalar(conv_2d::STRIDE_W, 0)?,
            stride_h: f.scalar(conv_2d::STRIDE_H, 0)?,
            dilation_w: f.scalar(conv_2d::DILATION_W_FACTOR, 1)?,
            dilation_h: f.scalar(conv_2d::DILATION_H_FACTOR, 1)?,
            activation: f.activation(conv_2d::FUSED_ACTIVATION_FUNCTION)?,
        }),
        ty::DEPTHWISE_CONV_2D => OpOptions::DepthwiseConv2D(DepthwiseConv2DOptions {
            padding: f.padding(depthwise_conv_2d::PADDING)?,
            stride_w: f.scalar(depthwise_conv_2d::STRIDE_W, 0)?,
            stride_h: f.scalar(depthwise_conv_2d::STRIDE_H, 0)?,
            depth_multiplier: f.scalar(depthwise_conv_2d::DEPTH_MULTIPLIER, 0)?,
            dilation_w: f.scalar(depthwise_conv_2d::DILATION_W_FACTOR, 1)?,
            dilation_h: f.scalar(depthwise_conv_2d::DILATION_H_FACTOR, 1)?,
            activation: f.activation(depthwise_conv_2d::FUSED_ACTIVATION_FUNCTION)?,
        }),
        ty::FULLY_CONNECTED => {
            // A non-standard quantization contract must be rejected by runtimes that do not
            // understand it (see the schema).
            if let Some(table) = &f.table {
                if !table.bytes(fully_connected::QUANT_SPEC)?.is_empty() {
                    return Err(f.unsupported);
                }
            }
            OpOptions::FullyConnected(FullyConnectedOptions {
                activation: f.activation(fully_connected::FUSED_ACTIVATION_FUNCTION)?,
                default_weights_format: match f.scalar::<i8>(fully_connected::WEIGHTS_FORMAT, 0)? {
                    0 => true,  // DEFAULT
                    1 => false, // SHUFFLED4x16INT8
                    _ => return Err(f.unsupported),
                },
                keep_num_dims: f.flag(fully_connected::KEEP_NUM_DIMS)?,
                asymmetric_quantize_inputs: f.flag(fully_connected::ASYMMETRIC_QUANTIZE_INPUTS)?,
            })
        }
        ty::POOL_2D => OpOptions::Pool2D(Pool2DOptions {
            padding: f.padding(pool_2d::PADDING)?,
            stride_w: f.scalar(pool_2d::STRIDE_W, 0)?,
            stride_h: f.scalar(pool_2d::STRIDE_H, 0)?,
            filter_w: f.scalar(pool_2d::FILTER_WIDTH, 0)?,
            filter_h: f.scalar(pool_2d::FILTER_HEIGHT, 0)?,
            activation: f.activation(pool_2d::FUSED_ACTIVATION_FUNCTION)?,
        }),
        ty::ADD | ty::SUB | ty::MUL | ty::DIV => OpOptions::Elementwise {
            activation: f.activation(elementwise::FUSED_ACTIVATION_FUNCTION)?,
        },
        ty::SOFTMAX => OpOptions::Softmax {
            beta: f.scalar(softmax::BETA, 0.0)?,
        },
        ty::CONCATENATION => OpOptions::Concatenation {
            axis: f.scalar(concatenation::AXIS, 0)?,
            activation: f.activation(concatenation::FUSED_ACTIVATION_FUNCTION)?,
        },
        ty::REDUCER => OpOptions::Reducer {
            keep_dims: f.flag(reducer::KEEP_DIMS)?,
        },
        ty::LEAKY_RELU => OpOptions::LeakyRelu {
            alpha: f.scalar(leaky_relu::ALPHA, 0.0)?,
        },
        ty::SQUEEZE => OpOptions::Squeeze {
            dims: match &f.table {
                Some(table) => table.slice(squeeze::SQUEEZE_DIMS)?,
                None => nanoglia_core::le::LeSlice::EMPTY,
            },
        },
        ty::STRIDED_SLICE => OpOptions::StridedSlice(StridedSliceOptions {
            begin_mask: f.scalar(strided_slice::BEGIN_MASK, 0)?,
            end_mask: f.scalar(strided_slice::END_MASK, 0)?,
            ellipsis_mask: f.scalar(strided_slice::ELLIPSIS_MASK, 0)?,
            new_axis_mask: f.scalar(strided_slice::NEW_AXIS_MASK, 0)?,
            shrink_axis_mask: f.scalar(strided_slice::SHRINK_AXIS_MASK, 0)?,
            offset: f.flag(strided_slice::OFFSET)?,
        }),
        ty::GATHER => OpOptions::Gather {
            axis: f.scalar(gather::AXIS, 0)?,
            batch_dims: f.scalar(gather::BATCH_DIMS, 0)?,
        },
        ty::SPLIT | ty::SPLIT_V => OpOptions::Split {
            num_splits: f.scalar(split::NUM_SPLITS, 0)?,
        },
        ty::ARG_MAX | ty::ARG_MIN => OpOptions::ArgMinMax {
            output_type: DataType::from_tflite(f.scalar(arg_min_max::OUTPUT_TYPE, 0)?)
                .ok_or(f.unsupported)?,
        },
        ty::RESIZE_BILINEAR => OpOptions::Resize {
            align_corners: f.flag(resize_bilinear::ALIGN_CORNERS)?,
            half_pixel_centers: f.flag(resize_bilinear::HALF_PIXEL_CENTERS)?,
        },
        ty::RESIZE_NEAREST_NEIGHBOR => OpOptions::Resize {
            align_corners: f.flag(resize_nearest_neighbor::ALIGN_CORNERS)?,
            half_pixel_centers: f.flag(resize_nearest_neighbor::HALF_PIXEL_CENTERS)?,
        },
        ty::TRANSPOSE_CONV => OpOptions::TransposeConv(TransposeConvOptions {
            padding: f.padding(transpose_conv::PADDING)?,
            stride_w: f.scalar(transpose_conv::STRIDE_W, 0)?,
            stride_h: f.scalar(transpose_conv::STRIDE_H, 0)?,
            activation: f.activation(transpose_conv::FUSED_ACTIVATION_FUNCTION)?,
        }),
        ty::PACK => OpOptions::Pack {
            values_count: f.scalar(pack::VALUES_COUNT, 0)?,
            axis: f.scalar(pack::AXIS, 0)?,
        },
        ty::UNPACK => OpOptions::Unpack {
            num: f.scalar(unpack::NUM, 0)?,
            axis: f.scalar(unpack::AXIS, 0)?,
        },
        ty::SPACE_TO_DEPTH | ty::DEPTH_TO_SPACE => OpOptions::BlockSize {
            block_size: f.scalar(block_size::BLOCK_SIZE, 0)?,
        },
        ty::L2_NORM => OpOptions::L2Norm {
            activation: f.activation(l2_norm::FUSED_ACTIVATION_FUNCTION)?,
        },
        ty::BATCH_MAT_MUL => OpOptions::BatchMatMul {
            adj_x: f.flag(batch_mat_mul::ADJ_X)?,
            adj_y: f.flag(batch_mat_mul::ADJ_Y)?,
            asymmetric_quantize_inputs: f.flag(batch_mat_mul::ASYMMETRIC_QUANTIZE_INPUTS)?,
        },
        ty::GELU => OpOptions::Gelu {
            approximate: f.flag(gelu::APPROXIMATE)?,
        },
        _ => OpOptions::None,
    })
}

/// Decodes the `builtin_options_2` of type `expected` stored in the `Operator` table `operator`.
///
/// Errors: [`Error::malformed`] if the options table is absent, has the type of another
/// operator or holds a negative subgraph index. The verifier rejects these models first.
fn decode_2<'m>(expected: u8, operator: &Table<'m>) -> FbResult<OpOptions<'m>> {
    let (actual, table) = operator.union(operator::BUILTIN_OPTIONS_2_TYPE)?;
    let table = match table {
        Some(table) if actual == expected => table,
        _ => return Err(Malformed(operator.pos())),
    };
    let index: i32 = table.scalar(stablehlo_composite::DECOMPOSITION_SUBGRAPH_INDEX, 0)?;
    Ok(OpOptions::Composite(CompositeOptions::new(
        table.str(stablehlo_composite::NAME)?.unwrap_or(""),
        usize::try_from(index).map_err(|_| Malformed(table.pos()))?,
        table.bytes(stablehlo_composite::COMPOSITE_ATTRIBUTES)?,
        table.scalar(stablehlo_composite::COMPOSITE_ATTRIBUTES_FORMAT, 0)?,
        table.scalar(stablehlo_composite::VERSION, 0)?,
    )))
}
