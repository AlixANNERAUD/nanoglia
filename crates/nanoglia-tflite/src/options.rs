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

/// An entry of `EXPECTED_TYPES`. Macros, not functions: a table built by constant evaluation has
/// no code to run, so its helpers must not be code either.
macro_rules! op_entry {
    ($op:expr, $ty:expr $(,)?) => {{
        assert!($op.0 >= 0 && $op.0 <= u8::MAX as i32);
        ($op.0 as u8, $ty)
    }};
}

const EXPECTED_TYPES: &[(u8, u8)] = &[
    op_entry!(BuiltinOp::CONV_2D, ty::CONV_2D),
    op_entry!(BuiltinOp::DEPTHWISE_CONV_2D, ty::DEPTHWISE_CONV_2D),
    op_entry!(BuiltinOp::FULLY_CONNECTED, ty::FULLY_CONNECTED),
    op_entry!(BuiltinOp::AVERAGE_POOL_2D, ty::POOL_2D),
    op_entry!(BuiltinOp::MAX_POOL_2D, ty::POOL_2D),
    op_entry!(BuiltinOp::ADD, ty::ADD),
    op_entry!(BuiltinOp::SUB, ty::SUB),
    op_entry!(BuiltinOp::MUL, ty::MUL),
    op_entry!(BuiltinOp::DIV, ty::DIV),
    op_entry!(BuiltinOp::SOFTMAX, ty::SOFTMAX),
    op_entry!(BuiltinOp::CONCATENATION, ty::CONCATENATION),
    op_entry!(BuiltinOp::MEAN, ty::REDUCER),
    op_entry!(BuiltinOp::SUM, ty::REDUCER),
    op_entry!(BuiltinOp::REDUCE_MAX, ty::REDUCER),
    op_entry!(BuiltinOp::REDUCE_MIN, ty::REDUCER),
    op_entry!(BuiltinOp::REDUCE_PROD, ty::REDUCER),
    op_entry!(BuiltinOp::LEAKY_RELU, ty::LEAKY_RELU),
    op_entry!(BuiltinOp::SQUEEZE, ty::SQUEEZE),
    op_entry!(BuiltinOp::STRIDED_SLICE, ty::STRIDED_SLICE),
    op_entry!(BuiltinOp::GATHER, ty::GATHER),
    op_entry!(BuiltinOp::SPLIT, ty::SPLIT),
    op_entry!(BuiltinOp::SPLIT_V, ty::SPLIT_V),
    op_entry!(BuiltinOp::ARG_MAX, ty::ARG_MAX),
    op_entry!(BuiltinOp::ARG_MIN, ty::ARG_MIN),
    op_entry!(BuiltinOp::RESIZE_BILINEAR, ty::RESIZE_BILINEAR),
    op_entry!(
        BuiltinOp::RESIZE_NEAREST_NEIGHBOR,
        ty::RESIZE_NEAREST_NEIGHBOR,
    ),
    op_entry!(BuiltinOp::TRANSPOSE_CONV, ty::TRANSPOSE_CONV),
    op_entry!(BuiltinOp::PACK, ty::PACK),
    op_entry!(BuiltinOp::UNPACK, ty::UNPACK),
    op_entry!(BuiltinOp::SPACE_TO_DEPTH, ty::SPACE_TO_DEPTH),
    op_entry!(BuiltinOp::DEPTH_TO_SPACE, ty::DEPTH_TO_SPACE),
    op_entry!(BuiltinOp::L2_NORMALIZATION, ty::L2_NORM),
    op_entry!(BuiltinOp::BATCH_MATMUL, ty::BATCH_MAT_MUL),
    op_entry!(BuiltinOp::GELU, ty::GELU),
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

/// A field id and the size of its value (1 byte) in `VERIFY_SCALARS`.
macro_rules! byte_field {
    ($id:expr) => {{
        assert!($id < 128);
        ($id as u8) << 1
    }};
}

/// A field id and the size of its value (4 bytes) in `VERIFY_SCALARS`.
macro_rules! int_field {
    ($id:expr) => {{
        assert!($id < 128);
        (($id as u8) << 1) | 1
    }};
}

macro_rules! verify_table {
    ($( $ty:expr => [$($field:expr),* $(,)?] ),* $(,)?) => {
        &[
            $(
                $ty,
                [$($field),*].len() as u8,
                $($field,)*
            )*
        ]
    };
}

const VERIFY_SCALARS: &[u8] = verify_table![
    ty::CONV_2D => [
        byte_field!(conv_2d::PADDING),
        int_field!(conv_2d::STRIDE_W),
        int_field!(conv_2d::STRIDE_H),
        byte_field!(conv_2d::FUSED_ACTIVATION_FUNCTION),
        int_field!(conv_2d::DILATION_W_FACTOR),
        int_field!(conv_2d::DILATION_H_FACTOR),
        byte_field!(conv_2d::QUANTIZED_BIAS_TYPE),
    ],
    ty::DEPTHWISE_CONV_2D => [
        byte_field!(depthwise_conv_2d::PADDING),
        int_field!(depthwise_conv_2d::STRIDE_W),
        int_field!(depthwise_conv_2d::STRIDE_H),
        int_field!(depthwise_conv_2d::DEPTH_MULTIPLIER),
        byte_field!(depthwise_conv_2d::FUSED_ACTIVATION_FUNCTION),
        int_field!(depthwise_conv_2d::DILATION_W_FACTOR),
        int_field!(depthwise_conv_2d::DILATION_H_FACTOR),
    ],
    ty::POOL_2D => [
        byte_field!(pool_2d::PADDING),
        int_field!(pool_2d::STRIDE_W),
        int_field!(pool_2d::STRIDE_H),
        int_field!(pool_2d::FILTER_WIDTH),
        int_field!(pool_2d::FILTER_HEIGHT),
        byte_field!(pool_2d::FUSED_ACTIVATION_FUNCTION),
    ],
    ty::FULLY_CONNECTED => [
        byte_field!(fully_connected::FUSED_ACTIVATION_FUNCTION),
        byte_field!(fully_connected::WEIGHTS_FORMAT),
        byte_field!(fully_connected::KEEP_NUM_DIMS),
        byte_field!(fully_connected::ASYMMETRIC_QUANTIZE_INPUTS),
        byte_field!(fully_connected::QUANTIZED_BIAS_TYPE),
    ],
    ty::SOFTMAX => [int_field!(softmax::BETA)],
    ty::CONCATENATION => [
        int_field!(concatenation::AXIS),
        byte_field!(concatenation::FUSED_ACTIVATION_FUNCTION),
    ],
    ty::ADD => [
        byte_field!(elementwise::FUSED_ACTIVATION_FUNCTION),
        byte_field!(elementwise::POT_SCALE_INT16),
    ],
    ty::SUB => [
        byte_field!(elementwise::FUSED_ACTIVATION_FUNCTION),
        byte_field!(elementwise::POT_SCALE_INT16),
    ],
    ty::MUL => [byte_field!(elementwise::FUSED_ACTIVATION_FUNCTION)],
    ty::DIV => [byte_field!(elementwise::FUSED_ACTIVATION_FUNCTION)],
    ty::REDUCER => [byte_field!(reducer::KEEP_DIMS)],
    ty::LEAKY_RELU => [int_field!(leaky_relu::ALPHA)],
    ty::STRIDED_SLICE => [
        int_field!(strided_slice::BEGIN_MASK),
        int_field!(strided_slice::END_MASK),
        int_field!(strided_slice::ELLIPSIS_MASK),
        int_field!(strided_slice::NEW_AXIS_MASK),
        int_field!(strided_slice::SHRINK_AXIS_MASK),
        byte_field!(strided_slice::OFFSET),
    ],
    ty::GATHER => [int_field!(gather::AXIS), int_field!(gather::BATCH_DIMS)],
    ty::SPLIT => [int_field!(split::NUM_SPLITS)],
    ty::SPLIT_V => [int_field!(split::NUM_SPLITS)],
    ty::ARG_MAX => [byte_field!(arg_min_max::OUTPUT_TYPE)],
    ty::ARG_MIN => [byte_field!(arg_min_max::OUTPUT_TYPE)],
    ty::RESIZE_BILINEAR => [
        byte_field!(resize_bilinear::ALIGN_CORNERS),
        byte_field!(resize_bilinear::HALF_PIXEL_CENTERS),
    ],
    ty::RESIZE_NEAREST_NEIGHBOR => [
        byte_field!(resize_nearest_neighbor::ALIGN_CORNERS),
        byte_field!(resize_nearest_neighbor::HALF_PIXEL_CENTERS),
    ],
    ty::TRANSPOSE_CONV => [
        byte_field!(transpose_conv::PADDING),
        int_field!(transpose_conv::STRIDE_W),
        int_field!(transpose_conv::STRIDE_H),
        byte_field!(transpose_conv::FUSED_ACTIVATION_FUNCTION),
        byte_field!(transpose_conv::QUANTIZED_BIAS_TYPE),
    ],
    ty::PACK => [int_field!(pack::VALUES_COUNT), int_field!(pack::AXIS)],
    ty::UNPACK => [int_field!(unpack::NUM), int_field!(unpack::AXIS)],
    ty::SPACE_TO_DEPTH => [int_field!(block_size::BLOCK_SIZE)],
    ty::DEPTH_TO_SPACE => [int_field!(block_size::BLOCK_SIZE)],
    ty::L2_NORM => [byte_field!(l2_norm::FUSED_ACTIVATION_FUNCTION)],
    ty::BATCH_MAT_MUL => [
        byte_field!(batch_mat_mul::ADJ_X),
        byte_field!(batch_mat_mul::ADJ_Y),
        byte_field!(batch_mat_mul::ASYMMETRIC_QUANTIZE_INPUTS),
    ],
    ty::GELU => [byte_field!(gelu::APPROXIMATE)],
];

/// Checks that the fields `decode` reads from an options table of union type `ty` are in bounds.
///
/// Tables of other types are only checked as tables by the caller: nanoglia never reads them.
pub(crate) fn verify(ty: u8, table: &Table<'_>) -> FbResult<()> {
    let mut cursor = VERIFY_SCALARS;
    while let [entry_ty, count, rest @ ..] = cursor {
        // The table is built by `verify_table!`: its counts are always in bounds.
        let count = usize::from(*count);
        let fields = rest.get(..count).unwrap_or_default();
        cursor = rest.get(count..).unwrap_or_default();
        if *entry_ty == ty {
            for &encoded in fields {
                let id = u16::from(encoded >> 1);
                let size = if encoded & 1 != 0 { 4 } else { 1 };
                table.field(id, size)?;
            }
            break;
        }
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
        // Keeps the first error of the table.
        self.error.get_or_insert(FieldError::Unsupported);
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

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// Position of the operator table in `operator_bytes`, and of the vtable of its options.
    const OPERATOR: usize = 14;
    const OPTIONS_VTABLE: usize = 23;

    /// An `Operator` table with `builtin_options` of union type `ty`, a table of one-byte
    /// fields `(id, value)`. A field of value `None` has its vtable entry beyond the table.
    /// The verifier rejects such models, so the tests write them by hand.
    fn operator_bytes(ty: u8, fields: &[(u16, Option<u8>)]) -> Vec<u8> {
        let count = fields
            .iter()
            .map(|f| usize::from(f.0) + 1)
            .max()
            .unwrap_or(0);
        let inline = 4 + fields.iter().filter(|f| f.1.is_some()).count() as u16;
        let mut voffsets = vec![0u16; count];
        let mut next = 4;
        for &(id, value) in fields {
            voffsets[usize::from(id)] = if value.is_some() { next } else { inline };
            next += u16::from(value.is_some());
        }
        let mut bytes = Vec::new();
        // The vtable and the table of the operator: fields 3 (type) and 4 (options).
        for half in [14u16, 9, 0, 0, 0, 4, 5] {
            bytes.extend_from_slice(&half.to_le_bytes());
        }
        bytes.extend_from_slice(&14i32.to_le_bytes());
        bytes.push(ty);
        // The offset field sits at position 19 and points to the options table.
        let options = OPTIONS_VTABLE + 4 + 2 * count;
        bytes.extend_from_slice(&((options - 19) as u32).to_le_bytes());
        // The vtable and the table of the options.
        bytes.extend_from_slice(&(4 + 2 * count as u16).to_le_bytes());
        bytes.extend_from_slice(&inline.to_le_bytes());
        for voffset in voffsets {
            bytes.extend_from_slice(&voffset.to_le_bytes());
        }
        bytes.extend_from_slice(&(4 + 2 * count as i32).to_le_bytes());
        bytes.extend(fields.iter().filter_map(|f| f.1));
        bytes
    }

    fn decode_conv_2d(fields: &[(u16, Option<u8>)]) -> Error {
        let bytes = operator_bytes(ty::CONV_2D, fields);
        let operator = Table::at(&bytes, OPERATOR).ok().expect("an operator table");
        decode(BuiltinOp::CONV_2D, &operator, 7).unwrap_err()
    }

    #[test]
    fn a_field_beyond_its_table_is_malformed_at_its_vtable_slot() {
        let slot = OPTIONS_VTABLE + 4 + 2 * usize::from(conv_2d::PADDING);
        assert_eq!(
            decode_conv_2d(&[(conv_2d::PADDING, None)]),
            Error::malformed(slot)
        );
    }

    #[test]
    fn the_first_error_of_an_options_table_is_the_one_returned() {
        // An unknown padding, then a field beyond the table: the padding is read first.
        let unsupported = Error::unsupported(Detail::UnsupportedOp {
            op_index: 7,
            opcode: BuiltinOp::CONV_2D.0,
        });
        assert_eq!(
            decode_conv_2d(&[(conv_2d::PADDING, Some(9)), (conv_2d::STRIDE_W, None)]),
            unsupported
        );
        // A field beyond the table, then an unknown activation: the field is read first.
        let slot = OPTIONS_VTABLE + 4 + 2 * usize::from(conv_2d::PADDING);
        assert_eq!(
            decode_conv_2d(&[
                (conv_2d::PADDING, None),
                (conv_2d::FUSED_ACTIVATION_FUNCTION, Some(99)),
            ]),
            Error::malformed(slot)
        );
    }
}
