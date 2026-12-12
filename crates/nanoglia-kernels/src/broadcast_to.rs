//! `BROADCAST_TO` (LiteRT `broadcast_to.cc`, `Prepare` and `ResizeOutputTensor`; reference
//! `reference_ops::BroadcastTo`): the input repeated along the axes where it has one element, to
//! a shape that a constant tensor gives.
//!
//! Like LiteRT, the operator only copies bytes: the type of the elements and their quantization
//! do not matter, so one kernel serves every type whose elements have 1, 2, 4 or 8 bytes. The
//! copy is a [`StridedCopy`] whose step is 0 on the broadcast axes.
//!
//! Where nanoglia differs from LiteRT:
//!
//! - The shape is always constant. LiteRT also accepts a shape computed at run time; the shapes
//!   of nanoglia are static.
//! - The rank is at most `MAX_RANK`, the limit of every nanoglia tensor.
//! - The value of an int64 shape must fit in an int32. LiteRT keeps the low 32 bits.
//! - The output tensor of the model must have the shape that the shape tensor gives. LiteRT
//!   resizes the output from the shape tensor and ignores its declared shape; nanoglia plans its
//!   memory from the declared shapes.
//!
//! A negative value in the shape is refused, as LiteRT refuses it when it resizes the output.

use crate::strided::{StridedCopy, row_major_strides, strided_eval};
use crate::util::{
    constant, elements, expect_arity, fixed_kernel, input, output, read_index, shape_mismatch,
    unsupported, unsupported_type,
};
use nanoglia_core::{DataType, MAX_RANK, OpDesc, Result};

fn params(op: &OpDesc<'_, '_>) -> Result<StridedCopy> {
    expect_arity(op, 2, 1)?;
    let (input, shape, output) = (input(op, 0)?, input(op, 1)?, output(op, 0)?);
    // `Prepare`: the shape is int32 or int64, the types of the input and of the output are equal,
    // and the shape is a vector.
    if input.dtype != output.dtype {
        return Err(unsupported_type(output));
    }
    let size = input.dtype.size().ok_or_else(|| unsupported_type(input))?;
    if !matches!(shape.dtype, DataType::I32 | DataType::I64) {
        return Err(unsupported_type(shape));
    }
    let shape_len = match shape.dims.as_slice() {
        &[len] => len,
        _ => return Err(shape_mismatch(shape)),
    };
    let shape_data = constant(op, shape)?;
    elements(input)?;
    elements(output)?;
    let (in_rank, out_rank) = (input.dims.rank(), output.dims.rank());
    // `ResizeOutputTensor`: the output has at least the dimensions of the input, and each
    // dimension of the input is 1 or equal to the dimension of the shape under it. The output
    // tensor of the model must have the shape that the shape tensor gives.
    if usize::try_from(shape_len) != Ok(out_rank) || in_rank > out_rank || out_rank > MAX_RANK {
        return Err(shape_mismatch(output));
    }
    let extension = out_rank - in_rank;
    let strides = row_major_strides(input.dims.as_slice());
    let mut axes = [(0usize, 0i64); MAX_RANK];
    for (d, axis) in axes[..out_rank].iter_mut().enumerate() {
        let wanted = read_index(shape, shape_data, d).ok_or_else(|| unsupported_type(shape))?;
        let wanted = usize::try_from(wanted)
            .ok()
            .filter(|&w| i32::try_from(w).is_ok())
            .ok_or_else(|| unsupported(op))?;
        if output.dims.dim(d) != wanted {
            return Err(shape_mismatch(output));
        }
        let (in_dim, stride) = match d.checked_sub(extension) {
            Some(i) => (input.dims.dim(i), strides[i]),
            None => (1, 0),
        };
        if in_dim != 1 && in_dim != wanted {
            return Err(shape_mismatch(input));
        }
        // A step of 0 repeats the single element of a dimension of 1.
        *axis = (wanted, if in_dim == 1 { 0 } else { stride });
    }
    StridedCopy::new(
        &axes[..out_rank],
        0,
        elements(input)?,
        size,
        shape_mismatch(input),
    )
}

fixed_kernel!(
    /// `BROADCAST_TO` of any type with elements of 1, 2, 4 or 8 bytes, to a constant shape.
    BROADCAST_TO,
    "rust/broadcast_to",
    params,
    strided_eval
);
