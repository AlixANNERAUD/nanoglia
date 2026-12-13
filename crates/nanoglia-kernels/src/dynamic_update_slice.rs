//! `DYNAMIC_UPDATE_SLICE` (LiteRT `dynamic_update_slice.cc`, reference `DynamicUpdateSlice`), for
//! every element type with a size in whole bytes, with int32 or int64 start indices computed at
//! run time.
//!
//! The output is a copy of the input with the update written at the start indices. Like LiteRT,
//! the operator only moves bytes: quantized tensors are copied unchanged, whatever their
//! quantization. When the memory planner merges the operand with the output, the kernel writes only
//! the update. Otherwise it copies the operand to the output first.
//!
//! LiteRT clamps each start index to `[0, input_dim - update_dim]` at evaluation, so that the
//! update always fits, and nanoglia does the same: no start index makes the evaluation fail.
//! LiteRT has a separate path for 4-bit integers, which nanoglia does not support.

use crate::util::{
    check_aligned, elements, expect_arity, fixed_kernel, in_slice, input, out_slice, output,
    pod_struct, shape_mismatch, unsupported_type,
};
use nanoglia_core::backend::EvalCtx;
use nanoglia_core::{DataType, Detail, Error, MAX_RANK, OpDesc, Result, pod};

pod_struct! {
    /// Parameters of `DYNAMIC_UPDATE_SLICE`.
    pub(crate) struct DynamicUpdateSliceParams {
        /// Number of dimensions of the input and of the update.
        rank: u32,
        /// Size of an element in bytes.
        element_size: u32,
        /// Size of a start index in bytes: 4 or 8.
        index_size: u32,
        /// Dimensions of the input (and of the output), left-aligned.
        input_dims: [u32; MAX_RANK],
        /// Dimensions of the update, left-aligned.
        update_dims: [u32; MAX_RANK],
        /// Size of the input in bytes.
        input_bytes: u32,
        /// Size of the update in bytes.
        update_bytes: u32,
    }
}

fn dynamic_update_slice_params(op: &OpDesc<'_, '_>) -> Result<DynamicUpdateSliceParams> {
    expect_arity(op, 3, 1)?;
    let (input, update, start) = (input(op, 0)?, input(op, 1)?, input(op, 2)?);
    let output = output(op, 0)?;
    // LiteRT `Prepare`: the update has the type of the input, which the output takes.
    if update.dtype != input.dtype {
        return Err(unsupported_type(update));
    }
    if output.dtype != input.dtype {
        return Err(unsupported_type(output));
    }
    let element_size = input.dtype.size().ok_or_else(|| unsupported_type(input))?;
    let index_size = match start.dtype {
        DataType::I32 => 4,
        DataType::I64 => 8,
        _ => return Err(unsupported_type(start)),
    };
    for tensor in [input, update, output] {
        elements(tensor)?;
    }
    let bytes = |tensor: &nanoglia_core::TensorDesc<'_>| {
        tensor
            .byte_len()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| shape_mismatch(tensor))
    };

    // The start indices are a vector with one index per dimension of the input.
    let rank = input.dims.rank();
    if start.dims.as_slice() != [rank as i32] {
        return Err(shape_mismatch(start));
    }
    // The update has the rank of the input, and no dimension larger than it.
    if update.dims.rank() != rank {
        return Err(shape_mismatch(update));
    }
    if (0..rank).any(|d| update.dims.dim(d) > input.dims.dim(d)) {
        return Err(shape_mismatch(update));
    }
    // LiteRT resizes the output to the shape of the input.
    if output.dims != input.dims {
        return Err(shape_mismatch(output));
    }
    // A constant start vector is read in place at evaluation.
    check_aligned(start, index_size)?;

    let mut params = DynamicUpdateSliceParams {
        rank: rank as u32,
        element_size: element_size as u32,
        index_size: index_size as u32,
        input_dims: [0; MAX_RANK],
        update_dims: [0; MAX_RANK],
        input_bytes: bytes(input)?,
        update_bytes: bytes(update)?,
    };
    for d in 0..rank {
        params.input_dims[d] = input.dims.dim(d) as u32;
        params.update_dims[d] = update.dims.dim(d) as u32;
    }
    Ok(params)
}

/// An evaluation whose parameters or buffers do not match: the parameters written by `prepare`
/// never cause it.
fn inconsistent() -> Error {
    Error::invalid_argument(Detail::None)
}

/// Writes `update` into `output` at the clamped `start` indices, one contiguous run at a time.
/// Returns `None` if the parameters are inconsistent, instead of panicking.
fn write_update(
    p: &DynamicUpdateSliceParams,
    start: &[i64; MAX_RANK],
    update: &[u8],
    output: &mut [u8],
) -> Option<()> {
    let rank = p.rank as usize;
    let size = p.element_size as usize;
    let input_dims = p.input_dims.get(..rank)?;
    let update_dims = p.update_dims.get(..rank)?;

    // LiteRT `ClampStartIndices`: an index lies in `[0, input_dim - update_dim]`.
    let mut starts = [0usize; MAX_RANK];
    for d in 0..rank {
        let room = input_dims[d].checked_sub(update_dims[d])?;
        starts[d] = usize::try_from(start[d].clamp(0, i64::from(room))).ok()?;
    }

    // Distance in elements between two neighbours along each axis of the input.
    let mut strides = [0usize; MAX_RANK];
    let mut stride = 1usize;
    for d in (0..rank).rev() {
        strides[d] = stride;
        stride = stride.checked_mul(input_dims[d] as usize)?;
    }

    // The trailing axes that the update fills entirely, and the first one it does not, are
    // contiguous in the input as in the update: they form one run. The runs are indexed by the
    // axes before `last`.
    let mut last = rank.checked_sub(1)?;
    while last > 0 && input_dims[last] == update_dims[last] {
        last -= 1;
    }
    let run = (update_dims[last] as usize)
        .checked_mul(strides[last])?
        .checked_mul(size)?;
    let mut runs = 1usize;
    for &dim in &update_dims[..last] {
        runs = runs.checked_mul(dim as usize)?;
    }

    // The coordinates of the run among the runs: an odometer over the axes before `last`.
    let mut coordinates = [0usize; MAX_RANK];
    for r in 0..runs {
        let mut offset = starts[last].checked_mul(strides[last])?;
        for d in 0..last {
            let step = starts[d]
                .checked_add(coordinates[d])?
                .checked_mul(strides[d])?;
            offset = offset.checked_add(step)?;
        }
        let to = offset.checked_mul(size)?;
        let from = r.checked_mul(run)?;
        output
            .get_mut(to..to.checked_add(run)?)?
            .copy_from_slice(update.get(from..from.checked_add(run)?)?);
        for d in (0..last).rev() {
            coordinates[d] += 1;
            if coordinates[d] < update_dims[d] as usize {
                break;
            }
            coordinates[d] = 0;
        }
    }
    Some(())
}

fn dynamic_update_slice_eval(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    let p: DynamicUpdateSliceParams = *pod::read(ctx.persist)?;
    let rank = p.rank as usize;
    if rank > MAX_RANK {
        return Err(inconsistent());
    }
    let (input_bytes, update_bytes) = (p.input_bytes as usize, p.update_bytes as usize);
    // When the planner merges the operand with the output, the output already holds the operand
    // and the operand slot is empty: nothing may read it.
    let in_place = ctx.shares_input(0);
    let input = if in_place {
        &[][..]
    } else {
        in_slice::<u8>(ctx.inputs, 0, input_bytes)?
    };
    let update = in_slice::<u8>(ctx.inputs, 1, update_bytes)?;

    // The start indices are an input, read at every evaluation, as `i64`.
    let mut start = [0i64; MAX_RANK];
    match p.index_size {
        4 => {
            for (slot, &index) in start.iter_mut().zip(in_slice::<i32>(ctx.inputs, 2, rank)?) {
                *slot = i64::from(index);
            }
        }
        8 => start[..rank].copy_from_slice(in_slice::<i64>(ctx.inputs, 2, rank)?),
        _ => return Err(inconsistent()),
    }

    let output = out_slice::<u8>(ctx.outputs, 0, input_bytes)?;
    // An update as large as the input replaces it, whatever the start indices.
    if update_bytes == input_bytes {
        output.copy_from_slice(update);
        return Ok(());
    }
    if !in_place {
        output.copy_from_slice(input);
    }
    // An update without elements changes nothing.
    if update_bytes == 0 {
        return Ok(());
    }
    write_update(&p, &start, update, output).ok_or_else(inconsistent)
}

fixed_kernel!(
    /// `DYNAMIC_UPDATE_SLICE` of any type with elements of 1, 2, 4 or 8 bytes, with `i32` or
    /// `i64` start indices, up to rank 6.
    DYNAMIC_UPDATE_SLICE,
    "rust/dynamic_update_slice",
    dynamic_update_slice_params,
    dynamic_update_slice_eval,
    in_place(0, 0)
);
