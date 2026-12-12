//! `EMBEDDING_LOOKUP` (LiteRT `embedding_lookup.cc`, `Prepare`, `EvalSimple` and `EvalHybrid`):
//! the rows of a table, chosen by int32 indices that may be computed at run time.
//!
//! Two kernels share the checks of `Prepare`:
//!
//! - `EMBEDDING_LOOKUP`: the table and the output have the same type, whatever it is (except
//!   packed int4), and the rows are copied. The quantization of the tensors is not used.
//! - `EMBEDDING_LOOKUP_HYBRID` (with the `float` feature): an int8 or uint8 table with a zero
//!   point of 0 and a float32 output. Each value is `q * scale` in `f32`, with the scale of the
//!   table or, when the table is quantized along axis 0, the scale of the row.
//!
//! An index outside the rows is an error at evaluation, as in LiteRT. LiteRT checks each index
//! just before it copies the row, so the rows before the bad index are already in the output.
//! With a table of no row, every index is out of range. LiteRT's row copy (`EvalSimple`) returns
//! success there without writing the output; nanoglia returns the error instead, so that the
//! application never reads an output that nothing wrote. LiteRT's hybrid path fails as nanoglia.

use crate::util::{
    dims_product, elements, expect_arity, expect_type, fixed_kernel, in_slice, input, out_slice,
    output, pod_struct, shape_mismatch, size_mismatch, unsupported_type,
};
use nanoglia_core::backend::EvalCtx;
use nanoglia_core::{DataType, Detail, Error, OpDesc, Result, pod};

pod_struct! {
    /// Parameters of the copying `EMBEDDING_LOOKUP`.
    pub(crate) struct EmbeddingParams {
        /// Number of indices.
        lookups: u32,
        /// Rows of the table.
        rows: u32,
        /// Bytes of a row: the dimensions after the first, times the element size.
        row_bytes: u32,
    }
}

/// An index LiteRT refuses: `position` is its place in the indices tensor.
fn out_of_range(position: usize) -> Error {
    Error::invalid_argument(Detail::IndexOutOfRange {
        index: u32::try_from(position).unwrap_or(u32::MAX),
    })
}

/// The checks that every `EMBEDDING_LOOKUP` goes through (`Prepare`, shapes only): returns the
/// number of indices, the number of rows of the table and the number of values in a row.
fn lookup_shape(op: &OpDesc<'_, '_>) -> Result<(u32, u32, u32)> {
    expect_arity(op, 2, 1)?;
    let (lookup, value, output) = (input(op, 0)?, input(op, 1)?, output(op, 0)?);
    expect_type(lookup, DataType::I32)?;
    let (lookup_dims, value_dims) = (lookup.dims.as_slice(), value.dims.as_slice());
    if lookup_dims.len() != 1 {
        return Err(shape_mismatch(lookup));
    }
    if value_dims.len() < 2 {
        return Err(shape_mismatch(value));
    }
    elements(lookup)?;
    elements(value)?;
    elements(output)?;
    // The output is [number of indices, the dimensions of a row of the table].
    let out_dims = output.dims.as_slice();
    if out_dims.len() != value_dims.len()
        || out_dims[0] != lookup_dims[0]
        || out_dims[1..] != value_dims[1..]
    {
        return Err(shape_mismatch(output));
    }
    let lookups = dims_product(&lookup_dims[..1], lookup)?;
    let rows = dims_product(&value_dims[..1], value)?;
    let row_elements = dims_product(&value_dims[1..], value)?;
    Ok((lookups, rows, row_elements))
}

fn embedding_params(op: &OpDesc<'_, '_>) -> Result<EmbeddingParams> {
    let (lookups, rows, row_elements) = lookup_shape(op)?;
    let (value, output) = (input(op, 1)?, output(op, 0)?);
    // The table is copied as bytes: the output has its type. `Prepare` refuses a table quantized
    // along an axis unless it is dequantized, and the float32 outputs of the other types are the
    // hybrid kernel's.
    let size = value.dtype.size().ok_or_else(|| unsupported_type(value))?;
    if output.dtype != value.dtype || value.quant.scale.len() > 1 {
        return Err(unsupported_type(output));
    }
    Ok(EmbeddingParams {
        lookups,
        rows,
        row_bytes: row_elements
            .checked_mul(size as u32)
            .ok_or_else(|| shape_mismatch(value))?,
    })
}

fn embedding_eval(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
    let p: EmbeddingParams = *pod::read(ctx.persist)?;
    let (lookups, rows, row_bytes) = (p.lookups as usize, p.rows as usize, p.row_bytes as usize);
    let indices = in_slice::<i32>(ctx.inputs, 0, lookups)?;
    let table = in_slice::<u8>(ctx.inputs, 1, rows * row_bytes)?;
    let output = out_slice::<u8>(ctx.outputs, 0, lookups * row_bytes)?;
    for (i, &index) in indices.iter().enumerate() {
        let row = usize::try_from(index)
            .ok()
            .filter(|&row| row < rows)
            .ok_or_else(|| out_of_range(i))?;
        let from = table
            .get(row * row_bytes..(row + 1) * row_bytes)
            .ok_or_else(|| size_mismatch(rows * row_bytes, table.len()))?;
        let to = output
            .get_mut(i * row_bytes..(i + 1) * row_bytes)
            .ok_or_else(|| size_mismatch(lookups * row_bytes, 0))?;
        to.copy_from_slice(from);
    }
    Ok(())
}

fixed_kernel!(
    /// `EMBEDDING_LOOKUP` of a table of any type with a row copy: the output has the type of the
    /// table.
    EMBEDDING_LOOKUP,
    "rust/embedding_lookup",
    embedding_params,
    embedding_eval
);

#[cfg(feature = "float")]
pub(crate) use hybrid::EMBEDDING_LOOKUP_HYBRID;

#[cfg(feature = "float")]
mod hybrid {
    use super::*;
    use nanoglia_core::backend::{FnKernel, KernelPlan};
    use nanoglia_core::pod::{Layout, Region};

    pod_struct! {
        /// Parameters of the hybrid `EMBEDDING_LOOKUP`, followed by one scale per row when the
        /// table is quantized along axis 0.
        pub(crate) struct HybridParams {
            /// Number of indices.
            lookups: u32,
            /// Rows of the table.
            rows: u32,
            /// Values in a row of the table.
            row_elements: u32,
            /// Whether the scales follow this header, one per row.
            per_row: u32,
            /// The scale of the table when it is quantized per tensor.
            scale: f32,
        }
    }

    /// The persistent buffer of a hybrid lookup whose table has `scales` scales.
    fn layout(scales: usize) -> (Region<HybridParams>, Region<f32>, usize) {
        let mut layout = Layout::new();
        let params = layout.push::<HybridParams>(1);
        let scales = layout.push::<f32>(scales);
        (params, scales, layout.size())
    }

    /// Validates a hybrid `EMBEDDING_LOOKUP`: an int8 or uint8 table and a float32 output.
    ///
    /// As `Prepare` does, it requires a zero point of 0 (the first one) and, for a table with
    /// several scales, one scale per row with the quantized dimension 0 and one zero point per
    /// row or a single one. Unlike LiteRT, it refuses a table without quantization: LiteRT
    /// then multiplies by a scale of 0. It also refuses a table without a zero point, which
    /// LiteRT reads out of bounds. float16 outputs are not implemented.
    fn params(op: &OpDesc<'_, '_>) -> Result<HybridParams> {
        let (lookups, rows, row_elements) = lookup_shape(op)?;
        let (value, output) = (input(op, 1)?, output(op, 0)?);
        if !matches!(value.dtype, DataType::I8 | DataType::U8) {
            return Err(unsupported_type(value));
        }
        expect_type(output, DataType::F32)?;
        let q = &value.quant;
        let scales = q.scale.len();
        let per_row = scales > 1;
        if scales == 0
            || q.zero_point.get(0) != Some(0)
            || (per_row
                && (q.axis != 0
                    || scales != rows as usize
                    || (q.zero_point.len() != 1 && q.zero_point.len() != scales)))
        {
            return Err(unsupported_type(value));
        }
        Ok(HybridParams {
            lookups,
            rows,
            row_elements,
            per_row: u32::from(per_row),
            scale: if per_row { 0.0 } else { q.scale() },
        })
    }

    fn plan(op: &OpDesc<'_, '_>) -> Result<KernelPlan> {
        let p = params(op)?;
        let scales = if p.per_row != 0 { p.rows } else { 0 };
        Ok(KernelPlan {
            persistent: layout(scales as usize).2,
            scratch: 0,
        })
    }

    fn prepare(op: &OpDesc<'_, '_>, persist: &mut [u8]) -> Result<()> {
        let p = params(op)?;
        let scales = if p.per_row != 0 { p.rows } else { 0 };
        let (header, table, _) = layout(scales as usize);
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

    fn eval(ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
        let p = layout(0).0.get(ctx.persist)?[0];
        let (lookups, rows, cols) = (p.lookups as usize, p.rows as usize, p.row_elements as usize);
        let scales = layout(if p.per_row != 0 { rows } else { 0 })
            .1
            .get(ctx.persist)?;
        let indices = in_slice::<i32>(ctx.inputs, 0, lookups)?;
        // LiteRT reads a uint8 table through `int8_t` pointers too: its values above 127 come
        // out negative. This is kept, to give LiteRT's bytes.
        let table = in_slice::<i8>(ctx.inputs, 1, rows * cols)?;
        let output = out_slice::<f32>(ctx.outputs, 0, lookups * cols)?;
        for (i, &index) in indices.iter().enumerate() {
            let row = usize::try_from(index)
                .ok()
                .filter(|&row| row < rows)
                .ok_or_else(|| out_of_range(i))?;
            let scale = scales.get(row).copied().unwrap_or(p.scale);
            let from = table
                .get(row * cols..(row + 1) * cols)
                .ok_or_else(|| size_mismatch(rows * cols, table.len()))?;
            let to = output
                .get_mut(i * cols..(i + 1) * cols)
                .ok_or_else(|| size_mismatch(lookups * cols, 0))?;
            for (y, &x) in to.iter_mut().zip(from) {
                *y = f32::from(x) * scale;
            }
        }
        Ok(())
    }

    /// `EMBEDDING_LOOKUP` of an int8 or uint8 table, dequantized to a float32 output.
    pub(crate) static EMBEDDING_LOOKUP_HYBRID: FnKernel = FnKernel {
        name: "rust/embedding_lookup_hybrid",
        plan,
        prepare,
        eval,
    };
}
