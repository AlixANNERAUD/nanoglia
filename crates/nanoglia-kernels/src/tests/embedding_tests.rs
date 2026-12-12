//! `EMBEDDING_LOOKUP`: hand-computed results, indices outside the table, and what the backend
//! refuses. Golden cases cover the results against LiteRT.

use super::*;
use nanoglia_core::ErrorCode;

/// Lookup of `lookups` rows of a `[rows, 3]` table. `table` is the table tensor and `out` the
/// type of the output.
fn lookup_op(
    table: TensorDesc<'static>,
    lookups: i32,
    out: DataType,
    out_dims: &[i32],
) -> OpDesc<'static, 'static> {
    op(
        BuiltinOp::EMBEDDING_LOOKUP,
        OpOptions::None,
        &[Some(t(0, DataType::I32, &[lookups])), Some(table)],
        &[t(2, out, out_dims)],
    )
}

fn f32_table() -> TensorDesc<'static> {
    let values: Vec<f32> = (0..12).map(|v| v as f32).collect();
    konst(t(1, DataType::F32, &[4, 3]), &values)
}

fn i8_table(scales: &[f32], zero_points: &[i64]) -> TensorDesc<'static> {
    let values: [i8; 12] = [1, 2, 3, -1, -2, -3, 127, -128, 0, 10, 20, 30];
    konst(
        qc(t(1, DataType::I8, &[4, 3]), scales, zero_points, 0),
        &values,
    )
}

#[test]
fn copies_rows_in_the_order_of_the_indices() {
    let op = lookup_op(f32_table(), 5, DataType::F32, &[5, 3]);
    assert_eq!(select(&op).unwrap().name(), "rust/embedding_lookup");
    // Repeated indices, the first and the last row.
    let out = run1::<f32>(&op, &[buf(&[3i32, 0, 3, 1, 3])]);
    assert_eq!(
        out,
        [
            9., 10., 11., 0., 1., 2., 9., 10., 11., 3., 4., 5., 9., 10., 11.
        ]
    );
}

#[test]
fn no_index_gives_an_empty_output() {
    let op = lookup_op(f32_table(), 0, DataType::F32, &[0, 3]);
    assert!(run1::<f32>(&op, &[buf::<i32>(&[])]).is_empty());
}

#[test]
fn copies_rows_of_a_rank_three_table_and_of_other_types() {
    let values: Vec<i16> = (0..8).collect();
    let table = konst(t(1, DataType::I16, &[2, 2, 2]), &values);
    let op = op(
        BuiltinOp::EMBEDDING_LOOKUP,
        OpOptions::None,
        &[Some(t(0, DataType::I32, &[2])), Some(table)],
        &[t(2, DataType::I16, &[2, 2, 2])],
    );
    assert_eq!(
        run1::<i16>(&op, &[buf(&[1i32, 0])]),
        [4, 5, 6, 7, 0, 1, 2, 3]
    );
}

#[test]
fn a_row_copy_ignores_the_quantization() {
    let table = i8_table(&[0.5], &[3]);
    let op = lookup_op(table, 2, DataType::I8, &[2, 3]);
    assert_eq!(run1::<i8>(&op, &[buf(&[2i32, 0])]), [127, -128, 0, 1, 2, 3]);
}

#[test]
fn hybrid_multiplies_by_the_scale_of_the_table() {
    let op = lookup_op(i8_table(&[0.25], &[0]), 3, DataType::F32, &[3, 3]);
    assert_eq!(select(&op).unwrap().name(), "rust/embedding_lookup_hybrid");
    let out = run1::<f32>(&op, &[buf(&[2i32, 1, 2])]);
    assert_bits(
        &out,
        &[31.75, -32.0, 0.0, -0.25, -0.5, -0.75, 31.75, -32.0, 0.0],
    );
}

#[test]
fn hybrid_multiplies_by_the_scale_of_the_row() {
    let scales = [1.0, 0.5, 2.0, 0.125];
    for zero_points in [&[0i64][..], &[0, 0, 0, 0]] {
        let op = lookup_op(i8_table(&scales, zero_points), 3, DataType::F32, &[3, 3]);
        assert_eq!(select(&op).unwrap().name(), "rust/embedding_lookup_hybrid");
        let out = run1::<f32>(&op, &[buf(&[3i32, 1, 2])]);
        assert_bits(
            &out,
            &[1.25, 2.5, 3.75, -0.5, -1.0, -1.5, 254.0, -256.0, 0.0],
        );
    }
}

#[test]
fn hybrid_reads_a_uint8_table_as_signed_like_litert() {
    let values: [u8; 6] = [1, 127, 128, 255, 0, 200];
    let table = konst(q(t(1, DataType::U8, &[2, 3]), 0.5, 0), &values);
    let op = lookup_op(table, 2, DataType::F32, &[2, 3]);
    let out = run1::<f32>(&op, &[buf(&[1i32, 0])]);
    assert_bits(&out, &[-0.5, 0.0, -28.0, 0.5, 63.5, -64.0]);
}

#[test]
fn an_index_outside_the_table_is_an_error() {
    for (bad, position) in [([0i32, 4, 1], 1), ([0, 1, -1], 2), ([i32::MIN, 0, 0], 0)] {
        for table in [f32_table(), i8_table(&[0.25], &[0])] {
            let op = lookup_op(table, 3, DataType::F32, &[3, 3]);
            let err = run(&op, &[buf(&bad)]).unwrap_err();
            assert_eq!(err.code, ErrorCode::InvalidArgument);
            assert_eq!(err.detail, Detail::IndexOutOfRange { index: position });
        }
    }
}

#[test]
fn the_rows_before_a_bad_index_are_in_the_output() {
    for (table, row) in [
        (f32_table(), [0.0f32, 1.0, 2.0]),
        (i8_table(&[0.25], &[0]), [0.25, 0.5, 0.75]),
    ] {
        let op = lookup_op(table, 3, DataType::F32, &[3, 3]);
        let (result, outputs) = run_keeping_outputs(&op, &[buf(&[0i32, 4, 1])]).unwrap();
        assert_eq!(
            result.unwrap_err().detail,
            Detail::IndexOutOfRange { index: 1 }
        );
        let out = &*outputs[0];
        assert_bits(&view::<f32>(&out[..12]), &row);
        // The kernel stops at the bad index: the next rows are not written.
        assert!(out[12..].iter().all(|&b| b == 0x5a));
    }
}

#[test]
fn every_index_is_outside_an_empty_table() {
    let table = konst::<f32>(t(1, DataType::F32, &[0, 3]), &[]);
    let op = lookup_op(table, 1, DataType::F32, &[1, 3]);
    let err = run(&op, &[buf(&[0i32])]).unwrap_err();
    assert_eq!(err.detail, Detail::IndexOutOfRange { index: 0 });
}

#[test]
fn refuses_what_litert_refuses_or_does_not_define() {
    let dense = |table: TensorDesc<'static>, out: DataType| lookup_op(table, 2, out, &[2, 3]);
    let refused = |op: &OpDesc<'static, 'static>| assert!(select(op).is_none(), "{op:?}");

    // Indices that are not int32 or not a vector.
    let mut op1 = dense(f32_table(), DataType::F32);
    op1.inputs = Box::leak(Box::new([
        Some(t(0, DataType::I64, &[2])),
        Some(f32_table()),
    ]));
    refused(&op1);
    let mut op2 = dense(f32_table(), DataType::F32);
    op2.inputs = Box::leak(Box::new([
        Some(t(0, DataType::I32, &[1, 2])),
        Some(f32_table()),
    ]));
    refused(&op2);
    // A table of rank 1.
    let flat = konst(t(1, DataType::F32, &[12]), &[0f32; 12]);
    refused(&dense(flat, DataType::F32));
    // A wrong output shape: its first dimension, a trailing one, and its rank.
    refused(&lookup_op(f32_table(), 2, DataType::F32, &[3, 3]));
    refused(&lookup_op(f32_table(), 2, DataType::F32, &[2, 4]));
    refused(&lookup_op(f32_table(), 2, DataType::F32, &[6]));
    // A float table with an output of another type, and the reverse.
    refused(&dense(f32_table(), DataType::I32));
    refused(&dense(f32_table(), DataType::F16));
    refused(&dense(i8_table(&[0.25], &[0]), DataType::I32));
    refused(&dense(i8_table(&[0.25], &[0]), DataType::F16));
    // A packed int4 table, and a table of float32 values with a float32 output but one scale per
    // row (LiteRT checks that the table can be dequantized).
    refused(&dense(
        konst(t(1, DataType::I4, &[4, 3]), &[0u8; 6]),
        DataType::I4,
    ));
    refused(&dense(
        konst(
            qc(t(1, DataType::F32, &[4, 3]), &[1.0; 4], &[0; 4], 0),
            &[0f32; 12],
        ),
        DataType::F32,
    ));
    // An int8 row copy with one scale per row: LiteRT needs a float output for it.
    refused(&dense(i8_table(&[1.0; 4], &[0; 4]), DataType::I8));
    // A hybrid table with a zero point, without quantization, without a zero point, with scales
    // for the wrong axis or the wrong number of rows, or with the wrong number of zero points.
    refused(&dense(i8_table(&[0.25], &[1]), DataType::F32));
    refused(&dense(i8_table(&[1.0; 4], &[3, 0, 0, 0]), DataType::F32));
    let values = [0i8; 12];
    refused(&dense(
        konst(t(1, DataType::I8, &[4, 3]), &values),
        DataType::F32,
    ));
    refused(&dense(i8_table(&[0.25], &[]), DataType::F32));
    refused(&dense(i8_table(&[1.0; 3], &[0; 3]), DataType::F32));
    refused(&dense(i8_table(&[1.0; 4], &[0; 3]), DataType::F32));
    refused(&dense(i8_table(&[1.0; 4], &[0; 2]), DataType::F32));
    let per_column = konst(
        qc(t(1, DataType::I8, &[4, 3]), &[1.0; 4], &[0; 4], 1),
        &values,
    );
    refused(&dense(per_column, DataType::F32));
    // Anything else that is dequantized: an int16 table, an int4 table.
    refused(&dense(
        konst(q(t(1, DataType::I16, &[4, 3]), 0.5, 0), &[0i16; 12]),
        DataType::F32,
    ));
    refused(&dense(
        konst(q(t(1, DataType::I4, &[4, 3]), 0.5, 0), &[0u8; 6]),
        DataType::F32,
    ));
    // One input, three inputs.
    let mut op3 = dense(f32_table(), DataType::F32);
    op3.inputs = &op3.inputs[..1];
    refused(&op3);
    let mut op4 = dense(f32_table(), DataType::F32);
    op4.inputs = Box::leak(
        [op4.inputs[0], op4.inputs[1], op4.inputs[1]]
            .to_vec()
            .into_boxed_slice(),
    );
    refused(&op4);
}

#[test]
fn plans_the_scales_of_a_table_quantized_per_row() {
    let per_row = lookup_op(i8_table(&[1.0; 4], &[0; 4]), 2, DataType::F32, &[2, 3]);
    let per_tensor = lookup_op(i8_table(&[1.0], &[0]), 2, DataType::F32, &[2, 3]);
    let (a, b) = (
        select(&per_row).unwrap().plan(&per_row).unwrap(),
        select(&per_tensor).unwrap().plan(&per_tensor).unwrap(),
    );
    // The header is the same, the scales of the four rows follow it.
    assert_eq!(a.persistent - b.persistent, 4 * 4);
    assert_eq!(a.scratch + b.scratch, 0);
    let copy = lookup_op(f32_table(), 2, DataType::F32, &[2, 3]);
    assert_eq!(select(&copy).unwrap().plan(&copy).unwrap().scratch, 0);
}
