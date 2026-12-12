//! `BROADCAST_TO`: hand-computed results and what the backend refuses. The golden cases cover the
//! results against LiteRT.

use super::*;

/// `BROADCAST_TO` of an input of type `dtype` and shape `shape`, with the constant shape tensor
/// `wanted` and an output tensor of shape `out`.
fn broadcast_op(
    dtype: DataType,
    shape: &[i32],
    wanted: &[i32],
    out: &[i32],
) -> OpDesc<'static, 'static> {
    op(
        BuiltinOp::BROADCAST_TO,
        OpOptions::None,
        &[
            Some(t(0, dtype, shape)),
            Some(konst(t(1, DataType::I32, &[wanted.len() as i32]), wanted)),
        ],
        &[t(2, dtype, out)],
    )
}

#[test]
fn repeats_a_row_along_a_new_axis() {
    // The rank grows: [3] to [2, 3].
    let op = broadcast_op(DataType::I32, &[3], &[2, 3], &[2, 3]);
    assert_eq!(select(&op).unwrap().name(), "rust/broadcast_to");
    assert_eq!(run1::<i32>(&op, &[buf(&[1i32, 2, 3])]), [1, 2, 3, 1, 2, 3]);
}

#[test]
fn repeats_along_several_axes() {
    // [2, 1, 3, 1] to [2, 2, 3, 2]: the axes of 1 are repeated, the others are kept.
    let op = broadcast_op(DataType::I32, &[2, 1, 3, 1], &[2, 2, 3, 2], &[2, 2, 3, 2]);
    let out = run1::<i32>(&op, &[buf(&[0i32, 1, 2, 3, 4, 5])]);
    let expected: Vec<i32> = (0..2)
        .flat_map(|a| (0..2).flat_map(move |_| (0..3).flat_map(move |c| [a * 3 + c; 2])))
        .collect();
    assert_eq!(out, expected);
}

#[test]
fn repeats_the_heads_of_grouped_query_attention() {
    // [1, 2, 1, 2, 2] to [1, 2, 3, 2, 2]: each head is repeated three times in a row.
    let op = broadcast_op(
        DataType::F32,
        &[1, 2, 1, 2, 2],
        &[1, 2, 3, 2, 2],
        &[1, 2, 3, 2, 2],
    );
    let input: Vec<f32> = (0..8).map(|v| v as f32).collect();
    let out = run1::<f32>(&op, &[buf(&input)]);
    let expected: Vec<f32> = (0..2)
        .flat_map(|head| (0..3).flat_map(move |_| (0..4).map(move |i| (head * 4 + i) as f32)))
        .collect();
    assert_eq!(out, expected);
}

#[test]
fn a_same_shape_is_a_copy() {
    let op = broadcast_op(DataType::I16, &[2, 3], &[2, 3], &[2, 3]);
    assert_eq!(
        run1::<i16>(&op, &[buf(&[1i16, -2, 3, -4, 5, -6])]),
        [1, -2, 3, -4, 5, -6]
    );
}

#[test]
fn a_scalar_is_repeated_to_every_element() {
    let op = broadcast_op(DataType::I8, &[], &[2, 2], &[2, 2]);
    assert_eq!(run1::<i8>(&op, &[buf(&[-7i8])]), [-7; 4]);
    let op = broadcast_op(DataType::I32, &[], &[], &[]);
    assert_eq!(run1::<i32>(&op, &[buf(&[9i32])]), [9]);
}

#[test]
fn copies_elements_of_every_size_and_ignores_the_quantization() {
    for (dtype, size) in [
        (DataType::I8, 1),
        (DataType::I16, 2),
        (DataType::F32, 4),
        (DataType::I64, 8),
    ] {
        let op = broadcast_op(dtype, &[2, 1], &[2, 2], &[2, 2]);
        let input: Vec<u8> = (1..=2 * size as u8).collect();
        let out = run(&op, &[buf(&input)]).unwrap()[0].to_vec();
        let (first, second) = input.split_at(size);
        let expected: Vec<u8> = [first, first, second, second].concat();
        assert_eq!(out, expected, "{dtype:?}");
    }
    let mut op = broadcast_op(DataType::I8, &[1, 2], &[2, 2], &[2, 2]);
    // The quantization of the output is not the one of the input, as LiteRT allows.
    op.outputs = Box::leak(Box::new([q(t(2, DataType::I8, &[2, 2]), 0.5, 3)]));
    assert_eq!(run1::<i8>(&op, &[buf(&[1i8, 2])]), [1, 2, 1, 2]);
}

#[test]
fn an_empty_output_is_empty() {
    let op = broadcast_op(DataType::F32, &[1, 3], &[0, 3], &[0, 3]);
    assert!(run1::<f32>(&op, &[buf(&[1f32, 2., 3.])]).is_empty());
}

#[test]
fn reads_an_int64_shape() {
    let op = op(
        BuiltinOp::BROADCAST_TO,
        OpOptions::None,
        &[
            Some(t(0, DataType::I32, &[1, 2])),
            Some(konst(t(1, DataType::I64, &[2]), &[2i64, 2])),
        ],
        &[t(2, DataType::I32, &[2, 2])],
    );
    assert_eq!(run1::<i32>(&op, &[buf(&[4i32, 5])]), [4, 5, 4, 5]);
}

#[test]
fn refuses_what_litert_refuses() {
    let good = |shape: &[i32], wanted: &[i32], out: &[i32]| {
        select(&broadcast_op(DataType::I32, shape, wanted, out)).is_some()
    };
    assert!(good(&[1, 3], &[2, 3], &[2, 3]));
    // A dimension of the input that is neither 1 nor the wanted one.
    assert!(!good(&[2, 3], &[2, 4], &[2, 4]));
    assert!(!good(&[2], &[3], &[3]));
    // The output has fewer dimensions than the input.
    assert!(!good(&[2, 3], &[3], &[3]));
    // The output tensor of the model is not the shape that the shape tensor gives.
    assert!(!good(&[1, 3], &[2, 3], &[2, 4]));
    assert!(!good(&[1, 3], &[2, 3], &[6]));
    // A negative dimension.
    assert!(!good(&[1, 3], &[-1, 3], &[1, 3]));

    let with = |input: TensorDesc<'static>, shape: TensorDesc<'static>, out: DataType| {
        let op = op(
            BuiltinOp::BROADCAST_TO,
            OpOptions::None,
            &[Some(input), Some(shape)],
            &[t(2, out, &[2, 3])],
        );
        select(&op).is_some()
    };
    let shape = || konst(t(1, DataType::I32, &[2]), &[2i32, 3]);
    assert!(with(t(0, DataType::I32, &[3]), shape(), DataType::I32));
    // The type of the output is not the one of the input.
    assert!(!with(t(0, DataType::I32, &[3]), shape(), DataType::F32));
    // A shape that is not int32 or int64, that is not a vector, or that is not constant.
    assert!(!with(
        t(0, DataType::I32, &[3]),
        konst(t(1, DataType::I16, &[2]), &[2i16, 3]),
        DataType::I32
    ));
    assert!(!with(
        t(0, DataType::I32, &[3]),
        konst(t(1, DataType::I32, &[1, 2]), &[2i32, 3]),
        DataType::I32
    ));
    assert!(!with(
        t(0, DataType::I32, &[3]),
        t(1, DataType::I32, &[2]),
        DataType::I32
    ));
    // An int64 value that does not fit in an int32.
    assert!(!with(
        t(0, DataType::I32, &[3]),
        konst(t(1, DataType::I64, &[2]), &[2i64, 3 + (1 << 32)]),
        DataType::I32
    ));
    // The wrong number of inputs.
    let op = op(
        BuiltinOp::BROADCAST_TO,
        OpOptions::None,
        &[Some(t(0, DataType::I32, &[3]))],
        &[t(2, DataType::I32, &[2, 3])],
    );
    assert!(select(&op).is_none());
}
