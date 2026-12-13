//! `DYNAMIC_UPDATE_SLICE`: hand-computed vectors, clamped start indices, every element size
//! against a reference written element by element, and what the backend refuses. The golden cases
//! of `testdata/` compare the kernel with LiteRT.

use super::*;
use nanoglia_core::ErrorCode;
use nanoglia_core::pod::cast_slice_mut;

/// `DYNAMIC_UPDATE_SLICE` of `dtype` tensors with the start indices `start`.
fn dus_op(
    dtype: DataType,
    input: &[i32],
    update: &[i32],
    start: TensorDesc<'static>,
) -> OpDesc<'static, 'static> {
    op(
        BuiltinOp::DYNAMIC_UPDATE_SLICE,
        OpOptions::None,
        &[
            Some(t(0, dtype, input)),
            Some(t(1, dtype, update)),
            Some(start),
        ],
        &[t(3, dtype, input)],
    )
}

fn start_vector(index_type: DataType, rank: usize) -> TensorDesc<'static> {
    t(2, index_type, &[rank as i32])
}

/// The output of an `i32` update with the start indices `start`.
fn update_i32(
    input: &[i32],
    input_dims: &[i32],
    update: &[i32],
    update_dims: &[i32],
    start: &[i32],
) -> Vec<i32> {
    let operator = dus_op(
        DataType::I32,
        input_dims,
        update_dims,
        start_vector(DataType::I32, input_dims.len()),
    );
    run1::<i32>(&operator, &[buf(input), buf(update), buf(start)])
}

#[test]
fn updates_a_matrix() {
    let input: Vec<i32> = (0..12).collect();
    let update = [100, 101, 102, 103];
    let run = |start: [i32; 2]| update_i32(&input, &[3, 4], &update, &[2, 2], &start);
    // At the start, in the middle and at the end.
    assert_eq!(run([0, 0]), [100, 101, 2, 3, 102, 103, 6, 7, 8, 9, 10, 11]);
    assert_eq!(run([1, 1]), [0, 1, 2, 3, 4, 100, 101, 7, 8, 102, 103, 11]);
    assert_eq!(run([1, 2]), [0, 1, 2, 3, 4, 5, 100, 101, 8, 9, 102, 103]);
    // An index below zero becomes zero, one above the last position becomes the last position.
    assert_eq!(run([-3, 9]), [0, 1, 100, 101, 4, 5, 102, 103, 8, 9, 10, 11]);
    assert_eq!(run([5, -1]), [0, 1, 2, 3, 100, 101, 6, 7, 102, 103, 10, 11]);
    assert_eq!(
        run([i32::MIN, i32::MAX]),
        [0, 1, 100, 101, 4, 5, 102, 103, 8, 9, 10, 11]
    );
}

#[test]
fn clamps_int64_start_indices() {
    let input: Vec<i32> = (0..12).collect();
    let operator = dus_op(
        DataType::I32,
        &[3, 4],
        &[2, 2],
        start_vector(DataType::I64, 2),
    );
    let run = |start: [i64; 2]| {
        run1::<i32>(
            &operator,
            &[buf(&input), buf(&[100i32, 101, 102, 103]), buf(&start)],
        )
    };
    assert_eq!(run([1, 1]), [0, 1, 2, 3, 4, 100, 101, 7, 8, 102, 103, 11]);
    // Values that do not fit an `i32` clamp like the others.
    let first = [100, 101, 2, 3, 102, 103, 6, 7, 8, 9, 10, 11];
    let last = [0, 1, 2, 3, 4, 5, 100, 101, 8, 9, 102, 103];
    assert_eq!(run([i64::MIN, i64::from(i32::MIN) - 1]), first);
    assert_eq!(run([i64::MAX, i64::MAX]), last);
    assert_eq!(run([1 << 40, 1 << 33]), last);
}

#[test]
fn start_indices_may_be_constant() {
    let input: Vec<i32> = (0..6).collect();
    let start = konst(start_vector(DataType::I32, 1), &[4]);
    let operator = dus_op(DataType::I32, &[6], &[2], start);
    // The vector is read like an activation, and clamped: [4, 5] is the last place for 2 values.
    assert_eq!(
        run1::<i32>(&operator, &[buf(&input), buf(&[-1i32, -2])]),
        [0, 1, 2, 3, -1, -2]
    );
}

#[test]
fn replaces_the_input_with_an_update_of_its_size() {
    let input: Vec<i32> = (0..6).collect();
    let update = [60, 61, 62, 63, 64, 65];
    // The start indices do not matter: they clamp to zero.
    for start in [[0, 0], [1, 2], [-4, 100]] {
        assert_eq!(
            update_i32(&input, &[2, 3], &update, &[2, 3], &start),
            update
        );
    }
    // A scalar: the start vector is empty.
    let scalar = dus_op(DataType::I32, &[], &[], start_vector(DataType::I32, 0));
    assert_eq!(
        run1::<i32>(&scalar, &[buf(&[1i32]), buf(&[9i32]), buf::<i32>(&[])]),
        [9]
    );
}

#[test]
fn empty_updates_change_nothing() {
    let input: Vec<i32> = (0..6).collect();
    assert_eq!(update_i32(&input, &[2, 3], &[], &[0, 3], &[1, 0]), input);
    assert_eq!(update_i32(&input, &[2, 3], &[], &[2, 0], &[0, 2]), input);
    // Both empty: nothing to copy.
    assert!(update_i32(&[], &[0, 3], &[], &[0, 3], &[0, 0]).is_empty());
}

#[test]
fn writes_one_position_of_a_key_value_cache() {
    // The cache of a decoding step: [1, 128, 4, 8] floats, one new position of [1, 1, 4, 8].
    let input: Vec<f32> = (0..128 * 32).map(|v| v as f32).collect();
    let update: Vec<f32> = (0..32).map(|v| -1.0 - v as f32).collect();
    let operator = dus_op(
        DataType::F32,
        &[1, 128, 4, 8],
        &[1, 1, 4, 8],
        start_vector(DataType::I32, 4),
    );
    // The indices of the other axes are zero in a model; any other value clamps to zero.
    for (position, start) in [
        (0, [0, 0, 0, 0]),
        (5, [0, 5, 0, 0]),
        (127, [0, 127, 0, 0]),
        (127, [0, 1000, 0, 0]),
        (9, [4, 9, 2, 7]),
    ] {
        let output = run1::<f32>(&operator, &[buf(&input), buf(&update), buf(&start)]);
        let mut expected = input.clone();
        expected[position * 32..(position + 1) * 32].copy_from_slice(&update);
        assert_bits(&output, &expected);
    }
}

#[test]
fn quantization_is_ignored() {
    // LiteRT does not compare the quantization of the operands: the bytes are copied.
    let operator = op(
        BuiltinOp::DYNAMIC_UPDATE_SLICE,
        OpOptions::None,
        &[
            Some(q(t(0, DataType::I8, &[4]), 0.5, 3)),
            Some(q(t(1, DataType::I8, &[2]), 0.25, -7)),
            Some(start_vector(DataType::I32, 1)),
        ],
        &[q(t(3, DataType::I8, &[4]), 0.125, 0)],
    );
    assert_eq!(
        run1::<i8>(
            &operator,
            &[buf(&[1i8, 2, 3, 4]), buf(&[-1i8, -2]), buf(&[1i32])]
        ),
        [1, -1, -2, 4]
    );
}

/// The output of the update, computed one element at a time.
fn reference(
    input: &[u8],
    input_dims: &[usize],
    update: &[u8],
    update_dims: &[usize],
    size: usize,
    start: &[i64],
) -> Vec<u8> {
    let mut output = input.to_vec();
    let rank = input_dims.len();
    let elements: usize = update_dims.iter().product();
    for flat in 0..elements {
        let (mut rest, mut position, mut stride) = (flat, 0, 1);
        for d in (0..rank).rev() {
            let coordinate = rest % update_dims[d];
            rest /= update_dims[d];
            let room = (input_dims[d] - update_dims[d]) as i64;
            let first = start[d].clamp(0, room) as usize;
            position += (first + coordinate) * stride;
            stride *= input_dims[d];
        }
        output[position * size..(position + 1) * size]
            .copy_from_slice(&update[flat * size..(flat + 1) * size]);
    }
    output
}

/// Distinct bytes for the tests of the element sizes.
fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
        .collect()
}

/// Start indices taken from a few interesting values: in range, negative, past the end.
fn starts(rank: usize, round: usize) -> Vec<i64> {
    const VALUES: [i64; 9] = [0, 1, 2, -1, 7, 100, i64::MAX, i64::MIN, 3];
    (0..rank)
        .map(|d| VALUES[(round * 5 + d * 2 + round / 3) % VALUES.len()])
        .collect()
}

#[test]
fn matches_the_reference_for_every_element_size_and_rank() {
    const SHAPES: &[(&[usize], &[usize])] = &[
        (&[5], &[2]),
        (&[5], &[5]),
        (&[3, 4], &[2, 2]),
        (&[3, 4], &[3, 2]),
        (&[3, 4], &[1, 4]),
        (&[2, 3, 4], &[1, 2, 4]),
        (&[2, 3, 4], &[2, 3, 1]),
        (&[2, 3, 4], &[2, 1, 4]),
        (&[1, 6, 4, 8], &[1, 1, 4, 8]),
        (&[2, 2, 3, 2, 2], &[1, 2, 1, 2, 2]),
        (&[2, 1, 3, 2, 2, 3], &[1, 1, 2, 1, 2, 3]),
        (&[3, 4], &[0, 4]),
        (&[4, 3], &[2, 0]),
    ];
    let types = [
        DataType::Bool,
        DataType::I8,
        DataType::U8,
        DataType::I16,
        DataType::F16,
        DataType::BF16,
        DataType::U16,
        DataType::I32,
        DataType::F32,
        DataType::U32,
        DataType::I64,
        DataType::F64,
        DataType::U64,
    ];
    for dtype in types {
        let size = dtype.size().unwrap();
        for &(input_dims, update_dims) in SHAPES {
            let rank = input_dims.len();
            let signed = |dims: &[usize]| dims.iter().map(|&d| d as i32).collect::<Vec<_>>();
            let (in_shape, up_shape) = (signed(input_dims), signed(update_dims));
            let input = pattern(input_dims.iter().product::<usize>() * size, 3);
            let update = pattern(update_dims.iter().product::<usize>() * size, 201);
            for index_type in [DataType::I32, DataType::I64] {
                let operator = dus_op(dtype, &in_shape, &up_shape, start_vector(index_type, rank));
                for round in 0..12 {
                    let start = starts(rank, round);
                    let index_bytes: &[u8] = if index_type == DataType::I64 {
                        buf(&start)
                    } else {
                        // The `i32` indices that clamp like the `i64` ones.
                        let narrowed: Vec<i32> = start
                            .iter()
                            .map(|&s| s.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
                            .collect();
                        buf(&narrowed)
                    };
                    let output = run(&operator, &[buf(&input), buf(&update), index_bytes])
                        .unwrap()
                        .remove(0)
                        .to_vec();
                    let expected =
                        reference(&input, input_dims, &update, update_dims, size, &start);
                    assert_eq!(
                        output, expected,
                        "{dtype:?} {input_dims:?} {update_dims:?} {start:?} {index_type:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn refuses_what_litert_refuses() {
    let f32s = |index, dims: &[i32]| t(index, DataType::F32, dims);
    let start = |dims: &[i32], dtype| t(2, dtype, dims);
    let build = |input: TensorDesc<'static>,
                 update: TensorDesc<'static>,
                 start: TensorDesc<'static>,
                 output: TensorDesc<'static>| {
        op(
            BuiltinOp::DYNAMIC_UPDATE_SLICE,
            OpOptions::None,
            &[Some(input), Some(update), Some(start)],
            &[output],
        )
    };
    let good = || {
        build(
            f32s(0, &[3, 4]),
            f32s(1, &[2, 2]),
            start(&[2], DataType::I32),
            f32s(3, &[3, 4]),
        )
    };
    assert!(select(&good()).is_some());
    // int64 start indices are accepted, other types are not.
    let int64 = build(
        f32s(0, &[3, 4]),
        f32s(1, &[2, 2]),
        start(&[2], DataType::I64),
        f32s(3, &[3, 4]),
    );
    assert!(select(&int64).is_some());
    for dtype in [DataType::I16, DataType::I8, DataType::F32, DataType::Bool] {
        let wrong = build(
            f32s(0, &[3, 4]),
            f32s(1, &[2, 2]),
            start(&[2], dtype),
            f32s(3, &[3, 4]),
        );
        assert!(select(&wrong).is_none(), "{dtype:?}");
    }
    // The start indices are a vector with one value per dimension of the input.
    for dims in [&[3][..], &[1, 2], &[], &[0]] {
        let wrong = build(
            f32s(0, &[3, 4]),
            f32s(1, &[2, 2]),
            start(dims, DataType::I32),
            f32s(3, &[3, 4]),
        );
        assert!(select(&wrong).is_none(), "{dims:?}");
    }
    // The update has the rank of the input, and no dimension larger than its own.
    for dims in [&[2][..], &[1, 2, 2], &[4, 2], &[2, 5]] {
        let wrong = build(
            f32s(0, &[3, 4]),
            f32s(1, dims),
            start(&[2], DataType::I32),
            f32s(3, &[3, 4]),
        );
        assert!(select(&wrong).is_none(), "{dims:?}");
    }
    // The update has the type of the input, and so has the output, with the shape of the input.
    let wrong_update = build(
        f32s(0, &[3, 4]),
        t(1, DataType::I32, &[2, 2]),
        start(&[2], DataType::I32),
        f32s(3, &[3, 4]),
    );
    assert!(select(&wrong_update).is_none());
    let wrong_type = build(
        f32s(0, &[3, 4]),
        f32s(1, &[2, 2]),
        start(&[2], DataType::I32),
        t(3, DataType::I32, &[3, 4]),
    );
    assert!(select(&wrong_type).is_none());
    let wrong_shape = build(
        f32s(0, &[3, 4]),
        f32s(1, &[2, 2]),
        start(&[2], DataType::I32),
        f32s(3, &[4, 3]),
    );
    assert!(select(&wrong_shape).is_none());
    // Packed 4-bit integers have no size in bytes.
    let int4 = build(
        t(0, DataType::I4, &[3, 4]),
        t(1, DataType::I4, &[2, 2]),
        start(&[2], DataType::I32),
        t(3, DataType::I4, &[3, 4]),
    );
    assert!(select(&int4).is_none());
    // Dynamic dimensions, and a number of operands other than three.
    let dynamic = build(
        f32s(0, &[-1, 4]),
        f32s(1, &[2, 2]),
        start(&[2], DataType::I32),
        f32s(3, &[-1, 4]),
    );
    assert!(select(&dynamic).is_none());
    let mut two_inputs = good();
    two_inputs.inputs = &two_inputs.inputs[..2];
    assert!(select(&two_inputs).is_none());
    // A constant start vector must be aligned for its type.
    let mut misaligned = start(&[2], DataType::I32);
    let bytes = buf(&[0u8; 12]);
    misaligned.data = Some(&bytes[1..9]);
    let wrong = build(
        f32s(0, &[3, 4]),
        f32s(1, &[2, 2]),
        misaligned,
        f32s(3, &[3, 4]),
    );
    let err = (crate::dynamic_update_slice::DYNAMIC_UPDATE_SLICE.plan)(&wrong).unwrap_err();
    assert_eq!(err.detail, Detail::Misaligned { tensor: 2 });
    // The parameters hold byte counts in 32 bits: a larger operand is refused.
    let int64s = |index, dims: &[i32]| t(index, DataType::I64, dims);
    let huge = build(
        int64s(0, &[1 << 29]),
        int64s(1, &[1]),
        start(&[1], DataType::I32),
        int64s(3, &[1 << 29]),
    );
    assert!(select(&huge).is_none());
}

#[test]
fn evaluation_reports_short_buffers() {
    let operator = dus_op(
        DataType::I32,
        &[2, 3],
        &[1, 3],
        start_vector(DataType::I32, 2),
    );
    let input: Vec<i32> = (0..6).collect();
    // One start index is missing.
    let err = run(&operator, &[buf(&input), buf(&[7, 8, 9i32]), buf(&[1i32])]).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidArgument);
    // The update is too short.
    let err = run(&operator, &[buf(&input), buf(&[7i32]), buf(&[0i32, 0])]).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidArgument);
}

#[test]
fn evaluation_survives_corrupted_parameters() {
    let operator = dus_op(
        DataType::I32,
        &[2, 3],
        &[1, 3],
        start_vector(DataType::I32, 2),
    );
    let kernel = select(&operator).unwrap();
    let plan = kernel.plan(&operator).unwrap();
    let input = buf(&(0..6).collect::<Vec<i32>>());
    let update = buf(&[7i32, 8, 9]);
    let start = buf(&[1i32, 0]);
    // Words of the parameters: rank, element size, index size, 6 input dimensions, 6 update
    // dimensions, input bytes, update bytes.
    let corruptions: [&[(usize, u32)]; 4] = [
        // A rank above the maximum, and an unknown size of index.
        &[(0, 7)],
        &[(2, 3)],
        // A dimension of the input smaller than the one of the update.
        &[(3, 0)],
        // An element size that makes the update larger than the output.
        &[(1, u32::MAX)],
    ];
    for words in corruptions {
        let persist = zeroed(plan.persistent);
        kernel.prepare(&operator, persist).unwrap();
        for &(word, value) in words {
            cast_slice_mut::<u32>(persist).unwrap()[word] = value;
        }
        let inputs: [&[u8]; 3] = [input, update, start];
        let mut outputs: [&mut [u8]; 1] = [zeroed(24)];
        let mut ctx = EvalCtx {
            inputs: &inputs,
            outputs: &mut outputs,
            persist,
            scratch: zeroed(0),
            in_place: None,
        };
        let err = kernel.eval(&mut ctx).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidArgument, "{words:?}");
    }
}
