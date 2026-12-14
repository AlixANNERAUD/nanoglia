//! Unit tests of the attention matcher, on decompositions built in memory: the template of
//! `tools/oracle/generate.py` (`sdpa_decomposition`, the operators that litert-torch writes), and
//! changes of it that the fused kernel does not compute the same way.

use super::*;
use nanoglia_core::Quantization;

/// The value of the two scale constants (`sqrt(1 / sqrt(8))` as written by litert-torch).
const SCALE: f32 = 0.594_603_54;

/// A decomposition in memory.
#[derive(Clone, Default)]
struct Fake {
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    tensors: Vec<TensorDesc<'static>>,
    nodes: Vec<Node<'static>>,
}

impl Decomposition<'static> for Fake {
    fn parameters<const I: usize, const O: usize>(&self) -> Option<([i32; I], [i32; O])> {
        Some((
            self.inputs.clone().try_into().ok()?,
            self.outputs.clone().try_into().ok()?,
        ))
    }

    fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn node(&self, op: usize) -> Option<Node<'static>> {
        self.nodes.get(op).copied()
    }

    fn tensor_total(&self) -> usize {
        self.tensors.len()
    }

    fn tensor_desc(&self, t: usize) -> Option<(TensorDesc<'static>, bool)> {
        self.tensors.get(t).map(|&desc| (desc, false))
    }
}

impl Fake {
    fn add_tensor(&mut self, dtype: DataType, dims: &[i32], data: Option<Vec<u8>>) -> i32 {
        let index = self.tensors.len();
        self.tensors.push(TensorDesc {
            index: index as u32,
            dtype,
            dims: Dims::new(dims).unwrap(),
            quant: Quantization::NONE,
            data: data.map(|bytes| &*Box::leak(bytes.into_boxed_slice())),
            name: "",
        });
        index as i32
    }

    fn act(&mut self, dims: &[i32]) -> i32 {
        self.add_tensor(DataType::F32, dims, None)
    }

    fn ints(&mut self, values: &[i32]) -> i32 {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.add_tensor(DataType::I32, &[values.len() as i32], Some(bytes))
    }

    fn op(&mut self, code: BuiltinOp, options: OpOptions<'static>, inputs: &[i32], output: i32) {
        let mut slots = [-1; 2];
        slots[..inputs.len()].copy_from_slice(inputs);
        self.nodes.push(Node {
            code: OpCode::Builtin(code),
            options,
            inputs: slots,
            input_count: inputs.len(),
            output,
        });
    }

    /// The position of the operator whose output is tensor `t`.
    fn position(&self, t: i32) -> usize {
        self.nodes.iter().position(|node| node.output == t).unwrap()
    }

    /// The operator whose output is tensor `t`.
    fn producer(&mut self, t: i32) -> &mut Node<'static> {
        let position = self.position(t);
        &mut self.nodes[position]
    }

    /// The operator that reads tensor `t` as its first input.
    fn reader(&mut self, t: i32) -> &mut Node<'static> {
        self.nodes
            .iter_mut()
            .find(|node| node.inputs[0] == t)
            .unwrap()
    }

    /// Tensor `i` that the operator whose output is `t` reads.
    fn operand(&mut self, t: i32, i: usize) -> &mut TensorDesc<'static> {
        let operand = self.producer(t).inputs[i] as usize;
        &mut self.tensors[operand]
    }

    fn set_dims(&mut self, t: i32, dims: &[i32]) {
        self.tensors[t as usize].dims = Dims::new(dims).unwrap();
    }
}

/// The tensors of [`template`] that the tests change.
struct Tensors {
    query: i32,
    key_wide: i32,
    value_heads: i32,
    value_grouped: i32,
    value_repeated: i32,
    query_scaled: i32,
    query_heads: Option<i32>,
    key_scaled: i32,
    key_transposed: i32,
    query_batch: i32,
    key_batch: i32,
    scores: i32,
    masked: i32,
}

/// The decomposition of `sdpa_decomposition` in `tools/oracle/generate.py` for `batches`,
/// `query_length`, `heads`, `key_heads`, `key_length` and `head_size`, with a mask of shape
/// `mask`: one `MUL` of the query, its `TRANSPOSE` and the `TRANSPOSE` of the output only for
/// several query positions.
fn template(sizes: [i32; 6], mask: &[i32]) -> (Fake, Tensors) {
    let [b, t, h, k, s, d] = sizes;
    let (bh, g, prefill) = (b * h, h / k, t > 1);
    let mut f = Fake::default();
    let query = f.act(&[b, t, h, d]);
    let key = f.act(&[b, s, k, d]);
    let value = f.act(&[b, s, k, d]);
    let mask_input = f.act(mask);
    let heads_first = f.ints(&HEADS_FIRST);
    let scale = f.add_tensor(DataType::F32, &[], Some(SCALE.to_le_bytes().to_vec()));
    let swap = f.ints(&SWAP_LAST);
    let shape = f.ints(&[0]);
    let repeated_shape = f.ints(&[b, k, g, s, d]);
    let key_heads = f.act(&[b, k, s, d]);
    let value_heads = f.act(&[b, k, s, d]);
    let key_grouped = f.act(&[b, k, 1, s, d]);
    let key_repeated = f.act(&[b, k, g, s, d]);
    let key_wide = f.act(&[b, h, s, d]);
    let value_grouped = f.act(&[b, k, 1, s, d]);
    let value_repeated = f.act(&[b, k, g, s, d]);
    let query_scaled = f.act(&[b, t, h, d]);
    let query_heads = prefill.then(|| f.act(&[b, h, t, d]));
    let key_scaled = f.act(&[b, h, s, d]);
    let key_transposed = f.act(&[b, h, d, s]);
    let query_batch = f.act(&[bh, t, d]);
    let key_batch = f.act(&[bh, d, s]);
    let scores = f.act(&[bh, t, s]);
    // The broadcast of the scores and the mask, as `ADD` computes it.
    let rank = mask.len().max(3);
    let mut masked_dims = vec![1; rank];
    for (i, dim) in masked_dims.iter_mut().rev().enumerate() {
        let score = [s, t, bh].get(i).copied().unwrap_or(1);
        let m = mask.len().checked_sub(i + 1).map_or(1, |j| mask[j]);
        *dim = score.max(m);
    }
    let masked = f.act(&masked_dims);
    let probabilities = f.act(&masked_dims);
    let probabilities_batch = f.act(&[bh, t, s]);
    let value_batch = f.act(&[bh, s, d]);
    let context = f.act(&[bh, t, d]);
    let context_heads = prefill.then(|| f.act(&[b, h, t, d]));
    let output = f.act(&[b, t, h, d]);

    use BuiltinOp as Op;
    let n = OpOptions::None;
    f.op(Op::TRANSPOSE, n, &[key, heads_first], key_heads);
    f.op(Op::TRANSPOSE, n, &[value, heads_first], value_heads);
    f.op(Op::RESHAPE, n, &[key_heads, shape], key_grouped);
    let operands = [key_grouped, repeated_shape];
    f.op(Op::BROADCAST_TO, n, &operands, key_repeated);
    f.op(Op::RESHAPE, n, &[key_repeated, shape], key_wide);
    f.op(Op::RESHAPE, n, &[value_heads, shape], value_grouped);
    let operands = [value_grouped, repeated_shape];
    f.op(Op::BROADCAST_TO, n, &operands, value_repeated);
    f.op(Op::MUL, PLAIN, &[query, scale], query_scaled);
    if let Some(query_heads) = query_heads {
        f.op(Op::TRANSPOSE, n, &[query_scaled, heads_first], query_heads);
    }
    f.op(Op::MUL, PLAIN, &[key_wide, scale], key_scaled);
    f.op(Op::TRANSPOSE, n, &[key_scaled, swap], key_transposed);
    let query_matrix = query_heads.unwrap_or(query_scaled);
    f.op(Op::RESHAPE, n, &[query_matrix, shape], query_batch);
    f.op(Op::RESHAPE, n, &[key_transposed, shape], key_batch);
    f.op(Op::BATCH_MATMUL, PRODUCT, &[query_batch, key_batch], scores);
    f.op(Op::ADD, PLAIN, &[scores, mask_input], masked);
    let softmax = OpOptions::Softmax { beta: 1.0 };
    f.op(Op::SOFTMAX, softmax, &[masked], probabilities);
    f.op(Op::RESHAPE, n, &[probabilities, shape], probabilities_batch);
    f.op(Op::RESHAPE, n, &[value_repeated, shape], value_batch);
    let operands = [probabilities_batch, value_batch];
    f.op(Op::BATCH_MATMUL, PRODUCT, &operands, context);
    match context_heads {
        Some(heads) => {
            f.op(Op::RESHAPE, n, &[context, shape], heads);
            f.op(Op::TRANSPOSE, n, &[heads, heads_first], output);
        }
        None => f.op(Op::RESHAPE, n, &[context, shape], output),
    }
    f.inputs = vec![query, key, value, mask_input];
    f.outputs = vec![output];
    let tensors = Tensors {
        query,
        key_wide,
        value_heads,
        value_grouped,
        value_repeated,
        query_scaled,
        query_heads,
        key_scaled,
        key_transposed,
        query_batch,
        key_batch,
        scores,
        masked,
    };
    (f, tensors)
}

/// One query position, 4 query heads over 2 key heads, 11 keys of 8 values: the golden case
/// `composite_sdpa_decode_gqa_f32`.
const DECODE: [i32; 6] = [1, 1, 4, 2, 11, 8];
/// Five query positions and a head size of 13: the golden case `composite_sdpa_prefill_f32`.
const PREFILL: [i32; 6] = [1, 5, 4, 2, 11, 13];

fn decode() -> (Fake, Tensors) {
    template(DECODE, &[1, 1, 1, 11])
}

fn prefill() -> (Fake, Tensors) {
    template(PREFILL, &[1, 1, 5, 11])
}

fn accepted(f: &Fake) -> bool {
    attention(f).is_some()
}

/// Whether the matcher refuses decomposition `case`, which it accepts, after `change`: the
/// change alone makes it refuse.
fn refused(case: (Fake, Tensors), change: impl FnOnce(&mut Fake, &Tensors)) -> bool {
    let (mut f, tensors) = case;
    assert!(accepted(&f), "the template before the change");
    change(&mut f, &tensors);
    !accepted(&f)
}

/// Whether the matcher still accepts decomposition `case` after `change`.
fn still_accepted(case: (Fake, Tensors), change: impl FnOnce(&mut Fake, &Tensors)) -> bool {
    !refused(case, change)
}

#[test]
fn the_templates_are_recognized() {
    let expected = Some(AttentionOptions::new(SCALE, SCALE, 1.0));
    assert_eq!(attention(&decode().0), expected);
    assert_eq!(attention(&prefill().0), expected);
    // Multi-head (one key head per query head), multi-query (one key head) attention, and
    // masks of each rank that broadcast.
    for sizes in [[1, 1, 4, 4, 11, 8], [1, 3, 4, 1, 6, 8], [1, 1, 1, 1, 5, 3]] {
        for mask in [&[1, 1, 1, sizes[4]][..], &[sizes[1], sizes[4]], &[1]] {
            assert!(accepted(&template(sizes, mask).0), "{sizes:?} {mask:?}");
        }
    }
    // A mask for each head and query position.
    assert!(accepted(&template(PREFILL, &[1, 4, 5, 11]).0));
}

#[test]
fn the_options_come_from_the_constants_and_the_softmax() {
    let (mut f, tensors) = prefill();
    // The query and the key get scales of their own: a second constant for the key.
    let key_scale = f.add_tensor(DataType::F32, &[1], Some(0.25f32.to_le_bytes().to_vec()));
    f.producer(tensors.key_scaled).inputs[1] = key_scale;
    f.reader(tensors.masked).options = OpOptions::Softmax { beta: 0.5 };
    assert_eq!(attention(&f), Some(AttentionOptions::new(SCALE, 0.25, 0.5)));
}

#[test]
fn independent_operators_can_come_in_another_order() {
    // The operators of the value before those of the key: a stable sort keeps the others in
    // their order.
    assert!(still_accepted(decode(), |f, t| {
        let value = [t.value_heads, t.value_grouped, t.value_repeated];
        f.nodes.sort_by_key(|node| !value.contains(&node.output));
        assert_eq!(f.nodes[0].output, t.value_heads);
    }));
    // The RESHAPE of the query after the one of the key.
    assert!(still_accepted(decode(), |f, t| {
        let (query, key) = (f.position(t.query_batch), f.position(t.key_batch));
        assert!(query < key);
        f.nodes.swap(query, key);
    }));
    // An operator before the one that makes its input: the BROADCAST_TO of the value before
    // its RESHAPE.
    assert!(refused(decode(), |f, t| {
        let (reshape, broadcast) = (f.position(t.value_grouped), f.position(t.value_repeated));
        f.nodes.swap(reshape, broadcast);
    }));
}

#[test]
fn several_batches_need_a_mask_shared_by_the_batches_and_the_heads() {
    let sizes = [2, 5, 4, 2, 11, 13];
    assert!(accepted(&template(sizes, &[1, 1, 5, 11]).0));
    assert!(accepted(&template(sizes, &[5, 11]).0));
    // `ADD` gives `[2, 8, 5, 11]`: more elements than the scores.
    assert!(!accepted(&template(sizes, &[2, 1, 5, 11]).0));
    // `ADD` reads mask `b * 4 + h` for batch `b` and head `h`, the kernel mask `h`.
    assert!(!accepted(&template(sizes, &[1, 8, 5, 11]).0));
    // With one batch, a mask for each head is read the same way.
    assert!(accepted(&template(PREFILL, &[1, 4, 5, 11]).0));
}

#[test]
fn a_wrong_shape_is_refused() {
    // The same elements in another shape.
    assert!(refused(decode(), |f, t| f.set_dims(t.key_wide, &[1, 4, 8, 11])));
    assert!(refused(decode(), |f, t| f.set_dims(t.scores, &[4, 11, 1])));
    // The output must have the shape of the query.
    assert!(refused(decode(), |f, _| {
        let output = f.outputs[0];
        f.set_dims(output, &[1, 4, 1, 8]);
    }));
    // A mask that does not broadcast to the scores.
    assert!(!accepted(&template(DECODE, &[1, 1, 1, 10]).0));
    // A key head count that does not divide the query heads.
    assert!(!accepted(&template([1, 1, 4, 3, 11, 8], &[1, 1, 1, 11]).0));
}

#[test]
fn a_missing_multiplication_is_refused() {
    // Without the MUL of the key, the TRANSPOSE reads the repeated key.
    assert!(refused(decode(), |f, t| {
        f.nodes.retain(|node| node.output != t.key_scaled);
        f.producer(t.key_transposed).inputs[0] = t.key_wide;
    }));
    // Without the MUL of the query, the RESHAPE reads the query.
    assert!(refused(decode(), |f, t| {
        f.nodes.retain(|node| node.output != t.query_scaled);
        f.reader(t.query_scaled).inputs[0] = t.query;
    }));
}

/// Moves the `MUL` that makes `scaled` from `input` after the `TRANSPOSE` that reads `scaled`
/// and makes `transposed`: the `TRANSPOSE` reads `input` and makes `scaled`, now of shape
/// `dims`, and the `MUL` reads it and makes `transposed`.
fn multiply_after_transpose(f: &mut Fake, input: i32, scaled: i32, transposed: i32, dims: &[i32]) {
    let multiply = f.position(scaled);
    let transpose = f.position(transposed);
    f.nodes[transpose].inputs[0] = input;
    f.nodes[transpose].output = scaled;
    f.nodes[multiply].inputs[0] = scaled;
    f.nodes[multiply].output = transposed;
    f.nodes.swap(multiply, transpose);
    f.set_dims(scaled, dims);
}

#[test]
fn a_multiplication_in_another_place_is_refused() {
    // The MUL of the key after its TRANSPOSE: the same values, not the template.
    assert!(refused(decode(), |f, t| {
        let (wide, scaled, transposed) = (t.key_wide, t.key_scaled, t.key_transposed);
        multiply_after_transpose(f, wide, scaled, transposed, &[1, 4, 8, 11]);
    }));
    // The MUL of the query after its TRANSPOSE.
    assert!(refused(prefill(), |f, t| {
        let heads = t.query_heads.unwrap();
        multiply_after_transpose(f, t.query, t.query_scaled, heads, &[1, 4, 5, 13]);
    }));
}

#[test]
fn a_query_reshaped_without_its_transpose_is_refused_for_several_positions() {
    // `[1, 5, 4, 13]` reshaped to `[4, 5, 13]` mixes the positions and the heads.
    assert!(refused(prefill(), |f, t| {
        let heads = t.query_heads.unwrap();
        f.nodes.retain(|node| node.output != heads);
        f.reader(heads).inputs[0] = t.query_scaled;
    }));
}

#[test]
fn each_operator_with_another_operand_count_or_options_is_refused() {
    let (template, _) = decode();
    for (i, node) in template.nodes.iter().enumerate() {
        let OpCode::Builtin(code) = node.code else {
            unreachable!()
        };
        // One input for two, or two for one. The kernel of RESHAPE ignores its shape input.
        if code != BuiltinOp::RESHAPE {
            let count = 3 - node.input_count;
            assert!(
                refused(decode(), |f, _| f.nodes[i].input_count = count),
                "{i}"
            );
        }
        // MUL, ADD, BATCH_MATMUL and SOFTMAX read their options.
        use BuiltinOp as Op;
        if matches!(code, Op::MUL | Op::ADD | Op::BATCH_MATMUL | Op::SOFTMAX) {
            assert!(
                refused(decode(), |f, _| f.nodes[i].options = OpOptions::None),
                "{i}"
            );
        }
    }
    // An operator that is not a step, built in or custom.
    assert!(refused(decode(), |f, _| f.nodes[0].code =
        OpCode::Builtin(BuiltinOp::TANH)));
    assert!(refused(decode(), |f, _| f.nodes[0].code = OpCode::Custom("test")));
}

#[test]
fn other_parameters_operands_and_constants_are_refused() {
    assert!(!accepted(&template(DECODE, &[]).0), "a mask of rank 0");
    let changes: [fn(&mut Fake, &Tensors); 12] = [
        // The key as the value, an output made by another step, too many tensors.
        |f, _| f.inputs[2] = f.inputs[1],
        |f, t| f.outputs[0] = t.query_scaled,
        |f, _| {
            while f.tensors.len() <= MAX_TENSORS {
                f.act(&[1]);
            }
        },
        // Steps that read a role that they do not take: the mask for the query, the query for
        // the grouped value, the operands of a product or of ADD in the other order.
        |f, t| f.producer(t.query_scaled).inputs[0] = f.inputs[3],
        |f, t| f.producer(t.value_repeated).inputs[0] = t.query,
        |f, t| f.producer(t.scores).inputs.swap(0, 1),
        |f, t| f.producer(t.masked).inputs.swap(0, 1),
        // A shape of RESHAPE that an operator would compute.
        |f, t| f.producer(t.key_batch).inputs[1] = f.add_tensor(DataType::I32, &[3], None),
        // A shape of BROADCAST_TO of another type or of 4 values, a scale of 2 values.
        |f, t| f.operand(t.value_repeated, 1).dtype = DataType::I64,
        |f, t| f.operand(t.value_repeated, 1).dtype = DataType::F32,
        |f, t| f.operand(t.value_repeated, 1).dims = Dims::new(&[4]).unwrap(),
        |f, t| f.operand(t.key_scaled, 1).dims = Dims::new(&[2]).unwrap(),
    ];
    for change in changes {
        assert!(refused(decode(), change));
    }
    // The shape input of a RESHAPE may be omitted.
    let omitted: fn(&mut Fake, &Tensors) = |f, t| f.producer(t.key_batch).inputs[1] = -1;
    assert!(still_accepted(decode(), omitted));
    // The inputs have no shape that a step makes.
    let (query, key) = (Dims::new(&[1, 1, 4, 8]), Dims::new(&[1, 11, 2, 8]));
    let (query, key, mask) = (query.unwrap(), key.unwrap(), Dims::new(&[11]).unwrap());
    let shapes = Shapes::new(&query, &key, &key, &mask, &query).unwrap();
    assert!(shapes.dims(Role::Mask).is_none());
}
