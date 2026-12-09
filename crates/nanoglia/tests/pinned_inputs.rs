//! Pinned inputs (`LoadOptions::with_pinned_inputs`): the memory planner never reuses their
//! memory, so their contents stay in the execution context from one inference to the next.

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{
    Detail, Encoding, ErrorCode, Graph, LoadOptions, MemoryRequirements, Registry, Target,
};

mod common;

const MLPERF_TINY: [&str; 4] = [
    "ad01_int8.tflite",
    "kws_ref_model.tflite",
    "pretrainedResnet_quant.tflite",
    "str_ww_ref_model.tflite",
];

fn model(name: &str) -> common::Aligned {
    common::Aligned::read(&common::repo_root().join("testdata/mlperf-tiny").join(name))
}

fn load<'m>(model: &'m [u8], pinned: &[usize]) -> nanoglia::Result<Graph<'m, Global>> {
    Graph::load_with_options(
        &Registry::default(),
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        LoadOptions::new().with_pinned_inputs(pinned),
        Global,
    )
}

/// Bytes that are not all equal, so that a tensor written over them shows.
fn pattern(len: usize, seed: u32) -> Vec<u8> {
    (0..len as u32)
        .map(|i| (i.wrapping_mul(seed).wrapping_add(7) % 251) as u8)
        .collect()
}

#[test]
fn a_pinned_input_keeps_its_bytes_across_two_computes() {
    let model = model("kws_ref_model.tflite");
    let data = pattern(490, 13);

    // Not pinned: the planner gives the memory of the input to later tensors.
    let graph = load(model.bytes(), &[]).unwrap();
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    ctx.set_input(0, &data).unwrap();
    ctx.compute().unwrap();
    let expected = ctx.output(0).unwrap().bytes().to_vec();
    assert_ne!(
        ctx.input_mut(0).unwrap().bytes_mut(),
        &data[..],
        "the model no longer reuses the memory of its input: choose another one"
    );
    // A second inference without writing the input again reads what the operators left there.
    ctx.compute().unwrap();
    assert_ne!(ctx.output(0).unwrap().bytes(), &expected[..]);

    // Pinned: the input is written once and stays.
    let pinned = load(model.bytes(), &[0]).unwrap();
    let mut ctx = pinned.init_execution_context_in(Global).unwrap();
    assert!(
        ctx.input_mut(0)
            .unwrap()
            .bytes_mut()
            .iter()
            .all(|&b| b == 0)
    );
    ctx.set_input(0, &data).unwrap();
    for _ in 0..2 {
        ctx.compute().unwrap();
        assert_eq!(ctx.input_mut(0).unwrap().bytes_mut(), &data[..]);
        assert_eq!(ctx.output(0).unwrap().bytes(), &expected[..]);
    }
    // Step by step too.
    while ctx.step().unwrap() == nanoglia::Step::Pending {}
    assert_eq!(ctx.input_mut(0).unwrap().bytes_mut(), &data[..]);
    assert_eq!(ctx.output(0).unwrap().bytes(), &expected[..]);
}

#[test]
fn pinning_gives_the_same_outputs_and_keeps_every_input() {
    for name in MLPERF_TINY {
        let model = model(name);
        let graph = load(model.bytes(), &[]).unwrap();
        let all: Vec<usize> = (0..graph.input_count()).collect();
        let pinned = load(model.bytes(), &all).unwrap();
        let inputs: Vec<Vec<u8>> = graph
            .inputs()
            .enumerate()
            .map(|(i, input)| pattern(input.byte_len().unwrap(), 17 + i as u32))
            .collect();

        let mut plain = graph.init_execution_context_in(Global).unwrap();
        let mut kept = pinned.init_execution_context_in(Global).unwrap();
        for (i, data) in inputs.iter().enumerate() {
            plain.set_input(i, data).unwrap();
            kept.set_input(i, data).unwrap();
        }
        plain.compute().unwrap();
        kept.compute().unwrap();
        for o in 0..graph.output_count() {
            assert_eq!(
                plain.output(o).unwrap().bytes(),
                kept.output(o).unwrap().bytes(),
                "{name}: output {o}"
            );
        }
        for (i, data) in inputs.iter().enumerate() {
            assert_eq!(kept.input_mut(i).unwrap().bytes_mut(), &data[..], "{name}");
        }

        // A pinned input shares its memory with no other tensor. The greedy planner does not
        // guarantee that the context grows, but it does for these models.
        let needs = pinned.memory_requirements();
        assert!(needs.context_bytes >= graph.memory_requirements().context_bytes);
        assert_eq!(needs.graph_bytes, graph.memory_requirements().graph_bytes);
        let computed = MemoryRequirements::compute_with_options(
            &Registry::default(),
            &[model.bytes()],
            Encoding::Autodetect,
            Target::Auto,
            LoadOptions::new().with_pinned_inputs(&all),
            Global,
        )
        .unwrap();
        assert_eq!(computed, needs, "{name}");
    }
}

#[test]
fn an_index_that_is_not_an_input_is_refused() {
    let model = model("kws_ref_model.tflite");
    for pinned in [&[1usize][..], &[0, 7], &[usize::MAX]] {
        let error = load(model.bytes(), pinned).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidArgument);
        let index = u32::try_from(pinned[pinned.len() - 1]).unwrap_or(u32::MAX);
        assert_eq!(error.detail, Detail::IndexOutOfRange { index });
        let error = MemoryRequirements::compute_with_options(
            &Registry::default(),
            &[model.bytes()],
            Encoding::Autodetect,
            Target::Auto,
            LoadOptions::new().with_pinned_inputs(pinned),
            Global,
        )
        .unwrap_err();
        assert_eq!(error.detail, Detail::IndexOutOfRange { index });
    }
    // An index may repeat.
    assert!(load(model.bytes(), &[0, 0]).is_ok());
    assert_eq!(LoadOptions::new(), LoadOptions::default());
}

/// A decode step of a small language model, one token at a time, its key and value caches kept
/// in pinned inputs: the test writes only the new row of each cache per token, and checks that
/// the logits are those of the same model fed the whole caches before every token.
///
/// The model is not committed (about 1.2 MB in float32). Run it with:
///
/// ```text
/// NANOGLIA_DECODE_MODEL=path/to/model.tflite \
///     cargo test --release -p nanoglia --test pinned_inputs -- --ignored --nocapture
/// ```
///
/// The model has four inputs, the token and the position (`int32[1]`) then the key and the
/// value caches (`float32[layers, heads, length, head_size]`, the value cache possibly
/// transposed to `[layers, heads, head_size, length]`), and three outputs: the logits
/// (`float32[1, vocabulary]`), then the new key and value rows (`float32[layers, heads,
/// head_size]`). The key cache is input 2 and the value cache input 3, unless their names say
/// otherwise (`value` in the name of input 2 or `key` in the name of input 3).
///
/// With `NANOGLIA_DECODE_REFERENCE` set to a directory holding `tokens.bin` (`int32`, the tokens
/// to feed) and `reference.bin` (`float32[tokens, vocabulary]`, reference logits), the test
/// feeds these tokens and also checks that the most likely token is the reference one at every
/// position. Without it, it feeds its own greedy continuation of token 1 for 100 positions.
#[test]
#[ignore = "needs a decode-step model: set NANOGLIA_DECODE_MODEL"]
fn a_key_value_cache_written_one_row_per_token() {
    let path = std::env::var_os("NANOGLIA_DECODE_MODEL").expect("set NANOGLIA_DECODE_MODEL");
    let model = common::Aligned::read(std::path::Path::new(&path));
    let reference = std::env::var_os("NANOGLIA_DECODE_REFERENCE").map(|directory| {
        let directory = std::path::PathBuf::from(directory);
        let read = |name: &str| std::fs::read(directory.join(name)).unwrap();
        let tokens: Vec<i32> = read("tokens.bin")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        let logits = floats(&read("reference.bin"));
        (tokens, logits)
    });

    let full = load(model.bytes(), &[]).unwrap();
    let (key, value) = {
        let name = |i: usize| full.input(i).unwrap().name;
        if name(2).contains("value") || name(3).contains("key") {
            (3, 2)
        } else {
            (2, 3)
        }
    };
    let pinned = load(model.bytes(), &[key, value]).unwrap();
    let key_dims: Vec<usize> = dims(&full, key);
    let value_dims: Vec<usize> = dims(&full, value);
    let [layers, heads, length, head_size] = key_dims[..] else {
        panic!("key cache of rank {}", key_dims.len());
    };
    let transposed = value_dims[2] == head_size && value_dims[3] == length && head_size != length;
    let vocabulary = full.output(0).unwrap().dims.as_slice()[1] as usize;

    let mut copied = full.init_execution_context_in(Global).unwrap();
    let mut kept = pinned.init_execution_context_in(Global).unwrap();
    // What feeding the whole caches needs: a copy of both caches outside the context.
    let mut key_cache = vec![0f32; layers * heads * length * head_size];
    let mut value_cache = vec![0f32; key_cache.len()];

    let positions = reference.as_ref().map_or(100, |(tokens, _)| tokens.len());
    assert!(positions <= length);
    let mut token = 1i32;
    let mut agree = 0;
    for position in 0..positions {
        if let Some((tokens, _)) = &reference {
            token = tokens[position];
        }
        for ctx in [&mut copied, &mut kept] {
            ctx.set_input(0, &token.to_le_bytes()).unwrap();
            ctx.set_input(1, &(position as i32).to_le_bytes()).unwrap();
        }
        copied.set_input(key, bytes(&key_cache)).unwrap();
        copied.set_input(value, bytes(&value_cache)).unwrap();
        copied.compute().unwrap();
        kept.compute().unwrap();

        let logits = floats(copied.output(0).unwrap().bytes());
        assert_eq!(
            kept.output(0).unwrap().bytes(),
            copied.output(0).unwrap().bytes(),
            "position {position}"
        );
        // The new rows feed both caches, so check them too: a wrong row would
        // otherwise go into both contexts and the logits would still agree.
        for output in [1, 2] {
            assert_eq!(
                kept.output(output).unwrap().bytes(),
                copied.output(output).unwrap().bytes(),
                "position {position}, output {output}"
            );
        }
        let keys = floats(kept.output(1).unwrap().bytes());
        let values = floats(kept.output(2).unwrap().bytes());
        let mut key_input = kept.input_mut(key).unwrap();
        let key_rows = key_input.as_mut_slice::<f32>().unwrap();
        for row in 0..layers * heads {
            for d in 0..head_size {
                let k = (row * length + position) * head_size + d;
                key_cache[k] = keys[row * head_size + d];
                key_rows[k] = keys[row * head_size + d];
            }
        }
        let mut value_input = kept.input_mut(value).unwrap();
        let value_rows = value_input.as_mut_slice::<f32>().unwrap();
        for row in 0..layers * heads {
            for d in 0..head_size {
                let v = if transposed {
                    (row * head_size + d) * length + position
                } else {
                    (row * length + position) * head_size + d
                };
                value_cache[v] = values[row * head_size + d];
                value_rows[v] = values[row * head_size + d];
            }
        }

        let best = argmax(&logits);
        match &reference {
            Some((_, expected)) => {
                let expected = &expected[position * vocabulary..(position + 1) * vocabulary];
                agree += usize::from(best == argmax(expected));
            }
            None => {
                agree += 1;
                token = best as i32;
            }
        }
    }
    let plain = full.memory_requirements();
    let needs = pinned.memory_requirements();
    let host = 4 * (key_cache.len() + value_cache.len());
    println!(
        "{positions} positions, most likely token as the reference at {agree}; caches fed whole: \
         graph {} + context {} bytes, plus {host} bytes of caches outside; caches pinned: graph \
         {} + context {} bytes",
        plain.graph_bytes, plain.context_bytes, needs.graph_bytes, needs.context_bytes
    );
    assert_eq!(agree, positions);
}

fn dims(graph: &Graph<'_, Global>, input: usize) -> Vec<usize> {
    let desc = graph.input(input).unwrap();
    desc.dims.as_slice().iter().map(|&d| d as usize).collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bytes(values: &[f32]) -> &[u8] {
    // SAFETY: any `f32` is 4 initialised bytes; the host is little-endian, as the models.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}
