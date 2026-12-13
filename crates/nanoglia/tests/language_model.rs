//! Greedy decoding of the random language model of `testdata/language-model`, written by
//! `tools/llm-export`: every step must give the logits that LiteRT's reference kernels computed
//! (`greedy_logits.bin`), bit for bit, and choose the same token (`greedy.json`).
//!
//! The model has one signature, `decode`, and is loaded without a signature key. The key and
//! value caches are pinned inputs: after each step, the test copies only the row that the step
//! wrote from each cache output into the cache input, as an application can.
//!
//! `NANOGLIA_LANGUAGE_MODEL_DIR` names another directory (an absolute path) with the same files, as
//! `tools/llm-export` writes them for another model (`export.py`, then `golden.py`).

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{Encoding, Graph, LoadOptions, Registry, Target};
use serde_json::Value;
use std::path::Path;

mod common;

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn greedy_decoding_matches_litert() {
    let directory = match std::env::var_os("NANOGLIA_LANGUAGE_MODEL_DIR") {
        Some(directory) => std::path::PathBuf::from(directory),
        None => common::repo_root().join("testdata/language-model"),
    };
    let model = common::Aligned::read(&directory.join("model.tflite"));
    let description = read_json(&directory.join("model.json"));
    let greedy = read_json(&directory.join("greedy.json"));
    let expected = std::fs::read(directory.join("greedy_logits.bin")).unwrap();

    // The index of each input, from the description that export.py writes.
    let inputs = description["inputs"].as_array().unwrap();
    let index = |name: &str| -> usize {
        let input = inputs.iter().find(|t| t["name"] == name).unwrap();
        input["index"].as_u64().unwrap() as usize
    };
    let caches: Vec<&str> = inputs
        .iter()
        .filter_map(|t| t["name"].as_str())
        .filter(|name| name.starts_with("kv_cache_"))
        .collect();
    let pinned: Vec<usize> = caches.iter().map(|name| index(name)).collect();
    let length = description["cache_length"].as_u64().unwrap() as usize;

    let graph = Graph::load_with_options(
        &Registry::default(),
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        LoadOptions::new().with_pinned_inputs(&pinned),
        Global,
    )
    .unwrap();
    assert_eq!(graph.signature_key(), Some("decode"));
    for (i, input) in graph.inputs().enumerate() {
        assert_eq!(index(input.name), i, "input {}", input.name);
    }
    let logits_output = graph.output_index("logits").unwrap();
    let cache_outputs: Vec<usize> = caches
        .iter()
        .map(|name| graph.output_index(name).unwrap())
        .collect();
    let mut context = graph.init_execution_context_in(Global).unwrap();

    let steps = greedy["steps"].as_u64().unwrap() as usize;
    let tokens = greedy["tokens"].as_array().unwrap();
    assert_eq!(tokens.len(), steps);
    assert_eq!(expected.len() % (steps * 4), 0);
    let vocabulary = expected.len() / 4 / steps;
    let mut token = greedy["first_token"].as_i64().unwrap() as i32;
    for step in 0..steps {
        context
            .set_input(index("tokens"), &token.to_le_bytes())
            .unwrap();
        context
            .set_input(index("input_pos"), &(step as i32).to_le_bytes())
            .unwrap();
        // 0 for the positions up to this one, -infinity after.
        let mask: Vec<u8> = (0..length)
            .map(|i| if i <= step { 0.0 } else { f32::NEG_INFINITY })
            .flat_map(f32::to_le_bytes)
            .collect();
        context.set_input(index("mask"), &mask).unwrap();
        context.compute().unwrap();

        let output = context.output(logits_output).unwrap();
        let logits = output.as_slice::<f32>().unwrap();
        assert_eq!(logits.len(), vocabulary, "step {step}");
        let row = expected[step * vocabulary * 4..(step + 1) * vocabulary * 4].chunks_exact(4);
        for (i, (actual, expected)) in logits.iter().zip(row).enumerate() {
            let expected = f32::from_le_bytes(expected.try_into().unwrap());
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "step {step}, logit {i}: {actual} instead of {expected}"
            );
        }
        // The first largest logit, as NumPy's `argmax`.
        let mut best = 0;
        for (i, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = i;
            }
        }
        assert_eq!(Some(best as u64), tokens[step].as_u64(), "step {step}");
        token = best as i32;

        // The step wrote the row of its position in each cache output: copy that row into the
        // pinned input, which keeps the rows of the steps before.
        for (&output, name) in cache_outputs.iter().zip(&caches) {
            let bytes = context.output(output).unwrap().bytes();
            let row_size = bytes.len() / length;
            let row = bytes[step * row_size..(step + 1) * row_size].to_vec();
            let mut input = context.input_mut(index(name)).unwrap();
            input.bytes_mut()[step * row_size..(step + 1) * row_size].copy_from_slice(&row);
        }
    }
}
