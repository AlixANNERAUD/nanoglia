//! Greedy decoding of the random language model of `testdata/language-model`, written by
//! `tools/llm-export`: every step must give the logits that LiteRT's reference kernels computed
//! (`greedy_logits.bin`), bit for bit, and choose the same token (`greedy.json`).
//!
//! The model has one signature, `decode`, and is loaded without a signature key. The test runs
//! it with the key and value caches kept in three ways (see `Caches`):
//!
//! - as states, in place: the application writes no cache, and the operators update each state
//!   buffer;
//! - as states in copy mode (`without_in_place()`): the end of each step copies each cache
//!   output into its state buffer;
//! - as pinned inputs: after each step, the test copies only the row that the step wrote from
//!   each cache output into the cache input, as an application can.
//!
//! Loading runs each attention composite with the fused kernel `rust/attention_f32`. The test
//! runs the states in place once more with every composite inlined (`without_fusion()`).
//!
//! The test finds the caches by the names of the inputs and outputs, and the cache length from
//! the `mask` input: it does not read `model.json`.
//!
//! `NANOGLIA_LANGUAGE_MODEL_DIR` names another directory (an absolute path) with the same files, as
//! `tools/llm-export` writes them for another model (`export.py`, then `golden.py`).

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::{
    Encoding, Graph, LoadOptions, MemoryBreakdown, ModelReport, Registry, StatePair, Target,
};
use serde_json::Value;
use std::path::{Path, PathBuf};

mod common;

/// How the application keeps the key and value caches from one step to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Caches {
    /// States that the operators update in place.
    States,
    /// States that the end of each step copies (`without_in_place()`).
    StatesCopied,
    /// Pinned inputs: the application copies the new rows.
    Pinned,
    /// States in place, and every composite inlined (`without_fusion()`).
    StatesInlined,
}

/// The name of the fused attention kernel.
const ATTENTION: &str = "rust/attention_f32";

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn directory() -> PathBuf {
    match std::env::var_os("NANOGLIA_LANGUAGE_MODEL_DIR") {
        Some(directory) => PathBuf::from(directory),
        None => common::repo_root().join("testdata/language-model"),
    }
}

fn load<'a>(model: &'a [u8], options: LoadOptions<'_>) -> Graph<'a, Global> {
    Graph::load_with_options(
        &Registry::default(),
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        options,
        Global,
    )
    .unwrap()
}

/// The input and the output of each cache, found by name: the inputs `kv_cache_...` of the
/// model, and the outputs of the same names.
fn cache_pairs(model: &[u8]) -> Vec<StatePair> {
    let graph = load(model, LoadOptions::new());
    graph
        .inputs()
        .enumerate()
        .filter(|(_, input)| input.name.starts_with("kv_cache_"))
        .map(|(input, desc)| StatePair {
            input,
            output: graph.output_index(desc.name).unwrap(),
        })
        .collect()
}

fn options<'o>(caches: Caches, pairs: &'o [StatePair], pinned: &'o [usize]) -> LoadOptions<'o> {
    match caches {
        Caches::States => LoadOptions::new().with_states(pairs),
        Caches::StatesCopied => LoadOptions::new().with_states(pairs).without_in_place(),
        Caches::Pinned => LoadOptions::new().with_pinned_inputs(pinned),
        Caches::StatesInlined => LoadOptions::new().with_states(pairs).without_fusion(),
    }
}

fn run(caches: Caches) {
    let directory = directory();
    let model = common::Aligned::read(&directory.join("model.tflite"));
    let greedy = read_json(&directory.join("greedy.json"));
    let path = directory.join("greedy_logits.bin");
    let expected = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));

    let pairs = cache_pairs(model.bytes());
    assert!(!pairs.is_empty());
    let pinned: Vec<usize> = pairs.iter().map(|pair| pair.input).collect();
    let graph = load(model.bytes(), options(caches, &pairs, &pinned));
    assert_eq!(graph.signature_key(), Some("decode"));
    if caches != Caches::Pinned {
        // Every cache is a state, in place unless the test asks for copies.
        assert_eq!(graph.states().count(), pairs.len());
        for state in graph.states() {
            assert_eq!(state.in_place, caches != Caches::StatesCopied, "{state:?}");
        }
    }
    let fused = (0..graph.operator_count())
        .filter(|&i| graph.kernel_name(i) == Some(ATTENTION))
        .count();
    if caches == Caches::StatesInlined {
        assert_eq!(fused, 0);
    } else if cfg!(all(feature = "op-stablehlo-composite", feature = "float"))
        && std::env::var_os("NANOGLIA_LANGUAGE_MODEL_DIR").is_none()
    {
        // One attention composite in each of the two layers.
        assert_eq!(fused, 2);
    }
    let input = |name: &str| graph.input_index(name).unwrap();
    let logits_output = graph.output_index("logits").unwrap();
    // The cache length is the length of the mask.
    let length = graph.input(input("mask")).unwrap().byte_len().unwrap() / 4;
    let mut context = graph.init_execution_context_in(Global).unwrap();

    let steps = greedy["steps"].as_u64().unwrap() as usize;
    let tokens = greedy["tokens"].as_array().unwrap();
    assert_eq!(tokens.len(), steps);
    assert_eq!(expected.len() % (steps * 4), 0);
    let vocabulary = expected.len() / 4 / steps;
    let mut token = greedy["first_token"].as_i64().unwrap() as i32;
    for step in 0..steps {
        context
            .set_input(input("tokens"), &token.to_le_bytes())
            .unwrap();
        context
            .set_input(input("input_pos"), &(step as i32).to_le_bytes())
            .unwrap();
        // 0 for the positions up to this one, -infinity after.
        let mask: Vec<u8> = (0..length)
            .map(|i| if i <= step { 0.0 } else { f32::NEG_INFINITY })
            .flat_map(f32::to_le_bytes)
            .collect();
        context.set_input(input("mask"), &mask).unwrap();
        context.compute().unwrap();

        let output = context.output(logits_output).unwrap();
        let logits = output.as_slice::<f32>().unwrap();
        assert_eq!(logits.len(), vocabulary, "{caches:?}, step {step}");
        let row = expected[step * vocabulary * 4..(step + 1) * vocabulary * 4].chunks_exact(4);
        for (i, (actual, expected)) in logits.iter().zip(row).enumerate() {
            let expected = f32::from_le_bytes(expected.try_into().unwrap());
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{caches:?}, step {step}, logit {i}: {actual} instead of {expected}"
            );
        }
        // The first largest logit, as NumPy's `argmax`.
        let mut best = 0;
        for (i, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = i;
            }
        }
        assert_eq!(
            Some(best as u64),
            tokens[step].as_u64(),
            "{caches:?}, step {step}"
        );
        token = best as i32;

        if caches == Caches::Pinned {
            // The step wrote the row of its position in each cache output: copy that row into
            // the pinned input, which keeps the rows of the steps before.
            for pair in &pairs {
                let bytes = context.output(pair.output).unwrap().bytes();
                let row_size = bytes.len() / length;
                let row = bytes[step * row_size..(step + 1) * row_size].to_vec();
                let mut cache = context.input_mut(pair.input).unwrap();
                cache.bytes_mut()[step * row_size..(step + 1) * row_size].copy_from_slice(&row);
            }
        }
    }
}

#[test]
fn greedy_decoding_with_the_caches_as_states_matches_litert() {
    run(Caches::States);
}

#[test]
fn greedy_decoding_with_the_caches_as_copied_states_matches_litert() {
    run(Caches::StatesCopied);
}

#[test]
fn greedy_decoding_with_pinned_caches_matches_litert() {
    run(Caches::Pinned);
}

#[test]
fn greedy_decoding_with_the_attention_inlined_matches_litert() {
    run(Caches::StatesInlined);
}

/// What `ModelReport` reports for the model under `options`.
fn breakdown(model: &[u8], options: LoadOptions<'_>) -> MemoryBreakdown {
    ModelReport::check_with_options(
        &Registry::default(),
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        options,
        Global,
        |_| {},
    )
    .unwrap()
    .memory
    .unwrap()
}

/// The memory of each way to keep the caches. The test prints the table of
/// `documentation/reference/memory.md` (run it with `-- --nocapture`).
#[test]
fn the_caches_as_states_take_no_copy_and_no_more_memory_than_plain_inputs() {
    let model = common::Aligned::read(&directory().join("model.tflite"));
    let pairs = cache_pairs(model.bytes());
    let pinned: Vec<usize> = pairs.iter().map(|pair| pair.input).collect();
    let memory = |caches| breakdown(model.bytes(), options(caches, &pairs, &pinned));
    let plain = breakdown(model.bytes(), LoadOptions::new());
    let (in_place, copied, pinned_memory, inlined) = (
        memory(Caches::States),
        memory(Caches::StatesCopied),
        memory(Caches::Pinned),
        memory(Caches::StatesInlined),
    );
    println!("| Options | Context | `state_bytes` | `copied_state_bytes` |");
    for (name, memory) in [
        ("no option", plain),
        ("caches pinned", pinned_memory),
        ("caches as states", in_place),
        ("caches as states, without_in_place()", copied),
        ("caches as states, without_fusion()", inlined),
    ] {
        println!(
            "| {name} | {} | {} | {} |",
            memory.context_bytes, memory.state_bytes, memory.copied_state_bytes
        );
    }

    // In place, the model writes each state buffer and nothing is copied; the buffers take the
    // memory that the cache inputs took.
    assert!(in_place.state_bytes > 0);
    assert_eq!(in_place.copied_state_bytes, 0);
    assert_eq!(in_place.context_bytes, plain.context_bytes);
    // In copy mode, every state is copied after each step.
    assert_eq!(copied.state_bytes, in_place.state_bytes);
    assert_eq!(copied.copied_state_bytes, copied.state_bytes);
    assert!(copied.context_bytes > in_place.context_bytes);
    assert_eq!(pinned_memory.state_bytes, 0);
    assert!(pinned_memory.context_bytes > plain.context_bytes);
    // The inlined attention holds its temporaries in the context.
    assert_eq!(inlined.state_bytes, in_place.state_bytes);
    assert!(inlined.context_bytes > in_place.context_bytes);
}
