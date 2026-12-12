//! Parses arbitrary bytes as a TFLite model and reads everything the reader exposes.
//!
//! Besides not panicking, a successfully parsed model must never report a malformed structure
//! from its accessors: `Model::parse` verifies everything up front.

#![no_main]

use libfuzzer_sys::fuzz_target;
use nanoglia_core::{Detail, Error, OpOptions};
use nanoglia_tflite::Model;

fn not_malformed(err: Error) {
    assert!(
        !matches!(err.detail, Detail::MalformedModel { .. }),
        "malformed error after a successful parse: {err}"
    );
}

fuzz_target!(|bytes: &[u8]| {
    let Ok(model) = Model::parse(bytes) else {
        return;
    };
    let _ = model.description().len();
    for s in 0..model.signature_count() {
        let signature = match model.signature(s) {
            Ok(signature) => signature,
            Err(err) => return not_malformed(err),
        };
        let _ = signature.key().len();
        let entry = match model.subgraph(signature.subgraph_index()) {
            Ok(entry) => entry,
            Err(err) => return not_malformed(err),
        };
        let maps = (0..signature.input_count())
            .map(|i| signature.input(i))
            .chain((0..signature.output_count()).map(|i| signature.output(i)));
        for map in maps {
            match map {
                Ok(map) => {
                    let _ = map.name.len();
                    assert!(map.tensor < entry.tensor_count());
                }
                Err(err) => not_malformed(err),
            }
        }
        match model.signature_by_key(signature.key()) {
            Ok(found) => assert!(found.is_some()),
            Err(err) => not_malformed(err),
        }
    }
    for s in 0..model.subgraph_count() {
        let graph = match model.subgraph(s) {
            Ok(graph) => graph,
            Err(err) => return not_malformed(err),
        };
        let _ = graph.name().len();
        for t in graph.inputs().iter().chain(graph.outputs().iter()) {
            assert!(t >= 0 && (t as usize) < graph.tensor_count());
        }
        for i in 0..graph.tensor_count() {
            match graph.tensor(i) {
                Ok(t) => {
                    assert_eq!(t.index as usize, i);
                    let _ = t
                        .quant
                        .scale
                        .iter()
                        .map(f32::to_bits)
                        .fold(0, u32::wrapping_add);
                    let _ = t.quant.zero_point.iter().fold(0, i64::wrapping_add);
                    let _ = t.data.map(|d| (d.first(), d.last()));
                    let _ = t.byte_len();
                }
                Err(err) => not_malformed(err),
            }
            if let Err(err) = graph.tensor_is_variable(i) {
                not_malformed(err);
            }
        }
        for i in 0..graph.operator_count() {
            // The header never fails on a parsed model, whatever the options hold.
            let header = graph.operator_header(i).expect("header of a parsed model");
            match graph.operator(i) {
                Ok(op) => {
                    for t in op.inputs.iter() {
                        assert!(t == -1 || (t >= 0 && (t as usize) < graph.tensor_count()));
                    }
                    for t in op.outputs.iter() {
                        assert!(t >= 0 && (t as usize) < graph.tensor_count());
                    }
                    if let OpOptions::Composite(composite) = op.options {
                        assert!(composite.decomposition_subgraph < model.subgraph_count());
                    }
                    assert_eq!(op.code, header.code);
                    assert_eq!(op.version, header.version);
                    assert!(op.inputs.iter().eq(header.inputs.iter()));
                    assert!(op.outputs.iter().eq(header.outputs.iter()));
                    let _ = format!("{op:?}");
                }
                Err(err) => not_malformed(err),
            }
        }
    }
});
