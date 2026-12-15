//! Runs the `nanoglia` binary on models of `testdata/`: exit status, table and JSON.

// The tests start the binary as a process, which a WebAssembly runtime cannot do.
#![cfg(not(target_family = "wasm"))]

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const KWS: &str = "testdata/mlperf-tiny/kws_ref_model.tflite";

#[path = "../../nanoglia/tests/signature_models/mod.rs"]
mod signature_models;

use signature_models::flatbuffer;

fn repo(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

/// Runs `nanoglia` with `args` and returns its exit status, standard output and standard error.
fn nanoglia(args: &[&str]) -> (i32, String, String) {
    let Output {
        status,
        stdout,
        stderr,
    } = Command::new(env!("CARGO_BIN_EXE_nanoglia"))
        .args(args)
        .output()
        .unwrap();
    (
        status.code().unwrap(),
        String::from_utf8(stdout).unwrap(),
        String::from_utf8(stderr).unwrap(),
    )
}

/// Runs `nanoglia check --json` on a file of the repository with `options`.
fn check_json(model: &str, options: &[&str]) -> (i32, Value) {
    let model = repo(model);
    let mut args = vec!["check", model.to_str().unwrap(), "--json"];
    args.extend_from_slice(options);
    let (status, stdout, stderr) = nanoglia(&args);
    assert_eq!(stderr, "");
    let json = serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}:\n{stdout}"));
    (status, json)
}

#[test]
fn a_supported_model_passes() {
    let model = repo(KWS);
    let (status, stdout, stderr) = nanoglia(&["check", model.to_str().unwrap()]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    assert!(stdout.contains("checked with: backends cmsis-nn, kernels; features "));
    assert!(stdout.contains(" 0  CONV_2D v3 "));
    assert!(stdout.contains("int8[1,49,10,1] +2 const  int8[1,25,5,64]  cmsis-nn/conv2d_s8\n"));
    assert!(stdout.contains("\n12  SOFTMAX v2 "));
    assert!(stdout.contains("\nRUNS: 13 of 13 operators have a kernel.\n"));
    assert!(stdout.contains("  graph block "));
    assert!(!stdout.contains("RAM budget"));

    let (status, json) = check_json(KWS, &[]);
    assert_eq!(status, 0);
    assert_eq!(json["model"]["bytes"], 53936);
    assert_eq!(json["backends"], serde_json::json!(["cmsis-nn", "kernels"]));
    assert_eq!(json["features"]["float"], cfg!(feature = "float"));
    assert_eq!(json["features"]["int16"], cfg!(feature = "int16"));
    assert_eq!(json["features"]["all-ops"], cfg!(feature = "all-ops"));
    assert_eq!(
        json["features"]["single-rounding"],
        cfg!(feature = "single-rounding")
    );
    assert_eq!(json["pointer_bits"], usize::BITS);
    assert_eq!(json["passes"], true);
    assert_eq!(json["runs"], true);
    assert_eq!(json["unsupported"], 0);
    assert_eq!(json["error"], Value::Null);
    assert_eq!(json["ram_budget_bytes"], Value::Null);
    assert_eq!(json["fits"], Value::Null);

    let operators = json["operators"].as_array().unwrap();
    assert_eq!(operators.len(), 13);
    assert_eq!(
        operators[0],
        serde_json::json!({
            "index": 0,
            "opcode": 3,
            "name": "CONV_2D",
            "custom": false,
            "version": 3,
            "subgraph": 0,
            "composite": null,
            "fused_composite": null,
            "inputs": [
                {"tensor": operators[0]["inputs"][0]["tensor"], "type": "int8", "shape": [1, 49, 10, 1], "constant": false},
                {"tensor": operators[0]["inputs"][1]["tensor"], "type": "int8", "shape": [64, 10, 4, 1], "constant": true},
                {"tensor": operators[0]["inputs"][2]["tensor"], "type": "int32", "shape": [64], "constant": true},
            ],
            "outputs": [
                {"tensor": operators[0]["outputs"][0]["tensor"], "type": "int8", "shape": [1, 25, 5, 64], "constant": false},
            ],
            "kernel": "cmsis-nn/conv2d_s8",
            "backend": "cmsis-nn",
            "persistent_bytes": operators[0]["persistent_bytes"],
            "scratch_bytes": operators[0]["scratch_bytes"],
            "error": null,
        })
    );
    assert_eq!(operators[10]["kernel"], "rust/reshape");
    assert_eq!(operators[10]["backend"], "rust");

    let memory = &json["memory"];
    let bytes = |name: &str| memory[name].as_u64().unwrap();
    assert_eq!(
        bytes("context_bytes"),
        bytes("activation_bytes") + bytes("scratch_bytes")
    );
    assert_eq!(
        bytes("arena_bytes"),
        15 + bytes("graph_bytes") + bytes("context_bytes")
    );
    let largest_scratch = operators
        .iter()
        .map(|op| op["scratch_bytes"].as_u64().unwrap())
        .max()
        .unwrap();
    assert_eq!(bytes("scratch_bytes"), largest_scratch.next_multiple_of(16));
    // The sizes `documentation/reference/memory.md` gives for a 64-bit host.
    if usize::BITS == 64 {
        assert_eq!(
            (bytes("graph_bytes"), bytes("context_bytes")),
            (7008, 16160)
        );
    }
}

#[test]
fn every_operator_without_a_kernel_is_listed() {
    // The Rust kernels alone leave the int8 convolutions, pooling, fully-connected and softmax
    // of keyword spotting without a kernel: 12 of its 13 operators.
    let model = repo(KWS);
    let (status, stdout, stderr) =
        nanoglia(&["check", "--backends", "kernels", model.to_str().unwrap()]);
    assert_eq!((status, stderr.as_str()), (1, ""));
    assert!(stdout.contains("checked with: backends kernels; "));
    assert_eq!(
        stdout
            .matches("  NONE: no kernel for these types, shapes and options\n")
            .count(),
        12
    );
    assert!(stdout.contains("rust/reshape\n"));
    assert!(stdout.contains(
        "\nDOES NOT RUN: 12 of 13 operators have no kernel (CONV_2D v3 x5, \
         DEPTHWISE_CONV_2D v3 x4, AVERAGE_POOL_2D v2 x1, FULLY_CONNECTED v4 x1, SOFTMAX v2 x1).\n"
    ));
    assert!(stdout.contains("/documentation/reference/supported-operators.md\n"));
    assert!(!stdout.contains("memory (bytes)"));

    // CMSIS-NN alone lacks RESHAPE.
    let (status, stdout, _) =
        nanoglia(&["check", "--backends", "cmsis-nn", model.to_str().unwrap()]);
    assert_eq!(status, 1);
    assert!(stdout.contains("\nDOES NOT RUN: 1 of 13 operators has no kernel (RESHAPE v1 x1).\n"));

    let (status, json) = check_json(KWS, &["--backends=kernels"]);
    assert_eq!(status, 1);
    assert_eq!(json["passes"], false);
    assert_eq!(json["runs"], false);
    assert_eq!(json["unsupported"], 12);
    assert_eq!(json["memory"], Value::Null);
    // The error of the model is the one of its operators.
    assert_eq!(json["error"], Value::Null);
    let operators = json["operators"].as_array().unwrap();
    let blocking: Vec<u64> = operators
        .iter()
        .filter(|op| !op["error"].is_null())
        .map(|op| op["index"].as_u64().unwrap())
        .collect();
    assert_eq!(blocking, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]);
    let softmax = &operators[12];
    assert_eq!(softmax["name"], "SOFTMAX");
    assert_eq!(softmax["kernel"], Value::Null);
    assert_eq!(softmax["backend"], Value::Null);
    assert_eq!(softmax["persistent_bytes"], Value::Null);
    assert_eq!(softmax["error"]["code"], "unsupported-operation");
    assert!(
        softmax["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no selected backend")
    );
    assert_eq!(softmax["inputs"][0]["shape"], serde_json::json!([1, 12]));

    let (status, json) = check_json(KWS, &["--backends", "cmsis-nn"]);
    assert_eq!(status, 1);
    assert_eq!(json["unsupported"], 1);
    assert_eq!(json["operators"][10]["name"], "RESHAPE");
    assert!(!json["operators"][10]["error"].is_null());
}

#[test]
fn the_backends_and_features_change_the_kernels() {
    // ESP-NN first, as feature `esp-nn` of nanoglia registers it; it requantizes with double
    // rounding only.
    let (status, json) = check_json(KWS, &["--backends", "kernels,cmsis-nn,esp-nn"]);
    assert_eq!(status, 0);
    assert_eq!(
        json["backends"],
        serde_json::json!(["esp-nn", "cmsis-nn", "kernels"])
    );
    let backend = if cfg!(feature = "single-rounding") {
        "cmsis-nn"
    } else {
        "esp-nn"
    };
    assert_eq!(json["operators"][0]["backend"], backend);
    assert_eq!(json["operators"][10]["backend"], "rust");

    // The float32 and int16 kernels of convolutions are built with the features of the same
    // names (other operators, like ADD, run these types without them).
    for (model, feature) in [
        (
            "testdata/ops/conv2d_3x3_same_f32/model.tflite",
            cfg!(feature = "float"),
        ),
        (
            "testdata/ops/conv2d_3x3_same_int16/model.tflite",
            cfg!(feature = "int16"),
        ),
        ("testdata/ops/conv2d_3x3_same_int8/model.tflite", true),
        ("testdata/ops/add_f32/model.tflite", true),
    ] {
        let (status, json) = check_json(model, &[]);
        assert_eq!(json["runs"], feature, "{model}");
        assert_eq!(status, i32::from(!feature), "{model}");
    }
}

#[test]
fn a_ram_budget_must_hold_the_graph_and_a_context() {
    let (status, json) = check_json(KWS, &["--ram", "256k"]);
    assert_eq!(status, 0);
    assert_eq!(json["ram_budget_bytes"], 262144);
    assert_eq!(json["fits"], true);
    assert_eq!(json["passes"], true);

    let (status, json) = check_json(KWS, &["--ram=16k"]);
    assert_eq!(status, 1);
    assert_eq!(json["runs"], true);
    assert_eq!(json["fits"], false);
    assert_eq!(json["passes"], false);
    assert!(json["memory"]["arena_bytes"].as_u64().unwrap() > 16384);

    let model = repo(KWS);
    let (status, stdout, _) = nanoglia(&["check", model.to_str().unwrap(), "--ram", "16k"]);
    assert_eq!(status, 1);
    assert!(stdout.contains("\nDOES NOT FIT: every operator has a kernel, but "));
    assert!(stdout.contains("  RAM budget             16384  "));
    assert!(stdout.contains(" bytes short\n"));
    let (status, stdout, _) = nanoglia(&["check", model.to_str().unwrap(), "--ram", "1M"]);
    assert_eq!(status, 0);
    assert!(stdout.contains("\nRUNS: "));
    assert!(stdout.contains("  RAM budget           1048576  fits, "));

    // The budget of a model that does not run is not compared.
    let (status, json) = check_json(KWS, &["--ram", "1M", "--backends", "kernels"]);
    assert_eq!(status, 1);
    assert_eq!(json["fits"], Value::Null);
}

#[test]
fn what_is_not_a_model_does_not_run() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let not_a_model = dir.join("not-a-model.tflite");
    std::fs::write(&not_a_model, b"\"quoted\" text, not a model").unwrap();
    // A model cut short: the identifier is there, the tables are not.
    let truncated = dir.join("truncated.tflite");
    let bytes = std::fs::read(repo(KWS)).unwrap();
    std::fs::write(&truncated, &bytes[..bytes.len() / 2]).unwrap();

    for (path, message) in [
        (&not_a_model, "not a TensorFlow Lite model"),
        (&truncated, "malformed model"),
    ] {
        let path = path.to_str().unwrap();
        let (status, stdout, stderr) = nanoglia(&["check", path]);
        assert_eq!((status, stderr.as_str()), (1, ""));
        assert!(stdout.contains("\nDOES NOT RUN: "), "{stdout}");
        assert!(!stdout.contains("operators"), "{stdout}");
        assert!(stdout.contains(message), "{stdout}");

        let (status, stdout, _) = nanoglia(&["check", path, "--json"]);
        assert_eq!(status, 1);
        let json: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(json["model"]["path"], path);
        assert_eq!(json["runs"], false);
        assert_eq!(json["unsupported"], Value::Null);
        assert_eq!(json["operators"], serde_json::json!([]));
        assert_eq!(json["error"]["code"], "invalid-encoding");
        assert!(json["error"]["message"].as_str().unwrap().contains(message));
    }
}

#[test]
fn wrong_arguments_and_unreadable_files_exit_with_2() {
    let model = repo(KWS);
    let model = model.to_str().unwrap();
    for args in [
        &[][..],
        &["check"],
        &["check", "no-such-file.tflite"],
        &["verify", model],
        &["check", model, "--ram", "lots"],
        &["check", model, "--backends", "tflm"],
        &["check", model, "--unknown"],
        &["check", model, model],
    ] {
        let (status, stdout, stderr) = nanoglia(args);
        assert_eq!(status, 2, "{args:?}");
        assert_eq!(stdout, "", "{args:?}");
        assert!(stderr.starts_with("nanoglia: "), "{args:?}: {stderr}");
    }

    let (status, stdout, stderr) = nanoglia(&["--help"]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    assert!(stdout.contains("Usage: nanoglia check [OPTIONS] <MODEL.tflite>"));
    let (status, stdout, _) = nanoglia(&["--version"]);
    assert_eq!(status, 0);
    assert_eq!(stdout, format!("nanoglia {}\n", env!("CARGO_PKG_VERSION")));
}

/// A model with two subgraphs, each the entry of a signature: `decode` runs a
/// `STABLEHLO_COMPOSITE` whose decomposition is subgraph 1, `prefill` runs `NEG`. The signature of
/// `prefill` gives its input an empty name: the input keeps the name of its tensor.
fn two_signatures() -> PathBuf {
    signatures_calling(1, 4, "two-signatures.tflite")
}

/// The model of [`two_signatures`], whose composite operator calls subgraph `decomposition` and
/// whose `prefill` tensors have `prefill_size` elements, written to `file`.
fn signatures_calling(decomposition: i32, prefill_size: i32, file: &str) -> PathBuf {
    use flatbuffer::{Field, Value, finish, id, ints, s, table, tables};
    let tensor = |name: &str, size: i32| {
        vec![
            (id::tensor::SHAPE, ints(&[size])),
            (id::tensor::TYPE, Field::I8(0)),
            (id::tensor::NAME, s(name)),
        ]
    };
    let subgraph = |opcode: u32, options: Vec<(u16, Field)>, prefix: &str, size: i32| {
        let mut operator = vec![
            (id::operator::OPCODE_INDEX, Field::U32(opcode)),
            (id::operator::INPUTS, ints(&[0])),
            (id::operator::OUTPUTS, ints(&[1])),
        ];
        if !options.is_empty() {
            operator.push((id::operator::BUILTIN_OPTIONS_2_TYPE, Field::U8(21)));
            operator.push((id::operator::BUILTIN_OPTIONS_2, table(options)));
        }
        vec![
            (
                id::subgraph::TENSORS,
                tables(vec![
                    tensor(&format!("{prefix}_x:0"), size),
                    tensor(&format!("{prefix}_y:0"), size),
                ]),
            ),
            (id::subgraph::INPUTS, ints(&[0])),
            (id::subgraph::OUTPUTS, ints(&[1])),
            (id::subgraph::OPERATORS, tables(vec![operator])),
        ]
    };
    let signature = |key: &str, entry: u32, input: &str| {
        let map = |name: &str, tensor: u32| {
            tables(vec![vec![
                (id::tensor_map::NAME, s(name)),
                (id::tensor_map::TENSOR_INDEX, Field::U32(tensor)),
            ]])
        };
        vec![
            (id::signature_def::INPUTS, map(input, 0)),
            (id::signature_def::OUTPUTS, map("logits", 1)),
            (id::signature_def::SIGNATURE_KEY, s(key)),
            (id::signature_def::SUBGRAPH_INDEX, Field::U32(entry)),
        ]
    };
    let opcode = |code: i32| {
        vec![
            (
                id::opcode::DEPRECATED_BUILTIN_CODE,
                Field::I8(code.min(127) as i8),
            ),
            (id::opcode::BUILTIN_CODE, Field::I32(code)),
        ]
    };
    let composite = vec![(0, s("odml.rms_norm")), (1, Field::I32(decomposition))];
    let bytes = finish(&Value::Table(vec![
        (id::model::VERSION, Field::U32(3)),
        // STABLEHLO_COMPOSITE, NEG.
        (
            id::model::OPERATOR_CODES,
            tables(vec![opcode(206), opcode(59)]),
        ),
        (
            id::model::SUBGRAPHS,
            tables(vec![
                subgraph(0, composite, "decode", 4),
                subgraph(1, Vec::new(), "prefill", prefill_size),
            ]),
        ),
        (id::model::BUFFERS, tables(vec![vec![]])),
        (
            id::model::SIGNATURE_DEFS,
            tables(vec![
                signature("decode", 0, "tokens"),
                signature("prefill", 1, ""),
            ]),
        ),
    ]));
    write_model(file, &bytes)
}

#[test]
fn signatures_are_listed_and_checked() {
    let model = two_signatures();
    let model = model.to_str().unwrap();
    let decode = "signature decode: subgraph 0, inputs tokens; outputs logits\n";
    let prefill = "signature prefill: subgraph 1, inputs prefill_x:0; outputs logits\n";

    // Several signatures and none named: the check cannot choose.
    let (status, stdout, stderr) = nanoglia(&["check", model]);
    assert_eq!((status, stderr.as_str()), (1, ""));
    assert!(
        stdout.contains(decode) && stdout.contains(prefill),
        "{stdout}"
    );
    assert!(stdout.contains("DOES NOT RUN: unsupported structure: several subgraphs"));
    assert!(stdout.contains("--signature"));

    // The composite operator of `decode` runs the NEG of its decomposition.
    let (status, stdout, _) = nanoglia(&["check", model, "--signature", "decode"]);
    assert_eq!(status, 0, "{stdout}");
    assert!(
        stdout.contains("signature decode (checked): subgraph 0"),
        "{stdout}"
    );
    assert!(stdout.contains(prefill), "{stdout}");
    assert!(stdout.contains(" NEG v1 in odml.rms_norm "), "{stdout}");
    assert!(stdout.contains("RUNS: 1 of 1 operators have a kernel."));
    let (status, json) = check_json(model, &["--signature", "decode"]);
    assert_eq!(status, 0);
    assert_eq!(json["operators"][0]["composite"], "odml.rms_norm");
    assert_eq!(json["operators"][0]["subgraph"], 1);

    let (status, stdout, _) = nanoglia(&["check", model, "--signature=prefill"]);
    assert_eq!(status, 0, "{stdout}");
    assert!(stdout.contains("signature prefill (checked)"), "{stdout}");
    assert!(stdout.contains(" NEG v1 "), "{stdout}");
    assert!(stdout.contains("RUNS: 1 of 1 operators have a kernel."));

    let (status, json) = check_json(model, &["--signature", "prefill"]);
    assert_eq!(status, 0);
    assert_eq!(json["signature"], "prefill");
    assert_eq!(
        json["signatures"],
        serde_json::json!([
            {"key": "decode", "subgraph": 0, "inputs": ["tokens"], "outputs": ["logits"]},
            {"key": "prefill", "subgraph": 1, "inputs": ["prefill_x:0"], "outputs": ["logits"]},
        ])
    );
    let (_, json) = check_json(model, &[]);
    assert_eq!(json["signature"], Value::Null);
    assert_eq!(json["error"]["code"], "unsupported-operation");

    // A model without signatures lists none.
    let (_, json) = check_json(KWS, &[]);
    assert_eq!(json["signatures"], serde_json::json!([]));
    assert_eq!(json["signature"], Value::Null);

    // A key the model does not have is a wrong argument.
    let (status, stdout, stderr) = nanoglia(&["check", model, "--signature", "verify"]);
    assert_eq!((status, stdout.as_str()), (2, ""));
    assert!(
        stderr.ends_with(": no signature `verify` (the model has decode, prefill)\n"),
        "{stderr}"
    );
    let kws = repo(KWS);
    let (status, _, stderr) = nanoglia(&["check", kws.to_str().unwrap(), "--signature", "x"]);
    assert_eq!(status, 2);
    assert!(stderr.ends_with("(the model has none)\n"), "{stderr}");
}

/// Writes `bytes` to a file named `name` in the directory of the test files, and returns its path.
///
/// Tests run in parallel, and two of them can write the same model while the binary started by a
/// third reads it. `std::fs::write` empties the file before it writes, so that binary could read a
/// short file. The bytes go to a file of this call only, which then replaces `name` in one rename.
fn write_model(name: &str, bytes: &[u8]) -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static WRITES: AtomicUsize = AtomicUsize::new(0);
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join(name);
    let partial = dir.join(format!(
        "{name}.{}.{}.partial",
        std::process::id(),
        WRITES.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&partial, bytes).unwrap();
    std::fs::rename(&partial, &path).unwrap();
    path
}

#[test]
fn the_only_signature_of_several_subgraphs_is_checked() {
    use signature_models::{ABS, NEG, model, signature, subgraph};
    let model = write_model(
        "one-signature.tflite",
        &model(
            vec![
                subgraph(["x:0", "y:0"], ABS, None),
                subgraph(["prefill_x:0", "prefill_y:0"], NEG, None),
            ],
            vec![signature("prefill", 1, "tokens", "logits")],
        ),
    );
    let model = model.to_str().unwrap();
    let (status, json) = check_json(model, &[]);
    assert_eq!(status, 0);
    assert_eq!(json["signature"], "prefill");
    let (status, stdout, _) = nanoglia(&["check", model]);
    assert_eq!(status, 0, "{stdout}");
    assert!(
        stdout.contains("signature prefill (checked): subgraph 1, inputs tokens; outputs logits\n"),
        "{stdout}"
    );
    assert!(stdout.contains(" NEG v1 "), "{stdout}");
}

#[test]
fn signature_names_follow_the_order_of_the_subgraph() {
    use signature_models::{ABS, ADD, graph, model, signature_maps, subgraph};
    let model = write_model(
        "signature-names.tflite",
        &model(
            vec![
                // The signature lists the inputs in the opposite order of the subgraph.
                graph(
                    &["a:0", "b:0", "y:0"],
                    &[0, 1],
                    &[2],
                    &[(ADD, &[0, 1], &[2])],
                ),
                // The output has an empty name in the signature and in its tensor.
                subgraph(["x:0", ""], ABS, None),
            ],
            vec![
                signature_maps("sum", 0, &[("second", 1), ("first", 0)], &[("total", 2)]),
                signature_maps("abs", 1, &[("value", 0)], &[("", 1)]),
            ],
        ),
    );
    let model = model.to_str().unwrap();
    let (status, json) = check_json(model, &["--signature", "sum"]);
    assert_eq!(status, 0);
    assert_eq!(
        json["signatures"],
        serde_json::json!([
            {"key": "sum", "subgraph": 0, "inputs": ["first", "second"], "outputs": ["total"]},
            {"key": "abs", "subgraph": 1, "inputs": ["value"], "outputs": [""]},
        ])
    );
    let (status, stdout, _) = nanoglia(&["check", model, "--signature", "abs"]);
    assert_eq!(status, 0, "{stdout}");
    assert!(
        stdout.contains("signature sum: subgraph 0, inputs first, second; outputs total\n"),
        "{stdout}"
    );
    assert!(
        stdout.contains("signature abs (checked): subgraph 1, inputs value; outputs \"\"\n"),
        "{stdout}"
    );
}

#[test]
fn duplicate_and_empty_keys() {
    use signature_models::{ABS, NEG, model, signature, subgraph};
    let model = write_model(
        "duplicate-keys.tflite",
        &model(
            vec![
                subgraph(["x:0", "y:0"], ABS, None),
                subgraph(["prefill_x:0", "prefill_y:0"], NEG, None),
            ],
            vec![
                signature("same", 0, "tokens", "logits"),
                signature("same", 1, "tokens", "logits"),
                signature("", 1, "tokens", "logits"),
            ],
        ),
    );
    let model = model.to_str().unwrap();
    // The library loads the first signature with the key: only that one is marked.
    let (status, stdout, _) = nanoglia(&["check", model, "--signature", "same"]);
    assert_eq!(status, 0, "{stdout}");
    assert_eq!(stdout.matches("(checked)").count(), 1, "{stdout}");
    assert!(
        stdout.contains("signature same (checked): subgraph 0, "),
        "{stdout}"
    );
    assert!(stdout.contains("signature same: subgraph 1, "), "{stdout}");
    assert!(stdout.contains(" ABS v1 "), "{stdout}");
    // The empty key is a key, shown as `""`.
    assert!(stdout.contains("signature \"\": subgraph 1, "), "{stdout}");
    let (status, stdout, _) = nanoglia(&["check", model, "--signature", ""]);
    assert_eq!(status, 0, "{stdout}");
    assert!(
        stdout.contains("signature \"\" (checked): subgraph 1, "),
        "{stdout}"
    );

    let (status, stdout, stderr) = nanoglia(&["check", model, "--signature", "verify"]);
    assert_eq!((status, stdout.as_str()), (2, ""));
    assert!(
        stderr.ends_with(": no signature `verify` (the model has same, same, \"\")\n"),
        "{stderr}"
    );
}

#[test]
fn signature_errors_of_other_files() {
    // A file that is not a model has no signatures: the check fails as without `--signature`.
    let not_a_model = write_model("not-a-model-signature.tflite", b"not a model");
    let not_a_model = not_a_model.to_str().unwrap();
    let (status, stdout, stderr) = nanoglia(&["check", not_a_model, "--signature", "decode"]);
    assert_eq!((status, stderr.as_str()), (1, ""));
    assert!(stdout.contains("not a TensorFlow Lite model"), "{stdout}");

    // An unknown key with `--json` is a wrong argument too: no JSON document.
    let signed = two_signatures();
    let (status, stdout, stderr) = nanoglia(&[
        "check",
        signed.to_str().unwrap(),
        "--json",
        "--signature",
        "verify",
    ]);
    assert_eq!((status, stdout.as_str()), (2, ""));
    assert!(stderr.contains("no signature `verify`"), "{stderr}");

    // The hint to name a signature is only given for a model with signatures.
    let (_, json) = check_json(signed.to_str().unwrap(), &[]);
    let message = json["error"]["message"].as_str().unwrap();
    assert!(
        message.ends_with("(choose a signature with --signature)"),
        "{message}"
    );
    use signature_models::{ABS, graph, model, signature_maps, subgraph};
    let subgraphs = || {
        vec![
            subgraph(["x:0", "y:0"], ABS, None),
            // No output: the signature line says `(none)`.
            graph(&["z:0"], &[0], &[], &[]),
        ]
    };
    let unsigned = write_model("two-subgraphs.tflite", &model(subgraphs(), Vec::new()));
    let (status, json) = check_json(unsigned.to_str().unwrap(), &[]);
    assert_eq!(status, 1);
    let message = json["error"]["message"].as_str().unwrap();
    assert!(message.starts_with("unsupported structure: "), "{message}");
    assert!(!message.contains("--signature"), "{message}");

    let empty = write_model(
        "no-outputs.tflite",
        &model(
            subgraphs(),
            vec![
                signature_maps("abs", 0, &[], &[]),
                signature_maps("empty", 1, &[], &[]),
            ],
        ),
    );
    let (_, stdout, _) = nanoglia(&["check", empty.to_str().unwrap()]);
    assert!(
        stdout.contains("signature empty: subgraph 1, inputs z:0; outputs (none)\n"),
        "{stdout}"
    );
}

#[test]
fn a_refused_composite_says_why() {
    // The composite operator of `decode` calls subgraph 0, its own subgraph.
    let model = signatures_calling(0, 4, "composite-cycle.tflite");
    let model = model.to_str().unwrap();
    let (status, stdout, _) = nanoglia(&["check", model, "--signature", "decode"]);
    assert_eq!(status, 1, "{stdout}");
    assert!(
        stdout.contains(" STABLEHLO_COMPOSITE v1 ") && !stdout.contains("(byte 0)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("NONE: malformed composite: its decomposition calls itself"),
        "{stdout}"
    );
    assert!(
        stdout.contains("supported-operators.md#composite-operators"),
        "{stdout}"
    );
    let (status, json) = check_json(model, &["--signature", "decode"]);
    assert_eq!(status, 1);
    let operator = &json["operators"][0];
    assert_eq!(operator["subgraph"], 0);
    assert_eq!(operator["composite"], Value::Null);
    assert_eq!(operator["error"]["code"], "invalid-encoding");
    let message = operator["error"]["message"].as_str().unwrap();
    assert!(message.starts_with("malformed composite: "), "{message}");
}

#[test]
fn a_composite_with_another_shape_is_not_inlined() {
    // The decomposition of the composite operator of `decode` takes 2 elements, not 4.
    let model = signatures_calling(1, 2, "composite-shape.tflite");
    let model = model.to_str().unwrap();
    let (status, stdout, _) = nanoglia(&["check", model, "--signature", "decode"]);
    assert_eq!(status, 1, "{stdout}");
    assert!(stdout.contains("NONE: composite not inlined: "), "{stdout}");
}

#[test]
#[cfg(target_os = "linux")]
fn an_output_that_cannot_be_written_is_a_usage_error() {
    // `/dev/full` refuses every write with "no space left on device", which is not a closed pipe.
    let model = repo(KWS);
    let output = Command::new(env!("CARGO_BIN_EXE_nanoglia"))
        .args(["check", model.to_str().unwrap()])
        .stdout(std::fs::File::create("/dev/full").unwrap())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .starts_with("nanoglia: ")
    );
}

#[test]
fn a_reader_that_closes_the_pipe_is_not_an_error() {
    let model = repo(KWS);
    let mut child = Command::new(env!("CARGO_BIN_EXE_nanoglia"))
        .args(["check", model.to_str().unwrap()])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Close the read end before the tool writes its report, as `| head -c 0` does.
    drop(child.stdout.take());
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
}

const LANGUAGE_MODEL: &str = "testdata/language-model/model.tflite";

/// The text of the line of the memory table that gives the states.
fn states_line(stdout: &str) -> &str {
    stdout
        .lines()
        .find(|line| line.starts_with("  states in context "))
        .unwrap_or_else(|| panic!("no line for the states:\n{stdout}"))
}

#[test]
fn states_are_paired_by_name_and_held_in_place() {
    let model = repo(LANGUAGE_MODEL);
    let model = model.to_str().unwrap();

    // Without the option, the output has no line for the states.
    let (status, stdout, stderr) = nanoglia(&["check", model]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    assert!(!stdout.contains("states in context"), "{stdout}");
    assert!(
        stdout.contains("  execution context       9936  "),
        "{stdout}"
    );
    let (_, json) = check_json(LANGUAGE_MODEL, &[]);
    assert_eq!(json["states"], Value::Null);
    assert_eq!(json["without_in_place"], false);
    assert_eq!(json["memory"]["state_bytes"], 0);
    assert_eq!(json["memory"]["copied_state_bytes"], 0);

    // The four caches are inputs and outputs of the signature `decode`: 8192 bytes, updated in
    // place by DYNAMIC_UPDATE_SLICE, so no copy and the context is as large as without states.
    let (status, stdout, stderr) = nanoglia(&["check", model, "--states", "auto"]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    assert_eq!(
        states_line(&stdout),
        "  states in context       8192  4 states, all in place, 0 bytes copied after each inference"
    );
    assert!(
        stdout.contains("  execution context       9936  "),
        "{stdout}"
    );
    assert!(stdout.contains("RUNS: 121 of 121 operators have a kernel."));

    // One name, in the form with an equal sign too.
    let (status, stdout, _) = nanoglia(&["check", model, "--states=kv_cache_k_0"]);
    assert_eq!(status, 0, "{stdout}");
    assert_eq!(
        states_line(&stdout),
        "  states in context       2048  1 state, all in place, 0 bytes copied after each inference"
    );
    let (_, json) = check_json(LANGUAGE_MODEL, &["--states", "kv_cache_v_1, kv_cache_k_0"]);
    assert_eq!(
        json["states"],
        serde_json::json!([
            {"input": "kv_cache_v_1", "output": "kv_cache_v_1", "input_index": 5, "output_index": 4},
            {"input": "kv_cache_k_0", "output": "kv_cache_k_0", "input_index": 2, "output_index": 1},
        ])
    );
    assert_eq!(json["memory"]["state_bytes"], 4096);

    let (status, json) = check_json(LANGUAGE_MODEL, &["--states", "auto"]);
    assert_eq!(status, 0);
    assert_eq!(json["states"].as_array().unwrap().len(), 4);
    assert_eq!(json["states"][0]["input"], "kv_cache_k_0");
    assert_eq!(json["states"][0]["input_index"], 2);
    assert_eq!(json["states"][0]["output_index"], 1);
    assert_eq!(json["memory"]["state_bytes"], 8192);
    assert_eq!(json["memory"]["copied_state_bytes"], 0);
    assert_eq!(json["memory"]["context_bytes"], 9936);
}

#[test]
fn without_in_place_copies_the_states() {
    let model = repo(LANGUAGE_MODEL);
    let model = model.to_str().unwrap();
    let (status, stdout, stderr) =
        nanoglia(&["check", model, "--states", "auto", "--without-in-place"]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    assert!(stdout.contains("; without in-place pairs\n"), "{stdout}");
    assert_eq!(
        states_line(&stdout),
        "  states in context       8192  4 states, all copied, 8192 bytes copied after each inference"
    );
    assert!(
        stdout.contains("  execution context      17952  "),
        "{stdout}"
    );

    let (status, json) = check_json(LANGUAGE_MODEL, &["--without-in-place", "--states", "auto"]);
    assert_eq!(status, 0);
    assert_eq!(json["without_in_place"], true);
    assert_eq!(json["memory"]["state_bytes"], 8192);
    assert_eq!(json["memory"]["copied_state_bytes"], 8192);
    assert_eq!(json["memory"]["context_bytes"], 17952);

    // Without states, the option only changes the other in-place pairs: nothing is copied.
    let (_, json) = check_json(LANGUAGE_MODEL, &["--without-in-place"]);
    assert_eq!(json["memory"]["copied_state_bytes"], 0);
    assert!(json["memory"]["context_bytes"].as_u64().unwrap() > 9936);
}

#[test]
fn a_fused_composite_names_its_operation_and_without_fusion_inlines_it() {
    let model = repo(LANGUAGE_MODEL);
    let model = model.to_str().unwrap();
    const ATTENTION: &str = "odml.scaled_dot_product_attention";

    // The two attentions of the model are two operators of 121.
    let (status, stdout, stderr) = nanoglia(&["check", model]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    let fused_lines: Vec<&str> = stdout
        .lines()
        .filter(|line| line.contains(&format!("STABLEHLO_COMPOSITE v1 fused {ATTENTION} ")))
        .collect();
    assert_eq!(fused_lines.len(), 2, "{stdout}");
    assert!(fused_lines[0].contains("rust/attention_f32"), "{stdout}");
    assert!(!stdout.contains("without fusion"), "{stdout}");
    assert!(stdout.contains("RUNS: 121 of 121 operators"), "{stdout}");

    let (status, json) = check_json(LANGUAGE_MODEL, &[]);
    assert_eq!(status, 0);
    assert_eq!(json["without_fusion"], false);
    let operators = json["operators"].as_array().unwrap();
    assert_eq!(operators.len(), 121);
    let fused: Vec<&Value> = operators
        .iter()
        .filter(|operator| operator["fused_composite"] != Value::Null)
        .collect();
    assert_eq!(fused.len(), 2);
    for operator in fused {
        assert_eq!(operator["name"], "STABLEHLO_COMPOSITE");
        assert_eq!(operator["fused_composite"], ATTENTION);
        assert_eq!(operator["composite"], Value::Null);
        assert_eq!(operator["kernel"], "rust/attention_f32");
    }
    assert_eq!(json["memory"]["context_bytes"], 9936);

    // Without fusion, the operators of the decomposition replace them.
    let (status, stdout, stderr) = nanoglia(&["check", model, "--without-fusion"]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    assert!(stdout.contains("; without fusion\n"), "{stdout}");
    assert!(!stdout.contains(" fused "), "{stdout}");
    assert!(stdout.contains(&format!(" in {ATTENTION} ")), "{stdout}");
    assert!(stdout.contains("RUNS: 157 of 157 operators"), "{stdout}");
    assert!(
        stdout.contains("  execution context      21008  "),
        "{stdout}"
    );

    let (status, json) = check_json(LANGUAGE_MODEL, &["--without-fusion"]);
    assert_eq!(status, 0);
    assert_eq!(json["without_fusion"], true);
    let operators = json["operators"].as_array().unwrap();
    assert_eq!(operators.len(), 157);
    assert!(
        operators
            .iter()
            .all(|operator| operator["fused_composite"] == Value::Null)
    );
    assert!(
        operators
            .iter()
            .any(|operator| operator["composite"] == ATTENTION)
    );
    assert_eq!(json["memory"]["context_bytes"], 21008);

    // The option takes no value.
    let (status, _, stderr) = nanoglia(&["check", model, "--without-fusion=yes"]);
    assert_eq!(status, 2);
    assert!(stderr.contains("takes no value"), "{stderr}");
}

#[test]
fn a_fused_composite_in_an_inlined_composite_shows_both_names() {
    // The golden case holds two attentions in the decomposition of `odml.attention_block`, which
    // loading inlines: each attention is fused.
    const NESTED: &str = "testdata/ops/composite_sdpa_nested_f32/model.tflite";
    let model = repo(NESTED);
    let (status, stdout, stderr) = nanoglia(&["check", model.to_str().unwrap()]);
    assert_eq!((status, stderr.as_str()), (0, ""));
    let rows = stdout
        .lines()
        .filter(|line| {
            line.contains(
                "STABLEHLO_COMPOSITE v1 fused odml.scaled_dot_product_attention in \
                 odml.attention_block ",
            )
        })
        .count();
    assert_eq!(rows, 2, "{stdout}");

    let (status, json) = check_json(NESTED, &[]);
    assert_eq!(status, 0);
    for operator in json["operators"].as_array().unwrap() {
        assert_eq!(
            operator["fused_composite"],
            "odml.scaled_dot_product_attention"
        );
        assert_eq!(operator["composite"], "odml.attention_block");
    }

    // Without fusion, the attentions are inlined: no operator is fused.
    let (_, stdout, _) = nanoglia(&["check", model.to_str().unwrap(), "--without-fusion"]);
    assert!(!stdout.contains(" fused "), "{stdout}");
}

#[test]
fn a_name_that_is_not_an_input_and_an_output_exits_with_2() {
    let model = repo(LANGUAGE_MODEL);
    let model = model.to_str().unwrap();
    for (name, role) in [("nope", "input"), ("tokens", "output"), ("logits", "input")] {
        let (status, stdout, stderr) = nanoglia(&["check", model, "--states", name]);
        assert_eq!((status, stdout.as_str()), (2, ""), "{name}");
        assert!(
            stderr.ends_with(&format!(
                ": no graph {role} named `{name}` to hold as a state\n"
            )),
            "{stderr}"
        );
    }
    // A list is refused as a whole.
    let (status, _, stderr) = nanoglia(&["check", model, "--states", "kv_cache_k_0,nope"]);
    assert_eq!(status, 2);
    assert!(stderr.contains("`nope`"), "{stderr}");
    for list in ["", "kv_cache_k_0,"] {
        let (status, _, stderr) = nanoglia(&["check", model, "--states", list]);
        assert_eq!(status, 2, "{list:?}");
        assert!(stderr.contains("invalid list of states"), "{stderr}");
    }
}

#[test]
fn auto_without_a_pair_declares_no_state() {
    let model = repo(KWS);
    let model = model.to_str().unwrap();
    let (status, stdout, _) = nanoglia(&["check", model, "--states", "auto"]);
    assert_eq!(status, 0, "{stdout}");
    assert_eq!(
        states_line(&stdout),
        "  states in context          0  none: no graph input has the name of a graph output"
    );
    let (_, json) = check_json(KWS, &["--states", "auto"]);
    assert_eq!(json["states"], serde_json::json!([]));
}

#[test]
fn a_pair_that_cannot_hold_a_state_is_an_error_with_its_names() {
    use signature_models::{ADD, graph_with, model};
    // The input `s` is `[1, 4]` and the output `s` is `[4, 4]` (`ADD` broadcasts): `auto` pairs
    // them, and the library refuses tensors of different shapes.
    let path = write_model(
        "states-shapes.tflite",
        &model(
            vec![graph_with(
                &[("s", &[1, 4], 0), ("x", &[4, 1], 0), ("s", &[4, 4], 0)],
                &[0, 1],
                &[2],
                &[(ADD, &[0, 1], &[2])],
                &[],
            )],
            vec![],
        ),
    );
    let model = path.to_str().unwrap();
    let (status, stdout, stderr) = nanoglia(&["check", model, "--states", "auto"]);
    assert_eq!((status, stderr.as_str()), (1, ""));
    assert!(
        stdout.contains("DOES NOT RUN: input `s` and output `s` cannot hold one state: "),
        "{stdout}"
    );
    let (status, json) = check_json(model, &["--states", "auto"]);
    assert_eq!(status, 1);
    assert_eq!(json["runs"], false);
    assert_eq!(json["error"]["code"], "invalid-argument");
    assert!(
        json["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("input `s` and output `s` cannot hold one state")
    );
    // Without the option, the model runs.
    let (status, _) = check_json(model, &[]);
    assert_eq!(status, 0);
}

#[test]
fn a_name_that_several_tensors_share_or_the_list_repeats_is_refused() {
    use signature_models::{ADD, graph_with, model};
    // Two inputs and one output have the name `cache`.
    let path = write_model(
        "states-twice.tflite",
        &model(
            vec![graph_with(
                &[("cache", &[4], 0), ("cache", &[4], 0), ("cache", &[4], 0)],
                &[0, 1],
                &[2],
                &[(ADD, &[0, 1], &[2])],
                &[],
            )],
            vec![],
        ),
    );
    let model = path.to_str().unwrap();
    // `auto` skips the name, and the model runs without states.
    let (status, json) = check_json(model, &["--states", "auto"]);
    assert_eq!(status, 0);
    assert_eq!(json["states"].as_array().unwrap().len(), 0);
    let (status, _, stderr) = nanoglia(&["check", model, "--states", "cache"]);
    assert_eq!(status, 2);
    assert!(
        stderr.contains("several graph inputs or outputs are named `cache`"),
        "{stderr}"
    );
    let language_model = repo(LANGUAGE_MODEL);
    let (status, _, stderr) = nanoglia(&[
        "check",
        language_model.to_str().unwrap(),
        "--states",
        "kv_cache_k_0,kv_cache_k_0",
    ]);
    assert_eq!(status, 2);
    assert!(stderr.contains("`kv_cache_k_0` is given twice"), "{stderr}");
}
