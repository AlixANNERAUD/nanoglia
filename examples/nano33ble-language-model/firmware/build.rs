//! Links with `memory.x` and cortex-m-rt's linker script, and chooses what the firmware embeds:
//!
//! - the model: the file named by `NANOGLIA_LANGUAGE_MODEL`, or the random model of
//!   `testdata/language-model`;
//! - the vocabulary: the llama2.c vocabulary file named by `NANOGLIA_LANGUAGE_MODEL_TOKENIZER`
//!   (`tok512.bin` for stories260K), or none: the firmware then reads and writes token numbers.
//!
//! For a vocabulary, it writes `vocabulary.rs` into `OUT_DIR`: the file, embedded as it is, and
//! the two tables of `Vocabulary`, computed here by the code of the library that the host tests
//! check, so that they are in flash and the firmware computes nothing at start.

use std::fmt::Write as _;
use std::{env, fs, path::Path, path::PathBuf};

#[allow(dead_code)]
#[path = "../language-model/src/tokenizer.rs"]
mod tokenizer;

/// The canonical path of the file named by the environment variable `variable`, or of `default`
/// if it is not set; `None` without either. A relative path is relative to the package directory,
/// where Cargo runs this script (the mise tasks make the paths absolute first).
fn file(variable: &str, default: Option<&str>) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed={variable}");
    let package = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let path = match env::var_os(variable) {
        Some(path) => package.join(path),
        None => package.join(default?),
    };
    let path = path
        .canonicalize()
        .unwrap_or_else(|e| panic!("{variable}: cannot open {}: {e}", path.display()));
    println!("cargo:rerun-if-changed={}", path.display());
    Some(path)
}

fn name(path: &Path) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::copy("memory.x", out.join("memory.x")).unwrap();
    println!("cargo:rustc-link-search={}", out.display());
    println!("cargo:rustc-link-arg-bins=-Tlink.x");
    println!("cargo:rerun-if-changed=memory.x");

    let model = file(
        "NANOGLIA_LANGUAGE_MODEL",
        Some("../../../testdata/language-model/model.tflite"),
    )
    .unwrap();
    println!("cargo:rustc-env=NANOGLIA_MODEL_PATH={}", model.display());
    println!("cargo:rustc-env=NANOGLIA_MODEL_NAME={}", name(&model));

    let mut source = String::new();
    match file("NANOGLIA_LANGUAGE_MODEL_TOKENIZER", None) {
        Some(path) => {
            let bytes = fs::read(&path).unwrap();
            let refuse = |error| -> ! {
                let reason = match error {
                    tokenizer::VocabularyError::Truncated => {
                        "it ends inside a record, or a length is negative"
                    }
                    tokenizer::VocabularyError::Empty => "it holds no token",
                    tokenizer::VocabularyError::Tables => "its tables do not match it",
                };
                panic!(
                    "{}: not a llama2.c vocabulary file ({reason})",
                    path.display()
                )
            };
            let count = tokenizer::count(&bytes).unwrap_or_else(|e| refuse(e));
            let (mut offsets, mut sorted) = (vec![0; count], vec![0; count]);
            tokenizer::index(&bytes, &mut offsets, &mut sorted).unwrap_or_else(|e| refuse(e));
            let table = |values: &[u32]| {
                values.iter().fold(String::new(), |mut text, value| {
                    write!(text, "{value},").unwrap();
                    text
                })
            };
            write!(
                source,
                "/// The vocabulary file `{name}` and its tables.\n\
                 static VOCABULARY: Option<EmbeddedVocabulary> = Some(EmbeddedVocabulary {{\n\
                 name: {name:?},\nfile: include_bytes!({path:?}),\noffsets: &[{offsets}],\n\
                 sorted: &[{sorted}],\n}});\n",
                name = name(&path),
                path = path.display().to_string(),
                offsets = table(&offsets),
                sorted = table(&sorted),
            )
            .unwrap();
        }
        None => source.push_str(
            "/// No vocabulary: token numbers.\n\
             static VOCABULARY: Option<EmbeddedVocabulary> = None;\n",
        ),
    }
    fs::write(out.join("vocabulary.rs"), source).unwrap();
}
