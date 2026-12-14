//! Command-line arguments, parsed by hand: one command and a few options do not need a crate.

use std::ffi::OsString;
use std::path::PathBuf;

/// The text of `nanoglia --help`.
pub const HELP: &str = "\
Check whether nanoglia runs a TensorFlow Lite model, before flashing anything.

Usage: nanoglia check [OPTIONS] <MODEL.tflite>

Lists every operator of the model with the kernel that runs it, or the reason no
kernel does, then the memory the model needs.

Options:
      --backends <LIST>  Backends of the firmware, a comma-separated list of
                         cmsis-nn, esp-nn and kernels: the Cargo features of
                         nanoglia with the same names [default: cmsis-nn,kernels]
      --ram <SIZE>       RAM budget for the graph and one execution context
                         (bytes, or with a binary suffix: 256k, 1M): the check
                         fails if they do not fit
      --signature <KEY>  Check the entry subgraph of the signature with this
                         key, as a firmware that loads this signature runs
                         it. The output lists the signatures of the model
      --states <LIST>    Hold graph inputs and outputs in state buffers, as a
                         firmware that loads the model with
                         LoadOptions::with_states does: auto pairs every input
                         with the one output of the same name (names that
                         several inputs or outputs share are skipped), or give
                         the names, separated by commas, of tensors that are an
                         input and an output. Without it, no state is declared
      --without-in-place
                         Merge no in-place pair of kernels, as a firmware that
                         loads the model with LoadOptions::without_in_place
      --without-fusion   Fuse no composite operator: replace each one by the
                         operators of its decomposition, as a firmware that
                         loads the model with LoadOptions::without_fusion
      --json             Print one JSON document instead of the table
  -h, --help             Print this help
  -V, --version          Print the version

Exit status: 0 if the model runs (and fits the budget), 1 if it does not,
2 if the arguments are wrong or the file cannot be read.

The float32 and int16 kernels, the rounding mode and the operators are Cargo
features of this tool (float, int16, single-rounding, all-ops or the op-* feature
of each operator), as they are features of nanoglia: build it with the features
of your firmware. The output says which ones were built in.";

/// The backends a check considers: the Cargo features `esp-nn`, `cmsis-nn` and `kernels` of
/// `nanoglia`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backends {
    pub esp_nn: bool,
    pub cmsis_nn: bool,
    pub kernels: bool,
}

impl Default for Backends {
    /// The default features of `nanoglia`.
    fn default() -> Self {
        Self {
            esp_nn: false,
            cmsis_nn: true,
            kernels: true,
        }
    }
}

impl Backends {
    fn parse(list: &str) -> Result<Self, String> {
        let mut backends = Self {
            esp_nn: false,
            cmsis_nn: false,
            kernels: false,
        };
        for name in list.split(',').map(str::trim) {
            match name {
                "esp-nn" => backends.esp_nn = true,
                "cmsis-nn" => backends.cmsis_nn = true,
                "kernels" => backends.kernels = true,
                other => {
                    return Err(format!(
                        "unknown backend `{other}` (expected cmsis-nn, esp-nn or kernels)"
                    ));
                }
            }
        }
        Ok(backends)
    }

    /// The feature names, in the order the registry tries the backends.
    pub fn names(&self) -> Vec<&'static str> {
        [
            (self.esp_nn, "esp-nn"),
            (self.cmsis_nn, "cmsis-nn"),
            (self.kernels, "kernels"),
        ]
        .into_iter()
        .filter_map(|(enabled, name)| enabled.then_some(name))
        .collect()
    }
}

/// The graph inputs and outputs that `--states` holds in state buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum States {
    /// Every graph input that has the name of a graph output.
    Auto,
    /// The tensors with these names, each an input and an output.
    Names(Vec<String>),
}

impl States {
    fn parse(list: &str) -> Result<Self, String> {
        if list.trim() == "auto" {
            return Ok(Self::Auto);
        }
        let names: Vec<String> = list.split(',').map(|name| name.trim().to_owned()).collect();
        if names.iter().any(String::is_empty) {
            return Err(format!(
                "invalid list of states `{list}` (expected `auto`, or names separated by commas)"
            ));
        }
        Ok(Self::Names(names))
    }
}

/// The arguments of `nanoglia check`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    pub model: PathBuf,
    pub json: bool,
    pub backends: Backends,
    /// RAM budget in bytes.
    pub ram: Option<usize>,
    /// The key of the signature to check.
    pub signature: Option<String>,
    /// The states to declare, `None` for no state.
    pub states: Option<States>,
    /// Whether the memory planner merges no in-place pair.
    pub without_in_place: bool,
    /// Whether loading fuses no composite operator.
    pub without_fusion: bool,
}

/// What the command line asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    Check(Check),
    Help,
    Version,
}

/// A size in bytes: digits, optionally followed by a binary suffix (`k`, `K`, `kB`, `KiB`: 1024;
/// `M`, `MB`, `MiB`: 1024²), as RAM sizes of microcontrollers are given.
pub fn parse_size(text: &str) -> Result<usize, String> {
    let invalid = || format!("invalid size `{text}` (expected bytes, or a number with k or M)");
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    let (number, suffix) = text.split_at(digits);
    let number: usize = number.parse().map_err(|_| invalid())?;
    let unit: usize = match suffix.trim().to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        _ => return Err(invalid()),
    };
    number.checked_mul(unit).ok_or_else(invalid)
}

/// Parses the arguments that follow the program name.
pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let mut command = None;
    let mut model = None;
    let mut json = false;
    let mut backends = Backends::default();
    let mut ram = None;
    let mut signature = None;
    let mut states = None;
    let mut without_in_place = false;
    let mut without_fusion = false;
    while let Some(arg) = args.next() {
        let Some(text) = arg.to_str() else {
            // Only a path may hold bytes that are not UTF-8.
            positional(&mut command, &mut model, arg)?;
            continue;
        };
        let (name, inline) = match text.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_owned())),
            _ => (text, None),
        };
        let mut value = |name: &str| -> Result<String, String> {
            match inline.clone().or_else(|| args.next()?.into_string().ok()) {
                Some(value) => Ok(value),
                None => Err(format!("`{name}` needs a value")),
            }
        };
        match name {
            "-h" | "--help" | "-V" | "--version" | "--json" | "--without-in-place"
            | "--without-fusion"
                if inline.is_some() =>
            {
                return Err(format!("`{name}` takes no value"));
            }
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--json" => json = true,
            "--without-in-place" => without_in_place = true,
            "--without-fusion" => without_fusion = true,
            "--states" => states = Some(States::parse(&value(name)?)?),
            "--backends" => backends = Backends::parse(&value(name)?)?,
            "--ram" => ram = Some(parse_size(&value(name)?)?),
            "--signature" => signature = Some(value(name)?),
            option if option.starts_with('-') && option.len() > 1 => {
                return Err(format!("unknown option `{option}`"));
            }
            _ => positional(&mut command, &mut model, arg)?,
        }
    }
    match (command.as_deref(), model) {
        (Some("check"), Some(model)) => Ok(Command::Check(Check {
            model,
            json,
            backends,
            ram,
            signature,
            states,
            without_in_place,
            without_fusion,
        })),
        (Some("check"), None) => Err("`check` needs the path of a model".to_owned()),
        (Some(other), _) => Err(format!("unknown command `{other}` (expected `check`)")),
        (None, _) => Err("no command (expected `check <MODEL.tflite>`)".to_owned()),
    }
}

/// Takes the command, then the model path.
fn positional(
    command: &mut Option<String>,
    model: &mut Option<PathBuf>,
    arg: OsString,
) -> Result<(), String> {
    if command.is_none() {
        *command = Some(arg.to_string_lossy().into_owned());
    } else if model.is_none() {
        *model = Some(PathBuf::from(arg));
    } else {
        return Err(format!(
            "unexpected argument `{}`: one model at a time",
            arg.to_string_lossy()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_str(args: &[&str]) -> Result<Command, String> {
        parse(args.iter().map(OsString::from))
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size("4096"), Ok(4096));
        assert_eq!(parse_size("256k"), Ok(256 * 1024));
        assert_eq!(parse_size("256KiB"), Ok(256 * 1024));
        assert_eq!(parse_size("1M"), Ok(1024 * 1024));
        assert_eq!(parse_size("2 MB"), Ok(2 * 1024 * 1024));
        for bad in ["", "k", "12x", "-1", "1.5M", "99999999999999999999M"] {
            assert!(parse_size(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn check_with_defaults_and_options() {
        assert_eq!(
            parse_str(&["check", "model.tflite"]),
            Ok(Command::Check(Check {
                model: PathBuf::from("model.tflite"),
                json: false,
                backends: Backends::default(),
                ram: None,
                signature: None,
                states: None,
                without_in_place: false,
                without_fusion: false,
            }))
        );
        let Ok(Command::Check(check)) = parse_str(&[
            "check",
            "--backends=kernels, esp-nn",
            "model.tflite",
            "--ram",
            "64k",
            "--json",
            "--signature=decode",
            "--without-in-place",
            "--without-fusion",
            "--states",
            "auto",
        ]) else {
            panic!("not a check");
        };
        assert_eq!(check.signature.as_deref(), Some("decode"));
        assert_eq!(check.backends.names(), ["esp-nn", "kernels"]);
        assert_eq!(check.ram, Some(65536));
        assert!(check.json);
        assert!(check.without_in_place);
        assert!(check.without_fusion);
        assert_eq!(check.states, Some(States::Auto));
    }

    #[test]
    fn states_are_auto_or_names() {
        let states = |list: &str| match parse_str(&["check", "m.tflite", "--states", list]) {
            Ok(Command::Check(check)) => Ok(check.states),
            Ok(_) => panic!("not a check"),
            Err(error) => Err(error),
        };
        assert_eq!(states("auto"), Ok(Some(States::Auto)));
        assert_eq!(
            states("k_0, v_0"),
            Ok(Some(States::Names(vec![
                "k_0".to_owned(),
                "v_0".to_owned()
            ])))
        );
        for bad in ["", "a,", ",a", "a,,b"] {
            assert!(states(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn help_version_and_errors() {
        assert_eq!(parse_str(&["--help"]), Ok(Command::Help));
        assert_eq!(parse_str(&["check", "-h"]), Ok(Command::Help));
        assert_eq!(parse_str(&["-V"]), Ok(Command::Version));
        for bad in [
            &[][..],
            &["check"],
            &["run", "model.tflite"],
            &["check", "a.tflite", "b.tflite"],
            &["check", "a.tflite", "--ram"],
            &["check", "a.tflite", "--backends", "tflm"],
            &["check", "a.tflite", "--backends", ""],
            &["check", "a.tflite", "--fast"],
            &["check", "a.tflite", "--signature"],
            &["check", "a.tflite", "--states"],
            &["check", "a.tflite", "--without-in-place=yes"],
            &["check", "a.tflite", "--without-fusion=yes"],
        ] {
            assert!(parse_str(bad).is_err(), "{bad:?}");
        }
    }
}
