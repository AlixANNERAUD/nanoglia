//! Runs the check of the library and keeps what it reports.

use crate::args::{Backends, States};
use nanoglia::core::backend::Backend;
use nanoglia::core::le::LeSlice;
use nanoglia::{
    Arena, DataType, Detail, Encoding, Error, ErrorCode, LoadOptions, MemoryBreakdown, ModelReport,
    OpCode, OperatorReport, Registry, SelectedKernel, StatePair, Target, TensorDesc,
};

/// A tensor of an operator.
#[derive(Clone, Debug)]
pub struct Tensor {
    /// Index of the tensor in the model.
    pub index: u32,
    /// TFLite name of the element type (`int8`, `float32`...).
    pub dtype: &'static str,
    pub shape: Vec<i32>,
    /// Whether the model holds its data (weights, biases, axes...).
    pub constant: bool,
}

/// An input or output of an operator.
#[derive(Clone, Debug)]
pub enum Slot {
    Tensor(Tensor),
    /// An optional input the model leaves out.
    Omitted,
    /// A tensor nanoglia cannot represent.
    Unknown(Error),
}

/// One operator of the model.
#[derive(Clone, Debug)]
pub struct Operator {
    pub index: usize,
    /// TFLite builtin operator code (32 for a custom operator).
    pub opcode: i32,
    /// Name of the builtin operator in the TFLite schema, or the custom code.
    pub name: String,
    pub custom: bool,
    pub version: i32,
    /// Index of the subgraph of the model that holds the operator: the entry subgraph, or the
    /// decomposition subgraph it was inlined from.
    pub subgraph: usize,
    /// Name of the innermost `STABLEHLO_COMPOSITE` operator whose decomposition holds the
    /// operator, `None` for an operator of the entry subgraph.
    pub composite: Option<String>,
    /// Name of the composite that the operator is, when loading fuses it: the operator is then a
    /// `STABLEHLO_COMPOSITE` operator that runs with a fused kernel, and the report has no
    /// operator for its decomposition. `None` for any other operator.
    pub fused_composite: Option<String>,
    pub inputs: Vec<Slot>,
    pub outputs: Vec<Slot>,
    /// The kernel that runs it, or why none does.
    pub kernel: Result<SelectedKernel, Error>,
}

/// A signature of the model: a named entry point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    pub key: String,
    /// Index of the entry subgraph.
    pub subgraph: usize,
    /// The names of the inputs and of the outputs, in the order of the entry subgraph (the
    /// indices of `Graph::input` and `Graph::output`), as `Graph::input` names them.
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// The signatures of a model and its number of subgraphs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Signatures {
    pub list: Vec<Signature>,
    pub subgraphs: usize,
}

impl Signatures {
    /// The position in `list` of the signature a check with `key` walks, as
    /// `LoadOptions::with_signature` selects it: the first one with this key, or without a key
    /// the only signature of a model with several subgraphs.
    ///
    /// A position, not a key: two signatures can have the same key, and only the first is
    /// loaded.
    pub fn selected(&self, key: Option<&str>) -> Option<usize> {
        match key {
            Some(key) => self.list.iter().position(|signature| signature.key == key),
            None if self.subgraphs > 1 && self.list.len() == 1 => Some(0),
            None => None,
        }
    }
}

/// The names of the tensors `list` of `subgraph`, as `Graph::input` gives them when the graph
/// is loaded from a signature whose names are `maps`: the first name of the signature for the
/// tensor if it is not empty, the name of the tensor otherwise. Names for tensors that are not
/// in `list` are ignored.
fn names(
    subgraph: &nanoglia_tflite::SubGraph<'_>,
    list: LeSlice<'_, i32>,
    maps: &[nanoglia_tflite::TensorMap<'_>],
) -> Vec<String> {
    list.iter()
        .map(|raw| {
            let tensor = usize::try_from(raw).unwrap_or(usize::MAX);
            let given = maps.iter().find(|map| map.tensor == tensor);
            match given {
                Some(map) if !map.name.is_empty() => map.name,
                _ => subgraph.tensor(tensor).map_or("", |desc| desc.name),
            }
            .to_owned()
        })
        .collect()
}

/// The signatures of `model`, `None` if it is not a TFLite model.
pub fn signatures(model: &[u8]) -> Option<Signatures> {
    let model = nanoglia_tflite::Model::parse(model).ok()?;
    let list = (0..model.signature_count())
        .filter_map(|i| model.signature(i).ok())
        .filter_map(|signature| {
            let entry = model.subgraph(signature.subgraph_index()).ok()?;
            let inputs: Vec<_> = (0..signature.input_count())
                .filter_map(|i| signature.input(i).ok())
                .collect();
            let outputs: Vec<_> = (0..signature.output_count())
                .filter_map(|i| signature.output(i).ok())
                .collect();
            Some(Signature {
                key: signature.key().to_owned(),
                subgraph: signature.subgraph_index(),
                inputs: names(&entry, entry.inputs(), &inputs),
                outputs: names(&entry, entry.outputs(), &outputs),
            })
        })
        .collect();
    Some(Signatures {
        list,
        subgraphs: model.subgraph_count(),
    })
}

/// The names of the inputs and of the outputs of the graph a check loads, in the order of
/// `Graph::input` and `Graph::output`. `signature` is the position in `signatures.list` of the
/// signature the check walks, if it walks one ([`Signatures::selected`]). `None` when the check
/// walks no subgraph: not a TFLite model, or several subgraphs and no signature to select one.
pub fn graph_names(
    model: &[u8],
    signatures: &Signatures,
    signature: Option<usize>,
) -> Option<(Vec<String>, Vec<String>)> {
    if let Some(signature) = signature.and_then(|position| signatures.list.get(position)) {
        return Some((signature.inputs.clone(), signature.outputs.clone()));
    }
    let model = nanoglia_tflite::Model::parse(model).ok()?;
    if model.subgraph_count() != 1 {
        return None;
    }
    let entry = model.subgraph(0).ok()?;
    Some((
        names(&entry, entry.inputs(), &[]),
        names(&entry, entry.outputs(), &[]),
    ))
}

/// A graph input and a graph output that hold one state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    /// Index of the input, in the order of `Graph::input`.
    pub input: usize,
    /// Index of the output, in the order of `Graph::output`.
    pub output: usize,
    /// The name of the input.
    pub input_name: String,
    /// The name of the output.
    pub output_name: String,
}

/// The states that `--states` asks for, in the order of the inputs (`auto`) or of the list.
///
/// `auto` pairs each input with the output of the same name, for the names that exactly one
/// input and exactly one output have: a name shared by several inputs or several outputs does
/// not tell which tensors to pair, so `auto` skips it. A list takes each name as the input and
/// the output that have it. The library takes indices: finding the names is the work of this
/// tool.
///
/// # Errors
///
/// The message names a tensor of the list that is not an input, not an output, that several
/// inputs or outputs share, or that the list gives twice.
pub fn resolve_states(
    names: &(Vec<String>, Vec<String>),
    states: &States,
) -> Result<Vec<State>, String> {
    let (inputs, outputs) = names;
    let state = |input: usize, output: usize| State {
        input,
        output,
        input_name: inputs[input].clone(),
        output_name: outputs[output].clone(),
    };
    let find = |list: &[String], name: &str| list.iter().position(|known| known == name);
    let shared = |name: &str| {
        let count = |list: &[String]| list.iter().filter(|known| *known == name).count();
        count(inputs) > 1 || count(outputs) > 1
    };
    match states {
        States::Auto => Ok(inputs
            .iter()
            .enumerate()
            .filter(|(_, name)| !name.is_empty() && !shared(name))
            .filter_map(|(input, name)| Some(state(input, find(outputs, name)?)))
            .collect()),
        States::Names(list) => list
            .iter()
            .enumerate()
            .map(|(position, name)| {
                if list[..position].contains(name) {
                    return Err(format!("`{name}` is given twice in --states"));
                }
                if shared(name) {
                    return Err(format!(
                        "several graph inputs or outputs are named `{name}`: --states cannot \
                         tell which to pair"
                    ));
                }
                let input = find(inputs, name)
                    .ok_or_else(|| format!("no graph input named `{name}` to hold as a state"))?;
                let output = find(outputs, name)
                    .ok_or_else(|| format!("no graph output named `{name}` to hold as a state"))?;
                Ok(state(input, output))
            })
            .collect(),
    }
}

/// What the library reports for a model.
#[derive(Clone, Debug)]
pub struct Report {
    pub operators: Vec<Operator>,
    /// Number of operators without a kernel.
    pub unsupported: usize,
    /// What loading allocates, or why the model does not load.
    pub memory: Result<MemoryBreakdown, Error>,
}

/// The TFLite name of a tensor type.
fn dtype_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::F32 => "float32",
        DataType::F16 => "float16",
        DataType::I32 => "int32",
        DataType::U8 => "uint8",
        DataType::I64 => "int64",
        DataType::Bool => "bool",
        DataType::I16 => "int16",
        DataType::I8 => "int8",
        DataType::F64 => "float64",
        DataType::U64 => "uint64",
        DataType::U32 => "uint32",
        DataType::U16 => "uint16",
        DataType::I4 => "int4",
        DataType::BF16 => "bfloat16",
        _ => "unknown",
    }
}

fn tensor(desc: &TensorDesc<'_>) -> Tensor {
    Tensor {
        index: desc.index,
        dtype: dtype_name(desc.dtype),
        shape: desc.dims.as_slice().to_vec(),
        constant: desc.is_constant(),
    }
}

fn operator(op: &OperatorReport<'_>) -> Operator {
    let (opcode, name, custom) = match op.opcode() {
        OpCode::Builtin(builtin) => (
            builtin.0,
            builtin
                .name()
                .map_or_else(|| format!("BUILTIN_{}", builtin.0), str::to_owned),
            false,
        ),
        OpCode::Custom(name) => (nanoglia::BuiltinOp::CUSTOM.0, name.to_owned(), true),
    };
    Operator {
        index: op.index(),
        opcode,
        name,
        custom,
        version: op.version(),
        subgraph: op.subgraph(),
        composite: op.composite().map(|options| options.name.to_owned()),
        fused_composite: op.fused_composite().map(|options| options.name.to_owned()),
        inputs: (0..op.input_count())
            .map(|i| match op.input(i) {
                Ok(Some(desc)) => Slot::Tensor(tensor(&desc)),
                Ok(None) => Slot::Omitted,
                Err(error) => Slot::Unknown(error),
            })
            .collect(),
        outputs: (0..op.output_count())
            .map(|i| match op.output(i) {
                Ok(desc) => Slot::Tensor(tensor(&desc)),
                Err(error) => Slot::Unknown(error),
            })
            .collect(),
        kernel: op.kernel(),
    }
}

/// The largest working memory the check may ask for: a model that needs more is refused rather
/// than left to exhaust the computer's memory.
const MAX_WORKING_BYTES: usize = 1 << 30;

/// Checks `model` (aligned to 16 bytes) against `backends`, tried in the order of nanoglia's
/// default registry: ESP-NN, CMSIS-NN, then the Rust kernels.
///
/// With `signature`, the entry subgraph of that signature is checked
/// ([`LoadOptions::with_signature`]).
///
/// With `states`, those pairs are held in state buffers ([`LoadOptions::with_states`]); with
/// `without_in_place`, the planner merges no in-place pair ([`LoadOptions::without_in_place`]);
/// with `without_fusion`, loading fuses no composite operator ([`LoadOptions::without_fusion`]).
///
/// An error means the operators could not be walked at all: not a TFLite model, several
/// subgraphs and no single signature to select one, or no signature with the key `signature`.
pub fn check(
    model: &[u8],
    backends: Backends,
    signature: Option<&str>,
    states: &[State],
    without_in_place: bool,
    without_fusion: bool,
) -> Result<Report, Error> {
    let mut list: Vec<&dyn Backend> = Vec::new();
    if backends.esp_nn {
        list.push(&nanoglia_esp_nn::BACKEND);
    }
    if backends.cmsis_nn {
        list.push(&nanoglia_cmsis_nn::BACKEND);
    }
    if backends.kernels {
        list.push(&nanoglia_kernels::BACKEND);
    }
    let registry = Registry::new(&list);
    let pairs: Vec<StatePair> = states
        .iter()
        .map(|state| StatePair {
            input: state.input,
            output: state.output,
        })
        .collect();
    let mut options = LoadOptions::new().with_states(&pairs);
    if let Some(key) = signature {
        options = options.with_signature(key);
    }
    if without_in_place {
        options = options.without_in_place();
    }
    if without_fusion {
        options = options.without_fusion();
    }

    // The check only borrows working memory, from a buffer as a firmware would give it. Its size
    // depends on the model: when the buffer is too small, the check says how much it asked for
    // before reporting any operator, and runs again with that.
    let mut size = 64 * 1024;
    loop {
        let mut buffer = vec![0u8; size];
        let arena = Arena::new(&mut buffer);
        let mut operators = Vec::new();
        let result = ModelReport::check_with_options(
            &registry,
            &[model],
            Encoding::Autodetect,
            Target::Auto,
            options,
            &arena,
            |op| operators.push(operator(op)),
        );
        match result {
            Ok(report) => {
                return Ok(Report {
                    operators,
                    unsupported: report.unsupported,
                    memory: report.memory,
                });
            }
            Err(Error {
                detail: Detail::OutOfMemory { requested },
                ..
            }) if requested > size / 2 && requested <= MAX_WORKING_BYTES / 2 => {
                // Room for the block and for aligning it.
                size = requested * 2;
            }
            Err(error) => return Err(error),
        }
    }
}

/// The wasi-nn name of an error code.
pub fn code_name(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::InvalidArgument => "invalid-argument",
        ErrorCode::InvalidEncoding => "invalid-encoding",
        ErrorCode::Timeout => "timeout",
        ErrorCode::RuntimeError => "runtime-error",
        ErrorCode::UnsupportedOperation => "unsupported-operation",
        ErrorCode::TooLarge => "too-large",
        ErrorCode::NotFound => "not-found",
        ErrorCode::Security => "security",
        ErrorCode::Unknown => "unknown",
    }
}

impl Operator {
    /// Whether the operator is a `STABLEHLO_COMPOSITE` operator, which runs only when loading
    /// inlines its decomposition.
    pub fn is_composite(&self) -> bool {
        !self.custom && self.opcode == nanoglia::BuiltinOp::STABLEHLO_COMPOSITE.0
    }

    /// Why the operator has no kernel, in words a model author can act on.
    pub fn explain(&self, error: Error) -> String {
        match error.detail {
            Detail::MalformedModel { .. } if self.is_composite() => {
                "malformed composite: its decomposition calls itself or the entry subgraph \
                 (directly or through other decompositions), or has another number of inputs or \
                 outputs than the operator"
                    .to_owned()
            }
            Detail::UnsupportedStructure if self.is_composite() => {
                "composite not inlined: nested deeper than 4 composites, more than 16 inputs or 8 \
                 outputs, an omitted input, over the inlining budget, tensor ids above \
                 2147483647, or a parameter of the decomposition that is not a distinct \
                 activation with the type, shape and quantization of the tensor of the operator"
                    .to_owned()
            }
            _ => explain(error),
        }
    }
}

/// An error in words a model author can act on.
pub fn explain(error: Error) -> String {
    match error.detail {
        Detail::UnsupportedOp { .. } => {
            "no selected backend runs this operator with these types, shapes and options".to_owned()
        }
        Detail::UnsupportedType { tensor } => format!(
            "tensor {tensor} has a type, rank or quantization scheme nanoglia cannot represent"
        ),
        Detail::UnsupportedStructure => "unsupported structure: several subgraphs without a \
             signature to select one, a variable (stateful) tensor, an operator with more than \
             16 inputs or 8 outputs, or a composite operator that cannot be inlined"
            .to_owned(),
        // Defensive: main exits with status 2 before the check when the model has no signature
        // with the key of `--signature`, so a check does not return this error today.
        Detail::None if error.code == ErrorCode::NotFound => {
            "the model has no signature with this key".to_owned()
        }
        Detail::ShapeMismatch { tensor } => {
            format!("tensor {tensor} does not have a shape the operator accepts")
        }
        Detail::Misaligned { tensor } => {
            format!("the data of constant tensor {tensor} is not aligned for its type in the file")
        }
        Detail::MalformedModel { offset } => format!("malformed model (byte {offset})"),
        Detail::UnsupportedSchema { version } => {
            format!("TFLite schema version {version} (nanoglia reads version 3)")
        }
        Detail::UnknownEncoding => "not a TensorFlow Lite model (no TFL3 identifier)".to_owned(),
        _ => error.to_string(),
    }
}
