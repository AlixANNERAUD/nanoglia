//! The two renderings of a check: a table for people, JSON for programs.

use crate::args::Check;
use crate::report::{Operator, Report, Signatures, Slot, State, Tensor, code_name, explain};
use nanoglia::{Detail, Error, MemoryBreakdown};
use std::fmt::Write as _;

/// Everything a rendering shows.
pub struct Outcome<'a> {
    pub args: &'a Check,
    /// Size of the model file.
    pub model_bytes: usize,
    /// The signatures of the model, empty if it has none or is not a TFLite model.
    pub signatures: Signatures,
    /// The states held in state buffers, as `--states` resolved them.
    pub states: Vec<State>,
    /// The report, or why the operators could not be walked.
    pub report: Result<Report, Error>,
}

impl Outcome<'_> {
    /// What loading allocates, if the model loads.
    pub fn memory(&self) -> Option<MemoryBreakdown> {
        self.report.as_ref().ok()?.memory.ok()
    }

    /// Whether every operator has a kernel and the model loads.
    pub fn runs(&self) -> bool {
        self.memory().is_some()
    }

    /// The RAM of the graph and one execution context in one arena
    /// (`MemoryRequirements::arena_bytes(1)`).
    pub fn arena_bytes(&self) -> Option<usize> {
        Some(self.memory()?.requirements().arena_bytes(1))
    }

    /// Whether the model fits the RAM budget; `None` without a budget or when it does not run.
    pub fn fits(&self) -> Option<bool> {
        Some(self.arena_bytes()? <= self.args.ram?)
    }

    /// Whether the check passes: the model runs, within the budget if there is one.
    pub fn passes(&self) -> bool {
        self.runs() && self.fits() != Some(false)
    }

    /// The position in the list of signatures of the one the check walks, if it walks one.
    pub fn checked_signature(&self) -> Option<usize> {
        self.signatures.selected(self.args.signature.as_deref())
    }

    /// Why the model does not load or does not fit, with a hint where the command line can
    /// change the result: `--signature` when the model has several subgraphs and signatures,
    /// none named, and no signature that loading selects without a key. Only then is the
    /// structure error caused by the choice of the subgraph, and not by a variable tensor or
    /// an operator with too many inputs or outputs.
    fn explain_model(&self, error: Error) -> String {
        if let Detail::InvalidState { pair } = error.detail {
            if let Some(state) = self.states.get(pair as usize) {
                return format!(
                    "input `{}` and output `{}` cannot hold one state: a constant tensor, \
                     tensors that differ in type, shape or quantization, a tensor in two \
                     states, an output that is another input, or an input that is also \
                     another output",
                    state.input_name, state.output_name
                );
            }
        }
        let text = explain(error);
        if error.detail == Detail::UnsupportedStructure
            && self.args.signature.is_none()
            && self.signatures.subgraphs > 1
            && !self.signatures.list.is_empty()
            && self.signatures.selected(None).is_none()
        {
            format!("{text} (choose a signature with --signature)")
        } else {
            text
        }
    }
}

/// A signature key for the text output: `""` for the empty key, which would be invisible.
pub fn key_text(key: &str) -> &str {
    if key.is_empty() { "\"\"" } else { key }
}

/// A list of input or output names for the text output: `(none)` for an empty list, and `""`
/// for an empty name.
fn names_text(names: &[String]) -> String {
    if names.is_empty() {
        return "(none)".to_owned();
    }
    names
        .iter()
        .map(|name| key_text(name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The Cargo features this build checks with, besides the backends. Without `all-ops`, the tool
/// was built with some `op-*` features only and the other operators have no kernel.
fn features() -> [(&'static str, bool); 4] {
    [
        ("float", cfg!(feature = "float")),
        ("int16", cfg!(feature = "int16")),
        ("single-rounding", cfg!(feature = "single-rounding")),
        ("all-ops", cfg!(feature = "all-ops")),
    ]
}

fn tensor_text(tensor: &Tensor) -> String {
    let shape: Vec<String> = tensor.shape.iter().map(i32::to_string).collect();
    format!("{}[{}]", tensor.dtype, shape.join(","))
}

/// The tensors an operator computes on: constants are only counted.
fn slots_text(slots: &[Slot]) -> String {
    let mut parts = Vec::new();
    let mut constants = 0;
    for slot in slots {
        match slot {
            Slot::Tensor(tensor) if tensor.constant => constants += 1,
            Slot::Tensor(tensor) => parts.push(tensor_text(tensor)),
            Slot::Omitted => {}
            Slot::Unknown(_) => parts.push("?".to_owned()),
        }
    }
    if constants > 0 {
        parts.push(format!("+{constants} const"));
    }
    parts.join(" ")
}

fn operator_text(op: &Operator) -> String {
    let text = if op.custom {
        format!("custom {} v{}", op.name, op.version)
    } else {
        format!("{} v{}", op.name, op.version)
    };
    match (&op.composite, &op.fused_composite) {
        (Some(composite), Some(fused)) => format!("{text} fused {fused} in {composite}"),
        (Some(composite), None) => format!("{text} in {composite}"),
        (None, Some(fused)) => format!("{text} fused {fused}"),
        (None, None) => text,
    }
}

/// Where the operators, types and restrictions of each backend are listed.
const SUPPORTED_OPERATORS: &str = "https://github.com/AlixANNERAUD/nanoglia/blob/main/documentation/reference/supported-operators.md";

/// Why operator `op` has no kernel, short enough for a table cell.
fn reason(op: &Operator, error: Error) -> String {
    match error.detail {
        Detail::UnsupportedOp { .. } => "no kernel for these types, shapes and options".to_owned(),
        _ => op.explain(error),
    }
}

/// The names of the operators without a kernel, with how many times each blocks.
fn blocking(operators: &[Operator]) -> String {
    let mut names: Vec<(String, usize)> = Vec::new();
    for op in operators.iter().filter(|op| op.kernel.is_err()) {
        let name = operator_text(op);
        match names.iter_mut().find(|(known, _)| *known == name) {
            Some((_, count)) => *count += 1,
            None => names.push((name, 1)),
        }
    }
    let parts: Vec<String> = names
        .iter()
        .map(|(name, count)| format!("{name} x{count}"))
        .collect();
    parts.join(", ")
}

/// What the states of a check cost: their number, and how many bytes the end of each inference
/// copies. `ModelReport` gives no mode for each state, so the text says "all in place" or "all
/// copied" only when the two sums decide it (never for states of zero bytes).
fn states_text(states: &[State], memory: &MemoryBreakdown) -> String {
    let count = states.len();
    let plural = if count == 1 { "state" } else { "states" };
    if count == 0 {
        return "none: no graph input has the name of a graph output".to_owned();
    }
    let mode = if memory.state_bytes == 0 {
        ""
    } else if memory.copied_state_bytes == 0 {
        ", all in place"
    } else if memory.copied_state_bytes == memory.state_bytes {
        ", all copied"
    } else {
        ""
    };
    format!(
        "{count} {plural}{mode}, {} bytes copied after each inference",
        memory.copied_state_bytes
    )
}

/// The table and the summary.
pub fn text(outcome: &Outcome<'_>) -> String {
    let mut out = String::new();
    let args = outcome.args;
    let enabled: Vec<&str> = features()
        .iter()
        .filter_map(|(name, on)| on.then_some(*name))
        .collect();
    let _ = writeln!(
        out,
        "model: {} ({} bytes)",
        args.model.display(),
        outcome.model_bytes
    );
    let checked = outcome.checked_signature();
    for (position, signature) in outcome.signatures.list.iter().enumerate() {
        let _ = writeln!(
            out,
            "signature {}{}: subgraph {}, inputs {}; outputs {}",
            key_text(&signature.key),
            if checked == Some(position) {
                " (checked)"
            } else {
                ""
            },
            signature.subgraph,
            names_text(&signature.inputs),
            names_text(&signature.outputs),
        );
    }
    let _ = writeln!(
        out,
        "checked with: backends {}; features {}{}{}",
        args.backends.names().join(", "),
        if enabled.is_empty() {
            "none".to_owned()
        } else {
            enabled.join(", ")
        },
        if args.without_in_place {
            "; without in-place pairs"
        } else {
            ""
        },
        if args.without_fusion {
            "; without fusion"
        } else {
            ""
        },
    );
    let _ = writeln!(out);

    let report = match &outcome.report {
        Ok(report) => report,
        Err(error) => {
            let _ = writeln!(out, "DOES NOT RUN: {}", outcome.explain_model(*error));
            return out;
        }
    };

    let header = ["#", "operator", "inputs", "outputs", "kernel"].map(str::to_owned);
    let rows: Vec<[String; 5]> = report
        .operators
        .iter()
        .map(|op| {
            [
                op.index.to_string(),
                operator_text(op),
                slots_text(&op.inputs),
                slots_text(&op.outputs),
                match &op.kernel {
                    Ok(kernel) => kernel.name.to_owned(),
                    Err(error) => format!("NONE: {}", reason(op, *error)),
                },
            ]
        })
        .collect();
    let mut widths = header.each_ref().map(|cell| cell.chars().count());
    for row in &rows {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    for row in std::iter::once(&header).chain(&rows) {
        let _ = write!(out, "{:>index$}", row[0], index = widths[0]);
        for (cell, width) in row[1..4].iter().zip(&widths[1..4]) {
            let _ = write!(out, "  {cell:<width$}");
        }
        let _ = writeln!(out, "  {}", row[4]);
    }
    let _ = writeln!(out);

    let count = report.operators.len();
    match report.memory {
        Ok(memory) => {
            let arena = memory.requirements().arena_bytes(1);
            match (outcome.fits(), args.ram) {
                (Some(false), Some(ram)) => {
                    let _ = writeln!(
                        out,
                        "DOES NOT FIT: every operator has a kernel, but the graph and one \
                         execution context need {arena} bytes, {} more than the budget of {ram}.",
                        arena - ram
                    );
                }
                _ => {
                    let _ = writeln!(out, "RUNS: {count} of {count} operators have a kernel.");
                }
            }
            let _ = writeln!(out);
            let _ = writeln!(out, "memory (bytes):");
            let _ = writeln!(
                out,
                "  graph block        {:>9}  of which prepared kernel parameters {}",
                memory.graph_bytes, memory.persistent_bytes
            );
            let _ = writeln!(
                out,
                "  execution context  {:>9}  activations {} + scratch {}",
                memory.context_bytes, memory.activation_bytes, memory.scratch_bytes
            );
            if args.states.is_some() {
                let _ = writeln!(
                    out,
                    "  states in context  {:>9}  {}",
                    memory.state_bytes,
                    states_text(&outcome.states, &memory)
                );
            }
            let _ = writeln!(
                out,
                "  one arena for both {arena:>9}  MemoryRequirements::arena_bytes(1)"
            );
            if let (Some(ram), Some(fits)) = (args.ram, outcome.fits()) {
                let _ = writeln!(
                    out,
                    "  RAM budget         {ram:>9}  {}",
                    if fits {
                        format!("fits, {} bytes left", ram - arena)
                    } else {
                        format!("{} bytes short", arena - ram)
                    }
                );
            }
            let _ = writeln!(
                out,
                "  model              {:>9}  borrowed where it is stored, never copied",
                outcome.model_bytes
            );
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "Kernel selection does not depend on the target: a firmware built with these \
                 backends and\nfeatures selects these kernels.{}",
                if args.backends.esp_nn {
                    " Except that ESP-NN claims no operator on a target without\natomic \
                     compare-and-swap (Cortex-M0+, riscv32imc): the next backend runs it there."
                } else {
                    ""
                }
            );
            let _ = writeln!(
                out,
                "The sizes are those of this {}-bit build: on a 32-bit target the graph block is \
                 a little\nsmaller, and CMSIS-NN with DSP or Helium, or ESP-NN on an ESP32-S3, \
                 may ask for another\nscratch size.",
                usize::BITS
            );
        }
        Err(_) if report.unsupported > 0 => {
            let _ = writeln!(
                out,
                "DOES NOT RUN: {} of {count} operators {} no kernel ({}).",
                report.unsupported,
                if report.unsupported == 1 {
                    "has"
                } else {
                    "have"
                },
                blocking(&report.operators)
            );
            let _ = writeln!(
                out,
                "What each backend runs, with which types and restrictions:\n{SUPPORTED_OPERATORS}"
            );
            let composite = |op: &Operator| op.is_composite() && op.kernel.is_err();
            if report.operators.iter().any(composite) {
                let _ = writeln!(
                    out,
                    "The conditions to inline a composite operator:\n\
                     {SUPPORTED_OPERATORS}#composite-operators"
                );
            }
        }
        Err(error) => {
            let _ = writeln!(out, "DOES NOT RUN: {}", outcome.explain_model(error));
        }
    }
    out
}

/// A JSON string.
fn string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn array(items: impl IntoIterator<Item = String>) -> String {
    let items: Vec<String> = items.into_iter().collect();
    format!("[{}]", items.join(", "))
}

fn option(value: Option<String>) -> String {
    value.unwrap_or_else(|| "null".to_owned())
}

fn error_json(error: Error) -> String {
    error_json_with(error, explain(error))
}

fn error_json_with(error: Error, message: String) -> String {
    format!(
        "{{\"code\": {}, \"message\": {}}}",
        string(code_name(error.code)),
        string(&message)
    )
}

fn slot_json(slot: &Slot) -> String {
    match slot {
        Slot::Tensor(tensor) => format!(
            "{{\"tensor\": {}, \"type\": {}, \"shape\": {}, \"constant\": {}}}",
            tensor.index,
            string(tensor.dtype),
            array(tensor.shape.iter().map(i32::to_string)),
            tensor.constant
        ),
        Slot::Omitted => "null".to_owned(),
        Slot::Unknown(error) => format!("{{\"error\": {}}}", error_json(*error)),
    }
}

fn operator_json(op: &Operator) -> String {
    let kernel = op.kernel.as_ref().ok();
    format!(
        "{{\"index\": {}, \"opcode\": {}, \"name\": {}, \"custom\": {}, \"version\": {}, \
         \"subgraph\": {}, \"composite\": {}, \"fused_composite\": {}, \"inputs\": {}, \
         \"outputs\": {}, \"kernel\": {}, \"backend\": {}, \"persistent_bytes\": {}, \"scratch_bytes\": {}, \
         \"error\": {}}}",
        op.index,
        op.opcode,
        string(&op.name),
        op.custom,
        op.version,
        op.subgraph,
        option(op.composite.as_deref().map(string)),
        option(op.fused_composite.as_deref().map(string)),
        array(op.inputs.iter().map(slot_json)),
        array(op.outputs.iter().map(slot_json)),
        option(kernel.map(|kernel| string(kernel.name))),
        option(kernel.map(|kernel| string(kernel.backend))),
        option(kernel.map(|kernel| kernel.plan.persistent.to_string())),
        option(kernel.map(|kernel| kernel.plan.scratch.to_string())),
        option(
            op.kernel
                .err()
                .map(|error| error_json_with(error, op.explain(error)))
        ),
    )
}

/// One JSON document, on several lines (one per operator).
pub fn json(outcome: &Outcome<'_>) -> String {
    let args = outcome.args;
    let report = outcome.report.as_ref().ok();
    // The error that keeps the model from loading, when it is not the one of an operator.
    let model_error = match &outcome.report {
        Err(error) => Some(*error),
        Ok(report) if report.unsupported == 0 => report.memory.err(),
        Ok(_) => None,
    };
    let memory = outcome.memory().map(|memory| {
        format!(
            "{{\"graph_bytes\": {}, \"context_bytes\": {}, \"persistent_bytes\": {}, \
             \"activation_bytes\": {}, \"scratch_bytes\": {}, \"state_bytes\": {}, \
             \"copied_state_bytes\": {}, \"arena_bytes\": {}}}",
            memory.graph_bytes,
            memory.context_bytes,
            memory.persistent_bytes,
            memory.activation_bytes,
            memory.scratch_bytes,
            memory.state_bytes,
            memory.copied_state_bytes,
            memory.requirements().arena_bytes(1)
        )
    });
    let operators = report.map_or_else(Vec::new, |report| {
        report.operators.iter().map(operator_json).collect()
    });
    let mut out = String::from("{\n");
    let mut field = |name: &str, value: String, last: bool| {
        let _ = writeln!(out, "  \"{name}\": {value}{}", if last { "" } else { "," });
    };
    field(
        "model",
        format!(
            "{{\"path\": {}, \"bytes\": {}}}",
            string(&args.model.to_string_lossy()),
            outcome.model_bytes
        ),
        false,
    );
    field(
        "backends",
        array(args.backends.names().into_iter().map(string)),
        false,
    );
    field(
        "features",
        format!(
            "{{{}}}",
            features()
                .map(|(name, on)| format!("{}: {on}", string(name)))
                .join(", ")
        ),
        false,
    );
    let signatures = outcome.signatures.list.iter().map(|signature| {
        format!(
            "{{\"key\": {}, \"subgraph\": {}, \"inputs\": {}, \"outputs\": {}}}",
            string(&signature.key),
            signature.subgraph,
            array(signature.inputs.iter().map(|name| string(name))),
            array(signature.outputs.iter().map(|name| string(name))),
        )
    });
    field("signatures", array(signatures), false);
    field(
        "signature",
        option(
            outcome
                .checked_signature()
                .and_then(|position| outcome.signatures.list.get(position))
                .map(|signature| string(&signature.key)),
        ),
        false,
    );
    field(
        "states",
        option(args.states.as_ref().map(|_| {
            array(outcome.states.iter().map(|state| {
                format!(
                    "{{\"input\": {}, \"output\": {}, \"input_index\": {}, \
                     \"output_index\": {}}}",
                    string(&state.input_name),
                    string(&state.output_name),
                    state.input,
                    state.output
                )
            }))
        })),
        false,
    );
    field("without_in_place", args.without_in_place.to_string(), false);
    field("without_fusion", args.without_fusion.to_string(), false);
    field("pointer_bits", usize::BITS.to_string(), false);
    field("passes", outcome.passes().to_string(), false);
    field("runs", outcome.runs().to_string(), false);
    field(
        "unsupported",
        option(report.map(|report| report.unsupported.to_string())),
        false,
    );
    field(
        "error",
        option(model_error.map(|error| error_json_with(error, outcome.explain_model(error)))),
        false,
    );
    field("memory", option(memory), false);
    field(
        "ram_budget_bytes",
        option(args.ram.map(|ram| ram.to_string())),
        false,
    );
    field(
        "fits",
        option(outcome.fits().map(|fits| fits.to_string())),
        false,
    );
    field(
        "operators",
        if operators.is_empty() {
            "[]".to_owned()
        } else {
            format!("[\n    {}\n  ]", operators.join(",\n    "))
        },
        true,
    );
    out.push_str("}\n");
    out
}
