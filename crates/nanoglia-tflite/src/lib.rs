#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

use core::fmt;

use nanoglia_core::le::LeSlice;
use nanoglia_core::{
    BuiltinOp, DataType, Detail, Dims, Error, ErrorCode, OpCode, OpOptions, Quantization, Result,
    TensorDesc,
};

mod fb;
mod options;
mod schema;
mod verify;

use fb::{FbResult, Malformed, Table, TableSpan};
use schema::{
    buffer, model, operator, operator_code, quantization, signature_def, subgraph, tensor,
    tensor_map,
};

/// The flatbuffer file identifier of TFLite models, at byte offset 4.
pub const FILE_IDENTIFIER: &[u8; 4] = b"TFL3";

/// The only TFLite schema version nanoglia reads.
pub const SCHEMA_VERSION: u32 = 3;

/// A verified TFLite model, borrowing the model bytes.
///
/// Created by [`Model::parse`], which verifies the whole flatbuffer once. Accessors then return
/// views into the model bytes without copying them.
#[derive(Clone, Copy)]
pub struct Model<'m> {
    bytes: &'m [u8],
    description: &'m str,
    opcodes: TableSpan,
    subgraphs: TableSpan,
    buffers: TableSpan,
    signatures: TableSpan,
}

impl fmt::Debug for Model<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("version", &SCHEMA_VERSION)
            .field("description", &self.description)
            .field("subgraphs", &self.subgraphs.len())
            .field("buffers", &self.buffers.len())
            .field("signatures", &self.signatures.len())
            .finish_non_exhaustive()
    }
}

impl<'m> Model<'m> {
    /// Whether `bytes` carries the TFLite file identifier (`TFL3` at offset 4).
    pub fn is_tflite(bytes: &[u8]) -> bool {
        bytes.get(4..8) == Some(&FILE_IDENTIFIER[..])
    }

    /// Verifies `bytes` as a TFLite model and returns a view over it.
    ///
    /// Verification covers every table reachable from the root: offsets, vtables, vectors and
    /// strings are in bounds, strings are UTF-8, external buffers (`Buffer.offset/size`) fit in
    /// `bytes`, and operator codes, buffers and tensor indices referenced by subgraphs and
    /// operators are in range. Operator options must have the type of their operator. Also:
    ///
    /// - the entry subgraph of each signature is a subgraph of the model, and the tensor
    ///   indices of its inputs and outputs are tensors of this entry subgraph;
    /// - the decomposition subgraph index of `STABLEHLO_COMPOSITE` options is a subgraph of the
    ///   model, on any operator that has these options;
    /// - each `STABLEHLO_COMPOSITE` operator has its options (`builtin_options_2`).
    ///
    /// A work budget proportional to the size of `bytes` bounds the verification time. A
    /// model in which no structure is shared always stays within the budget. Only a model
    /// that shares one structure (a string, a table) between many tables can exceed it, and
    /// then verification fails.
    ///
    /// # Errors
    ///
    /// - [`Detail::UnknownEncoding`] (code [`ErrorCode::InvalidEncoding`]) if `bytes` does not
    ///   carry the `TFL3` identifier;
    /// - [`Detail::MalformedModel`] with the offending offset if verification fails;
    /// - [`Detail::UnsupportedSchema`] if the schema version is not [`SCHEMA_VERSION`].
    // Not inlined: a firmware is smaller when this function stays out of its callers (measured
    // for `thumbv7em-none-eabihf` with `opt-level = "s"`).
    #[inline(never)]
    pub fn parse(bytes: &'m [u8]) -> Result<Self> {
        if !Self::is_tflite(bytes) {
            return Err(Error::new(
                ErrorCode::InvalidEncoding,
                Detail::UnknownEncoding,
            ));
        }
        let root = Table::at(bytes, fb::follow(bytes, 0)?)?;
        let version: u32 = root.scalar(model::VERSION, 0)?;
        if version != SCHEMA_VERSION {
            return Err(Error::unsupported(Detail::UnsupportedSchema { version }));
        }
        verify::model(&root)?;
        Ok(Self {
            bytes,
            description: root.str(model::DESCRIPTION)?.unwrap_or(""),
            opcodes: root.table_span(model::OPERATOR_CODES)?,
            subgraphs: root.table_span(model::SUBGRAPHS)?,
            buffers: root.table_span(model::BUFFERS)?,
            signatures: root.table_span(model::SIGNATURE_DEFS)?,
        })
    }

    /// The schema version, always [`SCHEMA_VERSION`].
    pub fn version(&self) -> u32 {
        SCHEMA_VERSION
    }

    /// The model description, empty if absent.
    pub fn description(&self) -> &'m str {
        self.description
    }

    /// The model bytes.
    pub fn bytes(&self) -> &'m [u8] {
        self.bytes
    }

    /// The number of subgraphs; subgraph 0 is the main graph.
    ///
    /// The other subgraphs are called by operators of the model (the decomposition of a
    /// `STABLEHLO_COMPOSITE`, the bodies of `WHILE` and `IF`), or are the entry subgraphs of
    /// other signatures ([`Self::signature`]).
    pub fn subgraph_count(&self) -> usize {
        self.subgraphs.len()
    }

    /// The subgraph at `index`.
    ///
    /// # Errors
    ///
    /// [`Detail::IndexOutOfRange`] if `index >= self.subgraph_count()`.
    pub fn subgraph(&self, index: usize) -> Result<SubGraph<'m>> {
        let table = get(self.bytes, &self.subgraphs, index)?;
        Ok(SubGraph {
            bytes: self.bytes,
            opcodes: self.opcodes,
            buffers: self.buffers,
            name: table.str(subgraph::NAME)?.unwrap_or(""),
            tensors: table.table_span(subgraph::TENSORS)?,
            operators: table.table_span(subgraph::OPERATORS)?,
            inputs: table.slice(subgraph::INPUTS)?,
            outputs: table.slice(subgraph::OUTPUTS)?,
        })
    }

    /// The number of signatures (`SignatureDef`): the named entry points of the model.
    pub fn signature_count(&self) -> usize {
        self.signatures.len()
    }

    /// The signature at `index`.
    ///
    /// # Errors
    ///
    /// [`Detail::IndexOutOfRange`] if `index >= self.signature_count()`.
    pub fn signature(&self, index: usize) -> Result<Signature<'m>> {
        let table = get(self.bytes, &self.signatures, index)?;
        let entry: u32 = table.scalar(signature_def::SUBGRAPH_INDEX, 0)?;
        Ok(Signature {
            bytes: self.bytes,
            key: table.str(signature_def::SIGNATURE_KEY)?.unwrap_or(""),
            subgraph_index: entry as usize,
            inputs: table.table_span(signature_def::INPUTS)?,
            outputs: table.table_span(signature_def::OUTPUTS)?,
        })
    }

    /// The first signature whose key is `key`, or `None` if no signature has this key.
    pub fn signature_by_key(&self, key: &str) -> Result<Option<Signature<'m>>> {
        for index in 0..self.signature_count() {
            let signature = self.signature(index)?;
            if signature.key == key {
                return Ok(Some(signature));
            }
        }
        Ok(None)
    }
}

/// The contents of buffer `index`, `None` for buffer 0 (the empty sentinel) and empty buffers.
fn buffer_data<'m>(bytes: &'m [u8], buffers: &TableSpan, index: u32) -> FbResult<Option<&'m [u8]>> {
    if index == 0 {
        return Ok(None);
    }
    let table = buffers
        .get(bytes, index as usize)
        .map_err(|_| Malformed(0))?;
    let offset: u64 = table.scalar(buffer::OFFSET, 0)?;
    let data = if offset > 1 {
        // Data stored after the flatbuffer, at an offset from the start of the file.
        let size: u64 = table.scalar(buffer::SIZE, 0)?;
        external(bytes, offset, size).ok_or(Malformed(table.pos()))?
    } else {
        table.bytes(buffer::DATA)?
    };
    Ok((!data.is_empty()).then_some(data))
}

/// A signature of a [`Model`] (`SignatureDef`): a named entry point, with names for the inputs
/// and outputs of its entry subgraph.
///
/// Exporters write signatures for the functions of a model, such as `serving_default`, or
/// `decode` and `prefill` in a language model. The names of a signature are often different
/// from the names of the tensors.
#[derive(Clone, Copy)]
pub struct Signature<'m> {
    bytes: &'m [u8],
    key: &'m str,
    subgraph_index: usize,
    inputs: TableSpan,
    outputs: TableSpan,
}

impl fmt::Debug for Signature<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Signature")
            .field("key", &self.key)
            .field("subgraph_index", &self.subgraph_index)
            .field("inputs", &self.inputs.len())
            .field("outputs", &self.outputs.len())
            .finish()
    }
}

impl<'m> Signature<'m> {
    /// The signature key, empty if absent.
    pub fn key(&self) -> &'m str {
        self.key
    }

    /// The index of the entry subgraph, a valid index for [`Model::subgraph`].
    pub fn subgraph_index(&self) -> usize {
        self.subgraph_index
    }

    /// The number of named inputs.
    pub fn input_count(&self) -> usize {
        self.inputs.len()
    }

    /// The named input at `index`, in the order of the model.
    ///
    /// The tensor is a valid tensor index of the entry subgraph. The reader does not check
    /// that it is an input of the subgraph, or that names are unique.
    ///
    /// # Errors
    ///
    /// [`Detail::IndexOutOfRange`] if `index >= self.input_count()`.
    pub fn input(&self, index: usize) -> Result<TensorMap<'m>> {
        tensor_map(self.bytes, &self.inputs, index)
    }

    /// The number of named outputs.
    pub fn output_count(&self) -> usize {
        self.outputs.len()
    }

    /// The named output at `index`: as [`Self::input`].
    ///
    /// # Errors
    ///
    /// [`Detail::IndexOutOfRange`] if `index >= self.output_count()`.
    pub fn output(&self, index: usize) -> Result<TensorMap<'m>> {
        tensor_map(self.bytes, &self.outputs, index)
    }
}

/// A name of a [`Signature`] for a tensor of its entry subgraph (`TensorMap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorMap<'m> {
    /// The name in the signature, empty if absent.
    pub name: &'m str,
    /// The index of the tensor in the entry subgraph, below its
    /// [`SubGraph::tensor_count`].
    pub tensor: usize,
}

fn tensor_map<'m>(bytes: &'m [u8], maps: &TableSpan, index: usize) -> Result<TensorMap<'m>> {
    let table = get(bytes, maps, index)?;
    let tensor: u32 = table.scalar(tensor_map::TENSOR_INDEX, 0)?;
    Ok(TensorMap {
        name: table.str(tensor_map::NAME)?.unwrap_or(""),
        tensor: tensor as usize,
    })
}

/// A subgraph of a [`Model`]: tensors and operators in execution order.
#[derive(Clone, Copy)]
pub struct SubGraph<'m> {
    bytes: &'m [u8],
    opcodes: TableSpan,
    buffers: TableSpan,
    name: &'m str,
    tensors: TableSpan,
    operators: TableSpan,
    inputs: LeSlice<'m, i32>,
    outputs: LeSlice<'m, i32>,
}

impl fmt::Debug for SubGraph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubGraph")
            .field("name", &self.name)
            .field("tensors", &self.tensors.len())
            .field("operators", &self.operators.len())
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish()
    }
}

impl<'m> SubGraph<'m> {
    /// The subgraph name, empty if absent.
    pub fn name(&self) -> &'m str {
        self.name
    }

    /// The number of tensors.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// The tensor at `index`, with [`TensorDesc::index`] set to `index`.
    ///
    /// The shape is the `shape` field (`shape_signature` is ignored). Constant data is borrowed
    /// from the model; buffer 0 and empty buffers give `data: None`.
    ///
    /// # Errors
    ///
    /// - [`Detail::IndexOutOfRange`] if `index >= self.tensor_count()`;
    /// - [`Detail::UnsupportedType`] (code [`ErrorCode::UnsupportedOperation`]) if the tensor
    ///   cannot be represented: unknown or unsupported element type (string, complex, resource,
    ///   variant...), rank above [`nanoglia_core::MAX_RANK`], sparse tensor, data in an external
    ///   file, or a non-affine quantization scheme (`QuantizationParameters.details`).
    pub fn tensor(&self, index: usize) -> Result<TensorDesc<'m>> {
        let t = get(self.bytes, &self.tensors, index)?;
        let id = u32::try_from(index).unwrap_or(u32::MAX);
        let unsupported = Error::unsupported(Detail::UnsupportedType { tensor: id });

        let dtype = DataType::from_tflite(t.scalar(tensor::TYPE, 0)?).ok_or(unsupported)?;
        let shape = t.slice::<i32>(tensor::SHAPE)?;
        let dims = Dims::collect(shape.iter()).ok_or(unsupported)?;
        if t.has(tensor::SPARSITY)? || t.scalar::<u32>(tensor::EXTERNAL_BUFFER, 0)? != 0 {
            return Err(unsupported);
        }
        let quant = match t.table(tensor::QUANTIZATION)? {
            None => Quantization::NONE,
            Some(q) => {
                if q.scalar::<u8>(quantization::DETAILS_TYPE, 0)? != 0 {
                    return Err(unsupported);
                }
                Quantization {
                    scale: q.slice(quantization::SCALE)?,
                    zero_point: q.slice(quantization::ZERO_POINT)?,
                    axis: q.scalar(quantization::QUANTIZED_DIMENSION, 0)?,
                }
            }
        };
        Ok(TensorDesc {
            index: id,
            dtype,
            dims,
            quant,
            data: buffer_data(self.bytes, &self.buffers, t.scalar(tensor::BUFFER, 0)?)?,
            name: t.str(tensor::NAME)?.unwrap_or(""),
        })
    }

    /// Whether the tensor at `index` is a variable (state kept between invocations).
    ///
    /// # Errors
    ///
    /// [`Detail::IndexOutOfRange`] if `index >= self.tensor_count()`.
    pub fn tensor_is_variable(&self, index: usize) -> Result<bool> {
        Ok(get(self.bytes, &self.tensors, index)?.flag(tensor::IS_VARIABLE, false)?)
    }

    /// The indices of the input tensors, all in range.
    pub fn inputs(&self) -> LeSlice<'m, i32> {
        self.inputs
    }

    /// The indices of the output tensors, all in range.
    pub fn outputs(&self) -> LeSlice<'m, i32> {
        self.outputs
    }

    /// The number of operators.
    pub fn operator_count(&self) -> usize {
        self.operators.len()
    }

    /// The operator at `index`, operators being in execution order.
    ///
    /// # Errors
    ///
    /// - [`Detail::IndexOutOfRange`] if `index >= self.operator_count()`;
    /// - [`Detail::UnsupportedOp`] (code [`ErrorCode::UnsupportedOperation`]) if the options of
    ///   a decoded operator hold an enum value nanoglia does not know (padding, activation,
    ///   weights format) or a non-standard quantization contract (`FullyConnectedOptions.quant_spec`).
    pub fn operator(&self, index: usize) -> Result<Operator<'m>> {
        let op = get(self.bytes, &self.operators, index)?;
        let header = self.header(&op)?;
        let options = match header.code {
            OpCode::Builtin(builtin) => {
                options::decode(builtin, &op, u32::try_from(index).unwrap_or(u32::MAX))?
            }
            OpCode::Custom(_) => OpOptions::Custom(match large_custom_options(&op)? {
                Some(options) => options,
                None => op.bytes(operator::CUSTOM_OPTIONS)?,
            }),
        };
        Ok(Operator {
            code: header.code,
            version: header.version,
            options,
            inputs: header.inputs,
            outputs: header.outputs,
        })
    }

    /// The code, version and tensors of the operator at `index`, without decoding its options.
    ///
    /// Unlike [`Self::operator`], it does not fail on options nanoglia cannot decode: every
    /// operator of a parsed model has a header, so it describes even an operator that cannot run.
    ///
    /// # Errors
    ///
    /// [`Detail::IndexOutOfRange`] if `index >= self.operator_count()`.
    pub fn operator_header(&self, index: usize) -> Result<OperatorHeader<'m>> {
        Ok(self.header(&get(self.bytes, &self.operators, index)?)?)
    }

    fn header(&self, op: &Table<'m>) -> FbResult<OperatorHeader<'m>> {
        let opcode_index: u32 = op.scalar(operator::OPCODE_INDEX, 0)?;
        let code_table = self
            .opcodes
            .get(self.bytes, opcode_index as usize)
            .map_err(|_| Malformed(op.pos()))?;
        Ok(OperatorHeader {
            code: op_code(&code_table)?,
            version: code_table.scalar(operator_code::VERSION, 1)?,
            inputs: op.slice(operator::INPUTS)?,
            outputs: op.slice(operator::OUTPUTS)?,
        })
    }
}

/// The code, version and tensors of an operator of a [`SubGraph`], without its options
/// ([`SubGraph::operator_header`]).
#[derive(Clone, Copy, Debug)]
pub struct OperatorHeader<'m> {
    /// The operator code: `max(deprecated_builtin_code, builtin_code)`, or the custom code.
    pub code: OpCode<'m>,
    /// The operator version.
    pub version: i32,
    /// Input tensor indices; `-1` marks an omitted optional input.
    pub inputs: LeSlice<'m, i32>,
    /// Output tensor indices.
    pub outputs: LeSlice<'m, i32>,
}

/// An operator of a [`SubGraph`].
#[derive(Clone, Copy, Debug)]
pub struct Operator<'m> {
    /// The operator code: `max(deprecated_builtin_code, builtin_code)`, or the custom code.
    pub code: OpCode<'m>,
    /// The operator version.
    pub version: i32,
    /// The decoded options; schema defaults if the options table is absent.
    pub options: OpOptions<'m>,
    /// Input tensor indices; `-1` marks an omitted optional input.
    pub inputs: LeSlice<'m, i32>,
    /// Output tensor indices.
    pub outputs: LeSlice<'m, i32>,
}

/// The table at `index` of `tables`, or [`Detail::IndexOutOfRange`].
// Not inlined: a firmware is smaller when this function stays out of its callers (measured
// for `thumbv7em-none-eabihf` with `opt-level = "s"`).
#[inline(never)]
fn get<'m>(bytes: &'m [u8], tables: &TableSpan, index: usize) -> Result<Table<'m>> {
    if index >= tables.len() {
        return Err(Error::invalid_argument(Detail::IndexOutOfRange {
            index: u32::try_from(index).unwrap_or(u32::MAX),
        }));
    }
    Ok(tables.get(bytes, index)?)
}

/// The `size` bytes at `offset` from the start of the file, if in bounds.
pub(crate) fn external(bytes: &[u8], offset: u64, size: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(size).ok()?)?;
    bytes.get(start..end)
}

/// The builtin operator of an `OperatorCode` table, [`BuiltinOp::CUSTOM`] for a custom operator.
///
/// Reads only scalars: unlike [`op_code`], it does not check the custom code string.
pub(crate) fn builtin_op(code: &Table<'_>) -> FbResult<BuiltinOp> {
    let deprecated: i8 = code.scalar(operator_code::DEPRECATED_BUILTIN_CODE, 0)?;
    let builtin: i32 = code.scalar(operator_code::BUILTIN_CODE, 0)?;
    Ok(BuiltinOp(i32::from(deprecated).max(builtin)))
}

/// Decodes an `OperatorCode` table.
pub(crate) fn op_code<'m>(code: &Table<'m>) -> FbResult<OpCode<'m>> {
    let builtin = builtin_op(code)?;
    if builtin == BuiltinOp::CUSTOM {
        let name = code
            .str(operator_code::CUSTOM_CODE)?
            .ok_or(Malformed(code.pos()))?;
        Ok(OpCode::Custom(name))
    } else {
        Ok(OpCode::Builtin(builtin))
    }
}

/// The custom options an operator stores after the flatbuffer (`large_custom_options_*`), if any.
pub(crate) fn large_custom_options<'m>(op: &Table<'m>) -> FbResult<Option<&'m [u8]>> {
    let offset: u64 = op.scalar(operator::LARGE_CUSTOM_OPTIONS_OFFSET, 0)?;
    if offset <= 1 {
        return Ok(None);
    }
    let size: u64 = op.scalar(operator::LARGE_CUSTOM_OPTIONS_SIZE, 0)?;
    external(op.buf(), offset, size)
        .map(Some)
        .ok_or(Malformed(op.pos()))
}
