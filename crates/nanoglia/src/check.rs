//! Checking whether a model runs, operator by operator, without loading it.

use crate::graph::{self, Sizing, WorkingSections};
use crate::inline::{self, Scope, Visit};
use crate::{Encoding, LoadOptions, MemoryBreakdown, Registry, Target};
use core::alloc::Layout;
use nanoglia_core::backend::{BackendKind, KernelPlan};
use nanoglia_core::{
    ALIGN, Allocator, Block, CompositeOptions, Detail, Error, OpCode, OpOptions, Result,
    TensorDesc, align_up,
};
use nanoglia_tflite::OperatorHeader;

/// The kernel selected for an operator, in an [`OperatorReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SelectedKernel {
    /// Name of the kernel, as [`Graph::kernel_name`](crate::Graph::kernel_name) reports it (for
    /// example `"cmsis-nn/conv2d_s8"`).
    pub name: &'static str,
    /// Name of the backend that lends the kernel.
    pub backend: &'static str,
    /// Where the backend computes.
    pub kind: BackendKind,
    /// The memory the kernel asks for this operator: persistent parameters (in the graph block)
    /// and scratch (in each execution context, shared by all operators).
    pub plan: KernelPlan,
}

/// What [`ModelReport::check_with`] found for one operator of a model.
///
/// It describes the operator from the model alone (code, version, tensors), so it exists even
/// for an operator nanoglia cannot decode or run; [`Self::kernel`] then holds the reason.
///
/// It borrows the model bytes (`'a`), not the check: the operator code and the tensor
/// descriptions it returns can be kept after the closure returns.
///
/// The operators are those of the graph that loading builds: each `STABLEHLO_COMPOSITE`
/// operator is replaced by the operators of its decomposition subgraph
/// ([`Self::composite`] names it), and a composite operator that cannot be replaced is
/// reported as an operator without a kernel. A composite operator that loading fuses stays one
/// operator ([`Self::fused_composite`] names it).
#[derive(Clone, Copy)]
pub struct OperatorReport<'a> {
    scope: Scope<'a>,
    index: usize,
    /// Index of the subgraph of `scope` in the model.
    subgraph: usize,
    header: OperatorHeader<'a>,
    fused: Option<CompositeOptions<'a>>,
    kernel: Result<SelectedKernel>,
}

impl core::fmt::Debug for OperatorReport<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OperatorReport")
            .field("index", &self.index)
            .field("composite", &self.composite().map(|options| options.name))
            .field(
                "fused_composite",
                &self.fused_composite().map(|options| options.name),
            )
            .field("opcode", &self.header.code)
            .field("version", &self.header.version)
            .field("kernel", &self.kernel)
            .finish()
    }
}

impl<'a> OperatorReport<'a> {
    /// Index of the operator in the graph (execution order), as in
    /// [`Graph::kernel_name`](crate::Graph::kernel_name). The operators of a decomposition take
    /// the indices from the place of their composite operator, and the operators after it
    /// follow them.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Index of the subgraph of the model that holds the operator: the entry subgraph, or the
    /// decomposition subgraph it was inlined from.
    pub fn subgraph(&self) -> usize {
        self.subgraph
    }

    /// The options of the innermost `STABLEHLO_COMPOSITE` operator whose decomposition holds
    /// this operator, such as the name `odml.rms_norm`; `None` for an operator of the entry
    /// subgraph.
    pub fn composite(&self) -> Option<CompositeOptions<'a>> {
        self.scope.composite()
    }

    /// The options of this operator, if it is a `STABLEHLO_COMPOSITE` operator that loading
    /// fuses, such as the name `odml.scaled_dot_product_attention`: the operator then runs as
    /// one operator with a fused kernel, and the report has no operator for its decomposition.
    /// `None` for any other operator, and for a composite operator that loading inlines or
    /// refuses (with [`LoadOptions::without_fusion`], always).
    pub fn fused_composite(&self) -> Option<CompositeOptions<'a>> {
        self.fused
    }

    /// The operator code. [`BuiltinOp::name`](nanoglia_core::BuiltinOp::name) gives the name of
    /// a builtin operator.
    pub fn opcode(&self) -> OpCode<'a> {
        self.header.code
    }

    /// The version of the operator in the model.
    pub fn version(&self) -> i32 {
        self.header.version
    }

    /// Number of inputs, omitted optional ones included.
    pub fn input_count(&self) -> usize {
        self.header.inputs.len()
    }

    /// Number of outputs.
    pub fn output_count(&self) -> usize {
        self.header.outputs.len()
    }

    /// Description of input `i` (type, shape, quantization, constant data); `None` for an omitted
    /// optional input. Its index is its tensor id in the graph: the tensors of the entry
    /// subgraph keep their indices, and an input or output of a decomposition subgraph is the
    /// tensor of the composite operator.
    ///
    /// # Errors
    ///
    /// [`Detail::IndexOutOfRange`] if `i >= self.input_count()`, and
    /// [`Detail::UnsupportedType`] for a tensor nanoglia cannot represent (see
    /// [`SubGraph::tensor`](nanoglia_tflite::SubGraph::tensor)).
    pub fn input(&self, i: usize) -> Result<Option<TensorDesc<'a>>> {
        self.tensor(self.header.inputs.get(i), i)
    }

    /// Description of output `i`.
    ///
    /// # Errors
    ///
    /// As [`Self::input`].
    pub fn output(&self, i: usize) -> Result<TensorDesc<'a>> {
        self.tensor(self.header.outputs.get(i), i)?
            .ok_or_else(|| Error::malformed(0))
    }

    /// The kernel that runs the operator, or why none does: the error
    /// [`Graph::load_with`](crate::Graph::load_with) returns for this operator.
    ///
    /// The usual reasons are [`Detail::UnsupportedOp`] (no backend of the registry claims the
    /// operator with these types, shapes and options, or its options cannot be decoded),
    /// [`Detail::UnsupportedType`] (one of its tensors has a type nanoglia cannot represent) and
    /// [`Detail::UnsupportedStructure`] (a variable tensor, too many inputs or outputs); a kernel
    /// may also refuse the operator while planning or preparing it.
    ///
    /// A `STABLEHLO_COMPOSITE` operator has a report only when loading cannot inline it, and its
    /// decomposition then has none. The reasons are [`Detail::UnsupportedStructure`] (nested
    /// deeper than 4 composites, more than 16 inputs or 8 outputs, beyond the inlining budget,
    /// an omitted input, or an input or output of the decomposition that is listed twice,
    /// constant, variable, or described otherwise than the tensor of the operator) and
    /// [`Detail::MalformedModel`] with offset 0 (a decomposition that calls itself directly or
    /// through other decompositions, or another number of inputs or outputs than the operator).
    /// The reader refuses the whole model, before any report, for a composite operator without
    /// composite options, an omitted operator output, or `-1` in the inputs or outputs of a
    /// subgraph. The conditions are listed in `documentation/reference/supported-operators.md`.
    pub fn kernel(&self) -> Result<SelectedKernel> {
        self.kernel
    }

    fn tensor(&self, raw: Option<i32>, i: usize) -> Result<Option<TensorDesc<'a>>> {
        let raw = raw.ok_or_else(|| {
            Error::invalid_argument(Detail::IndexOutOfRange {
                index: u32::try_from(i).unwrap_or(u32::MAX),
            })
        })?;
        self.scope.tensor(raw)
    }
}

/// Whether a model runs, and what it needs: the answer to "will `Graph::load` accept this model?"
/// with every operator that stands in the way, where loading stops at the first.
///
/// Checking walks the operators of the model and hands an [`OperatorReport`] for each to a
/// closure: its code, version and tensors, and the kernel selected for it or the reason none is.
/// The kernels are selected, planned and prepared exactly as loading does, with the same
/// [`Registry`] and [`Target`], so the verdict depends on the backends and Cargo features of the
/// program that checks: check with those of your firmware.
///
/// ```
/// # #[repr(C, align(16))]
/// # struct Aligned<T: ?Sized>(T);
/// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
/// #     env!("CARGO_MANIFEST_DIR"),
/// #     "/doc/classifier.tflite"
/// # )));
/// # fn main() -> Result<(), nanoglia::Error> {
/// use nanoglia::{Arena, BuiltinOp, Encoding, ModelReport, OpCode, Registry, Target};
///
/// // Working memory only, given back before returning.
/// let mut memory = [0u8; 1024];
/// let arena = Arena::new(&mut memory);
///
/// let report = ModelReport::check_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena, |op| {
///     assert_eq!(op.opcode(), OpCode::Builtin(BuiltinOp::FULLY_CONNECTED));
///     assert_eq!(op.kernel().unwrap().name, "cmsis-nn/fully_connected_s8");
/// })?;
/// assert!(report.runs());
/// let memory = report.memory?;
/// assert_eq!(memory.context_bytes, memory.activation_bytes + memory.scratch_bytes);
///
/// // Without any backend, the same model does not run: its only operator has no kernel.
/// let empty = Registry::new(&[]);
/// let mut blocking = 0;
/// let report = ModelReport::check_with(
///     &empty,
///     &[&MODEL.0],
///     Encoding::Autodetect,
///     Target::Auto,
///     &arena,
///     |op| blocking += usize::from(op.kernel().is_err()),
/// )?;
/// assert!(!report.runs());
/// assert_eq!((report.operators, report.unsupported, blocking), (1, 1, 1));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ModelReport {
    /// Number of operators of the model, as [`Graph::operator_count`](crate::Graph::operator_count)
    /// counts them, with one for each composite operator that cannot be inlined.
    pub operators: usize,
    /// Number of operators without a kernel: those whose [`OperatorReport::kernel`] is an error.
    pub unsupported: usize,
    /// What loading the model allocates, with the options of the check
    /// ([`Self::check_with_options`]; no pinned input otherwise), or the error
    /// [`Graph::load_with`](crate::Graph::load_with) returns: the one of the first operator no backend runs, or a reason that belongs to the
    /// model as a whole (a misaligned constant, a tensor consumed before it is produced,
    /// [`Target::Npu`] without any operator on an accelerator...).
    pub memory: Result<MemoryBreakdown>,
}

impl ModelReport {
    /// Whether the model loads: every operator has a kernel and the model can be planned. An
    /// allocator that gives [`MemoryBreakdown::graph_bytes`] then
    /// [`MemoryBreakdown::context_bytes`] bytes is all it still needs.
    pub fn runs(&self) -> bool {
        self.memory.is_ok()
    }

    /// Checks a model with the default [`Registry`] (the backends enabled by the crate features),
    /// calling `visit` once per operator, in execution order.
    ///
    /// `alloc` only lends working memory, freed before returning: one block of 20 bytes per
    /// tensor plus the largest prepared parameters of an operator. Nothing else is allocated.
    ///
    /// # Errors
    ///
    /// When the operators cannot be walked at all: the bytes are not a TFLite model
    /// ([`Detail::UnknownEncoding`], [`Detail::MalformedModel`], [`Detail::UnsupportedSchema`]),
    /// the model has several subgraphs and no single signature to select one
    /// ([`Detail::UnsupportedStructure`]; see [`LoadOptions::with_signature`]), or `alloc` cannot
    /// lend the working memory ([`Detail::OutOfMemory`]). `visit` may have been called for the first operators. A model
    /// that parses but does not run is not an error: see [`Self::memory`].
    pub fn check_in<'m, A: Allocator, F: FnMut(&OperatorReport<'m>)>(
        builders: &[&'m [u8]],
        encoding: Encoding,
        target: Target,
        alloc: A,
        visit: F,
    ) -> Result<Self> {
        Self::check_with(
            &Registry::default(),
            builders,
            encoding,
            target,
            alloc,
            visit,
        )
    }

    /// Checks a model, picking kernels from `registry`: see [`Self::check_in`].
    pub fn check_with<'m, A: Allocator, F: FnMut(&OperatorReport<'m>)>(
        registry: &Registry<'_>,
        builders: &[&'m [u8]],
        encoding: Encoding,
        target: Target,
        alloc: A,
        visit: F,
    ) -> Result<Self> {
        Self::check_with_options(
            registry,
            builders,
            encoding,
            target,
            LoadOptions::new(),
            alloc,
            visit,
        )
    }

    /// Checks a model loaded with `options` ([`Graph::load_with_options`](crate::Graph::load_with_options)),
    /// picking kernels from `registry`: the subgraph of the signature they name, and the memory
    /// with their pinned inputs. See [`Self::check_in`]; a signature that the model does not
    /// have is an error ([`crate::ErrorCode::NotFound`]).
    pub fn check_with_options<'m, A: Allocator, F: FnMut(&OperatorReport<'m>)>(
        registry: &Registry<'_>,
        builders: &[&'m [u8]],
        encoding: Encoding,
        target: Target,
        options: LoadOptions<'_>,
        alloc: A,
        mut visit: F,
    ) -> Result<Self> {
        let opened = graph::open(builders, encoding, options)?;

        // The largest prepared parameters, to prepare each kernel in turn in one buffer.
        let mut persistent = 0usize;
        inline::walk(&opened, registry, target, |step| {
            if let Visit::Operator {
                index,
                scope,
                op,
                fused,
                ..
            } = step
            {
                if let Ok(choice) = graph::choose(registry, target, scope, op, index, fused, None) {
                    persistent = persistent.max(choice.plan.persistent);
                }
            }
            Ok(())
        })?;
        // The sizes, computed as loading does; then what only preparing a kernel finds.
        let sizing = Sizing::compute(registry, target, &opened);

        // One block: the memory planner's working memory, then that buffer.
        let overflow = || Error::out_of_memory(usize::MAX);
        let mut layout = Layout::from_size_align(0, ALIGN).map_err(|_| overflow())?;
        // A model that loading refuses still gets the working memory of its entry subgraph.
        let tensors = sizing
            .as_ref()
            .map_or(opened.subgraph.tensor_count(), |sizing| {
                sizing.counts.tensors
            });
        let working = WorkingSections::new(&mut layout, tensors)?;
        let persist_start = align_up(layout.size()).ok_or_else(overflow)?;
        let size = persist_start.checked_add(persistent).ok_or_else(overflow)?;
        let mut block = Block::new_zeroed(size, alloc)?;
        let (planning, persist) = block
            .as_mut_slice()
            .split_at_mut_checked(persist_start)
            .ok_or_else(overflow)?;

        let mut unsupported = 0usize;
        let mut first_error = None;
        let counts = inline::walk(&opened, registry, target, |step| {
            let (index, scope, op, kernel, kind) = match step {
                Visit::Instance { .. } => return Ok(()),
                Visit::Refused {
                    index,
                    scope,
                    op,
                    error,
                } => (index, scope, op, Err(error), None),
                Visit::Operator {
                    index,
                    scope,
                    op,
                    fused,
                    ..
                } => {
                    let persist = Some(&mut *persist);
                    let kernel = graph::choose(registry, target, scope, op, index, fused, persist)
                        .map(|choice| SelectedKernel {
                            name: choice.kernel.name(),
                            backend: choice.backend,
                            kind: choice.kind,
                            plan: choice.plan,
                        });
                    (index, scope, op, kernel, fused)
                }
            };
            let subgraph = scope.subgraph()?;
            let header = subgraph.operator_header(op)?;
            // A fused operator keeps the options of its composite: the name says what it computes.
            let fused = match kind {
                Some(_) => match subgraph.operator(op)?.options {
                    OpOptions::Composite(options) => Some(options),
                    _ => None,
                },
                None => None,
            };
            if let Err(error) = kernel {
                unsupported += 1;
                first_error.get_or_insert(error);
            }
            visit(&OperatorReport {
                scope: *scope,
                index,
                subgraph: scope.subgraph_index()?,
                header,
                fused,
                kernel,
            });
            Ok(())
        })?;

        let memory = sizing
            .and_then(|sizing| {
                graph::measure(
                    registry, target, &sizing, &opened, options, &working, planning,
                )
            })
            .and_then(|memory| first_error.map_or(Ok(memory), Err));
        Ok(Self {
            operators: counts.operators,
            unsupported,
            memory,
        })
    }

    /// Checks a model with the default [`Registry`], taking the working memory from the global
    /// allocator: see [`Self::check_in`].
    #[cfg(feature = "alloc")]
    pub fn check<'m, F: FnMut(&OperatorReport<'m>)>(
        builders: &[&'m [u8]],
        encoding: Encoding,
        target: Target,
        visit: F,
    ) -> Result<Self> {
        Self::check_in(
            builders,
            encoding,
            target,
            nanoglia_core::allocator_api2::alloc::Global,
            visit,
        )
    }
}
