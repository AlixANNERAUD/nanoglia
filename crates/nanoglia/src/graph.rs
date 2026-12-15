use crate::inline::{self, Counts, Scope, Visit};
use crate::planner::{self, Interval};
use crate::{Encoding, ExecutionContext, Registry, Target, TensorRef};
use core::alloc::Layout;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use nanoglia_core::backend::{BackendKind, InPlace, Kernel, KernelPlan};
use nanoglia_core::le::LeSlice;
use nanoglia_core::{
    ALIGN, Allocator, Block, DataType, Detail, Dims, Error, ErrorCode, FusedComposite,
    MAX_OP_INPUTS, MAX_OP_OUTPUTS, OpCode, OpDesc, OpOptions, Quantization, Result, TensorDesc,
    align_up,
};
use nanoglia_tflite::{Model, Signature, SubGraph};

/// Where a tensor lives at execution time.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Location {
    /// Not used by any operator.
    Unused,
    /// Constant data, at this offset in the model bytes.
    Const { offset: u32, len: u32 },
    /// Activation, at this offset in the context arena.
    Arena { offset: u32, len: u32 },
}

/// A prepared operator.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OpEntry<'k> {
    /// The selected kernel, borrowed from a backend of the registry.
    pub kernel: &'k dyn Kernel,
    pub persist_offset: u32,
    pub persist_len: u32,
    /// Index of the first input in the I/O table; outputs follow the inputs.
    pub io_start: u32,
    pub inputs: u8,
    pub outputs: u8,
    /// Position of the input of the granted in-place pair, [`NO_SLOT`] if the operator has none.
    pub in_place_input: u8,
    /// Position of the output of the granted in-place pair, [`NO_SLOT`] if the operator has none.
    pub in_place_output: u8,
}

/// Value of [`OpEntry::in_place_input`] and [`OpEntry::in_place_output`] for an operator without
/// a granted in-place pair.
pub(crate) const NO_SLOT: u8 = u8::MAX;

// The input and output counts, and the positions of the in-place pair, fit in a `u8` with
// `NO_SLOT` free.
const _: () = assert!(MAX_OP_INPUTS < NO_SLOT as usize);
const _: () = assert!(MAX_OP_OUTPUTS < NO_SLOT as usize);
// The in-place slots take the place of the wider counts: an entry does not grow.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(core::mem::size_of::<OpEntry<'static>>() == 32);

impl OpEntry<'_> {
    /// The input and output of the operator that share memory, if the graph granted the pair.
    pub(crate) fn in_place(&self) -> Option<InPlace> {
        (self.in_place_input != NO_SLOT).then_some(InPlace {
            input: self.in_place_input as usize,
            output: self.in_place_output as usize,
        })
    }
}

/// An instance of a subgraph in the inlined graph: the entry subgraph (instance 0), or the
/// decomposition subgraph of a composite operator. Its tensors have the ids from `base` to
/// `base` plus the number of tensors of the subgraph.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Instance {
    /// Index of the subgraph in the model.
    pub subgraph: u32,
    /// Id of tensor 0 of the subgraph.
    pub base: u32,
}

/// A run of consecutive operators of one instance in the inlined graph: operator `start` of the
/// graph is operator `op` of subgraph `subgraph`, operator `start + 1` is operator `op + 1`, up
/// to the start of the next segment.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Segment {
    pub start: u32,
    pub op: u32,
    pub subgraph: u32,
}

/// A typed array inside the graph block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Section<T> {
    offset: usize,
    len: usize,
    _type: PhantomData<T>,
}

/// Appends to `layout` an array of `len` elements of `elem_size` bytes, aligned to `elem_align`
/// bytes, and returns its offset. One function for every element type: a generic one is compiled
/// once for each section of the graph block.
fn extend_array(
    layout: &mut Layout,
    elem_size: usize,
    elem_align: usize,
    len: usize,
) -> Result<usize> {
    let bytes = elem_size
        .checked_mul(len)
        .ok_or_else(|| Error::out_of_memory(usize::MAX))?;
    let array =
        Layout::from_size_align(bytes, elem_align).map_err(|_| Error::out_of_memory(usize::MAX))?;
    let (extended, offset) = layout
        .extend(array)
        .map_err(|_| Error::out_of_memory(usize::MAX))?;
    *layout = extended;
    Ok(offset)
}

impl<T> Section<T> {
    fn new(layout: &mut Layout, len: usize) -> Result<Self> {
        let offset = extend_array(layout, size_of::<T>(), align_of::<T>(), len)?;
        Ok(Self {
            offset,
            len,
            _type: PhantomData,
        })
    }

    fn get<'b>(&self, block: &'b [u8]) -> &'b [T] {
        debug_assert!(self.offset + self.len * size_of::<T>() <= block.len());
        // SAFETY: the section lies within the block (laid out by `Layout::extend`), is aligned
        // for `T` (the block is `ALIGN`-aligned and `T`'s alignment is at most `ALIGN`), and was
        // fully initialised during `Graph::load` before any shared access.
        unsafe {
            core::slice::from_raw_parts(block.as_ptr().add(self.offset).cast::<T>(), self.len)
        }
    }

    fn uninit<'b>(&self, block: &'b mut [u8]) -> &'b mut [MaybeUninit<T>] {
        debug_assert!(self.offset + self.len * size_of::<T>() <= block.len());
        // SAFETY: in bounds and aligned as above; `MaybeUninit` needs no initialisation.
        unsafe {
            core::slice::from_raw_parts_mut(
                block.as_mut_ptr().add(self.offset).cast::<MaybeUninit<T>>(),
                self.len,
            )
        }
    }
}

/// A loaded model, ready to create execution contexts.
///
/// The graph borrows the model bytes and the backends of its [`Registry`] (`'m`): weights are
/// never copied, and each operator keeps a reference to the kernel its backend selected. It owns
/// one block of memory from `A` holding the operator table, the prepared parameters and the
/// memory plan. A graph is immutable: create one [`ExecutionContext`] per concurrent inference.
/// It is `Send` and `Sync` when `A` is (kernels and backends are `Sync`).
///
/// # Example
///
/// Load a model from bytes the firmware already holds (here a small int8 classifier: input
/// `[3, 12]`, output `[3, 6]`), with all memory taken from a buffer on the stack:
///
/// ```
/// # #[repr(C, align(16))]
/// # struct Aligned<T: ?Sized>(T);
/// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
/// #     env!("CARGO_MANIFEST_DIR"),
/// #     "/doc/classifier.tflite"
/// # )));
/// # fn main() -> Result<(), nanoglia::Error> {
/// use nanoglia::{Arena, Encoding, Graph, Target};
///
/// let mut memory = [0u8; 4 * 1024];
/// let arena = Arena::new(&mut memory);
///
/// let graph = Graph::load_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena)?;
/// let mut ctx = graph.init_execution_context_in(&arena)?;
///
/// ctx.input_mut(0)?.as_mut_slice::<i8>()?.fill(10);
/// ctx.compute()?;
/// let scores = ctx.output(0)?;
/// assert_eq!(scores.dims().as_slice(), &[3, 6]);
/// assert_eq!(scores.as_slice::<i8>()?.len(), 18);
/// # Ok(())
/// # }
/// ```
pub struct Graph<'m, A: Allocator> {
    model: &'m [u8],
    source: Model<'m>,
    /// Index of the entry subgraph in the model.
    entry: usize,
    /// The entry subgraph: its tensors keep their indices in the inlined graph.
    subgraph: SubGraph<'m>,
    /// The signature that named the subgraph, if loading selected one: it gives the names of
    /// the inputs and outputs.
    signature: Option<Signature<'m>>,
    block: Block<A>,
    ops: Section<OpEntry<'m>>,
    locations: Section<Location>,
    io: Section<i32>,
    instances: Section<Instance>,
    segments: Section<Segment>,
    states: Section<StateEntry>,
    arena_size: usize,
    scratch_offset: usize,
    scratch_size: usize,
}

impl<A: Allocator> core::fmt::Debug for Graph<'_, A> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Graph")
            .field("operators", &self.ops.len)
            .field("tensors", &self.locations.len)
            .field("graph_bytes", &self.block.len())
            .field("context_bytes", &self.arena_size)
            .finish()
    }
}

const NO_TENSOR: TensorDesc<'static> = TensorDesc {
    index: u32::MAX,
    dtype: DataType::I8,
    dims: Dims::scalar(),
    quant: Quantization::NONE,
    data: None,
    name: "",
};

pub(crate) fn malformed() -> Error {
    Error::new(
        ErrorCode::InvalidEncoding,
        Detail::MalformedModel { offset: 0 },
    )
}

pub(crate) fn tensor_index(raw: i32, count: usize) -> Result<Option<usize>> {
    match raw {
        -1 => Ok(None),
        i if i >= 0 && (i as usize) < count => Ok(Some(i as usize)),
        _ => Err(malformed()),
    }
}

impl<'m, A: Allocator> Graph<'m, A> {
    /// Loads a model with the default [`Registry`] (the backends enabled by the crate features),
    /// taking all its memory from `alloc`.
    ///
    /// `builders` holds the model bytes (a single buffer for TFLite), which the graph borrows.
    /// They must stay valid and unchanged as long as the graph lives; constant buffers must be
    /// aligned for their type, which holds when the model starts on a 16-byte boundary.
    ///
    /// The model is verified first: a malformed model returns an error, never panics.
    ///
    /// ```
    /// # #[repr(C, align(16))]
    /// # struct Aligned<T: ?Sized>(T);
    /// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
    /// #     env!("CARGO_MANIFEST_DIR"),
    /// #     "/doc/classifier.tflite"
    /// # )));
    /// # fn main() -> Result<(), nanoglia::Error> {
    /// use nanoglia::{Arena, Encoding, ErrorCode, Graph, Target};
    ///
    /// let mut memory = [0u8; 4 * 1024];
    /// let arena = Arena::new(&mut memory);
    /// let graph = Graph::load_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena)?;
    /// assert_eq!(graph.operator_count(), 1);
    ///
    /// // Not a TFLite model: an error, not a panic.
    /// let error = Graph::load_in(&[b"not a model"], Encoding::Autodetect, Target::Auto, &arena)
    ///     .unwrap_err();
    /// assert_eq!(error.code, ErrorCode::InvalidEncoding);
    /// # Ok(())
    /// # }
    /// ```
    pub fn load_in(
        builders: &[&'m [u8]],
        encoding: Encoding,
        target: Target,
        alloc: A,
    ) -> Result<Self> {
        Self::load_with(&Registry::default(), builders, encoding, target, alloc)
    }

    /// Loads a model, picking kernels from `registry`: for each operator, the first backend of the
    /// registry that supports it. Use it to add your own backends or kernels, or to restrict
    /// the backends a firmware links.
    ///
    /// The graph borrows the backends for as long as it lives (the same lifetime `'m` as the
    /// model bytes; the default registry is `'static`), so a backend may own state its kernels
    /// use, such as a driver handle. See the guide *Write a backend* in the documentation.
    ///
    /// ```
    /// # #[repr(C, align(16))]
    /// # struct Aligned<T: ?Sized>(T);
    /// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
    /// #     env!("CARGO_MANIFEST_DIR"),
    /// #     "/doc/classifier.tflite"
    /// # )));
    /// # fn main() -> Result<(), nanoglia::Error> {
    /// use nanoglia::{Arena, Detail, Encoding, ErrorCode, Graph, Registry, Target};
    ///
    /// let mut memory = [0u8; 4 * 1024];
    /// let arena = Arena::new(&mut memory);
    ///
    /// // A registry without any backend: the model's FULLY_CONNECTED has no kernel.
    /// let empty = Registry::new(&[]);
    /// let error = Graph::load_with(&empty, &[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena)
    ///     .unwrap_err();
    /// assert_eq!(error.code, ErrorCode::UnsupportedOperation);
    /// assert!(matches!(error.detail, Detail::UnsupportedOp { op_index: 0, .. }));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// A graph cannot outlive the backends it borrows:
    ///
    /// ```compile_fail,E0597
    /// # #[repr(C, align(16))]
    /// # struct Aligned<T: ?Sized>(T);
    /// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
    /// #     env!("CARGO_MANIFEST_DIR"),
    /// #     "/doc/classifier.tflite"
    /// # )));
    /// use nanoglia::core::OpDesc;
    /// use nanoglia::core::allocator_api2::alloc::Global;
    /// use nanoglia::core::backend::{Backend, Kernel};
    /// use nanoglia::{Encoding, Graph, Registry, Target};
    ///
    /// struct Local;
    /// impl Backend for Local {
    ///     fn name(&self) -> &'static str {
    ///         "local"
    ///     }
    ///     fn select<'s>(&'s self, op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel> {
    ///         Registry::default().backends().iter().find_map(|b| b.select(op))
    ///     }
    /// }
    ///
    /// let graph = {
    ///     let local = Local;
    ///     let backends: [&dyn Backend; 1] = [&local];
    ///     let registry = Registry::new(&backends);
    ///     Graph::load_with(&registry, &[&MODEL.0], Encoding::Autodetect, Target::Auto, Global)
    /// }; // error: `local` dropped while the graph still borrows it
    /// # drop(graph);
    /// ```
    pub fn load_with(
        registry: &Registry<'m>,
        builders: &[&'m [u8]],
        encoding: Encoding,
        target: Target,
        alloc: A,
    ) -> Result<Self> {
        Self::load_with_options(
            registry,
            builders,
            encoding,
            target,
            LoadOptions::new(),
            alloc,
        )
    }

    /// Loads a model as [`Self::load_with`] does, with `options`: for example inputs whose
    /// contents stay in the execution context between two inferences
    /// ([`LoadOptions::with_pinned_inputs`]).
    ///
    /// Size the memory with the same options
    /// ([`MemoryRequirements::compute_with_options`]): pinned inputs can make each context
    /// larger.
    ///
    /// ```
    /// # #[repr(C, align(16))]
    /// # struct Aligned<T: ?Sized>(T);
    /// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
    /// #     env!("CARGO_MANIFEST_DIR"),
    /// #     "/doc/classifier.tflite"
    /// # )));
    /// # fn main() -> Result<(), nanoglia::Error> {
    /// use nanoglia::{Arena, Detail, Encoding, Graph, LoadOptions, Registry, Target};
    ///
    /// let mut memory = [0u8; 4 * 1024];
    /// let arena = Arena::new(&mut memory);
    /// let options = LoadOptions::new().with_pinned_inputs(&[0]);
    /// let graph = Graph::load_with_options(
    ///     &Registry::default(),
    ///     &[&MODEL.0],
    ///     Encoding::Autodetect,
    ///     Target::Auto,
    ///     options,
    ///     &arena,
    /// )?;
    /// let mut ctx = graph.init_execution_context_in(&arena)?;
    ///
    /// // Written once: the input keeps its contents from one inference to the next.
    /// ctx.input_mut(0)?.as_mut_slice::<i8>()?.fill(10);
    /// ctx.compute()?;
    /// let first = ctx.output(0)?.as_slice::<i8>()?.to_vec();
    /// ctx.compute()?;
    /// assert_eq!(ctx.output(0)?.as_slice::<i8>()?, &first[..]);
    ///
    /// // The model has one input: index 1 does not exist.
    /// let error = Graph::load_with_options(
    ///     &Registry::default(),
    ///     &[&MODEL.0],
    ///     Encoding::Autodetect,
    ///     Target::Auto,
    ///     LoadOptions::new().with_pinned_inputs(&[1]),
    ///     &arena,
    /// )
    /// .unwrap_err();
    /// assert_eq!(error.detail, Detail::IndexOutOfRange { index: 1 });
    /// # Ok(())
    /// # }
    /// ```
    pub fn load_with_options(
        registry: &Registry<'m>,
        builders: &[&'m [u8]],
        encoding: Encoding,
        target: Target,
        options: LoadOptions<'_>,
        alloc: A,
    ) -> Result<Self> {
        let opened = open(builders, encoding, options)?;
        let Opened {
            bytes,
            model,
            entry,
            subgraph,
            signature,
            ..
        } = opened;
        let sizing = Sizing::compute(registry, target, &opened)?;
        let sections = &sizing.sections;
        let mut block = Block::new_zeroed(sizing.block_size, alloc)?;
        let memory = block.as_mut_slice();

        // Memory plan, in the working sections of the block.
        let (intervals, order) = sections.working_memory(memory);
        let activations =
            plan_activations(&opened, registry, target, options, intervals, order)?.activations;

        // The states, in the order of the options, with the mode the plan gave each.
        for (p, pair) in options.states.iter().enumerate() {
            let (intervals, _) = sections.working_memory(memory);
            let in_place = state_in_place(&opened.subgraph, pair, intervals)?;
            let (input, output) = (pair.input as u32, pair.output as u32);
            let slot = sections.states.uninit(memory).get_mut(p);
            let slot = slot.ok_or_else(|| Error::new(ErrorCode::Unknown, Detail::None))?;
            slot.write(StateEntry {
                input,
                output,
                in_place,
            });
        }

        // The instances and the location of every tensor.
        let mut instance = 0usize;
        inline::walk(&opened, registry, target, |visit| {
            let Visit::Instance { subgraph, base } = visit else {
                return Ok(());
            };
            // A graph without composite operator has no table of instances.
            let instances = sections.instances.uninit(memory);
            if !instances.is_empty() {
                instances
                    .get_mut(instance)
                    .ok_or_else(|| Error::new(ErrorCode::Unknown, Detail::None))?
                    .write(Instance {
                        subgraph: subgraph as u32,
                        base,
                    });
            }
            instance += 1;
            let subgraph = model.subgraph(subgraph)?;
            for t in 0..subgraph.tensor_count() {
                let id = base + t as u32;
                let desc = tensor_with_id(&subgraph, t, id)?;
                let location = if let Some(data) = desc.data {
                    let offset = data.as_ptr() as usize - bytes.as_ptr() as usize;
                    check_aligned(&desc)?;
                    Location::Const {
                        offset: offset as u32,
                        len: data.len() as u32,
                    }
                } else {
                    let (intervals, _) = sections.working_memory(memory);
                    let unknown = Error::new(ErrorCode::Unknown, Detail::None);
                    let iv = *intervals.get(id as usize).ok_or(unknown)?;
                    if iv.first == ALIASED {
                        // Merged with an input: the memory of its root, which has its size.
                        let root = intervals
                            .get(iv.last as usize)
                            .filter(|root| root.first != ALIASED)
                            .ok_or(unknown)?;
                        Location::Arena {
                            offset: root.offset,
                            len: root.size,
                        }
                    } else if iv.first == u32::MAX && iv.last != READ_EMPTY {
                        Location::Unused
                    } else if iv.first == u32::MAX {
                        // A tensor without elements that operators read and nothing produces.
                        // `Unused` would give the kernels a dangling empty slice, which typed
                        // kernels refuse as misaligned: give it the aligned start of the arena.
                        Location::Arena { offset: 0, len: 0 }
                    } else {
                        Location::Arena {
                            offset: iv.offset,
                            len: iv.size,
                        }
                    }
                };
                sections
                    .locations
                    .uninit(memory)
                    .get_mut(id as usize)
                    .ok_or_else(|| Error::new(ErrorCode::Unknown, Detail::None))?
                    .write(location);
            }
            Ok(())
        })?;

        // The working memory is not needed any more: the parameters take its bytes, and
        // `Kernel::prepare` expects them zeroed.
        // The block holds these bytes. If it did not, it would not hold the parameters either, and
        // the check of each parameter region below would refuse the load.
        let dirty = sizing.working_size.min(sizing.persist_total);
        let shared = sizing.persist_start.checked_add(dirty);
        let shared = shared.and_then(|end| memory.get_mut(sizing.persist_start..end));
        shared.unwrap_or_default().fill(0);

        // Kernels: prepare their parameters and fill the operator, I/O and segment tables.
        let mut persist_offset = sizing.persist_start;
        let mut io_next = 0usize;
        let mut segment = 0usize;
        walk_planned_ops(&opened, registry, target, |planned| {
            let plan = planned.plan;
            if plan.scratch > sizing.scratch_size {
                // The backend selected or planned differently in the first pass.
                return Err(Error::new(ErrorCode::Unknown, Detail::None));
            }
            let persist_len = plan.persistent;
            // The parameters stay in the bytes that the first pass sized. They are zero: the
            // block was allocated zeroed, and the bytes the working memory used were zeroed
            // above. The block can be longer, when the working memory was the larger of the two.
            let persist_end = sizing.persist_start.checked_add(sizing.persist_total);
            let region = persist_offset
                .checked_add(persist_len)
                .filter(|&end| persist_end.is_some_and(|limit| end <= limit))
                .and_then(|end| memory.get_mut(persist_offset..end))
                .ok_or_else(|| Error::new(ErrorCode::Unknown, Detail::None))?;
            planned.selected.kernel.prepare(planned.desc, region)?;

            let desc = planned.desc;
            // Every location was written by the walk above.
            let in_place = grant_in_place(plan, desc, sections.locations.get(memory))?;
            let io_slots = sections.io.uninit(memory);
            let io_start = io_next;
            for id in input_ids(desc).chain(output_ids(desc)) {
                io_slots
                    .get_mut(io_next)
                    .ok_or_else(|| Error::new(ErrorCode::Unknown, Detail::None))?
                    .write(id);
                io_next += 1;
            }
            sections.ops.uninit(memory)[planned.index].write(OpEntry {
                kernel: planned.selected.kernel,
                persist_offset: persist_offset as u32,
                persist_len: persist_len as u32,
                io_start: io_start as u32,
                inputs: desc.inputs.len() as u8,
                outputs: desc.outputs.len() as u8,
                in_place_input: in_place.map_or(NO_SLOT, |pair| pair.input as u8),
                in_place_output: in_place.map_or(NO_SLOT, |pair| pair.output as u8),
            });
            // A graph without composite operator has no table of segments.
            let segments = sections.segments.uninit(memory);
            if planned.segment && !segments.is_empty() {
                segments
                    .get_mut(segment)
                    .ok_or_else(|| Error::new(ErrorCode::Unknown, Detail::None))?
                    .write(Segment {
                        start: planned.index as u32,
                        op: planned.op as u32,
                        subgraph: planned.subgraph as u32,
                    });
                segment += 1;
            }
            persist_offset = align_up(persist_len)
                .and_then(|len| persist_offset.checked_add(len))
                .ok_or_else(|| Error::out_of_memory(usize::MAX))?;
            Ok(())
        })?;

        let scratch_offset =
            align_up(activations).ok_or_else(|| Error::out_of_memory(usize::MAX))?;
        let scratch_size =
            align_up(sizing.scratch_size).ok_or_else(|| Error::out_of_memory(usize::MAX))?;
        let arena_size = scratch_offset
            .checked_add(scratch_size)
            .ok_or_else(|| Error::out_of_memory(usize::MAX))?;

        Ok(Self {
            model: bytes,
            source: model,
            entry,
            subgraph,
            signature,
            block,
            ops: sizing.sections.ops,
            locations: sizing.sections.locations,
            io: sizing.sections.io,
            instances: sizing.sections.instances,
            segments: sizing.sections.segments,
            states: sizing.sections.states,
            arena_size,
            scratch_offset,
            scratch_size,
        })
    }

    /// The memory this graph uses: its own block and the arena of each execution context.
    pub fn memory_requirements(&self) -> MemoryRequirements {
        MemoryRequirements {
            graph_bytes: self.block.len(),
            context_bytes: self.arena_size,
        }
    }

    /// Creates an execution context, taking its arena (activations and scratch memory) from
    /// `alloc`.
    pub fn init_execution_context_in<B: Allocator>(
        &self,
        alloc: B,
    ) -> Result<ExecutionContext<'_, 'm, A, B>> {
        ExecutionContext::new(self, alloc)
    }

    /// Number of inputs.
    pub fn input_count(&self) -> usize {
        self.subgraph.inputs().len()
    }

    /// Number of outputs.
    pub fn output_count(&self) -> usize {
        self.subgraph.outputs().len()
    }

    /// Description of input `index`, in the order of the inputs of the subgraph.
    ///
    /// When the graph was loaded from a signature ([`Self::signature_key`]), its name is the
    /// name that the signature gives the tensor. The name of the tensor stays when the
    /// signature does not name the tensor, or gives it an empty name. Operator descriptions
    /// ([`OpInfo`](crate::OpInfo), [`OperatorReport`](crate::OperatorReport)) always show the
    /// names of the tensors.
    pub fn input(&self, index: usize) -> Result<TensorDesc<'m>> {
        self.io_desc(Io::Input, index)
    }

    /// Description of output `index`, named as [`Self::input`].
    pub fn output(&self, index: usize) -> Result<TensorDesc<'m>> {
        self.io_desc(Io::Output, index)
    }

    /// The key of the signature the graph was loaded from, `None` if loading selected no
    /// signature (see [`LoadOptions::with_signature`]).
    pub fn signature_key(&self) -> Option<&'m str> {
        self.signature.map(|signature| signature.key())
    }

    /// Descriptions of the inputs, in order.
    ///
    /// Every tensor of the model was decoded when the graph loaded, from the same bytes, so
    /// [`Self::input`] cannot fail for an index below [`Self::input_count`]: the iterator yields
    /// exactly `input_count()` descriptions.
    ///
    /// ```
    /// # #[repr(C, align(16))]
    /// # struct Aligned<T: ?Sized>(T);
    /// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
    /// #     env!("CARGO_MANIFEST_DIR"),
    /// #     "/doc/classifier.tflite"
    /// # )));
    /// # fn main() -> Result<(), nanoglia::Error> {
    /// use nanoglia::{Arena, DataType, Encoding, Graph, Target};
    ///
    /// let mut memory = [0u8; 4 * 1024];
    /// let arena = Arena::new(&mut memory);
    /// let graph = Graph::load_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena)?;
    /// for input in graph.inputs() {
    ///     assert_eq!(input.dtype, DataType::I8);
    ///     assert_eq!(input.dims.as_slice(), &[3, 12]);
    /// }
    /// assert_eq!(graph.outputs().map(|output| output.name).collect::<Vec<_>>(), ["output"]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn inputs(&self) -> impl Iterator<Item = TensorDesc<'m>> + '_ {
        (0..self.input_count()).filter_map(|i| self.input(i).ok())
    }

    /// Descriptions of the outputs, in order; as [`Self::inputs`], it yields exactly
    /// [`Self::output_count`] descriptions.
    pub fn outputs(&self) -> impl Iterator<Item = TensorDesc<'m>> + '_ {
        (0..self.output_count()).filter_map(|i| self.output(i).ok())
    }

    /// Index of the first input named `name`, with the names of [`Self::input`].
    ///
    /// The names that the signature gives come first: an input that the signature does not
    /// name, but whose tensor has the same name as an input of the signature, is not found.
    pub fn input_index(&self, name: &str) -> Result<usize> {
        self.find(Io::Input, name)
    }

    /// Index of the first output named `name`, with the names of [`Self::output`].
    pub fn output_index(&self, name: &str) -> Result<usize> {
        self.find(Io::Output, name)
    }

    /// Bytes of the graph block (kernel table, prepared parameters, memory plan).
    pub fn graph_bytes(&self) -> usize {
        self.block.len()
    }

    /// Bytes each execution context allocates (activations and scratch memory).
    pub fn context_bytes(&self) -> usize {
        self.arena_size
    }

    /// Number of operators, in the graph where each `STABLEHLO_COMPOSITE` operator is replaced
    /// by the operators of its decomposition subgraph.
    pub fn operator_count(&self) -> usize {
        self.ops.len
    }

    /// Name of the kernel selected for operator `index`, for diagnostics.
    pub fn kernel_name(&self, index: usize) -> Option<&'static str> {
        self.ops().get(index).map(|op| op.kernel.name())
    }

    /// The states of the graph, in the order of the options: the input and output of each pair,
    /// the bytes of its buffer, and its mode (see [`LoadOptions::with_states`]).
    pub fn states(&self) -> impl Iterator<Item = StateInfo> + '_ {
        self.state_entries().iter().map(|state| StateInfo {
            input: state.input as usize,
            output: state.output as usize,
            bytes: arena_range(self.state_location(state)).map_or(0, |(_, len)| len),
            in_place: state.in_place,
        })
    }

    fn state_entries(&self) -> &[StateEntry] {
        self.states.get(self.block.as_slice())
    }

    /// The location of the state buffer: that of the input of the pair.
    fn state_location(&self, state: &StateEntry) -> Location {
        match self.subgraph.inputs().get(state.input as usize) {
            Some(raw) => self.location(raw),
            None => Location::Unused,
        }
    }

    /// The copies that end a successful inference: for each state in copy mode, the offset of
    /// its output, the offset of its buffer and their length in bytes.
    pub(crate) fn state_copies(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.state_entries()
            .iter()
            .filter(|state| !state.in_place)
            .filter_map(|state| {
                let output = self.subgraph.outputs().get(state.output as usize)?;
                let (output, len) = arena_range(self.location(output))?;
                let (buffer, buffer_len) = arena_range(self.state_location(state))?;
                (len == buffer_len).then_some((output, buffer, len))
            })
    }

    fn io_list(&self, io: Io) -> LeSlice<'m, i32> {
        match io {
            Io::Input => self.subgraph.inputs(),
            Io::Output => self.subgraph.outputs(),
        }
    }

    fn io_desc(&self, io: Io, index: usize) -> Result<TensorDesc<'m>> {
        let raw = self.io_list(io).get(index).ok_or_else(|| {
            Error::invalid_argument(Detail::IndexOutOfRange {
                index: index as u32,
            })
        })?;
        let t = tensor_index(raw, self.locations.len)?.ok_or_else(malformed)?;
        let mut desc = self.subgraph.tensor(t)?;
        if let Some(name) = self.signature_name(io, t)? {
            desc.name = name;
        }
        Ok(desc)
    }

    /// The name the signature of the graph gives tensor `t` among its inputs or outputs: the
    /// first name for this tensor, `None` if the signature gives none or an empty one.
    fn signature_name(&self, io: Io, t: usize) -> Result<Option<&'m str>> {
        let Some(signature) = &self.signature else {
            return Ok(None);
        };
        let count = match io {
            Io::Input => signature.input_count(),
            Io::Output => signature.output_count(),
        };
        for i in 0..count {
            let map = match io {
                Io::Input => signature.input(i)?,
                Io::Output => signature.output(i)?,
            };
            if map.tensor == t {
                return Ok((!map.name.is_empty()).then_some(map.name));
            }
        }
        Ok(None)
    }

    /// The first input or output named `name`: among the names of the signature first, then
    /// among the names of the tensors that the signature does not name. A tensor name that is
    /// also a name of the signature thus never hides the input of the signature.
    fn find(&self, io: Io, name: &str) -> Result<usize> {
        let list = self.io_list(io);
        for from_signature in [true, false] {
            for (i, raw) in list.iter().enumerate() {
                let t = tensor_index(raw, self.locations.len)?.ok_or_else(malformed)?;
                let found = match self.signature_name(io, t)? {
                    Some(given) => from_signature && given == name,
                    None => !from_signature && self.subgraph.tensor(t)?.name == name,
                };
                if found {
                    return Ok(i);
                }
            }
        }
        Err(Error::new(ErrorCode::NotFound, Detail::TensorNotFound))
    }

    pub(crate) fn ops(&self) -> &[OpEntry<'m>] {
        self.ops.get(self.block.as_slice())
    }

    pub(crate) fn io_table(&self) -> &[i32] {
        self.io.get(self.block.as_slice())
    }

    pub(crate) fn location(&self, raw: i32) -> Location {
        match tensor_index(raw, self.locations.len) {
            Ok(Some(t)) => self.locations.get(self.block.as_slice())[t],
            _ => Location::Unused,
        }
    }

    pub(crate) fn persist(&self, op: &OpEntry<'_>) -> &[u8] {
        let start = op.persist_offset as usize;
        &self.block.as_slice()[start..start + op.persist_len as usize]
    }

    pub(crate) fn model(&self) -> &'m [u8] {
        self.model
    }

    pub(crate) fn tensors(&self) -> GraphTensors<'_> {
        let block = self.block.as_slice();
        GraphTensors {
            source: &self.source,
            entry: self.entry as u32,
            instances: self.instances.get(block),
            segments: self.segments.get(block),
            locations: self.locations.get(block),
            model: self.model,
        }
    }

    pub(crate) fn scratch(&self) -> (usize, usize) {
        (self.scratch_offset, self.scratch_size)
    }

    pub(crate) fn input_tensor(&self, index: usize) -> Result<(TensorDesc<'m>, Location)> {
        let raw = self.subgraph.inputs().get(index).ok_or_else(|| {
            Error::invalid_argument(Detail::IndexOutOfRange {
                index: index as u32,
            })
        })?;
        Ok((self.io_desc(Io::Input, index)?, self.location(raw)))
    }

    /// The description of output `index`, and its location: for the output of a state, the
    /// state buffer.
    pub(crate) fn output_tensor(&self, index: usize) -> Result<(TensorDesc<'m>, Location)> {
        let raw = self.subgraph.outputs().get(index).ok_or_else(|| {
            Error::invalid_argument(Detail::IndexOutOfRange {
                index: index as u32,
            })
        })?;
        let state = self
            .state_entries()
            .iter()
            .find(|s| s.output as usize == index);
        let location = match state {
            Some(state) => self.state_location(state),
            None => self.location(raw),
        };
        Ok((self.io_desc(Io::Output, index)?, location))
    }
}

#[cfg(feature = "alloc")]
impl<'m> Graph<'m, nanoglia_core::allocator_api2::alloc::Global> {
    /// Loads a model with the default [`Registry`], taking its memory from the global allocator.
    pub fn load(builders: &[&'m [u8]], encoding: Encoding, target: Target) -> Result<Self> {
        Self::load_in(
            builders,
            encoding,
            target,
            nanoglia_core::allocator_api2::alloc::Global,
        )
    }

    /// Creates an execution context whose arena comes from the global allocator.
    pub fn init_execution_context(
        &self,
    ) -> Result<
        ExecutionContext<
            '_,
            'm,
            nanoglia_core::allocator_api2::alloc::Global,
            nanoglia_core::allocator_api2::alloc::Global,
        >,
    > {
        self.init_execution_context_in(nanoglia_core::allocator_api2::alloc::Global)
    }
}

/// The offset and length of an activation.
fn arena_range(location: Location) -> Option<(usize, usize)> {
    match location {
        Location::Arena { offset, len } => Some((offset as usize, len as usize)),
        _ => None,
    }
}

/// The inputs or the outputs of a graph.
#[derive(Clone, Copy)]
enum Io {
    Input,
    Output,
}

/// The operators and tensors of a graph, without its allocator type: what an
/// [`OpInfo`](crate::OpInfo) reads.
#[derive(Clone, Copy)]
pub(crate) struct GraphTensors<'a> {
    source: &'a Model<'a>,
    /// Index of the entry subgraph: the only instance and segment of a graph whose tables are
    /// empty.
    entry: u32,
    instances: &'a [Instance],
    segments: &'a [Segment],
    locations: &'a [Location],
    model: &'a [u8],
}

impl<'a> GraphTensors<'a> {
    /// The code of operator `index` of the inlined graph.
    pub(crate) fn opcode(&self, index: usize) -> Result<OpCode<'a>> {
        let found = self
            .segments
            .partition_point(|segment| segment.start as usize <= index);
        let segment = match found.checked_sub(1) {
            Some(found) => *self.segments.get(found).ok_or_else(malformed)?,
            None => Segment {
                start: 0,
                op: 0,
                subgraph: self.entry,
            },
        };
        let op = segment.op as usize + (index - segment.start as usize);
        Ok(self
            .source
            .subgraph(segment.subgraph as usize)?
            .operator_header(op)?
            .code)
    }

    /// A view of tensor `raw` (a tensor id of the inlined graph, `-1` for an omitted optional
    /// input), its activations read from `arena`.
    pub(crate) fn view(&self, raw: i32, arena: &'a [u8]) -> Result<TensorRef<'a>> {
        let t = tensor_index(raw, self.locations.len())?
            .ok_or_else(|| Error::new(ErrorCode::NotFound, Detail::TensorNotFound))?;
        let found = self
            .instances
            .partition_point(|instance| instance.base as usize <= t);
        let instance = match found.checked_sub(1) {
            Some(found) => *self.instances.get(found).ok_or_else(malformed)?,
            None => Instance {
                subgraph: self.entry,
                base: 0,
            },
        };
        let subgraph = self.source.subgraph(instance.subgraph as usize)?;
        let desc = tensor_with_id(&subgraph, t - instance.base as usize, t as u32)?;
        let range =
            |offset: u32, len: u32| offset as usize..(offset as usize).saturating_add(len as usize);
        let data = match self.locations.get(t).copied().unwrap_or(Location::Unused) {
            Location::Unused => Some(&[][..]),
            Location::Const { offset, len } => self.model.get(range(offset, len)),
            Location::Arena { offset, len } => arena.get(range(offset, len)),
        };
        Ok(TensorRef::new(desc, data.ok_or_else(malformed)?))
    }
}

/// Options of [`Graph::load_with_options`], and of
/// [`MemoryRequirements::compute_with_options`] to size the same graph.
///
/// The default ([`Self::new`]) is what [`Graph::load_in`] and [`Graph::load_with`] use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LoadOptions<'o> {
    /// Indices of the graph inputs (in the order of [`Graph::input`]) to pin: see
    /// [`Self::with_pinned_inputs`]. Empty by default.
    pub pinned_inputs: &'o [usize],
    /// The key of the signature to load: see [`Self::with_signature`]. `None` by default.
    pub signature: Option<&'o str>,
    /// `true` if the memory planner merges no in-place pair: see [`Self::without_in_place`].
    /// `false` by default.
    pub forbid_in_place: bool,
    /// `true` if every composite operator is inlined, none fused: see [`Self::without_fusion`].
    /// `false` by default.
    pub forbid_fusion: bool,
    /// The pairs of a graph input and a graph output that hold one state: see
    /// [`Self::with_states`]. Empty by default.
    pub states: &'o [StatePair],
}

/// A graph input and a graph output that hold one state ([`LoadOptions::with_states`]): the
/// output of an inference is the input of the next one.
///
/// The layout is that of a C structure of two `usize` fields, in this order: the C API reads an
/// array of these pairs from the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct StatePair {
    /// Index of the input, in the order of [`Graph::input`].
    pub input: usize,
    /// Index of the output, in the order of [`Graph::output`].
    pub output: usize,
}

/// A state of a loaded graph, as [`Graph::states`] reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct StateInfo {
    /// Index of the input of the pair.
    pub input: usize,
    /// Index of the output of the pair.
    pub output: usize,
    /// Bytes of the state buffer.
    pub bytes: usize,
    /// `true` if the operators update the state buffer in place, `false` if a successful
    /// inference copies the output into it.
    pub in_place: bool,
}

/// A state, in the graph block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StateEntry {
    /// Index of the graph input.
    input: u32,
    /// Index of the graph output.
    output: u32,
    /// `true` if the chain of operators from the input to the output runs in place.
    in_place: bool,
}

impl<'o> LoadOptions<'o> {
    /// The default options: no pinned input, no signature named, in-place pairs merged.
    pub const fn new() -> Self {
        Self {
            pinned_inputs: &[],
            signature: None,
            forbid_in_place: false,
            forbid_fusion: false,
            states: &[],
        }
    }

    /// Holds each pair of `states` (a graph input and a graph output) in one buffer of the
    /// execution context that persists between inferences: the state.
    ///
    /// Use it for the key and value caches of a language model: each cache is a graph input
    /// and a graph output of the same type and shape, and an operator such as
    /// `DYNAMIC_UPDATE_SLICE` writes the row of the new token into it. With the pair as a state,
    /// the cache is held once, and the application does not copy it between two steps.
    ///
    /// In the execution context, the input of a pair
    /// ([`ExecutionContext::set_input`](crate::ExecutionContext::set_input),
    /// [`ExecutionContext::input_mut`](crate::ExecutionContext::input_mut)) and its output
    /// ([`ExecutionContext::output`](crate::ExecutionContext::output)) are both views of the
    /// state buffer. A new context starts with zeros in it. The application can write the state
    /// before an inference, for example to reset it.
    ///
    /// The memory planner gives each state one of two modes ([`Graph::states`]):
    ///
    /// - **In place**: every operator from the input to the output runs in place, as
    ///   `DYNAMIC_UPDATE_SLICE` and `RESHAPE` do when the input is not read after them. The
    ///   operators write the state buffer directly, and the output takes no other memory. An
    ///   inference that fails, or that is cancelled or interrupted, can leave the state partly
    ///   updated.
    /// - **Copy**: otherwise. The output has its own memory, and the planner keeps every other
    ///   tensor out of the state buffer. When the last operator succeeds, the context copies the
    ///   output into the state buffer. The state changes only at the end of a successful
    ///   inference.
    ///
    /// With [`Self::without_in_place`], every state is in copy mode (unless the output is the
    /// input tensor itself). A state is counted in each context once
    /// ([`MemoryBreakdown::state_bytes`]); copy mode adds the memory of the output and the copy
    /// ([`MemoryBreakdown::copied_state_bytes`]).
    ///
    /// Loading fails with [`Detail::IndexOutOfRange`] for an index that is not an input or an
    /// output, and with [`Detail::InvalidState`] (the position of the pair in `states`) if the
    /// input or the output is constant, if they differ in type, shape or quantization, if a
    /// tensor is in two pairs, if the output is a graph input other than the input of its pair,
    /// or if the input is also another graph output (unless the output of the pair is the
    /// input itself). An input that is also pinned
    /// ([`Self::with_pinned_inputs`]) follows the rules of its state.
    pub const fn with_states(mut self, states: &'o [StatePair]) -> Self {
        self.states = states;
        self
    }

    /// Keeps the memory planner from merging the in-place pairs that kernels declare
    /// ([`KernelPlan::in_place`](nanoglia_core::backend::KernelPlan::in_place)).
    ///
    /// By default, when the kernel of an operator declares that an output may take the memory of
    /// an input, and that input is not read after the operator, the planner gives the output the
    /// memory of the input, and the kernel writes its result over it. A context is then smaller.
    /// With this option every output gets its own memory, as when no kernel declares a pair. The
    /// results are the same: a kernel must write the same bytes in both cases. Use it to compare
    /// the two, or to find a kernel whose in-place code is wrong.
    pub const fn without_in_place(mut self) -> Self {
        self.forbid_in_place = true;
        self
    }

    /// Inlines every `STABLEHLO_COMPOSITE` operator: no composite operator runs with a fused
    /// kernel.
    ///
    /// By default, loading runs a composite operator with one fused kernel when its decomposition
    /// subgraph is an operation that loading recognizes, and a backend of the registry selects a
    /// kernel for it ([`OpOptions::FusedComposite`](nanoglia_core::OpOptions::FusedComposite)).
    /// Otherwise, and with this option, loading replaces the operator by the operators of its
    /// decomposition. The results are the same: a fused kernel must compute the same bytes as the
    /// decomposition. The number of operators, their indices and the memory change. Use it to
    /// compare the two, or to find a fused kernel whose results are wrong.
    pub const fn without_fusion(mut self) -> Self {
        self.forbid_fusion = true;
        self
    }

    /// Loads the signature whose key is `key`, such as `decode` in a language model.
    ///
    /// A signature (`SignatureDef` in the TFLite schema) names an entry point of the model:
    /// an entry subgraph, and names for its inputs and outputs. The graph runs the entry
    /// subgraph only. Its inputs and outputs keep the order of the subgraph, not the order of
    /// the signature: the indices of [`Self::with_pinned_inputs`], [`Graph::input`] and
    /// [`ExecutionContext::input_mut`](crate::ExecutionContext::input_mut) are positions in the
    /// list of inputs of the subgraph.
    ///
    /// The inputs and outputs take the names of the signature ([`Graph::input`],
    /// [`Graph::output`]):
    ///
    /// - an input or output that the signature does not name, or names with an empty name,
    ///   keeps the name of its tensor;
    /// - a name of the signature for a tensor that is not an input (or not an output) is
    ///   ignored;
    /// - if the signature names a tensor twice, the first name is used;
    /// - [`Graph::input_index`] and [`Graph::output_index`] return the first match among the
    ///   names of the signature, then among the tensor names of the inputs or outputs that the
    ///   signature does not name;
    /// - operator descriptions ([`OpInfo`](crate::OpInfo),
    ///   [`OperatorReport`](crate::OperatorReport)) show the names of the tensors.
    ///
    /// Without a key, loading selects the subgraph as follows:
    ///
    /// - a model with one subgraph loads it, with the names of its tensors, even if the model
    ///   has signatures;
    /// - a model with several subgraphs and exactly one signature loads that signature;
    /// - any other model fails with [`Detail::UnsupportedStructure`]
    ///   (code [`ErrorCode::UnsupportedOperation`]): name the signature to load.
    ///
    /// Loading fails with [`ErrorCode::NotFound`] (detail [`Detail::None`]) if no signature
    /// has this key. If several signatures have it, the first one is loaded. Each
    /// `STABLEHLO_COMPOSITE` operator is replaced by the operators of its decomposition
    /// subgraph, recursively; the other subgraphs are not loaded, and an operator that calls
    /// one, such as `WHILE`, has no kernel.
    pub const fn with_signature(mut self, key: &'o str) -> Self {
        self.signature = Some(key);
        self
    }

    /// Pins the graph inputs whose indices are in `inputs` (in the order of [`Graph::input`];
    /// an index may repeat).
    ///
    /// The indices are positions in the list of inputs of the subgraph, also when a signature
    /// is loaded ([`Self::with_signature`]): not positions in the list of the signature, whose
    /// order can be different. Use [`Graph::input_index`] to find an input by its name.
    ///
    /// The memory planner never places another tensor in the memory of a pinned input, so no
    /// operator writes over it. Its contents stay unchanged from one inference to the next in
    /// the same execution context ([`ExecutionContext::compute`], `step`, `compute_async`, and
    /// after an inference that fails) until the application writes them
    /// ([`ExecutionContext::set_input`], [`ExecutionContext::input_mut`]). The application can
    /// therefore keep a state there, such as the key/value cache of a language model, and write
    /// only the part that changes. A new context starts with zeros in its pinned inputs. A
    /// pinned input that is also the input of a state follows the rules of the state
    /// ([`Self::with_states`]).
    ///
    /// The other inputs must still be written before each inference: the planner reuses their
    /// memory once the operators have read them. Read the outputs you need, such as the new
    /// cache rows, before you write an input that is not pinned: an output can share memory
    /// with such an input. A pinned input cannot share memory with any other tensor, so each
    /// context is usually larger, by about the size of the pinned inputs. The planner does not
    /// guarantee a bound: compute the sizes with the same options.
    ///
    /// Loading fails with [`Detail::IndexOutOfRange`] for an index that is not an input. A
    /// constant input is never written anyway: pinning it changes nothing.
    pub const fn with_pinned_inputs(mut self, inputs: &'o [usize]) -> Self {
        self.pinned_inputs = inputs;
        self
    }
}

/// Memory a model needs, computed without loading it.
///
/// Use it to size a static [`Arena`](nanoglia_core::Arena): compute it once on the host (or in
/// a test) for your model, then reserve [`Self::arena_bytes`] bytes in the firmware.
///
/// ```
/// # #[repr(C, align(16))]
/// # struct Aligned<T: ?Sized>(T);
/// # static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
/// #     env!("CARGO_MANIFEST_DIR"),
/// #     "/doc/classifier.tflite"
/// # )));
/// # fn main() -> Result<(), nanoglia::Error> {
/// use nanoglia::{Arena, Encoding, Graph, MemoryRequirements, Target};
///
/// // Only the memory planner's working memory is needed, and given back.
/// let mut scratch = [0u8; 512];
/// let needs = MemoryRequirements::compute_in(
///     &[&MODEL.0],
///     Encoding::Autodetect,
///     Target::Auto,
///     &Arena::new(&mut scratch),
/// )?;
///
/// // A buffer of `arena_bytes(1)` holds the graph and one execution context, at any alignment.
/// let mut memory = vec![0u8; needs.arena_bytes(1)];
/// let arena = Arena::new(&mut memory);
/// let graph = Graph::load_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena)?;
/// let _ctx = graph.init_execution_context_in(&arena)?;
/// assert_eq!(graph.memory_requirements(), needs);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryRequirements {
    /// Bytes of the graph block (kernel table, prepared parameters, memory plan).
    pub graph_bytes: usize,
    /// Bytes of each execution context (activations and scratch memory).
    pub context_bytes: usize,
}

impl MemoryRequirements {
    /// Size of an [`Arena`](nanoglia_core::Arena) buffer that holds the graph and `contexts`
    /// execution contexts, whatever the alignment of the buffer.
    ///
    /// Saturates at `usize::MAX` (a size no buffer can have) instead of overflowing.
    pub const fn arena_bytes(&self, contexts: usize) -> usize {
        let graph = round_up_saturating(self.graph_bytes);
        let context = round_up_saturating(self.context_bytes);
        // Up to `ALIGN - 1` bytes are lost aligning the first block.
        (ALIGN - 1)
            .saturating_add(graph)
            .saturating_add(contexts.saturating_mul(context))
    }

    /// Computes the requirements of a model with the default [`Registry`]. Only the memory
    /// planner's working memory (about 20 bytes per tensor) is taken from `alloc`, and it is
    /// freed before returning.
    pub fn compute_in<A: Allocator>(
        builders: &[&[u8]],
        encoding: Encoding,
        target: Target,
        alloc: A,
    ) -> Result<Self> {
        Self::compute_with(&Registry::default(), builders, encoding, target, alloc)
    }

    /// Computes the requirements of a model, picking kernels from `registry`.
    pub fn compute_with<A: Allocator>(
        registry: &Registry<'_>,
        builders: &[&[u8]],
        encoding: Encoding,
        target: Target,
        alloc: A,
    ) -> Result<Self> {
        Self::compute_with_options(
            registry,
            builders,
            encoding,
            target,
            LoadOptions::new(),
            alloc,
        )
    }

    /// Computes the requirements of a model loaded with `options`
    /// ([`Graph::load_with_options`]), picking kernels from `registry`.
    pub fn compute_with_options<A: Allocator>(
        registry: &Registry<'_>,
        builders: &[&[u8]],
        encoding: Encoding,
        target: Target,
        options: LoadOptions<'_>,
        alloc: A,
    ) -> Result<Self> {
        let opened = open(builders, encoding, options)?;
        let sizing = Sizing::compute(registry, target, &opened)?;
        // Only the planner's working memory: the intervals and the order, laid out as in the
        // graph block.
        let mut layout = Layout::from_size_align(0, ALIGN).map_err(|_| Error::out_of_memory(0))?;
        let working = WorkingSections::new(&mut layout, sizing.counts.tensors)?;
        let mut block = Block::new_zeroed(layout.size(), alloc)?;
        let breakdown = measure(
            registry,
            target,
            &sizing,
            &opened,
            options,
            &working,
            block.as_mut_slice(),
        )?;
        Ok(breakdown.requirements())
    }

    /// Computes the requirements of a model with the default [`Registry`], taking the planner's
    /// working memory from the global allocator.
    #[cfg(feature = "alloc")]
    pub fn compute(builders: &[&[u8]], encoding: Encoding, target: Target) -> Result<Self> {
        Self::compute_in(
            builders,
            encoding,
            target,
            nanoglia_core::allocator_api2::alloc::Global,
        )
    }
}

/// Where the memory of a model goes: the sizes of [`MemoryRequirements`] and what they are made
/// of. Reported by [`ModelReport`](crate::ModelReport) for a model that loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct MemoryBreakdown {
    /// Bytes of the graph block ([`Graph::graph_bytes`]): the operator table, the tensor
    /// locations and the other tables, then the larger of [`Self::persistent_bytes`] and the
    /// working memory of the memory planner (loading uses both in turn, in the same bytes).
    pub graph_bytes: usize,
    /// Bytes of each execution context ([`Graph::context_bytes`]): [`Self::activation_bytes`]
    /// plus [`Self::scratch_bytes`].
    pub context_bytes: usize,
    /// Part of the graph block: the prepared parameters of the kernels, each rounded up to
    /// [`ALIGN`] bytes. The working memory of the memory planner lies in the same bytes: it
    /// adds nothing to the graph block unless it is larger.
    pub persistent_bytes: usize,
    /// Part of each context: the activation tensors, as the memory planner packs them.
    pub activation_bytes: usize,
    /// Part of each context: the scratch area shared by all operators, the largest scratch any
    /// kernel asks for.
    pub scratch_bytes: usize,
    /// Part of [`Self::activation_bytes`]: the buffers of the states
    /// ([`LoadOptions::with_states`]), each counted once.
    pub state_bytes: usize,
    /// The bytes that each successful inference copies into the buffers of the states in copy
    /// mode: 0 when every state is in place.
    pub copied_state_bytes: usize,
}

impl MemoryBreakdown {
    /// The two sizes an application reserves: the graph block and each execution context.
    pub const fn requirements(&self) -> MemoryRequirements {
        MemoryRequirements {
            graph_bytes: self.graph_bytes,
            context_bytes: self.context_bytes,
        }
    }
}

/// What loading the model of `opened` allocates, computed as [`Graph::load_with`] does (kernel
/// selection and planning in `sizing`, then dataflow, memory plan and constant alignment)
/// without preparing the kernels. `memory` is a zeroed block laid out with `working`, for the
/// tensors of `sizing`.
pub(crate) fn measure(
    registry: &Registry<'_>,
    target: Target,
    sizing: &Sizing<'_>,
    opened: &Opened<'_>,
    options: LoadOptions<'_>,
    working: &WorkingSections,
    memory: &mut [u8],
) -> Result<MemoryBreakdown> {
    // In the order of loading, so that a model refused for several reasons gets the same error.
    let (intervals, order) = working.working_memory(memory);
    let planned = plan_activations(opened, registry, target, options, intervals, order)?;
    // Reject the models loading would reject for their constants, too.
    inline::walk(opened, registry, target, |visit| {
        let Visit::Instance { subgraph, base } = visit else {
            return Ok(());
        };
        let subgraph = opened.model.subgraph(subgraph)?;
        for t in 0..subgraph.tensor_count() {
            check_aligned(&tensor_with_id(&subgraph, t, base + t as u32)?)?;
        }
        Ok(())
    })?;
    let overflow = || Error::out_of_memory(usize::MAX);
    let activation_bytes = align_up(planned.activations).ok_or_else(overflow)?;
    let scratch_bytes = align_up(sizing.scratch_size).ok_or_else(overflow)?;
    Ok(MemoryBreakdown {
        graph_bytes: sizing.block_size,
        context_bytes: activation_bytes
            .checked_add(scratch_bytes)
            .ok_or_else(overflow)?,
        persistent_bytes: sizing.persist_total,
        activation_bytes,
        scratch_bytes,
        state_bytes: planned.state_bytes,
        copied_state_bytes: planned.copied_state_bytes,
    })
}

/// Tensor `t` of `subgraph`, with [`TensorDesc::index`] set to its tensor id `id` in the inlined
/// graph; the tensor of [`Detail::UnsupportedType`] is the id too.
pub(crate) fn tensor_with_id<'m>(
    subgraph: &SubGraph<'m>,
    t: usize,
    id: u32,
) -> Result<TensorDesc<'m>> {
    let mut desc = subgraph.tensor(t).map_err(|error| match error.detail {
        Detail::UnsupportedType { .. } => {
            Error::unsupported(Detail::UnsupportedType { tensor: id })
        }
        _ => error,
    })?;
    desc.index = id;
    Ok(desc)
}

/// Fails with [`Detail::Misaligned`] if the data of a constant tensor is not aligned for its
/// type.
fn check_aligned(desc: &TensorDesc<'_>) -> Result<()> {
    match desc.data {
        Some(data) if data.as_ptr().align_offset(desc.dtype.size().unwrap_or(1)) != 0 => {
            Err(Error::invalid_argument(Detail::Misaligned {
                tensor: desc.index,
            }))
        }
        _ => Ok(()),
    }
}

/// `n` rounded up to a multiple of [`ALIGN`], saturating at `usize::MAX`.
const fn round_up_saturating(n: usize) -> usize {
    match n.checked_next_multiple_of(ALIGN) {
        Some(rounded) => rounded,
        None => usize::MAX,
    }
}

/// A verified model and the subgraph to load.
#[derive(Clone, Copy)]
pub(crate) struct Opened<'m> {
    pub bytes: &'m [u8],
    pub model: Model<'m>,
    /// Index of the entry subgraph in the model.
    pub entry: usize,
    /// The entry subgraph.
    pub subgraph: SubGraph<'m>,
    /// The signature whose entry subgraph is `subgraph`, if loading selected one.
    pub signature: Option<Signature<'m>>,
    /// The number of states of the options ([`LoadOptions::with_states`]).
    pub states: usize,
    /// [`LoadOptions::forbid_fusion`] of the options.
    pub forbid_fusion: bool,
}

/// Checks the encoding, verifies the model and selects the subgraph to load
/// ([`LoadOptions::with_signature`]).
pub(crate) fn open<'m>(
    builders: &[&'m [u8]],
    encoding: Encoding,
    options: LoadOptions<'_>,
) -> Result<Opened<'m>> {
    let [bytes] = builders else {
        return Err(Error::invalid_argument(Detail::None));
    };
    let bytes: &'m [u8] = bytes;
    match encoding {
        Encoding::TensorFlowLite => {}
        Encoding::Autodetect if Model::is_tflite(bytes) => {}
        Encoding::Autodetect => {
            return Err(Error::new(
                ErrorCode::InvalidEncoding,
                Detail::UnknownEncoding,
            ));
        }
    }
    let model = Model::parse(bytes)?;
    let signature = match options.signature {
        Some(key) => Some(
            model
                .signature_by_key(key)?
                .ok_or(Error::new(ErrorCode::NotFound, Detail::None))?,
        ),
        None if model.subgraph_count() == 1 => None,
        None if model.signature_count() == 1 => Some(model.signature(0)?),
        // No subgraph, or several and no signature to say which one to run.
        None => return Err(Error::unsupported(Detail::UnsupportedStructure)),
    };
    let entry = signature.map_or(0, |signature| signature.subgraph_index());
    let subgraph = model.subgraph(entry)?;
    if subgraph.operator_count() > u32::MAX as usize || subgraph.tensor_count() > u32::MAX as usize
    {
        return Err(Error::unsupported(Detail::UnsupportedStructure));
    }
    Ok(Opened {
        bytes,
        model,
        entry,
        subgraph,
        signature,
        states: options.states.len(),
        forbid_fusion: options.forbid_fusion,
    })
}

/// The sections of the graph block.
pub(crate) struct BlockSections<'k> {
    ops: Section<OpEntry<'k>>,
    locations: Section<Location>,
    io: Section<i32>,
    instances: Section<Instance>,
    segments: Section<Segment>,
    states: Section<StateEntry>,
    working: WorkingSections,
}

impl BlockSections<'_> {
    fn working_memory<'b>(&self, memory: &'b mut [u8]) -> (&'b mut [Interval], &'b mut [u32]) {
        self.working.working_memory(memory)
    }
}

/// The memory planner's working memory.
pub(crate) struct WorkingSections {
    intervals: Section<Interval>,
    order: Section<u32>,
}

impl WorkingSections {
    /// Appends the two working arrays of a model of `tensor_count` tensors to `layout`.
    pub(crate) fn new(layout: &mut Layout, tensor_count: usize) -> Result<Self> {
        Ok(Self {
            intervals: Section::new(layout, tensor_count)?,
            order: Section::new(layout, tensor_count)?,
        })
    }

    /// The two working arrays, in a zeroed block laid out with these sections.
    fn working_memory<'b>(&self, memory: &'b mut [u8]) -> (&'b mut [Interval], &'b mut [u32]) {
        assert!(
            self.intervals.offset + self.intervals.len * size_of::<Interval>() <= self.order.offset
        );
        assert!(self.order.offset + self.order.len * size_of::<u32>() <= memory.len());
        // SAFETY: both sections lie in `memory` (checked above), do not overlap (`order` follows
        // `intervals`), and are aligned for their types (the block is `ALIGN`-aligned and the
        // offsets come from `Layout::extend`). `Interval` (four `u32`) and `u32` accept any bit
        // pattern, so the zeroed or previously written bytes are valid values.
        unsafe {
            let base = memory.as_mut_ptr();
            (
                core::slice::from_raw_parts_mut(
                    base.add(self.intervals.offset).cast::<Interval>(),
                    self.intervals.len,
                ),
                core::slice::from_raw_parts_mut(
                    base.add(self.order.offset).cast::<u32>(),
                    self.order.len,
                ),
            )
        }
    }
}

/// Pass 1 of loading: the kernel of every operator of the inlined graph, and the size of the
/// graph block.
pub(crate) struct Sizing<'k> {
    sections: BlockSections<'k>,
    /// Start of the tail of the block, where the working memory and the prepared parameters lie.
    persist_start: usize,
    /// Bytes of the prepared parameters, each rounded up to [`ALIGN`] bytes.
    persist_total: usize,
    /// Bytes of the working memory of the planner.
    working_size: usize,
    block_size: usize,
    scratch_size: usize,
    /// The size of the inlined graph.
    pub counts: Counts,
}

impl Sizing<'_> {
    pub(crate) fn compute(
        registry: &Registry<'_>,
        target: Target,
        opened: &Opened<'_>,
    ) -> Result<Self> {
        let mut persist_total = 0usize;
        let mut scratch_size = 0usize;
        let mut io_total = 0usize;
        let mut npu_ops = 0usize;
        let counts = walk_planned_ops(opened, registry, target, |planned| {
            npu_ops += usize::from(planned.selected.kind == BackendKind::Npu);
            persist_total = persist_total
                .checked_add(
                    align_up(planned.plan.persistent)
                        .ok_or_else(|| Error::out_of_memory(usize::MAX))?,
                )
                .ok_or_else(|| Error::out_of_memory(usize::MAX))?;
            scratch_size = scratch_size.max(planned.plan.scratch);
            io_total += planned.desc.inputs.len() + planned.desc.outputs.len();
            Ok(())
        })?;
        if target == Target::Npu && npu_ops == 0 {
            return Err(Error::unsupported(Detail::None));
        }

        let mut layout = Layout::from_size_align(0, ALIGN).map_err(|_| Error::out_of_memory(0))?;
        let ops = Section::new(&mut layout, counts.operators)?;
        let locations = Section::new(&mut layout, counts.tensors)?;
        let io = Section::new(&mut layout, io_total)?;
        // Without composite operator, the entry subgraph is the only instance and segment: the
        // graph needs no table for them, and keeps the size it had before inlining existed.
        let tables = counts.instances > 1;
        let instances = Section::new(&mut layout, if tables { counts.instances } else { 0 })?;
        let segments = Section::new(&mut layout, if tables { counts.segments } else { 0 })?;
        let states = Section::new(&mut layout, opened.states)?;
        let persist_start =
            align_up(layout.size()).ok_or_else(|| Error::out_of_memory(usize::MAX))?;
        // The working memory of the planner shares its bytes with the prepared parameters: loading
        // reads it for the last time before it prepares the first kernel (the graph keeps none
        // of it), then zeroes the bytes that the parameters take. The tail of the block holds
        // the larger of the two.
        // The layout is aligned to `ALIGN`, so its padded size is `persist_start`.
        let mut tail_layout = layout.pad_to_align();
        let working = WorkingSections::new(&mut tail_layout, counts.tensors)?;
        let working_size = tail_layout.size().saturating_sub(persist_start);
        // An overflow here gives `usize::MAX`, which the sum below refuses.
        let tail_size = align_up(working_size).map_or(usize::MAX, |size| size.max(persist_total));
        let block_size = persist_start
            .checked_add(tail_size)
            .ok_or_else(|| Error::out_of_memory(usize::MAX))?;
        Ok(Self {
            sections: BlockSections {
                ops,
                locations,
                io,
                instances,
                segments,
                states,
                working,
            },
            persist_start,
            persist_total,
            working_size,
            block_size,
            scratch_size,
            counts,
        })
    }
}

/// Value of `Interval::last` while planning for a tensor without elements that an operator reads
/// and no operator has produced yet.
const READ_EMPTY: u32 = u32::MAX;

/// The result of [`plan_activations`].
pub(crate) struct Planned {
    /// Size of the activation area.
    activations: usize,
    /// Bytes of the state buffers.
    state_bytes: usize,
    /// Bytes of the state buffers in copy mode.
    copied_state_bytes: usize,
}

/// Value of `order[t]`, while merging, for a tensor `t` whose memory no other tensor may take:
/// the input of a state in copy mode.
const REFUSED: u32 = 1;

/// Computes when each activation tensor is alive, merges the in-place pairs and places the
/// tensors in the context arena ([`planner::plan`]).
///
/// Fills `intervals` (see [`lifetimes`]; a merged tensor is an alias of its root, see
/// [`ALIASED`]) and returns the size of the activation area. Unless `options` forbid it, merges
/// the in-place pairs that the kernels declare ([`merge_in_place`]). The kernels are chosen from
/// `registry` as loading chooses them. Checks the pinned inputs and the states of `options`.
///
/// The states of `options` ([`LoadOptions::with_states`]) are planned in this order:
///
/// 1. Merge the pairs, with the input of each state alive only until its last reader, as any
///    input. The first operator of the chain from the input to the output of a state must be
///    the last reader of the input, or it does not merge (see [`merge_in_place`]): the lifetime
///    of the input is extended after the merge, not before.
/// 2. A state is in place if its output is an alias of its input (or is its input): every
///    operator of the chain merged. A merged chain only grows from its last tensor, because
///    each merge needs the operator to be the last reader of the root: the tensors in the
///    buffer of a state in place are thus the steps of its chain, and no other one.
/// 3. A state whose output is not an alias of its input is in copy mode: its input must keep
///    the state until the end of the inference, and no other tensor may take its memory. If a
///    chain took it, the lifetimes are computed again and the pairs merged again, with the
///    input of each state in copy mode refused as a root. Refusing a root changes only the
///    chain of that root, so the mode of the other states stays the same.
/// 4. The input of every state is alive from the first operator to after the last one. In copy
///    mode, the output, a graph output, is alive until after the last operator too: the two
///    buffers are distinct, and the context copies one into the other at the end.
fn plan_activations(
    opened: &Opened<'_>,
    registry: &Registry<'_>,
    target: Target,
    options: LoadOptions<'_>,
    intervals: &mut [Interval],
    order: &mut [u32],
) -> Result<Planned> {
    let (op_count, size_error) = lifetimes(opened, registry, target, intervals)?;
    // The pinned inputs, the states, then the size error: a model refused for several reasons
    // gets the error of the first of them. With the default options the two lists are empty:
    // these tests let the compiler remove the two functions from a firmware that loads so.
    if !options.pinned_inputs.is_empty() {
        apply_pinned_inputs(&opened.subgraph, options, op_count, intervals)?;
    }
    if !options.states.is_empty() {
        check_states(&opened.subgraph, options.states, intervals.len())?;
    }
    if let Some(error) = size_error {
        return Err(error);
    }
    // `ALIASED` must not be an operator index.
    if !options.forbid_in_place && op_count < ALIASED {
        order.fill(0);
        merge_in_place(opened, registry, target, intervals, order)?;
        let mut again = false;
        for pair in options.states {
            let (input, _) = state_tensors(&opened.subgraph, pair, intervals.len())?;
            if !state_in_place(&opened.subgraph, pair, intervals)? {
                *order.get_mut(input).ok_or_else(malformed)? = REFUSED;
                let taken = |iv: &Interval| iv.first == ALIASED && iv.last as usize == input;
                again |= intervals.iter().any(taken);
            }
        }
        if again {
            lifetimes(opened, registry, target, intervals)?;
            if !options.pinned_inputs.is_empty() {
                apply_pinned_inputs(&opened.subgraph, options, op_count, intervals)?;
            }
            merge_in_place(opened, registry, target, intervals, order)?;
        }
    }
    let overflow = || Error::out_of_memory(usize::MAX);
    let (mut state_bytes, mut copied_state_bytes) = (0usize, 0usize);
    for pair in options.states {
        let (input, _) = state_tensors(&opened.subgraph, pair, intervals.len())?;
        let in_place = state_in_place(&opened.subgraph, pair, intervals)?;
        let iv = intervals.get_mut(input).ok_or_else(malformed)?;
        iv.last = op_count;
        let bytes = iv.size as usize;
        state_bytes = state_bytes.checked_add(bytes).ok_or_else(overflow)?;
        if !in_place {
            copied_state_bytes = copied_state_bytes.checked_add(bytes).ok_or_else(overflow)?;
        }
    }
    let activations = planner::plan(intervals, order).ok_or_else(overflow)?;
    Ok(Planned {
        activations,
        state_bytes,
        copied_state_bytes,
    })
}

/// The tensor ids of the input and the output of a state, or [`Detail::IndexOutOfRange`] for an
/// index that is not an input or an output.
fn state_tensors(
    subgraph: &SubGraph<'_>,
    pair: &StatePair,
    tensor_count: usize,
) -> Result<(usize, usize)> {
    let out_of_range = |index: usize| {
        Error::invalid_argument(Detail::IndexOutOfRange {
            index: u32::try_from(index).unwrap_or(u32::MAX),
        })
    };
    let input = subgraph.inputs().get(pair.input);
    let input = input.ok_or_else(|| out_of_range(pair.input))?;
    let output = subgraph.outputs().get(pair.output);
    let output = output.ok_or_else(|| out_of_range(pair.output))?;
    Ok((
        tensor_index(input, tensor_count)?.ok_or_else(malformed)?,
        tensor_index(output, tensor_count)?.ok_or_else(malformed)?,
    ))
}

/// Whether the output of a state shares the memory of its input in the merged `intervals`.
fn state_in_place(
    subgraph: &SubGraph<'_>,
    pair: &StatePair,
    intervals: &[Interval],
) -> Result<bool> {
    let (input, output) = state_tensors(subgraph, pair, intervals.len())?;
    Ok(root_of(intervals, output)? == input)
}

/// Checks the states of the options, in order: see [`LoadOptions::with_states`].
fn check_states(subgraph: &SubGraph<'_>, states: &[StatePair], tensor_count: usize) -> Result<()> {
    for (p, pair) in states.iter().enumerate() {
        let (input, output) = state_tensors(subgraph, pair, tensor_count)?;
        let invalid = Error::invalid_argument(Detail::InvalidState {
            pair: u32::try_from(p).unwrap_or(u32::MAX),
        });
        let (input_desc, output_desc) = (subgraph.tensor(input)?, subgraph.tensor(output)?);
        if input_desc.is_constant() || output_desc.is_constant() {
            return Err(invalid);
        }
        if !inline::same_tensor(&input_desc, &output_desc) {
            return Err(invalid);
        }
        for earlier in &states[..p] {
            let (earlier_input, earlier_output) = state_tensors(subgraph, earlier, tensor_count)?;
            if earlier_input == input || earlier_output == output {
                return Err(invalid);
            }
        }
        for raw in subgraph.inputs().iter() {
            if tensor_index(raw, tensor_count)? == Some(output) && output != input {
                return Err(invalid);
            }
        }
        // Another graph output that is the state input would show the new state after the copy
        // at the end of the inference, not the input.
        for (position, raw) in subgraph.outputs().iter().enumerate() {
            let repeats = tensor_index(raw, tensor_count)? == Some(input);
            if repeats && position != pair.output && output != input {
                return Err(invalid);
            }
        }
    }
    Ok(())
}

/// Checks the pinned inputs of `options` and makes each of them alive until after the last
/// operator (`op_count`), like a graph output: no tensor produced during the inference can share
/// its memory. A pinned input that is the input of a state is not extended:
/// [`plan_activations`] extends it after the merge.
///
/// Fails with [`Detail::IndexOutOfRange`] for an index that is not an input.
fn apply_pinned_inputs(
    subgraph: &SubGraph<'_>,
    options: LoadOptions<'_>,
    op_count: u32,
    intervals: &mut [Interval],
) -> Result<()> {
    let tensor_count = intervals.len();
    for &index in options.pinned_inputs {
        let raw = subgraph.inputs().get(index).ok_or_else(|| {
            Error::invalid_argument(Detail::IndexOutOfRange {
                index: u32::try_from(index).unwrap_or(u32::MAX),
            })
        })?;
        let t = tensor_index(raw, tensor_count)?.ok_or_else(malformed)?;
        let state = |pair: &StatePair| {
            let input = subgraph.inputs().get(pair.input);
            input.is_some_and(|raw| tensor_index(raw, tensor_count) == Ok(Some(t)))
        };
        if !options.states.iter().any(state) {
            intervals[t].last = op_count;
        }
    }
    Ok(())
}

/// Computes when each activation tensor is alive.
///
/// Fills `intervals` (one per tensor: size, first and last operator; `first == u32::MAX` for
/// tensors no operator uses) and returns the number of operators. Checks the dataflow: every
/// activation is produced once, before it is consumed. A tensor without elements that operators
/// read and no operator produces is accepted: the kernels see a tensor that is not constant and
/// has no elements.
///
/// A tensor whose size cannot be computed does not stop the walk. The error of the tensor of
/// the lowest id is returned with the number of operators: the caller returns it after its own
/// checks of the options ([`plan_activations`]).
fn lifetimes(
    opened: &Opened<'_>,
    registry: &Registry<'_>,
    target: Target,
    intervals: &mut [Interval],
) -> Result<(u32, Option<Error>)> {
    let subgraph = &opened.subgraph;
    let tensor_count = intervals.len();
    intervals.fill(Interval {
        size: 0,
        first: u32::MAX,
        last: 0,
        offset: 0,
    });
    // The size of each activation, set where the tensor starts to be alive. A size error is
    // returned after the dataflow checks, for the tensor of the lowest id.
    let mut size_error: Option<(u32, Error)> = None;
    let mut set_size = |iv: &mut Interval, desc: &TensorDesc<'_>| {
        let size = desc
            .byte_len()
            .ok_or_else(|| Error::unsupported(Detail::ShapeMismatch { tensor: desc.index }))
            .and_then(|len| u32::try_from(len).map_err(|_| Error::out_of_memory(len)));
        match size {
            Ok(size) => iv.size = size,
            Err(error) => {
                if size_error.is_none_or(|(id, _)| desc.index < id) {
                    size_error = Some((desc.index, error));
                }
            }
        }
    };
    for raw in subgraph.inputs().iter() {
        let t = tensor_index(raw, tensor_count)?.ok_or_else(malformed)?;
        let desc = subgraph.tensor(t)?;
        intervals[t].first = 0;
        if !desc.is_constant() {
            set_size(&mut intervals[t], &desc);
        }
    }
    let counts = inline::walk(opened, registry, target, |visit| {
        let (index, scope, op) = match visit {
            Visit::Instance { .. } => return Ok(()),
            Visit::Refused { error, .. } => return Err(error),
            Visit::Operator {
                index, scope, op, ..
            } => (index, scope, op),
        };
        let op_index = u32::try_from(index).map_err(|_| Error::unsupported(Detail::None))?;
        let header = scope.subgraph()?.operator_header(op)?;
        for raw in header.inputs.iter() {
            let Some(desc) = scope.tensor(raw)? else {
                continue;
            };
            if desc.is_constant() {
                continue;
            }
            let iv = intervals
                .get_mut(desc.index as usize)
                .ok_or_else(malformed)?;
            if iv.first == u32::MAX {
                if desc.dims.num_elements() != Some(0) {
                    // Consumed before being produced (or never produced).
                    return Err(malformed());
                }
                // A tensor without elements needs no data. LiteRT loads it as a constant if
                // its buffer has a data vector of zero bytes, and as an activation that
                // nothing writes otherwise. The kernels see it as an activation without
                // elements. No operator may produce it afterwards.
                iv.last = READ_EMPTY;
            } else {
                iv.last = iv.last.max(op_index);
            }
        }
        for raw in header.outputs.iter() {
            let desc = scope.tensor(raw)?.ok_or_else(malformed)?;
            if desc.is_constant() {
                return Err(malformed());
            }
            let iv = intervals
                .get_mut(desc.index as usize)
                .ok_or_else(malformed)?;
            if iv.first != u32::MAX || iv.last == READ_EMPTY {
                // Produced twice, an output overwriting a graph input, or a tensor without
                // elements that an operator read before this one.
                return Err(malformed());
            }
            iv.first = op_index;
            iv.last = iv.last.max(op_index);
            set_size(iv, &desc);
        }
        Ok(())
    })?;
    if counts.tensors != tensor_count {
        // The working memory was laid out for another graph.
        return Err(Error::new(ErrorCode::Unknown, Detail::None));
    }
    let op_count = u32::try_from(counts.operators).map_err(|_| Error::unsupported(Detail::None))?;
    for raw in subgraph.outputs().iter() {
        let t = tensor_index(raw, tensor_count)?.ok_or_else(malformed)?;
        if subgraph.tensor(t)?.is_constant() {
            continue;
        }
        let iv = &mut intervals[t];
        if iv.first == u32::MAX {
            return Err(malformed());
        }
        iv.last = op_count;
    }
    Ok((op_count, size_error.map(|(_, error)| error)))
}

/// Value of `Interval::first` for a tensor merged with an input: its `last` is the id of the
/// tensor whose memory it takes (its root), and its `size` is 0, so the planner places only the
/// root.
const ALIASED: u32 = u32::MAX - 1;

/// Merges the in-place pairs that the kernels declare in [`KernelPlan::in_place`], in operator
/// order, so that a chain of pairs (`a` to `b` at one operator, `b` to `c` at a later one) uses
/// the memory of `a` only.
///
/// `intervals` holds the lifetimes of the tensors. A pair (input `t`, output `u`) of operator `k`
/// is merged only if all of these hold:
///
/// - the positions are inputs and outputs of the operator;
/// - `t` is not omitted, not constant and has a lifetime (it is not a tensor without elements
///   that nothing produces);
/// - `k` is the last operator that reads `t`: so `t` is not a graph output nor a pinned input,
///   whose lifetimes end after the last operator;
/// - `t` (or a tensor merged with it) is at no other input position of `k`;
/// - `t` and `u` have the same number of bytes, more than zero.
///
/// Another pair is ignored, and its kernel runs without the merge. A pair whose root is marked
/// [`REFUSED`] in `refused` (indexed by tensor id) is ignored too.
///
/// A merged output becomes an alias of the root of `t`: `t` itself, or the root `t` is an alias
/// of. The lifetime of the root is extended to the end of the lifetime of `u`. A root never becomes
/// an alias (only a tensor that `k` produces does, and no operator before `k` uses it), so an alias
/// always names its root directly.
fn merge_in_place(
    opened: &Opened<'_>,
    registry: &Registry<'_>,
    target: Target,
    intervals: &mut [Interval],
    refused: &[u32],
) -> Result<()> {
    let root = |intervals: &[Interval], raw: i32| -> Result<Option<usize>> {
        match tensor_index(raw, intervals.len())? {
            Some(t) => Ok(Some(root_of(intervals, t)?)),
            None => Ok(None),
        }
    };
    walk_planned_ops(opened, registry, target, |planned| {
        let Some(pair) = planned.plan.in_place else {
            return Ok(());
        };
        let desc = planned.desc;
        let Some(Some(input)) = desc.inputs.get(pair.input) else {
            return Ok(());
        };
        if input.is_constant() {
            return Ok(());
        }
        let Some(output) = desc.outputs.get(pair.output) else {
            return Ok(());
        };
        let (t, u) = (input.index as i32, output.index as i32);
        // Both tensors are present: the input is not omitted, and an output never is.
        let r = root(intervals, t)?.ok_or_else(malformed)?;
        let u = tensor_index(u, intervals.len())?.ok_or_else(malformed)?;
        let root_iv = *intervals.get(r).ok_or_else(malformed)?;
        let u_iv = *intervals.get(u).ok_or_else(malformed)?;
        // The root of `t` ends at `k` only if `t` does: the lifetime of a root ends with that of
        // its last alias, and an alias that an operator reads is the last one.
        let index = planned.index as u32;
        let last_reader = root_iv.first != u32::MAX && root_iv.last == index;
        let same_size = root_iv.size == u_iv.size && u_iv.size > 0;
        let mut alone = true;
        for (i, raw) in input_ids(desc).enumerate() {
            alone &= i == pair.input || root(intervals, raw)? != Some(r);
        }
        let allowed = refused.get(r) != Some(&REFUSED);
        if !(last_reader && same_size && alone && allowed && u_iv.first == index) {
            return Ok(());
        }
        intervals[r].last = root_iv.last.max(u_iv.last);
        intervals[u] = Interval {
            size: 0,
            first: ALIASED,
            last: r as u32,
            offset: 0,
        };
        Ok(())
    })?;
    Ok(())
}

/// The tensor whose memory tensor `t` takes: `t` itself, or the root `t` is an alias of.
fn root_of(intervals: &[Interval], t: usize) -> Result<usize> {
    let iv = intervals.get(t).ok_or_else(malformed)?;
    Ok(if iv.first == ALIASED {
        iv.last as usize
    } else {
        t
    })
}

/// The in-place pair that the operator `desc` runs with, from its `plan`: the pair it declares, if
/// the planner merged it, that is, if its input and output have the same range of the arena.
///
/// Fails if another output shares memory with an output or an input of the operator. Two tensors
/// alive at the same operator share memory only if the planner merged them, so this happens only
/// if the backend planned differently while planning the memory.
fn grant_in_place(
    plan: KernelPlan,
    desc: &OpDesc<'_, '_>,
    locations: &[Location],
) -> Result<Option<InPlace>> {
    let range = |raw: i32| match tensor_index(raw, locations.len()) {
        Ok(Some(t)) => match locations.get(t) {
            Some(&Location::Arena { offset, len }) if len > 0 => Some((
                offset as usize,
                (offset as usize).saturating_add(len as usize),
            )),
            _ => None,
        },
        _ => None,
    };
    let granted = plan.in_place.filter(|pair| {
        let input = input_ids(desc).nth(pair.input).and_then(range);
        input.is_some() && input == output_ids(desc).nth(pair.output).and_then(range)
    });
    for (o, output) in output_ids(desc).enumerate() {
        let Some((start, end)) = range(output) else {
            continue;
        };
        let other_inputs = input_ids(desc).enumerate().filter(|&(i, _)| {
            granted
                != Some(InPlace {
                    input: i,
                    output: o,
                })
        });
        let other_outputs = output_ids(desc).enumerate().filter(|&(j, _)| j != o);
        for (_, raw) in other_inputs.chain(other_outputs) {
            if range(raw).is_some_and(|(s, e)| s < end && start < e) {
                return Err(Error::new(ErrorCode::Unknown, Detail::None));
            }
        }
    }
    Ok(granted)
}

/// The tensor descriptions of one operator, built on the stack.
struct OpTensors<'m> {
    inputs: [Option<TensorDesc<'m>>; MAX_OP_INPUTS],
    outputs: [TensorDesc<'m>; MAX_OP_OUTPUTS],
}

impl OpTensors<'_> {
    const fn new() -> Self {
        Self {
            inputs: [None; MAX_OP_INPUTS],
            outputs: [NO_TENSOR; MAX_OP_OUTPUTS],
        }
    }
}

/// The tensor ids of the inputs of the operator `desc`, `-1` for an omitted optional input.
/// [`describe`] sets the index of each tensor description to the tensor id.
fn input_ids<'d>(desc: &'d OpDesc<'_, '_>) -> impl Iterator<Item = i32> + 'd {
    let inputs = desc.inputs.iter();
    inputs.map(|input| input.as_ref().map_or(-1, |tensor| tensor.index as i32))
}

/// The tensor ids of the outputs of the operator `desc`.
fn output_ids<'d>(desc: &'d OpDesc<'_, '_>) -> impl Iterator<Item = i32> + 'd {
    desc.outputs.iter().map(|tensor| tensor.index as i32)
}

/// Builds in `tensors` the description of operator `op` of the subgraph of `scope`, at `index`
/// in the inlined graph. The index of each tensor description is the tensor id. With `fused`,
/// the operator is a composite operator that runs as this fused operation: its options are
/// [`OpOptions::FusedComposite`].
// Not inlined: a firmware is smaller when this function stays out of `walk_planned_ops`
// (measured for `thumbv7em-none-eabihf` with `opt-level = "s"`).
#[inline(never)]
fn describe<'m, 'd>(
    scope: &Scope<'m>,
    op: usize,
    index: usize,
    fused: Option<FusedComposite>,
    tensors: &'d mut OpTensors<'m>,
) -> Result<OpDesc<'m, 'd>> {
    let operator = scope.subgraph()?.operator(op)?;
    if operator.inputs.len() > MAX_OP_INPUTS || operator.outputs.len() > MAX_OP_OUTPUTS {
        return Err(Error::unsupported(Detail::UnsupportedStructure));
    }
    // The number of entries written: the description holds these entries only.
    let (mut inputs, mut outputs) = (0usize, 0usize);
    for raw in operator.inputs.iter() {
        let tensor = scope.input_tensor(raw)?;
        *tensors.inputs.get_mut(inputs).ok_or_else(malformed)? = tensor;
        inputs += 1;
    }
    for raw in operator.outputs.iter() {
        let tensor = scope.tensor(raw)?.ok_or_else(malformed)?;
        *tensors.outputs.get_mut(outputs).ok_or_else(malformed)? = tensor;
        outputs += 1;
    }
    let options = match (fused, operator.options) {
        (None, options) => options,
        (Some(kind), OpOptions::Composite(composite)) => {
            OpOptions::FusedComposite { composite, kind }
        }
        (Some(_), _) => return Err(malformed()),
    };
    let inputs = tensors.inputs.get(..inputs).ok_or_else(malformed)?;
    let outputs = tensors.outputs.get(..outputs).ok_or_else(malformed)?;
    Ok(OpDesc {
        index: u32::try_from(index).map_err(|_| Error::unsupported(Detail::None))?,
        code: operator.code,
        options,
        inputs,
        outputs,
    })
}

/// The kernel a backend selected for an operator.
#[derive(Clone, Copy)]
struct Selected<'r> {
    kernel: &'r dyn Kernel,
    backend: &'static str,
    kind: BackendKind,
}

fn select<'r>(
    registry: &Registry<'r>,
    target: Target,
    desc: &OpDesc<'_, '_>,
) -> Result<Selected<'r>> {
    for &backend in registry.backends() {
        let kind = backend.kind();
        if target == Target::Cpu && kind == BackendKind::Npu {
            continue;
        }
        if let Some(kernel) = backend.select(desc) {
            return Ok(Selected {
                kernel,
                backend: backend.name(),
                kind,
            });
        }
    }
    Err(Error::unsupported(Detail::UnsupportedOp {
        op_index: desc.index,
        opcode: desc.opcode_number(),
    }))
}

/// The kernel of an operator and its memory needs: what loading checks for each operator.
#[derive(Clone, Copy)]
pub(crate) struct Choice<'r> {
    pub kernel: &'r dyn Kernel,
    /// Name of the backend the kernel comes from.
    pub backend: &'static str,
    pub kind: BackendKind,
    pub plan: KernelPlan,
}

/// An operator of the inlined graph with its description, its kernel and the plan of the kernel:
/// what [`walk_planned_ops`] gives each pass of loading.
struct PlannedOp<'m, 'd, 'r> {
    /// Index of the operator in the inlined graph.
    index: usize,
    /// Index of the operator in its subgraph.
    op: usize,
    /// Index of its subgraph in the model.
    subgraph: usize,
    /// Whether the operator starts a segment (see [`Visit::Operator`]).
    segment: bool,
    desc: &'d OpDesc<'m, 'd>,
    selected: Selected<'r>,
    plan: KernelPlan,
}

/// What [`walk_planned_ops`] calls for each operator. A trait with one method, and not
/// `dyn FnMut`: a firmware is smaller with it (measured for `thumbv7em-none-eabihf` with
/// `opt-level = "s"`).
trait PlannedOpVisitor<'m, 'r> {
    fn visit(&mut self, planned: &PlannedOp<'m, '_, 'r>) -> Result<()>;
}

impl<'m, 'r, F> PlannedOpVisitor<'m, 'r> for F
where
    F: FnMut(&PlannedOp<'m, '_, 'r>) -> Result<()>,
{
    fn visit(&mut self, planned: &PlannedOp<'m, '_, 'r>) -> Result<()> {
        self(planned)
    }
}

/// Walks the inlined graph of `opened` ([`inline::walk`]). For each operator, describes it,
/// selects its kernel in `registry` and plans it, then calls `f`. An error of one of these
/// steps, or a composite operator that cannot be inlined, stops the walk and is returned.
///
/// The passes of loading share this function: a firmware holds these steps once.
fn walk_planned_ops<'m, 'r>(
    opened: &Opened<'m>,
    registry: &Registry<'r>,
    target: Target,
    mut f: impl FnMut(&PlannedOp<'m, '_, 'r>) -> Result<()>,
) -> Result<Counts> {
    walk_planned_ops_dyn(opened, registry, target, &mut f)
}

fn walk_planned_ops_dyn<'m, 'r>(
    opened: &Opened<'m>,
    registry: &Registry<'r>,
    target: Target,
    f: &mut dyn PlannedOpVisitor<'m, 'r>,
) -> Result<Counts> {
    inline::walk(opened, registry, target, |visit| {
        let (index, scope, op, segment, fused) = match visit {
            Visit::Instance { .. } => return Ok(()),
            Visit::Refused { error, .. } => return Err(error),
            Visit::Operator {
                index,
                scope,
                op,
                segment,
                fused,
            } => (index, scope, op, segment, fused),
        };
        let mut tensors = OpTensors::new();
        let desc = describe(scope, op, index, fused, &mut tensors)?;
        let selected = select(registry, target, &desc)?;
        let plan = selected.kernel.plan(&desc)?;
        f.visit(&PlannedOp {
            index,
            op,
            subgraph: scope.subgraph_index()?,
            segment,
            desc: &desc,
            selected,
            plan,
        })
    })
}

/// Describes operator `op` of the subgraph of `scope`, at `index` in the inlined graph (as the
/// fused operation `fused`, if set: see [`describe`]), selects its kernel and plans it, as
/// loading does: an error is the one loading returns for this operator. With `persist`, a buffer
/// aligned to [`ALIGN`] and at least as large as the persistent parameters, the kernel is
/// prepared in it too.
pub(crate) fn choose<'r>(
    registry: &Registry<'r>,
    target: Target,
    scope: &Scope<'_>,
    op: usize,
    index: usize,
    fused: Option<FusedComposite>,
    persist: Option<&mut [u8]>,
) -> Result<Choice<'r>> {
    let mut tensors = OpTensors::new();
    let desc = describe(scope, op, index, fused, &mut tensors)?;
    let selected = select(registry, target, &desc)?;
    let plan = selected.kernel.plan(&desc)?;
    if let Some(persist) = persist {
        // As loading: the planned size exactly, zeroed.
        let region = persist
            .get_mut(..plan.persistent)
            .ok_or_else(|| Error::new(ErrorCode::Unknown, Detail::None))?;
        region.fill(0);
        selected.kernel.prepare(&desc, region)?;
    }
    Ok(Choice {
        kernel: selected.kernel,
        backend: selected.backend,
        kind: selected.kind,
        plan,
    })
}
#[cfg(test)]
#[path = "graph_tests.rs"]
mod tests;
