//! Loading the decode export of `tools/llm-export` with its caches as states, and running it
//! one token at a time.
//!
//! The export has one signature, `decode`: the inputs `tokens` (int32, one value),
//! `input_pos` (int32, one value), `mask` (float32, one value per position of the caches) and
//! the caches `kv_cache_...`; the outputs `logits` (float32, one value per token) and the caches
//! of the same names. Each cache input and its output become one state, updated in place: the
//! application never copies a cache.

use nanoglia::{
    Allocator, DataType, Encoding, Error, GraphExecutionContext, GraphHandle, LoadOptions,
    MemoryRequirements, Registry, StatePair, Target,
};

/// The largest number of caches: two per layer, for 16 layers.
pub const MAX_STATES: usize = 32;

/// The prefix of the names of the cache inputs and outputs.
const CACHE_PREFIX: &str = "kv_cache_";

/// The caches of a model: each input named `kv_cache_...` and the output of the same name.
#[derive(Clone, Copy, Debug)]
pub struct States {
    pairs: [StatePair; MAX_STATES],
    len: usize,
}

impl States {
    /// The pairs, in the order of the inputs.
    pub fn as_slice(&self) -> &[StatePair] {
        &self.pairs[..self.len]
    }

    /// The options that load the model with these states, in place.
    pub fn options(&self) -> LoadOptions<'_> {
        LoadOptions::new().with_states(self.as_slice())
    }
}

/// Why the model cannot run.
#[derive(Clone, Copy, Debug)]
pub enum SetupError {
    /// nanoglia refuses the model (an operator without a kernel, a malformed file...).
    Model(Error),
    /// The model has no input named `kv_cache_...`.
    NoCaches,
    /// The model has more than [`MAX_STATES`] caches.
    TooManyStates,
    /// The graph was loaded without states: its caches would not keep the text between steps.
    NoStates,
    /// The model has no input or output of this name, or not of the type or size of the
    /// decode export.
    Tensor(&'static str),
    /// The graph and one execution context need `needed` bytes, more than the `available`
    /// bytes of memory.
    Memory {
        /// `MemoryRequirements::arena_bytes(1)` with the caches as states.
        needed: usize,
        /// The bytes given to nanoglia.
        available: usize,
    },
}

impl core::fmt::Display for SetupError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Model(error) => write!(f, "nanoglia refuses the model: {error}"),
            Self::NoCaches => write!(f, "the model has no cache input `kv_cache_...`"),
            Self::TooManyStates => write!(f, "the model has more than {MAX_STATES} caches"),
            Self::NoStates => write!(f, "the graph was loaded without its caches as states"),
            Self::Tensor(name) => write!(
                f,
                "the model has no input or output `{name}` of the type and size of the decode export"
            ),
            Self::Memory { needed, available } => write!(
                f,
                "the graph and one execution context need {needed} bytes of RAM, \
                 the firmware has {available}"
            ),
        }
    }
}

impl From<Error> for SetupError {
    fn from(error: Error) -> Self {
        Self::Model(error)
    }
}

/// Finds the caches of `model`: loads it once without options, in `alloc`, and frees it.
pub fn find_states<A: Allocator>(model: &[u8], alloc: A) -> Result<States, SetupError> {
    let graph = nanoglia::Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, alloc)?;
    let mut states = States {
        pairs: [StatePair {
            input: 0,
            output: 0,
        }; MAX_STATES],
        len: 0,
    };
    for (input, desc) in graph.inputs().enumerate() {
        if !desc.name.starts_with(CACHE_PREFIX) {
            continue;
        }
        let output = graph
            .output_index(desc.name)
            .map_err(|_| SetupError::Tensor("kv_cache_..."))?;
        let slot = states
            .pairs
            .get_mut(states.len)
            .ok_or(SetupError::TooManyStates)?;
        *slot = StatePair { input, output };
        states.len += 1;
    }
    if states.len == 0 {
        return Err(SetupError::NoCaches);
    }
    Ok(states)
}

/// What [`load`] returns: the graph and the memory it needs.
pub struct Loaded<'m, A: Allocator> {
    /// The graph, with the caches as states in place.
    pub graph: nanoglia::Graph<'m, A>,
    /// The memory of the graph and of each execution context.
    pub requirements: MemoryRequirements,
    /// The bytes of the states, part of each execution context.
    pub state_bytes: usize,
}

/// Loads `model` with its caches as states in place, in `alloc`, which holds `available` bytes
/// (the capacity of an `Arena`). Checks first that the graph and one execution context fit,
/// with the memory planner's working memory taken from `alloc` and freed.
pub fn load<'m, A: Allocator + Copy>(
    model: &'m [u8],
    alloc: A,
    available: usize,
) -> Result<Loaded<'m, A>, SetupError> {
    let states = find_states(model, alloc)?;
    let registry = Registry::default();
    let requirements = MemoryRequirements::compute_with_options(
        &registry,
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        states.options(),
        alloc,
    )?;
    let needed = requirements.arena_bytes(1);
    if needed > available {
        return Err(SetupError::Memory { needed, available });
    }
    let graph = nanoglia::Graph::load_with_options(
        &registry,
        &[model],
        Encoding::Autodetect,
        Target::Auto,
        states.options(),
        alloc,
    )?;
    let state_bytes = graph.states().map(|state| state.bytes).sum();
    Ok(Loaded {
        graph,
        requirements,
        state_bytes,
    })
}

/// The decode signature of a graph and one execution context, which holds the caches.
pub struct Decoder<G: GraphHandle, B: Allocator> {
    context: GraphExecutionContext<G, B>,
    tokens: usize,
    position: usize,
    mask: usize,
    logits: usize,
    length: usize,
    vocabulary: usize,
}

/// The index of the input `name`, which must be of type `dtype` with `elements` elements, or
/// any number of elements if `elements` is `None`; and its number of elements.
fn tensor(
    desc: Result<nanoglia::TensorDesc<'_>, Error>,
    name: &'static str,
    dtype: DataType,
    elements: Option<usize>,
) -> Result<usize, SetupError> {
    let desc = desc.map_err(|_| SetupError::Tensor(name))?;
    let count = desc.dims.num_elements().ok_or(SetupError::Tensor(name))?;
    if desc.dtype != dtype || elements.is_some_and(|elements| elements != count) || count == 0 {
        return Err(SetupError::Tensor(name));
    }
    Ok(count)
}

impl<G: GraphHandle, B: Allocator> Decoder<G, B> {
    /// Checks the inputs and outputs of the decode export, and that `graph` has states, at most
    /// [`MAX_STATES`], then creates the execution context in `alloc`.
    pub fn new(graph: G, alloc: B) -> Result<Self, SetupError> {
        let g = graph.graph();
        match g.states().count() {
            0 => return Err(SetupError::NoStates),
            // `reset` zeroes at most this many states.
            count if count > MAX_STATES => return Err(SetupError::TooManyStates),
            _ => {}
        }
        let index = |name: &'static str| g.input_index(name).map_err(|_| SetupError::Tensor(name));
        let (tokens, position, mask) = (index("tokens")?, index("input_pos")?, index("mask")?);
        let logits = g
            .output_index("logits")
            .map_err(|_| SetupError::Tensor("logits"))?;
        tensor(g.input(tokens), "tokens", DataType::I32, Some(1))?;
        tensor(g.input(position), "input_pos", DataType::I32, Some(1))?;
        let length = tensor(g.input(mask), "mask", DataType::F32, None)?;
        let vocabulary = tensor(g.output(logits), "logits", DataType::F32, None)?;
        let context = GraphExecutionContext::new_in(graph, alloc)?;
        Ok(Self {
            context,
            tokens,
            position,
            mask,
            logits,
            length,
            vocabulary,
        })
    }

    /// The number of positions of the caches: the longest text, prompt included.
    pub fn cache_length(&self) -> usize {
        self.length
    }

    /// The number of tokens of the model, the size of its logits.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The execution context, which holds the caches in its states.
    pub fn context(&self) -> &GraphExecutionContext<G, B> {
        &self.context
    }

    /// Writes zeros into every state, as in a new execution context: the caches of a new text.
    pub fn reset(&mut self) -> Result<(), Error> {
        let mut inputs = [0; MAX_STATES];
        let mut count = 0;
        for (slot, state) in inputs.iter_mut().zip(self.context.graph().states()) {
            *slot = state.input;
            count += 1;
        }
        for &input in &inputs[..count] {
            self.context.input_mut(input)?.bytes_mut().fill(0);
        }
        Ok(())
    }

    /// Runs one step: `token` at `position`, which sees the positions from 0 to `position` of
    /// the caches. Returns the token with the largest logit (the first one if several have it,
    /// as NumPy's `argmax`).
    pub fn step(&mut self, token: u32, position: usize) -> Result<u32, Error> {
        let at = i32::try_from(position).unwrap_or(i32::MAX);
        let token = i32::try_from(token).unwrap_or(i32::MAX);
        // Every input, at every step: the memory plan may reuse the memory of an input once the
        // operators have read it.
        self.context.set_input(self.tokens, &token.to_le_bytes())?;
        self.context.set_input(self.position, &at.to_le_bytes())?;
        let mut mask = self.context.input_mut(self.mask)?;
        for (i, value) in mask.as_mut_slice::<f32>()?.iter_mut().enumerate() {
            *value = if i <= position {
                0.0
            } else {
                f32::NEG_INFINITY
            };
        }
        self.context.compute()?;
        let logits = self.context.output(self.logits)?;
        let logits = logits.as_slice::<f32>()?;
        let mut best = 0;
        for (i, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = i;
            }
        }
        Ok(best as u32)
    }
}
