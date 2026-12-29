//! The kernel-backend interface: how a backend claims an operator and runs it.
//!
//! A [`Backend`] looks at each operator of a graph and, if it can run it, hands back a [`Kernel`]
//! borrowed from itself. The interpreter keeps that reference (`&dyn Kernel`, two words) in its
//! graph block without allocating, so the graph borrows the backend: a kernel can reach the state
//! of its backend (a driver handle, accelerator buffers, counters...) through `&self`, without
//! globals. A stateless kernel is a [`FnKernel`]: three plain functions, usually in a `static`.
//!
//! Lifecycle of a kernel, per operator:
//!
//! 1. `plan(op)` reports how many bytes of persistent parameters and of scratch memory it needs.
//! 2. `prepare(op, persist)` writes its parameters (shapes, multipliers...) into `persist`,
//!    a zeroed, [`crate::ALIGN`]-aligned buffer of exactly the planned size. After this, the
//!    kernel never looks at the model again.
//! 3. `eval(ctx)` computes the outputs from the inputs, the parameters and the scratch buffer.
//!    It must not allocate.

use crate::pod::{Pod, cast_slice, cast_slice_mut};
use crate::{OpDesc, Result};

/// Where a backend computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum BackendKind {
    /// Kernels running on the CPU (possibly with SIMD/DSP instructions).
    Cpu,
    /// A neural accelerator (NPU), used through delegate operators.
    Npu,
}

/// A source of kernels.
///
/// A graph borrows the backends of its registry for as long as it lives. While loading, it calls
/// [`Self::select`] and [`Kernel::plan`] several times per operator (to size the graph block, to
/// plan the memory, to fill the block), so `select` must return the same kernel and `plan` the
/// same plan for the same operator.
pub trait Backend: Sync {
    /// Short name, used in error details and diagnostics.
    fn name(&self) -> &'static str;

    /// Where the backend computes.
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    /// Returns a kernel able to run `op`, or `None` if this backend does not support it
    /// (operator, types, shapes or options). The kernel is borrowed from the backend, so it can
    /// use the backend's state; a stateless one is usually a `static` [`FnKernel`].
    fn select<'s>(&'s self, op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel>;
}

/// A pair of an input and an output of an operator that may share memory.
///
/// A kernel declares it in [`KernelPlan::in_place`]. Both numbers are positions in operator
/// order, as in [`EvalCtx::inputs`] and [`EvalCtx::outputs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InPlace {
    /// Position of the input whose memory the output may take.
    pub input: usize,
    /// Position of the output that may take the memory of the input.
    pub output: usize,
}

/// Memory needs of a prepared kernel.
///
/// Build it with [`KernelPlan::new`]. The struct is `#[non_exhaustive]`, so a later version can
/// add a field without breaking a backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct KernelPlan {
    /// Bytes of persistent parameters, written once by `prepare`.
    pub persistent: usize,
    /// Bytes of scratch memory needed during `eval`; the scratch buffer is shared by all
    /// operators and its contents are undefined on entry.
    pub scratch: usize,
    /// A pair of an input and an output that the memory planner may merge. The kernel must write
    /// the same output bytes with and without the merge.
    ///
    /// The planner merges the pair only if the input is not a constant of the model, is not read
    /// after the operator, is at no other input position of the operator, and has the same number
    /// of bytes as the output, more than zero. It ignores the declaration otherwise.
    pub in_place: Option<InPlace>,
}

impl KernelPlan {
    /// A plan with `persistent` bytes of parameters, `scratch` bytes of scratch memory and no
    /// in-place pair.
    pub const fn new(persistent: usize, scratch: usize) -> Self {
        Self {
            persistent,
            scratch,
            in_place: None,
        }
    }

    /// Returns this plan with the declaration that output `output` may take the memory of input
    /// `input`.
    ///
    /// The kernel must write the same output bytes with and without the merge. When the planner
    /// merges the pair, [`EvalCtx::in_place`] holds it and `eval` finds the bytes of the input in
    /// the output.
    ///
    /// ```
    /// use nanoglia_core::backend::{InPlace, KernelPlan};
    ///
    /// let plan = KernelPlan::new(16, 0).with_in_place(0, 0);
    /// assert_eq!(plan.persistent, 16);
    /// assert_eq!(plan.scratch, 0);
    /// assert_eq!(plan.in_place, Some(InPlace { input: 0, output: 0 }));
    /// assert_eq!(KernelPlan::new(16, 0).in_place, None);
    /// ```
    pub const fn with_in_place(mut self, input: usize, output: usize) -> Self {
        self.in_place = Some(InPlace { input, output });
        self
    }
}

/// A kernel: what prepares and runs one operator.
///
/// The interpreter calls [`Self::plan`] and [`Self::prepare`] for each operator while loading the
/// graph, then [`Self::eval`] at every inference, possibly from several execution contexts at the
/// same time (hence `Sync`). The parameters of an operator live in the persistent buffer
/// `prepare` writes; `&self` is shared by every operator the kernel runs.
pub trait Kernel: Sync {
    /// Name, for diagnostics (for example `"cmsis-nn/conv2d_s8"`).
    fn name(&self) -> &'static str;

    /// Reports how many bytes of persistent parameters and of scratch memory `op` needs.
    fn plan(&self, op: &OpDesc<'_, '_>) -> Result<KernelPlan>;

    /// Writes the persistent parameters of `op` into `persist`: zeroed, [`crate::ALIGN`]-aligned
    /// and of exactly the planned size. After this, the kernel never looks at the model again.
    fn prepare(&self, op: &OpDesc<'_, '_>, persist: &mut [u8]) -> Result<()>;

    /// Computes the outputs from the inputs, the parameters and the scratch buffer. Must not
    /// allocate.
    fn eval(&self, ctx: &mut EvalCtx<'_, '_>) -> Result<()>;
}

impl core::fmt::Debug for dyn Kernel + '_ {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Kernel")
            .field("name", &self.name())
            .finish()
    }
}

/// Plans the memory of a kernel for an operator.
pub type PlanFn = fn(&OpDesc<'_, '_>) -> Result<KernelPlan>;
/// Writes the persistent parameters of a kernel for an operator.
pub type PrepareFn = fn(&OpDesc<'_, '_>, &mut [u8]) -> Result<()>;
/// Runs a prepared kernel.
pub type EvalFn = fn(&mut EvalCtx<'_, '_>) -> Result<()>;

/// A stateless [`Kernel`] made of plain functions, usually a `static`.
///
/// ```
/// use nanoglia_core::backend::{EvalCtx, FnKernel, KernelPlan};
/// use nanoglia_core::{Detail, Error};
///
/// /// Copies its input to its output.
/// static COPY: FnKernel = FnKernel {
///     name: "example/copy",
///     plan: |_| Ok(KernelPlan::default()),
///     prepare: |_, _| Ok(()),
///     eval: copy,
/// };
///
/// fn copy(ctx: &mut EvalCtx<'_, '_>) -> Result<(), Error> {
///     let input = ctx.inputs.first().copied().unwrap_or_default();
///     let output = ctx.output(0);
///     if output.len() != input.len() {
///         return Err(Error::invalid_argument(Detail::None));
///     }
///     output.copy_from_slice(input);
///     Ok(())
/// }
/// ```
#[derive(Debug)]
pub struct FnKernel {
    /// Name, for diagnostics (for example `"cmsis-nn/conv2d_s8"`).
    pub name: &'static str,
    /// See [`PlanFn`].
    pub plan: PlanFn,
    /// See [`PrepareFn`].
    pub prepare: PrepareFn,
    /// See [`EvalFn`].
    pub eval: EvalFn,
}

impl Kernel for FnKernel {
    #[inline]
    fn name(&self) -> &'static str {
        self.name
    }

    #[inline]
    fn plan(&self, op: &OpDesc<'_, '_>) -> Result<KernelPlan> {
        (self.plan)(op)
    }

    #[inline]
    fn prepare(&self, op: &OpDesc<'_, '_>, persist: &mut [u8]) -> Result<()> {
        (self.prepare)(op, persist)
    }

    #[inline]
    fn eval(&self, ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
        (self.eval)(ctx)
    }
}

/// The buffers an operator runs on.
///
/// Inputs and outputs are in operator order. An omitted optional input is an empty slice.
/// Constant inputs point into the model; the others point into the context's arena. Every
/// buffer is aligned to [`crate::ALIGN`] except constants, whose alignment the interpreter has
/// checked for the types the kernel declared in `plan`... in practice the TFLite converter aligns
/// them to 16 bytes and the interpreter rejects misaligned models.
pub struct EvalCtx<'c, 'd> {
    /// Input tensors.
    pub inputs: &'c [&'d [u8]],
    /// Output tensors.
    pub outputs: &'c mut [&'d mut [u8]],
    /// Persistent parameters written by `prepare`.
    pub persist: &'d [u8],
    /// Shared scratch memory of the planned size.
    pub scratch: &'d mut [u8],
    /// The pair of an input and an output that the planner merged, if any.
    ///
    /// When it holds a value, `inputs[input]` is an empty slice and `outputs[output]` holds the
    /// bytes of that input when `eval` starts. The executor sets it only when the planner merged
    /// the pair declared in [`KernelPlan::in_place`].
    pub in_place: Option<InPlace>,
}

impl EvalCtx<'_, '_> {
    /// Input `i` as bytes (empty if omitted or out of range).
    pub fn input(&self, i: usize) -> &[u8] {
        self.inputs.get(i).copied().unwrap_or(&[])
    }

    /// Input `i` as a typed slice.
    pub fn input_as<T: Pod>(&self, i: usize) -> Result<&[T]> {
        cast_slice(self.input(i))
    }

    /// Output `i` as bytes (empty if out of range).
    pub fn output(&mut self, i: usize) -> &mut [u8] {
        match self.outputs.get_mut(i) {
            Some(out) => out,
            None => &mut [],
        }
    }

    /// Returns `true` if output `output` holds the bytes of an input when `eval` starts, that
    /// is, if the planner merged that output with an input.
    ///
    /// ```
    /// use nanoglia_core::backend::{EvalCtx, InPlace};
    ///
    /// let mut scratch = [];
    /// let mut buffer = [1u8, 2, 3, 4];
    /// let mut outputs: [&mut [u8]; 1] = [&mut buffer];
    /// let ctx = EvalCtx {
    ///     inputs: &[&[]],
    ///     outputs: &mut outputs,
    ///     persist: &[],
    ///     scratch: &mut scratch,
    ///     in_place: Some(InPlace { input: 0, output: 0 }),
    /// };
    /// assert!(ctx.shares_input(0));
    /// assert!(!ctx.shares_input(1));
    /// ```
    pub fn shares_input(&self, output: usize) -> bool {
        matches!(self.in_place, Some(pair) if pair.output == output)
    }

    /// Output `i` as a typed slice.
    pub fn output_as<T: Pod>(&mut self, i: usize) -> Result<&mut [T]> {
        cast_slice_mut(self.output(i))
    }
}

#[cfg(test)]
mod tests {
    use super::{EvalCtx, InPlace, KernelPlan};

    #[test]
    fn a_plan_declares_an_in_place_pair() {
        let plan = KernelPlan::new(8, 4);
        assert_eq!(plan.in_place, None);
        let plan = plan.with_in_place(1, 0);
        assert_eq!((plan.persistent, plan.scratch), (8, 4));
        assert_eq!(
            plan.in_place,
            Some(InPlace {
                input: 1,
                output: 0
            })
        );
    }

    #[test]
    fn only_the_merged_output_shares_an_input() {
        let mut scratch = [];
        let mut first = [0u8; 4];
        let mut second = [0u8; 4];
        let mut outputs: [&mut [u8]; 2] = [&mut first, &mut second];
        let mut ctx = EvalCtx {
            inputs: &[&[]],
            outputs: &mut outputs,
            persist: &[],
            scratch: &mut scratch,
            in_place: None,
        };
        assert!(!ctx.shares_input(0));
        ctx.in_place = Some(InPlace {
            input: 0,
            output: 1,
        });
        assert!(!ctx.shares_input(0));
        assert!(ctx.shares_input(1));
    }
}
