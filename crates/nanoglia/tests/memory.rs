//! Checks the memory contract: every byte comes from the caller's allocator, a graph makes one
//! allocation, a context one, `compute` none, and a static arena works without any heap.

use core::alloc::Layout;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicUsize, Ordering};
use nanoglia::core::allocator_api2::alloc::{AllocError, Allocator, Global};
use nanoglia::core::backend::{Backend, EvalCtx, FnKernel, Kernel, KernelPlan};
use nanoglia::core::{Detail, ErrorCode, OpDesc, Result};
use nanoglia::{Arena, Encoding, Graph, MemoryRequirements, ModelReport, Registry, Target};
use std::sync::Mutex;

mod common;
mod signature_models;

#[derive(Default)]
struct Counting {
    allocations: AtomicUsize,
    live_bytes: AtomicUsize,
    largest_allocation: AtomicUsize,
}

// SAFETY: forwards to the global allocator.
unsafe impl Allocator for Counting {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.allocations.fetch_add(1, Ordering::SeqCst);
        self.live_bytes.fetch_add(layout.size(), Ordering::SeqCst);
        self.largest_allocation
            .fetch_max(layout.size(), Ordering::SeqCst);
        Global.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        self.live_bytes.fetch_sub(layout.size(), Ordering::SeqCst);
        // SAFETY: allocated by `Global` with this layout in `allocate`.
        unsafe { Global.deallocate(ptr, layout) }
    }
}

fn kws() -> common::Aligned {
    let path = common::repo_root().join("testdata/mlperf-tiny/kws_ref_model.tflite");
    common::Aligned::read(&path)
}

#[test]
fn one_allocation_per_graph_and_context_none_in_compute() {
    let model = kws();
    let counting = Counting::default();
    let graph = Graph::load_in(
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        &counting,
    )
    .unwrap();
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 1);
    assert_eq!(
        counting.live_bytes.load(Ordering::SeqCst),
        graph.graph_bytes()
    );

    let mut ctx = graph.init_execution_context_in(&counting).unwrap();
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 2);

    ctx.input_mut(0)
        .unwrap()
        .as_mut_slice::<i8>()
        .unwrap()
        .fill(3);
    ctx.compute().unwrap();
    ctx.compute().unwrap();
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 2);
    assert_eq!(
        counting.live_bytes.load(Ordering::SeqCst),
        graph.graph_bytes() + graph.context_bytes()
    );

    drop(ctx);
    drop(graph);
    assert_eq!(counting.live_bytes.load(Ordering::SeqCst), 0);
}

// The models with signatures are float32.
#[cfg(feature = "float")]
#[test]
fn a_signature_keeps_one_allocation_per_graph_and_context() {
    use nanoglia::{LoadOptions, Registry};

    let model = common::Aligned::copy(&signature_models::two_signatures());
    let counting = Counting::default();
    let graph = Graph::load_with_options(
        &Registry::default(),
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        LoadOptions::new().with_signature("prefill"),
        &counting,
    )
    .unwrap();
    assert_eq!(graph.signature_key(), Some("prefill"));
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 1);

    let mut ctx = graph.init_execution_context_in(&counting).unwrap();
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 2);
    ctx.input_mut(0)
        .unwrap()
        .as_mut_slice::<f32>()
        .unwrap()
        .fill(3.0);
    ctx.compute().unwrap();
    assert_eq!(
        ctx.output_by_name("logits")
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        [-3.0; 4]
    );
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 2);

    drop(ctx);
    drop(graph);
    assert_eq!(counting.live_bytes.load(Ordering::SeqCst), 0);
}

#[cfg(feature = "float")]
#[test]
fn a_composite_keeps_one_allocation_per_graph_and_context() {
    use signature_models::{ABS, COMPOSITE, NEG, graph_with, model_with};

    // y = ABS(COMPOSITE(x)), the composite computing NEG twice in its decomposition.
    let entry = graph_with(
        &[("x", &[4], 0), ("h", &[4], 0), ("y", &[4], 0)],
        &[0],
        &[2],
        &[(COMPOSITE, &[0], &[1]), (ABS, &[1], &[2])],
        &[(0, 1)],
    );
    let decomposition = graph_with(
        &[("a", &[4], 0), ("b", &[4], 0), ("c", &[4], 0)],
        &[0],
        &[2],
        &[(NEG, &[0], &[1]), (NEG, &[1], &[2])],
        &[],
    );
    let model = common::Aligned::copy(&model_with(vec![entry, decomposition], &[]));
    let counting = Counting::default();
    let graph = Graph::load_in(
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        &counting,
    )
    .unwrap();
    assert_eq!(graph.operator_count(), 3);
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 1);

    let mut ctx = graph.init_execution_context_in(&counting).unwrap();
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 2);
    ctx.input_mut(0)
        .unwrap()
        .as_mut_slice::<f32>()
        .unwrap()
        .copy_from_slice(&[-1.0, 2.0, -3.0, 4.0]);
    ctx.compute().unwrap();
    assert_eq!(
        ctx.output(0).unwrap().as_slice::<f32>().unwrap(),
        [1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 2);

    drop(ctx);
    drop(graph);
    assert_eq!(counting.live_bytes.load(Ordering::SeqCst), 0);
}

#[test]
fn static_arena_without_heap() {
    let model = kws();
    let mut memory = vec![0u8; 256 * 1024];
    let arena = Arena::new(&mut memory);
    let graph =
        Graph::load_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, &arena).unwrap();
    let mut ctx = graph.init_execution_context_in(&arena).unwrap();
    ctx.input_mut(0)
        .unwrap()
        .as_mut_slice::<i8>()
        .unwrap()
        .fill(-7);
    ctx.compute().unwrap();
    let out = ctx.output(0).unwrap();
    assert_eq!(out.as_slice::<i8>().unwrap().len(), 12);
    println!(
        "kws: graph {} B, context {} B, arena used {} B",
        graph.graph_bytes(),
        graph.context_bytes(),
        arena.used()
    );
}

#[test]
fn too_small_arena_is_an_error() {
    let model = kws();
    let mut memory = vec![0u8; 512];
    let arena = Arena::new(&mut memory);
    let err =
        Graph::load_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, &arena).unwrap_err();
    assert_eq!(err.code, nanoglia::ErrorCode::TooLarge);
}

#[test]
fn several_contexts_share_one_graph() {
    let model = kws();
    let graph =
        Graph::load_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, Global).unwrap();
    let mut a = graph.init_execution_context_in(Global).unwrap();
    let mut b = graph.init_execution_context_in(Global).unwrap();
    a.input_mut(0)
        .unwrap()
        .as_mut_slice::<i8>()
        .unwrap()
        .fill(10);
    b.input_mut(0)
        .unwrap()
        .as_mut_slice::<i8>()
        .unwrap()
        .fill(10);
    a.compute().unwrap();
    b.compute().unwrap();
    assert_eq!(a.output(0).unwrap().bytes(), b.output(0).unwrap().bytes());
}

fn mlperf(name: &str) -> common::Aligned {
    let path = common::repo_root().join(format!("testdata/mlperf-tiny/{name}.tflite"));
    common::Aligned::read(&path)
}

const MLPERF: &[&str] = &[
    "kws_ref_model",
    "vww_96_int8",
    "pretrainedResnet_quant",
    "ad01_int8",
];

#[test]
fn requirements_match_the_loaded_graph() {
    for name in MLPERF {
        let model = mlperf(name);
        let needs = MemoryRequirements::compute_in(
            &[model.bytes()],
            Encoding::Autodetect,
            Target::Auto,
            Global,
        )
        .unwrap();
        let graph =
            Graph::load_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, Global).unwrap();
        assert_eq!(graph.memory_requirements(), needs, "{name}");
        println!(
            "{name}: graph {} B, context {} B, arena for one context {} B",
            needs.graph_bytes,
            needs.context_bytes,
            needs.arena_bytes(1)
        );
    }
}

#[test]
fn requirements_only_borrow_working_memory() {
    let model = kws();
    let counting = Counting::default();
    MemoryRequirements::compute_in(
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        &counting,
    )
    .unwrap();
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 1);
    assert_eq!(counting.live_bytes.load(Ordering::SeqCst), 0);
}

/// The bytes that `MemoryRequirements::compute_in` takes for the working memory of the planner.
fn working_bytes(model: &common::Aligned) -> usize {
    let counting = Counting::default();
    MemoryRequirements::compute_in(
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        &counting,
    )
    .unwrap();
    counting.largest_allocation.load(Ordering::SeqCst)
}

// The graph block does not hold the working memory of the planner and the prepared parameters
// side by side: they share their bytes. The sizes before the change were measured on a 64-bit
// target at commit `3b1405e`.
#[cfg(target_pointer_width = "64")]
#[test]
fn the_graph_block_is_smaller_by_the_working_memory() {
    let before = [
        ("kws_ref_model", 7712),
        ("vww_96_int8", 29520),
        ("pretrainedResnet_quant", 6192),
        ("ad01_int8", 16288),
    ];
    for (name, before) in before {
        let model = mlperf(name);
        let working = working_bytes(&model);
        let graph =
            Graph::load_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, Global).unwrap();
        // The parameters are larger than the working memory of these models, so the working
        // memory takes no bytes of its own.
        // The saving is the working memory, up to the rounding of the start of the tail.
        let saved = before - graph.graph_bytes();
        assert!(
            saved.abs_diff(working) < 16,
            "{name}: saved {saved}, working {working}"
        );
    }
}

/// Loads `model` into a buffer of exactly the reported size of the graph block. `None` for a
/// model that does not load with the default options. Otherwise whether the working memory of
/// the planner is larger than the prepared parameters.
fn load_into_the_reported_size(model: &common::Aligned) -> Option<bool> {
    let report = ModelReport::check_in(
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        Global,
        |_| {},
    );
    let memory = report.ok()?.memory.ok()?;
    let needs = MemoryRequirements::compute_in(
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        Global,
    )
    .unwrap();
    assert_eq!(needs, memory.requirements());
    // The size of the graph block, in a buffer that is aligned.
    let size = needs.graph_bytes;
    let mut buffer = vec![0u8; size + 16];
    let offset = buffer.as_ptr().align_offset(16);
    let arena = Arena::new(&mut buffer[offset..offset + size]);
    let graph =
        Graph::load_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, &arena).unwrap();
    assert_eq!(arena.used(), size);
    assert_eq!(graph.graph_bytes(), size);
    // The block holds the larger of the working memory and the prepared parameters.
    let working = working_bytes(model);
    assert!(size >= working);
    Some(working > memory.persistent_bytes)
}

#[test]
fn a_buffer_of_the_reported_size_holds_the_graph() {
    let mut models = vec![
        mlperf("kws_ref_model"),
        mlperf("vww_96_int8"),
        mlperf("pretrainedResnet_quant"),
        mlperf("ad01_int8"),
        common::Aligned::read(&common::repo_root().join("testdata/language-model/model.tflite")),
    ];
    // The single-operator models have few parameters: the working memory is the larger.
    let operators = common::repo_root().join("testdata/ops");
    let mut cases: Vec<_> = std::fs::read_dir(operators)
        .unwrap()
        .map(|entry| entry.unwrap().path().join("model.tflite"))
        .collect();
    cases.sort();
    models.extend(cases.iter().map(|path| common::Aligned::read(path)));

    let (mut loaded, mut working_larger) = (0, 0);
    for model in &models {
        if let Some(larger) = load_into_the_reported_size(model) {
            loaded += 1;
            working_larger += usize::from(larger);
        }
    }
    // A build without some operator features loads fewer models (314 in the int8-only build).
    assert!(
        loaded > models.len() / 2,
        "{loaded} of {} models loaded",
        models.len()
    );
    assert!(working_larger > 0, "no model has more working memory");
}

#[test]
fn arena_of_the_required_size_is_enough_at_any_alignment() {
    for name in MLPERF {
        let model = mlperf(name);
        let needs = MemoryRequirements::compute_in(
            &[model.bytes()],
            Encoding::Autodetect,
            Target::Auto,
            Global,
        )
        .unwrap();
        for contexts in [1, 2] {
            let size = needs.arena_bytes(contexts);
            let mut memory = vec![0u8; size + 16];
            for skew in 0..16 {
                let arena = Arena::new(&mut memory[skew..skew + size]);
                let graph =
                    Graph::load_in(&[model.bytes()], Encoding::Autodetect, Target::Auto, &arena)
                        .unwrap_or_else(|e| panic!("{name}, skew {skew}: {e}"));
                let mut first = graph.init_execution_context_in(&arena).unwrap();
                if contexts == 2 {
                    let _second = graph.init_execution_context_in(&arena).unwrap();
                }
                first.compute().unwrap();
            }
        }
    }
}

#[test]
fn arena_bytes_saturates_instead_of_overflowing() {
    let huge = MemoryRequirements {
        graph_bytes: usize::MAX - 3,
        context_bytes: usize::MAX / 2,
    };
    assert_eq!(huge.arena_bytes(0), usize::MAX);
    assert_eq!(huge.arena_bytes(3), usize::MAX);
    let small = MemoryRequirements {
        graph_bytes: 10,
        context_bytes: 20,
    };
    assert_eq!(small.arena_bytes(2), 15 + 16 + 2 * 32);
}

#[cfg(feature = "alloc")]
#[test]
fn owning_contexts_use_only_the_supplied_allocators_and_release_every_block() {
    use nanoglia::core::Block;
    use nanoglia::{GraphExecutionContext, OwnedGraph};
    use std::sync::Arc;

    let source = kws();
    let counting = Counting::default();
    let mut model = Block::new_zeroed(source.bytes().len(), &counting).unwrap();
    model.as_mut_slice().copy_from_slice(source.bytes());
    let graph =
        Arc::new(OwnedGraph::load_in(model, Encoding::Autodetect, Target::Cpu, &counting).unwrap());
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 2);
    let mut ctx = GraphExecutionContext::new_in(graph.clone(), &counting).unwrap();
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 3);
    drop(graph);
    for value in [1, -3, 7] {
        ctx.input_mut(0)
            .unwrap()
            .as_mut_slice::<i8>()
            .unwrap()
            .fill(value);
        ctx.compute().unwrap();
        assert!(!ctx.output(0).unwrap().bytes().is_empty());
    }
    assert_eq!(counting.allocations.load(Ordering::SeqCst), 3);
    drop(ctx);
    assert_eq!(counting.live_bytes.load(Ordering::SeqCst), 0);
}

#[test]
fn invalid_owned_model_releases_its_allocation() {
    use nanoglia::OwnedGraph;
    use nanoglia::core::Block;
    let counting = Counting::default();
    let model = Block::new_zeroed(32, &counting).unwrap();
    assert!(OwnedGraph::load_in(model, Encoding::Autodetect, Target::Cpu, &counting).is_err());
    assert_eq!(counting.live_bytes.load(Ordering::SeqCst), 0);
}

/// A default kernel that checks, before it prepares, that its parameter region is zeroed, as the
/// contract of `Kernel::prepare` says.
struct ZeroChecked(&'static dyn Kernel);

impl Kernel for ZeroChecked {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn plan(&self, op: &OpDesc<'_, '_>) -> Result<KernelPlan> {
        self.0.plan(op)
    }

    fn prepare(&self, op: &OpDesc<'_, '_>, persist: &mut [u8]) -> Result<()> {
        assert!(
            persist.iter().all(|&byte| byte == 0),
            "operator {}: the parameters of {} are not zeroed",
            op.index,
            self.0.name()
        );
        self.0.prepare(op, persist)
    }

    fn eval(&self, ctx: &mut EvalCtx<'_, '_>) -> Result<()> {
        self.0.eval(ctx)
    }
}

/// A backend that lends the kernels of the default registry, each wrapped in `ZeroChecked`. It
/// lends the same wrapper each time for one kernel, as loading selects twice.
#[derive(Default)]
struct ZeroChecking {
    kernels: Mutex<Vec<(usize, &'static ZeroChecked)>>,
}

impl Backend for ZeroChecking {
    fn name(&self) -> &'static str {
        "test"
    }

    fn select<'s>(&'s self, op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel> {
        let inner = Registry::default()
            .backends()
            .iter()
            .find_map(|backend| backend.select(op))?;
        let key = inner as *const dyn Kernel as *const () as usize;
        let mut kernels = self.kernels.lock().unwrap();
        if let Some(&(_, kernel)) = kernels.iter().find(|(known, _)| *known == key) {
            return Some(kernel);
        }
        let kernel: &'static ZeroChecked = Box::leak(Box::new(ZeroChecked(inner)));
        kernels.push((key, kernel));
        Some(kernel)
    }
}

// The parameters of the first operator start on the intervals of the planner, which the planner
// wrote: loading must zero these bytes before it prepares a kernel.
#[test]
fn the_parameters_are_zeroed_over_the_working_memory() {
    let backend = ZeroChecking::default();
    let backends: [&dyn Backend; 1] = [&backend];
    let registry = Registry::new(&backends);
    let mut models: Vec<_> = MLPERF.iter().map(|name| mlperf(name)).collect();
    // The language model needs the float kernels.
    if cfg!(feature = "float") {
        models.push(common::Aligned::read(
            &common::repo_root().join("testdata/language-model/model.tflite"),
        ));
    }
    for model in &models {
        let graph = Graph::load_with(
            &registry,
            &[model.bytes()],
            Encoding::Autodetect,
            Target::Auto,
            Global,
        )
        .unwrap();
        assert!(graph.graph_bytes() > 0);
    }
}

/// How many times `GROWING` planned.
static GROWING_PLANS: AtomicUsize = AtomicUsize::new(0);

/// A kernel that breaks the contract of `plan`: the first plan, which sizes the graph block, asks
/// for 16 bytes of parameters, and the next ones ask for more than the whole block.
static GROWING: FnKernel = FnKernel {
    name: "test/growing",
    plan: |_| {
        let persistent = match GROWING_PLANS.fetch_add(1, Ordering::SeqCst) {
            0 => 16,
            _ => 1 << 20,
        };
        Ok(KernelPlan::new(persistent, 0))
    },
    prepare: |_, _| panic!("prepared past the parameters that the block holds"),
    eval: |_| Ok(()),
};

/// A backend that lends `GROWING` for operator 0 and the default kernels for the others.
struct Growing;

impl Backend for Growing {
    fn name(&self) -> &'static str {
        "test"
    }

    fn select<'s>(&'s self, op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel> {
        if op.index == 0 {
            return Some(&GROWING);
        }
        Registry::default()
            .backends()
            .iter()
            .find_map(|backend| backend.select(op))
    }
}

// The bytes after the prepared parameters can belong to the working memory, which loading does
// not zero there: a kernel must not get them, even when the block is long enough.
#[test]
fn a_kernel_that_plans_more_parameters_when_it_prepares_is_refused() {
    let model = mlperf("kws_ref_model");
    let backends: [&dyn Backend; 1] = [&Growing];
    let registry = Registry::new(&backends);
    let error = Graph::load_with(
        &registry,
        &[model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        Global,
    )
    .unwrap_err();
    assert_eq!(
        (error.code, error.detail),
        (ErrorCode::Unknown, Detail::None)
    );
    assert!(GROWING_PLANS.load(Ordering::SeqCst) > 1);
}
