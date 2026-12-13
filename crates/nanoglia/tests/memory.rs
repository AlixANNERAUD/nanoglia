//! Checks the memory contract: every byte comes from the caller's allocator, a graph makes one
//! allocation, a context one, `compute` none, and a static arena works without any heap.

use core::alloc::Layout;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicUsize, Ordering};
use nanoglia::core::allocator_api2::alloc::{AllocError, Allocator, Global};
use nanoglia::{Arena, Encoding, Graph, MemoryRequirements, Target};

mod common;
mod signature_models;

#[derive(Default)]
struct Counting {
    allocations: AtomicUsize,
    live_bytes: AtomicUsize,
}

// SAFETY: forwards to the global allocator.
unsafe impl Allocator for Counting {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.allocations.fetch_add(1, Ordering::SeqCst);
        self.live_bytes.fetch_add(layout.size(), Ordering::SeqCst);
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
