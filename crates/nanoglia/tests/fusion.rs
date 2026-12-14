//! Composite operators and fused kernels: the two ways to inline every composite operator,
//! `LoadOptions::without_fusion` and a registry that selects no fused kernel, on the golden cases
//! of `odml.scaled_dot_product_attention` (`testdata/ops/composite_sdpa_*`).
#![cfg(all(feature = "kernels", feature = "float"))]

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::core::backend::Backend;
use nanoglia::{Encoding, Graph, LoadOptions, MemoryRequirements, ModelReport, Registry, Target};

mod common;

use common::{Aligned, InlineOnly, repo_root};

/// The attention cases, and the operators of their decompositions: 19 for one query position,
/// 21 for several. The decode case calls its decomposition twice.
const CASES: [(&str, usize); 3] = [
    ("composite_sdpa_decode_gqa_f32", 2 * 19),
    ("composite_sdpa_prefill_f32", 21),
    ("composite_sdpa_all_masked_f32", 19),
];

/// The name of the fused attention kernel.
const ATTENTION: &str = "rust/attention_f32";

/// The model, the inputs and the expected output of a golden case.
struct Case {
    model: Aligned,
    inputs: Vec<Vec<u8>>,
    output: Vec<u8>,
}

fn case(name: &str) -> Case {
    let dir = repo_root().join("testdata/ops").join(name);
    let inputs = (0..)
        .map(|i| dir.join(format!("input_{i}.bin")))
        .take_while(|path| path.exists())
        .map(|path| std::fs::read(path).unwrap())
        .collect();
    Case {
        model: Aligned::read(&dir.join("model.tflite")),
        inputs,
        output: std::fs::read(dir.join("output_0.bin")).unwrap(),
    }
}

fn load<'m>(
    registry: &Registry<'m>,
    case: &'m Case,
    options: LoadOptions<'_>,
) -> Graph<'m, Global> {
    Graph::load_with_options(
        registry,
        &[case.model.bytes()],
        Encoding::Autodetect,
        Target::Auto,
        options,
        Global,
    )
    .unwrap()
}

/// The bytes of the output of `graph` on the inputs of `case`.
fn run(graph: &Graph<'_, Global>, case: &Case) -> Vec<u8> {
    let mut ctx = graph.init_execution_context_in(Global).unwrap();
    for (i, input) in case.inputs.iter().enumerate() {
        ctx.set_input(i, input).unwrap();
    }
    ctx.compute().unwrap();
    ctx.output(0).unwrap().bytes().to_vec()
}

/// The kernel of each operator of `graph`.
fn kernels(graph: &Graph<'_, Global>) -> Vec<&'static str> {
    (0..graph.operator_count())
        .map(|i| graph.kernel_name(i).unwrap())
        .collect()
}

/// Checks that sizing and checking `case` with `registry` and `options` agree with `graph`, the
/// graph loaded with them: the walks of loading, sizing and checking make the same choices.
fn assert_sizes_agree(
    registry: &Registry<'_>,
    case: &Case,
    options: LoadOptions<'_>,
    graph: &Graph<'_, Global>,
) {
    let bytes = [case.model.bytes()];
    let (encoding, target) = (Encoding::Autodetect, Target::Auto);
    let needs = MemoryRequirements::compute_with_options(
        registry, &bytes, encoding, target, options, Global,
    );
    assert_eq!(needs, Ok(graph.memory_requirements()));
    let report = ModelReport::check_with_options(
        registry,
        &bytes,
        encoding,
        target,
        options,
        Global,
        |_| {},
    )
    .unwrap();
    assert_eq!(report.operators, graph.operator_count());
    assert_eq!(report.unsupported, 0);
    let memory = report.memory.unwrap().requirements();
    assert_eq!(memory, graph.memory_requirements());
}

#[test]
fn fusion_is_allowed_by_default() {
    assert!(!LoadOptions::new().forbid_fusion);
    assert!(LoadOptions::new().without_fusion().forbid_fusion);
}

#[test]
fn without_fusion_every_composite_is_inlined() {
    let default = Registry::default();
    let inline_only = InlineOnly(Registry::default());
    let backends: [&dyn Backend; 1] = [&inline_only];
    let inline_only = Registry::new(&backends);
    let ways = [
        (&default, LoadOptions::new().without_fusion()),
        (&inline_only, LoadOptions::new()),
    ];
    for (name, inlined) in CASES {
        let case = case(name);
        for (registry, options) in ways {
            let graph = load(registry, &case, options);
            assert_eq!(graph.operator_count(), inlined, "{name}");
            assert!(!kernels(&graph).contains(&ATTENTION), "{name}");
            assert_eq!(run(&graph, &case), case.output, "{name}");
            assert_sizes_agree(registry, &case, options, &graph);
        }
    }
}
