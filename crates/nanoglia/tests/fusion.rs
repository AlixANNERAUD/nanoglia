//! Composite operators and fused kernels: loading runs each `odml.scaled_dot_product_attention`
//! composite of the golden cases (`testdata/ops/composite_sdpa_*`) and of the language model
//! (`testdata/language-model`) with the fused kernel `rust/attention_f32`, and inlines them with
//! `LoadOptions::without_fusion` or with a registry that selects no fused kernel.
#![cfg(all(feature = "kernels", feature = "float"))]

use nanoglia::core::allocator_api2::alloc::Global;
use nanoglia::core::backend::Backend;
use nanoglia::{Encoding, Graph, LoadOptions, MemoryRequirements, ModelReport, Registry, Target};

mod common;

use common::{Aligned, InlineOnly, repo_root};

/// The attention cases, their composite operators and the operators of their decompositions: 19
/// for one query position, 21 for several. The decode case calls its decomposition twice. The
/// nested case calls it twice in the decomposition of another composite, which is inlined.
const CASES: [(&str, usize, usize); 8] = [
    ("composite_sdpa_decode_gqa_f32", 2, 2 * 19),
    ("composite_sdpa_prefill_f32", 1, 21),
    ("composite_sdpa_all_masked_f32", 1, 19),
    ("composite_sdpa_batched_f32", 1, 21),
    ("composite_sdpa_multi_head_f32", 1, 21),
    ("composite_sdpa_nested_f32", 2, 2 * 19),
    ("composite_sdpa_other_constants_f32", 1, 19),
    ("composite_sdpa_vector_mask_f32", 1, 21),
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
    let model = Aligned::read(&dir.join("model.tflite"));
    let inputs = (0..)
        .map(|i| dir.join(format!("input_{i}.bin")))
        .take_while(|path| path.exists())
        .map(|path| std::fs::read(path).unwrap())
        .collect();
    Case {
        model,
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
    for (name, _, inlined) in CASES {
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

#[cfg(feature = "op-stablehlo-composite")]
#[test]
fn each_attention_composite_runs_one_fused_kernel() {
    let registry = Registry::default();
    for (name, composites, _) in CASES {
        let case = case(name);
        let graph = load(&registry, &case, LoadOptions::new());
        assert_eq!(graph.operator_count(), composites, "{name}");
        assert!(
            kernels(&graph).iter().all(|&kernel| kernel == ATTENTION),
            "{name}"
        );
        assert_eq!(run(&graph, &case), case.output, "{name}");
        assert_sizes_agree(&registry, &case, LoadOptions::new(), &graph);
    }
}

#[cfg(feature = "op-stablehlo-composite")]
#[test]
fn the_language_model_fuses_its_two_attentions_and_needs_less_memory() {
    let model = Aligned::read(&repo_root().join("testdata/language-model/model.tflite"));
    let case = Case {
        model,
        inputs: vec![],
        output: vec![],
    };
    let inline_only = InlineOnly(Registry::default());
    let backends: [&dyn Backend; 1] = [&inline_only];
    let inline_only = Registry::new(&backends);
    let default = Registry::default();
    let fused = load(&default, &case, LoadOptions::new());
    let attentions = kernels(&fused).iter().filter(|&&k| k == ATTENTION).count();
    assert_eq!(attentions, 2);
    assert_sizes_agree(&default, &case, LoadOptions::new(), &fused);
    // Each decomposition has 19 operators.
    let ways = [
        (&default, LoadOptions::new().without_fusion()),
        (&inline_only, LoadOptions::new()),
    ];
    for (registry, options) in ways {
        let inlined = load(registry, &case, options);
        assert_eq!(inlined.operator_count(), fused.operator_count() + 2 * 18);
        assert!(!kernels(&inlined).contains(&ATTENTION));
        assert_sizes_agree(registry, &case, options, &inlined);
        let (fused, inlined) = (fused.memory_requirements(), inlined.memory_requirements());
        assert!(fused.context_bytes < inlined.context_bytes);
        assert!(fused.graph_bytes < inlined.graph_bytes);
    }
}

/// The report names the composite of a fused operator, and only of a fused one: the fused
/// operators run the attention kernel, and none is fused when the options forbid fusion or when
/// no backend selects a fused kernel.
#[cfg(feature = "op-stablehlo-composite")]
#[test]
fn a_report_names_each_fused_composite() {
    const NAME: &str = "odml.scaled_dot_product_attention";
    let default = Registry::default();
    let inline_only = InlineOnly(Registry::default());
    let backends: [&dyn Backend; 1] = [&inline_only];
    let inline_only = Registry::new(&backends);
    for (name, composites, inlined) in CASES {
        let case = case(name);
        let ways = [
            (&default, LoadOptions::new(), composites),
            (&default, LoadOptions::new().without_fusion(), 0),
            (&inline_only, LoadOptions::new(), 0),
        ];
        for (registry, options, expected) in ways {
            let mut fused = 0;
            let mut operators = 0;
            ModelReport::check_with_options(
                registry,
                &[case.model.bytes()],
                Encoding::Autodetect,
                Target::Auto,
                options,
                Global,
                |op| {
                    operators += 1;
                    let kernel = op.kernel().unwrap().name;
                    match op.fused_composite() {
                        Some(composite) => {
                            fused += 1;
                            assert_eq!(composite.name, NAME, "{name}");
                            assert_eq!(kernel, ATTENTION, "{name}");
                        }
                        None => assert_ne!(kernel, ATTENTION, "{name}"),
                    }
                },
            )
            .unwrap();
            assert_eq!(fused, expected, "{name}");
            assert_eq!(operators, if expected == 0 { inlined } else { composites });
        }
    }
}

#[test]
fn a_decomposition_that_the_matcher_refuses_is_inlined() {
    // The MUL of the key after its TRANSPOSE: the same operators, one step in another place.
    let case = case("composite_attention_unrecognized_f32");
    let registry = Registry::default();
    let inlined = load(&registry, &case, LoadOptions::new().without_fusion());
    let graph = load(&registry, &case, LoadOptions::new());
    assert_eq!(graph.operator_count(), 19);
    assert_eq!(kernels(&graph), kernels(&inlined));
    assert!(!kernels(&graph).contains(&ATTENTION));
    assert_eq!(run(&graph, &case), case.output);
    assert_sizes_agree(&registry, &case, LoadOptions::new(), &graph);
}
