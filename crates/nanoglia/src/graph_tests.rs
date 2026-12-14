//! Unit tests of the instance and segment tables, which loading builds for one instance only.

use super::*;
use crate::signature_models::{ABS, ADD, NEG, graph, model};
use nanoglia_core::{BuiltinOp as Op, DataType, OpCode::Builtin};

#[test]
fn operators_and_tensors_are_found_by_segment_and_instance() {
    let bytes = model(
        vec![
            graph(&["a", "b"], &[0], &[1], &[(ABS, &[0], &[1])]),
            graph(&["p", "q"], &[0], &[1], &[(ADD, &[0], &[1])]),
            graph(&["u", "v"], &[0], &[1], &[(NEG, &[0], &[1])]),
        ],
        vec![],
    );
    let source = Model::parse(&bytes).unwrap();
    let segments = [0, 1, 2].map(|i| Segment {
        start: i,
        op: 0,
        subgraph: i,
    });
    let instances = [(0, 0), (1, 2), (2, 4)].map(|(subgraph, base)| Instance { subgraph, base });
    let graph = GraphTensors {
        source: &source,
        entry: 0,
        instances: &instances,
        segments: &segments,
        locations: &[Location::Arena { offset: 0, len: 4 }; 6],
        model: &bytes,
    };
    for (index, op) in [Op::ABS, Op::ADD, Op::NEG].into_iter().enumerate() {
        assert_eq!(graph.opcode(index).unwrap(), Builtin(op));
    }
    for (raw, name) in ["a", "b", "p", "q", "u", "v"].into_iter().enumerate() {
        assert_eq!(graph.view(raw as i32, &[0; 4]).unwrap().name(), name);
    }
    let errors = [
        graph.opcode(3).unwrap_err(),
        graph.view(6, &[0; 4]).unwrap_err(),
    ];
    let expected = [
        Detail::IndexOutOfRange { index: 1 },
        Detail::MalformedModel { offset: 0 },
    ];
    assert_eq!(errors.map(|error| error.detail), expected);
    let outside = tensor_with_id(&source.subgraph(0).unwrap(), 9, 9).unwrap_err();
    assert_eq!(outside.detail, Detail::IndexOutOfRange { index: 9 });
}

#[test]
fn an_unaligned_constant_is_refused() {
    let bytes = [0u8; 12];
    let start = bytes.as_ptr().align_offset(4) + 1;
    let mut desc = NO_TENSOR;
    desc.index = 3;
    desc.dtype = DataType::F32;
    desc.data = Some(&bytes[start..start + 4]);
    let error = check_aligned(&desc).unwrap_err();
    assert_eq!(error.detail, Detail::Misaligned { tensor: 3 });
}

#[cfg(all(feature = "float", feature = "op-abs"))]
#[test]
fn a_model_with_a_tensor_that_no_operator_uses_loads() {
    let float32 = graph(&["a", "b", "c"], &[0], &[1], &[(ABS, &[0], &[1])]);
    let bytes = model(vec![float32], vec![]);
    let alloc = nanoglia_core::allocator_api2::alloc::Global;
    assert!(Graph::load_in(&[&bytes], Encoding::TensorFlowLite, Target::Auto, alloc).is_ok());
}

/// The rules that merge an input and an output of an operator, on models of `[4]` float32
/// tensors whose every operator runs a kernel that declares its first input and output as an
/// in-place pair.
mod in_place {
    use super::*;
    use crate::signature_models::{Tensor, graph_with, model_with};
    use nanoglia_core::allocator_api2::alloc::Global;
    use nanoglia_core::backend::{Backend, FnKernel};

    static DECLARES: FnKernel = FnKernel {
        name: "test/declares-in-place",
        plan: |_| Ok(KernelPlan::new(0, 0).with_in_place(0, 0)),
        prepare: |_, _| Ok(()),
        eval: |_| Ok(()),
    };

    struct Declaring;

    impl Backend for Declaring {
        fn name(&self) -> &'static str {
            "declaring"
        }

        fn select<'s>(&'s self, _op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel> {
            Some(&DECLARES)
        }
    }

    const BACKENDS: [&dyn Backend; 1] = [&Declaring];

    fn load<'m>(bytes: &'m [u8], options: LoadOptions<'_>) -> Graph<'m, Global> {
        let registry = Registry::new(&BACKENDS);
        let encoding = Encoding::TensorFlowLite;
        Graph::load_with_options(&registry, &[bytes], encoding, Target::Auto, options, Global)
            .unwrap()
    }

    /// The offset and length of each tensor in the arena; `None` for a tensor elsewhere.
    fn places<A: Allocator>(graph: &Graph<'_, A>) -> Vec<Option<(u32, u32)>> {
        (0..graph.locations.len as i32)
            .map(|t| match graph.location(t) {
                Location::Arena { offset, len } => Some((offset, len)),
                _ => None,
            })
            .collect()
    }

    /// The granted pair of each operator.
    fn granted<A: Allocator>(graph: &Graph<'_, A>) -> Vec<Option<InPlace>> {
        graph.ops().iter().map(OpEntry::in_place).collect()
    }

    const PAIR: Option<InPlace> = Some(InPlace {
        input: 0,
        output: 0,
    });

    const fn tensor(name: &str) -> Tensor<'_> {
        (name, &[4], 0)
    }

    #[test]
    fn a_chain_of_three_takes_the_memory_of_its_input() {
        let tensors = [tensor("a"), tensor("b"), tensor("c"), tensor("d")];
        let operators = [
            (ABS, &[0][..], &[1][..]),
            (NEG, &[1], &[2]),
            (ABS, &[2], &[3]),
        ];
        let bytes = model_with(vec![graph_with(&tensors, &[0], &[3], &operators, &[])], &[]);
        let graph = load(&bytes, LoadOptions::new());
        assert_eq!(places(&graph), vec![Some((0, 16)); 4]);
        assert_eq!(granted(&graph), vec![PAIR; 3]);
        assert_eq!(graph.context_bytes(), 16);

        // Without in place: two tensors alive at each operator, and no pair granted.
        let graph = load(&bytes, LoadOptions::new().without_in_place());
        assert_eq!(granted(&graph), vec![None; 3]);
        assert_eq!(graph.context_bytes(), 32);

        // A pinned input keeps its memory: only the two later operators merge.
        let graph = load(&bytes, LoadOptions::new().with_pinned_inputs(&[0]));
        assert_eq!(granted(&graph), vec![None, PAIR, PAIR]);
        let places = places(&graph);
        assert_ne!(places[0], places[1]);
        assert_eq!([places[2], places[3]], [places[1]; 2]);
    }

    #[test]
    fn an_input_read_again_later_keeps_its_memory() {
        let tensors = [tensor("a"), tensor("b"), tensor("c")];
        let operators = [(ABS, &[0][..], &[1][..]), (ADD, &[0, 1], &[2])];
        let bytes = model_with(vec![graph_with(&tensors, &[0], &[2], &operators, &[])], &[]);
        let graph = load(&bytes, LoadOptions::new());
        // `a` is read by both operators: only the second one, its last reader, takes it.
        assert_eq!(granted(&graph), vec![None, PAIR]);
        let places = places(&graph);
        assert_ne!(places[0], places[1]);
        assert_eq!(places[2], places[0]);
    }

    #[test]
    fn a_graph_output_keeps_its_memory() {
        let tensors = [tensor("a"), tensor("b"), tensor("c")];
        let operators = [(ABS, &[0][..], &[1][..]), (NEG, &[1], &[2])];
        let bytes = model_with(
            vec![graph_with(&tensors, &[0], &[1, 2], &operators, &[])],
            &[],
        );
        let graph = load(&bytes, LoadOptions::new());
        assert_eq!(granted(&graph), vec![PAIR, None]);
        let places = places(&graph);
        assert_eq!(places[1], places[0]);
        assert_ne!(places[2], places[1]);
    }

    #[test]
    fn a_constant_input_is_not_merged() {
        let tensors = [("k", &[4][..], 1), tensor("a"), tensor("b"), tensor("c")];
        let operators = [(ADD, &[0, 1][..], &[2][..]), (NEG, &[2], &[3])];
        let bytes = model_with(
            vec![graph_with(&tensors, &[1], &[3], &operators, &[])],
            &[[1.0; 4]],
        );
        let graph = load(&bytes, LoadOptions::new());
        assert_eq!(granted(&graph), vec![None, PAIR]);
        let places = places(&graph);
        assert_eq!(places[0], None);
        assert_eq!(places[3], places[2]);
    }

    #[test]
    fn an_input_at_two_positions_is_not_merged() {
        let tensors = [tensor("a"), tensor("b")];
        let bytes = model_with(
            vec![graph_with(
                &tensors,
                &[0],
                &[1],
                &[(ADD, &[0, 0], &[1])],
                &[],
            )],
            &[],
        );
        let graph = load(&bytes, LoadOptions::new());
        assert_eq!(granted(&graph), vec![None]);
        let places = places(&graph);
        assert_ne!(places[0], places[1]);
    }

    #[test]
    fn tensors_of_different_sizes_are_not_merged() {
        let tensors = [tensor("a"), ("b", &[8], 0)];
        let bytes = model_with(
            vec![graph_with(&tensors, &[0], &[1], &[(ABS, &[0], &[1])], &[])],
            &[],
        );
        let graph = load(&bytes, LoadOptions::new());
        assert_eq!(granted(&graph), vec![None]);
        assert_eq!(graph.context_bytes(), 48);
    }

    #[test]
    fn tensors_without_elements_are_not_merged() {
        let tensors = [("a", &[0][..], 0), ("b", &[0], 0)];
        let bytes = model_with(
            vec![graph_with(&tensors, &[0], &[1], &[(ABS, &[0], &[1])], &[])],
            &[],
        );
        let graph = load(&bytes, LoadOptions::new());
        assert_eq!(granted(&graph), vec![None]);
        assert_eq!(places(&graph), vec![Some((0, 0)); 2]);
        assert_eq!(graph.context_bytes(), 0);
    }

    /// A kernel that declares one pair while the memory is planned, and another one when the
    /// graph is filled: loading fails instead of giving a kernel two views of the same memory.
    #[test]
    fn a_plan_that_changes_while_loading_is_refused() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static CHANGING: FnKernel = FnKernel {
            name: "test/changing",
            // Sizing, then the memory plan, then filling the graph block.
            plan: |_| {
                let plan = KernelPlan::new(0, 0);
                Ok(match CALLS.fetch_add(1, Ordering::Relaxed) {
                    1 => plan.with_in_place(0, 0),
                    _ => plan.with_in_place(1, 0),
                })
            },
            prepare: |_, _| Ok(()),
            eval: |_| Ok(()),
        };
        struct Changing;
        impl Backend for Changing {
            fn name(&self) -> &'static str {
                "changing"
            }
            fn select<'s>(&'s self, _op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel> {
                Some(&CHANGING)
            }
        }
        let tensors = [tensor("a"), tensor("b"), tensor("c")];
        let bytes = model_with(
            vec![graph_with(
                &tensors,
                &[0, 1],
                &[2],
                &[(ADD, &[0, 1], &[2])],
                &[],
            )],
            &[],
        );
        let backends: [&dyn Backend; 1] = [&Changing];
        let registry = Registry::new(&backends);
        let error = Graph::load_with(
            &registry,
            &[&bytes],
            Encoding::TensorFlowLite,
            Target::Auto,
            Global,
        )
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::Unknown);
        assert_eq!(CALLS.load(Ordering::Relaxed), 3);
    }
}

/// Fusion of composite operators, with the matcher of the unit tests: a decomposition subgraph
/// named `test.fused` is a fused operation.
mod fusion {
    use super::*;
    use crate::signature_models::flatbuffer::{id, s};
    use crate::signature_models::{COMPOSITE, Fields, Tensor, graph_with, model_with};
    use nanoglia_core::allocator_api2::alloc::Global;
    use nanoglia_core::backend::{Backend, FnKernel};

    static FUSED: FnKernel = FnKernel {
        name: "test/fused",
        plan: |_| Ok(KernelPlan::new(0, 0)),
        prepare: |_, _| Ok(()),
        eval: |_| Ok(()),
    };

    static PLAIN: FnKernel = FnKernel {
        name: "test/plain",
        plan: |_| Ok(KernelPlan::new(0, 0)),
        prepare: |_, _| Ok(()),
        eval: |_| Ok(()),
    };

    /// Selects `FUSED` for a fused composite operator if its field is `true`, and `PLAIN` for
    /// every other operator.
    struct Fusing(bool);

    impl Backend for Fusing {
        fn name(&self) -> &'static str {
            "fusing"
        }

        fn select<'s>(&'s self, op: &OpDesc<'_, '_>) -> Option<&'s dyn Kernel> {
            match op.options {
                OpOptions::FusedComposite { .. } => self.0.then_some(&FUSED as &dyn Kernel),
                _ => Some(&PLAIN),
            }
        }
    }

    const FUSING: [&dyn Backend; 1] = [&Fusing(true)];
    const INLINING: [&dyn Backend; 1] = [&Fusing(false)];

    fn load<'m>(
        bytes: &'m [u8],
        fusing: bool,
        options: LoadOptions<'_>,
    ) -> Result<Graph<'m, Global>> {
        let registry = Registry::new(if fusing { &FUSING } else { &INLINING });
        let encoding = Encoding::TensorFlowLite;
        Graph::load_with_options(&registry, &[bytes], encoding, Target::Auto, options, Global)
    }

    fn kernels(graph: &Graph<'_, Global>) -> Vec<&'static str> {
        (0..graph.operator_count())
            .map(|i| graph.kernel_name(i).unwrap())
            .collect()
    }

    fn named(mut subgraph: Fields, name: &str) -> Fields {
        subgraph.push((id::subgraph::NAME, s(name)));
        subgraph
    }

    /// An entry subgraph of `calls` chained composite operators that call subgraph 1.
    fn calls(calls: usize) -> Fields {
        let names: Vec<String> = (0..=calls).map(|i| format!("x{i}")).collect();
        let tensors: Vec<Tensor> = names.iter().map(|n| (n.as_str(), &[4][..], 0)).collect();
        let ids: Vec<[i32; 2]> = (0..calls as i32).map(|i| [i, i + 1]).collect();
        let ops: Vec<_> = ids.iter().map(|p| (COMPOSITE, &p[..1], &p[1..])).collect();
        let composites: Vec<(usize, i32)> = (0..calls).map(|i| (i, 1)).collect();
        graph_with(&tensors, &[0], &[calls as i32], &ops, &composites)
    }

    /// A decomposition `test.fused` of two `ABS` operators and `tensors` tensors: each call
    /// takes `1 + 2 + tensors` units of the inlining budget.
    fn decomposition(tensors: usize) -> Fields {
        let names: Vec<String> = (0..tensors).map(|i| format!("t{i}")).collect();
        let tensors: Vec<Tensor> = names.iter().map(|n| (n.as_str(), &[4][..], 0)).collect();
        let ops = [(ABS, &[0][..], &[2][..]), (ABS, &[2], &[1])];
        named(graph_with(&tensors, &[0], &[1], &ops, &[]), "test.fused")
    }

    #[test]
    fn a_recognized_decomposition_runs_as_one_operator() {
        let bytes = model_with(vec![calls(3), decomposition(3)], &[]);
        let graph = load(&bytes, true, LoadOptions::new()).unwrap();
        assert_eq!(kernels(&graph), ["test/fused"; 3]);
        // The decomposition is inlined without fusion, or when no backend has a fused kernel.
        let inlined = load(&bytes, true, LoadOptions::new().without_fusion()).unwrap();
        assert_eq!(kernels(&inlined), ["test/plain"; 6]);
        let inlined = load(&bytes, false, LoadOptions::new()).unwrap();
        assert_eq!(kernels(&inlined), ["test/plain"; 6]);
    }

    #[test]
    fn a_decomposition_that_holds_a_composite_is_inlined() {
        // Subgraph 1 calls subgraph 2. Both are named `test.fused`, but only subgraph 2 is
        // recognized: subgraph 1 is inlined, and the composite operator in it runs fused.
        let outer = named(
            graph_with(
                &[("p", &[4], 0), ("q", &[4], 0)],
                &[0],
                &[1],
                &[(COMPOSITE, &[0], &[1])],
                &[(0, 2)],
            ),
            "test.fused",
        );
        let bytes = model_with(vec![calls(1), outer, decomposition(3)], &[]);
        let graph = load(&bytes, true, LoadOptions::new()).unwrap();
        assert_eq!(kernels(&graph), ["test/fused"]);
    }

    #[test]
    fn fusion_takes_the_budget_of_inlining() {
        // Each call takes 1 + 2 + 1000 = 1003 units of the 65535 of the budget: 65 calls fit,
        // 66 do not. Fusion refuses what inlining refuses.
        let fit = model_with(vec![calls(65), decomposition(1000)], &[]);
        assert_eq!(
            load(&fit, true, LoadOptions::new())
                .unwrap()
                .operator_count(),
            65
        );
        let inlined = load(&fit, true, LoadOptions::new().without_fusion()).unwrap();
        assert_eq!(inlined.operator_count(), 130);
        let over = model_with(vec![calls(66), decomposition(1000)], &[]);
        let unsupported = Error::unsupported(Detail::UnsupportedStructure);
        for options in [LoadOptions::new(), LoadOptions::new().without_fusion()] {
            assert_eq!(load(&over, true, options).err(), Some(unsupported));
        }
    }
}
