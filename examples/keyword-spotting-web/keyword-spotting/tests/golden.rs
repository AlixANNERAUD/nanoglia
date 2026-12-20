//! The inference part alone, against the golden case of the model: the int8 inputs of
//! `testdata/mlperf-tiny/golden/kws_ref_model` must give the int8 outputs that LiteRT's
//! reference kernels computed, byte for byte.

use nanoglia::Arena;
use nanoglia_example_keyword_spotting::Classifier;
use nanoglia_example_keyword_spotting::classifier::{INPUT_LENGTH, Quantization};

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../testdata/mlperf-tiny/golden/kws_ref_model"
);

#[test]
fn the_classifier_gives_the_outputs_of_litert() {
    let mut memory = vec![0; 32 * 1024];
    let arena = Arena::new(&mut memory);
    let mut classifier = Classifier::new_in(&arena).unwrap();

    // The quantization of `case.json`, which the classifier reads from the model.
    assert_eq!(
        classifier.input_quantization(),
        Quantization {
            scale: 0.584_702_9,
            zero_point: 83
        }
    );
    assert_eq!(
        classifier.output_quantization(),
        Quantization {
            scale: 0.003_906_25,
            zero_point: -128
        }
    );

    for sample in 0..3 {
        let directory = format!("{GOLDEN}/sample_{sample}");
        let input = std::fs::read(format!("{directory}/input_0.bin")).unwrap();
        let expected = std::fs::read(format!("{directory}/output_0.bin")).unwrap();
        let input: [i8; INPUT_LENGTH] = core::array::from_fn(|index| input[index] as i8);
        let output = classifier.run(&input).unwrap();
        assert_eq!(
            output.map(|value| value as u8).as_slice(),
            expected,
            "{directory}"
        );
    }
}
