//! Keyword spotting with the MLPerf Tiny keyword-spotting model, a depthwise separable
//! convolutional neural network (DS-CNN) in int8: 16 kHz audio samples in, keyword and score out.
//! `no_std`; every byte of dynamic memory comes from the allocator that the caller passes, as
//! nanoglia requires. Tested on the host.
//!
//! - [`Window`]: the last [`FRAMES`] frames of Mel-frequency cepstral coefficients (MFCC), and
//!   the peak of the audio that they cover;
//! - [`Classifier`]: the model loaded with nanoglia, the quantization of a window, the scores;
//! - [`Spotter`]: the MFCC frames of 16 kHz samples, the window, an inference every few frames.
//!
//! The model is `testdata/mlperf-tiny/kws_ref_model.tflite`, embedded at build time. It was
//! trained on one-second clips of the Speech Commands dataset, with the features of
//! `benchmark/training/keyword_spotting/get_dataset.py` in
//! [mlcommons/tiny](https://github.com/mlcommons/tiny): each clip divided by its largest sample,
//! then the MFCC of `tf.signal` ([`SAMPLE_RATE`], [`FRAME_LENGTH`], [`HOP_LENGTH`], 40 mel bands
//! from 20 Hz to 4000 Hz, [`COEFFICIENTS`] coefficients per frame).

#![no_std]

pub mod classifier;
pub mod spotter;
pub mod window;

pub use classifier::{Classifier, SetupError, model};
pub use spotter::Spotter;
pub use window::Window;

/// The sample rate of the audio, in Hz.
pub const SAMPLE_RATE: u32 = 16_000;

/// The number of samples in one MFCC frame (40 ms), under a Hann window.
pub const FRAME_LENGTH: usize = 640;

/// The number of samples between the starts of two frames (20 ms).
pub const HOP_LENGTH: usize = 320;

/// The number of frames in the input of the model: one second of audio, 16000 samples.
pub const FRAMES: usize = 49;

/// The number of MFCC coefficients per frame.
pub const COEFFICIENTS: usize = 10;

/// The classes of the model, in the order of its outputs: the order of the labels of the
/// `speech_commands` dataset of TensorFlow Datasets, which the training uses. `silence` is
/// background noise, `unknown` any other word.
pub const LABELS: [&str; 12] = [
    "down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes", "silence", "unknown",
];

/// The probability of each class of [`LABELS`], from the output of the model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scores {
    /// The probability of each class, in the order of [`LABELS`]: the softmax output of the
    /// model, dequantized.
    pub probabilities: [f32; LABELS.len()],
}

impl Scores {
    /// The index of the most probable class in [`LABELS`]: the first one if several have the
    /// same probability.
    pub fn best(&self) -> usize {
        (1..LABELS.len()).fold(0, |best, index| {
            if self.probabilities[index] > self.probabilities[best] {
                index
            } else {
                best
            }
        })
    }

    /// The label of the most probable class.
    pub fn keyword(&self) -> &'static str {
        LABELS[self.best()]
    }

    /// The probability of the most probable class.
    pub fn score(&self) -> f32 {
        self.probabilities[self.best()]
    }
}
