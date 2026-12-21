//! From 16 kHz samples to keywords: the MFCC frames, the window, an inference every few frames.

use nanoaudio_analysis::KeywordSpottingMfcc;
use nanoglia::{Allocator, Error};

use crate::{Classifier, HOP_LENGTH, SAMPLE_RATE, Scores, SetupError, Window};

/// Keyword spotting on a stream of 16 kHz, mono, 16-bit samples.
///
/// [`push`](Self::push) computes the MFCC frames that new samples complete, with
/// `nanoaudio-analysis`. Once the window holds one second of audio, [`is_due`](Self::is_due)
/// says when [`classify`](Self::classify) runs the model: every
/// [`with_stride`](Self::with_stride) frames.
pub struct Spotter<A: Allocator + Clone> {
    classifier: Classifier<A>,
    window: Window,
    mfcc: KeywordSpottingMfcc,
    /// The largest sample of the current hop and of the previous one: a frame covers both.
    hop_peak: i16,
    previous_peak: i16,
    /// The samples of the current hop.
    hop_len: usize,
    stride: usize,
    /// The frames pushed since the last inference.
    since: usize,
}

impl<A: Allocator + Clone> Spotter<A> {
    /// Loads the model in `alloc` ([`Classifier::new_in`]). The stride is one frame: an
    /// inference for each new frame.
    pub fn new_in(alloc: A) -> Result<Self, SetupError> {
        Ok(Self {
            classifier: Classifier::new_in(alloc)?,
            window: Window::new(),
            mfcc: KeywordSpottingMfcc::new(SAMPLE_RATE),
            hop_peak: i16::MIN,
            previous_peak: i16::MIN,
            hop_len: 0,
            stride: 1,
            since: 0,
        })
    }

    /// Runs the model every `stride` frames (of 20 ms) instead of every frame; at least 1.
    pub fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride.max(1);
        self
    }

    /// The window of the last [`FRAMES`](crate::FRAMES) frames.
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Adds samples, of any length. Returns the number of MFCC frames that they complete: the
    /// first one after [`FRAME_LENGTH`](crate::FRAME_LENGTH) samples, then one per
    /// [`HOP_LENGTH`] samples.
    pub fn push(&mut self, samples: &[i16]) -> usize {
        let mut frames = 0;
        for &sample in samples {
            // The training divided each clip by its largest sample, not by its largest
            // magnitude (`tf.reduce_max`).
            self.hop_peak = self.hop_peak.max(sample);
            self.hop_len += 1;
            // A frame ends with a hop: its samples are those of this hop and of the previous.
            if let Some(coefficients) = self.mfcc.push(f32::from(sample) / 32768.0) {
                let peak = self.hop_peak.max(self.previous_peak);
                self.window.push(*coefficients, f32::from(peak) / 32768.0);
                self.since = self.since.saturating_add(1);
                frames += 1;
            }
            if self.hop_len == HOP_LENGTH {
                self.previous_peak = self.hop_peak;
                self.hop_peak = i16::MIN;
                self.hop_len = 0;
            }
        }
        frames
    }

    /// Whether the window holds [`FRAMES`](crate::FRAMES) frames and the stride has passed
    /// since the last inference.
    pub fn is_due(&self) -> bool {
        self.window.is_full() && self.since >= self.stride
    }

    /// Runs the model on the window ([`Classifier::classify`]). Returns `None`, without running
    /// the model, while the window does not hold [`FRAMES`](crate::FRAMES) frames.
    pub fn classify(&mut self) -> Result<Option<Scores>, Error> {
        if !self.window.is_full() {
            return Ok(None);
        }
        self.since = 0;
        self.classifier.classify(&self.window)
    }

    /// Forgets the audio: the next frame starts with the next sample.
    pub fn clear(&mut self) {
        self.window.clear();
        self.mfcc.reset();
        self.hop_peak = i16::MIN;
        self.previous_peak = i16::MIN;
        self.hop_len = 0;
        self.since = 0;
    }
}
