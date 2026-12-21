//! The sliding window of the last [`FRAMES`] MFCC frames, and its normalization.
//!
//! The training divided each one-second clip by its largest sample (`wav_decoder /
//! tf.reduce_max(wav_decoder)` in `get_dataset.py`). A gain `g` on the audio multiplies each mel
//! energy by `g` and adds `ln g` to each logarithm. The discrete cosine transform (DCT) of
//! `tf.signal.mfccs_from_log_mel_spectrograms` (scaled by `1 / sqrt(2 * 40)`) turns this constant
//! into `sqrt(2 * 40) * ln g` on the first coefficient, and into nothing on the others. So the
//! window keeps the frames of the audio as it comes, and the largest sample of each frame. When
//! the model needs the features, it subtracts `sqrt(2 * 40) * ln(peak)` from the first
//! coefficient of each frame, with `peak` the largest sample of the last second: the features of
//! the divided clip, without computing the 49 frames again. The two differ only where a mel
//! energy is close to the `1e-6` added before the logarithm, far below the noise of a microphone.

use crate::{COEFFICIENTS, FRAMES};

/// The change of the first coefficient for a gain of `e` on the audio: `sqrt(2 * 40)`, for
/// the 40 mel bands.
const FIRST_COEFFICIENT_PER_LOG_GAIN: f32 = 8.944_272;

/// The smallest peak, as a fraction of full scale: one step of 16-bit audio. It keeps the
/// logarithm finite on digital silence, where the training would have divided by zero.
const MINIMUM_PEAK: f32 = 1.0 / 32768.0;

/// The last [`FRAMES`] MFCC frames of the audio, and the largest sample of each.
#[derive(Clone, Debug)]
pub struct Window {
    frames: [[f32; COEFFICIENTS]; FRAMES],
    peaks: [f32; FRAMES],
    /// The position of the next frame in `frames` and `peaks`.
    next: usize,
    /// The number of frames pushed, up to [`FRAMES`].
    len: usize,
}

impl Default for Window {
    fn default() -> Self {
        Self::new()
    }
}

impl Window {
    /// An empty window.
    pub const fn new() -> Self {
        Self {
            frames: [[0.0; COEFFICIENTS]; FRAMES],
            peaks: [0.0; FRAMES],
            next: 0,
            len: 0,
        }
    }

    /// Adds the MFCC coefficients of the newest frame, computed on the audio as it comes, and
    /// the largest sample of that frame as a fraction of full scale (`sample / 32768` for
    /// 16-bit audio). Drops the oldest frame once the window is full.
    pub fn push(&mut self, coefficients: [f32; COEFFICIENTS], peak: f32) {
        self.frames[self.next] = coefficients;
        self.peaks[self.next] = peak;
        self.next = (self.next + 1) % FRAMES;
        self.len = (self.len + 1).min(FRAMES);
    }

    /// Whether the window holds [`FRAMES`] frames: one second of audio.
    pub fn is_full(&self) -> bool {
        self.len == FRAMES
    }

    /// Empties the window.
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// The largest sample of the frames in the window, as a fraction of full scale, and at
    /// least one step of 16-bit audio.
    pub fn peak(&self) -> f32 {
        self.peaks[..self.len]
            .iter()
            .fold(MINIMUM_PEAK, |peak, &sample| peak.max(sample))
    }

    /// The features of the model: the frames from the oldest to the newest, normalized as if
    /// the audio of the window had been divided by its largest sample. Missing frames are zeros
    /// and come first.
    pub fn features(&self) -> [[f32; COEFFICIENTS]; FRAMES] {
        let shift = FIRST_COEFFICIENT_PER_LOG_GAIN * libm::logf(self.peak());
        let mut features = [[0.0; COEFFICIENTS]; FRAMES];
        let oldest = if self.is_full() { self.next } else { 0 };
        let missing = FRAMES - self.len;
        for (index, feature) in features[missing..].iter_mut().enumerate() {
            *feature = self.frames[(oldest + index) % FRAMES];
            feature[0] -= shift;
        }
        features
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(value: f32) -> [f32; COEFFICIENTS] {
        [value; COEFFICIENTS]
    }

    #[test]
    fn features_go_from_the_oldest_frame_to_the_newest() {
        let mut window = Window::new();
        for index in 0..FRAMES + 3 {
            assert_eq!(window.is_full(), index >= FRAMES);
            window.push(frame(index as f32), 1.0);
        }
        let features = window.features();
        for (index, feature) in features.iter().enumerate() {
            // A peak of 1 shifts nothing.
            assert_eq!(*feature, frame((index + 3) as f32));
        }
    }

    #[test]
    fn missing_frames_are_zeros_before_the_others() {
        let mut window = Window::new();
        window.push(frame(5.0), 1.0);
        window.push(frame(6.0), 1.0);
        let features = window.features();
        assert!(features[..FRAMES - 2].iter().all(|f| *f == frame(0.0)));
        assert_eq!(features[FRAMES - 2], frame(5.0));
        assert_eq!(features[FRAMES - 1], frame(6.0));
    }

    #[test]
    fn the_peak_shifts_the_first_coefficient_only() {
        let mut window = Window::new();
        for index in 0..FRAMES {
            // The largest sample is 0.25, in the frame of index 7.
            window.push(frame(1.0), if index == 7 { 0.25 } else { 0.125 });
        }
        assert_eq!(window.peak(), 0.25);
        let shift = FIRST_COEFFICIENT_PER_LOG_GAIN * libm::logf(0.25);
        for feature in window.features() {
            assert_eq!(feature[0], 1.0 - shift);
            assert!(feature[1..].iter().all(|&value| value == 1.0));
        }
        // The frame of the peak leaves the window: the next peak is 0.125.
        for _ in 0..8 {
            window.push(frame(1.0), 0.125);
        }
        assert_eq!(window.peak(), 0.125);
    }

    #[test]
    fn digital_silence_has_a_finite_peak() {
        let mut window = Window::new();
        for _ in 0..FRAMES {
            window.push(frame(0.0), 0.0);
        }
        assert_eq!(window.peak(), MINIMUM_PEAK);
        assert!(window.features().iter().flatten().all(|v| v.is_finite()));
        window.clear();
        assert!(!window.is_full());
    }

    #[test]
    fn the_constant_is_the_square_root_of_twice_the_mel_bands() {
        assert!((FIRST_COEFFICIENT_PER_LOG_GAIN - libm::sqrtf(80.0)).abs() < 1e-6);
    }
}
