//! The page of the keyword-spotting example, for `wasm32-unknown-unknown`.
//!
//! The browser loads this module twice. In the audio worklet, `forward` receives the microphone
//! at 16 kHz from `nanoaudio-web` and posts it to the page in blocks of one hop, 320 samples,
//! with the time of the audio context. On the page, `start` gives each block to a `Spotter`: the
//! MFCC frames, then an inference every [`STRIDE`] frames. It calls a JavaScript function with
//! each result and the times measured with `performance.now()`.

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod page;

/// The number of frames between two inferences: 5 frames of 20 ms, 10 inferences per second.
pub const STRIDE: usize = 5;
