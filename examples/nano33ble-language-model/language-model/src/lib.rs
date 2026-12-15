//! What the language model firmware of the Arduino Nano 33 BLE does besides talking to the
//! board: load the decode export of `tools/llm-export` with nanoglia, turn text into tokens and
//! back, and generate greedily. `no_std`, without allocation, and tested on the host.
//!
//! - [`tokenizer`]: the byte pair encoding of llama2.c over its vocabulary files;
//! - [`text`]: that vocabulary, or token numbers for a model without one;
//! - [`decoder`]: loading with the caches as states, one step of the model;
//! - [`generation`]: the prompt, then the greedy tokens until the end of the text, a limit or the
//!   end of the caches;
//! - [`line`]: the line the user types in a terminal, and the commands.

#![no_std]

pub mod decoder;
pub mod generation;
pub mod line;
pub mod text;
pub mod tokenizer;

pub use decoder::{Decoder, Loaded, SetupError, load};
pub use generation::{GenerationError, Listener, Report, Stop, generate};
pub use line::{Command, Edit, LINE, LineEditor, command};
pub use text::{TextError, Tokenizer};
pub use tokenizer::Vocabulary;

#[cfg(test)]
mod tests;
