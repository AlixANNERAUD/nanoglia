//! What the language model firmware of the Arduino Nano 33 BLE does besides talking to the
//! board: turn text into tokens and back. `no_std`, without allocation, and tested on the host.
//!
//! - [`tokenizer`]: the byte pair encoding of llama2.c over its vocabulary files;
//! - [`text`]: that vocabulary, or token numbers for a model without one.

#![no_std]

pub mod text;
pub mod tokenizer;

pub use text::{TextError, Tokenizer};
pub use tokenizer::Vocabulary;

#[cfg(test)]
mod tests;
