//! Greedy generation: the prompt one token at a time, then the token with the largest logit at
//! each step, as `generate` of llama2.c's `run.c` does with a temperature of 0.

use crate::decoder::Decoder;
use crate::tokenizer::{BEGIN, END};
use nanoglia::{Allocator, Error, GraphHandle};

/// Why the generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The model chose [`BEGIN`] or [`END`]. The models of llama2.c separate texts with
    /// [`BEGIN`], and `run.c` stops at [`BEGIN`] only. Stopping at [`END`] too is a deviation: a
    /// model trained with an end token marks the end of a text with it, and its piece
    /// (`"\n</s>\n"` in `tok512.bin`) is not text.
    EndOfText,
    /// The number of tokens the user asked for.
    Limit,
    /// Every position of the caches holds a token.
    CacheFull,
}

/// What a generation did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    /// The tokens of the prompt, [`BEGIN`] included.
    pub prompt: usize,
    /// The tokens generated.
    pub generated: usize,
    /// The steps run: one per prompt token, then one per generated token except the last,
    /// which no step reads.
    pub steps: usize,
    /// The sum of the times of the steps, in the units of [`Listener::now`].
    pub time: u64,
    /// Why the generation stopped.
    pub stop: Stop,
}

/// Why a generation fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationError {
    /// The prompt has no token: it must start with [`BEGIN`].
    EmptyPrompt,
    /// The prompt has more tokens than the caches have positions.
    PromptTooLong,
    /// nanoglia failed to run a step.
    Step(Error),
}

impl core::fmt::Display for GenerationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyPrompt => write!(f, "the prompt has no token"),
            Self::PromptTooLong => write!(
                f,
                "the prompt has more tokens than the caches have positions"
            ),
            Self::Step(error) => write!(f, "a step failed: {error}"),
        }
    }
}

impl core::fmt::Display for Stop {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::EndOfText => "end of the text",
            Self::Limit => "limit",
            Self::CacheFull => "caches full",
        })
    }
}

/// What [`generate`] asks of the application and tells it.
pub trait Listener {
    /// The time now, in any unit that wraps around after `u32::MAX`. [`generate`] reads it
    /// before and after each step, and reports the sum of the differences.
    fn now(&mut self) -> u32;

    /// A step ended. Called after the time of the step was read, before the next step: a
    /// firmware can serve its peripherals here. Does nothing by default.
    fn stepped(&mut self) {}

    /// The model generated `token` after `previous`.
    fn token(&mut self, previous: u32, token: u32);
}

/// Starts a new text with `prompt` (the tokens of [`Tokenizer::encode`](crate::Tokenizer::encode),
/// [`BEGIN`] first) and generates at most `limit` tokens after it, which `listener` receives.
pub fn generate<G: GraphHandle, B: Allocator>(
    decoder: &mut Decoder<G, B>,
    prompt: &[u32],
    limit: usize,
    listener: &mut dyn Listener,
) -> Result<Report, GenerationError> {
    let length = decoder.cache_length();
    let Some(&first) = prompt.first() else {
        return Err(GenerationError::EmptyPrompt);
    };
    if prompt.len() > length {
        return Err(GenerationError::PromptTooLong);
    }
    decoder.reset().map_err(GenerationError::Step)?;
    let mut report = Report {
        prompt: prompt.len(),
        generated: 0,
        steps: 0,
        time: 0,
        stop: Stop::CacheFull,
    };
    if limit == 0 {
        report.stop = Stop::Limit;
        return Ok(report);
    }
    let mut token = first;
    for position in 0..length {
        let start = listener.now();
        let next = decoder
            .step(token, position)
            .map_err(GenerationError::Step)?;
        report.time += u64::from(listener.now().wrapping_sub(start));
        report.steps += 1;
        listener.stepped();
        if let Some(&forced) = prompt.get(position + 1) {
            token = forced;
            continue;
        }
        if next == BEGIN || next == END {
            report.stop = Stop::EndOfText;
            break;
        }
        listener.token(token, next);
        report.generated += 1;
        token = next;
        if report.generated == limit {
            report.stop = Stop::Limit;
            break;
        }
    }
    Ok(report)
}
