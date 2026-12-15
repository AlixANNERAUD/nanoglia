//! Text to tokens and back: with a vocabulary of llama2.c, or as token numbers for a model that
//! has no vocabulary (the random model of `testdata/language-model`).

use crate::tokenizer::{BEGIN, EncodeError, Vocabulary};

/// How the firmware turns the text of the user into tokens, and tokens into text.
#[derive(Clone, Copy, Debug)]
pub enum Tokenizer<'a> {
    /// A vocabulary of llama2.c ([`Vocabulary`]).
    Vocabulary(Vocabulary<'a>),
    /// No vocabulary: the text is token numbers in decimal, separated by spaces, and each
    /// generated token prints as a space and its number. `tokens` is the size of the vocabulary
    /// of the model.
    Numbers {
        /// The number of tokens of the model.
        tokens: usize,
    },
}

/// Why the text of the user gives no tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextError {
    /// The buffer of the tokens is too short.
    TooLong,
    /// A word of the text is not a decimal number (token numbers only).
    NotANumber,
    /// A number is not a token of the model (token numbers only).
    NotAToken,
}

impl core::fmt::Display for TextError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::TooLong => "the text is too long",
            Self::NotANumber => "give token numbers in decimal, separated by spaces",
            Self::NotAToken => "a number is not a token of the model",
        })
    }
}

impl From<EncodeError> for TextError {
    fn from(error: EncodeError) -> Self {
        match error {
            EncodeError::TooLong => Self::TooLong,
        }
    }
}

/// The longest text of a token number: a space and the 10 digits of a `u32`.
pub const NUMBER_BYTES: usize = 11;

impl Tokenizer<'_> {
    /// The number of tokens, which must be the size of the logits of the model.
    pub fn len(&self) -> usize {
        match self {
            Self::Vocabulary(vocabulary) => vocabulary.len(),
            Self::Numbers { tokens } => *tokens,
        }
    }

    /// Always `false`: a tokenizer has at least one token.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The tokens of `text` in `tokens`, [`BEGIN`] first, and their number. A vocabulary
    /// encodes as [`Vocabulary::encode`]. Token numbers need a buffer as long as the text plus 1.
    pub fn encode(&self, text: &[u8], tokens: &mut [u32]) -> Result<usize, TextError> {
        let count = match self {
            Self::Vocabulary(vocabulary) => vocabulary.encode(text, tokens)?,
            Self::Numbers { tokens: size } => {
                let words = text
                    .split(u8::is_ascii_whitespace)
                    .filter(|w| !w.is_empty());
                let slot = tokens.first_mut().ok_or(TextError::TooLong)?;
                *slot = BEGIN;
                let mut count = 1;
                for word in words {
                    let token = number(word).ok_or(TextError::NotANumber)?;
                    if token as usize >= *size {
                        return Err(TextError::NotAToken);
                    }
                    *tokens.get_mut(count).ok_or(TextError::TooLong)? = token;
                    count += 1;
                }
                count
            }
        };
        Ok(count)
    }

    /// The bytes to print for `token` after `previous` ([`Vocabulary::decode`]), or for token
    /// numbers a space and the number, written in `buffer`.
    pub fn decode<'b>(
        &'b self,
        previous: u32,
        token: u32,
        buffer: &'b mut [u8; NUMBER_BYTES],
    ) -> &'b [u8] {
        match self {
            Self::Vocabulary(vocabulary) => vocabulary.decode(previous, token),
            Self::Numbers { .. } => {
                // The digits from the end of the buffer, then the space before them.
                let mut at = NUMBER_BYTES;
                let mut rest = token;
                loop {
                    at -= 1;
                    buffer[at] = b'0' + (rest % 10) as u8;
                    rest /= 10;
                    if rest == 0 {
                        break;
                    }
                }
                at -= 1;
                buffer[at] = b' ';
                &buffer[at..]
            }
        }
    }
}

/// The value of a decimal number of at most 9 digits.
fn number(word: &[u8]) -> Option<u32> {
    if word.is_empty() || word.len() > 9 {
        return None;
    }
    word.iter().try_fold(0u32, |value, &c| {
        c.is_ascii_digit().then(|| value * 10 + u32::from(c - b'0'))
    })
}
