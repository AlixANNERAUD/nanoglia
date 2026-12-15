//! The tokenizer of llama2.c (`run.c`): byte pair encoding with scores over a vocabulary file,
//! and its decoding.
//!
//! A vocabulary file (`tokenizer.bin`, `tok512.bin`...) holds a little-endian `i32`, the length
//! of the longest piece, then one record per token, in the order of the token ids: the score
//! (`f32`), the length of the piece (`i32`) and the bytes of the piece. The file does not hold
//! the number of tokens: the records end with the file.
//!
//! [`Vocabulary`] reads the file where it is stored, with two tables that [`index`] computes
//! once: the offset of each record and the token ids in the byte order of their pieces. The
//! firmware computes them at build time and keeps them in flash with the file.
//!
//! This module uses `core` only and nothing else of the crate: the build script of the firmware
//! compiles it too, to compute the tables.

use core::cmp::Ordering;

/// The token of an unknown piece, `<unk>`.
pub const UNKNOWN: u32 = 0;
/// The token that starts a text, `<s>`. The models of llama2.c also end a text with it.
pub const BEGIN: u32 = 1;
/// The token that ends a text, `</s>`.
pub const END: u32 = 2;
/// The token of the byte 0, `<0x00>`: the byte `b` is the token `BYTES + b`.
pub const BYTES: u32 = 3;

/// Why a vocabulary file or its tables are refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VocabularyError {
    /// The file ends inside a record, or a length is negative.
    Truncated,
    /// The file holds no token.
    Empty,
    /// The tables are not those of the file: another number of tokens, an offset or an id out
    /// of range.
    Tables,
}

/// Why a text cannot be encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// The buffer of the tokens is too short: it needs the length of the text plus 2.
    TooLong,
}

/// Reads the little-endian 4 bytes at `at`.
fn word(file: &[u8], at: usize) -> Option<[u8; 4]> {
    file.get(at..at.checked_add(4)?)?.try_into().ok()
}

/// The record at `at`: its score, its piece and the offset of the next record.
fn record(file: &[u8], at: usize) -> Result<(f32, &[u8], usize), VocabularyError> {
    let score = f32::from_le_bytes(word(file, at).ok_or(VocabularyError::Truncated)?);
    let length = i32::from_le_bytes(word(file, at + 4).ok_or(VocabularyError::Truncated)?);
    let length = usize::try_from(length).map_err(|_| VocabularyError::Truncated)?;
    let start = at + 8;
    let end = start
        .checked_add(length)
        .ok_or(VocabularyError::Truncated)?;
    let piece = file.get(start..end).ok_or(VocabularyError::Truncated)?;
    Ok((score, piece, end))
}

/// The number of tokens of a vocabulary file.
pub fn count(file: &[u8]) -> Result<usize, VocabularyError> {
    word(file, 0).ok_or(VocabularyError::Truncated)?;
    let (mut at, mut tokens) = (4, 0);
    while at < file.len() {
        at = record(file, at)?.2;
        tokens += 1;
    }
    if tokens == 0 {
        return Err(VocabularyError::Empty);
    }
    Ok(tokens)
}

/// Computes the tables of [`Vocabulary`]: the offset of the record of each token in `offsets`,
/// and the token ids sorted by the bytes of their pieces in `sorted` (ids of equal pieces in
/// increasing order). Both have [`count`] elements.
pub fn index(file: &[u8], offsets: &mut [u32], sorted: &mut [u32]) -> Result<(), VocabularyError> {
    let tokens = count(file)?;
    if offsets.len() != tokens || sorted.len() != tokens {
        return Err(VocabularyError::Tables);
    }
    let mut at = 4;
    for (id, (offset, slot)) in offsets.iter_mut().zip(sorted.iter_mut()).enumerate() {
        *offset = u32::try_from(at).map_err(|_| VocabularyError::Tables)?;
        *slot = u32::try_from(id).map_err(|_| VocabularyError::Tables)?;
        at = record(file, at)?.2;
    }
    let offsets: &[u32] = offsets;
    let piece = |id: u32| {
        let offset = offsets
            .get(id as usize)
            .map_or(0, |&offset| offset as usize);
        record(file, offset).map_or(&[][..], |(_, piece, _)| piece)
    };
    sorted.sort_unstable_by(|&a, &b| piece(a).cmp(piece(b)).then(a.cmp(&b)));
    Ok(())
}

/// A vocabulary file and its tables ([`index`]), all borrowed where they are stored.
#[derive(Clone, Copy, Debug)]
pub struct Vocabulary<'a> {
    file: &'a [u8],
    offsets: &'a [u32],
    sorted: &'a [u32],
}

/// The bytes 0 to 255, for the pieces of the byte tokens.
static BYTE_PIECES: [u8; 256] = {
    let mut bytes = [0; 256];
    let mut i = 0;
    while i < 256 {
        bytes[i] = i as u8;
        i += 1;
    }
    bytes
};

impl<'a> Vocabulary<'a> {
    /// A vocabulary over `file` and the tables [`index`] computed for it. Checks that every
    /// offset points to a record and every id of `sorted` is a token.
    pub fn new(
        file: &'a [u8],
        offsets: &'a [u32],
        sorted: &'a [u32],
    ) -> Result<Self, VocabularyError> {
        if offsets.is_empty() || offsets.len() != sorted.len() {
            return Err(VocabularyError::Tables);
        }
        for &offset in offsets {
            record(file, offset as usize).map_err(|_| VocabularyError::Tables)?;
        }
        if sorted.iter().any(|&id| id as usize >= offsets.len()) {
            return Err(VocabularyError::Tables);
        }
        Ok(Self {
            file,
            offsets,
            sorted,
        })
    }

    /// The number of tokens.
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Always `false`: a vocabulary has at least one token.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The score and the piece of `token`, or `None` if it is not a token.
    fn entry(&self, token: u32) -> Option<(f32, &'a [u8])> {
        let offset = *self.offsets.get(token as usize)?;
        record(self.file, offset as usize)
            .ok()
            .map(|(score, piece, _)| (score, piece))
    }

    /// The piece of `token`, as the vocabulary holds it (empty if it is not a token).
    pub fn piece(&self, token: u32) -> &'a [u8] {
        self.entry(token).map_or(&[], |(_, piece)| piece)
    }

    /// The token whose piece is `first` followed by `second`: the first id in the sorted table,
    /// that is the smallest id if several tokens have this piece.
    fn find(&self, first: &[u8], second: &[u8]) -> Option<u32> {
        let compare = |id: &u32| {
            let piece = self.piece(*id);
            piece.iter().cmp(first.iter().chain(second))
        };
        let at = self
            .sorted
            .partition_point(|id| compare(id) == Ordering::Less);
        let id = *self.sorted.get(at)?;
        (compare(&id) == Ordering::Equal).then_some(id)
    }

    /// The token of `byte` in the byte fallback: `<0xNN>` at `BYTES + byte`, or [`UNKNOWN`] if
    /// the vocabulary has no byte tokens.
    fn byte(&self, byte: u8) -> u32 {
        let token = BYTES + u32::from(byte);
        if (token as usize) < self.len() {
            token
        } else {
            UNKNOWN
        }
    }

    /// Encodes `text` into `tokens` as `encode` of llama2.c's `run.c` does with `bos = 1` and
    /// `eos = 0`, and returns the number of tokens:
    ///
    /// 1. [`BEGIN`], then the token of the piece `" "` if the text is not empty (the "dummy
    ///    prefix" of SentencePiece);
    /// 2. the token of each UTF-8 character of the text (a lead byte and its continuation bytes,
    ///    at most 4), or, for a character that has no token, the token of each of its bytes;
    /// 3. while two neighbouring tokens make the piece of a token, the pair whose token has the
    ///    highest score (the first such pair if several do) merges into that token.
    ///
    /// The text is bytes: invalid UTF-8 goes through the byte fallback. A vocabulary without
    /// byte tokens (fewer than 259 tokens) gives [`UNKNOWN`] for those bytes, where `run.c`
    /// would give a token out of range.
    pub fn encode(&self, text: &[u8], tokens: &mut [u32]) -> Result<usize, EncodeError> {
        // The text gives at most one token per byte, plus BEGIN and the prefix.
        if tokens.len() < text.len().saturating_add(2) {
            return Err(EncodeError::TooLong);
        }
        let mut count = 0;
        tokens[count] = BEGIN;
        count += 1;
        if !text.is_empty() {
            tokens[count] = self.find(b" ", &[]).unwrap_or_else(|| self.byte(b' '));
            count += 1;
        }
        let mut start = 0;
        while start < text.len() {
            // A lead byte and the continuation bytes after it, 4 bytes at most.
            let mut end = start + 1;
            while end < text.len() && end - start < 4 && text[end] & 0xC0 == 0x80 {
                end += 1;
            }
            let character = &text[start..end];
            if let Some(token) = self.find(character, &[]) {
                tokens[count] = token;
                count += 1;
            } else {
                for &byte in character {
                    tokens[count] = self.byte(byte);
                    count += 1;
                }
            }
            start = end;
        }
        loop {
            // `run.c` starts from -1e10 and takes a strictly higher score.
            let mut best: Option<(f32, u32, usize)> = None;
            for at in 0..count.saturating_sub(1) {
                let (first, second) = (self.piece(tokens[at]), self.piece(tokens[at + 1]));
                if let Some(merged) = self.find(first, second) {
                    let score = self
                        .entry(merged)
                        .map_or(f32::NEG_INFINITY, |(score, _)| score);
                    if score > best.map_or(-1e10, |(best, _, _)| best) {
                        best = Some((score, merged, at));
                    }
                }
            }
            let Some((_, merged, at)) = best else {
                break;
            };
            tokens[at] = merged;
            tokens.copy_within(at + 2..count, at + 1);
            count -= 1;
        }
        Ok(count)
    }

    /// The bytes to print for `token` after `previous`, as `decode` and `safe_printf` of
    /// `run.c` give them:
    ///
    /// - after [`BEGIN`], a piece that starts with a space loses it;
    /// - a byte token `<0xNN>` gives its byte;
    /// - a piece of one byte that is a control character other than white space (`isspace`: tab,
    ///   line feed, vertical tab, form feed, carriage return) gives nothing.
    ///
    /// Unlike `safe_printf`, a single byte from 0x80 up is kept: it is part of a UTF-8 character
    /// that the byte fallback split.
    pub fn decode(&self, previous: u32, token: u32) -> &'a [u8] {
        let mut piece = self.piece(token);
        if let (BEGIN, [b' ', rest @ ..]) = (previous, piece) {
            piece = rest;
        }
        if let Some(byte) = byte_token(piece) {
            piece = core::slice::from_ref(&BYTE_PIECES[byte as usize]);
        }
        match piece {
            [b'\t' | b'\n' | 0x0B | 0x0C | b'\r'] => piece,
            [byte] if *byte < 0x20 || *byte == 0x7F => &[],
            _ => piece,
        }
    }
}

/// The byte of a piece `<0xNN>`, with two hexadecimal digits.
fn byte_token(piece: &[u8]) -> Option<u8> {
    let [b'<', b'0', b'x', high, low, b'>'] = *piece else {
        return None;
    };
    let digit = |c: u8| (c as char).to_digit(16);
    Some((digit(high)? * 16 + digit(low)?) as u8)
}
