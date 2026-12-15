//! Host tests: the tokenizer on a small vocabulary in the layout of llama2.c, and on the
//! vocabulary of stories260K, `testdata/language-model/tok512.bin`.

extern crate std;

use crate::text::NUMBER_BYTES;
use crate::tokenizer::{self, BEGIN, BYTES, VocabularyError};
use crate::*;
use std::vec;
use std::vec::Vec;

/// A vocabulary file: the length of the longest piece, then the score, the length and the bytes
/// of each piece.
fn file(pieces: &[(&[u8], f32)]) -> Vec<u8> {
    let longest = pieces
        .iter()
        .map(|(piece, _)| piece.len())
        .max()
        .unwrap_or(0);
    let mut file = (longest as i32).to_le_bytes().to_vec();
    for (piece, score) in pieces {
        file.extend_from_slice(&score.to_le_bytes());
        file.extend_from_slice(&(piece.len() as i32).to_le_bytes());
        file.extend_from_slice(piece);
    }
    file
}

/// The tables of `file` ([`tokenizer::index`]).
fn tables(file: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let count = tokenizer::count(file).unwrap();
    let (mut offsets, mut sorted) = (vec![0; count], vec![0; count]);
    tokenizer::index(file, &mut offsets, &mut sorted).unwrap();
    (offsets, sorted)
}

/// Tokens 259 and up of the small vocabulary.
const SPACE: u32 = 259;
const H: u32 = 260;
const E: u32 = 261;
const L: u32 = 262;
const O: u32 = 263;
const HE: u32 = 264;
const LL: u32 = 265;
const SPACE_HE: u32 = 266;
const LLO: u32 = 267;
const E_ACUTE: u32 = 268;
const SPACE_HELLO: u32 = 269;

/// A vocabulary in the layout of llama2.c's: `<unk>`, `<s>`, `</s>`, the 256 byte tokens, then
/// the characters and the merges, each merge with its score.
fn small_vocabulary() -> Vec<u8> {
    let bytes: Vec<std::string::String> = (0..256).map(|b| std::format!("<0x{b:02X}>")).collect();
    let mut pieces: Vec<(&[u8], f32)> =
        vec![(b"<unk>", 0.0), (b"\n<s>\n", 0.0), (b"\n</s>\n", 0.0)];
    pieces.extend(bytes.iter().map(|piece| (piece.as_bytes(), 0.0)));
    pieces.extend([
        (&b" "[..], -100.0),
        (b"h", -101.0),
        (b"e", -102.0),
        (b"l", -103.0),
        (b"o", -104.0),
        (b"he", -1.0),
        (b"ll", -2.0),
        (b" he", -3.0),
        (b"llo", -4.0),
        ("é".as_bytes(), -105.0),
        (b" hello", -5.0),
    ]);
    file(&pieces)
}

fn encode(vocabulary: &Vocabulary<'_>, text: &str) -> Vec<u32> {
    let mut tokens = vec![0; text.len() + 2];
    let count = vocabulary.encode(text.as_bytes(), &mut tokens).unwrap();
    tokens.truncate(count);
    tokens
}

#[test]
fn encoding_merges_the_pair_with_the_highest_score_first() {
    let file = small_vocabulary();
    let (offsets, sorted) = tables(&file);
    let vocabulary = Vocabulary::new(&file, &offsets, &sorted).unwrap();
    assert_eq!(vocabulary.len(), SPACE_HELLO as usize + 1);
    // " hello": "he" (-1), then "ll" (-2), then " he" (-3), then "llo" (-4), then " hello" (-5).
    assert_eq!(encode(&vocabulary, "hello"), [BEGIN, SPACE_HELLO]);
    assert_eq!(encode(&vocabulary, "hell"), [BEGIN, SPACE_HE, LL]);
    assert_eq!(encode(&vocabulary, "llo"), [BEGIN, SPACE, LLO]);
    // Two pairs with the score of "ll": the first one merges.
    assert_eq!(encode(&vocabulary, "lll"), [BEGIN, SPACE, LL, L]);
    assert_eq!(encode(&vocabulary, "oh"), [BEGIN, SPACE, O, H]);
    assert_eq!(encode(&vocabulary, "eho"), [BEGIN, SPACE, E, H, O]);
    // No dummy prefix for an empty text.
    assert_eq!(encode(&vocabulary, ""), [BEGIN]);
}

#[test]
fn encoding_falls_back_on_bytes_for_characters_without_a_token() {
    let file = small_vocabulary();
    let (offsets, sorted) = tables(&file);
    let vocabulary = Vocabulary::new(&file, &offsets, &sorted).unwrap();
    assert_eq!(encode(&vocabulary, "é"), [BEGIN, SPACE, E_ACUTE]);
    assert_eq!(
        encode(&vocabulary, "zü"),
        [BEGIN, SPACE, BYTES + 0x7A, BYTES + 0xC3, BYTES + 0xBC]
    );
    // Invalid UTF-8: a stray continuation byte.
    let mut tokens = [0; 4];
    assert_eq!(vocabulary.encode(&[0xA9], &mut tokens), Ok(3));
    assert_eq!(tokens[..3], [BEGIN, SPACE, BYTES + 0xA9]);
    // The buffer needs the length of the text plus 2.
    assert_eq!(
        vocabulary.encode(b"hello", &mut [0; 6]),
        Err(tokenizer::EncodeError::TooLong)
    );
}

#[test]
fn decoding_drops_the_space_after_the_first_token_and_turns_byte_tokens_into_bytes() {
    let file = small_vocabulary();
    let (offsets, sorted) = tables(&file);
    let vocabulary = Vocabulary::new(&file, &offsets, &sorted).unwrap();
    assert_eq!(vocabulary.decode(BEGIN, SPACE_HELLO), b"hello");
    assert_eq!(vocabulary.decode(HE, SPACE_HELLO), b" hello");
    assert_eq!(vocabulary.decode(HE, BYTES + b'A' as u32), b"A");
    assert_eq!(vocabulary.decode(HE, BYTES + b'\n' as u32), b"\n");
    assert_eq!(vocabulary.decode(HE, BYTES + 0x0B), [0x0B]);
    assert_eq!(vocabulary.decode(HE, BYTES + 0x0C), [0x0C]);
    assert_eq!(vocabulary.decode(HE, BYTES + 0x07), b"");
    assert_eq!(vocabulary.decode(HE, BYTES + 0x7F), b"");
    assert_eq!(vocabulary.decode(HE, BYTES + 0xC3), [0xC3]);
    assert_eq!(vocabulary.decode(HE, E_ACUTE), "é".as_bytes());
    assert_eq!(vocabulary.decode(HE, 10_000), b"");
}

#[test]
fn malformed_files_and_tables_are_refused() {
    let file = small_vocabulary();
    assert_eq!(
        tokenizer::count(&file[..file.len() - 1]),
        Err(VocabularyError::Truncated)
    );
    assert_eq!(tokenizer::count(&[7, 0, 0, 0]), Err(VocabularyError::Empty));
    let (offsets, sorted) = tables(&file);
    let mut wrong = sorted.clone();
    wrong[0] = 100_000;
    assert_eq!(
        Vocabulary::new(&file, &offsets, &wrong).unwrap_err(),
        VocabularyError::Tables
    );
    assert_eq!(
        Vocabulary::new(&file, &[], &[]).unwrap_err(),
        VocabularyError::Tables
    );
    let mut short = vec![0; offsets.len() - 1];
    assert_eq!(
        tokenizer::index(&file, &mut short, &mut vec![0; offsets.len()]),
        Err(VocabularyError::Tables)
    );
}

/// The tokens llama2.c's `encode` (`run.c` at commit 350e04f, with `bos = 1` and `eos = 0`)
/// gives with `tok512.bin` of stories260K.
const TOK512: &[(&str, &[u32])] = &[
    ("", &[1]),
    ("Once upon a time", &[1, 403, 407, 261, 378]),
    (
        "Lily and Tom went to the park.",
        &[
            1, 317, 269, 274, 287, 263, 377, 267, 265, 282, 295, 433, 426,
        ],
    ),
    (
        "The cat's name is Bob!",
        &[
            1, 291, 280, 294, 439, 419, 390, 411, 410, 293, 368, 414, 430, 443,
        ],
    ),
    (
        "café ü 日本",
        &[
            1, 280, 412, 431, 485, 410, 198, 191, 410, 233, 154, 168, 233, 159, 175,
        ],
    ),
    (
        "  two  spaces",
        &[1, 410, 410, 259, 424, 414, 410, 262, 427, 412, 331, 419],
    ),
];

/// `tok512.bin` of stories260K, which the firmware embeds with that model.
const TOK512_FILE: &[u8] = include_bytes!("../../../../testdata/language-model/tok512.bin");

/// With the vocabulary of stories260K, the encoder gives the tokens of llama2.c.
#[test]
fn encoding_matches_llama2c_with_the_vocabulary_of_stories260k() {
    let file = TOK512_FILE;
    let (offsets, sorted) = tables(file);
    let vocabulary = Vocabulary::new(file, &offsets, &sorted).unwrap();
    assert_eq!(vocabulary.len(), 512);
    for (text, tokens) in TOK512 {
        assert_eq!(encode(&vocabulary, text), *tokens, "{text:?}");
    }
    // 403 is " Once": after the first token, it prints without its space.
    assert_eq!(vocabulary.decode(BEGIN, 403), b"Once");
}

#[test]
fn token_numbers_are_decimal_words() {
    let numbers = Tokenizer::Numbers { tokens: 128 };
    let mut tokens = [0; 8];
    assert_eq!(numbers.encode(b" 5 17\t 3 ", &mut tokens), Ok(4));
    assert_eq!(tokens[..4], [BEGIN, 5, 17, 3]);
    assert_eq!(numbers.encode(b"", &mut tokens), Ok(1));
    assert_eq!(
        numbers.encode(b"5 x", &mut tokens),
        Err(TextError::NotANumber)
    );
    assert_eq!(
        numbers.encode(b"128", &mut tokens),
        Err(TextError::NotAToken)
    );
    assert_eq!(numbers.encode(b"1 2", &mut [0; 2]), Err(TextError::TooLong));
    let mut buffer = [0; NUMBER_BYTES];
    assert_eq!(numbers.decode(BEGIN, 52, &mut buffer), b" 52");
    assert_eq!(numbers.decode(BEGIN, 0, &mut buffer), b" 0");
    assert_eq!(numbers.decode(BEGIN, u32::MAX, &mut buffer), b" 4294967295");
}
