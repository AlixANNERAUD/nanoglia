//! Host tests: the tokenizer on a small vocabulary in the layout of llama2.c and on the vocabulary
//! of stories260K (`testdata/language-model/tok512.bin`), and the generation on the random model
//! of `testdata/language-model` against the tokens LiteRT chose (`greedy.json`), the line editor
//! and the commands.

extern crate std;

use crate::decoder::find_states;
use crate::text::NUMBER_BYTES;
use crate::tokenizer::{self, BEGIN, BYTES, VocabularyError};
use crate::*;
use nanoglia::{Arena, Encoding, Graph, Target};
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

/// The model bytes, aligned for their constant buffers.
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(
    "../../../../testdata/language-model/model.tflite"
));

/// The numbers of the array `key` of `greedy.json`, or the number `key`.
fn greedy(key: &str) -> Vec<u32> {
    let text = include_str!("../../../../testdata/language-model/greedy.json");
    let start = text.find(&std::format!("\"{key}\":")).unwrap() + key.len() + 3;
    let rest = text[start..].trim_start();
    let values = match rest.strip_prefix('[') {
        Some(array) => &array[..array.find(']').unwrap()],
        None => &rest[..rest.find([',', '}']).unwrap()],
    };
    let values = values.split(',').map(str::trim);
    values
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().unwrap())
        .collect()
}

/// Collects the tokens and the tokens before them, with a clock that ticks once per reading.
#[derive(Default)]
struct Collector {
    ticks: u32,
    steps: usize,
    previous: Vec<u32>,
    tokens: Vec<u32>,
}

impl Listener for Collector {
    fn now(&mut self) -> u32 {
        self.ticks += 1;
        self.ticks
    }

    fn stepped(&mut self) {
        self.steps += 1;
    }

    fn token(&mut self, previous: u32, token: u32) {
        self.previous.push(previous);
        self.tokens.push(token);
    }
}

/// Generates after each prompt with one decoder over `memory`, and returns the tokens and the
/// report of each.
fn run(memory: &mut [u8], prompts: &[&[u32]], limit: usize) -> Vec<(Vec<u32>, Report)> {
    let available = memory.len();
    let arena = Arena::new(memory);
    let loaded = load(&MODEL.0, &arena, available).unwrap();
    let mut decoder = Decoder::new(&loaded.graph, &arena).unwrap();
    assert_eq!(decoder.cache_length(), 32);
    assert_eq!(decoder.vocabulary(), 128);
    prompts
        .iter()
        .map(|prompt| {
            let mut collector = Collector::default();
            let report = generate(&mut decoder, prompt, limit, &mut collector).unwrap();
            // The listener receives the token before each one, and each step.
            let tokens = collector.tokens;
            let mut expected = vec![*prompt.last().unwrap()];
            expected.extend(&tokens[..tokens.len().saturating_sub(1)]);
            assert_eq!(collector.previous, expected);
            assert_eq!(collector.steps, report.steps);
            (tokens, report)
        })
        .collect()
}

#[test]
fn greedy_generation_gives_the_tokens_of_litert() {
    let expected = greedy("tokens");
    assert_eq!(greedy("first_token"), [BEGIN]);
    assert_eq!(expected.len(), 16);
    let mut memory = vec![0; 64 * 1024];
    let results = run(&mut memory, &[&[BEGIN]], 16);
    let (tokens, report) = &results[0];
    assert_eq!(*tokens, expected);
    assert_eq!(
        *report,
        Report {
            prompt: 1,
            generated: 16,
            steps: 16,
            time: 16,
            stop: Stop::Limit,
        }
    );
}

#[test]
fn the_prompt_is_fed_token_by_token_and_a_text_does_not_depend_on_the_text_before() {
    let expected = greedy("tokens");
    let prompt = [BEGIN, expected[0], expected[1], expected[2]];
    let mut memory = vec![0; 64 * 1024];
    let results = run(&mut memory, &[&prompt, &[BEGIN, 7, 9], &prompt], 13);
    for (tokens, report) in [&results[0], &results[2]] {
        assert_eq!(*tokens, expected[3..]);
        assert_eq!((report.prompt, report.generated, report.steps), (4, 13, 16));
    }
}

#[test]
fn generation_stops_at_the_end_of_the_caches() {
    let mut memory = vec![0; 64 * 1024];
    let results = run(&mut memory, &[&[BEGIN; 30]], usize::MAX);
    let (tokens, report) = &results[0];
    // The prompt fills 30 positions: the step of its last token and the steps of the 2
    // positions left each give a token.
    assert_eq!(tokens.len(), 3);
    assert_eq!(
        *report,
        Report {
            prompt: 30,
            generated: 3,
            steps: 32,
            time: 32,
            stop: Stop::CacheFull,
        }
    );
}

#[test]
fn generation_stops_at_the_end_of_the_text_without_giving_the_end_token() {
    let mut memory = vec![0; 64 * 1024];
    // After this prompt, the random model ends the text after 6 tokens.
    let results = run(&mut memory, &[&[BEGIN, 0, 63]], usize::MAX);
    let (tokens, report) = &results[0];
    assert_eq!(tokens.len(), 6);
    assert!(!tokens.contains(&BEGIN) && !tokens.contains(&tokenizer::END));
    assert_eq!(
        *report,
        Report {
            prompt: 3,
            generated: 6,
            steps: 9,
            time: 9,
            stop: Stop::EndOfText,
        }
    );
}

#[test]
fn prompts_that_do_not_fit_are_refused() {
    let mut memory = vec![0; 64 * 1024];
    let available = memory.len();
    let arena = Arena::new(&mut memory);
    let loaded = load(&MODEL.0, &arena, available).unwrap();
    let mut decoder = Decoder::new(&loaded.graph, &arena).unwrap();
    let cases = [
        (&[][..], GenerationError::EmptyPrompt),
        (&[BEGIN; 33], GenerationError::PromptTooLong),
    ];
    for (prompt, error) in cases {
        let result = generate(&mut decoder, prompt, 1, &mut Collector::default());
        assert_eq!(result, Err(error));
    }
}

#[test]
fn models_and_graphs_without_caches_as_states_are_refused() {
    let mut memory = vec![0; 64 * 1024];
    let arena = Arena::new(&mut memory);
    let add = Aligned(*include_bytes!(
        "../../../../testdata/ops/add_f32/model.tflite"
    ));
    assert!(matches!(
        find_states(&add.0, &arena),
        Err(SetupError::NoCaches)
    ));
    let graph = Graph::load_in(&[&MODEL.0], Encoding::Autodetect, Target::Auto, &arena).unwrap();
    assert!(matches!(
        Decoder::new(&graph, &arena),
        Err(SetupError::NoStates)
    ));
}

#[test]
fn loading_holds_the_caches_as_states_and_checks_the_memory_first() {
    let mut memory = vec![0; 64 * 1024];
    let arena = Arena::new(&mut memory);
    let states = find_states(&MODEL.0, &arena).unwrap();
    assert_eq!(states.as_slice().len(), 4);
    // The probe load frees its memory.
    assert_eq!(arena.used(), 0);
    let loaded = load(&MODEL.0, &arena, 64 * 1024).unwrap();
    assert_eq!(loaded.graph.states().count(), 4);
    assert!(loaded.graph.states().all(|state| state.in_place));
    // Four caches of 32 positions, 2 heads of 8 float32 values.
    assert_eq!(loaded.state_bytes, 4 * 32 * 2 * 8 * 4);
    let needed = loaded.requirements.arena_bytes(1);
    drop(loaded);

    let mut small = vec![0; needed - 1];
    let available = small.len();
    let arena = Arena::new(&mut small);
    match load(&MODEL.0, &arena, available) {
        Err(SetupError::Memory {
            needed: reported,
            available: reported_available,
        }) => assert_eq!((reported, reported_available), (needed, available)),
        Err(error) => panic!("{error:?}"),
        Ok(_) => panic!("loaded in {available} bytes"),
    }
    let mut exact = vec![0; needed];
    let arena = Arena::new(&mut exact);
    let loaded = load(&MODEL.0, &arena, needed).unwrap();
    Decoder::new(&loaded.graph, &arena).unwrap();
}

#[test]
fn a_new_text_starts_with_empty_caches() {
    let mut memory = vec![0; 64 * 1024];
    let available = memory.len();
    let arena = Arena::new(&mut memory);
    let loaded = load(&MODEL.0, &arena, available).unwrap();
    let mut decoder = Decoder::new(&loaded.graph, &arena).unwrap();
    let caches = |decoder: &Decoder<_, _>| -> Vec<u8> {
        let context = decoder.context();
        let states: Vec<_> = context.graph().states().collect();
        let bytes = states
            .iter()
            .map(|state| context.output(state.output).unwrap().bytes());
        bytes.flatten().copied().collect()
    };
    generate(&mut decoder, &[BEGIN, 5], 3, &mut Collector::default()).unwrap();
    assert!(caches(&decoder).iter().any(|&byte| byte != 0));
    decoder.reset().unwrap();
    assert!(caches(&decoder).iter().all(|&byte| byte == 0));
}

/// Pushes `bytes` and returns the edits.
fn type_bytes(editor: &mut LineEditor, bytes: &[u8]) -> Vec<Edit> {
    bytes.iter().map(|&byte| editor.push(byte)).collect()
}

#[test]
fn a_carriage_return_a_line_feed_or_both_end_a_line() {
    let mut editor = LineEditor::new();
    assert_eq!(
        type_bytes(&mut editor, b"hi\r"),
        [Edit::Echo(b'h'), Edit::Echo(b'i'), Edit::Enter]
    );
    assert_eq!(editor.take(), (&b"hi"[..], false));
    // The line feed after a carriage return ends nothing; a second one ends an empty line.
    assert_eq!(
        type_bytes(&mut editor, b"\n\n"),
        [Edit::Nothing, Edit::Enter]
    );
    assert_eq!(editor.take(), (&b""[..], false));
    assert_eq!(
        type_bytes(&mut editor, b"a\n"),
        [Edit::Echo(b'a'), Edit::Enter]
    );
    assert_eq!(editor.take(), (&b"a"[..], false));
}

#[test]
fn backspace_removes_a_whole_character_and_nothing_on_an_empty_line() {
    let mut editor = LineEditor::new();
    assert_eq!(type_bytes(&mut editor, b"\x08\x7F"), [Edit::Nothing; 2]);
    type_bytes(&mut editor, "aé日".as_bytes());
    assert_eq!(type_bytes(&mut editor, b"\x7F\x08"), [Edit::Erase; 2]);
    type_bytes(&mut editor, b"b\r");
    assert_eq!(editor.take(), (&b"ab"[..], false));
}

#[test]
fn escape_sequences_and_control_characters_are_dropped() {
    let mut editor = LineEditor::new();
    // Up, Left with a parameter, F1 (ESC O P), Alt+x, a tab and a bell.
    let keys = b"a\x1b[A\x1b[1;5D\x1bOP\x1bx\t\x07b";
    let edits = type_bytes(&mut editor, keys);
    let echoed: Vec<_> = edits
        .iter()
        .filter(|edit| **edit != Edit::Nothing)
        .collect();
    assert_eq!(echoed, [&Edit::Echo(b'a'), &Edit::Echo(b'b')]);
    editor.push(b'\r');
    assert_eq!(editor.take(), (&b"ab"[..], false));
}

#[test]
fn a_byte_that_cannot_continue_an_escape_sequence_is_processed() {
    let mut editor = LineEditor::new();
    // A lone ESC, then Enter.
    assert_eq!(
        type_bytes(&mut editor, b"x\x1b\r"),
        [Edit::Echo(b'x'), Edit::Nothing, Edit::Enter]
    );
    assert_eq!(editor.take(), (&b"x"[..], false));
    // ESC ESC [ A is one Up key.
    type_bytes(&mut editor, b"\x1b\x1b[Ab\r");
    assert_eq!(editor.take(), (&b"b"[..], false));
    // Enter inside a control sequence. After ESC O, Delete; after ESC, a UTF-8 character.
    assert_eq!(
        type_bytes(&mut editor, b"\x1b[1\r"),
        [Edit::Nothing, Edit::Nothing, Edit::Nothing, Edit::Enter]
    );
    assert_eq!(editor.take(), (&b""[..], false));
    type_bytes(&mut editor, b"\x1bO\x7fc\x1b\xc3\xa9\r");
    assert_eq!(editor.take(), ("cé".as_bytes(), false));
}

#[test]
fn a_full_line_drops_the_rest_and_says_so() {
    let mut editor = LineEditor::new();
    let mut text = vec![b'x'; LINE - 1];
    text.extend("é!".as_bytes());
    let edits = type_bytes(&mut editor, &text);
    // "é" needs 2 bytes and 1 is left: it is dropped whole, then "!".
    assert_eq!(edits[LINE - 1..], [Edit::Full, Edit::Nothing, Edit::Full]);
    editor.push(b'\r');
    assert_eq!(editor.take(), (&text[..LINE - 1], true));
    // The next line starts empty.
    type_bytes(&mut editor, b"y\r");
    assert_eq!(editor.take(), (&b"y"[..], false));
}

#[test]
fn commands_start_with_a_slash() {
    assert_eq!(command(b"Once upon a time"), None);
    assert_eq!(command(b"/limit 12"), Some(Command::Limit(Some(12))));
    assert_eq!(command(b"/ limit   7 "), Some(Command::Limit(Some(7))));
    assert_eq!(command(b"/limit 0"), Some(Command::Limit(None)));
    for help in [&b"/help"[..], b"/limit", b"/limit x", b"/limit12", b"/"] {
        assert_eq!(command(help), Some(Command::Help), "{help:?}");
    }
}
