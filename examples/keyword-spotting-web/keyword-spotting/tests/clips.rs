//! From the WAV file to the keyword, on real speech: the one-second clips of `clips/`, from the
//! test set of the Speech Commands dataset, through the MFCC of nanoaudio and the model.

use nanoaudio_core::codec::Decoder;
use nanoaudio_wav::{WavDecoder, WavHeader};
use nanoglia::Arena;
use nanoglia_example_keyword_spotting::{FRAMES, HOP_LENGTH, SAMPLE_RATE, Scores, Spotter};

/// Each clip and the keyword that it holds.
const CLIPS: [(&str, &str); 4] = [
    ("yes", "yes"),
    ("no", "no"),
    ("stop", "stop"),
    ("silence", "silence"),
];

fn read(name: &str) -> Vec<i16> {
    let path = format!("{}/clips/{name}.wav", env!("CARGO_MANIFEST_DIR"));
    let file = std::fs::read(&path).unwrap();
    let header = WavHeader::parse(&file).unwrap();
    assert_eq!(header.configuration.sample_rate, SAMPLE_RATE, "{path}");
    assert_eq!(header.configuration.channels, 1, "{path}");
    let mut decoder = WavDecoder::<i16>::new(&header).unwrap();
    let mut samples = vec![0; header.frames()];
    let mut input = &file[header.data_offset..];
    let mut len = 0;
    while len < samples.len() {
        let progress = decoder.decode(input, &mut samples[len..]).unwrap();
        assert!(progress.produced > 0, "{path}");
        input = &input[progress.consumed..];
        len += progress.produced;
    }
    samples
}

/// Pushes `samples` in blocks of `block` samples, and runs the model once at the end.
fn spot(spotter: &mut Spotter<&Arena>, samples: &[i16], block: usize) -> Scores {
    spotter.clear();
    let frames: usize = samples.chunks(block).map(|block| spotter.push(block)).sum();
    // One second of audio: exactly the 49 frames of the model, as in the training.
    assert_eq!(frames, FRAMES);
    assert!(spotter.is_due());
    spotter.classify().unwrap().unwrap()
}

#[test]
fn each_clip_gives_its_keyword() {
    let mut memory = vec![0; 32 * 1024];
    let arena = Arena::new(&mut memory);
    let mut spotter = Spotter::new_in(&arena).unwrap();
    for (name, keyword) in CLIPS {
        let samples = read(name);
        assert_eq!(samples.len(), SAMPLE_RATE as usize, "{name}");
        let scores = spot(&mut spotter, &samples, samples.len());
        assert_eq!(scores.keyword(), keyword, "{name}: {scores:?}");
        assert!(scores.score() > 0.9, "{name}: {scores:?}");
        println!("{name}: {} {:.3}", scores.keyword(), scores.score());

        // The page pushes one hop at a time: the same frames, the same scores.
        assert_eq!(spot(&mut spotter, &samples, HOP_LENGTH), scores, "{name}");

        // Quieter microphones: the window normalization gives the keyword again.
        for divisor in [8, 64] {
            let quiet: Vec<i16> = samples.iter().map(|sample| sample / divisor).collect();
            let quiet = spot(&mut spotter, &quiet, HOP_LENGTH);
            println!(
                "{name} / {divisor}: {} {:.3}",
                quiet.keyword(),
                quiet.score()
            );
            assert_eq!(quiet.keyword(), keyword, "{name} / {divisor}: {quiet:?}");
            assert!(quiet.score() > 0.9, "{name} / {divisor}: {quiet:?}");
        }
    }
}

#[test]
fn a_partial_window_gives_no_scores() {
    let mut memory = vec![0; 32 * 1024];
    let arena = Arena::new(&mut memory);
    let mut spotter = Spotter::new_in(&arena).unwrap();
    let samples = read("yes");
    let (first, last) = samples.split_at(samples.len() - HOP_LENGTH);
    assert_eq!(spotter.push(first), FRAMES - 1);
    assert!(!spotter.is_due());
    assert_eq!(spotter.classify().unwrap(), None);
    assert_eq!(spotter.push(last), 1);
    assert!(spotter.is_due());
    assert_eq!(spotter.classify().unwrap().unwrap().keyword(), "yes");
}

/// One second of silence, `yes`, one second of silence, pushed one hop at a time with an
/// inference every 5 frames, as the page does: `yes` comes only from the windows that hold some
/// of the word, and the windows that hold exactly one clip give the scores of that clip alone.
#[test]
fn a_stream_gives_each_keyword_at_its_time() {
    let mut memory = vec![0; 32 * 1024];
    let arena = Arena::new(&mut memory);
    let mut spotter = Spotter::new_in(&arena).unwrap();
    let silence = read("silence");
    let yes = read("yes");
    let alone = [
        spot(&mut spotter, &silence, silence.len()),
        spot(&mut spotter, &yes, yes.len()),
    ];

    spotter.clear();
    let mut spotter = spotter.with_stride(5);
    let stream = [&silence[..], &yes[..], &silence[..]].concat();
    // The first sample of each window, and its scores. A window covers one second: frame `n`
    // starts at sample `HOP_LENGTH * n`.
    let mut results = Vec::new();
    let mut frames = 0;
    for block in stream.chunks(HOP_LENGTH) {
        frames += spotter.push(block);
        if spotter.is_due() {
            let start = HOP_LENGTH * (frames - FRAMES);
            results.push((start, spotter.classify().unwrap().unwrap()));
        }
    }

    let second = SAMPLE_RATE as usize;
    for (start, scores) in &results {
        // Only a window that holds some of the word, from 1 s to 2 s, may give `yes`.
        if scores.keyword() == "yes" {
            assert!(0 < *start && *start < 2 * second, "{start}: {scores:?}");
        }
    }
    // The stride of 5 frames, 1600 samples, puts a window on each second of the stream.
    let at = |start| results.iter().find(|result| result.0 == start).unwrap().1;
    assert_eq!(at(0), alone[0]);
    assert_eq!(at(second), alone[1]);
    assert_eq!(at(2 * second), alone[0]);
}
