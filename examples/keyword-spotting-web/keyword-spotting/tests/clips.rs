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
    spotter.classify().unwrap()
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

        // A quieter microphone: the window normalization gives the keyword again.
        let quiet: Vec<i16> = samples.iter().map(|sample| sample / 8).collect();
        let quiet = spot(&mut spotter, &quiet, HOP_LENGTH);
        assert_eq!(quiet.keyword(), keyword, "{name}, quiet: {quiet:?}");
        assert!(quiet.score() > 0.9, "{name}, quiet: {quiet:?}");
    }
}
