# Keyword spotting with nanoaudio and nanoglia

16 kHz audio samples in, keyword and score out:
[nanoaudio](https://github.com/AlixANNERAUD/nanoaudio) computes the MFCC features, nanoglia runs
the MLPerf Tiny keyword-spotting model. This directory holds the library and its tests, run on
the host.

| Path | Contents |
| --- | --- |
| `keyword-spotting/` | The library: 16 kHz samples in, keyword and score out. `Spotter` computes the MFCC frames with `nanoaudio-analysis`, keeps a window of 49 frames, normalizes and quantizes it, runs the model with nanoglia and returns the probability of each label. `no_std`, every byte of dynamic memory from the allocator that the caller passes; tested on the host. |
| `keyword-spotting/clips/` | Four one-second clips of the Speech Commands test set, for the tests (CC BY 4.0, see [its README](keyword-spotting/clips/README.md)). |

The example is a Cargo workspace of its own, outside the library workspace.

## The model and its features

The model is `testdata/mlperf-tiny/kws_ref_model.tflite`, the DS-CNN of
[MLPerf Tiny](https://github.com/mlcommons/tiny) (Apache-2.0, see
`testdata/mlperf-tiny/LICENSE`), embedded in the library at build time. Its input is int8
`[1, 49, 10, 1]`, its output the int8 probabilities of 12 classes, in the order of `word_labels`
in `benchmark/training/keyword_spotting/get_dataset.py`: `down`, `go`, `left`, `no`, `off`,
`on`, `right`, `stop`, `up`, `yes`, `silence` (background noise) and `unknown` (any other word).

The features are those of the training pipeline in `get_dataset.py`:

1. Each one-second clip, 16000 samples at 16 kHz, is divided by its largest sample.
2. The MFCC of `tf.signal`: frames of 640 samples under a periodic Hann window, a hop of 320
   samples, a 1024-point transform, the magnitude of each bin, 40 mel bands from 20 Hz to
   4000 Hz, `log(mel + 1e-6)`, the DCT, the first 10 coefficients: 49 frames per second.
3. The quantization with the scale and the zero point of the input of the model.

`KeywordSpottingMfcc` of `nanoaudio-analysis` does step 2: its tests compare it with reference
vectors that `tf.signal` wrote. The library reads the scale and the zero point from the model
(`golden.rs` checks them against `case.json`), and rounds half away from zero as TFLite does.

Step 1 needs the whole second before the first frame. A stream cannot divide each frame again
for every window, so the window does the same thing after the MFCC. A gain `g` on the audio adds
`ln g` to each logarithm, and the DCT of `tf.signal` turns this constant into
`sqrt(2 * 40) * ln g` on the first coefficient only. The window keeps the frames of the audio as
it comes and the largest sample of each frame, and subtracts `sqrt(80) * ln(peak)` from the
first coefficient of each frame, with `peak` the largest sample of the last second. The result
is the MFCC of the divided audio, except where a mel energy is close to the `1e-6` offset.

## Tests

```sh
mise run example-keyword-spotting-web
```

- `keyword-spotting/tests/golden.rs`: the inference alone. The three int8 inputs of
  `testdata/mlperf-tiny/golden/kws_ref_model` must give the outputs of LiteRT's reference
  kernels, byte for byte.
- `keyword-spotting/tests/clips.rs`: end to end on real speech. Each clip of `clips/` (`yes`,
  `no`, `stop`, `silence`) must give its keyword with a probability above 0.9: pushed at once,
  pushed one hop at a time (the same scores), and at 1/8 and 1/64 of its level (the
  normalization of the window). A window that is not full gives no scores. A stream of silence,
  `yes` and silence, pushed one hop at a time with an inference every 5 frames, gives `yes` only
  in the windows that hold some of the word, and the scores of each clip alone in the windows
  that hold exactly one clip.
- Unit tests of the window: order of the frames, normalization.

## Limits

- The model knows 10 words, from one-second clips of the Speech Commands dataset. Other words
  give `unknown`, and its accuracy with another microphone or in another room is not measured.
- A spotter that runs the model several times per second gives several results for one word,
  and a word cut by the edge of the window can give a wrong one: the library does not average.
- A muted microphone that gives exact zeros is not in the training data: the window keeps the
  logarithm finite, but the scores mean nothing.
- `nanoaudio-analysis` comes from a commit of the `main` branch of nanoaudio, not from
  crates.io: no release of nanoaudio has `KeywordSpottingMfcc` yet.
