# Keyword spotting in the browser

Say a word into the microphone, and the page shows the keyword that it recognizes.
[nanoaudio](https://github.com/AlixANNERAUD/nanoaudio) captures the audio and computes its
Mel-frequency cepstral coefficients (MFCC), nanoglia runs the MLPerf Tiny keyword-spotting model:
both in WebAssembly, in the page. No audio leaves the browser.

| Path | Contents |
| --- | --- |
| `keyword-spotting/` | The library: 16 kHz samples in, keyword and score out. `Spotter` computes the MFCC frames with `nanoaudio-analysis`, keeps a window of 49 frames, normalizes and quantizes it, runs the model with nanoglia and returns the probability of each label. `no_std`, every byte of dynamic memory from the allocator that the caller passes; tested on the host. |
| `keyword-spotting/clips/` | Four one-second clips of the Speech Commands test set, for the tests (CC BY 4.0, see [its README](keyword-spotting/clips/README.md)). |
| `web/` | The page: `src/lib.rs` (the stride of the inferences), `src/page.rs` (the worklet sink and the page code, compiled for `wasm32-unknown-unknown` only) and `index.html`. |

The example is a Cargo workspace of its own, outside the library workspace.

## Build and open the page

```sh
mise run example-keyword-spotting-web
python3 -m http.server 8000 --directory examples/keyword-spotting-web/web
```

Then open <http://localhost:8000>, click **Start listening** and let the page use the
microphone. `localhost` counts as a secure context, which the microphone needs; on another
host, serve the page over HTTPS.

The mise task runs the host tests, then builds the page with SIMD128 and writes the module and
its JavaScript bindings into `web/pkg/` (not committed). To build without mise, follow
[Run in the browser](../../documentation/how-to-guides/run-in-the-browser.md) to get a C compiler
for CMSIS-NN (wasi-sdk), install `wasm-bindgen-cli` at the version of the `wasm-bindgen` crate in
`Cargo.lock` (0.2.130), then, from this directory:

```sh
cargo build --release --target wasm32-unknown-unknown -p nanoglia-example-keyword-spotting-web
wasm-bindgen --target web --out-dir web/pkg \
    target/wasm32-unknown-unknown/release/nanoglia_example_keyword_spotting_web.wasm
```

`.cargo/config.toml` turns on SIMD128 for this target. A `RUSTFLAGS` variable replaces it: add
`-C target-feature=+simd128` to it. Current versions of Chrome, Firefox and Safari run SIMD128.

## The model and its features

The model is `testdata/mlperf-tiny/kws_ref_model.tflite`, the depthwise separable convolutional
neural network (DS-CNN) of [MLPerf Tiny](https://github.com/mlcommons/tiny) (Apache-2.0, see
`testdata/mlperf-tiny/LICENSE`), embedded in the library at build time. Its input is int8
`[1, 49, 10, 1]`, its output the int8 probabilities of 12 classes, in the order of the labels of
the `speech_commands` dataset of TensorFlow Datasets, which the training uses: `down`, `go`,
`left`, `no`, `off`, `on`, `right`, `stop`, `up`, `yes`, `silence` (background noise) and
`unknown` (any other word).

The features are those of the training pipeline in
`benchmark/training/keyword_spotting/get_dataset.py`:

1. Each one-second clip, 16000 samples at 16 kHz, is divided by its largest sample.
2. The MFCC of `tf.signal`: frames of 640 samples under a periodic Hann window, a hop of 320
   samples, a 1024-point transform, the magnitude of each bin, 40 mel bands from 20 Hz to
   4000 Hz, `log(mel + 1e-6)`, the discrete cosine transform (DCT), the first 10 coefficients:
   49 frames per second.
3. The quantization with the scale and the zero point of the input of the model.

`KeywordSpottingMfcc` of `nanoaudio-analysis` does step 2: its tests compare it with reference
vectors that `tf.signal` wrote. The library reads the scale and the zero point from the model
(`golden.rs` checks that they are equal to those of `case.json`), and rounds half away from zero
as TFLite does.

Step 1 needs the whole second before the first frame. A stream cannot divide each frame again
for every window, so the window does the same thing after the MFCC. A gain `g` on the audio adds
`ln g` to each logarithm, and the DCT of `tf.signal` turns this constant into
`sqrt(2 * 40) * ln g` on the first coefficient only. The window keeps the frames of the audio as
it comes and the largest sample of each frame, and subtracts `sqrt(80) * ln(peak)` from the
first coefficient of each frame, with `peak` the largest sample of the last second. The result
is the MFCC of the divided audio, except where a mel energy is close to the `1e-6` offset.

## How the page works

1. `nanoaudio-web` opens an audio context at 16 kHz and the microphone, with echo cancellation,
   noise suppression and automatic gain off. If the browser opens the context at another rate,
   its worklet resamples to 16 kHz.
2. The audio worklet, on the audio thread, runs its own instance of the WebAssembly module: the
   sink `forward` collects 320 samples, one hop, and posts them to the page with the
   `currentTime` of the render quantum that completed the block.
3. The page runs the `Spotter` on each block: one MFCC frame, and every 5 frames (100 ms) an
   inference on the last 49 frames. It shows the probability of each class, and the last
   keyword with a probability of 0.8 or more (never `silence` or `unknown`).
4. The page measures each MFCC frame and each inference with `performance.now()`, and shows the
   mean of the last 50 frames and of the last 10 inferences: browsers round `performance.now()`,
   so one measurement of a short task means little.
5. The page subtracts the time of each block from the `currentTime` of the audio context: the
   delay of the block, which it shows. When a block arrives more than 0.5 s after its capture,
   the page skips the blocks and counts them, until one arrives less than 0.25 s after its
   capture. Without this margin, a page that needs a little more than 20 ms per block would
   process two blocks, skip one, and never fill a window.
6. The page starts a new window after skipped blocks, and when two blocks in a row completed
   more than one hop and two render quanta apart (36 ms with an audio context at 16 kHz, 25.3 ms
   at 48 kHz): samples between them may be missing. One dropped render quantum can stay inside
   this limit; the overrun count shows it. The page counts the messages that are not a block
   and its time, and ignores them.

The inference runs on the page, not in the worklet. Work on the audio thread must end within
each render quantum of 128 samples, 8 ms at 16 kHz, or audio is lost, and the inference is the
longest task of the pipeline. On the page, a slow inference only delays the result, while the
worklet keeps capturing. The page also shows the results: the worklet would have to post them
to the page anyway.

The worklet empties its ring buffer after each render quantum, so a page that falls behind does
not make the ring buffer overflow: the blocks wait in the queue of messages of the page instead.
The delay and the skipped blocks show it. The overrun count of `nanoaudio-web` stays 0 unless the
worklet cannot post a block: it keeps the block and its time, tries again after the next render
quantum, and the ring buffer fills in the meantime. A post held longer than one hop and two
render quanta (36 ms with an audio context at 16 kHz) makes the next block complete late, and
the page starts a new window there, even if no samples were dropped.

## Tests

```sh
mise run example-keyword-spotting-web
```

- `keyword-spotting/tests/golden.rs`: the inference alone. The three int8 inputs of
  `testdata/mlperf-tiny/golden/kws_ref_model` must give the outputs of LiteRT's reference
  kernels, byte for byte.
- `keyword-spotting/tests/clips.rs`: end to end on real speech. Each clip of `clips/` (`yes`,
  `no`, `stop`, `silence`) must give its keyword with a probability above 0.9: pushed at once,
  pushed one hop at a time as the page does (the same scores), and at 1/8 and 1/64 of its level
  (the normalization of the window). A window that is not full gives no scores. A stream of
  silence, `yes` and silence, pushed one hop at a time with an inference every 5 frames, gives
  `yes` only in the windows that hold some of the word, and the scores of each clip alone in the
  windows that hold exactly one clip.
- Unit tests of the window: order of the frames, normalization.

The page itself has no automated test. It was run in headless Chromium (chrome-headless-shell
158) on Linux arm64, with the clips as a fake microphone (`--use-file-for-fake-audio-capture`):
it showed `yes`, `no` and `stop` in turn. The delay of the last block stayed between 0 and
24 ms, with no skipped block, no invalid message and no overrun.

## Limits

- The model knows 10 words, from one-second clips of the Speech Commands dataset. Other words
  give `unknown`, and its accuracy with another microphone or in another room is not measured.
- The page runs the model on the last second, 10 times per second, without averaging: one word
  gives several results in a row, and a word cut by the edge of the window can give a wrong
  one.
- Exact zeros, from a muted microphone or a clip padded with zeros, do not give the features of
  the training. The training keeps `log(1e-6)` in the frames of zeros whatever the level of the
  clip; the window shifts their first coefficient by the peak of the window, as for the other
  frames. The window keeps the logarithm finite, but the scores of these windows mean little.
- The times are those of the browser on the computer that opens the page, not of a
  microcontroller: see [Performance](../../documentation/reference/performance.md) for the
  figures of an Arduino Nano 33 BLE (Cortex-M4F).
- `nanoaudio-analysis` and `nanoaudio-web` come from a commit of the `main` branch of nanoaudio,
  not from crates.io: no release of nanoaudio has `KeywordSpottingMfcc` yet.
