use std::cell::Cell;
use std::rc::Rc;

use js_sys::{Array, Float32Array, Function, Int16Array, Object, Reflect};
use nanoaudio_web::{CAPACITY, Configuration, Consumer, Format, Input, Port, Sink, Worklet};
use nanoglia::Global;
use nanoglia_example_keyword_spotting::{HOP_LENGTH, LABELS, SAMPLE_RATE, Scores, Spotter};
use wasm_bindgen::prelude::*;
use web_sys::{AudioContext, Performance};

use crate::STRIDE;

/// The captured stream: 16 kHz, mono, 16-bit. The worklet resamples the microphone to it when
/// the browser opens the audio context at another rate.
const STREAM: Configuration = Configuration::new(SAMPLE_RATE, 1, Format::I16);

/// The page starts to skip blocks when one arrives later than this, in seconds after its
/// capture.
const LATE: f64 = 0.5;

/// Once it skips blocks, the page skips them until one arrives earlier than this, in seconds
/// after its capture. Without this margin, a page that needs a little more than one hop of time
/// per block would process two blocks, skip one and start a new window again and again, and
/// never fill a window.
const CAUGHT_UP: f64 = 0.25;

/// The number of frames of a render quantum of an audio worklet.
const RENDER_QUANTUM: f64 = 128.0;

/// The longest time between two blocks in a row, in seconds, before the page counts a gap, for an
/// audio context at `context_rate`: one hop and two render quanta (36 ms at 16 kHz, 25.3 ms at
/// 48 kHz).
///
/// Two blocks complete one hop (20 ms) apart, give or take one render quantum (8 ms at 16 kHz,
/// 2.7 ms at 48 kHz): a block completes in the render quantum that holds its last sample. The
/// second quantum is a margin, so that normal blocks never pass the limit. A time between blocks
/// does not tell one dropped render quantum from this jitter, so the limit catches a longer hold
/// of the worklet, not every dropped quantum: the overrun count shows those. Web Audio gives no
/// rate below 3 kHz; a rate that is not a number gives the largest limit, and no gap is counted.
fn gap_limit(context_rate: f32) -> f64 {
    HOP_LENGTH as f64 / SAMPLE_RATE as f64 + 2.0 * RENDER_QUANTUM / f64::from(context_rate.max(1.0))
}

/// In the audio worklet: collects the captured samples into blocks of one hop and posts each
/// block to the page, as `[samples, time]`: an `Int16Array` and the `currentTime` of the audio
/// context in the render quantum that completed the block.
///
/// It empties the ring buffer of the worklet after each render quantum. A page that falls behind
/// does not fill the ring buffer: the queue of messages grows instead, and the page measures its
/// delay from the time of each block. If a post fails, the block keeps its time and the next
/// render quantum posts it again; the samples captured meanwhile fill the ring buffer, and
/// `nanoaudio-web` counts the render quanta that it drops as overruns. A post held longer than
/// the gap limit makes the next block complete late, and the page starts a new window there,
/// whether or not the ring buffer dropped samples. Only an overrun loses samples, and a short one
/// may stay inside the limit.
struct Forward {
    block: [u8; 2 * HOP_LENGTH],
    len: usize,
    /// The `currentTime` of the render quantum that completed the block.
    time: JsValue,
}

impl Sink for Forward {
    fn drain(&mut self, consumer: &mut Consumer<'_, CAPACITY>, port: &Port) {
        loop {
            if self.len == self.block.len() {
                let mut samples = [0; HOP_LENGTH];
                for (sample, bytes) in samples.iter_mut().zip(self.block.as_chunks().0) {
                    *sample = i16::from_le_bytes(*bytes);
                }
                let array = Int16Array::from(samples.as_slice());
                let message = Array::of2(&array, &self.time);
                if port
                    .post_with_transfer(&message, &Array::of1(&array.buffer()))
                    .is_err()
                {
                    return;
                }
                self.len = 0;
            }
            let count = consumer.read(&mut self.block[self.len..]);
            if count == 0 {
                return;
            }
            self.len += count;
            if self.len == self.block.len() {
                // `currentTime` is a global of the audio worklet.
                self.time = Reflect::get(&js_sys::global(), &"currentTime".into())
                    .unwrap_or(JsValue::UNDEFINED);
            }
        }
    }
}

/// The sink of the audio worklet: its name is the factory that [`start`] gives `nanoaudio-web`.
#[wasm_bindgen]
pub fn forward() -> Worklet {
    Worklet::input(Forward {
        block: [0; 2 * HOP_LENGTH],
        len: 0,
        time: JsValue::UNDEFINED,
    })
}

/// The mean of the last `N` measurements, in milliseconds. Browsers round `performance.now()`,
/// to 0.1 ms or more without cross-origin isolation, so one measurement of a short task is mostly
/// 0 or one step; the mean of many is close to the real time.
struct Mean<const N: usize> {
    values: [f64; N],
    next: usize,
    len: usize,
}

impl<const N: usize> Mean<N> {
    fn new() -> Self {
        Self {
            values: [0.0; N],
            next: 0,
            len: 0,
        }
    }

    fn add(&mut self, value: f64) {
        self.values[self.next] = value;
        self.next = (self.next + 1) % N;
        self.len = (self.len + 1).min(N);
    }

    fn get(&self) -> f64 {
        self.values[..self.len].iter().sum::<f64>() / self.len.max(1) as f64
    }
}

/// What the page knows about the blocks, shared by the [`Listener`] and the [`Session`].
#[derive(Default)]
struct Delay {
    /// The time between the capture of the last block and its arrival on the page, in seconds.
    last: Cell<f64>,
    /// The number of blocks that the page skipped because they arrived late ([`LATE`],
    /// [`CAUGHT_UP`]).
    skipped: Cell<u32>,
    /// The number of messages from the worklet that are not a block of [`HOP_LENGTH`] samples
    /// and its time.
    invalid: Cell<u32>,
}

/// What runs on the page for each block that the worklet posts.
struct Listener {
    spotter: Spotter<Global>,
    performance: Performance,
    context: AudioContext,
    delay: Rc<Delay>,
    /// The time of the previous block.
    previous: Option<f64>,
    /// The longest time between two blocks in a row before the window has a gap, in seconds.
    gap_limit: f64,
    /// The page skips the blocks that arrive, until one arrives earlier than [`CAUGHT_UP`].
    skipping: bool,
    /// Samples are missing since the last block that the page processed: skipped blocks, or
    /// samples that the worklet dropped. The window has a gap.
    gap: bool,
    /// The time of one MFCC frame, over the last second of frames.
    frame: Mean<50>,
    /// The time of one inference, over the last second of inferences.
    inference: Mean<10>,
    on_result: Function,
}

impl Listener {
    fn receive(&mut self, data: JsValue) {
        let Some((block, time)) = parse(data) else {
            self.delay
                .invalid
                .set(self.delay.invalid.get().saturating_add(1));
            return;
        };
        if self
            .previous
            .replace(time)
            .is_some_and(|previous| time - previous > self.gap_limit)
        {
            self.gap = true;
        }

        let delay = self.context.current_time() - time;
        self.delay.last.set(delay);
        if self.skipping {
            self.skipping = delay >= CAUGHT_UP;
        } else {
            self.skipping = delay > LATE;
        }
        if self.skipping {
            self.delay
                .skipped
                .set(self.delay.skipped.get().saturating_add(1));
            self.gap = true;
            return;
        }
        if self.gap {
            // The frames before the gap are not followed by the next frames: start a new window.
            self.spotter.clear();
            self.gap = false;
        }

        let mut samples = [0; HOP_LENGTH];
        block.copy_to(&mut samples);
        let start = self.performance.now();
        let frames = self.spotter.push(&samples);
        let end = self.performance.now();
        if frames > 0 {
            self.frame.add((end - start) / frames as f64);
        }
        if !self.spotter.is_due() {
            return;
        }
        let result = self.spotter.classify();
        self.inference.add(self.performance.now() - end);
        let report = match result {
            Ok(Some(scores)) => self.report(&scores),
            // `is_due` says that the window is full: this does not happen.
            Ok(None) => return,
            Err(error) => Err(JsError::new(&error.to_string()).into()),
        };
        let _ = match report {
            Ok(report) => self.on_result.call1(&JsValue::NULL, &report),
            Err(error) => self.on_result.call2(&JsValue::NULL, &JsValue::NULL, &error),
        };
    }

    fn report(&self, scores: &Scores) -> Result<JsValue, JsValue> {
        let report = Object::new();
        Reflect::set(&report, &"keyword".into(), &scores.keyword().into())?;
        Reflect::set(&report, &"score".into(), &scores.score().into())?;
        let probabilities = Float32Array::from(scores.probabilities.as_slice());
        Reflect::set(&report, &"scores".into(), &probabilities)?;
        Reflect::set(
            &report,
            &"frameMilliseconds".into(),
            &self.frame.get().into(),
        )?;
        Reflect::set(
            &report,
            &"inferenceMilliseconds".into(),
            &self.inference.get().into(),
        )?;
        Ok(report.into())
    }
}

/// The block of a message from the worklet, `[samples, time]`, and its time.
fn parse(data: JsValue) -> Option<(Int16Array, f64)> {
    let message = data.dyn_into::<Array>().ok()?;
    let block = message.get(0).dyn_into::<Int16Array>().ok()?;
    let time = message.get(1).as_f64()?;
    (block.length() as usize == HOP_LENGTH).then_some((block, time))
}

/// The labels of the classes, in the order of the scores.
#[wasm_bindgen]
pub fn labels() -> Array {
    LABELS
        .iter()
        .map(|label| JsValue::from_str(label))
        .collect()
}

/// The number of inferences per second.
#[wasm_bindgen]
pub fn inferences_per_second() -> u32 {
    SAMPLE_RATE / (HOP_LENGTH * STRIDE) as u32
}

/// A running capture: dropping it (`free()` in JavaScript) stops the microphone.
#[wasm_bindgen]
pub struct Session {
    input: Input,
    delay: Rc<Delay>,
}

#[wasm_bindgen]
impl Session {
    /// The time between the capture of the last block, the start of the render quantum that
    /// completed it in the worklet, and its arrival on the page, in milliseconds. It grows when
    /// the page cannot process the blocks as fast as the microphone gives them.
    pub fn delay_milliseconds(&self) -> f64 {
        self.delay.last.get() * 1000.0
    }

    /// The number of blocks that the page skipped because they arrived late. The page starts to
    /// skip when a block arrives more than 0.5 s after its capture, and stops when one arrives
    /// less than 0.25 s after it. After the skipped blocks, the page starts a new window: the
    /// next result comes one second later.
    pub fn skipped(&self) -> u32 {
        self.delay.skipped.get()
    }

    /// The number of messages from the worklet that the page ignored because they are not a
    /// block of 320 samples and its time. It stays 0 unless a message has another shape, for
    /// example when the worklet cannot read the `currentTime` of the audio context.
    pub fn invalid(&self) -> u32 {
        self.delay.invalid.get()
    }

    /// The number of render quanta whose samples the worklet dropped because its ring buffer was
    /// full. The worklet empties the ring buffer after each render quantum, so this stays 0 while
    /// it can post its blocks: a slow page shows in
    /// [`delay_milliseconds`](Self::delay_milliseconds) and [`skipped`](Self::skipped) instead.
    pub fn overruns(&self) -> u32 {
        self.input.overruns()
    }

    /// The sample rate of the audio context, in Hz: the worklet resamples it to 16 kHz.
    pub fn device_sample_rate(&self) -> u32 {
        self.input.device_sample_rate()
    }
}

/// Loads the model, asks for the microphone and starts the worklet. Calls `on_result(report)`
/// after each inference, with `report.keyword`, `report.score`, `report.scores` (one probability
/// per label), `report.frameMilliseconds` and `report.inferenceMilliseconds`, or
/// `on_result(null, error)` if the inference fails. Call it from a user gesture: browsers start
/// audio only after one.
#[wasm_bindgen]
pub async fn start(on_result: Function) -> Result<Session, JsValue> {
    let spotter = Spotter::new_in(Global)
        .map_err(|error| JsError::new(&error.to_string()))?
        .with_stride(STRIDE);
    let performance = web_sys::window()
        .and_then(|window| window.performance())
        .ok_or_else(|| JsError::new("the page has no performance.now()"))?;
    let input = Input::open(STREAM, "forward").await?;
    let delay = Rc::new(Delay::default());
    let mut listener = Listener {
        spotter,
        performance,
        context: input.context().clone(),
        delay: delay.clone(),
        previous: None,
        gap_limit: gap_limit(input.context().sample_rate()),
        skipping: false,
        gap: false,
        frame: Mean::new(),
        inference: Mean::new(),
        on_result,
    };
    input.set_on_message(move |data| listener.receive(data));
    // A browser can open the audio context suspended, for example when the permission prompt
    // outlived the user gesture: the worklet would then never run. Resume it.
    input.play().await?;
    Ok(Session { input, delay })
}
