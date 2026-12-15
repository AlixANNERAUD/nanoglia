//! A small decoder-only language model on an Arduino Nano 33 BLE (nRF52840, Cortex-M4F), behind
//! its USB serial port: the user types the beginning of a text, the firmware streams the tokens
//! the model generates after it, then the number of tokens and the time per step.
//!
//! The model and the vocabulary are embedded at build time (`build.rs`). Everything that does not
//! touch the board (the tokenizer, the decoder, the generation loop, the line editor) is in the library
//! `nanoglia-example-language-model`, tested on the host. This file holds the board:
//!
//! | What | How |
//! | --- | --- |
//! | Link | USB CDC-ACM (embassy-usb on embassy-nrf's driver), polled by hand between the steps of the model: no executor. |
//! | Clock | HFCLK from the 32 MHz crystal (HFXO), which USB needs; the core runs at 64 MHz; `DWT.CYCCNT` times the steps. |
//! | Memory | The RAM between the static data and the 24 KiB of the stack (`memory.x`), given to nanoglia as one `Arena`. |
//! | Stack | Filled with a pattern at the start; each answer reports how deep the stack went, from the first word that lost the pattern. |
//! | Bootloader | `GPREGRET = 0xB0` then a system reset, as the Arduino core does on the 1200 baud touch (the port opened at 1200 baud and closed); the firmware does the same on the touch, and after a panic or a fault. |
//! | Start | The bootloader jumps here without resetting the peripherals: `main` first turns off what it left on, as the board runner of `hardware/nano33ble` does, so that `embassy_nrf::init` starts from the state after a reset. |
//!
//! No board has run this firmware.

#![no_std]
#![no_main]

use core::fmt::{self, Write as _};
use core::future::Future;
use core::pin::{Pin, pin};
use core::task::{Context, Poll, Waker};
use cortex_m::peripheral::DWT;
use cortex_m_rt::entry;
use embassy_nrf::usb::vbus_detect::{self, HardwareVbusDetect};
use embassy_nrf::usb::{self, Driver};
use embassy_nrf::{bind_interrupts, pac, peripherals};
use embassy_usb::class::cdc_acm::{CdcAcmClass, Receiver, Sender, State};
use nanoglia::{Allocator, Arena, GraphHandle};
use nanoglia_example_language_model::text::NUMBER_BYTES;
use nanoglia_example_language_model::{
    Command, Decoder, Edit, LINE, LineEditor, Listener, Loaded, Report, SetupError, Tokenizer,
    Vocabulary, command, generate, load,
};

/// A vocabulary file of llama2.c embedded at build time, with the tables of [`Vocabulary`].
struct EmbeddedVocabulary {
    /// The name of the file.
    name: &'static str,
    file: &'static [u8],
    offsets: &'static [u32],
    sorted: &'static [u32],
}

// `VOCABULARY`, written by build.rs.
include!(concat!(env!("OUT_DIR"), "/vocabulary.rs"));

bind_interrupts!(struct Irqs {
    USBD => usb::InterruptHandler<peripherals::USBD>;
    CLOCK_POWER => vbus_detect::InterruptHandler;
});

/// The model bytes, aligned for their constant buffers.
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(env!("NANOGLIA_MODEL_PATH")));

/// `DFU_MAGIC_SERIAL_ONLY_RESET` of ArduinoCore-mbed: in `GPREGRET` at a reset, it keeps the
/// bootloader waiting for a firmware.
const BOOTLOADER_MAGIC: u32 = 0xB0;
/// The core clock, in hertz.
const CPU_HZ: u32 = 64_000_000;
/// Time the host has to read a packet, in cycles (one second).
const WRITE_TIMEOUT: u32 = CPU_HZ;
/// Time a clock has to stop once asked, in cycles: far more than it takes.
const CLOCK_STOP: u32 = CPU_HZ / 10;
/// Size of a USB packet of the port, in bytes.
const PACKET: usize = 64;

/// Turns off the peripherals the bootloader leaves on: it jumps to the application without
/// resetting them. After a reset this changes nothing. The same as `quiesce` of
/// `hardware/nano33ble`.
fn quiesce() {
    let ppi = pac::PPI;
    ppi.chenclr().write(|w| w.0 = !0);
    for group in 0..6 {
        ppi.tasks_chg(group).dis().write_value(1);
        ppi.chg(group).write(|w| w.0 = 0);
    }
    pac::USBD.intenclr().write(|w| w.0 = !0);
    pac::USBD.enable().write(|w| w.0 = 0);
    pac::CLOCK.intenclr().write(|w| w.0 = !0);
    pac::RTC1.tasks_stop().write_value(1);
    pac::RTC1.intenclr().write(|w| w.0 = !0);
    pac::RTC1.evtenclr().write(|w| w.0 = !0);
    pac::UARTE0.intenclr().write(|w| w.0 = !0);
    pac::UARTE0.enable().write(|w| w.0 = 0);
}

/// Stops both clocks and clears their events, so that `embassy_nrf::init` can select, start and
/// wait for each. The wait is bounded by the cycle counter.
fn stop_clocks() {
    let clock = pac::CLOCK;
    clock.tasks_lfclkstop().write_value(1);
    clock.tasks_hfclkstop().write_value(1);
    let start = DWT::cycle_count();
    // LFCLKSTAT.STATE (bit 16): the LFCLK runs. HFCLKSTAT.SRC (bit 0): the HFCLK is the crystal.
    while (clock.lfclkstat().read().0 & (1 << 16) != 0 || clock.hfclkstat().read().0 & 1 != 0)
        && DWT::cycle_count().wrapping_sub(start) < CLOCK_STOP
    {}
    clock.events_lfclkstarted().write_value(0);
    clock.events_hfclkstarted().write_value(0);
}

/// Resets into the bootloader, which then waits for `bossac`.
fn reset_into_bootloader() -> ! {
    cortex_m::interrupt::disable();
    pac::POWER.gpregret().write(|w| w.0 = BOOTLOADER_MAGIC);
    cortex_m::peripheral::SCB::sys_reset()
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    reset_into_bootloader()
}

#[cortex_m_rt::exception]
unsafe fn HardFault(_: &cortex_m_rt::ExceptionFrame) -> ! {
    reset_into_bootloader()
}

#[cortex_m_rt::exception]
unsafe fn DefaultHandler(_: i16) -> ! {
    reset_into_bootloader()
}

/// Polls a future once: the futures of embassy check their condition at each poll.
fn poll<F: Future + ?Sized>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

type UsbDriver<'d> = Driver<'d, HardwareVbusDetect>;

/// What the user sent.
enum Input {
    /// A terminal opened the port (set DTR).
    Opened,
    /// A byte.
    Byte(u8),
}

/// The USB serial port.
struct Console<'f, 'd, F: Future> {
    /// The future of `UsbDevice::run`, which serves the control requests of the host.
    usb: Pin<&'f mut F>,
    sender: Sender<'d, UsbDriver<'d>>,
    receiver: Receiver<'d, UsbDriver<'d>>,
    /// The last packet received, of which `length` bytes, read up to `at`.
    packet: [u8; PACKET],
    length: usize,
    at: usize,
    link: Link,
}

/// What the firmware knows of the terminal, updated each time it serves the USB device.
struct Link {
    /// Whether a terminal holds the port open (DTR set).
    connected: bool,
    /// Whether a terminal opened the port since [`Console::next`] last said so.
    opened: bool,
    /// Whether a write timed out: the output is dropped until the terminal closes or opens the
    /// port, or sends a byte.
    stalled: bool,
}

/// Serves the USB device, follows DTR (`dtr`) into `link`, and resets into the bootloader on the
/// 1200 baud touch: the port set to `baud` 1200, then closed.
fn serve<F: Future>(usb: &mut Pin<&mut F>, link: &mut Link, baud: u32, dtr: bool) {
    let _ = poll(usb.as_mut());
    if baud == 1200 && !dtr {
        reset_into_bootloader();
    }
    if dtr != link.connected {
        link.connected = dtr;
        link.opened |= dtr;
        link.stalled = false;
    }
}

impl<F: Future> Console<'_, '_, F> {
    /// Serves the USB device once.
    fn serve(&mut self) {
        let (baud, dtr) = (self.sender.line_coding().data_rate(), self.sender.dtr());
        serve(&mut self.usb, &mut self.link, baud, dtr);
    }

    /// Waits for the next byte, or for a terminal to open the port, also while the firmware
    /// was answering.
    fn next(&mut self) -> Input {
        while self.at == self.length {
            let mut read = pin!(self.receiver.read_packet(&mut self.packet));
            let received = loop {
                let (baud, dtr) = (self.sender.line_coding().data_rate(), self.sender.dtr());
                serve(&mut self.usb, &mut self.link, baud, dtr);
                if core::mem::take(&mut self.link.opened) {
                    return Input::Opened;
                }
                if let Poll::Ready(received) = poll(read.as_mut()) {
                    break received;
                }
            };
            // An error is a port that is not configured yet, or was closed.
            self.length = received.unwrap_or(0);
            self.at = 0;
            self.link.stalled &= self.length == 0;
        }
        self.at += 1;
        Input::Byte(self.packet[self.at - 1])
    }

    /// Sends `bytes`, a line feed as a carriage return and a line feed. Drops them if no
    /// terminal holds the port open, or reads it.
    fn send(&mut self, bytes: &[u8]) {
        for line in bytes.split_inclusive(|&byte| byte == b'\n') {
            match line.strip_suffix(b"\n") {
                Some(text) => {
                    self.send_raw(text);
                    self.send_raw(b"\r\n");
                }
                None => self.send_raw(line),
            }
        }
    }

    fn send_raw(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // A transfer ends with a short packet: an empty one after a last full packet.
        let end: &[u8] = &[];
        let last = bytes.len().is_multiple_of(PACKET).then_some(end);
        for chunk in bytes.chunks(PACKET).chain(last) {
            if !self.link.connected || self.link.stalled {
                return;
            }
            let start = DWT::cycle_count();
            let mut write = pin!(self.sender.write_packet(chunk));
            loop {
                let (baud, dtr) = (self.receiver.line_coding().data_rate(), self.receiver.dtr());
                serve(&mut self.usb, &mut self.link, baud, dtr);
                if !self.link.connected {
                    return;
                }
                match poll(write.as_mut()) {
                    Poll::Ready(Ok(())) => break,
                    Poll::Pending if DWT::cycle_count().wrapping_sub(start) < WRITE_TIMEOUT => {}
                    _ => {
                        self.link.stalled = true;
                        return;
                    }
                }
            }
        }
    }
}

impl<F: Future> fmt::Write for Console<'_, '_, F> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.send(text.as_bytes());
        Ok(())
    }
}

/// Why the model cannot run: an error of the library, or of the vocabulary.
enum Problem {
    Setup(SetupError),
    Vocabulary(&'static str),
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Setup(error) => write!(f, "{error}"),
            Self::Vocabulary(message) => f.write_str(message),
        }
    }
}

/// The model, ready to run, with its tokenizer, or why it is not.
type Session<'t, G, B> = Result<(Decoder<G, B>, Tokenizer<'t>), Problem>;

/// What the firmware prints when a terminal opens the port.
fn banner<F: Future, A: Allocator, G: GraphHandle, B: Allocator>(
    console: &mut Console<'_, '_, F>,
    loaded: Option<&Loaded<'_, A>>,
    available: usize,
    session: &Session<'_, G, B>,
) {
    let (name, size) = (env!("NANOGLIA_MODEL_NAME"), MODEL.0.len());
    let _ = write!(
        console,
        "\nnanoglia {} on an Arduino Nano 33 BLE, Cortex-M4F at 64 MHz\nmodel: {name} ({size} bytes)",
        env!("CARGO_PKG_NAME"),
    );
    if let Some(loaded) = loaded {
        let _ = write!(
            console,
            ", {} operators\nmemory: graph {} bytes, execution context {} bytes \
             (caches {} bytes), {available} bytes of RAM available",
            loaded.graph.operator_count(),
            loaded.requirements.graph_bytes,
            loaded.requirements.context_bytes,
            loaded.state_bytes,
        );
    }
    let _ = match session {
        Ok((decoder, tokenizer)) => writeln!(
            console,
            "\ncache of {} positions, {} tokens, vocabulary: {}\n\
             Type the beginning of a text and press Enter. /help lists the commands.",
            decoder.cache_length(),
            tokenizer.len(),
            VOCABULARY
                .as_ref()
                .map_or("none, token numbers in decimal", |v| v.name),
        ),
        Err(problem) => writeln!(console, "\nerror: {problem}"),
    };
}

/// Streams the generated text to the port, and serves the port between the steps.
struct Stream<'c, 'f, 'd, 't, F: Future> {
    console: &'c mut Console<'f, 'd, F>,
    tokenizer: &'t Tokenizer<'t>,
    buffer: [u8; NUMBER_BYTES],
}

impl<F: Future> Listener for Stream<'_, '_, '_, '_, F> {
    fn now(&mut self) -> u32 {
        DWT::cycle_count()
    }

    fn stepped(&mut self) {
        self.console.serve();
    }

    fn token(&mut self, previous: u32, token: u32) {
        let text = self.tokenizer.decode(previous, token, &mut self.buffer);
        self.console.send(text);
    }
}

/// Generates after `line` and reports the tokens and the time.
fn answer<F: Future, G: GraphHandle, B: Allocator>(
    console: &mut Console<'_, '_, F>,
    decoder: &mut Decoder<G, B>,
    tokenizer: &Tokenizer<'_>,
    line: &[u8],
    limit: usize,
) {
    let mut tokens = [0; LINE + 2];
    let count = match tokenizer.encode(line, &mut tokens) {
        Ok(count) => count,
        Err(error) => {
            let _ = writeln!(console, "\nerror: {error}");
            return;
        }
    };
    let mut stream = Stream {
        console,
        tokenizer,
        buffer: [0; NUMBER_BYTES],
    };
    let result = generate(decoder, &tokens[..count], limit, &mut stream);
    let console = stream.console;
    match result {
        Ok(Report {
            prompt,
            generated,
            steps,
            time,
            stop,
        }) => {
            // Microseconds per step, from the cycles at 64 MHz.
            let per_step = time / steps.max(1) as u64 / u64::from(CPU_HZ / 1_000_000);
            let _ = writeln!(
                console,
                "\n[{prompt} prompt tokens, {generated} generated, stop: {stop}; \
                 {steps} steps, {}.{:03} ms per step; stack peak {} bytes]",
                per_step / 1000,
                per_step % 1000,
                stack_peak(),
            );
        }
        Err(error) => {
            let _ = writeln!(console, "\nerror: {error}");
        }
    }
}

unsafe extern "C" {
    static mut __sheap: u8;
    static mut _firmware_stack_limit: u32;
    static _stack_start: u32;
}

/// What the unused stack is filled with.
const STACK_PATTERN: u32 = 0xA5C3_5AE1;

/// Fills the stack below the stack pointer with [`STACK_PATTERN`], down to its limit.
#[inline(never)]
fn paint_stack() {
    let sp = cortex_m::register::msp::read() as usize;
    // The frames of this function lie above `end`.
    let end = (sp.saturating_sub(64) & !3) as *mut u32;
    let mut word = (&raw mut _firmware_stack_limit).cast::<u32>();
    while word < end {
        // SAFETY: between the limit of the stack and the stack pointer: memory nothing uses.
        unsafe {
            word.write_volatile(STACK_PATTERN);
            word = word.add(1);
        }
    }
}

/// The deepest the stack went since [`paint_stack`], in bytes.
fn stack_peak() -> usize {
    let top = (&raw const _stack_start) as usize;
    let mut word = (&raw const _firmware_stack_limit).cast::<u32>();
    // SAFETY: reads the stack region, word by word, up to its top.
    while (word as usize) < top && unsafe { word.read_volatile() } == STACK_PATTERN {
        // SAFETY: stays within the stack region.
        word = unsafe { word.add(1) };
    }
    top - word as usize
}

#[entry]
fn main() -> ! {
    // SAFETY: embassy-nrf does not use the DCB nor the DWT, and nothing else does.
    let mut core = unsafe { cortex_m::Peripherals::steal() };
    core.DCB.enable_trace();
    DWT::unlock();
    core.DWT.enable_cycle_counter();

    paint_stack();
    // The state a reset leaves, whatever the bootloader left.
    quiesce();
    stop_clocks();
    let mut config = embassy_nrf::config::Config::default();
    // USB needs the crystal; `init` waits for it.
    config.hfclk_source = embassy_nrf::config::HfclkSource::ExternalXtal;
    // Leave the debug port as it is: the default would write `UICR.APPROTECT`.
    config.debug = embassy_nrf::config::Debug::NotConfigured;
    let p = embassy_nrf::init(config);

    let driver = Driver::new(p.USBD, Irqs, HardwareVbusDetect::new(Irqs));
    // The test identifiers of pid.codes, as the board runner of hardware/: an example, not a
    // product.
    let mut config = embassy_usb::Config::new(0x1209, 0x0001);
    config.manufacturer = Some("nanoglia");
    config.product = Some("nanoglia language model");
    config.max_power = 100;
    config.max_packet_size_0 = 64;
    let mut config_descriptor = [0; 256];
    let mut bos_descriptor = [0; 256];
    let mut msos_descriptor = [0; 256];
    let mut control = [0; 64];
    let mut state = State::new();
    let mut builder = embassy_usb::Builder::new(
        driver,
        config,
        &mut config_descriptor,
        &mut bos_descriptor,
        &mut msos_descriptor,
        &mut control,
    );
    let (sender, receiver) = CdcAcmClass::new(&mut builder, &mut state, PACKET as u16).split();
    let mut usb = builder.build();
    let mut console = Console {
        usb: pin!(usb.run()),
        sender,
        receiver,
        packet: [0; PACKET],
        length: 0,
        at: 0,
        link: Link {
            connected: false,
            opened: false,
            stalled: false,
        },
    };

    // The memory of nanoglia: from the end of the static data, on a 16-byte boundary, to the
    // stack.
    let start = (&raw mut __sheap).addr().next_multiple_of(16);
    let available = (&raw const _firmware_stack_limit).addr() - start;
    // SAFETY: the linker script leaves this memory to no one else, and `main` runs once.
    let memory =
        unsafe { core::slice::from_raw_parts_mut((&raw mut __sheap).with_addr(start), available) };
    let arena = Arena::new(memory);
    let loaded = load(&MODEL.0, &arena, available);
    let tokenizer = match &VOCABULARY {
        Some(embedded) => Vocabulary::new(embedded.file, embedded.offsets, embedded.sorted)
            .map(Tokenizer::Vocabulary)
            .map_err(|_| {
                Problem::Vocabulary("the tables of the vocabulary are not those of its file")
            }),
        None => Ok(Tokenizer::Numbers { tokens: 0 }),
    };
    let mut session: Session<'_, _, _> = match (&loaded, tokenizer) {
        (Err(error), _) => Err(Problem::Setup(*error)),
        (Ok(_), Err(problem)) => Err(problem),
        (Ok(loaded), Ok(tokenizer)) => match Decoder::new(&loaded.graph, &arena) {
            Err(error) => Err(Problem::Setup(error)),
            Ok(decoder) => {
                let tokenizer = match tokenizer {
                    Tokenizer::Numbers { .. } => Tokenizer::Numbers {
                        tokens: decoder.vocabulary(),
                    },
                    tokenizer => tokenizer,
                };
                if tokenizer.len() == decoder.vocabulary() {
                    Ok((decoder, tokenizer))
                } else {
                    Err(Problem::Vocabulary(
                        "the vocabulary does not have as many tokens as the logits of the model",
                    ))
                }
            }
        },
    };

    let mut editor = LineEditor::new();
    let mut limit = usize::MAX;
    loop {
        let byte = match console.next() {
            Input::Opened => {
                banner(&mut console, loaded.as_ref().ok(), available, &session);
                editor.take();
                console.send(b"> ");
                continue;
            }
            Input::Byte(byte) => byte,
        };
        match editor.push(byte) {
            Edit::Nothing => {}
            Edit::Echo(byte) => console.send(&[byte]),
            Edit::Erase => console.send(b"\x08 \x08"),
            // The bell: the terminal beeps or flashes.
            Edit::Full => console.send(b"\x07"),
            Edit::Enter => {
                let (text, cut) = editor.take();
                if cut {
                    let _ = write!(
                        console,
                        "\n(the line holds {LINE} bytes: the rest was dropped)\n"
                    );
                }
                match command(text) {
                    Some(command) => command_line(&mut console, command, &mut limit),
                    None => match &mut session {
                        Ok((decoder, tokenizer)) => {
                            answer(&mut console, decoder, tokenizer, text, limit)
                        }
                        Err(_) => {
                            let _ =
                                writeln!(console, "\nThe model cannot run: see the message above.");
                        }
                    },
                }
                console.send(b"> ");
            }
        }
    }
}

/// Runs `command`.
fn command_line<F: Future>(console: &mut Console<'_, '_, F>, command: Command, limit: &mut usize) {
    let _ = match command {
        Command::Limit(None) => {
            *limit = usize::MAX;
            writeln!(
                console,
                "\nno limit: until the end of the text or of the caches"
            )
        }
        Command::Limit(Some(number)) => {
            *limit = number;
            writeln!(console, "\nat most {number} generated tokens")
        }
        Command::Help => writeln!(
            console,
            "\nA line is the beginning of a text: the model goes on with it, greedily.\n\
             /limit N   generate at most N tokens (0: until the end of the text or of the caches)\n\
             /help      this list"
        ),
    };
}
