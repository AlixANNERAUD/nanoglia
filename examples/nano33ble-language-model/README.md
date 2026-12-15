# A language model on the Arduino Nano 33 BLE

This firmware runs a small decoder-only language model with nanoglia on
the nRF52840 (Cortex-M4F at 64 MHz, 1 MB flash, 256 KB RAM) of an
Arduino Nano 33 BLE. You type the beginning of a story on the USB serial
port. The firmware streams the text that the model generates after it,
then the number of tokens and the time per step.

> **No board has run this firmware.** It builds, and its logic runs on
> the host in the tests of `language-model/`. The only board that has
> run nanoglia is one Nano 33 BLE, with the golden cases of `hardware/`
> (issue #2).

The model is the decode export of the recipe `tools/llm-export`
([Export a small language model](../../documentation/how-to-guides/export-a-small-language-model.md)),
embedded in the image at build time. By default, this is the random
model of `testdata/language-model`: CI builds the firmware with it,
without Python. The target is stories260K, a model of 260 thousand
parameters trained on the TinyStories data set.

The directory is its own Cargo workspace: `language-model/` is the
library of the code that does not touch the board (tokenizer, decoder,
greedy generation, line editor), tested on the host; `firmware/` is the
firmware. The tests of the library use the random model of
`testdata/language-model` and the vocabulary of stories260K,
`testdata/language-model/tok512.bin`, whatever the environment
variables below: they change the firmware only.

## What you need

- [mise](https://mise.jdx.dev) in the repository (`mise install`): it
  installs the latest stable Rust with the target
  `thumbv7em-none-eabihf`, and the flash task installs Arduino's
  `bossac`. The firmware needs a recent stable Rust: its dependencies
  need rustc 1.93 (`fixed` 1.31). The rule of Rust 1.85 covers the
  libraries and the command line tool of nanoglia, not this firmware.
- `arm-none-eabi-size` and `arm-none-eabi-objcopy` (GNU binutils for
  Arm; on Debian or Ubuntu, the package `binutils-arm-none-eabi`, which
  `gcc-arm-none-eabi` pulls in). No C compiler: every kernel of this
  model is a Rust kernel.
- On Linux, no ModemManager on the port: if it runs, it opens every new
  serial port for a few seconds and sends it modem commands, which the
  firmware takes as typed text. Stop it (`sudo systemctl stop
  ModemManager`) before you plug in the board.

## Build

With the default model and no vocabulary:

```sh
mise run example-nano33ble-language-model
```

The task runs clippy and the host tests of the library, then builds the
image `target/thumbv7em-none-eabihf/release/nanoglia-example-nano33ble-language-model`.

Two environment variables choose what the image embeds:

| Variable | Contents | Default |
| --- | --- | --- |
| `NANOGLIA_LANGUAGE_MODEL` | The `.tflite` file of the model, the decode export of `tools/llm-export` | `testdata/language-model/model.tflite` |
| `NANOGLIA_LANGUAGE_MODEL_TOKENIZER` | The vocabulary file of llama2.c for this model (`tokenizer.bin` format) | None: the firmware reads and writes token numbers |

With the mise tasks, a relative path is relative to the current
directory. With a direct `cargo build`, give an absolute path, or a path
relative to the package directory, `firmware/`, where the build script
runs. The build script embeds the vocabulary file as it
is and computes its two tables (the offset of each record, the token ids
sorted by piece) into flash, with the code of the library that the tests
check.

### With stories260K

1. Export the model with the recipe, as section 2 of the guide does
   (Linux on x86_64, or macOS on Apple silicon):

   ```sh
   cd tools/llm-export
   curl -LO https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/stories260K.pt
   echo "eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1  stories260K.pt" | sha256sum -c
   uv run --locked python -I export.py --checkpoint stories260K.pt --cache-length 128 --output stories260K.tflite
   ```

2. Download the vocabulary of the same checkpoint, `tok512.bin` (512
   tokens):

   ```sh
   curl -LO https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/tok512.bin
   echo "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312  tok512.bin" | sha256sum -c
   ```

3. Build, from the root of the repository:

   ```sh
   NANOGLIA_LANGUAGE_MODEL=$PWD/tools/llm-export/stories260K.tflite \
   NANOGLIA_LANGUAGE_MODEL_TOKENIZER=$PWD/tools/llm-export/tok512.bin \
   mise run example-nano33ble-language-model
   ```

The memory that stories260K needs, from `nanoglia check --states auto`
built for wasm32-wasip1 (32-bit) and run under wasmtime, at commit
`ead2ced` on 2026-12-14: 277 operators, all with a kernel, the 5
attention composites fused (`rust/attention_f32`); graph block 53040
bytes; execution context 167520 bytes, of which 163840 bytes are the 10
cache states, updated in place; `MemoryRequirements::arena_bytes(1)`
220575 bytes. The memory map of the firmware leaves 237408 bytes for
nanoglia (256 KiB, less the 24 KiB of the stack and the 160 bytes of
static data). These are sizes computed on the host, not measured on a
board.

## Flash

The board is flashed through its Arduino bootloader with Arduino's fork
of `bossac`, version `1.9.1-arduino2`, as in
[Run the golden cases on a board](../../documentation/how-to-guides/run-the-golden-cases-on-a-board.md#bossac),
which also tells how to give your user the right to open the serial
ports.

1. Put the board into its bootloader: double-tap the reset button (the
   orange LED pulses). When this firmware runs, the 1200 baud touch does
   the same: open the port at 1200 baud and close it, for example
   `stty -F /dev/ttyACM0 1200` on Linux.
2. Find the port of the bootloader (`ls /dev/ttyACM*` on Linux).
3. Build and flash, with the same environment variables as the build:

   ```sh
   NANOGLIA_NANO33BLE_PORT=ttyACM0 mise run flash-nano33ble-language-model
   ```

   The task runs `bossac -d --port=ttyACM0 -U -i -e -w -v
   target/nano33ble-language-model.bin -R`: it writes the image after
   the bootloader, verifies it and resets into the firmware.

## Talk to the model

Open the serial port with a terminal, for example `picocom
/dev/ttyACM0` or `tio /dev/ttyACM0`. The port is USB: any speed works,
except 1200 baud, which resets into the bootloader. When the terminal
opens the port, the firmware prints its configuration:

```text
nanoglia nanoglia-example-nano33ble-language-model on an Arduino Nano 33 BLE, Cortex-M4F at 64 MHz
model: <file> (<bytes> bytes), <operators> operators
memory: graph <bytes> bytes, execution context <bytes> bytes (caches <bytes> bytes), <bytes> bytes of RAM available
cache of <positions> positions, <tokens> tokens, vocabulary: <file>
Type the beginning of a text and press Enter. /help lists the commands.
>
```

Type the beginning of a story and press Enter. The firmware encodes the
line, feeds its tokens to the model one at a time, then streams each
generated token on the same line, and ends with a report:

```text
> Once upon a time<generated text>
[<n> prompt tokens, <n> generated, stop: <reason>; <n> steps, <time> ms per step; stack peak <bytes> bytes]
```

- An empty line lets the model start a story from the first token
  alone.
- The generation stops when the model gives the token 1 (`<s>`, which
  separates the stories of TinyStories) or 2 (`</s>`), at the limit, or
  when the caches are full: the prompt and the generated tokens share
  the positions of the caches (128 for the export above). llama2.c's
  `run.c` stops at the token 1 only. The stop at the token 2 is a
  deviation: a model trained with an end token ends a text with it, and
  its piece (`"\n</s>\n"` in `tok512.bin`) is not text.
- `/limit N` sets the largest number of generated tokens, `/limit 0`
  removes the limit, `/help` lists the commands.
- Backspace removes the last character. The arrow and function keys do
  nothing. A line holds at most 256 bytes: the firmware rings the bell
  of the terminal for each character it drops, and says so before it
  answers.
- The time per step is the time of the steps only, from the cycle
  counter of the core (`DWT.CYCCNT`), divided by the number of steps.
  Every step computes one token: a prompt of n tokens takes n steps.
- The stack peak is how deep the stack of 24 KiB went since the start.
  A peak close to 24576 bytes means that the stack may have overwritten
  the memory of nanoglia.

Without a vocabulary, the line is token numbers in decimal, separated by
spaces, and each generated token prints as a space and its number. The
firmware adds the token 1 before them. For the random model of
`testdata/language-model`, an empty line gives the tokens of
`greedy.json` first: `52 78 46 46 46 49 109 94 102 102 102 16 11 53 14
16`, as the host test checks. The random model generates no meaningful
text.

If the model cannot run (an operator without a kernel, not enough RAM,
not the decode export, a vocabulary of another size than the logits),
the configuration ends with the error.

## How it works

- **Memory.** The RAM between the static data and the stack is one
  `Arena`. The firmware finds the caches (the inputs named
  `kv_cache_...` and the outputs of the same names) with a first load,
  which it frees, checks `MemoryRequirements::arena_bytes(1)` against
  the RAM available, then loads with the caches as states, in place: it
  never copies a cache. A new text writes zeros into the states.
- **Tokenizer.** The library follows `encode` and `decode` of llama2.c's
  `run.c` (see `language-model/src/tokenizer.rs`). Unlike `safe_printf`,
  the decoder keeps a single byte from 0x80 up: it is part of a UTF-8
  character.
- **USB.** The firmware polls the USB device between the steps of the
  model, not during a step. It drops the output when no terminal holds
  the port open, and after a write that the host did not read for one
  second, until the terminal closes or opens the port, or sends a byte.
  A terminal that opens the port, also during an answer, gets the
  configuration and the prompt again once the answer ends.
- **DTR and the 1200 baud touch.** The firmware reads DTR and the speed
  of the port when it serves the USB device: once per step of the model
  during an answer. A close and a reopen within one step go unseen: the
  rest of the answer goes to the new terminal, without the
  configuration. A 1200 baud touch during an answer resets into the
  bootloader at the end of the current step. No board has measured the
  time of a step yet.
- **Start and crashes.** The Arduino bootloader jumps to the firmware
  without a reset of the peripherals: the firmware first turns off what
  it left on, as the board runner of `hardware/nano33ble` does. A panic
  or a fault resets the board into the bootloader, without a message.

## Size

`arm-none-eabi-size` of the image, built with `-C target-cpu=cortex-m4`
by `mise run example-nano33ble-language-model` on an aarch64 Linux
computer on 2026-12-15 with rustc 1.100.0, on top of commit `3b8e7c3`:

| Model | Vocabulary | `text` | `bss` |
| --- | --- | --- | --- |
| `testdata/language-model` (130792 bytes) | None | 381692 | 160 |
| `testdata/language-model` | `tok512.bin` (does not fit this model: built for its size only) | 392740 | 160 |

stories260K cannot be exported on Linux aarch64. Built the same way on
an x86_64 Linux computer on 2026-12-15 at commit `6d08ee2` (an earlier
state of this firmware), the image with stories260K had 757700 bytes of
`text` without a vocabulary and 768772 bytes with `tok512.bin`, of the
983040 bytes of flash after the bootloader.

## Limits

- No board has run this firmware (see the top of this page), so there
  is no time per step from a board.
- One text at a time, with no way to stop a generation before its end.
- Nothing stops the stack from growing into the memory of nanoglia: the
  firmware reports its peak.
- No watchdog, unlike the board runner of `hardware/`. If the firmware
  hangs, nothing serves the USB port and the 1200 baud touch does
  nothing: double-tap the reset button to reach the bootloader.
- The first panic or fault resets the board into the bootloader, where
  it stays until someone flashes it or presses the reset button.
