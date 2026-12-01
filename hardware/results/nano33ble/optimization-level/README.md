# Optimization level on an Arduino Nano 33 BLE

The second session of `hardware/` on a real board, on 2026-12-01 (UTC): the five MLPerf Tiny
models (`--filter mlperf`, 15 cases) at three optimization levels, each case run 3 times
(`--repeat 3`). It measures what the release profile changes in the time of an inference. The
procedure is
[Run the golden cases on a board](../../../../documentation/how-to-guides/run-the-golden-cases-on-a-board.md).
The figures are in
[Performance](../../../../documentation/reference/performance.md#optimization-level).

| File | Profile of the images |
| --- | --- |
| `opt-level-s.json`, `run-opt-level-s.log` | `opt-level = "s"` for every crate, CMSIS-NN included (`-Os`). |
| `opt-level-s-cmsis-nn-2.json`, `run-opt-level-s-cmsis-nn-2.log` | `opt-level = "s"`, except `nanoglia-cmsis-nn-sys` at `opt-level = 2` (CMSIS-NN at `-O2`). |
| `opt-level-3.json`, `run-opt-level-3.log` | `opt-level = 3` for every crate, as in `hardware/Cargo.toml`. |

All 15 cases ran in each file: 12 ok, 3 pending (`ad01_int8`, issue #1), 0 failed.

## Conditions

| | |
| --- | --- |
| Board | One Arduino Nano 33 BLE (nRF52840, Cortex-M4F). The results files do not identify the board: it can be the board of the first session or another one. |
| Clock, cache | As the firmware reports: 64 MHz from the 32 MHz crystal (HFXO), DWT cycle counter, instruction cache of the flash on (`NVMC.ICACHECNF`). |
| Firmware | `nanoglia-hardware-nano33ble` 0.0.0 at commit `c89447a`, nanoglia 0.3.1, features `cmsis-nn kernels float int16 all-ops`, `thumbv7em-none-eabihf`, fat LTO, one codegen unit. |
| Compiler | rustc 1.100.0 (0ef1bc386 2026-11-09), `arm-none-eabi-gcc` for CMSIS-NN. |
| Images | Built on the computer of the board, not by CI. |
| Host | Linux 6.12.117 x86_64, `bossac` 1.9.1-17-g89f3556 (Arduino's fork). |

The revision of the `-cmsis-nn-2` and `-3` images ends in `-dirty`. For `-cmsis-nn-2`,
`hardware/Cargo.toml` had the profile override below. For both, the build had updated
`hardware/Cargo.lock` from nanoglia 0.2.0 to 0.3.1, the version of the path dependencies; the
commit before this one makes that update. No source file differed from `c89447a`.

The `opt_level` field of the results files gives the profile of the firmware crate. It does not
show a per-package override: the file name gives the level of CMSIS-NN.

## How they were produced

From the root of the repository:

```sh
# opt-level = "s" for everything
CARGO_PROFILE_RELEASE_OPT_LEVEL=s mise run build-hardware-nano33ble

# opt-level = "s", CMSIS-NN at -O2: the same command, with this at the end of hardware/Cargo.toml
#   [profile.release.package.nanoglia-cmsis-nn-sys]
#   opt-level = 2

# opt-level = 3 (the profile of hardware/Cargo.toml)
CARGO_PROFILE_RELEASE_OPT_LEVEL=3 mise run build-hardware-nano33ble
```

After each build, from `hardware/`:

```sh
mise run hardware -- --image target/images/nano33ble-image-1.elf --image target/images/nano33ble-image-2.elf \
  --filter mlperf --repeat 3 --results target/results/opt-level-<variant>.json
```

The board ran another firmware before the first run, and the host tool could not bring it into
the bootloader (`STOPPED the board did not enter its bootloader`). An open and close of its port
at 1200 baud with pyserial did, and each run then started with the board in its bootloader. Between
the two images of a run, the host tool reset the board into the bootloader itself.

The path of the home directory in the logs was replaced by `~`.

## The figures of the documentation

```sh
for variant in s s-cmsis-nn-2 3; do
  python3 -I hardware/results/nano33ble/summarize.py \
    hardware/results/nano33ble/optimization-level/opt-level-$variant.json
done
```

The size of each image is the size the host tool prints when it flashes it (`flashing ... (n bytes)`,
lines 2 and 15 of each log), in bytes:

| Image | `opt-level = "s"` | `"s"`, CMSIS-NN at `-O2` | `opt-level = 3` |
| --- | ---: | ---: | ---: |
| `nano33ble-image-1.elf` | 739780 | 751156 | 875300 |
| `nano33ble-image-2.elf` | 718164 | 729524 | 853668 |

A rebuild of the same commit in another directory gives images a few hundred bytes larger: the
images hold paths and the revision of the build. Compare sizes of one build directory only.
