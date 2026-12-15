/* Arduino Nano 33 BLE (nRF52840): the Arduino bootloader occupies the first 64 KiB of flash and
   starts the application at 0x10000. The linker refuses an image that does not fit in the 960 KiB
   that follow: the model is part of the image. */
MEMORY
{
  FLASH : ORIGIN = 0x00010000, LENGTH = 1024K - 64K
  RAM   : ORIGIN = 0x20000000, LENGTH = 256K
}

/* The stack: the 24 KiB at the top of the RAM, where cortex-m-rt starts it, as for the board runner
   of hardware/, whose peak was 10,500 bytes on the golden cases of 2026-11-10 and 11,520 bytes
   (11.25 KiB) on the MLPerf Tiny models of 2026-12-01. Nothing checks that it stays above this
   limit: the firmware reports how deep it went. The memory of nanoglia (the graph and one
   execution context) lies between the static data and this limit. */
_firmware_stack_limit = ORIGIN(RAM) + LENGTH(RAM) - 24K;
