# Contributing to m11-emulator

Thank you for helping improve `m11-emulator`! Before opening an issue or pull
request, please read the rules below.

## Safety and sourcing rules

`m11-emulator` is an open-source research emulator and imaging workbench. All
contributions MUST uphold these non-negotiable boundaries:

1. **Zero proprietary binaries or firmware dumps.**
   - Never commit `.FW`, `.lfu`, extracted RTOS/bootloader/Linux binaries,
     lens shading tables (`.llf`/`.shb`), calibration tables, GUI assets
     (`.ycc`), LUTs extracted from vendor firmware, or copyrighted disassembly
     dumps.
   - `firmware/`, `work/`, and binary firmware/capture extensions are listed in
     `.gitignore`. Keep all locally supplied firmware files strictly inside
     `firmware/` or outside the repository.
   - Profiles in `m11lab/firmware.py` record **only** public metadata
     (SHA-256 hash, load addresses, peripheral addresses, symbol names, and
     minimal boot assumptions)—never firmware bytes.
2. **Strictly read-only on `.FW`/`.lfu` files; emulator-only.**
   - Do not add `.FW` repackers, firmware patchers/signers, or physical-camera
     flashing tools.
   - All storage, update, A/B recovery, and RAM-loader code runs exclusively
     against in-memory virtual devices (`VirtualEmmc`, `VirtualSdCard`) inside
     Unicorn.
3. **Zero personal or machine-specific paths.**
   - Never hardcode personal home directory paths, usernames, or
     machine-specific absolute paths in source code, tests, scripts, or
     documentation.
4. **Say where things come from.**
   - Contributions are accepted under the project's licence, GPL-2.0-only.
     Only submit work you have the right to license that way.
   - If you adapt code, tables, images or numbers from somewhere else, name the
     source and its licence in the pull request and add it to
     [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Code
     under GPL-3.0 (only or "or later") or Apache-2.0 cannot be used, because
     neither works with GPL version 2.
   - Start each new source file with the same two licence lines as the others.
   - Say which facts were read from the firmware and which are modelled.
5. **Minimal dependencies & Python 3.9+ compatibility.**
   - Mandatory runtime dependency is strictly `unicorn>=2.0,<3`.
   - `capstone>=5.0,<6` is optional (`[dev]` extra) for offline disassembly.
   - All modules, tests, and scripts must stay compatible with Python 3.9+
     (use `from __future__ import annotations` when using `X | Y` or built-in
     generic type annotations).
   - Any C99 SIMD additions in `m11lab/_native/m11_simd.c` must compile cleanly
     with `-O3 -Wall -Wextra -Werror -std=c99` on both Clang (macOS arm64) and
     GCC (Linux x86_64/arm64), and must maintain an identical pure-Python
     fallback when `M11LAB_DISABLE_SIMD=1` is set.

## Source map

```text
m11lab/
  container.py   .FW header, payload MD5, LZ decompression
  image.py       Inner table of contents, per-component MD5 verification
  devicetree.py  Flattened Device Tree reader -> hardware map
  devices.py     Device, Stub, Uart, and memory-mapped I/O bus
  machine.py     Multi-core Unicorn machine, hooks, calls, exceptions, scheduling
  rig.py         Lockstep multi-machine coordinator (CM0 NOVA + CA7 cores)
  soc.py         SC2000A peripherals (GIC, timers, UART, SPI/I2C, XDMAC1/2,
                 JDSJPG, XCH, DISP/DSI, ProSen VD, IPCU, PMC ADC, CLKSTOP)
  isp_mmio.py    Image processor registers (SRO, B2R, LTM, R2Y) & IMX455 SPI
  storage.py     Virtual multi-partition eMMC (MWEM) & SDHC card (MWSDIO1)
  firmware.py    Firmware profiles, memory maps, and rig construction
  guestlog.py    Guest printf-style boot log capture
  sensor.py      IMX455 + reference Q2M sensor modes & optical defocus sim
  focus.py       Subject detection, Front/Back-Focus Help & Live View HUD
  lut.py         1D/3D .cube LUT engine, 19 film styles, 6 film recipes, grain
  r2y.py         Lossless R2YS (img/data/r2y.bin) ISP matrix/gamma/tone patcher
  jpeg.py        Baseline JPEG (SOF0) -> NV12 decoder for JDSJPG & scene loading
  dng.py         14-bit Leica M11 RGGB Bayer DNG (TIFF/EP + DNG 1.4) writer
  menu.py        Live M11 OSD menu customizer & Film Simulation UI hooks
  camera.py      Unified VirtualM11 controller (LUTs, menu, touch, shutter, DNG)
  webui.py       Local zero-dependency HTTP workbench (`m11lab ui`)
  updater.py     SD-card firmware update simulation on VirtualEmmc
  recovery.py    Host-harness A/B BOOT2 trial-boot & auto-rollback model
  ramloader.py   Host-harness volatile SD1:/M11MOD/ SDRAM loader model
  _simd.py       Lazy C99 SIMD loader & pure-Python fallback dispatcher
  _native/       m11_simd.c (ARM64 NEON / x86_64 AVX2 / scalar C99 kernels)
  _ui/           The web UI's page, styles and script
  cli.py         `m11lab` command-line interface
experiments/     13 scripts: `boot --script` hooks & standalone simulations
tests/           Unit tests (zero firmware required)
```

## Development Setup & Running Tests

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
```

Run the full test suite **both** with native SIMD acceleration enabled and with
the pure-Python fallback forced:

```sh
# 1. Native SIMD enabled (default when a C99 compiler is available)
.venv/bin/python -m unittest discover -s tests -v

# 2. Pure-Python fallback (differential parity check)
M11LAB_DISABLE_SIMD=1 .venv/bin/python -m unittest discover -s tests -v
```

Verify strict C99 zero-warning compilation of the native kernel directly:

```sh
cc -O3 -Wall -Wextra -Werror -std=c99 -shared -fPIC m11lab/_native/m11_simd.c -lm -o /tmp/m11_simd_check.so
rm -f /tmp/m11_simd_check.so
```

All unit tests use synthetic inputs and hand-assembled ARM/Thumb instructions,
so they must pass without any `firmware/` directory present. Tests that check
optional live firmware behavior should use `@unittest.skipUnless(FW_PATH.exists(), ...)`.

## Adding a New Peripheral Model

1. Subclass `Device` from `m11lab/devices.py` and implement `read(offset, size)`
   and `write(offset, size, value)`.
2. Handle subword/unaligned accesses cleanly (see `_read_lanes` and
   `_iter_merged_words` in `m11lab/soc.py`).
3. Raise interrupts through `gic.set_level(irq, True)` / `gic.pulse(irq)`, and
   drive periodic hardware events via `machine.add_ticker(...)`—keep
   `next_event()` strictly side-effect-free.
4. Clearly document in docstrings which base addresses, offsets, and IRQ
   numbers were read from the firmware or device tree, and which behaviour is modelled.
5. Wire the device into `m11lab/firmware.py` (taking care not to break existing
   register ranges or live boot) and add synthetic unit tests in `tests/`.

## Adding a film look or recipe

- **Built-in film simulations** live in `m11lab/lut.py` (`preset_lut(...)`).
- **Built-in film recipes** are defined as `FilmRecipe` entries in
  `m11lab/lut.py` (`BUILTIN_RECIPES`), combining a `base_sim`, Highlight/Shadow
  Tone, WB R/B shift, Color Chrome / FX Blue, and grain settings.
- Verify any new preset or recipe via `m11lab recipe list`, `.cube` export
  (`m11lab recipe export <name> work/test.cube`), and differential SIMD vs.
  pure-Python tests in `tests/test_lut_and_menu.py` and `tests/test_simd.py`.

## Pull Request Checklist

- [ ] New files have the licence lines, and adapted material is in `THIRD_PARTY_NOTICES.md`.
- [ ] No proprietary firmware files, binary dumps, or personal paths added.
- [ ] Mandatory runtime dependencies remain `unicorn>=2.0,<3` only.
- [ ] `python -m unittest discover -s tests -v` passes with SIMD enabled.
- [ ] `M11LAB_DISABLE_SIMD=1 python -m unittest discover -s tests -v` passes.
- [ ] `m11lab/_native/m11_simd.c` compiles cleanly with `-O3 -Wall -Wextra -Werror -std=c99` (if touched).
- [ ] If you have a local `firmware/LEICA_M11_2.6.4.FW`, check that `E_SYS_STATE_run` still appears in the log of `m11lab boot firmware/LEICA_M11_2.6.4.FW --controller --bootloader --instructions 50000000 --follow`.
