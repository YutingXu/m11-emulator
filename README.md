# m11-emulator

Boot Leica M11 firmware on your computer, or play with a simulated M11 in your
browser. An unofficial research project; no camera needed.

![The simulated camera in a browser: viewfinder with focus aids, focus and aperture rings, and settings](docs/images/ui.jpg)

**Without any firmware**, you get a simulated camera with a working focus ring,
focus peaking and magnifier, film looks, and PNG and DNG capture.

**With an M11 update file that you supply**, the emulator boots the camera's own
operating system and shows the screens it draws over the simulated view.

> [!IMPORTANT]
> m11-emulator never connects to a camera and cannot modify firmware files. It is a
> model, so a result here doesn't show how a real M11 behaves. No Leica firmware
> is included, and Leica Camera AG has not reviewed or endorsed this project.

## Quick start

You need Python 3.9 or later on macOS or Linux, and ideally a C compiler such as
Clang or GCC. Without a compiler everything still works, but the picture is
smaller and slower.

```sh
git clone https://github.com/YutingXu/m11-emulator.git
cd m11-emulator
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e .
.venv/bin/m11lab ui
```

The command and the Python package are called `m11lab`.

This opens <http://127.0.0.1:8711/>. Then try these:

- Drag the focus scale and watch the picture and the focus advice change.
- Tap the picture to choose where to focus.
- Pick a film look, then press the shutter. Pictures are saved in
  `work/ui_captures`.
- Drop one of your own photos onto the page.

**Shortcuts**, at the top of the page, lists the keyboard controls.

## Boot real firmware

Download the M11 update from Leica and put it in a folder called `firmware`,
which git ignores. Only version 2.6.4 is supported:

| File | Size | SHA-256 |
|---|---|---|
| `LEICA_M11_2.6.4.FW` | 63,535,004 bytes | `6c14c9ed8288c20ad38ba70c58495e3c99c745ec04e824a4c51fb04b0e21a91b` |

```sh
# The simulated camera, with the firmware running
.venv/bin/m11lab ui firmware/LEICA_M11_2.6.4.FW

# Check a file and list what is in it
.venv/bin/m11lab info firmware/LEICA_M11_2.6.4.FW

# Boot in the terminal and follow the firmware's log
.venv/bin/m11lab boot firmware/LEICA_M11_2.6.4.FW --controller --bootloader --instructions 60000000 --follow
```

That boot takes about 5 seconds on an Apple Silicon Mac.

Other commands: `unpack` extracts the components, `hwmap` lists the hardware
addresses, `sensors` lists the sensor modes, and `recipe` lists, creates and
exports film looks. Add `--help` to any of them.

<details>
<summary>Options for <code>m11lab boot</code></summary>

| Option | Effect |
|---|---|
| `--follow` | Print firmware log lines as they happen |
| `--instructions N` | Instruction budget (default `20000000`) |
| `--cores N` | Number of main cores (`1..4`; default `3`, or `4` with `--bootloader`). Version 2.6.4 needs at least `3` |
| `--controller` | Run Cortex-M0 `NOVA` alongside the main cores with shared RAM & IPCU mailbox |
| `--bootloader` | Start main cores at the real 4-core bootloader (`0x40000000`) |
| `--uart-console` | Enable RTOS `SimpleUart` log printer on PMC UART (`0x1de00000`) |
| `--debug-cmd CMD` | Send a firmware debug command, such as `help`, once booting has finished (repeatable) |
| `--script FILE` | Load a Python hook script defining `setup(machine, firmware)` (and optional `setup_controller`) |
| `--auto-answer` | Automatically unblock unknown polled status registers and report assumptions |
| `--trace N` | Keep the last `N` basic blocks per core (slower) |
| `--log N` | Print the first `N` hardware register accesses |

</details>

## Use it from Python

Save a film look as a `.cube` file, which many photo and video editors can open:

```python
from m11lab.lut import preset_lut

preset_lut("amber_print").save("amber_print.cube")
```

Run your own code when the firmware reaches an address:

```python
from m11lab.firmware import Firmware

rig = Firmware("firmware/LEICA_M11_2.6.4.FW").rig(cores=4, bootloader=True)
main = rig["main"]
main.on(0x41000000, lambda m: print("main OS entered on core", m.current.index), "entry")
rig.run(max_instructions=50_000_000)
print(main.log.text)
```

[experiments/](experiments) has 13 longer examples, including a simulated
SD-card update and custom on-screen menus. The Python API may still change
between versions.

## What is real, and what is simulated

| Part | Where it comes from |
|---|---|
| Boot, tasks and on-screen display | The firmware's own code, running in the emulator |
| Timers, storage, display and other hardware | Our models, detailed enough for the firmware to boot |
| Hardware nobody has modelled yet | Assumed answers, which `m11lab boot` lists |
| Image processor | Register addresses from the firmware; the processing is ours |
| Picture, blur and focus advice | Entirely simulated |
| Film looks | Our own colour formulas, not measured from any film or camera |
| DNG files | Made from the simulated picture, and marked as emulated |

## Known limits

- **Menus:** the firmware's main menu, status and firmware info screens show
  empty templates, because nothing fills in their entries yet.
- **Linux:** the part of the firmware that runs Linux is not started. Firmware
  without a Linux part cannot boot.
- **Calibration:** each camera's calibration data is not in update files, so the
  firmware uses its defaults.
- **Timing:** interrupts are checked between short runs of instructions, so
  don't use the emulator to measure time.
- **Focus advice:** with your own photos there is no advice at some distances.
- **DNG files:** they are tagged as a Leica M11 so that raw converters pick a
  colour profile, but the colours are approximate.

## More documentation

- [Web interface](docs/web-interface.md): options, network safety and HTTP API
- [Hardware notes](docs/hardware.md): addresses, sensor modes and peripherals
- [Contributing](CONTRIBUTING.md): ground rules, tests and a map of the source
- [Security](SECURITY.md): how to report a problem privately

Please never attach firmware, or anything extracted from it, to an issue or pull
request.

## Licence and credits

m11-emulator is free software under the
[GNU General Public License, version 2](LICENSE) only.

It is built on [Unicorn](https://www.unicorn-engine.org/). The firmware file
reader is based on
[matnetik/m11-firmware-notes](https://github.com/matnetik/m11-firmware-notes),
and some register layouts were learned from the Linux drivers for Milbeaut
chips. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) has the details.

Leica and other product names belong to their owners.
