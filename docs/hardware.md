# Hardware notes

What the emulator knows about the Leica M11 and its Socionext SC2000A chip.
Addresses and tables were read from `LEICA_M11_2.6.4.FW` and checked against
boots in the emulator. Nothing here was measured on a real camera, and other
firmware versions will have different addresses.

## Multi-Processor Rig

- **Boot/Power Controller**: Cortex-M0 running `NOVA-release_2.6.3` at
  `0x3FFE0300`, reading hardware ID via PMC ADC (`0x4DFF5000`, IRQ 10),
  releasing the main CA7 cluster (`0x4D021090`), and completing a 12-message
  IPCU mailbox handshake (`0x4C252000` ↔ `0x1C252000`).
- **Main Application SoC**: Socionext Milbeaut **SC2000A** (Maestro III),
  four Cortex-A7 cores starting at `0x40000000` (`HW: 411`,
  `CAMERA_LUDWIG(4100)`):
  - **Cores 0–2**: `NEBULA-release_2.6.3` (`T-Kernel Version 1.00.01`) at
    `0x41000000`. In the emulator `CCPU` logs `E_SYS_STATE_run`, and `PER`,
    `LENS` and `IMG` log `Go to RUN received`.
  - **Core 3**: Initializes shared boot metadata (`0x40200000`) and parks at the
    Linux handoff (`0x40000248`; Unicorn does not emulate the ARMv7 MMU).

## Modelled SC2000A SoC Peripherals (`m11lab/soc.py` & `m11lab/storage.py`)

- **Core & Interrupts**: ARM GICv2, Milbeaut reload timers (system tick ch. 13
  at `0x1E0000D0`, IRQ 131), USIO UARTs (PMC UART `0x1DE00000`/`0x4DE00000`, RX
  IRQ 107), Cortex-M0 SCS (SysTick/NVIC), IPCU mailbox (main IRQ 70+, CM0 IRQs
  29–30), PMC 8-channel ADC (`0x1DFF5000`/`0x4DFF5000`), `CLKSTOP` clock-gate
  bank (`0x1D021054`).
- **Buses & Human Input**: Socionext `F_SPI` (`0x1E800000`) + Sony `IMX455` SPI
  sensor slave; Socionext `F_I2C` (`0x1E003000`/`3400`/`3800`, IRQs 133–135) +
  `TCA9555` key expander (`I2C2 0x26`) + Synaptics `TouchComm` `BOE_TD4320`
  touchscreen (`I2C2 0x25`, IRQ 95).
- **DMA, Display & Video**: `XDMAC1`/`XDMAC2` 4-channel DMA engines
  (`0x1C250000` IRQs 49–52, `0x19140000` IRQs 285–288), `JDSJPG` baseline JPEG
  codec (`0x298C0000`, IRQ 246), `XCH` 2D fill/copy engine (`0x288C0000`, IRQ
  250), `DISP` + Synopsys MIPI DSI host (`0x28900000`/`0x2890C000`, `1536×1024`
  NV12 main layer + `1080×720` RGBA4444 OSD layer), `ProSen` VD VSync block
  (IRQ 211).
- **Virtual Storage**: Multi-partition `VirtualEmmc` (`MWEM`: UDA FAT32 + GPP3
  FAT16 serving `.FW` assets) and zero-copy 4 GB FAT32 `VirtualSdCard`
  (`MWSDIO1`), mounted natively by Leica's FAT driver.

## Sony IMX455 Sensor & Triple-Resolution SRO (`m11lab/sensor.py`)

Read from `LEICA_M11_2.6.4.FW` (`SONY_IMX455`, 36×24 mm BSI CMOS, 3.76 µm
pitch, RGGB Bayer, 17 hardware IMX455 modes populated at `0x41268270` paired
with 26 SEN macro modes and `img/data/default_sdm.bin`):

- **Triple-Resolution DNG via SC2000A SRO VRB/HRB 5-stripe resampling** (all
  three read full `9568×6368` 14-bit from IMX455 at 9 fps / 106.89 ms):
  - **60 MP L-DNG** (`M11_60MP_LDNG`): `9/9` ratio → SRO `9536×6336` → DNG `9528×6328`
  - **36 MP M-DNG** (`M11_36MP_MDNG`): `7/9` ratio → SRO `7424×4936` → DNG `7416×4928`
  - **18 MP S-DNG** (`M11_18MP_SDNG`): `5/9` ratio → SRO `5280×3506` → DNG `5272×3498`
- **Still & High-DR Modes**: `0-a` 60 MP 16-bit (`4 fps`), `0-b` 60 MP 14-bit
  (`9 fps`), `1-b` 60 MP 2-Parallel ADC 14-bit (`5 fps`).
- **Live View, Focus Loupe & Optical Metering**: `9A-c` 60 fps 3×3 binned
  (`3168×2124`), `15-c` 60 fps (`1536×1274`), `0-c` 30 fps (`1536×1024`),
  1:1 Focus Loupe (`1536×1056`, 15 fps), and `27-d` Optical Rangefinder
  Metering LV (`1536×234`, up to `240 fps` / `558 fps`).
- **Reference Q2 Monochrom Modes**: 3 reference monochrome modes (`Q2M_47MP_MONO`,
  `Q2M_LV_60FPS`, `Q2M_LV_DFD_240FPS`, tagged `firmware_verified=False` because
  `Q2M__510.lfu` payload partitions are encrypted).

## Image processor registers and IMX455 SPI (`m11lab/isp_mmio.py`)

Wired into `Firmware.machine()` (`machine.models["isp"]`, `sro`, `b2r`, `ltm`,
`r2y`, `imx455`, plus Pipe 1 `sro1`/`b2r1`/`ltm1`/`r2y1`) . Base
addresses and interrupt numbers come from the RTOS `.data` tables and its
interrupt table (`0x421fda64`). In the last column, "verified" means the
register was found in the firmware; the processing behind it is our own model:

| Block | Pipe 0 Base | Pipe 1 Base | Size | GIC IRQs | Function |
|---|---|---|---|---|---|
| **PRO SRO** | `0x28408000` | `0x28508000` | `0x4000` | `218` / `221` (VD), `217` / `220` | Verified `SR`/`SROTOPCTL1`/`VDINTENB`/`VDINTFLG`; modelled CFA-preserving RGGB crop & VRB/HRB (`9/9`, `7/9`, `5/9`) DDR DMA |
| **B2R** | `0x28412000` | `0x28512000` | `0x1000` | `233` / `234` | Verified `B2RINTE/F`, WB (`+0x080`), `YBR_TRG`/`YBW_TRG`; Bayer14/16 black-level, WB, bilinear RGGB demosaic, 3×3 Q8 CCM → DDR RGB |
| **LTM** | `0x28413800` | `0x28513800` | `0x800` | `235` / `236` | Verified `SR`/`SRAMEN`/`TRG`/`LINT0/1`/`LBLEND`; local tone-curve shadow-lift & highlight compression in DDR |
| **R2Y** | `0x28418000` | `0x28518000` | `0x5000` | `237` / `238` | Verified `YYINTE/F`, `CC0_CTL`/`CC0_K` 3×3 Q8 matrix, `YYR_TRG`/`YYW_TRG`; RGB → NV12 DDR output (with SIMD fast-path) |
| **IMX455 SPI** | `0x1E800000` (`SniSpi`) | — | — | — | `[0x81=W\|0x82=R, hi, lo, data]` protocol; decodes `STANDBY` (`0x0000`), `XMSTA` (`0x019E`), `SVR` (`0x0012`), `SPL` (`0x0014`), `SHR` (`0x0016`), `APGC_N/S`, `MGAIN` |

Live register telemetry is exposed as JSON via `machine.models["isp"].snapshot()`.

## Debug Console, Keys & Boot Slot Research

- **HSK Debug Console & Key Events** (`m11lab/menu.py`, `--uart-console`,
  `--debug-cmd`): switches on the firmware's own debug commands (`help`,
  `gui_show_screen`, `sys_key_event`) over PMC UART RX IRQ 107 and
  injects key events (`K_Menu_Push`, `K_Play_Push`,
  `K_Fn_Push`, `K_Release_1`, `K_Release_2`, D-pad).
- **Update, A/B Recovery & Volatile RAM-Loader Models** (`m11lab/updater.py`,
  `m11lab/recovery.py`, `m11lab/ramloader.py`):
  - `experiments/sd_firmware_update_sim.py` runs the firmware's own SD-card
    update code against simulated storage. The emulator answers some hardware
    requests and copies some components itself, and the report lists both.
  - **Emulator only**: `M11R` (`BOOT2[0x10:0x20]`),
    `Play`/`Menu`/`Recovery` key-hold bypass, and `SD1:/M11MOD/` RAM loading are
    inventions of this project. They do **not** exist in the camera's
    `CM0 NOVA` (which only reads `BOOT2[0:4]`
    `APP1`/`APP2`) or stock `NEBULA` RTOS. Because Unicorn does not emulate the
    ARMv7 MMU, the SDRAM trampoline assumes `PA == VA` inside the emulator.

## Known gaps in the models

- Interrupts are checked between slices of instructions, not after each one.
- Nested interrupts on the Cortex-M0 are not modelled.
- The interrupt controller reports the wrong running priority when idle: 0
  instead of 0xFF.
- The high-definition flag of the `ProSen` display timing block is never set.
