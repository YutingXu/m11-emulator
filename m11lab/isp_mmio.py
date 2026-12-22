# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Hardware-level MMIO ISP (SC2000A SRO/B2R/LTM/R2Y) & Sony IMX455 SPI emulation.

All MMIO base addresses, GIC SPI IRQ numbers, and primary control/DMA/interrupt
register offsets below were verified directly against ``firmware/LEICA_M11_2.6.4.FW``
(main RTOS loaded at ``0x41000000``, ``.data`` copied from ``0x42b19300`` to
``0x43000000``, GIC vector table at ``0x421fda64`` stride 24 bytes):

- **PRO SRO** (``Im_PRO_SROTOP_SW_Reset`` ``0x4159af10``):
  - Pipe 0 base ``0x28408000`` (``size=0x4000``, GIC IRQ 218 VD / 217 macro)
  - Pipe 1 base ``0x28508000`` (``size=0x4000``, GIC IRQ 221 VD / 220 macro)
  - Verified regs: ``+0x000 SR``, ``+0x008 SROTOPCTL1``, ``+0x01C VDINTENB``,
    ``+0x020 VDINTFLG`` (W1C).
  - Modelled regs (``+0x100..+0x124``): VRB/HRB Triple-Resolution resampling ratio
    (``9/9`` 60MP, ``7/9`` 36MP, ``5/9`` 18MP — matching ``IMG:(sro) (vrb/hrb)`` at
    ``0x4219b008..0x4219b0a4``) and SDRAM Bayer DMA trigger/geometry.
- **B2R** (pipe base table ``0x43200200``):
  - Pipe 0 base ``0x28412000`` (``size=0x1000``, GIC IRQ 233 ``Im_B2R_Int_Handler(0)`` ``0x41503604``)
  - Pipe 1 base ``0x28512000`` (``size=0x1000``, GIC IRQ 234 ``Im_B2R_Int_Handler(1)``)
  - Verified regs: ``+0x000 SR``, ``+0x004 B2RINTE``, ``+0x008 B2RINTF`` (W1C),
    ``+0x080`` sensitivity/WB gains (``0x41504e74``), ``+0x240 YBRINTE``,
    ``+0x244 YBRINTF``, ``+0x280 YBR_TRG``, ``+0x288 YBR_A``, ``+0x300 YBW_TRG``,
    ``+0x304 YBW_CTL``, ``+0x340/+0x350/+0x360`` output RGB planar addrs, ``+0x344`` stride.
  - Modelled regs: ``+0x084`` WB B/Gb gains, ``+0x090..+0x0A0`` 3x3 Q8 CCM,
    ``+0x0A8/+0x0AC`` black/white levels, ``+0x28C/+0x290`` input size/stride.
- **LTM** (pipe base table ``0x432004d4``):
  - Pipe 0 base ``0x28413800`` (``size=0x800``, GIC IRQ 235 ``Im_LTM_Int_Handler(0)`` ``0x41541504``)
  - Pipe 1 base ``0x28513800`` (``size=0x800``, GIC IRQ 236 ``Im_LTM_Int_Handler(1)``)
  - Verified regs: ``+0x000 SR``, ``+0x004 SRAMEN``, ``+0x008 TRG``, ``+0x018 LINT0``,
    ``+0x01C LINT1`` (W1C), ``+0x084 LSDRDEF``, ``+0x08C/+0x090/+0x094`` input RGB addrs,
    ``+0x0BC/+0x0C4/+0x0CC`` output RGB addrs, ``+0x0C0/+0x0C8/+0x0D0`` output strides,
    ``+0x31C LBLENDO``, ``+0x320 LBLEND``.
  - Modelled regs: ``+0x080`` input ``(height << 16) | width``.
- **R2Y** (pipe base table ``0x43200cdc``):
  - Pipe 0 base ``0x28418000`` (``size=0x5000``, GIC IRQ 237 ``Im_R2Y_Int_Handler(0)`` ``0x415c1cfc``)
  - Pipe 1 base ``0x28518000`` (``size=0x5000``, GIC IRQ 238 ``Im_R2Y_Int_Handler(1)``)
  - Verified regs: ``+0x008 YYINTE``, ``+0x00C YYINTF`` (W1C), ``+0x080 CC0_CTL``,
    ``+0x0A0..+0x0B0 CC0_K`` (3x3 matrix), ``+0x4080 F_R2Y_INT_EN``,
    ``+0x4084 F_R2Y_INT_FLG`` (W1C), ``+0x40C0 YYR_TRG``, ``+0x40D0/+0x40D4/+0x40D8``
    input RGB addrs, ``+0x4100 YYW_TRG``, ``+0x4104 YYW_CTL``,
    ``+0x4200/+0x4210/+0x4220`` output Y/UV/Cr addrs, ``+0x4204/+0x4214`` output strides.
  - Modelled regs: ``+0x0C0`` Q8 chroma gain, ``+0x0C4`` sRGB gamma enable,
    ``+0x40C8/+0x40CC`` input size/stride.
- **Sony IMX455 SPI** (``img_sensor_imx_455_write_reg`` ``0x41274a10`` over ``SniSpi``):
  - 32-bit SPI words ``[0x81=write|0x82=read, addr_hi, addr_lo, data]``.
  - Verified regs: ``0x0000`` bit 0 ``STANDBY`` (``0x4126f8a8``), ``0x019E`` bit 2 ``XMSTA``
    (``0x4126f8f4``/``0x41271644``), ``0x0012..0x0013 SVR`` (``0x41272468``),
    ``0x0014..0x0015 SPL`` (``0x41272490``), ``0x0016..0x0017 SHR`` (``0x412724b8``),
    ``0x002D CLPAPGC`` (``0x41270624``), ``0x002E..0x002F APGC_N`` (``0x412706bc``),
    ``0x0030..0x0031 APGC_S`` (``0x412706ec``), ``0x004D..0x004E MGAIN`` (``0x4127071c``),
    ``0x004F`` mode/power ctrl (``0x4126f36c``).
"""
from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass

from .devices import Device
from .soc import Gic, Imx455Sensor, _iter_merged_words, _read_lanes

# ---- Verified SC2000A MMIO Base Addresses & GIC IRQ Numbers -----------------

SRO_PIPE0_BASE = 0x28408000
SRO_PIPE1_BASE = 0x28508000
SRO_SIZE = 0x4000
SRO_PIPE0_IRQ = 218          # PRO SRO unit 0 VD/completion (macro IRQ = 217)
SRO_PIPE1_IRQ = 221          # PRO SRO unit 1 VD/completion (macro IRQ = 220)

B2R_PIPE0_BASE = 0x28412000
B2R_PIPE1_BASE = 0x28512000
B2R_SIZE = 0x1000
B2R_PIPE0_IRQ = 233          # Im_B2R_Int_Handler(0) @ 0x41503604
B2R_PIPE1_IRQ = 234          # Im_B2R_Int_Handler(1)

LTM_PIPE0_BASE = 0x28413800
LTM_PIPE1_BASE = 0x28513800
LTM_SIZE = 0x800
LTM_PIPE0_IRQ = 235          # Im_LTM_Int_Handler(0) @ 0x41541504
LTM_PIPE1_IRQ = 236          # Im_LTM_Int_Handler(1)

R2Y_PIPE0_BASE = 0x28418000
R2Y_PIPE1_BASE = 0x28518000
R2Y_SIZE = 0x5000
R2Y_PIPE0_IRQ = 237          # Im_R2Y_Int_Handler(0) @ 0x415c1cfc
R2Y_PIPE1_IRQ = 238          # Im_R2Y_Int_Handler(1)

# Default Leica M11 r2y.bin pid=24 Q8 RGB -> YCbCr matrix
DEFAULT_R2Y_MATRIX: tuple[int, ...] = (
    77, 150, 29,
    -43, -85, 128,
    128, -107, -21,
)

# Pixel cap for one emulated DMA, to bound memory and time. Full-resolution stills
# (9568x6368) are over it: they count as a DMA error and produce no output.
_MAX_DMA_DIM = 16384
_MAX_DMA_PIXELS = 4_000_000


def _get_simd():
    disable = os.environ.get("M11LAB_DISABLE_SIMD", "").strip().lower()
    if disable in ("1", "true", "yes"):
        return None
    try:
        from . import _simd
        if getattr(_simd, "available", lambda: False)():
            return _simd
    except Exception:
        pass
    return None


def _clamp_u8(v: int) -> int:
    return 0 if v < 0 else (255 if v > 255 else v)


def _clamp_u16(v: int) -> int:
    return 0 if v < 0 else (65535 if v > 65535 else v)


def _s16(val: int) -> int:
    val &= 0xFFFF
    return val - 0x10000 if val & 0x8000 else val


def _pack_matrix_words(mat9: tuple[int, ...] | list[int]) -> tuple[int, int, int, int, int]:
    """Pack nine signed int16 matrix entries into 5 uint32 registers (2 entries per word)."""
    vals = [int(v) & 0xFFFF for v in mat9]
    return (
        vals[0] | (vals[1] << 16),
        vals[2] | (vals[3] << 16),
        vals[4] | (vals[5] << 16),
        vals[6] | (vals[7] << 16),
        vals[8],
    )


def _unpack_matrix_words(words: list[int]) -> list[int]:
    return [
        _s16(words[0]), _s16(words[0] >> 16), _s16(words[1]),
        _s16(words[1] >> 16), _s16(words[2]), _s16(words[2] >> 16),
        _s16(words[3]), _s16(words[3] >> 16), _s16(words[4]),
    ]


def _safe_read_ddr(machine, addr: int, length: int) -> bytes | None:
    """Read ``length`` bytes from guest DDR, returning ``None`` on unmapped/invalid range."""
    if machine is None or addr <= 0 or length <= 0:
        return None
    if addr + length > 0x100000000:
        return None
    try:
        return bytes(machine.read(addr, length))
    except Exception:
        return None


def _safe_write_ddr(machine, addr: int, data: bytes | bytearray) -> bool:
    """Write ``data`` into guest DDR, returning ``False`` on unmapped/invalid range."""
    if machine is None or addr <= 0 or not data:
        return False
    if addr + len(data) > 0x100000000:
        return False
    try:
        machine.write(addr, bytes(data))
        return True
    except Exception:
        return False


def _write_rows(machine, addr: int, buf: bytes | bytearray, row: int, stride: int) -> bool:
    """Write an image, leaving the guest memory between and after its rows alone."""
    if row == stride:
        return _safe_write_ddr(machine, addr, buf)
    return all(
        _safe_write_ddr(machine, addr + off, buf[off : off + row]) for off in range(0, len(buf), stride)
    )


# ---------------------------------------------------------------------------
# 1. PRO SRO Block (Bayer Crop & Triple-Resolution VRB/HRB Resampling)
# ---------------------------------------------------------------------------


class SroBlock(Device):
    """Socionext SC2000A PRO SRO block (Pipe 0: ``0x28408000``, Pipe 1: ``0x28508000``).

    Firmware-verified offsets:
      - ``+0x000`` ``SR`` (software reset, bit 0)
      - ``+0x008`` ``SROTOPCTL1`` (SRO top pipeline mode control)
      - ``+0x01C`` ``VDINTENB`` (completion / VD interrupt enable)
      - ``+0x020`` ``VDINTFLG`` (completion / VD interrupt flag, W1C)

    Modelled SDRAM Bayer DMA & Triple-Resolution VRB/HRB offsets:
      - ``+0x100`` ``VRB_HRB_MODE`` (``0`` = 9/9 60MP, ``1`` = 7/9 36MP, ``2`` = 5/9 18MP)
      - ``+0x104`` ``IN_ADDR`` (uint16 RGGB Bayer DDR source address)
      - ``+0x108`` ``OUT_ADDR`` (uint16 RGGB Bayer DDR destination address)
      - ``+0x10C`` ``IN_SIZE`` (``(height << 16) | width``)
      - ``+0x110`` ``IN_STRIDE`` (input row stride in bytes; 0 -> ``width * 2``)
      - ``+0x114`` ``OUT_SIZE`` (computed ``(out_h << 16) | out_w`` after trigger)
      - ``+0x118`` ``OUT_STRIDE`` (output row stride in bytes; 0 -> ``out_w * 2``)
      - ``+0x11C`` ``CROP_XY`` (``(crop_y << 16) | crop_x``, snapped even)
      - ``+0x120`` ``CROP_WH`` (``(crop_h << 16) | crop_w``, 0 = full frame)
      - ``+0x124`` ``TRG`` (``2`` = idle, write ``3`` to execute DMA + raise IRQ)
    """

    REG_SR = 0x000
    REG_SROTOPCTL1 = 0x008
    REG_VDINTENB = 0x01C
    REG_VDINTFLG = 0x020

    REG_VRB_HRB_MODE = 0x100
    REG_IN_ADDR = 0x104
    REG_OUT_ADDR = 0x108
    REG_IN_SIZE = 0x10C
    REG_IN_STRIDE = 0x110
    REG_OUT_SIZE = 0x114
    REG_OUT_STRIDE = 0x118
    REG_CROP_XY = 0x11C
    REG_CROP_WH = 0x120
    REG_TRG = 0x124

    VRB_RATIOS: dict[int, tuple[int, int, str]] = {
        0: (9, 9, "9/9 (60MP)"),
        1: (7, 9, "7/9 (36MP)"),
        2: (5, 9, "5/9 (18MP)"),
    }

    def __init__(
        self,
        machine,
        gic: Gic | None = None,
        *,
        pipe: int = 0,
        base: int | None = None,
        irq: int | None = None,
        name: str | None = None,
    ):
        if base is None:
            base = SRO_PIPE0_BASE if pipe == 0 else SRO_PIPE1_BASE
        if irq is None:
            irq = SRO_PIPE0_IRQ if pipe == 0 else SRO_PIPE1_IRQ
        super().__init__(name or f"sro{pipe}", base, SRO_SIZE)
        self.machine = machine
        self.gic = gic
        self.pipe = pipe
        self.irq = irq
        self.registers: dict[int, int] = {}
        self.int_flg = 0
        self.frames_processed = 0
        self.dma_errors = 0
        self.last_out_size: tuple[int, int] = (0, 0)
        self._reset()

    def _reset(self) -> None:
        self.registers = {
            self.REG_SR: 0,
            self.REG_SROTOPCTL1: 0,
            self.REG_VDINTENB: 0,
            self.REG_VRB_HRB_MODE: 0,
            self.REG_TRG: 2,
        }
        self.int_flg = 0
        self._update_irq()

    def _update_irq(self) -> None:
        if self.gic is None:
            return
        en = self.registers.get(self.REG_VDINTENB, 0)
        self.gic.set_level(self.irq, bool(self.int_flg & en))

    def _compute_output_dims(self, cw: int, ch: int, ratio_mode: int) -> tuple[int, int]:
        num, den, _ = self.VRB_RATIOS.get(ratio_mode, (9, 9, "9/9 (60MP)"))
        if num == den:
            return cw, ch
        ow = max(2, ((cw * num) // den) & ~1)
        oh = max(2, ((ch * num) // den) & ~1)
        return ow, oh

    def _execute_dma(self) -> None:
        in_addr = self.registers.get(self.REG_IN_ADDR, 0)
        out_addr = self.registers.get(self.REG_OUT_ADDR, 0)
        in_sz = self.registers.get(self.REG_IN_SIZE, 0)
        in_w = in_sz & 0xFFFF
        in_h = (in_sz >> 16) & 0xFFFF
        if in_w < 2 or in_h < 2 or in_w > _MAX_DMA_DIM or in_h > _MAX_DMA_DIM or (in_w * in_h) > _MAX_DMA_PIXELS:
            self.dma_errors += 1
            return
        # A stride of 0 means rows are packed at the programmed width, odd or not.
        in_stride = self.registers.get(self.REG_IN_STRIDE, 0) or (in_w * 2)
        in_w &= ~1
        in_h &= ~1
        if in_stride < in_w * 2:
            self.dma_errors += 1
            return

        crop_xy = self.registers.get(self.REG_CROP_XY, 0)
        crop_wh = self.registers.get(self.REG_CROP_WH, 0)
        cx = (crop_xy & 0xFFFF) & ~1
        cy = ((crop_xy >> 16) & 0xFFFF) & ~1
        cw = ((crop_wh & 0xFFFF) & ~1) if (crop_wh & 0xFFFF) else (in_w - cx)
        ch = (((crop_wh >> 16) & 0xFFFF) & ~1) if ((crop_wh >> 16) & 0xFFFF) else (in_h - cy)
        if cx >= in_w or cy >= in_h or cw < 2 or ch < 2 or cx + cw > in_w or cy + ch > in_h:
            self.dma_errors += 1
            return

        ratio_mode = self.registers.get(self.REG_VRB_HRB_MODE, 0) & 0x3
        out_w, out_h = self._compute_output_dims(cw, ch, ratio_mode)
        out_stride = self.registers.get(self.REG_OUT_STRIDE, 0) or (out_w * 2)
        if out_stride < out_w * 2:
            self.dma_errors += 1
            return

        raw_in = _safe_read_ddr(self.machine, in_addr, (in_h - 1) * in_stride + in_w * 2)
        if raw_in is None:
            self.dma_errors += 1
            return

        # Extract cropped 16-bit Bayer rows
        src_rows: list[tuple[int, ...]] = []
        for y in range(cy, cy + ch):
            off = y * in_stride + cx * 2
            src_rows.append(struct.unpack_from(f"<{cw}H", raw_in, off))

        out_buf = bytearray(out_h * out_stride)
        if (out_w, out_h) == (cw, ch):
            for y in range(out_h):
                struct.pack_into(f"<{out_w}H", out_buf, y * out_stride, *src_rows[y])
        else:
            # Phase-preserving RGGB Bayer bilinear resampling on each 2x2 sub-channel!
            sw2 = cw // 2
            sh2 = ch // 2
            ow2 = out_w // 2
            oh2 = out_h // 2
            x_scale = (sw2 - 1) / max(1, ow2 - 1) if ow2 > 1 else 0.0
            y_scale = (sh2 - 1) / max(1, oh2 - 1) if oh2 > 1 else 0.0

            x_map = []
            for ox2 in range(ow2):
                fx = ox2 * x_scale
                x0 = int(fx)
                x1 = min(sw2 - 1, x0 + 1)
                x_map.append((x0 * 2, x1 * 2, fx - x0))

            for oy2 in range(oh2):
                fy = oy2 * y_scale
                y0 = int(fy)
                y1 = min(sh2 - 1, y0 + 1)
                wy = fy - y0
                wy0 = 1.0 - wy
                r_top0 = src_rows[y0 * 2]
                r_top1 = src_rows[y1 * 2]
                r_bot0 = src_rows[y0 * 2 + 1]
                r_bot1 = src_rows[y1 * 2 + 1]
                out_even = [0] * out_w
                out_odd = [0] * out_w
                for ox2, (sx0, sx1, wx) in enumerate(x_map):
                    wx0 = 1.0 - wx
                    # R (even row, even col)
                    out_even[ox2 * 2] = _clamp_u16(int(round(
                        (r_top0[sx0] * wx0 + r_top0[sx1] * wx) * wy0
                        + (r_top1[sx0] * wx0 + r_top1[sx1] * wx) * wy
                    )))
                    # Gr (even row, odd col)
                    out_even[ox2 * 2 + 1] = _clamp_u16(int(round(
                        (r_top0[sx0 + 1] * wx0 + r_top0[sx1 + 1] * wx) * wy0
                        + (r_top1[sx0 + 1] * wx0 + r_top1[sx1 + 1] * wx) * wy
                    )))
                    # Gb (odd row, even col)
                    out_odd[ox2 * 2] = _clamp_u16(int(round(
                        (r_bot0[sx0] * wx0 + r_bot0[sx1] * wx) * wy0
                        + (r_bot1[sx0] * wx0 + r_bot1[sx1] * wx) * wy
                    )))
                    # B (odd row, odd col)
                    out_odd[ox2 * 2 + 1] = _clamp_u16(int(round(
                        (r_bot0[sx0 + 1] * wx0 + r_bot0[sx1 + 1] * wx) * wy0
                        + (r_bot1[sx0 + 1] * wx0 + r_bot1[sx1 + 1] * wx) * wy
                    )))
                struct.pack_into(f"<{out_w}H", out_buf, (oy2 * 2) * out_stride, *out_even)
                struct.pack_into(f"<{out_w}H", out_buf, (oy2 * 2 + 1) * out_stride, *out_odd)

        if not _write_rows(self.machine, out_addr, out_buf, out_w * 2, out_stride):
            self.dma_errors += 1
            return

        self.registers[self.REG_OUT_SIZE] = (out_h << 16) | out_w
        self.last_out_size = (out_w, out_h)
        self.frames_processed += 1
        self.int_flg |= 1
        self._update_irq()

    def _read_word(self, word_off: int) -> int:
        if word_off == self.REG_VDINTFLG:
            return self.int_flg
        return self.registers.get(word_off, 0)

    def read(self, offset: int, size: int) -> int:
        return _read_lanes(self._read_word, offset, size, limit=self.size)

    def write(self, offset: int, size: int, value: int) -> None:
        for word_off, merged, lanes in _iter_merged_words(self._read_word, offset, size, value, limit=self.size):
            if word_off == self.REG_SR:
                if (merged & 1) and 0 in lanes:
                    self._reset()
                else:
                    self.registers[word_off] = merged & ~1
                continue
            if word_off == self.REG_VDINTFLG:
                lane_mask = sum(0xFF << (8 * l) for l in lanes)
                self.int_flg &= ~(merged & lane_mask)
                self._update_irq()
                continue
            if word_off == self.REG_TRG:
                if 0 in lanes and (merged & 0x3) == 3:
                    self.registers[word_off] = 3
                    self._execute_dma()
                    self.registers[word_off] = 2
                else:
                    self.registers[word_off] = (merged & ~0x3) | 2
                continue
            self.registers[word_off] = merged
            if word_off == self.REG_VDINTENB:
                self._update_irq()

    def snapshot(self) -> dict[str, object]:
        mode = self.registers.get(self.REG_VRB_HRB_MODE, 0) & 0x3
        _, _, ratio_label = self.VRB_RATIOS.get(mode, (9, 9, "9/9 (60MP)"))
        in_sz = self.registers.get(self.REG_IN_SIZE, 0)
        return {
            "name": self.name,
            "base": f"{self.base:#010x}",
            "irq": self.irq,
            "vrb_hrb_mode": ratio_label,
            "in_addr": f"{self.registers.get(self.REG_IN_ADDR, 0):#010x}",
            "out_addr": f"{self.registers.get(self.REG_OUT_ADDR, 0):#010x}",
            "in_size": [in_sz & 0xFFFF, (in_sz >> 16) & 0xFFFF],
            "out_size": list(self.last_out_size),
            "int_en": f"{self.registers.get(self.REG_VDINTENB, 0):#x}",
            "int_flg": f"{self.int_flg:#x}",
            "frames_processed": self.frames_processed,
            "dma_errors": self.dma_errors,
        }


# ---------------------------------------------------------------------------
# 2. B2R Block (Bayer-to-RGB Demosaic + White Balance + 3x3 CCM)
# ---------------------------------------------------------------------------


class B2rBlock(Device):
    """Socionext SC2000A B2R block (Pipe 0: ``0x28412000``, Pipe 1: ``0x28512000``).

    Firmware-verified offsets:
      - ``+0x000`` ``SR``, ``+0x004`` ``B2RINTE``, ``+0x008`` ``B2RINTF`` (W1C)
      - ``+0x080`` ``WB_GAIN_RG`` (``Im_B2R_Ctrl_Sensitivity`` ``0x41504e74``)
      - ``+0x240`` ``YBRINTE``, ``+0x244`` ``YBRINTF`` (W1C)
      - ``+0x280`` ``YBR_TRG``, ``+0x288`` ``YBR_A`` (Bayer DDR input)
      - ``+0x300`` ``YBW_TRG``, ``+0x304`` ``YBW_CTL`` (bit 0: 0=planar RGB, 1=RGBA8888)
      - ``+0x340/+0x350/+0x360`` ``YBW_A0/A1/A2`` (output DDR R/G/B addrs), ``+0x344`` stride
    """

    REG_SR = 0x000
    REG_B2R_INT_EN = 0x004
    REG_B2R_INT_FLG = 0x008
    REG_WB_GAIN_RG = 0x080     # Q8 (gain_g << 16) | gain_r
    REG_WB_GAIN_BG = 0x084     # Q8 (gain_gb << 16) | gain_b
    REG_CCM_0 = 0x090          # 5 words (0x090..0x0A0): 9 signed int16 Q8 entries
    REG_BLACK_LEVEL = 0x0A8
    REG_WHITE_LEVEL = 0x0AC
    REG_YBR_INT_EN = 0x240
    REG_YBR_INT_FLG = 0x244
    REG_YBR_TRG = 0x280
    REG_YBR_A = 0x288
    REG_YBR_SIZE = 0x28C       # (height << 16) | width
    REG_YBR_STRIDE = 0x290     # bytes per Bayer row
    REG_YBW_TRG = 0x300
    REG_YBW_CTL = 0x304        # bit 0: 0 = planar RGB, 1 = interleaved RGBA8888 at YBW_A0
    REG_YBW_A0 = 0x340
    REG_YBW_DEF = 0x344
    REG_YBW_A1 = 0x350
    REG_YBW_A2 = 0x360

    def __init__(
        self,
        machine,
        gic: Gic | None = None,
        *,
        pipe: int = 0,
        base: int | None = None,
        irq: int | None = None,
        name: str | None = None,
    ):
        if base is None:
            base = B2R_PIPE0_BASE if pipe == 0 else B2R_PIPE1_BASE
        if irq is None:
            irq = B2R_PIPE0_IRQ if pipe == 0 else B2R_PIPE1_IRQ
        super().__init__(name or f"b2r{pipe}", base, B2R_SIZE)
        self.machine = machine
        self.gic = gic
        self.pipe = pipe
        self.irq = irq
        self.registers: dict[int, int] = {}
        self.b2r_int_flg = 0
        self.ybr_int_flg = 0
        self.frames_processed = 0
        self.dma_errors = 0
        self._reset()

    def _reset(self) -> None:
        ccm_w = _pack_matrix_words((256, 0, 0, 0, 256, 0, 0, 0, 256))
        self.registers = {
            self.REG_SR: 0,
            self.REG_B2R_INT_EN: 0,
            self.REG_WB_GAIN_RG: 0x01000100,
            self.REG_WB_GAIN_BG: 0x01000100,
            self.REG_CCM_0: ccm_w[0],
            self.REG_CCM_0 + 4: ccm_w[1],
            self.REG_CCM_0 + 8: ccm_w[2],
            self.REG_CCM_0 + 12: ccm_w[3],
            self.REG_CCM_0 + 16: ccm_w[4],
            self.REG_BLACK_LEVEL: 512,
            self.REG_WHITE_LEVEL: 16383,
            self.REG_YBR_INT_EN: 0,
            self.REG_YBR_TRG: 2,
            self.REG_YBW_TRG: 2,
            self.REG_YBW_CTL: 0,
        }
        self.b2r_int_flg = 0
        self.ybr_int_flg = 0
        self._update_irq()

    def _update_irq(self) -> None:
        if self.gic is None:
            return
        b2r_en = self.registers.get(self.REG_B2R_INT_EN, 0)
        ybr_en = self.registers.get(self.REG_YBR_INT_EN, 0)
        self.gic.set_level(self.irq, bool((self.b2r_int_flg & b2r_en) or (self.ybr_int_flg & ybr_en)))

    def _get_ccm(self) -> list[int]:
        return _unpack_matrix_words([self.registers.get(self.REG_CCM_0 + i * 4, 0) for i in range(5)])

    def _execute_dma(self) -> None:
        in_addr = self.registers.get(self.REG_YBR_A, 0)
        sz = self.registers.get(self.REG_YBR_SIZE, 0)
        w = sz & 0xFFFF
        h = (sz >> 16) & 0xFFFF
        if w < 2 or h < 2 or w > _MAX_DMA_DIM or h > _MAX_DMA_DIM or (w * h) > _MAX_DMA_PIXELS:
            self.dma_errors += 1
            return
        in_stride = self.registers.get(self.REG_YBR_STRIDE, 0) or (w * 2)
        if in_stride < w * 2:
            self.dma_errors += 1
            return

        black = self.registers.get(self.REG_BLACK_LEVEL, 512)
        white = self.registers.get(self.REG_WHITE_LEVEL, 16383)
        if white <= black:
            self.dma_errors += 1
            return

        raw_in = _safe_read_ddr(self.machine, in_addr, (h - 1) * in_stride + w * 2)
        if raw_in is None:
            self.dma_errors += 1
            return

        wb_rg = self.registers.get(self.REG_WB_GAIN_RG, 0x01000100)
        wb_bg = self.registers.get(self.REG_WB_GAIN_BG, 0x01000100)
        gain_r = (wb_rg & 0xFFFF) / 256.0
        gain_gr = ((wb_rg >> 16) & 0xFFFF) / 256.0
        gain_b = (wb_bg & 0xFFFF) / 256.0
        gain_gb = ((wb_bg >> 16) & 0xFFFF) / 256.0
        ccm = self._get_ccm()
        c00, c01, c02 = ccm[0] / 256.0, ccm[1] / 256.0, ccm[2] / 256.0
        c10, c11, c12 = ccm[3] / 256.0, ccm[4] / 256.0, ccm[5] / 256.0
        c20, c21, c22 = ccm[6] / 256.0, ccm[7] / 256.0, ccm[8] / 256.0
        span = float(white - black)

        # Unpack Bayer grid and subtract black level + apply per-phase WB gain
        grid: list[list[float]] = []
        for y in range(h):
            vals = struct.unpack_from(f"<{w}H", raw_in, y * in_stride)
            even_y = (y & 1) == 0
            g0 = gain_r if even_y else gain_gb
            g1 = gain_gr if even_y else gain_b
            row = [0.0] * w
            for x in range(w):
                v = (vals[x] - black) / span
                if v < 0.0:
                    v = 0.0
                elif v > 1.0:
                    v = 1.0
                row[x] = v * (g0 if (x & 1) == 0 else g1)
            grid.append(row)

        interleaved = bool(self.registers.get(self.REG_YBW_CTL, 0) & 1)
        out_a0 = self.registers.get(self.REG_YBW_A0, 0)
        out_a1 = self.registers.get(self.REG_YBW_A1, 0)
        out_a2 = self.registers.get(self.REG_YBW_A2, 0)

        if interleaved:
            out_stride = self.registers.get(self.REG_YBW_DEF, 0) or (w * 4)
            if out_stride < w * 4:
                self.dma_errors += 1
                return
            out_rgba = bytearray(h * out_stride)
        else:
            out_stride = self.registers.get(self.REG_YBW_DEF, 0) or w
            if out_stride < w:
                self.dma_errors += 1
                return
            out_r = bytearray(h * out_stride)
            out_g = bytearray(h * out_stride)
            out_b = bytearray(h * out_stride)

        # Bilinear RGGB demosaic + 3x3 CCM -> 8-bit RGB
        for y in range(h):
            ym = y - 1 if y > 0 else (1 if h > 1 else 0)
            yp = y + 1 if y + 1 < h else (h - 2 if h > 1 else 0)
            r_prev = grid[ym]
            r_cur = grid[y]
            r_next = grid[yp]
            even_y = (y & 1) == 0
            d_off = y * out_stride
            for x in range(w):
                xm = x - 1 if x > 0 else (1 if w > 1 else 0)
                xp = x + 1 if x + 1 < w else (w - 2 if w > 1 else 0)
                even_x = (x & 1) == 0
                if even_y and even_x:       # R site
                    rv = r_cur[x]
                    gv = 0.25 * (r_cur[xm] + r_cur[xp] + r_prev[x] + r_next[x])
                    bv = 0.25 * (r_prev[xm] + r_prev[xp] + r_next[xm] + r_next[xp])
                elif even_y and not even_x:  # Gr site
                    rv = 0.5 * (r_cur[xm] + r_cur[xp])
                    gv = r_cur[x]
                    bv = 0.5 * (r_prev[x] + r_next[x])
                elif not even_y and even_x:  # Gb site
                    rv = 0.5 * (r_prev[x] + r_next[x])
                    gv = r_cur[x]
                    bv = 0.5 * (r_cur[xm] + r_cur[xp])
                else:                        # B site
                    rv = 0.25 * (r_prev[xm] + r_prev[xp] + r_next[xm] + r_next[xp])
                    gv = 0.25 * (r_cur[xm] + r_cur[xp] + r_prev[x] + r_next[x])
                    bv = r_cur[x]

                rr = _clamp_u8(int(round((c00 * rv + c01 * gv + c02 * bv) * 255.0)))
                gg = _clamp_u8(int(round((c10 * rv + c11 * gv + c12 * bv) * 255.0)))
                bb = _clamp_u8(int(round((c20 * rv + c21 * gv + c22 * bv) * 255.0)))
                if interleaved:
                    o = d_off + x * 4
                    out_rgba[o] = rr
                    out_rgba[o + 1] = gg
                    out_rgba[o + 2] = bb
                    out_rgba[o + 3] = 255
                else:
                    out_r[d_off + x] = rr
                    out_g[d_off + x] = gg
                    out_b[d_off + x] = bb

        if interleaved:
            if not _write_rows(self.machine, out_a0, out_rgba, w * 4, out_stride):
                self.dma_errors += 1
                return
        else:
            if not (
                _write_rows(self.machine, out_a0, out_r, w, out_stride)
                and _write_rows(self.machine, out_a1, out_g, w, out_stride)
                and _write_rows(self.machine, out_a2, out_b, w, out_stride)
            ):
                self.dma_errors += 1
                return

        self.frames_processed += 1
        self.b2r_int_flg |= 1
        self.ybr_int_flg |= 1
        self._update_irq()

    def _read_word(self, word_off: int) -> int:
        if word_off == self.REG_B2R_INT_FLG:
            return self.b2r_int_flg
        if word_off == self.REG_YBR_INT_FLG:
            return self.ybr_int_flg
        return self.registers.get(word_off, 0)

    def read(self, offset: int, size: int) -> int:
        return _read_lanes(self._read_word, offset, size, limit=self.size)

    def write(self, offset: int, size: int, value: int) -> None:
        for word_off, merged, lanes in _iter_merged_words(self._read_word, offset, size, value, limit=self.size):
            if word_off == self.REG_SR:
                if (merged & 1) and 0 in lanes:
                    self._reset()
                else:
                    self.registers[word_off] = merged & ~1
                continue
            if word_off == self.REG_B2R_INT_FLG:
                lane_mask = sum(0xFF << (8 * l) for l in lanes)
                self.b2r_int_flg &= ~(merged & lane_mask)
                self._update_irq()
                continue
            if word_off == self.REG_YBR_INT_FLG:
                lane_mask = sum(0xFF << (8 * l) for l in lanes)
                self.ybr_int_flg &= ~(merged & lane_mask)
                self._update_irq()
                continue
            if word_off in (self.REG_YBR_TRG, self.REG_YBW_TRG):
                if 0 in lanes and (merged & 0x3) == 3:
                    self.registers[word_off] = 3
                    if word_off == self.REG_YBR_TRG:
                        self._execute_dma()
                    self.registers[word_off] = 2
                else:
                    self.registers[word_off] = (merged & ~0x3) | 2
                continue
            self.registers[word_off] = merged
            if word_off in (self.REG_B2R_INT_EN, self.REG_YBR_INT_EN):
                self._update_irq()

    def snapshot(self) -> dict[str, object]:
        wb_rg = self.registers.get(self.REG_WB_GAIN_RG, 0x01000100)
        wb_bg = self.registers.get(self.REG_WB_GAIN_BG, 0x01000100)
        sz = self.registers.get(self.REG_YBR_SIZE, 0)
        return {
            "name": self.name,
            "base": f"{self.base:#010x}",
            "irq": self.irq,
            "in_addr": f"{self.registers.get(self.REG_YBR_A, 0):#010x}",
            "out_addrs": [
                f"{self.registers.get(self.REG_YBW_A0, 0):#010x}",
                f"{self.registers.get(self.REG_YBW_A1, 0):#010x}",
                f"{self.registers.get(self.REG_YBW_A2, 0):#010x}",
            ],
            "size": [sz & 0xFFFF, (sz >> 16) & 0xFFFF],
            "wb_gains": [
                round((wb_rg & 0xFFFF) / 256.0, 3),
                round(((wb_rg >> 16) & 0xFFFF) / 256.0, 3),
                round(((wb_bg >> 16) & 0xFFFF) / 256.0, 3),
                round((wb_bg & 0xFFFF) / 256.0, 3),
            ],
            "ccm": self._get_ccm(),
            "black_level": self.registers.get(self.REG_BLACK_LEVEL, 512),
            "white_level": self.registers.get(self.REG_WHITE_LEVEL, 16383),
            "int_flg": f"{self.b2r_int_flg:#x}",
            "frames_processed": self.frames_processed,
            "dma_errors": self.dma_errors,
        }


# ---------------------------------------------------------------------------
# 3. LTM Block (Local Tone Mapping & Dynamic-Range Compression)
# ---------------------------------------------------------------------------


class LtmBlock(Device):
    """Socionext SC2000A LTM block (Pipe 0: ``0x28413800``, Pipe 1: ``0x28513800``).

    Firmware-verified offsets:
      - ``+0x000`` ``SR``, ``+0x004`` ``SRAMEN``, ``+0x008`` ``TRG`` (``3`` start / ``2`` idle)
      - ``+0x018`` ``LINT0`` (IRQ enable), ``+0x01C`` ``LINT1`` (IRQ flag, W1C)
      - ``+0x084`` ``LSDRDEF`` (input stride), ``+0x08C/+0x090/+0x094`` input RGB addrs
      - ``+0x0BC/+0x0C4/+0x0CC`` output RGB addrs, ``+0x0C0/+0x0C8/+0x0D0`` output strides
      - ``+0x31C`` ``LBLENDO`` (local tone blend enable/offset), ``+0x320`` ``LBLEND`` (Q8 strength)
    """

    REG_SR = 0x000
    REG_SRAMEN = 0x004
    REG_TRG = 0x008
    REG_INT_EN = 0x018
    REG_INT_FLG = 0x01C
    REG_IN_SIZE = 0x080        # modelled: (height << 16) | width
    REG_LSDRDEF = 0x084
    REG_LSDRADR_R = 0x08C
    REG_LSDRADR_G = 0x090
    REG_LSDRADR_B = 0x094
    REG_LSDWADR_R = 0x0BC
    REG_LSDWDEF_R = 0x0C0
    REG_LSDWADR_G = 0x0C4
    REG_LSDWDEF_G = 0x0C8
    REG_LSDWADR_B = 0x0CC
    REG_LSDWDEF_B = 0x0D0
    REG_LBLENDO = 0x31C        # bit 0 = enable LTM curve
    REG_LBLEND = 0x320         # Q8 strength 0..256 (0 = passthrough, 256 = full local tone lift)

    def __init__(
        self,
        machine,
        gic: Gic | None = None,
        *,
        pipe: int = 0,
        base: int | None = None,
        irq: int | None = None,
        name: str | None = None,
    ):
        if base is None:
            base = LTM_PIPE0_BASE if pipe == 0 else LTM_PIPE1_BASE
        if irq is None:
            irq = LTM_PIPE0_IRQ if pipe == 0 else LTM_PIPE1_IRQ
        super().__init__(name or f"ltm{pipe}", base, LTM_SIZE)
        self.machine = machine
        self.gic = gic
        self.pipe = pipe
        self.irq = irq
        self.registers: dict[int, int] = {}
        self.int_flg = 0
        self.frames_processed = 0
        self.dma_errors = 0
        self._reset()

    def _reset(self) -> None:
        self.registers = {
            self.REG_SR: 0,
            self.REG_SRAMEN: 0,
            self.REG_TRG: 2,
            self.REG_INT_EN: 0,
            self.REG_LBLENDO: 1,
            self.REG_LBLEND: 0,
        }
        self.int_flg = 0
        self._update_irq()

    def _update_irq(self) -> None:
        if self.gic is None:
            return
        en = self.registers.get(self.REG_INT_EN, 0)
        self.gic.set_level(self.irq, bool(self.int_flg & en))

    def _build_tone_lut(self) -> bytes:
        enabled = bool(self.registers.get(self.REG_LBLENDO, 0) & 1)
        strength = min(256, self.registers.get(self.REG_LBLEND, 0) & 0x1FF) / 256.0
        if not enabled or strength <= 0.0:
            return bytes(range(256))
        # Log-like shadow-lift / highlight-rolloff tone curve blended with linear identity
        lut = bytearray(256)
        k = 1.0 + 3.0 * strength
        denom = math.log1p(k)
        for i in range(256):
            x = i / 255.0
            mapped = math.log1p(k * x) / denom
            y = x * (1.0 - strength) + mapped * strength
            lut[i] = _clamp_u8(int(round(y * 255.0)))
        return bytes(lut)

    def _execute_dma(self) -> None:
        sz = self.registers.get(self.REG_IN_SIZE, 0)
        w = sz & 0xFFFF
        h = (sz >> 16) & 0xFFFF
        if w < 1 or h < 1 or w > _MAX_DMA_DIM or h > _MAX_DMA_DIM or (w * h) > _MAX_DMA_PIXELS:
            self.dma_errors += 1
            return
        in_stride = self.registers.get(self.REG_LSDRDEF, 0) or w
        if in_stride < w:
            self.dma_errors += 1
            return

        in_addrs = (
            self.registers.get(self.REG_LSDRADR_R, 0),
            self.registers.get(self.REG_LSDRADR_G, 0),
            self.registers.get(self.REG_LSDRADR_B, 0),
        )
        out_addrs = (
            self.registers.get(self.REG_LSDWADR_R, 0),
            self.registers.get(self.REG_LSDWADR_G, 0),
            self.registers.get(self.REG_LSDWADR_B, 0),
        )
        out_strides = (
            self.registers.get(self.REG_LSDWDEF_R, 0) or w,
            self.registers.get(self.REG_LSDWDEF_G, 0) or w,
            self.registers.get(self.REG_LSDWDEF_B, 0) or w,
        )
        if any(s < w for s in out_strides):
            self.dma_errors += 1
            return

        in_len = (h - 1) * in_stride + w
        planes = [_safe_read_ddr(self.machine, a, in_len) for a in in_addrs]
        if any(p is None for p in planes):
            self.dma_errors += 1
            return

        lut = self._build_tone_lut()
        for ch in range(3):
            src = planes[ch]
            assert src is not None
            ostr = out_strides[ch]
            dst = bytearray(h * ostr)
            for y in range(h):
                row_bytes = src[y * in_stride : y * in_stride + w]
                dst[y * ostr : y * ostr + w] = row_bytes.translate(lut)
            if not _write_rows(self.machine, out_addrs[ch], dst, w, ostr):
                self.dma_errors += 1
                return

        self.frames_processed += 1
        self.int_flg |= 1
        self._update_irq()

    def _read_word(self, word_off: int) -> int:
        if word_off == self.REG_INT_FLG:
            return self.int_flg
        return self.registers.get(word_off, 0)

    def read(self, offset: int, size: int) -> int:
        return _read_lanes(self._read_word, offset, size, limit=self.size)

    def write(self, offset: int, size: int, value: int) -> None:
        for word_off, merged, lanes in _iter_merged_words(self._read_word, offset, size, value, limit=self.size):
            if word_off == self.REG_SR:
                if (merged & 1) and 0 in lanes:
                    self._reset()
                else:
                    self.registers[word_off] = merged & ~1
                continue
            if word_off == self.REG_INT_FLG:
                lane_mask = sum(0xFF << (8 * l) for l in lanes)
                self.int_flg &= ~(merged & lane_mask)
                self._update_irq()
                continue
            if word_off == self.REG_TRG:
                if 0 in lanes and (merged & 0x3) == 3:
                    self.registers[word_off] = 3
                    self._execute_dma()
                    self.registers[word_off] = 2
                else:
                    self.registers[word_off] = (merged & ~0x3) | 2
                continue
            self.registers[word_off] = merged
            if word_off == self.REG_INT_EN:
                self._update_irq()

    def snapshot(self) -> dict[str, object]:
        sz = self.registers.get(self.REG_IN_SIZE, 0)
        return {
            "name": self.name,
            "base": f"{self.base:#010x}",
            "irq": self.irq,
            "size": [sz & 0xFFFF, (sz >> 16) & 0xFFFF],
            "enabled": bool(self.registers.get(self.REG_LBLENDO, 0) & 1),
            "blend_strength": round((self.registers.get(self.REG_LBLEND, 0) & 0x1FF) / 256.0, 3),
            "int_flg": f"{self.int_flg:#x}",
            "frames_processed": self.frames_processed,
            "dma_errors": self.dma_errors,
        }


# ---------------------------------------------------------------------------
# 4. R2Y Block (3x3 Color Matrix + Gamma + RGB -> NV12 YCbCr Conversion)
# ---------------------------------------------------------------------------


class R2yBlock(Device):
    """Socionext SC2000A R2Y block (Pipe 0: ``0x28418000``, Pipe 1: ``0x28518000``).

    Firmware-verified offsets:
      - ``+0x008`` ``YYINTE``, ``+0x00C`` ``YYINTF`` (W1C)
      - ``+0x080`` ``CC0_CTL``, ``+0x0A0..+0x0B0`` ``CC0_K`` (3x3 Q8 RGB->YCbCr matrix)
      - ``+0x4080`` ``F_R2Y_INT_EN``, ``+0x4084`` ``F_R2Y_INT_FLG`` (W1C)
      - ``+0x40C0`` ``YYR_TRG``, ``+0x40D0/+0x40D4/+0x40D8`` input RGB DDR addrs
      - ``+0x4100`` ``YYW_TRG``, ``+0x4104`` ``YYW_CTL`` (bit 0: 0=planar RGB, 1=RGBA8888)
      - ``+0x4200/+0x4210/+0x4220`` output Y/UV/Cr DDR addrs, ``+0x4204/+0x4214`` strides
    """

    REG_SR = 0x000
    REG_YYINTE = 0x008
    REG_YYINTF = 0x00C
    REG_CC0_CTL = 0x080
    REG_CC0_K0 = 0x0A0         # 5 words (0x0A0..0x0B0): 9 signed int16 Q8 entries
    REG_CHROMA_GAIN = 0x0C0    # modelled Q8 saturation scale (256 = 1.0x, 0 = monochrome)
    REG_GAMMA_EN = 0x0C4       # modelled bit 0 = apply sRGB gamma OETF before YCbCr

    REG_F_INT_EN = 0x4080
    REG_F_INT_FLG = 0x4084
    REG_YYR_TRG = 0x40C0
    REG_YYR_SIZE = 0x40C8      # modelled: (height << 16) | width
    REG_YYR_DEF = 0x40CC       # modelled: input row stride in bytes
    REG_YYR_A0 = 0x40D0
    REG_YYR_A1 = 0x40D4
    REG_YYR_A2 = 0x40D8
    REG_YYW_TRG = 0x4100
    REG_YYW_CTL = 0x4104       # bit 0: 0 = planar RGB input, 1 = interleaved RGBA8888 at YYR_A0
    REG_YYW_Y_ADDR = 0x4200
    REG_YYW_Y_DEF = 0x4204
    REG_YYW_UV_ADDR = 0x4210
    REG_YYW_UV_DEF = 0x4214
    REG_YYW_CR_ADDR = 0x4220

    def __init__(
        self,
        machine,
        gic: Gic | None = None,
        *,
        pipe: int = 0,
        base: int | None = None,
        irq: int | None = None,
        name: str | None = None,
    ):
        if base is None:
            base = R2Y_PIPE0_BASE if pipe == 0 else R2Y_PIPE1_BASE
        if irq is None:
            irq = R2Y_PIPE0_IRQ if pipe == 0 else R2Y_PIPE1_IRQ
        super().__init__(name or f"r2y{pipe}", base, R2Y_SIZE)
        self.machine = machine
        self.gic = gic
        self.pipe = pipe
        self.irq = irq
        self.registers: dict[int, int] = {}
        self.yy_int_flg = 0
        self.f_int_flg = 0
        self.frames_processed = 0
        self.dma_errors = 0
        self._reset()

    def _reset(self) -> None:
        mw = _pack_matrix_words(DEFAULT_R2Y_MATRIX)
        self.registers = {
            self.REG_SR: 0,
            self.REG_YYINTE: 0,
            self.REG_CC0_CTL: 1,
            self.REG_CC0_K0: mw[0],
            self.REG_CC0_K0 + 4: mw[1],
            self.REG_CC0_K0 + 8: mw[2],
            self.REG_CC0_K0 + 12: mw[3],
            self.REG_CC0_K0 + 16: mw[4],
            self.REG_CHROMA_GAIN: 256,
            self.REG_GAMMA_EN: 0,
            self.REG_F_INT_EN: 0,
            self.REG_YYR_TRG: 2,
            self.REG_YYW_TRG: 2,
            self.REG_YYW_CTL: 0,
        }
        self.yy_int_flg = 0
        self.f_int_flg = 0
        self._update_irq()

    def _update_irq(self) -> None:
        if self.gic is None:
            return
        yy_en = self.registers.get(self.REG_YYINTE, 0)
        f_en = self.registers.get(self.REG_F_INT_EN, 0)
        self.gic.set_level(self.irq, bool((self.yy_int_flg & yy_en) or (self.f_int_flg & f_en)))

    def _get_matrix(self) -> list[int]:
        return _unpack_matrix_words([self.registers.get(self.REG_CC0_K0 + i * 4, 0) for i in range(5)])

    @staticmethod
    def _srgb_oetf_lut() -> bytes:
        lut = bytearray(256)
        for i in range(256):
            lin = i / 255.0
            enc = 12.92 * lin if lin <= 0.0031308 else (1.055 * (lin ** (1.0 / 2.4)) - 0.055)
            lut[i] = _clamp_u8(int(round(enc * 255.0)))
        return bytes(lut)

    def _execute_dma(self) -> None:
        sz = self.registers.get(self.REG_YYR_SIZE, 0)
        w = sz & 0xFFFF
        h = (sz >> 16) & 0xFFFF
        if w < 2 or h < 2 or (w & 1) or (h & 1) or w > _MAX_DMA_DIM or h > _MAX_DMA_DIM or (w * h) > _MAX_DMA_PIXELS:
            self.dma_errors += 1
            return

        y_addr = self.registers.get(self.REG_YYW_Y_ADDR, 0)
        uv_addr = self.registers.get(self.REG_YYW_UV_ADDR, 0)
        y_stride = self.registers.get(self.REG_YYW_Y_DEF, 0) or w
        uv_stride = self.registers.get(self.REG_YYW_UV_DEF, 0) or w
        if y_stride < w or uv_stride < w:
            self.dma_errors += 1
            return

        interleaved = bool(self.registers.get(self.REG_YYW_CTL, 0) & 1)
        gamma_en = bool(self.registers.get(self.REG_GAMMA_EN, 0) & 1)
        gamma_lut = self._srgb_oetf_lut() if gamma_en else None

        if interleaved:
            in_stride = self.registers.get(self.REG_YYR_DEF, 0) or (w * 4)
            if in_stride < w * 4:
                self.dma_errors += 1
                return
            raw = _safe_read_ddr(self.machine, self.registers.get(self.REG_YYR_A0, 0), (h - 1) * in_stride + w * 4)
            if raw is None:
                self.dma_errors += 1
                return
            rgba = bytearray(w * h * 4)
            for py in range(h):
                row = raw[py * in_stride : py * in_stride + w * 4]
                rgba[py * w * 4 : (py + 1) * w * 4] = row.translate(gamma_lut) if gamma_lut else row
        else:
            in_stride = self.registers.get(self.REG_YYR_DEF, 0) or w
            if in_stride < w:
                self.dma_errors += 1
                return
            in_len = (h - 1) * in_stride + w
            rp = _safe_read_ddr(self.machine, self.registers.get(self.REG_YYR_A0, 0), in_len)
            gp = _safe_read_ddr(self.machine, self.registers.get(self.REG_YYR_A1, 0), in_len)
            bp = _safe_read_ddr(self.machine, self.registers.get(self.REG_YYR_A2, 0), in_len)
            if rp is None or gp is None or bp is None:
                self.dma_errors += 1
                return
            rgba = bytearray(w * h * 4)
            r_flat = bytearray(w * h)
            g_flat = bytearray(w * h)
            b_flat = bytearray(w * h)
            for py in range(h):
                s0 = py * in_stride
                d0 = py * w
                rr = rp[s0 : s0 + w]
                gg = gp[s0 : s0 + w]
                bb = bp[s0 : s0 + w]
                r_flat[d0 : d0 + w] = rr.translate(gamma_lut) if gamma_lut else rr
                g_flat[d0 : d0 + w] = gg.translate(gamma_lut) if gamma_lut else gg
                b_flat[d0 : d0 + w] = bb.translate(gamma_lut) if gamma_lut else bb
            rgba[0::4] = r_flat
            rgba[1::4] = g_flat
            rgba[2::4] = b_flat
            rgba[3::4] = b"\xff" * (w * h)

        mat = self._get_matrix()
        chroma_gain = self.registers.get(self.REG_CHROMA_GAIN, 256) & 0xFFFF

        simd = _get_simd()
        if (
            simd is not None
            and hasattr(simd, "rgba_to_nv12_simd")
            and tuple(mat) == DEFAULT_R2Y_MATRIX
            and chroma_gain == 256
        ):
            y_tight, uv_tight = simd.rgba_to_nv12_simd(rgba, w, h)
        else:
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = mat
            rs = rgba[0::4]
            gs = rgba[1::4]
            bs = rgba[2::4]
            y_tight = bytearray(
                _clamp_u8((m00 * r + m01 * g + m02 * b + 128) >> 8)
                for r, g, b in zip(rs, gs, bs)
            )
            uv_tight = bytearray(w * (h // 2))
            for py in range(0, h, 2):
                r0 = py * w
                r1 = r0 + w
                uv_row = (py // 2) * w
                for px in range(0, w, 2):
                    i00 = r0 + px
                    r = (rs[i00] + rs[i00 + 1] + rs[r1 + px] + rs[r1 + px + 1] + 2) >> 2
                    g = (gs[i00] + gs[i00 + 1] + gs[r1 + px] + gs[r1 + px + 1] + 2) >> 2
                    b = (bs[i00] + bs[i00 + 1] + bs[r1 + px] + bs[r1 + px + 1] + 2) >> 2
                    cb = (m10 * r + m11 * g + m12 * b + 128) >> 8
                    cr = (m20 * r + m21 * g + m22 * b + 128) >> 8
                    if chroma_gain != 256:
                        cb = (cb * chroma_gain + 128) >> 8
                        cr = (cr * chroma_gain + 128) >> 8
                    uv_tight[uv_row + px] = _clamp_u8(128 + cb)
                    uv_tight[uv_row + px + 1] = _clamp_u8(128 + cr)

        if y_stride == w:
            y_out = y_tight
        else:
            y_out = bytearray(h * y_stride)
            for py in range(h):
                y_out[py * y_stride : py * y_stride + w] = y_tight[py * w : (py + 1) * w]

        uv_h = h // 2
        if uv_stride == w:
            uv_out = uv_tight
        else:
            uv_out = bytearray(uv_h * uv_stride)
            for py in range(uv_h):
                uv_out[py * uv_stride : py * uv_stride + w] = uv_tight[py * w : (py + 1) * w]

        if not (_write_rows(self.machine, y_addr, y_out, w, y_stride) and _write_rows(self.machine, uv_addr, uv_out, w, uv_stride)):
            self.dma_errors += 1
            return

        self.frames_processed += 1
        self.yy_int_flg |= 1
        self.f_int_flg |= 1
        self._update_irq()

    def _read_word(self, word_off: int) -> int:
        if word_off == self.REG_YYINTF:
            return self.yy_int_flg
        if word_off == self.REG_F_INT_FLG:
            return self.f_int_flg
        return self.registers.get(word_off, 0)

    def read(self, offset: int, size: int) -> int:
        return _read_lanes(self._read_word, offset, size, limit=self.size)

    def write(self, offset: int, size: int, value: int) -> None:
        for word_off, merged, lanes in _iter_merged_words(self._read_word, offset, size, value, limit=self.size):
            if word_off == self.REG_SR:
                if (merged & 1) and 0 in lanes:
                    self._reset()
                else:
                    self.registers[word_off] = merged & ~1
                continue
            if word_off == self.REG_YYINTF:
                lane_mask = sum(0xFF << (8 * l) for l in lanes)
                self.yy_int_flg &= ~(merged & lane_mask)
                self._update_irq()
                continue
            if word_off == self.REG_F_INT_FLG:
                lane_mask = sum(0xFF << (8 * l) for l in lanes)
                self.f_int_flg &= ~(merged & lane_mask)
                self._update_irq()
                continue
            if word_off in (self.REG_YYR_TRG, self.REG_YYW_TRG):
                if 0 in lanes and (merged & 0x3) == 3:
                    self.registers[word_off] = 3
                    if word_off == self.REG_YYR_TRG:
                        self._execute_dma()
                    self.registers[word_off] = 2
                else:
                    self.registers[word_off] = (merged & ~0x3) | 2
                continue
            self.registers[word_off] = merged
            if word_off in (self.REG_YYINTE, self.REG_F_INT_EN):
                self._update_irq()

    def snapshot(self) -> dict[str, object]:
        sz = self.registers.get(self.REG_YYR_SIZE, 0)
        return {
            "name": self.name,
            "base": f"{self.base:#010x}",
            "irq": self.irq,
            "size": [sz & 0xFFFF, (sz >> 16) & 0xFFFF],
            "y_addr": f"{self.registers.get(self.REG_YYW_Y_ADDR, 0):#010x}",
            "uv_addr": f"{self.registers.get(self.REG_YYW_UV_ADDR, 0):#010x}",
            "cc0_matrix": self._get_matrix(),
            "chroma_gain": round((self.registers.get(self.REG_CHROMA_GAIN, 256) & 0xFFFF) / 256.0, 3),
            "gamma_enabled": bool(self.registers.get(self.REG_GAMMA_EN, 0) & 1),
            "int_flg": f"{self.f_int_flg:#x}",
            "frames_processed": self.frames_processed,
            "dma_errors": self.dma_errors,
        }


# ---------------------------------------------------------------------------
# 5. Sony IMX455 SPI Sensor Device (Drop-in subclass of soc.Imx455Sensor)
# ---------------------------------------------------------------------------


class Imx455SensorDevice(Imx455Sensor):
    """Sony IMX455 full-frame CMOS SPI register model with decoded Leica M11 telemetry.

    Drop-in subclass of ``m11lab.soc.Imx455Sensor`` handling the verified 32-bit
    SPI frame format from ``img_sensor_imx_455_write_reg`` (``0x41274a10``):
      ``[cmd (0x81=write, 0x82=read), addr_hi, addr_lo, data]``.
    """

    REG_STANDBY = 0x0000       # bit 0: 0 = operating, 1 = standby (0x4126f8a8)
    REG_READOUT = 0x0001       # readout type (binning and bit depth)
    # Named as in the firmware's exposure log. The frame length (VDOCYC) is not sent here.
    REG_SVR_LO = 0x0012        # whole extra frames of exposure (0x41272468)
    REG_SVR_HI = 0x0013
    REG_SPL_LO = 0x0014        # always written as 0 or a frame count (0x41272490)
    REG_SPL_HI = 0x0015
    REG_SHR_LO = 0x0016        # line where exposure starts, in 2-line units (0x412724b8)
    REG_SHR_HI = 0x0017
    REG_CLPAPGC = 0x002D       # gain clamp / control (0x41270624)
    REG_APGC_N_LO = 0x002E     # analog gain normal (0x412706bc)
    REG_APGC_N_HI = 0x002F
    REG_APGC_S_LO = 0x0030     # analog gain short (0x412706ec)
    REG_APGC_S_HI = 0x0031
    REG_MGAIN_LO = 0x004D      # master gain (0x4127071c)
    REG_MGAIN_HI = 0x004E
    REG_MODE_CTRL = 0x004F     # mode/clock init ctrl (0x4126f36c)
    REG_XMSTA = 0x019E         # bit 2: 0 = streaming, 1 = master hold (0x4126f8f4)

    def __init__(self, channel: int | None = None):
        super().__init__(channel=channel)
        # Power-on defaults: standby=1 (bit 0 set), XMSTA=1 (bit 2 set)
        self.regs[self.REG_STANDBY] = 0x01
        self.regs[self.REG_XMSTA] = 0x04

    def write_reg(self, reg: int, data: int) -> None:
        """Write an 8-bit IMX455 SPI register using the exact 32-bit wire encoding."""
        word = 0x81 | (((reg >> 8) & 0xFF) << 8) | ((reg & 0xFF) << 16) | ((data & 0xFF) << 24)
        self(0 if self.channel is None else self.channel, word)

    def read_reg(self, reg: int) -> int:
        """Read an 8-bit IMX455 SPI register using the exact 32-bit wire encoding."""
        word = 0x82 | (((reg >> 8) & 0xFF) << 8) | ((reg & 0xFF) << 16)
        return (self(0 if self.channel is None else self.channel, word) >> 24) & 0xFF

    def _reg16(self, lo: int, hi: int) -> int:
        return (self.regs.get(lo, 0) & 0xFF) | ((self.regs.get(hi, 0) & 0xFF) << 8)

    @property
    def standby(self) -> bool:
        return bool(self.regs.get(self.REG_STANDBY, 1) & 0x01)

    @property
    def streaming(self) -> bool:
        return (not self.standby) and (not bool(self.regs.get(self.REG_XMSTA, 0x04) & 0x04))

    @property
    def svr(self) -> int:
        """Whole extra frames of exposure."""
        return self._reg16(self.REG_SVR_LO, self.REG_SVR_HI)

    @property
    def shr(self) -> int:
        """Line at which the exposure starts, in units of two lines."""
        return self._reg16(self.REG_SHR_LO, self.REG_SHR_HI)

    @property
    def apgc_normal(self) -> int:
        return self._reg16(self.REG_APGC_N_LO, self.REG_APGC_N_HI)

    @property
    def gain_db(self) -> float:
        # Sony IMX455 PGA gain code: ~0.03 dB/step (or 0 dB when APGC_N == 0)
        return round(self.apgc_normal * 0.03, 2)

    @property
    def writes_count(self) -> int:
        return self.writes

    @property
    def reads_count(self) -> int:
        return self.reads

    def snapshot(self) -> dict[str, object]:
        return {
            "sensor": "SONY_IMX455",
            "bus": "SniSpi",
            "standby": self.standby,
            "streaming": self.streaming,
            "readout_code": f"{self.regs.get(self.REG_READOUT, 0):#04x}",
            "shr": self.shr,
            "svr": self.svr,
            "apgc_normal": self.apgc_normal,
            "gain_db": self.gain_db,
            "writes_count": self.writes,
            "reads_count": self.reads,
        }


# ---------------------------------------------------------------------------
# 6. Unified ISP Subsystem Bundle & Telemetry Snapshot
# ---------------------------------------------------------------------------


@dataclass
class IspTelemetry:
    """Bundled SC2000A ISP MMIO blocks and Sony IMX455 SPI sensor device."""

    sro: SroBlock
    b2r: B2rBlock
    ltm: LtmBlock
    r2y: R2yBlock
    imx455: Imx455SensorDevice
    sro1: SroBlock | None = None
    b2r1: B2rBlock | None = None
    ltm1: LtmBlock | None = None
    r2y1: R2yBlock | None = None

    def snapshot(self) -> dict[str, object]:
        out: dict[str, object] = {
            "sro": self.sro.snapshot(),
            "b2r": self.b2r.snapshot(),
            "ltm": self.ltm.snapshot(),
            "r2y": self.r2y.snapshot(),
            "imx455": self.imx455.snapshot(),
        }
        if self.sro1 is not None:
            out["pipe1"] = {
                "sro": self.sro1.snapshot(),
                "b2r": self.b2r1.snapshot() if self.b2r1 else None,
                "ltm": self.ltm1.snapshot() if self.ltm1 else None,
                "r2y": self.r2y1.snapshot() if self.r2y1 else None,
            }
        return out


def attach_isp_mmio(
    machine,
    gic: Gic | None = None,
    *,
    spi=None,
    dual_pipe: bool = True,
) -> IspTelemetry:
    """Attach SC2000A SRO/B2R/LTM/R2Y MMIO blocks and IMX455 SPI device to ``machine``."""
    if gic is None and hasattr(machine, "models"):
        gic = machine.models.get("gic")
    if spi is None and hasattr(machine, "models"):
        spi = machine.models.get("spi")

    sro0 = machine.add_device(SroBlock(machine, gic, pipe=0))
    b2r0 = machine.add_device(B2rBlock(machine, gic, pipe=0))
    ltm0 = machine.add_device(LtmBlock(machine, gic, pipe=0))
    r2y0 = machine.add_device(R2yBlock(machine, gic, pipe=0))

    sro1 = b2r1 = ltm1 = r2y1 = None
    if dual_pipe:
        sro1 = machine.add_device(SroBlock(machine, gic, pipe=1))
        b2r1 = machine.add_device(B2rBlock(machine, gic, pipe=1))
        ltm1 = machine.add_device(LtmBlock(machine, gic, pipe=1))
        r2y1 = machine.add_device(R2yBlock(machine, gic, pipe=1))

    imx455 = Imx455SensorDevice()
    if spi is not None:
        spi.handler = imx455

    isp = IspTelemetry(
        sro=sro0,
        b2r=b2r0,
        ltm=ltm0,
        r2y=r2y0,
        imx455=imx455,
        sro1=sro1,
        b2r1=b2r1,
        ltm1=ltm1,
        r2y1=r2y1,
    )
    if hasattr(machine, "models") and isinstance(machine.models, dict):
        machine.models["isp"] = isp
        machine.models["sro"] = sro0
        machine.models["b2r"] = b2r0
        machine.models["ltm"] = ltm0
        machine.models["r2y"] = r2y0
        machine.models["imx455"] = imx455
        if dual_pipe:
            machine.models["sro1"] = sro1
            machine.models["b2r1"] = b2r1
            machine.models["ltm1"] = ltm1
            machine.models["r2y1"] = r2y1
    return isp
