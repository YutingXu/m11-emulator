# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for m11lab.isp_mmio (SC2000A SRO/B2R/LTM/R2Y MMIO & IMX455 SPI)."""
from __future__ import annotations

import json
import struct
import unittest
from pathlib import Path

from m11lab.isp_mmio import (
    B2R_PIPE0_BASE,
    B2R_PIPE0_IRQ,
    B2R_PIPE1_BASE,
    B2R_PIPE1_IRQ,
    LTM_PIPE0_BASE,
    LTM_PIPE0_IRQ,
    LTM_PIPE1_BASE,
    LTM_PIPE1_IRQ,
    R2Y_PIPE0_BASE,
    R2Y_PIPE0_IRQ,
    R2Y_PIPE1_BASE,
    R2Y_PIPE1_IRQ,
    SRO_PIPE0_BASE,
    SRO_PIPE0_IRQ,
    SRO_PIPE1_BASE,
    SRO_PIPE1_IRQ,
    B2rBlock,
    Imx455SensorDevice,
    IspTelemetry,
    LtmBlock,
    R2yBlock,
    SroBlock,
    attach_isp_mmio,
)
from m11lab.lut import nv12_to_rgba
from m11lab.machine import Machine
from m11lab.soc import Gic, SniSpi

REPO_ROOT = Path(__file__).resolve().parents[1]
M11_FW = REPO_ROOT / "firmware" / "LEICA_M11_2.6.4.FW"


def _make_bayer14_quadrants(w: int, h: int, black: int = 512, white: int = 16383) -> bytearray:
    """Create a 14-bit RGGB Bayer frame with 4 solid quadrants:
    TL = Red, TR = Green, BL = Blue, BR = Neutral White.
    """
    buf = bytearray(w * h * 2)
    span = white - black
    hi = black + int(span * 0.90)
    lo = black + int(span * 0.05)
    for y in range(h):
        even_y = (y & 1) == 0
        for x in range(w):
            even_x = (x & 1) == 0
            top = y < (h // 2)
            left = x < (w // 2)
            if top and left:          # Red
                r, g, b = hi, lo, lo
            elif top and not left:    # Green
                r, g, b = lo, hi, lo
            elif not top and left:    # Blue
                r, g, b = lo, lo, hi
            else:                     # White
                r, g, b = hi, hi, hi
            if even_y and even_x:
                val = r
            elif even_y and not even_x:
                val = g
            elif not even_y and even_x:
                val = g
            else:
                val = b
            struct.pack_into("<H", buf, (y * w + x) * 2, val)
    return buf


def _make_test_machine() -> tuple[Machine, Gic, SniSpi, IspTelemetry]:
    m = Machine(cores=1)
    m.map_ram(0x40000000, 0x00400000, "ddr")
    gic = m.add_device(Gic(m))
    spi = m.add_device(SniSpi())
    m.models = {"gic": gic, "spi": spi}
    isp = attach_isp_mmio(m, gic, spi=spi, dual_pipe=True)
    return m, gic, spi, isp


def _mmio_w32(m: Machine, addr: int, val: int) -> None:
    dev, _ = m.bus.lookup(addr)
    assert dev is not None, f"unmapped MMIO {addr:#010x}"
    dev.write(addr - dev.base, 4, val)


def _mmio_r32(m: Machine, addr: int) -> int:
    dev, _ = m.bus.lookup(addr)
    assert dev is not None, f"unmapped MMIO {addr:#010x}"
    return dev.read(addr - dev.base, 4)


class TestIspMmioPipeline(unittest.TestCase):
    def test_packed_rows_of_odd_width_keep_their_real_spacing(self):
        m, _, _, isp = _make_test_machine()
        rows = [[100 * y + x for x in range(5)] for y in range(4)]
        m.write(0x40010000, b"".join(struct.pack("<5H", *row) for row in rows))
        for reg, value in ((SroBlock.REG_IN_ADDR, 0x40010000), (SroBlock.REG_OUT_ADDR, 0x40020000),
                           (SroBlock.REG_IN_SIZE, (4 << 16) | 5), (SroBlock.REG_TRG, 3)):
            _mmio_w32(m, SRO_PIPE0_BASE + reg, value)
        self.assertEqual(isp.sro.dma_errors, 0)
        self.assertEqual(struct.unpack("<16H", m.read(0x40020000, 32)),
                         tuple(v for row in rows for v in row[:4]))

    def test_end_to_end_sro_b2r_ltm_r2y_pipeline_via_mmio(self):
        m, gic, _, isp = _make_test_machine()
        w, h = 36, 24
        bayer_in = _make_bayer14_quadrants(w, h)

        # Guest DDR layout
        addr_raw = 0x40010000
        addr_sro_out = 0x40020000
        addr_rgb_r = 0x40040000
        addr_rgb_g = 0x40050000
        addr_rgb_b = 0x40060000
        addr_ltm_r = 0x40070000
        addr_ltm_g = 0x40080000
        addr_ltm_b = 0x40090000
        addr_y = 0x400A0000
        addr_uv = 0x400B0000

        m.write(addr_raw, bytes(bayer_in))

        # 1. Program SRO (9/9 full-res passthrough) purely via MMIO
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_VDINTENB, 1)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_VRB_HRB_MODE, 0)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_IN_ADDR, addr_raw)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_OUT_ADDR, addr_sro_out)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_IN_SIZE, (h << 16) | w)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_TRG, 3)

        self.assertEqual(_mmio_r32(m, SRO_PIPE0_BASE + SroBlock.REG_TRG), 2)
        self.assertEqual(_mmio_r32(m, SRO_PIPE0_BASE + SroBlock.REG_OUT_SIZE), (h << 16) | w)
        self.assertEqual(_mmio_r32(m, SRO_PIPE0_BASE + SroBlock.REG_VDINTFLG), 1)
        self.assertIn(SRO_PIPE0_IRQ, gic.level)
        # W1C clear
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_VDINTFLG, 1)
        self.assertNotIn(SRO_PIPE0_IRQ, gic.level)
        self.assertEqual(m.read(addr_sro_out, len(bayer_in)), bytes(bayer_in))

        # 2. Program B2R (demosaic Bayer14 -> planar R/G/B) purely via MMIO
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_B2R_INT_EN, 1)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBR_A, addr_sro_out)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBR_SIZE, (h << 16) | w)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBW_A0, addr_rgb_r)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBW_A1, addr_rgb_g)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBW_A2, addr_rgb_b)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBW_TRG, 3)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBR_TRG, 3)

        self.assertEqual(_mmio_r32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBR_TRG), 2)
        self.assertIn(B2R_PIPE0_IRQ, gic.level)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_B2R_INT_FLG, 1)
        _mmio_w32(m, B2R_PIPE0_BASE + B2rBlock.REG_YBR_INT_FLG, 1)
        self.assertNotIn(B2R_PIPE0_IRQ, gic.level)

        # 3. Program LTM (local tone mapping, moderate shadow lift) purely via MMIO
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_INT_EN, 1)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_IN_SIZE, (h << 16) | w)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LSDRADR_R, addr_rgb_r)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LSDRADR_G, addr_rgb_g)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LSDRADR_B, addr_rgb_b)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LSDWADR_R, addr_ltm_r)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LSDWADR_G, addr_ltm_g)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LSDWADR_B, addr_ltm_b)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LBLENDO, 1)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_LBLEND, 64)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_TRG, 3)

        self.assertIn(LTM_PIPE0_IRQ, gic.level)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_INT_FLG, 1)
        self.assertNotIn(LTM_PIPE0_IRQ, gic.level)

        # 4. Program R2Y (planar RGB -> NV12 Y+UV) purely via MMIO
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_F_INT_EN, 1)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYR_SIZE, (h << 16) | w)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYR_A0, addr_ltm_r)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYR_A1, addr_ltm_g)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYR_A2, addr_ltm_b)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYW_Y_ADDR, addr_y)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYW_UV_ADDR, addr_uv)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYW_TRG, 3)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYR_TRG, 3)

        self.assertIn(R2Y_PIPE0_IRQ, gic.level)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_F_INT_FLG, 1)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYINTF, 1)
        self.assertNotIn(R2Y_PIPE0_IRQ, gic.level)

        # 5. Decode NV12 from guest DDR and verify all 4 color quadrants!
        y_plane = m.read(addr_y, w * h)
        uv_plane = m.read(addr_uv, w * (h // 2))
        rgba = nv12_to_rgba(y_plane, uv_plane, w, h)

        def px(x: int, y: int) -> tuple[int, int, int]:
            o = (y * w + x) * 4
            return rgba[o], rgba[o + 1], rgba[o + 2]

        tl = px(w // 4, h // 4)             # Red
        tr = px(3 * w // 4, h // 4)         # Green
        bl = px(w // 4, 3 * h // 4)         # Blue
        br = px(3 * w // 4, 3 * h // 4)     # White

        self.assertGreater(tl[0], 190)
        self.assertLess(tl[1], 70)
        self.assertLess(tl[2], 70)

        self.assertGreater(tr[1], 190)
        self.assertLess(tr[0], 70)
        self.assertLess(tr[2], 70)

        self.assertGreater(bl[2], 190)
        self.assertLess(bl[0], 70)
        self.assertLess(bl[1], 70)

        self.assertGreater(br[0], 190)
        self.assertGreater(br[1], 190)
        self.assertGreater(br[2], 190)

        # Verify telemetry snapshot is clean and JSON-serializable
        snap = isp.snapshot()
        encoded = json.dumps(snap)
        self.assertIn("sro0", encoded)
        self.assertEqual(snap["sro"]["frames_processed"], 1)
        self.assertEqual(snap["b2r"]["frames_processed"], 1)
        self.assertEqual(snap["ltm"]["frames_processed"], 1)
        self.assertEqual(snap["r2y"]["frames_processed"], 1)

    def test_sro_triple_resolution_vrb_hrb_and_crop(self):
        m, _, _, isp = _make_test_machine()
        w, h = 36, 36
        bayer_in = _make_bayer14_quadrants(w, h)
        addr_in = 0x40010000
        addr_out = 0x40020000
        m.write(addr_in, bytes(bayer_in))

        # 7/9 (36MP M-DNG ratio): 36 * 7 // 9 = 28x28
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_IN_ADDR, addr_in)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_OUT_ADDR, addr_out)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_IN_SIZE, (h << 16) | w)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_VRB_HRB_MODE, 1)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_TRG, 3)
        self.assertEqual(isp.sro.last_out_size, (28, 28))

        # Verify CFA phase preserved in TL red quadrant (R high, G/B low)
        out_79 = m.read(addr_out, 28 * 28 * 2)
        r00 = struct.unpack_from("<H", out_79, 0)[0]
        gr01 = struct.unpack_from("<H", out_79, 2)[0]
        self.assertGreater(r00, 12000)
        self.assertLess(gr01, 3000)

        # 5/9 (18MP S-DNG ratio): 36 * 5 // 9 = 20x20
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_VRB_HRB_MODE, 2)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_TRG, 3)
        self.assertEqual(isp.sro.last_out_size, (20, 20))

        # Crop 18x18 from bottom-right white quadrant at (18, 18) with 9/9
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_VRB_HRB_MODE, 0)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_CROP_XY, (18 << 16) | 18)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_CROP_WH, (18 << 16) | 18)
        _mmio_w32(m, SRO_PIPE0_BASE + SroBlock.REG_TRG, 3)
        self.assertEqual(isp.sro.last_out_size, (18, 18))
        out_crop = m.read(addr_out, 18 * 18 * 2)
        vals = struct.unpack("<4H", out_crop[:8])
        self.assertTrue(all(v > 12000 for v in vals))

    def test_r2y_monochrome_and_interleaved_and_pipe1(self):
        m, gic, _, isp = _make_test_machine()
        w, h = 16, 16
        # Interleaved RGBA red image at Pipe 1 R2Y with chroma_gain = 0 (monochrome)
        addr_rgba = 0x40030000
        addr_y = 0x40040000
        addr_uv = 0x40050000
        m.write(addr_rgba, bytes([220, 40, 20, 255]) * (w * h))

        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_F_INT_EN, 1)
        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_YYR_SIZE, (h << 16) | w)
        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_YYR_A0, addr_rgba)
        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_YYW_CTL, 1)   # interleaved RGBA
        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_CHROMA_GAIN, 0)
        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_YYW_Y_ADDR, addr_y)
        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_YYW_UV_ADDR, addr_uv)
        _mmio_w32(m, R2Y_PIPE1_BASE + R2yBlock.REG_YYR_TRG, 3)

        self.assertIn(R2Y_PIPE1_IRQ, gic.level)
        uv = m.read(addr_uv, w * (h // 2))
        self.assertTrue(all(b == 128 for b in uv))
        self.assertEqual(isp.r2y1.frames_processed, 1)

        # Verify Pipe 1 bases exist for SRO/B2R/LTM too
        for base_addr in (SRO_PIPE1_BASE, B2R_PIPE1_BASE, LTM_PIPE1_BASE, R2Y_PIPE1_BASE):
            dev, _ = m.bus.lookup(base_addr)
            self.assertIsNotNone(dev)

    def test_subword_access_soft_reset_and_unmapped_dma_safety(self):
        m, gic, _, isp = _make_test_machine()
        # Upper-byte write to SRO TRG must NOT execute DMA
        dev, _ = m.bus.lookup(SRO_PIPE0_BASE + SroBlock.REG_TRG)
        dev.write(SroBlock.REG_TRG + 1, 1, 0x03)
        self.assertEqual(isp.sro.frames_processed, 0)
        self.assertEqual(isp.sro.dma_errors, 0)

        # Unmapped DDR addresses must increment dma_errors cleanly without crashing
        for base_addr, trg_off, size_off, in_off, blk in (
            (SRO_PIPE0_BASE, SroBlock.REG_TRG, SroBlock.REG_IN_SIZE, SroBlock.REG_IN_ADDR, isp.sro),
            (B2R_PIPE0_BASE, B2rBlock.REG_YBR_TRG, B2rBlock.REG_YBR_SIZE, B2rBlock.REG_YBR_A, isp.b2r),
            (LTM_PIPE0_BASE, LtmBlock.REG_TRG, LtmBlock.REG_IN_SIZE, LtmBlock.REG_LSDRADR_R, isp.ltm),
            (R2Y_PIPE0_BASE, R2yBlock.REG_YYR_TRG, R2yBlock.REG_YYR_SIZE, R2yBlock.REG_YYR_A0, isp.r2y),
        ):
            _mmio_w32(m, base_addr + size_off, (8 << 16) | 8)
            _mmio_w32(m, base_addr + in_off, 0x70000000)   # unmapped!
            _mmio_w32(m, base_addr + trg_off, 3)
            self.assertEqual(blk.frames_processed, 0)
            self.assertGreaterEqual(blk.dma_errors, 1)

        # Odd dimensions rejected cleanly by R2Y (NV12 requires even dims)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYR_SIZE, (7 << 16) | 7)
        _mmio_w32(m, R2Y_PIPE0_BASE + R2yBlock.REG_YYR_TRG, 3)
        self.assertGreaterEqual(isp.r2y.dma_errors, 2)

        # Software reset clears flags and de-asserts IRQ
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_INT_EN, 1)
        isp.ltm.int_flg = 1
        isp.ltm._update_irq()
        self.assertIn(LTM_PIPE0_IRQ, gic.level)
        _mmio_w32(m, LTM_PIPE0_BASE + LtmBlock.REG_SR, 1)
        self.assertNotIn(LTM_PIPE0_IRQ, gic.level)
        self.assertEqual(_mmio_r32(m, LTM_PIPE0_BASE + LtmBlock.REG_INT_FLG), 0)

    def test_two_pipes_can_write_the_halves_of_one_frame(self):
        m, _, _, _ = _make_test_machine()
        w, h, base = 16, 8, 0x40000000
        m.write(base + 0x1000, bytes([200]) * (w * h * 4))
        m.write(base + 0x3000, bytes([100]) * (w * h * 4))
        m.write(base + 0x10000, b"\xaa" * (2 * w * h + 16))
        for pipe, src, left in ((R2Y_PIPE0_BASE, 0x1000, 0), (R2Y_PIPE1_BASE, 0x3000, w)):
            for reg, value in ((R2yBlock.REG_YYW_CTL, 1), (R2yBlock.REG_YYR_SIZE, h << 16 | w), (0x40D0, base + src),
                               (R2yBlock.REG_YYW_Y_ADDR, base + 0x10000 + left), (0x4204, 2 * w),
                               (R2yBlock.REG_YYW_UV_ADDR, base + 0x20000 + left), (0x4214, 2 * w),
                               (R2yBlock.REG_YYR_TRG, 3)):
                _mmio_w32(m, pipe + reg, value)
        luma = bytes(m.read(base + 0x10000, 2 * w * h + 16))
        rows = {luma[y * 2 * w : (y + 1) * 2 * w] for y in range(h)}
        self.assertEqual(rows, {bytes([200]) * w + bytes([100]) * w})
        self.assertEqual(luma[2 * w * h :], b"\xaa" * 16)

    def test_imx455_spi_sensor_telemetry(self):
        m, _, spi, isp = _make_test_machine()
        imx = isp.imx455
        self.assertIsInstance(imx, Imx455SensorDevice)
        self.assertIs(spi.handler, imx)
        self.assertTrue(imx.standby)
        self.assertFalse(imx.streaming)

        # Power on & enter streaming: STANDBY bit0=0, XMSTA bit2=0
        imx.write_reg(Imx455SensorDevice.REG_STANDBY, 0x04)
        imx.write_reg(Imx455SensorDevice.REG_XMSTA, 0x01)
        self.assertFalse(imx.standby)
        self.assertTrue(imx.streaming)
        self.assertEqual(imx.read_reg(Imx455SensorDevice.REG_STANDBY), 0x04)

        # The firmware logs what it writes to 0x12 as SVR and to 0x16 as SHR
        imx.write_reg(0x12, 3)
        imx.write_reg(0x13, 0)
        imx.write_reg(0x16, 295 & 0xFF)
        imx.write_reg(0x17, 295 >> 8)
        # Program APGC_N = 200 -> 6.0 dB
        imx.write_reg(Imx455SensorDevice.REG_APGC_N_LO, 200)
        imx.write_reg(Imx455SensorDevice.REG_APGC_N_HI, 0)

        self.assertEqual((imx.svr, imx.shr), (3, 295))
        self.assertAlmostEqual(imx.gain_db, 6.0, places=2)
        self.assertEqual(imx.writes_count, 8)
        self.assertEqual(imx.reads_count, 1)

        snap = imx.snapshot()
        self.assertEqual(snap["sensor"], "SONY_IMX455")
        self.assertTrue(snap["streaming"])
        self.assertEqual((snap["svr"], snap["shr"]), (3, 295))


class TestIspFirmwareGroundTruth(unittest.TestCase):
    @unittest.skipUnless(M11_FW.is_file(), "LEICA_M11_2.6.4.FW not present")
    def test_sc2000a_bases_irqs_and_machine_wiring(self):
        from m11lab.firmware import Firmware

        fw = Firmware(M11_FW)
        rtos = fw.rtos
        base = 0x41000000
        delta = 0x43000000 - 0x42B19300

        # Verify .data pipe base pointer tables directly in LEICA_M11_2.6.4.FW
        b2r_tbl = struct.unpack_from("<2I", rtos, 0x43200200 - delta - base)
        ltm_tbl = struct.unpack_from("<2I", rtos, 0x432004D4 - delta - base)
        r2y_tbl = struct.unpack_from("<2I", rtos, 0x43200CDC - delta - base)
        self.assertEqual(b2r_tbl, (B2R_PIPE0_BASE, B2R_PIPE1_BASE))
        self.assertEqual(ltm_tbl, (LTM_PIPE0_BASE, LTM_PIPE1_BASE))
        self.assertEqual(r2y_tbl, (R2Y_PIPE0_BASE, R2Y_PIPE1_BASE))

        # Verify GIC vector table at 0x421fda64 (stride 24) has valid handlers at our IRQs
        tbl0 = 0x421FDA64
        for irq in (
            SRO_PIPE0_IRQ, SRO_PIPE1_IRQ,
            B2R_PIPE0_IRQ, B2R_PIPE1_IRQ,
            LTM_PIPE0_IRQ, LTM_PIPE1_IRQ,
            R2Y_PIPE0_IRQ, R2Y_PIPE1_IRQ,
        ):
            handler = struct.unpack_from("<I", rtos, tbl0 + irq * 24 - base)[0]
            self.assertTrue(0x41340000 <= handler <= 0x41360000, f"unexpected handler {handler:#x} for IRQ {irq}")

        # Verify fw.machine() attaches all ISP MMIO blocks + Imx455SensorDevice cleanly
        mach = fw.machine(cores=1)
        self.assertIsInstance(mach.models["isp"], IspTelemetry)
        self.assertIsInstance(mach.models["imx455"], Imx455SensorDevice)
        for key in ("sro", "b2r", "ltm", "r2y", "sro1", "b2r1", "ltm1", "r2y1"):
            self.assertIn(key, mach.models)


if __name__ == "__main__":
    unittest.main()
