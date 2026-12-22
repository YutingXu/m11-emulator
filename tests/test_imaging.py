# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Comprehensive regression tests for DNG colorimetry, r2y.bin, LUT/FilmRecipe, and JPEG decoder."""
from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from m11lab import dng, jpeg, lut, r2y


FIRMWARE_PATH = Path(__file__).resolve().parent.parent / "firmware" / "LEICA_M11_2.6.4.FW"

# IEC 61966-2-1 CIE XYZ (D65) -> Linear sRGB matrix (inverse of _SRGB_TO_XYZ_D65)
_XYZ_TO_SRGB_D65 = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


def _inv3(m: list[list[float]]) -> list[list[float]]:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]


def _matvec3(m, v) -> list[float]:
    return [m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] for r in range(3)]


def _make_synthetic_r2y(sat_words: tuple[int, ...] | None = None, *, shared_alias: bool = False) -> bytes:
    yc = struct.pack("<9h", 77, 150, 29, -43, -85, 128, 128, -107, -21)
    gamma = struct.pack("<256H", *(i * 4 for i in range(256)))
    tone = struct.pack("<1024H", *([4096] * 1024))
    words = sat_words if sat_words is not None else (
        1, 8, 0, 258, 588, 588, 505, 26, 0, -4, -20, 100, 771, 922, 0, 0, 0, 0, 0, 0, 0, 0
    )
    sat = struct.pack("<22h", *words)
    n_rec = 5 if shared_alias else 4
    data_start = 0x50 + 20 + 20 + 24 + 32 + (20 if shared_alias else 0)
    off_yc = data_start
    off_gamma = off_yc + len(yc)
    off_tone = off_gamma + len(gamma)
    off_sat = off_tone + len(tone)
    total = off_sat + len(sat)
    hdr = bytearray(0x50)
    hdr[0:4] = b"R2YS"
    struct.pack_into("<I", hdr, 4, total)
    hdr[8:24] = b"img/data/r2y.bin"
    struct.pack_into("<4I", hdr, 0x40, 0, 1, 8, n_rec)
    idx = (
        struct.pack("<5I", 2, 20, len(yc), off_yc, 24)
        + struct.pack("<5I", 2, 20, len(gamma), off_gamma, 20)
        + struct.pack("<5Ii", 1026, 24, len(tone), off_tone, 6, 0)
        + struct.pack("<5I3i", 518, 32, len(sat), off_sat, 42, 0, 200000, 0)
    )
    if shared_alias:
        idx += struct.pack("<5I", 15, 20, len(yc), off_yc, 8192)
    return bytes(hdr) + idx + yc + gamma + tone + sat


class _BitWriter:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.cur = 0
        self.bits = 0

    def write_bits(self, val: int, length: int) -> None:
        for shift in range(length - 1, -1, -1):
            self.cur = (self.cur << 1) | ((val >> shift) & 1)
            self.bits += 1
            if self.bits == 8:
                self.buf.append(self.cur)
                if self.cur == 0xFF:
                    self.buf.append(0x00)
                self.cur = 0
                self.bits = 0

    def flush_pad1(self) -> bytes:
        if self.bits:
            pad = 8 - self.bits
            self.write_bits((1 << pad) - 1, pad)
        return bytes(self.buf)


def _encode_dc_diff(bw: _BitWriter, diff: int) -> None:
    if diff == 0:
        bw.write_bits(0, 1)  # cat 0 -> code 0
        return
    mag = abs(diff)
    cat = mag.bit_length()
    # Canonical code for cat in 1..7: (cat ones? No: 10, 110, 1110, ...)
    code = ((1 << cat) - 1) << 1
    bw.write_bits(code, cat + 1)
    bits = diff if diff > 0 else (diff + (1 << cat) - 1)
    bw.write_bits(bits, cat)


def _build_test_jpeg(
    width: int,
    height: int,
    comp_specs: list[tuple[int, int, int, list[int]]],
    *,
    interleaved: bool = True,
    restart_interval: int = 0,
    omit_eoi: bool = False,
    truncate_scan_bytes: int = 0,
) -> bytes:
    """Build a valid baseline SOF0 JPEG encoding per-block DC constants for test verification.

    ``comp_specs`` is a list of ``(cid, h_samp, v_samp, block_target_vals)`` where
    ``block_target_vals`` provides the constant 8-bit sample value (1..255) per 8x8 block
    in raster order for that component.
    """
    out = bytearray(b"\xFF\xD8")
    # DQT 0: qt[0]=8 (exact 1:1 DC pixel value = dc + 128), rest=1
    out += b"\xFF\xDB" + struct.pack(">HB", 67, 0) + bytes([8] + [1] * 63)
    # SOF0
    sof_body = struct.pack(">BHHB", 8, height, width, len(comp_specs))
    for cid, hs, vs, _ in comp_specs:
        sof_body += struct.pack(">BBB", cid, (hs << 4) | vs, 0)
    out += b"\xFF\xC0" + struct.pack(">H", 2 + len(sof_body)) + sof_body
    # DHT DC 0: 1 symbol each of length 1..9 -> categories 0..8 (covers full +/-255 diffs)
    out += b"\xFF\xC4" + struct.pack(">HB", 28, 0x00) + bytes([1] * 9 + [0] * 7) + bytes(range(9))
    # DHT AC 0: 1 symbol of length 1 -> 0x00 (EOB)
    out += b"\xFF\xC4" + struct.pack(">HB", 20, 0x10) + bytes([1] + [0] * 15) + bytes([0])
    if restart_interval:
        out += b"\xFF\xDD" + struct.pack(">HH", 4, restart_interval)

    max_h = max(c[1] for c in comp_specs)
    max_v = max(c[2] for c in comp_specs)

    if interleaved:
        sos = struct.pack(">B", len(comp_specs))
        for cid, _, _, _ in comp_specs:
            sos += struct.pack(">BB", cid, 0x00)
        sos += struct.pack(">BBB", 0, 63, 0)
        out += b"\xFF\xDA" + struct.pack(">H", 2 + len(sos)) + sos

        mcu_w = max_h * 8
        mcu_h = max_v * 8
        mcus_x = (width + mcu_w - 1) // mcu_w
        mcus_y = (height + mcu_h - 1) // mcu_h
        bw = _BitWriter()
        prev_dc = [0] * len(comp_specs)
        mcu_cnt = 0
        rst_idx = 0
        scan_bytes = bytearray()
        for my in range(mcus_y):
            for mx in range(mcus_x):
                if restart_interval and mcu_cnt and (mcu_cnt % restart_interval == 0):
                    scan_bytes.extend(bw.flush_pad1())
                    scan_bytes.extend((0xFF, 0xD0 + (rst_idx & 7)))
                    rst_idx += 1
                    bw = _BitWriter()
                    prev_dc = [0] * len(comp_specs)
                mcu_cnt += 1
                for idx, (_, hs, vs, vals) in enumerate(comp_specs):
                    blocks_row = mcus_x * hs
                    for vy in range(vs):
                        for hx in range(hs):
                            b_idx = (my * vs + vy) * blocks_row + (mx * hs + hx)
                            target = vals[b_idx] if b_idx < len(vals) else vals[-1]
                            dc = target - 128
                            _encode_dc_diff(bw, dc - prev_dc[idx])
                            prev_dc[idx] = dc
                            bw.write_bits(0, 1)  # AC EOB
        scan_bytes.extend(bw.flush_pad1())
        if truncate_scan_bytes:
            scan_bytes = scan_bytes[:-truncate_scan_bytes] if truncate_scan_bytes < len(scan_bytes) else bytearray()
        out += scan_bytes
    else:
        for comp_idx, (cid, hs, vs, vals) in enumerate(comp_specs):
            sos = struct.pack(">BBBBBB", 1, cid, 0x00, 0, 63, 0)
            out += b"\xFF\xDA" + struct.pack(">H", 2 + len(sos)) + sos
            comp_w = (width * hs + max_h - 1) // max_h
            comp_h = (height * vs + max_v - 1) // max_v
            bx_cnt = (comp_w + 7) // 8
            by_cnt = (comp_h + 7) // 8
            bw = _BitWriter()
            prev_dc = 0
            mcu_cnt = 0
            rst_idx = 0
            scan_bytes = bytearray()
            for by in range(by_cnt):
                for bx in range(bx_cnt):
                    if restart_interval and mcu_cnt and (mcu_cnt % restart_interval == 0):
                        scan_bytes.extend(bw.flush_pad1())
                        scan_bytes.extend((0xFF, 0xD0 + (rst_idx & 7)))
                        rst_idx += 1
                        bw = _BitWriter()
                        prev_dc = 0
                    mcu_cnt += 1
                    b_idx = by * bx_cnt + bx
                    target = vals[b_idx] if b_idx < len(vals) else vals[-1]
                    dc = target - 128
                    _encode_dc_diff(bw, dc - prev_dc)
                    prev_dc = dc
                    bw.write_bits(0, 1)  # AC EOB
            scan_bytes.extend(bw.flush_pad1())
            if truncate_scan_bytes and comp_idx == len(comp_specs) - 1:
                scan_bytes = (
                    scan_bytes[:-truncate_scan_bytes]
                    if truncate_scan_bytes < len(scan_bytes)
                    else bytearray()
                )
            out += scan_bytes

    if not omit_eoi:
        out += b"\xFF\xD9"
    return bytes(out)


class DngTests(unittest.TestCase):
    def test_m11_as_shot_neutral_and_colorimetric_roundtrip(self):
        # Verify exact D65 AsShotNeutral derived from M11_COLOR_MATRIX_D65 @ D65_XYZ
        self.assertEqual(dng.M11_AS_SHOT_NEUTRAL_D65, ((3503, 10000), (10000, 10000), (7849, 10000)))

        # Neutral grey (128, 128, 128) + white (255, 255, 255) + saturated patches
        # 4x2 RGGB Bayer: (0,0)=grey, (1,0)=grey, (0,1)=grey, (1,1)=grey,
        # (2,0)=white, (3,0)=white, (2,1)=white, (3,1)=white
        rgba = bytearray(4 * 2 * 4)
        for y in range(2):
            for x in range(4):
                o = (y * 4 + x) * 4
                px = (128, 128, 128, 255) if x < 2 else (255, 255, 255, 255)
                rgba[o : o + 4] = bytes(px)

        bayer = dng.rgba_to_bayer14_rggb(rgba, 4, 2)
        raw_dng = dng.encode_dng(bayer, 4, 2)
        tags = dng.read_dng_tags(raw_dng)

        self.assertEqual(tags[dng.TAG_AS_SHOT_NEUTRAL], dng.M11_AS_SHOT_NEUTRAL_D65)
        self.assertEqual(
            tags[dng.TAG_COLOR_MATRIX_1],
            tuple((v, 10000) for v in dng.M11_COLOR_MATRIX_D65),
        )

        # Invert ColorMatrix1 -> XYZ(D65) -> linear sRGB on grey (128,128,128) and white (255,255,255)
        off = tags[dng.TAG_STRIP_OFFSETS]
        px = struct.unpack_from("<8H", raw_dng, off)
        span = dng.WHITE_LEVEL - dng.BLACK_LEVEL
        # Grey 2x2 tile: R=px[0], G=px[1], B=px[5]
        cam_grey = [
            (px[0] - dng.BLACK_LEVEL) / span,
            (px[1] - dng.BLACK_LEVEL) / span,
            (px[5] - dng.BLACK_LEVEL) / span,
        ]
        # White 2x2 tile: R=px[2], G=px[3], B=px[7] -> white G must reach WHITE_LEVEL without clipping!
        self.assertEqual(px[3], dng.WHITE_LEVEL)
        self.assertLess(px[2], dng.WHITE_LEVEL)
        self.assertLess(px[7], dng.WHITE_LEVEL)
        cam_white = [
            (px[2] - dng.BLACK_LEVEL) / span,
            (px[3] - dng.BLACK_LEVEL) / span,
            (px[7] - dng.BLACK_LEVEL) / span,
        ]
        # White camera channels match M11_AS_SHOT_NEUTRAL_D65
        self.assertAlmostEqual(cam_white[0] / cam_white[1], 3503 / 10000, delta=2e-4)
        self.assertAlmostEqual(cam_white[2] / cam_white[1], 7849 / 10000, delta=2e-4)

        # Exact matrix round-trip: XYZ_to_sRGB @ inv(ColorMatrix1) @ (cam_grey * cam_white_G)
        cm = [
            [dng.M11_COLOR_MATRIX_D65[i * 3 + j] / 10000.0 for j in range(3)]
            for i in range(3)
        ]
        m_cam_to_xyz = _inv3(cm)
        cam_white_g = _matvec3(cm, (0.95047, 1.0, 1.08883))[1]
        xyz_grey = _matvec3(m_cam_to_xyz, [c * cam_white_g for c in cam_grey])
        lin_srgb = _matvec3(_XYZ_TO_SRGB_D65, xyz_grey)
        expected_lin = ((128.0 / 255.0 + 0.055) / 1.055) ** 2.4
        for ch in lin_srgb:
            self.assertAlmostEqual(ch, expected_lin, delta=5e-4)
        # Neutrality: R == G == B within 0.0005 linear
        self.assertAlmostEqual(lin_srgb[0], lin_srgb[1], delta=5e-4)
        self.assertAlmostEqual(lin_srgb[1], lin_srgb[2], delta=5e-4)

    def test_srgb_eotf_toe_linearity(self):
        # sRGB value 5 / 255 = 0.0196 <= 0.04045 must use linear toe v/12.92, not v**2.2
        rgba = bytes((5, 5, 5, 255)) * 4
        bayer = dng.rgba_to_bayer14_rggb(rgba, 2, 2)
        px = struct.unpack("<4H", bayer)
        span = dng.WHITE_LEVEL - dng.BLACK_LEVEL
        lin_toe = (5.0 / 255.0) / 12.92
        expected_g = dng.BLACK_LEVEL + int(round(lin_toe * span))
        self.assertLessEqual(abs(px[1] - expected_g), 1)

    def test_encode_dng_validation_and_custom_metadata(self):
        valid_bayer = b"\x00\x02" * 4
        with self.assertRaises(ValueError):
            dng.encode_dng(b"\x00\x02" * 3, 3, 2)
        with self.assertRaises(ValueError):
            dng.encode_dng(b"", 0, 2)
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, black_level=1000, white_level=1000)
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, black_level=-1, white_level=16383)
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, white_level=70000)

        custom_asn = ((5000, 10000), (10000, 10000), (8000, 10000))
        custom_cm = (10000, 0, 0, 0, 10000, 0, 0, 0, 10000)
        raw = dng.encode_dng(valid_bayer, 2, 2, color_matrix=custom_cm, as_shot_neutral=custom_asn)
        tags = dng.read_dng_tags(raw)
        self.assertEqual(tags[dng.TAG_AS_SHOT_NEUTRAL], custom_asn)
        self.assertEqual(tags[dng.TAG_COLOR_MATRIX_1], tuple((v, 10000) for v in custom_cm))

        # L12: zero numerator in AsShotNeutral and int32/uint32 out-of-range tags must raise ValueError
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, as_shot_neutral=((0, 10000), (10000, 10000), (10000, 10000)))
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, as_shot_neutral=((1 << 32, 1), (1, 1), (1, 1)))
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, as_shot_neutral=((1, 1 << 32), (1, 1), (1, 1)))
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, color_matrix=(1 << 31, 0, 0, 0, 10000, 0, 0, 0, 10000))
        with self.assertRaises(ValueError):
            dng.encode_dng(valid_bayer, 2, 2, color_matrix=(-(1 << 31) - 1, 0, 0, 0, 10000, 0, 0, 0, 10000))

    def test_read_dng_tags_bounds_and_tiff_types(self):
        # Build a synthetic IFD0 exercising UNDEFINED, SSHORT, SLONG, FLOAT, DOUBLE
        extra = bytearray()
        extra_off = 8 + 2 + 12 * 5 + 4
        undef_payload = b"\x30\x32\x33\x30\x00\x01"
        dbl_payload = struct.pack("<2d", 1.25, -3.5)
        extra.extend(undef_payload)
        off_undef = extra_off
        off_dbl = extra_off + len(undef_payload)
        extra.extend(dbl_payload)
        entries = [
            (100, dng.TYPE_SSHORT, 2, struct.pack("<2h", -12, 34)),
            (101, dng.TYPE_SLONG, 1, struct.pack("<i", -123456)),
            (102, dng.TYPE_FLOAT, 1, struct.pack("<f", 2.5)),
            (103, dng.TYPE_UNDEFINED, len(undef_payload), struct.pack("<I", off_undef)),
            (104, dng.TYPE_DOUBLE, 2, struct.pack("<I", off_dbl)),
        ]
        ifd = bytearray(struct.pack("<H", len(entries)))
        for tag, ftype, count, val4 in entries:
            ifd.extend(struct.pack("<HHI", tag, ftype, count) + val4)
        ifd.extend(struct.pack("<I", 0))
        buf = struct.pack("<2sHI", b"II", 42, 8) + bytes(ifd) + bytes(extra)
        tags = dng.read_dng_tags(buf)
        self.assertEqual(tags[100], (-12, 34))
        self.assertEqual(tags[101], -123456)
        self.assertAlmostEqual(tags[102], 2.5, places=6)
        self.assertEqual(tags[103], undef_payload)
        self.assertEqual(tags[104], (1.25, -3.5))

        # Truncated out-of-line payload must raise ValueError
        with self.assertRaises(ValueError):
            dng.read_dng_tags(buf[:-4])


class R2yTests(unittest.TestCase):
    def test_signed_saturation_scaling_and_monochrome(self):
        raw = _make_synthetic_r2y()
        f = r2y.R2yFile.parse(raw)
        sats = f.saturation_tables()
        self.assertEqual(sats[0][9], -4)
        self.assertEqual(sats[0][10], -20)

        # Half saturation preserves negative sign on words 9..10 and leaves words 11..13 intact
        f.set_saturation_scale(0, 0.5)
        scaled = r2y.R2yFile.parse(f.to_bytes()).saturation_tables()[0]
        self.assertEqual(scaled[3], 129)
        self.assertEqual(scaled[4], 294)
        self.assertEqual(scaled[9], -2)
        self.assertEqual(scaled[10], -10)
        self.assertEqual(scaled[11:14], [100, 771, 922])

        # Monochrome (scale=0.0) zeroes words 3..10 while preserving calibrated words 11..13
        f.set_saturation_scale(0, 0.0)
        mono = f.saturation_tables()[0]
        self.assertEqual(mono[3:11], [0] * 8)
        self.assertEqual(mono[11:14], [100, 771, 922])

        # High positive scale clamps cleanly within int16 [-32768, 32767]
        f2 = r2y.R2yFile.parse(raw)
        f2.set_saturation_scale(0, 200.0)
        hi = f2.saturation_tables()[0]
        self.assertEqual(hi[4], 32767)
        self.assertEqual(hi[10], -4000)

    def test_r2y_bounds_and_shared_offset_guard(self):
        # Corrupt record pointing inside the index header must be rejected
        bad = bytearray(_make_synthetic_r2y())
        struct.pack_into("<I", bad, 0x50 + 12, 0x50)  # data_off inside index
        with self.assertRaises(ValueError):
            r2y.R2yFile.parse(bytes(bad))

        # Shared offset protection in set_payload
        shared = r2y.R2yFile.parse(_make_synthetic_r2y(shared_alias=True))
        rec_yc = shared.find_records(rec_type=2, param_id=24)[0]
        with self.assertRaises(ValueError):
            shared.set_payload(rec_yc, b"\x00" * rec_yc.data_len)
        shared.set_payload(rec_yc, b"\x01" * rec_yc.data_len, allow_shared=True)
        self.assertEqual(shared.payload(shared.find_records(rec_type=15, param_id=8192)[0]), b"\x01" * rec_yc.data_len)

        # L11: partial interval overlap in set_payload must also be rejected unless allow_shared=True
        overlap_raw = bytearray(_make_synthetic_r2y(shared_alias=True))
        # Record 4 is at 0x50 + 20 + 20 + 24 + 32 = 0xB0; point it at data_off = yc.data_off + 4, data_len = 10
        rec4_off = 0x50 + 20 + 20 + 24 + 32
        struct.pack_into("<2I", overlap_raw, rec4_off + 8, 10, rec_yc.data_off + 4)
        overlap_f = r2y.R2yFile.parse(bytes(overlap_raw))
        overlap_yc = overlap_f.find_records(rec_type=2, param_id=24)[0]
        with self.assertRaises(ValueError):
            overlap_f.set_payload(overlap_yc, b"\x02" * overlap_yc.data_len)
        overlap_f.set_payload(overlap_yc, b"\x02" * overlap_yc.data_len, allow_shared=True)
        self.assertEqual(overlap_f.payload(overlap_f.records[4]), b"\x02" * 10)

        # L11: corrupt data_len on yc_matrix (18), gamma_lut (512), set_saturation_scale (44) -> ValueError
        bad_yc = bytearray(_make_synthetic_r2y())
        struct.pack_into("<I", bad_yc, 0x50 + 8, 16)
        with self.assertRaises(ValueError):
            r2y.R2yFile.parse(bytes(bad_yc)).yc_matrix()

        bad_gamma = bytearray(_make_synthetic_r2y())
        struct.pack_into("<I", bad_gamma, 0x50 + 20 + 8, 510)
        with self.assertRaises(ValueError):
            r2y.R2yFile.parse(bytes(bad_gamma)).gamma_lut()

        bad_sat = bytearray(_make_synthetic_r2y())
        struct.pack_into("<I", bad_sat, 0x50 + 20 + 20 + 24 + 8, 42)
        with self.assertRaises(ValueError):
            r2y.R2yFile.parse(bytes(bad_sat)).set_saturation_scale(0, 0.5)

    @unittest.skipUnless(FIRMWARE_PATH.is_file(), "Leica M11 firmware image not present")
    def test_real_firmware_r2y_and_cc_matrix(self):
        from m11lab.firmware import Firmware

        fw = Firmware(FIRMWARE_PATH)
        r2y_raw = fw.image.read(next(e for e in fw.image.entries if e.name == "img/data/r2y.bin"))
        cc_raw = fw.image.read(next(e for e in fw.image.entries if e.name == "img/data/R2Y_CC0_CM.bin"))

        parsed_r2y = r2y.R2yFile.parse(r2y_raw)
        sats = parsed_r2y.saturation_tables()
        self.assertEqual(sats[0][9], -4)
        self.assertEqual(sats[0][10], -20)
        self.assertEqual(sats[10][3:11], [0] * 8)
        self.assertEqual(sats[10][11:14], [99, 512, 922])

        # Apply the Pushed Mono recipe -> stock tone table is smoothly modulated, words 11..13 preserved
        stock_tone = parsed_r2y.tone_tables()[0]
        mono = lut.BUILTIN_RECIPES[3]
        mono.apply_to_r2y(parsed_r2y)
        new_tone = parsed_r2y.tone_tables()[0]
        self.assertLess(abs(new_tone[1] - new_tone[0]), 200)
        self.assertNotEqual(new_tone, stock_tone)
        self.assertEqual(parsed_r2y.saturation_tables()[0][3:11], [0] * 8)
        self.assertEqual(parsed_r2y.saturation_tables()[0][11:14], [100, 771, 922])

        # Real R2Y_CC0_CM.bin: block 2 has shift=0 and must remain untouched
        orig_blocks = lut.parse_r2y_cc_matrix(cc_raw)
        self.assertEqual(orig_blocks[2].shift, 0)
        self.assertEqual(lut.build_r2y_cc_matrix(orig_blocks), cc_raw)
        patched_cc = lut.apply_lut_to_r2y_cc_matrix(cc_raw, lut.preset_lut("warm_classic", size=17))
        new_blocks = lut.parse_r2y_cc_matrix(patched_cc)
        self.assertEqual(new_blocks[2], orig_blocks[2])
        # Exposure / row sums preserved on shift=12 blocks (no +30% boost)
        for i in range(3):
            self.assertAlmostEqual(sum(new_blocks[1].matrix[i]), sum(orig_blocks[1].matrix[i]), delta=0.02)


class LutAndRecipeTests(unittest.TestCase):
    def test_cube_lut_full_8bit_precision_no_5bit_posterization(self):
        ident = lut.preset_lut("identity", size=17)
        grad = bytes(b for v in range(256) for b in (v, (v * 3 + 1) & 255, (255 - v), 200))
        out = ident.apply_rgba(grad)
        max_err = max(abs(out[i] - grad[i]) for i in range(len(grad)))
        self.assertLessEqual(max_err, 1)

        # Also verify Muted Slide apply_rgba matches apply_rgb within 1 LSB across all 256 steps
        cc = lut.preset_lut("muted_slide", size=17)
        cc_out = cc.apply_rgba(grad)
        for v in range(256):
            o = v * 4
            er, eg, eb = cc.apply_rgb(grad[o] / 255.0, grad[o + 1] / 255.0, grad[o + 2] / 255.0)
            self.assertLessEqual(abs(cc_out[o] - round(er * 255.0)), 1)
            self.assertLessEqual(abs(cc_out[o + 1] - round(eg * 255.0)), 1)
            self.assertLessEqual(abs(cc_out[o + 2] - round(eb * 255.0)), 1)
            self.assertEqual(cc_out[o + 3], 200)

    def test_cube_lut_validation_and_from_text_edge_cases(self):
        with self.assertRaises(ValueError):
            lut.make_3d_lut("TooSmall", lambda r, g, b: (r, g, b), size=1)
        with self.assertRaises(ValueError):
            lut.CubeLut("BadDomain", 2, False, [(0, 0, 0), (1, 1, 1)],
                        domain_min=(1.0, 0.0, 0.0), domain_max=(1.0, 1.0, 1.0))

        # 1D LUT output clamping
        c1d = lut.CubeLut.from_text("TITLE Test1D\nLUT_1D_SIZE 2\n-0.5 -0.2 0.0\n1.5 1.2 1.0\n")
        self.assertEqual(c1d.apply_rgb(0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
        self.assertEqual(c1d.apply_rgb(1.0, 1.0, 1.0), (1.0, 1.0, 1.0))

        # Reject both 1D and 3D sizes in one file
        both = "LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n" + "0 0 0\n" * 8
        with self.assertRaises(ValueError):
            lut.CubeLut.from_text(both)

        # Strip inline # comment on TITLE while preserving quoted #
        t1 = lut.CubeLut.from_text('TITLE MyLut # trailing note\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n')
        self.assertEqual(t1.title, "MyLut")
        t2 = lut.CubeLut.from_text('TITLE "Lut #1" # trailing note\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n')
        self.assertEqual(t2.title, "Lut #1")

        # L9: non-finite domain_min/domain_max and truncated .cube directives raise ValueError
        with self.assertRaises(ValueError):
            lut.CubeLut("InfDomain", 2, False, [(0, 0, 0), (1, 1, 1)],
                        domain_min=(-math.inf, 0.0, 0.0), domain_max=(math.inf, 1.0, 1.0))
        with self.assertRaises(ValueError):
            lut.CubeLut("NanDomain", 2, False, [(0, 0, 0), (1, 1, 1)],
                        domain_min=(math.nan, 0.0, 0.0), domain_max=(1.0, 1.0, 1.0))
        for bad_cube in (
            "LUT_3D_SIZE\n",
            "LUT_1D_SIZE\n",
            "DOMAIN_MIN 0.0 0.0\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
            "DOMAIN_MAX 1.0\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n",
            # Round-3 Low: reject malformed 1- or 2-token data lines
            "LUT_1D_SIZE 2\n0.5\n0 0 0\n1 1 1\n",
            "LUT_1D_SIZE 2\n0.5 0.5\n0 0 0\n1 1 1\n",
        ):
            with self.assertRaises(ValueError):
                lut.CubeLut.from_text(bad_cube)

        # Round-3 Low: CubeLut.__post_init__ validates math.isfinite on table entries
        for bad_val in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                lut.CubeLut("NonFiniteEntry", 2, False, [(0.0, bad_val, 0.0), (1.0, 1.0, 1.0)])

    def test_linear_matrix_row_normalization_and_shift0(self):
        # High-contrast S-curve identity-hue LUT must still give identity 3x3 matrix
        scurve_lut = lut.make_3d_lut(
            "SCurve",
            lambda r, g, b: (lut._s_curve(r, 0.6), lut._s_curve(g, 0.6), lut._s_curve(b, 0.6)),
            size=17,
        )
        mat = lut.linear_matrix_from_lut(scurve_lut)
        for i in range(3):
            self.assertAlmostEqual(sum(mat[i]), 1.0, delta=1e-5)
            for j in range(3):
                self.assertAlmostEqual(mat[i][j], 1.0 if i == j else 0.0, delta=0.02)

        # Block with shift=0 must stay untouched; block with shift=10 uses 1<<10=1024
        b0 = [4096, 0, 0, 0, 4096, 0, 0, 0, 4096, 12, 6500]
        b1 = [1024, 0, 0, 0, 1024, 0, 0, 0, 1024, 10, 5000]
        b2 = [212, -165, -71, -73, 676, 85, -27, 174, 285, 0, 6807]
        raw = struct.pack("<33i", *(b0 + b1 + b2))
        patched = lut.apply_lut_to_r2y_cc_matrix(raw, lut.preset_lut("silver_mono", size=9))
        pblocks = lut.parse_r2y_cc_matrix(patched)
        self.assertEqual(pblocks[2].shift, 0)
        self.assertEqual(pblocks[2].matrix, [[212.0, -165.0, -71.0], [-73.0, 676.0, 85.0], [-27.0, 174.0, 285.0]])
        self.assertAlmostEqual(sum(pblocks[1].matrix[0]), 1.0, delta=1e-3)

    def test_film_recipe_validation_tone_wb_and_r2y_modulation(self):
        # Validation checks
        with self.assertRaises(ValueError):
            lut.FilmRecipe(name="   ")
        with self.assertRaises(ValueError):
            lut.FilmRecipe(name="Bad", grain_size="medium")
        with self.assertRaises(ValueError):
            lut.FilmRecipe(name="Bad", highlight_tone=5.0)
        with self.assertRaises(TypeError):
            lut.FilmRecipe(name="Bad", wb_shift_r=True)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text('["not", "a", "dict"]', encoding="utf-8")
            with self.assertRaises(ValueError):
                lut.FilmRecipe.load(p)
            p.write_text('{"base_sim": "muted_slide"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                lut.FilmRecipe.load(p)

        # C1-continuous, endpoint-preserving, strictly monotonic tone curve across [-2..+4]^2
        for hl in (-2.0, 0.0, 4.0):
            for sh in (-2.0, 0.0, 4.0):
                self.assertEqual(lut._tone_curve(0.0, hl, sh), 0.0)
                self.assertEqual(lut._tone_curve(1.0, hl, sh), 1.0)
                # Verify matching left/right derivative at 0.5 and strict monotonicity
                eps = 1e-5
                slope_l = (lut._tone_curve(0.5, hl, sh) - lut._tone_curve(0.5 - eps, hl, sh)) / eps
                slope_r = (lut._tone_curve(0.5 + eps, hl, sh) - lut._tone_curve(0.5, hl, sh)) / eps
                self.assertAlmostEqual(slope_l, slope_r, places=4)
                prev = -1.0
                for i in range(101):
                    y = lut._tone_curve(i / 100.0, hl, sh)
                    self.assertGreater(y, prev)
                    prev = y

        # Normalized linear WB shift: white (1,1,1) keeps max channel == 1.0 (neither clips nor dims)
        warm = lut.FilmRecipe(name="Warm", base_sim="identity", wb_shift_r=4, wb_shift_b=-5)
        warm_lut = warm.compile_lut(size=9)
        wr, wg, wb = warm_lut.apply_rgb(1.0, 1.0, 1.0)
        self.assertAlmostEqual(max(wr, wg, wb), 1.0, places=5)
        self.assertGreater(wr, wb)

        # apply_to_r2y modulates stock curve without flat 4096 overwrite or idx=1 spike
        stock = [1900 + i * 2 for i in range(1024)]
        parsed = r2y.R2yFile.parse(_make_synthetic_r2y())
        parsed.set_tone_table(0, stock)
        neutral_rcp = lut.FilmRecipe(name="Neutral", base_sim="identity")
        neutral_rcp.apply_to_r2y(parsed)
        self.assertEqual(parsed.tone_tables()[0], stock)

        deep_rcp = lut.FilmRecipe(name="Deep", base_sim="street_print", highlight_tone=-2.0, shadow_tone=2.0)
        deep_rcp.apply_to_r2y(parsed)
        patched = parsed.tone_tables()[0]
        self.assertLess(abs(patched[1] - patched[0]), 100)

        # M6: apply_to_r2y normalizes case/hyphens/spaces for monochrome base_sim variants
        for mono_sim in ("Fine Mono", "fine-mono-r", "Silver-Mono"):
            f_mono = r2y.R2yFile.parse(_make_synthetic_r2y())
            lut.FilmRecipe(name="Mono", base_sim=mono_sim).apply_to_r2y(f_mono)
            sats = f_mono.saturation_tables()[0]
            self.assertEqual(sats[3:11], [0] * 8)
            self.assertEqual(sats[11:14], [100, 771, 922])

    def test_apply_film_effects_contrast_cyan_seed_and_validation(self):
        # Contrast adjustment
        ramp = bytes((64, 64, 64, 255, 192, 192, 192, 255))
        hi_c = lut.apply_film_effects(ramp, 2, 1, contrast=2.0)
        lo_c = lut.apply_film_effects(ramp, 2, 1, contrast=-2.0)
        self.assertLess(hi_c[0], 64)
        self.assertGreater(hi_c[4], 192)
        self.assertGreater(lo_c[0], 64)
        self.assertLess(lo_c[4], 192)

        # Color Chrome FX Blue affects cyan (0, 220, 220) without touching foliage green (20, 220, 40)
        cyan_px = bytes((10, 220, 220, 255))
        green_px = bytes((20, 220, 40, 255))
        cyan_out = lut.apply_film_effects(cyan_px, 1, 1, color_chrome_blue=1.0)
        green_out = lut.apply_film_effects(green_px, 1, 1, color_chrome_blue=1.0)
        self.assertLess(cyan_out[1], 200)
        self.assertEqual(green_out, green_px)

        # seed=0 must not alias seed=0x12345678
        mid = bytes((128, 128, 128, 255)) * 16
        g0 = lut.apply_film_effects(mid, 4, 4, grain=0.8, seed=0)
        g_magic = lut.apply_film_effects(mid, 4, 4, grain=0.8, seed=0x12345678)
        self.assertNotEqual(g0, g_magic)

        # Buffer size validation
        with self.assertRaises(ValueError):
            lut.apply_film_effects(b"\x00\x00\x00\xff", 2, 2, grain=0.5)

        # L8: NaN / inf in apply_film_effects numeric parameters must raise ValueError
        px1 = bytes((128, 128, 128, 255))
        for kw in ("color_chrome", "color_chrome_blue", "grain", "contrast"):
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError):
                    lut.apply_film_effects(px1, 1, 1, **{kw: bad_val})

    def test_chart_validation_small_sizes_and_blend_rounding(self):
        with self.assertRaises(ValueError):
            lut.generate_test_chart_nv12(15, 16)
        with self.assertRaises(ValueError):
            lut.generate_test_chart_nv12(0, 16)
        for w, h in ((2, 2), (16, 16), (18, 14)):
            y, uv = lut.generate_test_chart_nv12(w, h)
            self.assertEqual(len(y), w * h)
            self.assertEqual(len(uv), w * (h // 2))

        # blend_osd_over_rgba rounding: (200*1 + 0*254 + 127) // 255 == 1 (truncation gave 0)
        bg = bytes((0, 0, 0, 255))
        osd = bytes((200, 200, 200, 1))
        comp = lut.blend_osd_over_rgba(bg, osd, 1, 1)
        self.assertEqual(comp, bytes((1, 1, 1, 255)))

        # L10: nv12_to_rgba and blend_osd_over_rgba non-negative dims and buffer bounds
        with self.assertRaises(ValueError):
            lut.nv12_to_rgba(b"", b"", -1, 2)
        with self.assertRaises(ValueError):
            lut.nv12_to_rgba(b"", b"", 2, -1)
        self.assertEqual(lut.nv12_to_rgba(b"", b"", 0, 0), b"")
        with self.assertRaises(ValueError):
            lut.nv12_to_rgba(b"\x00" * 4, b"\x80" * 2, 2, 2, y_stride=1)
        with self.assertRaises(ValueError):
            lut.nv12_to_rgba(b"\x00" * 4, b"\x80" * 2, 2, 2, uv_stride=1)
        with self.assertRaises(ValueError):
            lut.nv12_to_rgba(b"\x00" * 3, b"\x80" * 2, 2, 2)
        with self.assertRaises(ValueError):
            lut.nv12_to_rgba(b"\x00" * 4, b"\x80" * 1, 2, 2)

        with self.assertRaises(ValueError):
            lut.blend_osd_over_rgba(b"", b"", -1, 1)
        with self.assertRaises(ValueError):
            lut.blend_osd_over_rgba(b"", b"", 1, -1)
        self.assertEqual(lut.blend_osd_over_rgba(b"", b"", 0, 0), b"")
        with self.assertRaises(ValueError):
            lut.blend_osd_over_rgba(bg[:3], osd, 1, 1)
        with self.assertRaises(ValueError):
            lut.blend_osd_over_rgba(bg, osd + b"\x00", 1, 1)


class JpegDecoderTests(unittest.TestCase):
    def test_411_horizontal_and_vertical_chroma_replication(self):
        # Horizontal 4:1:1 (Y=4x1, Cb=1x1, Cr=1x1) on 32x8: 4 Y blocks, 1 Cb, 1 Cr
        blob_h = _build_test_jpeg(
            32, 8,
            [(1, 4, 1, [200] * 4), (2, 1, 1, [210]), (3, 1, 1, [50])],
        )
        w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob_h)
        self.assertEqual((w, h), (32, 8))
        self.assertEqual(y, bytes([200] * (32 * 8)))
        self.assertEqual(uv, bytes((210, 50)) * (16 * 4))

        # Vertical 4:1:1 (Y=1x4, Cb=1x1, Cr=1x1) on 8x32: 4 Y blocks, 1 Cb, 1 Cr
        blob_v = _build_test_jpeg(
            8, 32,
            [(1, 1, 4, [180] * 4), (2, 1, 1, [60]), (3, 1, 1, [220])],
        )
        w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob_v)
        self.assertEqual((w, h), (8, 32))
        self.assertEqual(y, bytes([180] * (8 * 32)))
        self.assertEqual(uv, bytes((60, 220)) * (4 * 16))

    def test_422_and_444_subsampling(self):
        blob_422 = _build_test_jpeg(
            16, 8,
            [(1, 2, 1, [150, 150]), (2, 1, 1, [90]), (3, 1, 1, [170])],
        )
        w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob_422)
        self.assertEqual((w, h), (16, 8))
        self.assertEqual(y, bytes([150] * (16 * 8)))
        self.assertEqual(uv, bytes((90, 170)) * (8 * 4))

        blob_444 = _build_test_jpeg(
            8, 8,
            [(1, 1, 1, [110]), (2, 1, 1, [200]), (3, 1, 1, [70])],
        )
        w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob_444)
        self.assertEqual((w, h), (8, 8))
        self.assertEqual(y, bytes([110] * 64))
        self.assertEqual(uv, bytes((200, 70)) * (4 * 4))

    def test_multiscan_non_interleaved_and_restart_intervals(self):
        # 24x16 non-interleaved 4:2:0: Y has 3x2=6 blocks (distinct values), Cb has 2x1=2, Cr has 2x1=2
        y_vals = [50, 100, 150, 70, 120, 170]
        blob = _build_test_jpeg(
            24, 16,
            [(1, 2, 2, y_vals), (2, 1, 1, [190, 80]), (3, 1, 1, [60, 210])],
            interleaved=False,
            restart_interval=2,
        )
        w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob)
        self.assertEqual((w, h), (24, 16))
        self.assertEqual(y[0], 50)
        self.assertEqual(y[8], 100)
        self.assertEqual(y[16], 150)
        self.assertEqual(y[8 * 24 + 16], 170)
        # First 16 cols of chroma have (190, 60); last 8 cols have (80, 210)
        self.assertEqual(uv[0:2], bytes((190, 60)))
        self.assertEqual(uv[16:18], bytes((80, 210)))

    def test_truncated_and_corrupt_jpegs_raise_value_error(self):
        # Truncated entropy bitstream must raise ValueError instead of silent grey blocks
        trunc = _build_test_jpeg(
            16, 16,
            [(1, 2, 2, [200] * 4), (2, 1, 1, [200]), (3, 1, 1, [50])],
            omit_eoi=True,
            truncate_scan_bytes=2,
        )
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(trunc)

        # Missing DQT / DHT / unknown CID -> ValueError (never KeyError)
        valid = _build_test_jpeg(8, 8, [(1, 1, 1, [128])])
        no_dqt = valid.replace(b"\xFF\xDB", b"\xFF\xFE")  # turn DQT into COM
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(no_dqt)

        # Invalid segment length < 2
        bad_len = b"\xFF\xD8\xFF\xE0\x00\x01\xFF\xD9"
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(bad_len)

        # Sampling factor 0 or >4
        bad_samp = bytearray(valid)
        sof = bad_samp.find(b"\xFF\xC0")
        bad_samp[sof + 11] = 0x51  # h=5, v=1 -> invalid
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(bytes(bad_samp))

    def test_odd_9x9_across_subsampling_modes(self):
        # M4/odd dims: 9x9 across 4:2:0, 4:2:2, 4:4:4, horizontal 4:1:1, vertical 4:1:1
        cases = [
            ("4:2:0", [(1, 2, 2, [190] * 4), (2, 1, 1, [205]), (3, 1, 1, [55])], True),
            ("4:2:2", [(1, 2, 1, [145] * 4), (2, 1, 1, [95, 95]), (3, 1, 1, [165, 165])], True),
            ("4:4:4", [(1, 1, 1, [115] * 4), (2, 1, 1, [195] * 4), (3, 1, 1, [75] * 4)], True),
            ("4:1:1_h", [(1, 4, 1, [200] * 8), (2, 1, 1, [215]), (3, 1, 1, [45])], True),
            ("4:1:1_v", [(1, 1, 4, [175] * 8), (2, 1, 1, [65]), (3, 1, 1, [225])], False),
        ]
        for label, specs, interleaved in cases:
            with self.subTest(mode=label):
                blob = _build_test_jpeg(9, 9, specs, interleaved=interleaved)
                w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob)
                self.assertEqual((w, h), (9, 9))
                self.assertEqual(y, bytes([specs[0][3][0]] * 81))
                self.assertEqual(uv, bytes((specs[1][3][0], specs[2][3][0])) * (5 * 5))
                rgba = lut.nv12_to_rgba(y, uv, 9, 9)
                self.assertEqual(len(rgba), 9 * 9 * 4)

    def test_non_divisible_3_to_2_sampling(self):
        # M4: non-divisible 3:2 sampling (max_h=3, hs=2) for both chroma and luma
        # Case A: Y=(3x3), Cb=(2x2), Cr=(2x2) on 17x13 (non-multiple of MCU and non-divisible)
        cb_vals = [40, 120, 200, 80]
        cr_vals = [210, 140, 60, 180]
        for interleaved in (True, False):
            blob = _build_test_jpeg(
                17, 13,
                [(1, 3, 3, [155] * 9), (2, 2, 2, cb_vals), (3, 2, 2, cr_vals)],
                interleaved=interleaved,
            )
            w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob)
            self.assertEqual((w, h), (17, 13))
            self.assertEqual(y, bytes([155] * (17 * 13)))
            # Block bx=0 covers x_img [0, 12) (cx 0..5); bx=1 covers [12, 17) (cx 6..8)
            # Block by=0 covers y_img [0, 12) (cy 0..5); by=1 covers [12, 13) (cy 6)
            self.assertEqual(uv[0:2], bytes((40, 210)))
            self.assertEqual(uv[6 * 2 : 6 * 2 + 2], bytes((120, 140)))
            uv_w = 18
            self.assertEqual(uv[6 * uv_w : 6 * uv_w + 2], bytes((200, 60)))
            self.assertEqual(uv[6 * uv_w + 6 * 2 : 6 * uv_w + 6 * 2 + 2], bytes((80, 180)))

        # Case B: Y=(2x2), Cb=(3x3), Cr=(3x3) -> luma itself has non-divisible 3:2 span (max_h=3, hs=2)
        # On 18x8: Y has bx=0 ([0,12)) with val 60, bx=1 ([12,18)) with val 180
        for interleaved in (True, False):
            blob_y32 = _build_test_jpeg(
                18, 8,
                [(1, 2, 2, [60, 180, 60, 180]), (2, 3, 3, [128] * 9), (3, 3, 3, [128] * 9)],
                interleaved=interleaved,
            )
            w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob_y32)
            self.assertEqual((w, h), (18, 8))
            self.assertEqual(y[0:12], bytes([60] * 12))
            self.assertEqual(y[12:18], bytes([180] * 6))
            self.assertEqual(uv, bytes((128, 128)) * (9 * 4))

    def test_multiscan_truncation_restart_guard_dht_and_trailing_ff(self):
        # H4.1: truncated multi-scan JPEG (both truncated last scan and missing trailing scan)
        trunc_non_int = _build_test_jpeg(
            16, 16,
            [(1, 2, 2, [200] * 4), (2, 1, 1, [200]), (3, 1, 1, [50])],
            interleaved=False,
            omit_eoi=True,
            truncate_scan_bytes=2,
        )
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(trunc_non_int)

        full_non_int = _build_test_jpeg(
            16, 16,
            [(1, 2, 2, [200] * 4), (2, 1, 1, [200]), (3, 1, 1, [50])],
            interleaved=False,
        )
        last_sos = full_non_int.rfind(b"\xFF\xDA")
        missing_cr_scan = full_non_int[:last_sos] + b"\xFF\xD9"
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(missing_cr_scan)

        # H4.1: duplicate SOF0 after a scan has already decoded must raise ValueError
        sof_pos = full_non_int.find(b"\xFF\xC0")
        sof_len = 2 + struct.unpack_from(">H", full_non_int, sof_pos + 2)[0]
        sof_seg = full_non_int[sof_pos : sof_pos + sof_len]
        dup_sof = full_non_int[:last_sos] + sof_seg + full_non_int[last_sos:]
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(dup_sof)

        # H4.2: missing RSTn in scan 0 must fail at next SOS instead of crossing into scan 1's RSTn
        rst_blob = _build_test_jpeg(
            16, 8,
            [(1, 1, 1, [100, 200]), (2, 1, 1, [120, 140]), (3, 1, 1, [90, 160])],
            interleaved=False,
            restart_interval=1,
        )
        first_rst = rst_blob.find(b"\xFF\xD0")
        self.assertGreater(first_rst, 0)
        missing_rst = rst_blob[:first_rst] + rst_blob[first_rst + 2 :]
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(missing_rst)

        # H4.2: wrong RSTn index (RST1 where RST0 expected) raises ValueError
        wrong_rst = rst_blob[:first_rst] + b"\xFF\xD1" + rst_blob[first_rst + 2 :]
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(wrong_rst)

        # H4.2: direct _BitReader.align_to_restart stops at next marker segment
        br_cross = jpeg._BitReader(b"\x01\xFF\x00\xFF\xDA\x00\x00\xFF\xD0", 0)
        with self.assertRaisesRegex(ValueError, "before next marker segment"):
            br_cross.align_to_restart(0xD0)

        # M3: over-committed DHT table raises ValueError instead of IndexError (<=8 and >8 bits)
        valid = _build_test_jpeg(8, 8, [(1, 1, 1, [128])])
        bad_dht = (
            b"\xFF\xC4" + struct.pack(">HB", 22, 0x00)
            + bytes([3] + [0] * 15) + bytes([0, 1, 2])
        )
        dht_pos = valid.find(b"\xFF\xC4")
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(valid[:dht_pos] + bad_dht + valid[dht_pos:])
        with self.assertRaises(ValueError):
            jpeg._HuffTable(bytes([0] * 7 + [255, 3] + [0] * 7), bytes(258))

        # L7: trailing lone 0xFF at EOF (without EOI) raises ValueError
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(valid[:-1])
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(valid[:-2] + b"\xFF\xFF")

        # Round-3 Low: reject duplicate component IDs in SOF0 and within a single SOS scan
        two_comp = _build_test_jpeg(8, 8, [(1, 1, 1, [120]), (2, 1, 1, [140])])
        dup_sof0 = bytearray(two_comp)
        sof_idx = dup_sof0.find(b"\xFF\xC0")
        dup_sof0[sof_idx + 13] = 1  # change second SOF0 component cid 2 -> 1 (duplicate)
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(bytes(dup_sof0))

        dup_sos = bytearray(two_comp)
        sos_idx = dup_sos.find(b"\xFF\xDA")
        dup_sos[sos_idx + 7] = 1  # change second SOS component cid 2 -> 1 (duplicate)
        with self.assertRaises(ValueError):
            jpeg.decode_jpeg_to_nv12(bytes(dup_sos))

    @unittest.skipUnless(FIRMWARE_PATH.is_file(), "Leica M11 firmware image not present")
    def test_real_firmware_welcome_video_frame_decodes(self):
        from m11lab.firmware import Firmware

        fw = Firmware(FIRMWARE_PATH)
        wv = fw.image.read(next(e for e in fw.image.entries if e.name == "gui/welcome_video.bin"))
        soi = wv.find(b"\xFF\xD8\xFF")
        self.assertGreaterEqual(soi, 0)
        eoi = wv.find(b"\xFF\xD9", soi + 2)
        self.assertGreater(eoi, soi)
        w, h, y, uv = jpeg.decode_jpeg_to_nv12(wv[soi : eoi + 2])
        self.assertEqual((w, h), (1536, 1024))
        self.assertEqual(len(y), 1536 * 1024)
        self.assertEqual(len(uv), 1536 * 512)


if __name__ == "__main__":
    unittest.main()
