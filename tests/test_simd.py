# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Differential accuracy, safety, concurrency, and benchmark tests for m11lab SIMD kernels."""
from __future__ import annotations

import contextlib
import math
import os
import random
import struct
import threading
import time
import unittest
from pathlib import Path

from m11lab import _simd, dng, focus, jpeg, lut, r2y, sensor
from tests.test_imaging import _build_test_jpeg, _make_synthetic_r2y

FIRMWARE_PATH = Path(__file__).resolve().parent.parent / "firmware" / "LEICA_M11_2.6.4.FW"


@contextlib.contextmanager
def _simd_disabled():
    prev = os.environ.get("M11LAB_DISABLE_SIMD")
    os.environ["M11LAB_DISABLE_SIMD"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("M11LAB_DISABLE_SIMD", None)
        else:
            os.environ["M11LAB_DISABLE_SIMD"] = prev


def _rand_bytes(n: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return rng.randbytes(n) if hasattr(rng, "randbytes") else bytes(rng.getrandbits(8) for _ in range(n))


def _max_abs_diff(a: bytes | bytearray, b: bytes | bytearray) -> int:
    if len(a) != len(b):
        raise AssertionError(f"length mismatch: {len(a)} != {len(b)}")
    return max((abs(x - y) for x, y in zip(a, b)), default=0)


class PhaseDetectionParityTests(unittest.TestCase):
    def test_shift_and_blend_match_python(self) -> None:
        if not _simd.available():
            self.skipTest("needs the native library")
        rnd = random.Random(11)
        for _ in range(400):
            w, h = rnd.choice([1, 2, 3, 17, 40]), rnd.choice([1, 2, 3])
            a, b = bytearray(rnd.randbytes(w * h)), bytearray(rnd.randbytes(w * h))
            mask = bytes(rnd.choice([0, 255, rnd.randrange(256)]) for _ in range(w * h))
            shift = rnd.choice([rnd.uniform(-9, 9), rnd.randint(-40, 40) / 8, rnd.uniform(-60, 60)])
            self.assertIsNotNone(_simd.shift_luma_x_native(a, w, h, shift))
            fast = sensor._shift_luma_x(a, w, h, shift), sensor._composite_masked_luma(a, b, mask)
            with _simd_disabled():
                slow = sensor._shift_luma_x(a, w, h, shift), sensor._composite_masked_luma(a, b, mask)
            self.assertEqual(fast, slow, (w, h, shift))


class SimdDifferentialTests(unittest.TestCase):
    def test_backend_available_and_env_toggle(self):
        if _simd._simd_disabled_by_env():
            self.assertFalse(_simd.available())
            off = _simd.backend_info()
            self.assertFalse(off["available"])
            self.assertEqual(off["arch"], "python")
            self.assertIsNone(off["lib_path"])
            return
        info = _simd.backend_info()
        self.assertTrue(_simd.available(), f"Expected native SIMD library on host, got {info}")
        self.assertTrue(info["available"])
        self.assertIn(info["arch"], ("arm64_neon", "x86_64_avx2", "scalar"))
        self.assertTrue(info["lib_path"] and Path(str(info["lib_path"])).is_file())

        with _simd_disabled():
            self.assertFalse(_simd.available())
            off = _simd.backend_info()
            self.assertFalse(off["available"])
            self.assertEqual(off["arch"], "python")
            self.assertIsNone(off["lib_path"])
        self.assertTrue(_simd.available())

    def test_nv12_to_rgba_bit_exact_and_edge_cases(self):
        cases = [
            (0, 0, 0, 0),
            (1, 1, 1, 2),
            (3, 5, 3, 4),
            (17, 13, 24, 20),   # padded strides + odd dims
            (64, 32, 64, 64),   # exact NEON multiple
            (73, 19, 80, 76),   # NEON + tail + padded stride
        ]
        for idx, (w, h, ys, uvs) in enumerate(cases):
            with self.subTest(w=w, h=h, ys=ys, uvs=uvs):
                y_len = ys * h if h > 0 else 0
                uv_h = (h + 1) // 2
                uv_len = uvs * uv_h if uv_h > 0 else 0
                y = _rand_bytes(y_len, 100 + idx)
                uv = _rand_bytes(uv_len, 200 + idx)
                out_simd = lut.nv12_to_rgba(y, uv, w, h, y_stride=ys, uv_stride=uvs)
                with _simd_disabled():
                    out_py = lut.nv12_to_rgba(y, uv, w, h, y_stride=ys, uv_stride=uvs)
                self.assertEqual(out_simd, out_py)

        # Validation errors
        with self.assertRaises(ValueError):
            _simd.nv12_to_rgba_simd(b"\x00" * 4, b"\x80" * 2, 2, 2, y_stride=1)
        with self.assertRaises(ValueError):
            _simd.nv12_to_rgba_simd(b"\x00" * 4, b"\x80" * 2, 2, 2, uv_stride=1)
        with self.assertRaises(ValueError):
            _simd.nv12_to_rgba_simd(b"", b"", -1, 2)

    def test_rgba_to_nv12_bit_exact(self):
        for idx, (w, h) in enumerate(((0, 0), (1, 1), (3, 5), (17, 13), (64, 32), (71, 23))):
            with self.subTest(w=w, h=h):
                rgba = _rand_bytes(w * h * 4, 300 + idx)
                y_s, uv_s = _simd.rgba_to_nv12_simd(rgba, w, h)
                with _simd_disabled():
                    y_p, uv_p = _simd.rgba_to_nv12_simd(rgba, w, h)
                self.assertEqual(y_s, y_p)
                self.assertEqual(uv_s, uv_p)

    def test_blend_osd_over_rgba_bit_exact_all_alphas(self):
        # Exhaustive test over all 256 alpha values plus odd/NEON sizes
        for idx, (w, h) in enumerate(((0, 0), (1, 1), (15, 3), (16, 16), (37, 19))):
            with self.subTest(w=w, h=h):
                bg = bytearray(_rand_bytes(w * h * 4, 400 + idx))
                osd = bytearray(_rand_bytes(w * h * 4, 500 + idx))
                for p in range(w * h):
                    osd[p * 4 + 3] = (p * 17) & 255 if p < 256 else osd[p * 4 + 3]
                out_simd = lut.blend_osd_over_rgba(bytes(bg), bytes(osd), w, h)
                with _simd_disabled():
                    out_py = lut.blend_osd_over_rgba(bytes(bg), bytes(osd), w, h)
                self.assertEqual(out_simd, out_py)

    def test_cube_lut_1d_and_3d_accuracy(self):
        rgba = _rand_bytes(73 * 29 * 4, 600)

        # 1D LUT: bit-exact
        lut1d = lut.CubeLut.from_text(
            "TITLE Test1D\nLUT_1D_SIZE 4\n0.0 0.05 0.1\n0.3 0.35 0.4\n0.7 0.65 0.6\n1.0 0.95 0.9\n"
        )
        out1_simd = lut1d.apply_rgba(rgba)
        with _simd_disabled():
            out1_py = lut1d.apply_rgba(rgba)
        self.assertEqual(out1_simd, out1_py)

        # 3D 33^3 LUT with default and custom domain bounds: <= 1 LSB
        cc33 = lut.preset_lut("muted_slide", size=33)
        out3_simd = cc33.apply_rgba(rgba)
        with _simd_disabled():
            out3_py = cc33.apply_rgba(rgba)
        self.assertLessEqual(_max_abs_diff(out3_simd, out3_py), 1)

        custom_dom = lut.CubeLut(
            title="CustomDom",
            size=9,
            is_3d=True,
            table=lut.preset_lut("vivid_slide", size=9).table,
            domain_min=(0.1, 0.05, 0.0),
            domain_max=(0.9, 0.95, 1.0),
        )
        cd_simd = custom_dom.apply_rgba(rgba)
        with _simd_disabled():
            cd_py = custom_dom.apply_rgba(rgba)
        self.assertLessEqual(_max_abs_diff(cd_simd, cd_py), 1)
        # Alpha preserved exactly
        self.assertEqual(cd_simd[3::4], rgba[3::4])

    def test_apply_film_effects_accuracy(self):
        for w, h in ((1, 1), (3, 3), (17, 13), (64, 32)):
            rgba = _rand_bytes(w * h * 4, 700 + w * 31 + h)
            for kwargs in (
                dict(contrast=1.5),
                dict(color_chrome=0.65, color_chrome_blue=0.5),
                dict(grain=0.5, grain_size="small", seed=0),
                dict(grain=0.65, grain_size="large", seed=999),
                dict(contrast=-1.2, color_chrome=0.4, color_chrome_blue=0.7, grain=0.35, grain_size="small", seed=42),
                dict(contrast=1.8, color_chrome=0.8, color_chrome_blue=0.9, grain=0.6, grain_size="large", seed=12345),
            ):
                with self.subTest(w=w, h=h, kwargs=kwargs):
                    out_simd = lut.apply_film_effects(rgba, w, h, **kwargs)
                    with _simd_disabled():
                        out_py = lut.apply_film_effects(rgba, w, h, **kwargs)
                    self.assertLessEqual(_max_abs_diff(out_simd, out_py), 1)
                    self.assertEqual(out_simd[3::4], rgba[3::4])

    def test_jpeg_decode_differential_synthetic(self):
        blobs = [
            _build_test_jpeg(32, 16, [(1, 2, 2, [50 + i * 20 for i in range(8)]), (2, 1, 1, [90, 180]), (3, 1, 1, [200, 60])]),
            _build_test_jpeg(17, 13, [(1, 3, 3, [155] * 9), (2, 2, 2, [40, 120, 200, 80]), (3, 2, 2, [210, 140, 60, 180])], interleaved=False),
            _build_test_jpeg(24, 16, [(1, 2, 2, [50, 100, 150, 70, 120, 170]), (2, 1, 1, [190, 80]), (3, 1, 1, [60, 210])], interleaved=False, restart_interval=2),
            _build_test_jpeg(9, 9, [(1, 4, 1, [200] * 8), (2, 1, 1, [215]), (3, 1, 1, [45])]),
        ]
        for idx, blob in enumerate(blobs):
            with self.subTest(idx=idx):
                ws, hs, ys, uvs = jpeg.decode_jpeg_to_nv12(blob)
                with _simd_disabled():
                    wp, hp, yp, uvp = jpeg.decode_jpeg_to_nv12(blob)
                self.assertEqual((ws, hs), (wp, hp))
                self.assertEqual(ys, yp)
                self.assertEqual(uvs, uvp)

    @unittest.skipUnless(FIRMWARE_PATH.is_file(), "Leica M11 firmware image not present")
    def test_jpeg_welcome_video_all_301_frames_and_differential(self):
        from m11lab.firmware import Firmware

        fw = Firmware(FIRMWARE_PATH)
        wv = fw.image.read(next(e for e in fw.image.entries if e.name == "gui/welcome_video.bin"))

        # Extract all embedded JFIF frames
        frames: list[bytes] = []
        pos = 0
        while True:
            soi = wv.find(b"\xFF\xD8\xFF", pos)
            if soi < 0:
                break
            eoi = wv.find(b"\xFF\xD9", soi + 2)
            if eoi < 0:
                break
            frames.append(wv[soi : eoi + 2])
            pos = eoi + 2

        self.assertEqual(len(frames), 301)

        if _simd.available():
            # Decode ALL 301 frames with SIMD (~0.26s total)
            for idx, blob in enumerate(frames):
                w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob)
                self.assertEqual((w, h), (1536, 1024), f"frame {idx}")
                self.assertEqual(len(y), 1536 * 1024)
                self.assertEqual(len(uv), 1536 * 512)

        # Differential check against pure Python on first, middle, and last frame (<= 1 LSB)
        for idx in (0, 150, 300):
            ws, hs, ys, uvs = jpeg.decode_jpeg_to_nv12(frames[idx])
            self.assertEqual((ws, hs), (1536, 1024))
            with _simd_disabled():
                wp, hp, yp, uvp = jpeg.decode_jpeg_to_nv12(frames[idx])
            self.assertEqual((ws, hs), (wp, hp))
            self.assertLessEqual(_max_abs_diff(ys, yp), 1, f"frame {idx} Y diff")
            self.assertLessEqual(_max_abs_diff(uvs, uvp), 1, f"frame {idx} UV diff")

    def test_dng_bayer14_encode_and_preview_differential(self):
        for w, h in ((2, 2), (10, 6), (64, 32), (74, 26)):
            rgba = _rand_bytes(w * h * 4, 800 + w * 13 + h)
            b_simd = dng.rgba_to_bayer14_rggb(rgba, w, h)
            with _simd_disabled():
                b_py = dng.rgba_to_bayer14_rggb(rgba, w, h)
            s_vals = struct.unpack(f"<{w * h}H", b_simd)
            p_vals = struct.unpack(f"<{w * h}H", b_py)
            max_bayer_err = max(abs(a - b) for a, b in zip(s_vals, p_vals))
            self.assertLessEqual(max_bayer_err, 1, f"Bayer encode {w}x{h} err={max_bayer_err}")

            # Preview demosaic differential
            prev_simd = dng.bayer14_to_rgba_preview(b_simd, w, h)
            with _simd_disabled():
                prev_py = dng.bayer14_to_rgba_preview(b_simd, w, h)
            self.assertLessEqual(_max_abs_diff(prev_simd, prev_py), 1)

    def test_r2y_process_rgba_to_nv12_bit_exact(self):
        rf = r2y.R2yFile.parse(_make_synthetic_r2y())
        for w, h in ((0, 0), (1, 1), (17, 13), (64, 32)):
            rgba = _rand_bytes(w * h * 4, 900 + w * 7 + h)
            y_s, uv_s = rf.apply_to_rgba_nv12(rgba, w, h)
            with _simd_disabled():
                y_p, uv_p = rf.apply_to_rgba_nv12(rgba, w, h)
            self.assertEqual(y_s, y_p)
            self.assertEqual(uv_s, uv_p)

    def test_focus_peaking_bit_exact(self):
        for w, h in ((0, 0), (1, 1), (2, 2), (3, 3), (19, 13), (64, 32)):
            rgba = _rand_bytes(w * h * 4, 1000 + w * 11 + h)
            for color in ((255, 0, 0, 255), (255, 220, 0, 180), (0, 128, 255, 0)):
                out_s = _simd.sobel_focus_peaking_rgba(rgba, w, h, 40, color)
                with _simd_disabled():
                    out_p = _simd.sobel_focus_peaking_rgba(rgba, w, h, 40, color)
                self.assertEqual(out_s, out_p)

    def test_sharpness_metrics_roi_exact_and_edge_clamping(self):
        w, h = 73, 41
        luma = _rand_bytes(w * h, 1100)
        rois = [
            (0, 0, w, h),
            (5, 5, 40, 25),
            (-10, -5, 30, 20),
            (60, 30, 50, 50),
            (w, h, 10, 10),
            (10, 10, 0, 10),
        ]
        for roi in rois:
            ts, ls = _simd.sharpness_metrics_roi(luma, w, h, *roi)
            with _simd_disabled():
                tp, lp = _simd.sharpness_metrics_roi(luma, w, h, *roi)
            self.assertAlmostEqual(ts, tp, delta=1e-6 * max(1.0, tp))
            self.assertAlmostEqual(ls, lp, delta=1e-6 * max(1.0, lp))
        # Alias check
        self.assertIs(_simd.tenengrad_laplacian_score, _simd.sharpness_metrics_roi)
        # Tiny images return (0.0, 0.0)
        self.assertEqual(_simd.sharpness_metrics_roi(b"\x80" * 4, 2, 2, 0, 0, 2, 2), (0.0, 0.0))

    def test_integral_image_u32_exact(self):
        for w, h in ((0, 0), (1, 1), (5, 7), (33, 19), (64, 48)):
            luma = _rand_bytes(w * h, 1200 + w * 17 + h)
            ii_s = _simd.integral_image_u32(luma, w, h)
            with _simd_disabled():
                ii_p = _simd.integral_image_u32(luma, w, h)
            self.assertEqual(len(ii_s), (w + 1) * (h + 1))
            self.assertEqual(ii_s.tobytes(), ii_p.tobytes())
            if w > 0 and h > 0:
                self.assertEqual(ii_s[h * (w + 1) + w], sum(luma))

    def test_ncc_disparity_1d_subpixel_sign_and_differential(self):
        w, h = 128, 64
        # Smooth multi-frequency texture so sub-pixel ZNCC peak is sharp & well-conditioned
        def make_shifted(shift: float) -> bytes:
            buf = bytearray(w * h)
            for y in range(h):
                for x in range(w):
                    xf = x - shift
                    v = (
                        128.0
                        + 50.0 * math.sin(xf * 0.25 + y * 0.13)
                        + 35.0 * math.cos(xf * 0.61 - y * 0.19)
                        + 20.0 * math.sin(xf * 0.11 + y * 0.37)
                    )
                    buf[y * w + x] = max(0, min(255, int(round(v))))
            return bytes(buf)

        left = make_shifted(0.0)
        for true_shift in (-6.0, -2.5, 0.0, 2.5, 5.0):
            # right[x + true_shift] == left[x]
            right = make_shifted(true_shift)
            ds, cs = _simd.ncc_disparity_1d(left, right, w, h, 24, 12, 80, 40, 12)
            with _simd_disabled():
                dp, cp = _simd.ncc_disparity_1d(left, right, w, h, 24, 12, 80, 40, 12)
            self.assertAlmostEqual(ds, dp, places=9)
            self.assertAlmostEqual(cs, cp, places=9)
            self.assertAlmostEqual(ds, true_shift, delta=0.15)
            self.assertGreater(cs, 0.95)

        # Flat image -> (0.0, 0.0)
        flat = bytes([128] * (32 * 32))
        self.assertEqual(_simd.ncc_disparity_1d(flat, flat, 32, 32, 4, 4, 24, 24, 6), (0.0, 0.0))

    def test_box_blur_and_loca_fringe_physics_and_differential(self):
        w, h = 96, 64
        # High-contrast synthetic white rectangle + bars on dark background
        base = bytearray(w * h * 4)
        for y in range(h):
            for x in range(w):
                o = (y * w + x) * 4
                bright = (20 <= x < 76 and 14 <= y < 50) and (((x // 8) + (y // 8)) & 1 == 0)
                v = 230 if bright else 25
                base[o] = v
                base[o + 1] = v
                base[o + 2] = v
                base[o + 3] = 200

        # Differential box blur check (including asymmetric radii + radius 0)
        for radii in ((0, 0, 0), (3, 1, 2), (1, 4, 3), (7, 7, 7)):
            bs = _simd.box_blur_separable_rgba(base, w, h, *radii)
            with _simd_disabled():
                bp = _simd.box_blur_separable_rgba(base, w, h, *radii)
            self.assertLessEqual(_max_abs_diff(bs, bp), 1)
            self.assertEqual(bs[3::4], base[3::4])

        # LoCA physics signs:
        # In-focus (achromatic): score == 0.0
        sc_inf, es_inf = _simd.loca_fringe_metrics(base, w, h, 10, 8, 76, 48)
        self.assertAlmostEqual(sc_inf, 0.0, delta=1e-6)
        self.assertGreater(es_inf, 50.0)

        # Back-focused (warm/magenta: R wider than G): loca_score > 0
        back_img = _simd.box_blur_separable_rgba(base, w, h, 4, 1, 3)
        sc_back_s, es_back_s = _simd.loca_fringe_metrics(back_img, w, h, 10, 8, 76, 48)
        with _simd_disabled():
            sc_back_p, es_back_p = _simd.loca_fringe_metrics(back_img, w, h, 10, 8, 76, 48)
        self.assertAlmostEqual(sc_back_s, sc_back_p, places=9)
        self.assertAlmostEqual(es_back_s, es_back_p, places=6)
        self.assertGreater(sc_back_s, 0.15)

        # Front-focused (green/cyan: G wider than R): loca_score < 0
        front_img = _simd.box_blur_separable_rgba(base, w, h, 1, 4, 3)
        sc_front_s, _ = _simd.loca_fringe_metrics(front_img, w, h, 10, 8, 76, 48)
        with _simd_disabled():
            sc_front_p, _ = _simd.loca_fringe_metrics(front_img, w, h, 10, 8, 76, 48)
        self.assertAlmostEqual(sc_front_s, sc_front_p, places=9)
        self.assertLess(sc_front_s, -0.15)

        # Single-channel pure green object -> score == 0.0 (no false positive)
        green_only = bytearray(w * h * 4)
        for y in range(h):
            for x in range(w):
                o = (y * w + x) * 4
                green_only[o + 1] = 220 if (20 <= x < 70 and 15 <= y < 50) else 20
                green_only[o + 3] = 255
        sc_g, _ = _simd.loca_fringe_metrics(green_only, w, h, 0, 0, w, h)
        self.assertEqual(sc_g, 0.0)

    def test_memoryview_contiguous_and_non_contiguous_inputs(self):
        raw_src = bytearray(_rand_bytes(4096, 1337))
        strided = memoryview(raw_src)[::2][:1024]  # 16x16x4 non-contiguous memoryview
        self.assertFalse(strided.c_contiguous)
        expected = _simd.box_blur_separable_rgba(strided.tobytes(), 16, 16, 2, 1, 3)
        out_strided = _simd.box_blur_separable_rgba(strided, 16, 16, 2, 1, 3)
        self.assertEqual(out_strided, expected)
        # Contiguous read-only and writable memoryviews
        ro_mv = memoryview(bytes(strided.tobytes()))
        rw_mv = memoryview(bytearray(strided.tobytes()))
        self.assertEqual(_simd.box_blur_separable_rgba(ro_mv, 16, 16, 2, 1, 3), expected)
        self.assertEqual(_simd.box_blur_separable_rgba(rw_mv, 16, 16, 2, 1, 3), expected)
        with _simd_disabled():
            out_py = _simd.box_blur_separable_rgba(strided, 16, 16, 2, 1, 3)
            self.assertLessEqual(_max_abs_diff(out_strided, out_py), 1)

    def test_thread_safety_concurrent_calls(self):
        w, h = 64, 48
        y, uv = lut.generate_test_chart_nv12(w, h)
        rgba = lut.nv12_to_rgba(y, uv, w, h)
        cc = lut.preset_lut("muted_slide", size=17)
        ref_lut = cc.apply_rgba(rgba)
        ref_bayer = dng.rgba_to_bayer14_rggb(rgba, w, h)
        errors: list[Exception] = []

        def worker(tid: int) -> None:
            try:
                for _ in range(8):
                    r = lut.nv12_to_rgba(y, uv, w, h)
                    self.assertEqual(r, rgba)
                    self.assertEqual(cc.apply_rgba(r), ref_lut)
                    self.assertEqual(dng.rgba_to_bayer14_rggb(r, w, h), ref_bayer)
                    _simd.sobel_focus_peaking_rgba(r, w, h, 40, (255, 0, 0, 255))
                    _simd.box_blur_separable_rgba(r, w, h, 2, 1, 2)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_rgba_to_luma_and_monochrome_bit_exact(self):
        for idx, (w, h) in enumerate(((0, 0), (1, 1), (7, 5), (15, 3), (16, 4), (73, 29))):
            with self.subTest(w=w, h=h):
                rgba = _rand_bytes(w * h * 4, 2100 + idx)
                ls = _simd.rgba_to_luma_simd(rgba, w, h)
                ms = _simd.rgba_to_monochrome_simd(rgba, w, h)
                with _simd_disabled():
                    lp = _simd.rgba_to_luma_simd(rgba, w, h)
                    mp = _simd.rgba_to_monochrome_simd(rgba, w, h)
                self.assertEqual(ls, lp)
                self.assertEqual(ms, mp)
                if w > 0 and h > 0:
                    self.assertEqual(focus.rgba_to_luma(rgba, w, h), bytes(lp))
                    self.assertEqual(sensor.rgba_to_luma(rgba, w, h), lp)

    def test_rgba4444_to_rgba8888_and_stats_bit_exact(self):
        # Exhaustive check of all 65,536 16-bit LE RGBA4444 codewords (256x256)
        all_u16 = struct.pack("<65536H", *range(65536))
        out_s, cov_s = _simd.rgba4444_stats_and_unpack_simd(all_u16, 256, 256)
        out_s2 = _simd.rgba4444_to_rgba8888_simd(all_u16, 256, 256)
        with _simd_disabled():
            out_p, cov_p = _simd.rgba4444_stats_and_unpack_simd(all_u16, 256, 256)
            out_p2 = _simd.rgba4444_to_rgba8888_simd(all_u16, 256, 256)
        self.assertEqual(out_s, out_p)
        self.assertEqual(out_s, out_s2)
        self.assertEqual(out_s2, out_p2)
        # Exactly 15/16 of all 65536 codewords have non-zero low alpha nibble
        self.assertAlmostEqual(cov_s, 15.0 / 16.0, places=12)
        self.assertAlmostEqual(cov_s, cov_p, places=12)

        # Verify exact nibble mapping against soc.py:Disp.capture_rgba layout
        # px = 0xABCD -> R=0xA*17, G=0xB*17, B=0xC*17, A=0xD*17
        sample = struct.pack("<H", 0xABCD)
        self.assertEqual(
            bytes(_simd.rgba4444_to_rgba8888_simd(sample, 1, 1)),
            bytes((0xA * 17, 0xB * 17, 0xC * 17, 0xD * 17)),
        )

        # Padded stride & odd dimensions (like Leica M11 1080x720 in 1280-px stride)
        for idx, (w, h, stride_b) in enumerate((
            (0, 0, 0), (1, 1, 0), (17, 13, 40), (73, 19, 160), (64, 16, 128),
        )):
            with self.subTest(w=w, h=h, stride_b=stride_b):
                eff_s = w * 2 if stride_b == 0 else stride_b
                raw = _rand_bytes(eff_s * h if h > 0 else 0, 2200 + idx)
                os_, cs_ = _simd.rgba4444_stats_and_unpack_simd(raw, w, h, stride_b)
                with _simd_disabled():
                    op_, cp_ = _simd.rgba4444_stats_and_unpack_simd(raw, w, h, stride_b)
                self.assertEqual(os_, op_)
                self.assertAlmostEqual(cs_, cp_, places=12)

        # Validation errors
        with self.assertRaises(ValueError):
            _simd.rgba4444_to_rgba8888_simd(b"\x00" * 4, 4, 2, stride_bytes=4)
        with self.assertRaises(ValueError):
            _simd.rgba4444_to_rgba8888_simd(b"\x00" * 4, 4, 2, stride_bytes=8)

    def test_upscale_2x_rgba_nearest_and_bilinear_bit_exact(self):
        for idx, (w, h) in enumerate(((0, 0), (1, 1), (3, 5), (17, 11), (64, 32))):
            rgba = _rand_bytes(w * h * 4, 2300 + idx)
            for bil in (False, True):
                with self.subTest(w=w, h=h, bilinear=bil):
                    us = _simd.upscale_2x_rgba_simd(rgba, w, h, bilinear=bil)
                    with _simd_disabled():
                        up = _simd.upscale_2x_rgba_simd(rgba, w, h, bilinear=bil)
                    self.assertEqual(us, up)
                    self.assertEqual(len(us), (w * 2) * (h * 2) * 4)

    def test_composite_masked_and_blend_3plane_depth_bit_exact(self):
        for idx, (w, h) in enumerate(((0, 0), (1, 1), (15, 3), (16, 16), (37, 19))):
            with self.subTest(w=w, h=h):
                bg = _rand_bytes(w * h * 4, 2400 + idx)
                subj = _rand_bytes(w * h * 4, 2500 + idx)
                fg = _rand_bytes(w * h * 4, 2600 + idx)
                smask = bytearray(_rand_bytes(w * h, 2700 + idx))
                fmask = bytearray(_rand_bytes(w * h, 2800 + idx))
                for p in range(min(256, w * h)):
                    smask[p] = p
                    fmask[p] = 255 - p

                # 2-plane masked composite
                c2_s = _simd.composite_masked_rgba_simd(bg, subj, smask, w, h)
                with _simd_disabled():
                    c2_p = _simd.composite_masked_rgba_simd(bg, subj, smask, w, h)
                self.assertEqual(c2_s, c2_p)

                # 3-plane fused depth blend (bit-exact with Python & with chained 2-plane blends)
                c3_s = _simd.blend_3plane_depth_rgba_simd(fg, subj, bg, fmask, smask, w, h)
                with _simd_disabled():
                    c3_p = _simd.blend_3plane_depth_rgba_simd(fg, subj, bg, fmask, smask, w, h)
                self.assertEqual(c3_s, c3_p)
                chained = _simd.composite_masked_rgba_simd(c2_s, fg, fmask, w, h)
                self.assertEqual(c3_s, chained)

                # 2-plane fallback when fg is None
                c3_nofg = _simd.blend_3plane_depth_rgba_simd(None, subj, bg, None, smask, w, h)
                self.assertEqual(c3_nofg, c2_s)

    def test_downsample_rgba_and_luma_skin_bit_exact(self):
        rgba = _rand_bytes(73 * 49 * 4, 2900)
        for dst_w, dst_h, crop in (
            (73, 49, False), (37, 25, False), (146, 98, False),
            (60, 30, True), (30, 60, True), (0, 0, False),
        ):
            with self.subTest(dst_w=dst_w, dst_h=dst_h, crop=crop):
                ds = _simd.downsample_rgba_simd(rgba, 73, 49, dst_w, dst_h, crop_cover=crop)
                with _simd_disabled():
                    dp = _simd.downsample_rgba_simd(rgba, 73, 49, dst_w, dst_h, crop_cover=crop)
                self.assertEqual(ds, dp)

        for max_dim in (144, 128, 32):
            sw_s, sh_s, y_s, sk_s, ch_s = _simd.downsample_luma_skin_simd(rgba, 73, 49, max_dim=max_dim)
            with _simd_disabled():
                sw_p, sh_p, y_p, sk_p, ch_p = _simd.downsample_luma_skin_simd(rgba, 73, 49, max_dim=max_dim)
            self.assertEqual((sw_s, sh_s, ch_s), (sw_p, sh_p, ch_p))
            self.assertEqual(y_s, y_p)
            self.assertEqual(sk_s, sk_p)

    def test_luma_variance_roi_and_frame_structure_exact(self):
        w, h = 73, 41
        luma = _rand_bytes(w * h, 3000)
        for roi in ((0, 0, w, h), (5, 7, 37, 23), (-5, -5, 20, 20), (65, 35, 30, 30), (w, h, 5, 5), (5, 5, 0, 5)):
            vs = _simd.luma_variance_roi_simd(luma, w, h, *roi)
            with _simd_disabled():
                vp = _simd.luma_variance_roi_simd(luma, w, h, *roi)
            self.assertAlmostEqual(vs, vp, delta=1e-9 * max(1.0, vp))

        for buf, sw, sh in ((luma, w, h), (bytes([80] * (40 * 32)), 40, 32)):
            s1_s, coh_s = _simd.frame_structure_metrics_simd(buf, sw, sh)
            with _simd_disabled():
                s1_p, coh_p = _simd.frame_structure_metrics_simd(buf, sw, sh)
            self.assertAlmostEqual(s1_s, s1_p, delta=1e-9)
            self.assertAlmostEqual(coh_s, coh_p, delta=1e-9)

    def test_fill_rect_and_draw_loupe_bit_exact(self):
        w, h = 73, 49
        base = _rand_bytes(w * h * 4, 3100)
        for rect in ((0, 0, w, h), (5, 7, 39, 21), (-4, -3, 15, 12), (60, 40, 30, 30)):
            for color in ((20, 30, 40, 255), (255, 80, 10, 205), (12, 12, 16, 127), (0, 0, 0, 0)):
                bs = bytearray(base)
                bp = bytearray(base)
                ret_s = _simd.fill_rect_rgba_simd(bs, w, h, *rect, color)
                with _simd_disabled():
                    ret_p = _simd.fill_rect_rgba_simd(bp, w, h, *rect, color)
                self.assertIs(ret_s, bs)
                self.assertIs(ret_p, bp)
                self.assertEqual(bs, bp)

        src = _rand_bytes(w * h * 4, 3200)
        for params in (
            (36, 24, 10, 5, 48, 48, 2),
            (0, 0, 20, 10, 48, 48, 4),
            (w - 1, h - 1, -5, 4, 40, 36, 2),
        ):
            ds = bytearray(base)
            dp = bytearray(base)
            _simd.draw_loupe_rgba_simd(ds, src, w, h, *params)
            with _simd_disabled():
                _simd.draw_loupe_rgba_simd(dp, src, w, h, *params)
            self.assertEqual(ds, dp)

        # Self-aliasing dst is src must match non-aliased output
        alias_s = bytearray(src)
        alias_p = bytearray(src)
        _simd.draw_loupe_rgba_simd(alias_s, alias_s, w, h, 36, 24, 12, 8, 48, 48, 2)
        with _simd_disabled():
            _simd.draw_loupe_rgba_simd(alias_p, alias_p, w, h, 36, 24, 12, 8, 48, 48, 2)
        self.assertEqual(alias_s, alias_p)

        # Extreme out-of-range coordinates (int32 overflow guard in m11_draw_loupe_rgba)
        ext_s = bytearray(base)
        ext_p = bytearray(base)
        for coords in (
            (1 << 30, -(1 << 30), (1 << 30), 0, 48, 48, 2),
            (-(1 << 30), (1 << 30), -(1 << 30), -(1 << 30), 48, 48, 2),
        ):
            _simd.draw_loupe_rgba_simd(ext_s, src, w, h, *coords)
            with _simd_disabled():
                _simd.draw_loupe_rgba_simd(ext_p, src, w, h, *coords)
        self.assertEqual(ext_s, ext_p)
        self.assertEqual(bytes(ext_s), base)

    def test_detect_face_candidates_validation(self):
        # Negative dimensions, short luma, short ii_y, and short ii_skin must raise ValueError
        good_luma = bytes(64 * 64)
        good_ii = _simd.integral_image_u32(good_luma, 64, 64)
        short_ii = memoryview(bytearray(16)).cast("I")
        with self.assertRaises(ValueError):
            _simd.detect_face_candidates_simd(b"", short_ii, None, -1, 64, False)
        with self.assertRaises(ValueError):
            _simd.detect_face_candidates_simd(b"\x00" * 10, short_ii, None, 64, 64, False)
        with self.assertRaises(ValueError):
            _simd.detect_face_candidates_simd(good_luma, short_ii, None, 64, 64, False)
        with self.assertRaises(ValueError):
            _simd.detect_face_candidates_simd(good_luma, good_ii, short_ii, 64, 64, True)
        # Same validation holds under M11LAB_DISABLE_SIMD=1
        with _simd_disabled():
            with self.assertRaises(ValueError):
                _simd.detect_face_candidates_simd(b"\x00" * 10, short_ii, None, 64, 64, False)
            with self.assertRaises(ValueError):
                _simd.detect_face_candidates_simd(good_luma, short_ii, None, 64, 64, False)
            with self.assertRaises(ValueError):
                _simd.detect_face_candidates_simd(good_luma, good_ii, short_ii, 64, 64, True)

    def test_focus_assistant_and_hud_differential_bit_exact(self):
        sim = sensor.SensorSimulator("M11_LV_60FPS")
        frame = sim.render_scene_rgba(320, 220)
        fa_s = focus.FocusAssistant()
        ass_s = fa_s.analyze(frame.rgba, 320, 220)
        hud_s = focus.render_focus_hud(frame.rgba, 320, 220, ass_s)

        with _simd_disabled():
            fa_p = focus.FocusAssistant()
            ass_p = fa_p.analyze(frame.rgba, 320, 220)
            hud_p = focus.render_focus_hud(frame.rgba, 320, 220, ass_p)

        self.assertEqual(ass_s.state, ass_p.state)
        self.assertEqual(ass_s.roi, ass_p.roi)
        self.assertEqual(ass_s.subject, ass_p.subject)
        self.assertAlmostEqual(ass_s.defocus_score, ass_p.defocus_score, delta=1e-9)
        self.assertAlmostEqual(ass_s.sharpness, ass_p.sharpness, delta=1e-6)
        self.assertEqual(hud_s, hud_p)


def run_benchmarks() -> list[tuple[str, float, float, float]]:
    """Measure BEFORE (pure Python) vs AFTER (SIMD) wall-clock ms on realistic workloads."""
    results: list[tuple[str, float, float, float]] = []

    def bench(name: str, fn, *, py_runs: int = 1, simd_runs: int = 10) -> None:
        # Warmup SIMD
        fn()
        t0 = time.perf_counter()
        for _ in range(simd_runs):
            fn()
        simd_ms = (time.perf_counter() - t0) * 1000.0 / simd_runs

        with _simd_disabled():
            t0 = time.perf_counter()
            for _ in range(py_runs):
                fn()
            py_ms = (time.perf_counter() - t0) * 1000.0 / py_runs

        results.append((name, py_ms, simd_ms, py_ms / simd_ms if simd_ms > 0 else float("inf")))

    # 1080x720 LiveView frames
    w, h = 1080, 720
    y_lv, uv_lv = lut.generate_test_chart_nv12(w, h)
    rgba_lv = lut.nv12_to_rgba(y_lv, uv_lv, w, h)
    osd_lv = bytearray(w * h * 4)
    for i in range(0, len(osd_lv), 4):
        osd_lv[i] = 240
        osd_lv[i + 1] = 240
        osd_lv[i + 2] = 240
        osd_lv[i + 3] = 180 if ((i // 4) % 7 == 0) else 0
    osd_lv_b = bytes(osd_lv)

    # 1536x1024 full LCD frame
    y_hd, uv_hd = lut.generate_test_chart_nv12(1536, 1024)
    rgba_hd = lut.nv12_to_rgba(y_hd, uv_hd, 1536, 1024)

    cc33 = lut.preset_lut("muted_slide", size=33)
    cc33._get_table_f32()

    # 60MP-scaled Bayer chunk (2048x1536 = 3.15MP chunk, ~1/19 of 60MP)
    bw, bh = 2048, 1536
    y_b, uv_b = lut.generate_test_chart_nv12(bw, bh)
    rgba_bayer = lut.nv12_to_rgba(y_b, uv_b, bw, bh)
    bayer_raw = dng.rgba_to_bayer14_rggb(rgba_bayer, bw, bh)

    rf = r2y.R2yFile.parse(_make_synthetic_r2y())

    bench("nv12_to_rgba (1080x720)", lambda: lut.nv12_to_rgba(y_lv, uv_lv, w, h))
    bench("nv12_to_rgba (1536x1024)", lambda: lut.nv12_to_rgba(y_hd, uv_hd, 1536, 1024))
    bench("rgba_to_nv12 (1080x720)", lambda: _simd.rgba_to_nv12_simd(rgba_lv, w, h))
    bench("blend_osd_over_rgba (1080x720)", lambda: lut.blend_osd_over_rgba(rgba_lv, osd_lv_b, w, h))
    bench("CubeLut 33^3 apply_rgba (1080x720)", lambda: cc33.apply_rgba(rgba_lv))
    bench(
        "apply_film_effects full (1080x720)",
        lambda: lut.apply_film_effects(
            rgba_lv, w, h, contrast=1.2, color_chrome=0.5, color_chrome_blue=0.4, grain=0.35
        ),
    )
    bench("rgba_to_bayer14_rggb (2048x1536)", lambda: dng.rgba_to_bayer14_rggb(rgba_bayer, bw, bh), simd_runs=5)
    bench("bayer14_to_rgba_preview (1080x720)", lambda: dng.bayer14_to_rgba_preview(dng.rgba_to_bayer14_rggb(rgba_lv, w, h), w, h), simd_runs=5)
    bench("r2y_process_rgba_to_nv12 (1080x720)", lambda: rf.apply_to_rgba_nv12(rgba_lv, w, h))
    bench("sobel_focus_peaking (1080x720)", lambda: _simd.sobel_focus_peaking_rgba(rgba_lv, w, h, 45, (255, 40, 40, 220)))
    bench("sharpness_metrics_roi (400x400)", lambda: _simd.sharpness_metrics_roi(y_lv, w, h, 340, 160, 400, 400))
    bench("integral_image_u32 (1080x720)", lambda: _simd.integral_image_u32(y_lv, w, h))
    bench("ncc_disparity_1d (200x200, +-16)", lambda: _simd.ncc_disparity_1d(y_lv, y_lv, w, h, 440, 260, 200, 200, 16), simd_runs=5)
    bench("loca_fringe_metrics (300x300)", lambda: _simd.loca_fringe_metrics(rgba_lv, w, h, 390, 210, 300, 300))
    bench("box_blur_separable_rgba (1080x720, r=5)", lambda: _simd.box_blur_separable_rgba(rgba_lv, w, h, 5, 3, 4))
    raw4444 = os.urandom(1280 * 720 * 2)
    bench("rgba_to_luma (540x360)", lambda: _simd.rgba_to_luma_simd(rgba_lv[: 540 * 360 * 4], 540, 360))
    bench("rgba4444_stats_and_unpack (1080x720)", lambda: _simd.rgba4444_stats_and_unpack_simd(raw4444, 1080, 720, 2560))
    bench("upscale_2x_rgba nearest (540->1080)", lambda: _simd.upscale_2x_rgba_simd(rgba_lv[: 540 * 360 * 4], 540, 360))
    mask540 = bytes([128] * (540 * 360))
    rgba540 = rgba_lv[: 540 * 360 * 4]
    bench("blend_3plane_depth_rgba (540x360)", lambda: _simd.blend_3plane_depth_rgba_simd(rgba540, rgba540, rgba540, mask540, mask540, 540, 360))

    if FIRMWARE_PATH.is_file():
        from m11lab.firmware import Firmware

        fw = Firmware(FIRMWARE_PATH)
        wv = fw.image.read(next(e for e in fw.image.entries if e.name == "gui/welcome_video.bin"))
        soi = wv.find(b"\xFF\xD8\xFF")
        eoi = wv.find(b"\xFF\xD9", soi + 2)
        frame0 = wv[soi : eoi + 2]
        bench("decode_jpeg_to_nv12 (welcome_video 1536x1024)", lambda: jpeg.decode_jpeg_to_nv12(frame0), simd_runs=10)

    del bayer_raw
    return results


if __name__ == "__main__":
    print(f"Backend: {_simd.backend_info()}")
    rows = run_benchmarks()
    print(f"{'Kernel':<46} {'Python (ms)':>12} {'SIMD (ms)':>11} {'Speedup':>10}")
    print("-" * 82)
    for name, py_ms, simd_ms, sp in rows:
        print(f"{name:<46} {py_ms:>12.2f} {simd_ms:>11.2f} {sp:>9.1f}x")
