# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for m11lab.sensor (sensor modes, thin-lens optics, LoCA, PDAF, scene sim)."""
from __future__ import annotations

import math
import os
import struct
import unittest
from pathlib import Path
from unittest import mock

from m11lab.sensor import (
    PROSEN_REF_CLOCK_HZ,
    SENSOR_MODES,
    LensOptics,
    SceneObject,
    SensorMode,
    SensorSimulator,
    SimulatedFrame,
    box_blur_separable_rgba,
    defocus_rgba,
    frame_interval_ms,
    get_sensor_mode,
    list_sensor_modes,
    rgba_to_luma,
    rgba_to_nv12,
    vd_period_cycles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M11_FW = REPO_ROOT / "firmware" / "LEICA_M11_2.6.4.FW"
Q2M_FW = REPO_ROOT / "firmware" / "Q2M__510.lfu"


def _roi_tenengrad(plane: bytes | bytearray, w: int, h: int, x: int, y: int, rw: int, rh: int) -> float:
    """Pure-Python Sobel gradient energy over an ROI (zero dependency on _simd)."""
    x0 = max(1, x)
    y0 = max(1, y)
    x1 = min(w - 1, x + rw)
    y1 = min(h - 1, y + rh)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    total = 0.0
    count = 0
    for py in range(y0, y1):
        rm = (py - 1) * w
        rc = py * w
        rp = (py + 1) * w
        for px in range(x0, x1):
            gx = (
                -plane[rm + px - 1] + plane[rm + px + 1]
                - 2 * plane[rc + px - 1] + 2 * plane[rc + px + 1]
                - plane[rp + px - 1] + plane[rp + px + 1]
            )
            gy = (
                -plane[rm + px - 1] - 2 * plane[rm + px] - plane[rm + px + 1]
                + plane[rp + px - 1] + 2 * plane[rp + px] + plane[rp + px + 1]
            )
            total += gx * gx + gy * gy
            count += 1
    return total / max(1, count)


def _roi_best_shift_1d(
    left: bytes | bytearray,
    right: bytes | bytearray,
    w: int,
    h: int,
    x: int,
    y: int,
    rw: int,
    rh: int,
    max_shift: int = 12,
) -> int:
    """Pure-Python 1D horizontal SAD disparity: finds shift d minimizing |left[x] - right[x+d]|."""
    x0 = max(max_shift, x)
    x1 = min(w - max_shift, x + rw)
    y0 = max(0, y)
    y1 = min(h, y + rh)
    best_d = 0
    best_err = 10**18
    for d in range(-max_shift, max_shift + 1):
        err = 0
        for py in range(y0, y1):
            row = py * w
            for px in range(x0, x1):
                err += abs(left[row + px] - right[row + px + d])
        if err < best_err:
            best_err = err
            best_d = d
    return best_d


class TestSensorModes(unittest.TestCase):
    def test_m11_triple_resolution_and_lv_modes(self):
        l_dng = get_sensor_mode("M11_60MP_LDNG")
        m_dng = get_sensor_mode("M11_36MP_MDNG")
        s_dng = get_sensor_mode("M11_18MP_SDNG")
        lv60 = get_sensor_mode("M11_LV_60FPS")
        loupe = get_sensor_mode("M11_LV_FOCUS_LOUPE")
        opt558 = get_sensor_mode("M11_OPTICAL_LV_558FPS")

        self.assertEqual((l_dng.width, l_dng.height), (9528, 6328))
        self.assertEqual((m_dng.width, m_dng.height), (7416, 4928))
        self.assertEqual((s_dng.width, s_dng.height), (5272, 3498))
        for m in (l_dng, m_dng, s_dng):
            self.assertEqual((m.sensor_readout_width, m.sensor_readout_height), (9568, 6368))
            self.assertEqual(m.bit_depth, 14)
            self.assertEqual(m.cfa, "RGGB")
            self.assertFalse(m.has_pdaf)
            self.assertFalse(m.is_monochrome)
            self.assertTrue(m.firmware_verified)
            self.assertEqual(m.firmware_mode_id, 0x00020000)

        self.assertEqual((lv60.width, lv60.height), (3168, 2124))
        self.assertEqual(lv60.fps, 60.0)
        self.assertEqual(lv60.bit_depth, 12)
        self.assertEqual(lv60.firmware_mode_id, 0x00910000)

        self.assertEqual((loupe.width, loupe.height), (1536, 1056))
        self.assertEqual(loupe.fps, 15.0)
        self.assertEqual(loupe.firmware_mode_id, 0x00030001)

        self.assertEqual(opt558.fps, 558.0)
        self.assertEqual((opt558.width, opt558.height), (1536, 234))

    def test_q2m_monochrome_modes(self):
        q2m_still = get_sensor_mode("Q2M_47MP_MONO")
        q2m_lv = get_sensor_mode("Q2M_LV_60FPS")
        self.assertEqual((q2m_still.width, q2m_still.height), (8368, 5584))
        self.assertEqual(q2m_still.cfa, "MONO")
        self.assertTrue(q2m_still.is_monochrome)
        self.assertFalse(q2m_still.has_pdaf)
        self.assertIn("dfd", q2m_still.focus_methods)
        self.assertIn("cdaf", q2m_still.focus_methods)
        self.assertFalse(q2m_still.firmware_verified)
        self.assertEqual(q2m_lv.fps, 60.0)
        self.assertTrue(q2m_lv.is_monochrome)

    def test_aliases_listing_and_timing(self):
        self.assertIs(get_sensor_mode("60mp"), SENSOR_MODES["M11_60MP_LDNG"])
        self.assertIs(get_sensor_mode("m-dng"), SENSOR_MODES["M11_36MP_MDNG"])
        self.assertIs(get_sensor_mode("S-DNG"), SENSOR_MODES["M11_18MP_SDNG"])
        self.assertIs(get_sensor_mode("lv60"), SENSOR_MODES["M11_LV_60FPS"])
        self.assertIs(get_sensor_mode("loupe"), SENSOR_MODES["M11_LV_FOCUS_LOUPE"])
        self.assertIs(get_sensor_mode("q2m"), SENSOR_MODES["Q2M_47MP_MONO"])
        self.assertIs(get_sensor_mode(SENSOR_MODES["M11_LV_60FPS"]), SENSOR_MODES["M11_LV_60FPS"])

        with self.assertRaises(KeyError):
            get_sensor_mode("NONEXISTENT_MODE")
        with self.assertRaises(KeyError):
            get_sensor_mode("   ")

        all_modes = list_sensor_modes()
        m11_modes = list_sensor_modes("m11")
        q2m_modes = list_sensor_modes("Q2M")
        self.assertEqual(len(all_modes), len(m11_modes) + len(q2m_modes))
        self.assertGreaterEqual(len(m11_modes), 9)
        self.assertGreaterEqual(len(q2m_modes), 2)
        self.assertEqual(list_sensor_modes("UNKNOWN_CAM"), [])

        # ProSen VD period matches soc.ProSen default 4_000_000 at 60fps
        self.assertEqual(vd_period_cycles("M11_LV_60FPS"), 4_000_000)
        self.assertEqual(vd_period_cycles("M11_LV_30FPS"), 8_000_000)
        self.assertEqual(vd_period_cycles("M11_OPTICAL_LV_240FPS"), 1_000_000)
        self.assertAlmostEqual(frame_interval_ms("M11_LV_60FPS"), 1000.0 / 60.0, places=6)
        self.assertAlmostEqual(SENSOR_MODES["M11_60MP_LDNG"].megapixels, 60.293184, places=4)
        self.assertGreater(PROSEN_REF_CLOCK_HZ, 0)
        with self.assertRaises(ValueError):
            vd_period_cycles("M11_LV_60FPS", ref_clock_hz=0)

    def test_sensor_mode_validation(self):
        base = dict(
            key="T", camera="M11", sensor_name="S", description="D",
            width=100, height=100, sensor_readout_width=100, sensor_readout_height=100,
            fps=30.0, bit_depth=12, cfa="RGGB", pixel_pitch_um=3.76,
        )
        with self.assertRaises(ValueError):
            SensorMode(**{**base, "width": 0})
        with self.assertRaises(ValueError):
            SensorMode(**{**base, "fps": -1.0})
        with self.assertRaises(ValueError):
            SensorMode(**{**base, "bit_depth": 13})
        with self.assertRaises(ValueError):
            SensorMode(**{**base, "cfa": "RGBW"})
        with self.assertRaises(ValueError):
            SensorMode(**{**base, "pixel_pitch_um": 0.0})


class TestLensOptics(unittest.TestCase):
    def test_thin_lens_signed_coc_and_symmetry(self):
        lens = LensOptics(focal_mm=50.0, f_number=1.4, focus_distance_m=2.0)
        # In focus -> exact 0
        self.assertEqual(lens.signed_coc_mm(2.0), 0.0)
        self.assertEqual(lens.signed_coc_px(2.0, 480), 0.0)
        self.assertEqual(lens.channel_blur_radii(2.0, 480), (0, 0, 0))
        self.assertEqual(lens.pdaf_disparity_px(2.0, 480), 0.0)

        # Front-focused (focus=2.0m < object=3.0m) -> signed_coc < 0
        coc_front = lens.signed_coc_mm(3.0)
        expected_front = (50.0**2 / 1.4) * ((2000.0 - 3000.0) / (3000.0 * 1950.0))
        self.assertAlmostEqual(coc_front, expected_front, places=9)
        self.assertLess(coc_front, 0.0)
        self.assertLess(lens.signed_coc_px(3.0, 480), 0.0)

        # Back-focused (focus=2.0m > object=1.5m) -> signed_coc > 0
        coc_back = lens.signed_coc_mm(1.5)
        expected_back = (50.0**2 / 1.4) * ((2000.0 - 1500.0) / (1500.0 * 1950.0))
        self.assertAlmostEqual(coc_back, expected_back, places=9)
        self.assertGreater(coc_back, 0.0)
        self.assertGreater(lens.signed_coc_px(1.5, 480), 0.0)

    def test_hyperfocal_infinity_and_apertures(self):
        lens = LensOptics(focal_mm=50.0, f_number=8.0, focus_distance_m=5.0, coc_limit_mm=0.030)
        h = lens.hyperfocal_distance_m()
        self.assertAlmostEqual(h, (2500.0 / (8.0 * 0.030) + 50.0) / 1000.0, places=6)

        near, far = lens.depth_of_field_m()
        self.assertLess(near, 5.0)
        self.assertGreater(far, 5.0)

        # Focused at hyperfocal -> far == inf, CoC at infinity <= coc_limit_mm
        h_lens = lens.with_focus(h)
        h_near, h_far = h_lens.depth_of_field_m()
        self.assertTrue(math.isinf(h_far))
        self.assertLess(h_near, h)
        self.assertLess(h_lens.signed_coc_mm(math.inf), 0.0)
        self.assertAlmostEqual(abs(h_lens.signed_coc_mm(math.inf)), lens.coc_limit_mm, places=5)

        # Focused at infinity
        inf_lens = lens.with_focus(math.inf)
        self.assertEqual(inf_lens.signed_coc_mm(math.inf), 0.0)
        self.assertGreater(inf_lens.signed_coc_mm(2.0), 0.0)
        self.assertEqual(inf_lens.depth_of_field_m(), (h, math.inf))

        # Extreme apertures: f/0.95 Noctilux vs f/22 stopped down
        noct = LensOptics(focal_mm=50.0, f_number=0.95, focus_distance_m=2.0)
        stopped = LensOptics(focal_mm=50.0, f_number=22.0, focus_distance_m=2.0)
        self.assertGreater(abs(noct.signed_coc_mm(3.0)), abs(stopped.signed_coc_mm(3.0)) * 20.0)

    def test_loca_and_pdaf_sign_reversal(self):
        lens_front = LensOptics(focal_mm=50.0, f_number=1.4, focus_distance_m=1.3, loca_strength=0.6)
        lens_back = LensOptics(focal_mm=50.0, f_number=1.4, focus_distance_m=4.5, loca_strength=0.6)

        # Front-focused (subject behind focal plane) -> cool green-cyan fringe: rad_g > rad_r
        rf, gf, bf = lens_front.channel_blur_radii(2.0, 480)
        self.assertGreater(gf, rf)
        self.assertGreater(bf, rf)

        # Back-focused (subject in front of focal plane) -> warm magenta fringe: rad_r > rad_g
        rb, gb, bb = lens_back.channel_blur_radii(2.0, 480)
        self.assertGreater(rb, gb)
        self.assertGreaterEqual(bb, gb)

        # Monochrome or loca_strength=0 disables chromatic split
        rm, gm, bm = lens_front.channel_blur_radii(2.0, 480, monochrome=True)
        self.assertEqual((rm, gm, bm), (rm, rm, rm))
        zero_loca = LensOptics(focal_mm=50.0, f_number=1.4, focus_distance_m=1.3, loca_strength=0.0)
        r0, g0, b0 = zero_loca.channel_blur_radii(2.0, 480)
        self.assertEqual((r0, g0, b0), (r0, r0, r0))

        # PDAF disparity signs & clamping
        self.assertLess(lens_front.pdaf_disparity_px(2.0, 480), 0.0)
        self.assertGreater(lens_back.pdaf_disparity_px(2.0, 480), 0.0)
        self.assertEqual(lens_front.pdaf_disparity_px(100.0, 4000, max_disparity=8.0), -8.0)

    def test_optics_validation_errors(self):
        with self.assertRaises(ValueError):
            LensOptics(focal_mm=0.0)
        with self.assertRaises(ValueError):
            LensOptics(f_number=0.0)
        with self.assertRaises(ValueError):
            LensOptics(f_number=float("inf"))
        with self.assertRaises(ValueError):
            LensOptics(focal_mm=50.0, focus_distance_m=0.05)  # == focal length
        with self.assertRaises(ValueError):
            LensOptics(focus_distance_m=float("nan"))
        with self.assertRaises(ValueError):
            LensOptics(loca_strength=-0.1)
        lens = LensOptics()
        with self.assertRaises(ValueError):
            lens.signed_coc_mm(0.0)
        with self.assertRaises(ValueError):
            lens.signed_coc_mm(float("nan"))
        with self.assertRaises(ValueError):
            lens.signed_coc_px(2.0, 0)
        with self.assertRaises(ValueError):
            lens.pdaf_disparity_px(2.0, 480, max_disparity=float("nan"))
        with self.assertRaises(ValueError):
            lens.pdaf_disparity_px(2.0, 480, max_disparity=float("inf"))
        with self.assertRaises(ValueError):
            lens.pdaf_disparity_px(2.0, 480, max_disparity=0.0)


class TestBlurAndConversions(unittest.TestCase):
    def test_blur_invariants_and_tiny_sizes(self):
        # 1x1 and odd sizes
        px = bytearray([10, 20, 30, 200])
        self.assertEqual(box_blur_separable_rgba(px, 1, 1, 3, 2, 1), px)

        # Uniform 7x5 image stays uniform and preserves alpha
        w, h = 7, 5
        uni = bytearray([80, 120, 160, 211] * (w * h))
        blurred = defocus_rgba(uni, w, h, 2, 3, 1, passes=2)
        self.assertEqual(blurred, uni)

        # Zero radius returns exact copy
        self.assertEqual(box_blur_separable_rgba(uni, w, h, 0, 0, 0), uni)

        # Invalid args
        with self.assertRaises(ValueError):
            box_blur_separable_rgba(b"", 0, 4, 1, 1, 1)
        with self.assertRaises(ValueError):
            box_blur_separable_rgba(b"\x00" * 10, 4, 4, 1, 1, 1)
        with self.assertRaises(ValueError):
            defocus_rgba(uni, w, h, 1, 1, 1, passes=0)

    def test_simd_vs_python_parity(self):
        sim = SensorSimulator("M11_LV_60FPS")
        fr = sim.render_scene_rgba(64, 48, focus_distance_m=2.0)
        raw = bytes(fr.rgba)

        # Compare enabled path vs forced pure-Python fallback
        blur_auto = box_blur_separable_rgba(raw, 64, 48, 3, 2, 4)
        y_auto, uv_auto = rgba_to_nv12(raw, 64, 48)
        with mock.patch.dict(os.environ, {"M11LAB_DISABLE_SIMD": "1"}):
            blur_py = box_blur_separable_rgba(raw, 64, 48, 3, 2, 4)
            y_py, uv_py = rgba_to_nv12(raw, 64, 48)

        max_blur_diff = max(abs(a - b) for a, b in zip(blur_auto, blur_py))
        max_y_diff = max(abs(a - b) for a, b in zip(y_auto, y_py))
        max_uv_diff = max(abs(a - b) for a, b in zip(uv_auto, uv_py))
        self.assertLessEqual(max_blur_diff, 1)
        self.assertLessEqual(max_y_diff, 1)
        self.assertLessEqual(max_uv_diff, 1)


class TestSensorSimulator(unittest.TestCase):
    def test_front_infocus_back_optical_cues(self):
        sim = SensorSimulator(
            "M11_LV_60FPS",
            LensOptics(focal_mm=50.0, f_number=1.4, focus_distance_m=2.0, loca_strength=0.6),
        )
        w, h = 160, 120
        f_front = sim.render_scene_nv12(w, h, focus_distance_m=1.1, subject_distance_m=2.0, include_pdaf=True)
        f_focus = sim.render_scene_nv12(w, h, focus_distance_m=2.0, subject_distance_m=2.0, include_pdaf=True)
        f_back = sim.render_scene_nv12(w, h, focus_distance_m=5.0, subject_distance_m=2.0, include_pdaf=True)

        self.assertIsInstance(f_front, SimulatedFrame)
        self.assertLess(f_front.subject_coc_px, -1.0)
        self.assertEqual(f_focus.subject_coc_px, 0.0)
        self.assertGreater(f_back.subject_coc_px, 1.0)

        subj = [o for o in f_focus.objects if o.name == "subject"][0]
        self.assertIsInstance(subj, SceneObject)
        self.assertEqual(len(subj.eye_points), 2)
        sx, sy, sw, sh = subj.bbox

        # 1. Subject sharpness peaks at IN_FOCUS
        sh_front = _roi_tenengrad(f_front.luma, w, h, sx, sy, sw, sh)
        sh_focus = _roi_tenengrad(f_focus.luma, w, h, sx, sy, sw, sh)
        sh_back = _roi_tenengrad(f_back.luma, w, h, sx, sy, sw, sh)
        self.assertGreater(sh_focus, sh_front * 2.5)
        self.assertGreater(sh_focus, sh_back * 2.5)

        # 2. Depth-plane balance: foreground sharper on front-focus, background sharper on back-focus
        fg_front = _roi_tenengrad(f_front.luma, w, h, 4, int(h * 0.68), 32, int(h * 0.30))
        bg_front = _roi_tenengrad(f_front.luma, w, h, 4, 4, 48, int(h * 0.50))
        fg_back = _roi_tenengrad(f_back.luma, w, h, 4, int(h * 0.68), 32, int(h * 0.30))
        bg_back = _roi_tenengrad(f_back.luma, w, h, 4, 4, 48, int(h * 0.50))
        self.assertGreater(fg_front, bg_front)
        self.assertGreater(bg_back, fg_back)

        # 3. LoCA R-vs-G sharpness asymmetry flips sign between front and back focus
        # Use a vertical neutral-contrast crop spanning face + collar pinstripes
        cx0, cy0, cw, ch = sx, sy, sw, min(h - sy, int(sh * 1.45))
        r_f = _roi_tenengrad(bytes(f_front.rgba[0::4]), w, h, cx0, cy0, cw, ch)
        g_f = _roi_tenengrad(bytes(f_front.rgba[1::4]), w, h, cx0, cy0, cw, ch)
        r_b = _roi_tenengrad(bytes(f_back.rgba[0::4]), w, h, cx0, cy0, cw, ch)
        g_b = _roi_tenengrad(bytes(f_back.rgba[1::4]), w, h, cx0, cy0, cw, ch)
        # Front-focused: G blurs wider than R -> R sharper than G (g_f < r_f)
        self.assertLess(g_f, r_f)
        # Back-focused: R blurs wider than G -> G sharper than R (g_b > r_b)
        self.assertGreater(g_b, r_b)

        # 4. PDAF left/right disparity sign matches signed_coc_px
        self.assertIsNotNone(f_front.pdaf_left)
        self.assertIsNotNone(f_front.pdaf_right)
        d_front = _roi_best_shift_1d(f_front.pdaf_left, f_front.pdaf_right, w, h, sx, sy, sw, sh, max_shift=8)
        d_focus = _roi_best_shift_1d(f_focus.pdaf_left, f_focus.pdaf_right, w, h, sx, sy, sw, sh, max_shift=8)
        d_back = _roi_best_shift_1d(f_back.pdaf_left, f_back.pdaf_right, w, h, sx, sy, sw, sh, max_shift=8)
        self.assertLess(d_front, 0)
        self.assertEqual(d_focus, 0)
        self.assertGreater(d_back, 0)

    def test_standalone_pdaf_pair_shift_direction(self):
        sim = SensorSimulator("M11_LV_60FPS")
        # Create a 64x32 luma image with a crisp vertical white stripe at x=32
        w, h = 64, 32
        luma = bytearray(w * h)
        for y in range(h):
            for x in range(30, 35):
                luma[y * w + x] = 240

        # Positive signed_coc_px (BACK_FOCUSED) -> right shifted right relative to left (+d)
        left_p, right_p, disp_p = sim.simulate_pdaf_pair(luma, w, h, signed_coc_px=4.0)
        self.assertGreater(disp_p, 0.0)
        self.assertEqual(_roi_best_shift_1d(left_p, right_p, w, h, 16, 4, 32, 24, max_shift=8), round(disp_p))

        # Negative signed_coc_px (FRONT_FOCUSED) -> right shifted left relative to left (-d)
        left_n, right_n, disp_n = sim.simulate_pdaf_pair(luma, w, h, signed_coc_px=-4.0)
        self.assertLess(disp_n, 0.0)
        self.assertEqual(_roi_best_shift_1d(left_n, right_n, w, h, 16, 4, 32, 24, max_shift=8), round(disp_n))

        # Exact zero
        left_z, right_z, disp_z = sim.simulate_pdaf_pair(luma, w, h, signed_coc_px=0.0)
        self.assertEqual(disp_z, 0.0)
        self.assertEqual(left_z, luma)
        self.assertEqual(right_z, luma)

        # Non-finite max_disparity or signed_coc_px must raise ValueError
        with self.assertRaises(ValueError):
            sim.simulate_pdaf_pair(luma, w, h, signed_coc_px=4.0, max_disparity=float("nan"))
        with self.assertRaises(ValueError):
            sim.simulate_pdaf_pair(luma, w, h, signed_coc_px=4.0, max_disparity=float("inf"))
        with self.assertRaises(ValueError):
            sim.simulate_pdaf_pair(luma, w, h, signed_coc_px=float("nan"))
        with self.assertRaises(ValueError):
            sim.simulate_pdaf_pair(luma, w, h, signed_coc_px=float("inf"))

    def test_q2m_monochrome_scene(self):
        sim = SensorSimulator("Q2M_LV_60FPS", LensOptics(focal_mm=28.0, f_number=1.7, focus_distance_m=1.2))
        fr = sim.render_scene_nv12(96, 64, subject_distance_m=2.0)
        self.assertTrue(fr.mode.is_monochrome)
        # Every RGBA pixel must have R == G == B
        for i in range(0, len(fr.rgba), 4):
            self.assertEqual(fr.rgba[i], fr.rgba[i + 1])
            self.assertEqual(fr.rgba[i], fr.rgba[i + 2])
            self.assertEqual(fr.rgba[i + 3], 255)
        # NV12 chroma plane must be strictly neutral 128
        self.assertTrue(all(v == 128 for v in fr.uv_plane))

    def test_edge_cases_and_determinism(self):
        sim = SensorSimulator("M11_LV_60FPS")
        # Tiny 4x4 NV12 and odd 33x25 RGBA
        tiny = sim.render_scene_nv12(4, 4, focus_distance_m=2.0)
        self.assertEqual(len(tiny.rgba), 64)
        self.assertEqual(len(tiny.y_plane), 16)
        self.assertEqual(len(tiny.uv_plane), 8)

        odd = sim.render_scene_rgba(33, 25, subject_center=(0.35, 0.45), include_foreground=False)
        self.assertEqual(len(odd.rgba), 33 * 25 * 4)
        self.assertEqual(len(odd.objects), 2)
        self.assertEqual(len(rgba_to_luma(odd.rgba, 33, 25)), 33 * 25)

        # Odd NV12 rejected
        with self.assertRaises(ValueError):
            sim.render_scene_nv12(33, 24)
        with self.assertRaises(ValueError):
            sim.render_scene_rgba(3, 3)

        # Deterministic noise with seed
        n1 = sim.render_scene_rgba(48, 32, noise_sigma=4.0, seed=123)
        n2 = sim.render_scene_rgba(48, 32, noise_sigma=4.0, seed=123)
        self.assertEqual(n1.rgba, n2.rgba)


class TestFirmwareGroundTruth(unittest.TestCase):
    @unittest.skipUnless(M11_FW.is_file(), "LEICA_M11_2.6.4.FW not present")
    def test_m11_firmware_sensor_strings_and_sdm(self):
        from m11lab.container import decompress
        from m11lab.image import Image

        img = Image(decompress(M11_FW.read_bytes()))
        rtos = img.read(img.find(type=0x01010001))
        for expected in (
            b'D_HW_IMAGE_SENSOR__NAME "SONY_IMX455"',
            b"Still 16 Bit (Sensor Mode 0-a)",
            b"Still 14 Bit (Sensor Mode 0-b)",
            b"Still 12 Bit (Sensor Mode 0-c)",
            b"Still 2 Parallel ADC 14 Bit (Sensor Mode 1-b)",
            b"Liveview hor skipped by 2 12 Bit 60 FPS (Sensor Mode 15-c)",
            b"Liveview Zoom 1 12 Bit 60 FPS (Sensor Mode 9A-c)",
            b"Liveview Zoom 2 12 Bit (Sensor Mode 0-c)",
            b"Optical Liveview 12 Bit 240 FPS (Sensor Mode 27-d)",
            b"Optical Liveview 12 Bit 558 FPS (Sensor Mode 27-d)",
            b"IMG:(sro) (vrb/hrb): disabled --> 60 MPixel!",
            b"IMG:(sro) (vrb/hrb): resolution: 7/9 --> 36 MPixel",
            b"IMG:(sro) (vrb/hrb): resolution: 5/9 --> 18 MPixel",
            b"IMG:(sro) pdaf disabled!",
            b"img_sensor_if_rolling_shutter_set_pdaf_exposure_time - function not supported",
            b"Focus Peaking",
            b"START_FOCUS_AID",
        ):
            self.assertIn(expected, rtos)

        sdm = img.read(img.find(name="img/data/default_sdm.bin"))
        self.assertEqual(sdm[:4], b"SDMS")
        self.assertIn(b"All Pixel Readout 14 Bit", sdm)
        self.assertIn(b"Ver. 3/3 Binning, Hor. 3 Weighted Binning", sdm)

    @unittest.skipUnless(Q2M_FW.is_file(), "Q2M__510.lfu not present")
    def test_q2m_firmware_upd_container_metadata(self):
        raw = Q2M_FW.read_bytes()
        hdr = bytes(b ^ 0xFF for b in raw[:0x1400])
        self.assertEqual(hdr[:4], b"UPD\x00")
        self.assertIn(b"DC1802M", hdr[:0x40])
        self.assertEqual(struct.unpack_from("<I", hdr, 0x1C)[0], 0x05100510)
        self.assertEqual(hdr[0x200:0x205], b"leica")
        for part in (b"program", b"ipu_code", b"koutei_kao", b"hm_d_nw"):
            self.assertIn(part, hdr[0x2E0:0x1400])


if __name__ == "__main__":
    unittest.main()
