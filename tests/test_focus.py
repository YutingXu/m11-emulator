# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for subject detection, front/back-focus assistance, and Live View HUD."""
from __future__ import annotations

import math
import random
import unittest

from m11lab import focus


def _rgba_to_nv12(rgba: bytes | bytearray, w: int, h: int) -> tuple[bytes, bytes]:
    y_out = bytearray(w * h)
    uv_out = bytearray(w * (h // 2))
    for py in range(h):
        for px in range(w):
            off = (py * w + px) * 4
            r, g, b = rgba[off], rgba[off + 1], rgba[off + 2]
            y_out[py * w + px] = max(0, min(255, ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16))
    for py in range(0, h, 2):
        for px in range(0, w, 2):
            off = (py * w + px) * 4
            r, g, b = rgba[off], rgba[off + 1], rgba[off + 2]
            u = max(0, min(255, ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128))
            v = max(0, min(255, ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128))
            uoff = (py // 2) * w + px
            uv_out[uoff] = u
            uv_out[uoff + 1] = v
    return bytes(y_out), bytes(uv_out)


def _make_blank_rgba(w: int, h: int, color: tuple[int, int, int, int] = (0, 0, 0, 255)) -> bytearray:
    return bytearray(bytes(color) * (w * h))


def _draw_filled_ellipse(buf: bytearray, w: int, h: int, cx: float, cy: float,
                         rx: float, ry: float, color: tuple[int, int, int, int]) -> None:
    x0 = max(0, int(cx - rx - 1))
    x1 = min(w, int(cx + rx + 2))
    y0 = max(0, int(cy - ry - 1))
    y1 = min(h, int(cy + ry + 2))
    r, g, b, a = color
    inv_rx2 = 1.0 / max(1.0, rx * rx)
    inv_ry2 = 1.0 / max(1.0, ry * ry)
    for py in range(y0, y1):
        dy2 = (py - cy) * (py - cy) * inv_ry2
        row = py * w * 4
        for px in range(x0, x1):
            dx2 = (px - cx) * (px - cx) * inv_rx2
            if dx2 + dy2 <= 1.0:
                off = row + px * 4
                buf[off] = r
                buf[off + 1] = g
                buf[off + 2] = b
                buf[off + 3] = a


def _draw_rect(buf: bytearray, w: int, h: int, x: int, y: int, rw: int, rh: int,
               color: tuple[int, int, int, int]) -> None:
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + rw)
    y1 = min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        return
    row_px = bytes(color) * (x1 - x0)
    for py in range(y0, y1):
        off = (py * w + x0) * 4
        buf[off : off + len(row_px)] = row_px


def _make_portrait_rgba(w: int = 240, h: int = 160, *,
                        cx: float | None = None, cy: float | None = None,
                        face_rx: float = 28.0, face_ry: float = 36.0,
                        monochrome: bool = False) -> tuple[bytearray, tuple[int, int], tuple[int, int]]:
    """Synthesize a clean portrait head/face with symmetric dark eyes and mouth."""
    if cx is None:
        cx = w * 0.5
    if cy is None:
        cy = h * 0.48
    bg = (48, 48, 48, 255) if monochrome else (44, 58, 72, 255)
    skin = (195, 195, 195, 255) if monochrome else (216, 172, 144, 255)
    hair = (36, 36, 36, 255) if monochrome else (52, 38, 28, 255)
    eye = (22, 22, 22, 255)
    mouth = (95, 95, 95, 255) if monochrome else (142, 72, 68, 255)

    buf = _make_blank_rgba(w, h, bg)
    # Hair cap slightly above head
    _draw_filled_ellipse(buf, w, h, cx, cy - face_ry * 0.25, face_rx * 1.08, face_ry * 0.95, hair)
    # Face oval
    _draw_filled_ellipse(buf, w, h, cx, cy, face_rx, face_ry, skin)
    # Left & right eyes
    lx, ly = int(round(cx - face_rx * 0.42)), int(round(cy - face_ry * 0.14))
    rx_e, ry_e = int(round(cx + face_rx * 0.42)), int(round(cy - face_ry * 0.14))
    _draw_filled_ellipse(buf, w, h, lx, ly, max(2.5, face_rx * 0.16), max(2.0, face_ry * 0.10), eye)
    _draw_filled_ellipse(buf, w, h, rx_e, ry_e, max(2.5, face_rx * 0.16), max(2.0, face_ry * 0.10), eye)
    # Mouth
    _draw_filled_ellipse(buf, w, h, cx, cy + face_ry * 0.44, face_rx * 0.34, max(2.0, face_ry * 0.08), mouth)
    return buf, (lx, ly), (rx_e, ry_e)


def _box_blur_channel_separable(rgba: bytes | bytearray, w: int, h: int,
                                rad_r: int, rad_g: int, rad_b: int) -> bytearray:
    """Simple pure-Python per-channel separable box blur for optical tests."""
    cur = bytearray(rgba)
    for ch, rad in ((0, rad_r), (1, rad_g), (2, rad_b)):
        if rad <= 0:
            continue
        tmp = bytearray(cur)
        # Horizontal pass
        k = 2 * rad + 1
        for py in range(h):
            row = py * w * 4 + ch
            for px in range(w):
                acc = 0
                for d in range(-rad, rad + 1):
                    sx = max(0, min(w - 1, px + d))
                    acc += cur[row + sx * 4]
                tmp[row + px * 4] = acc // k
        # Vertical pass
        for py in range(h):
            dst_row = py * w * 4 + ch
            for px in range(w):
                acc = 0
                for d in range(-rad, rad + 1):
                    sy = max(0, min(h - 1, py + d))
                    acc += tmp[sy * w * 4 + px * 4 + ch]
                cur[dst_row + px * 4] = acc // k
    return cur


def _shift_luma_subpixel_x(luma: bytes, w: int, h: int, shift_x: float) -> bytes:
    """Shift a luma image horizontally so ``out[x + shift_x] == luma[x]`` (bilinear)."""
    out = bytearray(w * h)
    for py in range(h):
        row = py * w
        for px in range(w):
            sx = px - shift_x
            x0 = int(math.floor(sx))
            frac = sx - x0
            c0 = max(0, min(w - 1, x0))
            c1 = max(0, min(w - 1, x0 + 1))
            val = luma[row + c0] * (1.0 - frac) + luma[row + c1] * frac
            out[row + px] = max(0, min(255, int(round(val))))
    return bytes(out)


def _make_checker_patch(buf: bytearray, w: int, h: int, x0: int, y0: int,
                        rw: int, rh: int, cell: int = 6,
                        lo: int = 25, hi: int = 235) -> None:
    for py in range(max(0, y0), min(h, y0 + rh)):
        row = py * w * 4
        for px in range(max(0, x0), min(w, x0 + rw)):
            v = hi if (((px - x0) // cell + (py - y0) // cell) & 1) == 0 else lo
            off = row + px * 4
            buf[off] = v
            buf[off + 1] = v
            buf[off + 2] = v
            buf[off + 3] = 255


class SubjectDetectorTests(unittest.TestCase):
    def test_detects_color_portrait_face_and_eyes(self):
        w, h = 240, 160
        img, left_eye, right_eye = _make_portrait_rgba(w, h)
        det = focus.SubjectDetector(use_tracker=False)
        subjects = det.detect(img, w, h)
        self.assertTrue(len(subjects) >= 1)
        faces = [s for s in subjects if s.kind == "face"]
        eyes = [s for s in subjects if s.kind == "eye"]
        self.assertTrue(faces, f"expected face detection, got {subjects}")
        self.assertTrue(eyes, f"expected eye detection, got {subjects}")
        f0 = faces[0]
        bx, by, bw, bh = f0.bbox
        # Face bbox should contain both synthetic eyes
        self.assertTrue(bx <= left_eye[0] <= bx + bw)
        self.assertTrue(by <= left_eye[1] <= by + bh)
        self.assertTrue(bx <= right_eye[0] <= bx + bw)
        self.assertGreater(f0.confidence, 0.45)

    def test_detects_monochrome_portrait_face(self):
        w, h = 240, 160
        img, left_eye, _ = _make_portrait_rgba(w, h, monochrome=True)
        det = focus.SubjectDetector(use_tracker=False)
        subjects = det.detect(img, w, h)
        faces = [s for s in subjects if s.kind == "face"]
        self.assertTrue(faces, f"expected monochrome face detection, got {subjects}")
        bx, by, bw, bh = faces[0].bbox
        self.assertTrue(bx <= left_eye[0] <= bx + bw)
        self.assertTrue(by <= left_eye[1] <= by + bh)

    def test_detects_off_center_salient_subject_and_nv12(self):
        w, h = 240, 160
        img = _make_blank_rgba(w, h, (32, 36, 40, 255))
        # High-contrast textured object clearly off-center in bottom-right quadrant
        _make_checker_patch(img, w, h, 155, 88, 56, 48, cell=6)
        det = focus.SubjectDetector(use_tracker=False)
        subjects = det.detect(img, w, h)
        self.assertEqual(len(subjects), 1)
        self.assertEqual(subjects[0].kind, "subject")
        tx, ty = subjects[0].target_point
        self.assertGreater(tx, 145)
        self.assertGreater(ty, 80)

        # Same frame via NV12 path
        y_p, uv_p = _rgba_to_nv12(bytes(img), w, h)
        nv12_subjects = det.detect_nv12(y_p, uv_p, w, h)
        self.assertEqual(len(nv12_subjects), 1)
        self.assertGreater(nv12_subjects[0].target_point[0], 145)

    def test_adversarial_blank_uniform_and_pure_noise_return_empty(self):
        w, h = 160, 120
        det = focus.SubjectDetector(use_tracker=False)
        # All black
        self.assertEqual(det.detect(_make_blank_rgba(w, h, (0, 0, 0, 255)), w, h), [])
        # Uniform gray
        self.assertEqual(det.detect(_make_blank_rgba(w, h, (128, 128, 128, 255)), w, h), [])
        # Pure uncorrelated random noise
        rng = random.Random(12345)
        noise = bytearray(w * h * 4)
        for i in range(0, len(noise), 4):
            v = rng.randint(0, 255)
            noise[i] = v
            noise[i + 1] = v
            noise[i + 2] = v
            noise[i + 3] = 255
        self.assertEqual(det.detect(noise, w, h), [])

    def test_subject_tracker_smooths_and_maintains_lock(self):
        tracker = focus.SubjectTracker(smooth_alpha=0.5, max_missed=2)
        d1 = focus.DetectedSubject("face", (100, 60, 40, 50), (120, 80), 0.90)
        r1 = tracker.update([d1])
        self.assertEqual(len(r1), 1)
        tid = r1[0].track_id
        self.assertGreater(tid, 0)
        tracker.lock(tid)

        # Slight jitter -> same track_id and smoothed coordinates
        d2 = focus.DetectedSubject("face", (108, 64, 40, 50), (128, 84), 0.92)
        r2 = tracker.update([d2])
        self.assertEqual(r2[0].track_id, tid)
        self.assertEqual(r2[0].bbox[0], 104)
        self.assertEqual(r2[0].target_point[0], 124)

        # Brief 1-frame dropout -> locked track survives with decayed confidence
        r3 = tracker.update([])
        self.assertEqual(len(r3), 1)
        self.assertEqual(r3[0].track_id, tid)
        self.assertLess(r3[0].confidence, 0.92)

    def test_detects_small_and_large_subjects(self):
        w, h = 240, 160
        det = focus.SubjectDetector(use_tracker=False)

        # Small portrait face (~18% of height)
        small_img, s_le, _ = _make_portrait_rgba(w, h, cx=80.0, cy=72.0, face_rx=14.0, face_ry=18.0)
        s_found = det.detect(small_img, w, h)
        self.assertTrue(len(s_found) >= 1)
        bx, by, bw, bh = s_found[0].bbox
        self.assertTrue(bx - 6 <= s_le[0] <= bx + bw + 6)

        # Large close-up portrait face (~60% of height)
        big_img, b_le, b_re = _make_portrait_rgba(w, h, cx=120.0, cy=80.0, face_rx=42.0, face_ry=52.0)
        b_found = det.detect(big_img, w, h)
        self.assertTrue(any(s.kind == "face" for s in b_found))
        face = next(s for s in b_found if s.kind == "face")
        fx, fy, fw, fh = face.bbox
        self.assertTrue(fx <= b_le[0] <= fx + fw and fx <= b_re[0] <= fx + fw)


class SubjectTrackerTests(unittest.TestCase):
    def test_new_faces_in_one_frame_get_their_own_tracks(self) -> None:
        a = focus.DetectedSubject("face", (100, 100, 100, 112), (140, 140), 0.9)
        b = focus.DetectedSubject("face", (130, 140, 100, 112), (170, 180), 0.8)
        self.assertGreater(focus._bbox_iou(a.bbox, b.bbox), 0.25)
        tracks = focus.SubjectTracker().update([a, b])
        self.assertEqual(len({t.track_id for t in tracks}), 2)


class FocusEstimatorTests(unittest.TestCase):
    def test_pdaf_disparity_front_in_and_back_focus(self):
        w, h = 160, 120
        img = _make_blank_rgba(w, h, (40, 40, 40, 255))
        _make_checker_patch(img, w, h, 44, 28, 72, 64, cell=5)
        base_luma = focus.rgba_to_luma(img, w, h)
        roi = (44, 28, 72, 64)

        # Sub-pixel PDAF shift accuracy: right[x + d] == left[x]
        # FRONT_FOCUSED: d = -3.4 px
        left_f = _shift_luma_subpixel_x(base_luma, w, h, +1.7)
        right_f = _shift_luma_subpixel_x(base_luma, w, h, -1.7)
        assist = focus.FocusAssistant(detector=None)
        res_f = assist.analyze(
            img, w, h, roi=roi, pdaf_left=left_f, pdaf_right=right_f,
            use_dfd=False, use_loca=False, use_depth_plane=False,
        )
        self.assertEqual(res_f.state, focus.FocusState.FRONT_FOCUSED)
        self.assertLess(res_f.defocus_score, -0.3)
        self.assertEqual(res_f.method, "pdaf")
        self.assertIn("FAR", res_f.guidance)
        self.assertAlmostEqual(res_f.cues["pdaf"].raw_value, -3.4, delta=0.45)

        # IN_FOCUS: d = 0.0 px
        res_in = assist.analyze(
            img, w, h, roi=roi, pdaf_left=base_luma, pdaf_right=base_luma,
            use_dfd=False, use_loca=False, use_depth_plane=False,
        )
        self.assertEqual(res_in.state, focus.FocusState.IN_FOCUS)
        self.assertAlmostEqual(res_in.defocus_score, 0.0, delta=0.1)
        self.assertEqual(res_in.guidance, "IN FOCUS")

        # BACK_FOCUSED: d = +4.2 px
        left_b = _shift_luma_subpixel_x(base_luma, w, h, -2.1)
        right_b = _shift_luma_subpixel_x(base_luma, w, h, +2.1)
        res_b = assist.analyze(
            img, w, h, roi=roi, pdaf_left=left_b, pdaf_right=right_b,
            use_dfd=False, use_loca=False, use_depth_plane=False,
        )
        self.assertEqual(res_b.state, focus.FocusState.BACK_FOCUSED)
        self.assertGreater(res_b.defocus_score, 0.3)
        self.assertIn("NEAR", res_b.guidance)
        self.assertAlmostEqual(res_b.cues["pdaf"].raw_value, +4.2, delta=0.45)

    def test_dfd_focus_ring_sweep_front_back_and_peak_crossing(self):
        w, h = 140, 100
        sharp_img = _make_blank_rgba(w, h, (40, 40, 40, 255))
        _make_checker_patch(sharp_img, w, h, 35, 20, 70, 60, cell=5)
        blur_mild = _box_blur_channel_separable(sharp_img, w, h, 1, 1, 1)
        blur_heavy = _box_blur_channel_separable(sharp_img, w, h, 3, 3, 3)
        roi = (35, 20, 70, 60)

        assist = focus.FocusAssistant(detector=None)
        # Frame 1 at 1.2m (very blurred) -> awaiting 2nd frame
        r1 = assist.analyze(
            blur_heavy, w, h, roi=roi, focus_position=1.2,
            use_pdaf=False, use_loca=False, use_depth_plane=False,
        )
        self.assertEqual(r1.state, focus.FocusState.SEARCHING)

        # Frame 2 at 1.6m (sharper as we turned FAR!) -> still FRONT_FOCUSED (keep turning FAR)
        r2 = assist.analyze(
            blur_mild, w, h, roi=roi, focus_position=1.6,
            use_pdaf=False, use_loca=False, use_depth_plane=False,
        )
        self.assertEqual(r2.state, focus.FocusState.FRONT_FOCUSED)
        self.assertLess(r2.defocus_score, -0.2)
        self.assertEqual(r2.method, "dfd_2frame")

        # Frame 3 at 2.0m (peak sharpness)
        r3 = assist.analyze(
            sharp_img, w, h, roi=roi, focus_position=2.0,
            use_pdaf=False, use_loca=False, use_depth_plane=False,
        )
        self.assertGreater(r3.sharpness, r2.sharpness)

        # Frame 4 at 2.6m (overshot peak -> blurrier!) -> BACK_FOCUSED (turn NEAR!)
        r4 = assist.analyze(
            blur_mild, w, h, roi=roi, focus_position=2.6,
            use_pdaf=False, use_loca=False, use_depth_plane=False,
        )
        self.assertEqual(r4.state, focus.FocusState.BACK_FOCUSED)
        self.assertGreater(r4.defocus_score, 0.2)

        # Frame 5 user turns back to 2.0m -> bracketed peak locked as IN_FOCUS!
        r5 = assist.analyze(
            sharp_img, w, h, roi=roi, focus_position=2.0,
            use_pdaf=False, use_loca=False, use_depth_plane=False,
        )
        self.assertEqual(r5.state, focus.FocusState.IN_FOCUS)
        self.assertAlmostEqual(r5.defocus_score, 0.0, delta=0.05)

    def test_single_frame_loca_front_in_and_back_focus(self):
        w, h = 140, 100
        sharp_img = _make_blank_rgba(w, h, (40, 40, 40, 255))
        _make_checker_patch(sharp_img, w, h, 35, 20, 70, 60, cell=6)
        roi = (35, 20, 70, 60)

        # FRONT_FOCUSED (subject behind focal plane): G blurs wider than R -> cool/green-cyan fringe
        front_loca = _box_blur_channel_separable(sharp_img, w, h, rad_r=1, rad_g=3, rad_b=3)
        # BACK_FOCUSED (subject in front of focal plane): R blurs wider than G -> warm/magenta fringe
        back_loca = _box_blur_channel_separable(sharp_img, w, h, rad_r=3, rad_g=1, rad_b=2)

        assist = focus.FocusAssistant(detector=None)
        res_f = assist.analyze(
            front_loca, w, h, roi=roi,
            use_pdaf=False, use_dfd=False, use_loca=True, use_depth_plane=False,
        )
        self.assertEqual(res_f.state, focus.FocusState.FRONT_FOCUSED)
        self.assertLess(res_f.defocus_score, -0.2)
        self.assertEqual(res_f.method, "loca_plane")

        res_in = assist.analyze(
            sharp_img, w, h, roi=roi,
            use_pdaf=False, use_dfd=False, use_loca=True, use_depth_plane=False,
        )
        self.assertEqual(res_in.state, focus.FocusState.IN_FOCUS)

        res_b = assist.analyze(
            back_loca, w, h, roi=roi,
            use_pdaf=False, use_dfd=False, use_loca=True, use_depth_plane=False,
        )
        self.assertEqual(res_b.state, focus.FocusState.BACK_FOCUSED)
        self.assertGreater(res_b.defocus_score, 0.2)

    def test_single_frame_depth_plane_balance_front_in_and_back_focus(self):
        w, h = 200, 150
        subj_roi = (70, 45, 60, 56)

        def build_3plane(fg_blur: int, subj_blur: int, bg_blur: int) -> bytearray:
            # Build 3 distinct depth planes: top background, middle subject, bottom foreground
            bg_layer = _make_blank_rgba(w, h, (50, 50, 50, 255))
            _make_checker_patch(bg_layer, w, h, 10, 4, 180, 34, cell=5)
            if bg_blur:
                bg_layer = _box_blur_channel_separable(bg_layer, w, h, bg_blur, bg_blur, bg_blur)

            subj_layer = _make_blank_rgba(w, h, (50, 50, 50, 255))
            _make_checker_patch(subj_layer, w, h, 70, 45, 60, 56, cell=5)
            if subj_blur:
                subj_layer = _box_blur_channel_separable(subj_layer, w, h, subj_blur, subj_blur, subj_blur)

            fg_layer = _make_blank_rgba(w, h, (50, 50, 50, 255))
            _make_checker_patch(fg_layer, w, h, 10, 108, 180, 36, cell=5)
            if fg_blur:
                fg_layer = _box_blur_channel_separable(fg_layer, w, h, fg_blur, fg_blur, fg_blur)

            # Composite bands cleanly
            out = bytearray(bg_layer)
            out[42 * w * 4 : 104 * w * 4] = subj_layer[42 * w * 4 : 104 * w * 4]
            out[105 * w * 4 : h * w * 4] = fg_layer[105 * w * 4 : h * w * 4]
            return out

        assist = focus.FocusAssistant(detector=None)
        # Foreground sharp, subject & background blurred -> FRONT_FOCUSED
        res_f = assist.analyze(
            build_3plane(fg_blur=0, subj_blur=2, bg_blur=4), w, h, roi=subj_roi,
            use_pdaf=False, use_dfd=False, use_loca=False, use_depth_plane=True,
        )
        self.assertEqual(res_f.state, focus.FocusState.FRONT_FOCUSED)
        self.assertLess(res_f.defocus_score, -0.2)

        # Subject sharp, foreground & background blurred -> IN_FOCUS
        res_in = assist.analyze(
            build_3plane(fg_blur=3, subj_blur=0, bg_blur=3), w, h, roi=subj_roi,
            use_pdaf=False, use_dfd=False, use_loca=False, use_depth_plane=True,
        )
        self.assertEqual(res_in.state, focus.FocusState.IN_FOCUS)

        # Background sharp, subject & foreground blurred -> BACK_FOCUSED
        res_b = assist.analyze(
            build_3plane(fg_blur=4, subj_blur=2, bg_blur=0), w, h, roi=subj_roi,
            use_pdaf=False, use_dfd=False, use_loca=False, use_depth_plane=True,
        )
        self.assertEqual(res_b.state, focus.FocusState.BACK_FOCUSED)
        self.assertGreater(res_b.defocus_score, 0.2)

    def test_adversarial_blank_and_noise_return_searching(self):
        w, h = 120, 90
        assist = focus.FocusAssistant()
        res_black = assist.analyze(_make_blank_rgba(w, h, (0, 0, 0, 255)), w, h)
        self.assertEqual(res_black.state, focus.FocusState.SEARCHING)
        self.assertEqual(res_black.confidence, 0.0)

        rng = random.Random(77)
        noise = bytearray(w * h * 4)
        for i in range(0, len(noise), 4):
            v = rng.randint(0, 255)
            noise[i : i + 4] = bytes((v, v, v, 255))
        res_noise = assist.analyze(noise, w, h)
        self.assertEqual(res_noise.state, focus.FocusState.SEARCHING)

        # Extreme uniform blur without PDAF/DFD/LoCA must NOT falsely claim IN_FOCUS
        sharp = _make_blank_rgba(w, h, (40, 40, 40, 255))
        _make_checker_patch(sharp, w, h, 30, 20, 60, 50, cell=5)
        extreme_blur = _box_blur_channel_separable(sharp, w, h, 6, 6, 6)
        res_blur = assist.analyze(extreme_blur, w, h, roi=(30, 20, 60, 50))
        self.assertNotEqual(res_blur.state, focus.FocusState.IN_FOCUS)

        # Non-finite parameters raise ValueError cleanly
        with self.assertRaises(ValueError):
            focus.FocusAssistant(in_focus_threshold=float("nan"))
        with self.assertRaises(ValueError):
            assist.analyze(sharp, w, h, roi=(30, 20, 60, 50), focus_position=float("nan"))

    def test_dfd_far_to_near_and_swapped_lens_direction(self):
        w, h = 140, 100
        sharp = _make_blank_rgba(w, h, (40, 40, 40, 255))
        _make_checker_patch(sharp, w, h, 35, 20, 70, 60, cell=5)
        mild = _box_blur_channel_separable(sharp, w, h, 1, 1, 1)
        heavy = _box_blur_channel_separable(sharp, w, h, 3, 3, 3)
        roi = (35, 20, 70, 60)

        # Far -> near sweep (3.5m -> 2.7m -> 2.0m -> 1.4m -> 2.0m)
        assist = focus.FocusAssistant(detector=None)
        assist.analyze(heavy, w, h, roi=roi, focus_position=3.5, use_pdaf=False, use_loca=False, use_depth_plane=False)
        r_back = assist.analyze(mild, w, h, roi=roi, focus_position=2.7, use_pdaf=False, use_loca=False, use_depth_plane=False)
        self.assertEqual(r_back.state, focus.FocusState.BACK_FOCUSED)
        assist.analyze(sharp, w, h, roi=roi, focus_position=2.0, use_pdaf=False, use_loca=False, use_depth_plane=False)
        r_front = assist.analyze(mild, w, h, roi=roi, focus_position=1.4, use_pdaf=False, use_loca=False, use_depth_plane=False)
        self.assertEqual(r_front.state, focus.FocusState.FRONT_FOCUSED)
        r_lock = assist.analyze(sharp, w, h, roi=roi, focus_position=2.0, use_pdaf=False, use_loca=False, use_depth_plane=False)
        self.assertEqual(r_lock.state, focus.FocusState.IN_FOCUS)

        # Swapped helicoid direction (larger encoder step = NEARER)
        rev = focus.FocusAssistant(detector=None, dfd_direction=-1)
        rev.analyze(heavy, w, h, roi=roi, focus_position=90.0, use_pdaf=False, use_loca=False, use_depth_plane=False)
        # Moving to step 60 (FARTHER on reversed helicoid) sharpens image -> still FRONT_FOCUSED
        r_rev = rev.analyze(mild, w, h, roi=roi, focus_position=60.0, use_pdaf=False, use_loca=False, use_depth_plane=False)
        self.assertEqual(r_rev.state, focus.FocusState.FRONT_FOCUSED)

    def test_fused_pdaf_and_loca_method_tag(self):
        w, h = 160, 120
        sharp = _make_blank_rgba(w, h, (40, 40, 40, 255))
        _make_checker_patch(sharp, w, h, 44, 28, 72, 64, cell=6)
        front_img = _box_blur_channel_separable(sharp, w, h, rad_r=1, rad_g=3, rad_b=3)
        base_luma = focus.rgba_to_luma(front_img, w, h)
        left = _shift_luma_subpixel_x(base_luma, w, h, +1.5)
        right = _shift_luma_subpixel_x(base_luma, w, h, -1.5)
        assist = focus.FocusAssistant(detector=None)
        res = assist.analyze(
            front_img, w, h, roi=(44, 28, 72, 64),
            pdaf_left=left, pdaf_right=right,
            use_dfd=False, use_loca=True, use_depth_plane=False,
        )
        self.assertEqual(res.state, focus.FocusState.FRONT_FOCUSED)
        self.assertEqual(res.method, "fused")
        self.assertIn("pdaf", res.cues)
        self.assertIn("loca", res.cues)


class FocusHudTests(unittest.TestCase):
    def test_render_focus_hud_all_peaking_colors_loupe_and_non_destructive(self):
        w, h = 320, 220
        img, _, _ = _make_portrait_rgba(w, h)
        orig = bytes(img)
        assist = focus.FocusAssistant()
        assess = assist.analyze(img, w, h)

        for color in ("red", "yellow", "blue", "white", "none", None):
            out = focus.render_focus_hud(
                orig, w, h, assess,
                peaking_color=color,
                loupe_zoom=2,
                show_loupe=True,
                sensor_mode_label="M11 60MP LV",
            )
            self.assertIsInstance(out, bytearray)
            self.assertEqual(len(out), len(orig))
            self.assertNotEqual(bytes(out), orig)

        # In-place mutation works on bytearray
        mut = bytearray(orig)
        ret = focus.render_focus_hud(mut, w, h, assess, peaking_color="red", in_place=True)
        self.assertIs(ret, mut)
        self.assertNotEqual(bytes(mut), orig)

        # Invalid peaking color raises ValueError
        with self.assertRaises(ValueError):
            focus.render_focus_hud(orig, w, h, assess, peaking_color="ultraviolet")

        # Tiny frame doesn't crash
        tiny = _make_blank_rgba(12, 12, (60, 60, 60, 255))
        tiny_assess = focus.FocusAssessment(
            state=focus.FocusState.SEARCHING, defocus_score=0.0,
            sharpness=0.0, confidence=0.0, method="none",
            guidance=focus.guidance_for_state(focus.FocusState.SEARCHING),
        )
        out_tiny = focus.render_focus_hud(tiny, 12, 12, tiny_assess)
        self.assertEqual(len(out_tiny), 12 * 12 * 4)


class SensorIntegrationTests(unittest.TestCase):
    def test_m11_and_q2m_sensor_simulator_front_in_back(self):
        from m11lab.sensor import LensOptics, SensorSimulator

        optics = LensOptics(focal_mm=50.0, f_number=1.4, focus_distance_m=2.0, loca_strength=0.65)
        for mode_key in ("M11_LV_60FPS", "Q2M_LV_60FPS"):
            sim = SensorSimulator(mode=mode_key, optics=optics)
            for dist_m, expected in (
                (1.3, focus.FocusState.FRONT_FOCUSED),
                (2.0, focus.FocusState.IN_FOCUS),
                (4.5, focus.FocusState.BACK_FOCUSED),
            ):
                fr = sim.render_scene_rgba(360, 240, focus_distance_m=dist_m, include_pdaf=True)
                mf_res = focus.FocusAssistant().analyze(fr.rgba, fr.width, fr.height)
                fused_res = focus.FocusAssistant().analyze_simulated_frame(fr, use_pdaf=True)
                self.assertEqual(mf_res.state, expected, f"{mode_key} MF @ {dist_m}m -> {mf_res}")
                self.assertEqual(fused_res.state, expected, f"{mode_key} fused @ {dist_m}m -> {fused_res}")
                self.assertIsNotNone(mf_res.subject)

    def test_q2m_monochrome_dfd_sweep_locks_peak(self):
        from m11lab.sensor import LensOptics, SensorSimulator

        sim = SensorSimulator(mode="Q2M_LV_60FPS", optics=LensOptics(focal_mm=50.0, f_number=1.4))
        assist = focus.FocusAssistant()
        states = []
        for dist_m in (1.2, 1.6, 2.0, 2.8, 2.0):
            fr = sim.render_scene_rgba(240, 160, focus_distance_m=dist_m)
            res = assist.analyze(
                fr.rgba, fr.width, fr.height,
                focus_position=dist_m,
                use_pdaf=False, use_dfd=True, use_loca=False, use_depth_plane=False,
            )
            states.append(res.state)
        self.assertEqual(states[1], focus.FocusState.FRONT_FOCUSED)
        self.assertEqual(states[3], focus.FocusState.BACK_FOCUSED)
        self.assertEqual(states[4], focus.FocusState.IN_FOCUS)


if __name__ == "__main__":
    unittest.main()
