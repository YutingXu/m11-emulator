# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Subject detection, front/back-focus assistance, and Leica-style Live View HUD.

Pure-Python + optional ARM64 NEON/AVX2 SIMD (via ``m11lab._simd``) vision
pipeline with zero external dependencies beyond the standard library:

- **Subject Detection** (``SubjectDetector``, ``DetectedSubject``,
  ``SubjectTracker``): deterministic multi-scale face/head/eye-pair detector
  using integral-image Haar-like eye/brow/cheek/mouth contrast symmetry +
  skin-tone chrominance weighting (with monochrome fallback), salient
  foreground subject fallback, and temporal IoU + EMA target tracking.
- **Front/Back-Focus Assistant** (``FocusAssistant``, ``FocusAssessment``,
  ``FocusState``): combines all three complementary physics estimators:
  1. **PDAF Dual-Pixel / Split-Aperture Disparity** (1D sub-pixel ZNCC
     cross-correlation between ``pdaf_left`` and ``pdaf_right`` inside the
     subject ROI).
  2. **Multi-Frame / Focus-Ring DFD** (tracks ``(focus_position, sharpness)``
     across frames to estimate focus direction and bracket peak focus).
  3. **Single-Frame Manual-Focus M11 Cue** (Longitudinal Chromatic Aberration
     R/G edge-width asymmetry + foreground/subject/background depth-plane
     sharpness balance).
- **Live View Focus HUD** (``render_focus_hud``): overlays Sobel focus peaking
  (red/yellow/blue/white), state-colored subject box + eye crosshair, Leica-style
  front/in/back indicator bar, directional ring guidance, sharpness meter,
  sensor mode badge, and an optional 2x/4x magnified focus loupe inset.

Sign convention shared with ``m11lab.sensor`` and ``m11lab._simd``:
- ``defocus_score < 0`` -> ``FRONT_FOCUSED`` (focal plane closer than subject ->
  turn focus ring **FAR / infinity**).
- ``defocus_score == 0`` -> ``IN_FOCUS``.
- ``defocus_score > 0`` -> ``BACK_FOCUSED`` (focal plane farther than subject ->
  turn focus ring **NEAR / close**).
"""
from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

from . import _simd


# ---------------------------------------------------------------------------
# Optional SIMD dispatch (transparent fallback to pure Python)
# ---------------------------------------------------------------------------

def _get_simd():
    """Return the ``m11lab._simd`` module if compiled and enabled, else ``None``."""
    return _simd if _simd.available() else None


# ---------------------------------------------------------------------------
# Frame validation and low-level vision kernels (SIMD + pure-Python fallback)
# ---------------------------------------------------------------------------

def validate_rgba(rgba: bytes | bytearray | memoryview, width: int, height: int) -> None:
    """Validate RGBA buffer dimensions and length."""
    if isinstance(width, bool) or isinstance(height, bool) or width < 1 or height < 1:
        raise ValueError(f"RGBA dimensions must be positive integers, got {width}x{height}")
    expected = width * height * 4
    if len(rgba) != expected:
        raise ValueError(f"RGBA buffer length {len(rgba)} != expected {expected} ({width}x{height}x4)")


def validate_luma(luma: bytes | bytearray | memoryview, width: int, height: int) -> None:
    """Validate 8-bit luma plane dimensions and length."""
    if isinstance(width, bool) or isinstance(height, bool) or width < 1 or height < 1:
        raise ValueError(f"luma dimensions must be positive integers, got {width}x{height}")
    expected = width * height
    if len(luma) != expected:
        raise ValueError(f"luma buffer length {len(luma)} != expected {expected} ({width}x{height})")


def rgba_to_luma(rgba: bytes | bytearray | memoryview, width: int, height: int) -> bytes:
    """Convert tightly packed RGBA8888 to BT.601 8-bit luma ``(77*R+150*G+29*B)>>8``."""
    validate_rgba(rgba, width, height)
    simd = _get_simd()
    if simd is not None and hasattr(simd, "rgba_to_luma_simd"):
        return bytes(simd.rgba_to_luma_simd(rgba, width, height))
    buf = bytes(rgba) if isinstance(rgba, memoryview) else rgba
    r = buf[0::4]
    g = buf[1::4]
    b = buf[2::4]
    return bytes(((77 * rv + 150 * gv + 29 * bv) >> 8) for rv, gv, bv in zip(r, g, b))


def nv12_to_rgba_frame(y_plane: bytes | bytearray, uv_plane: bytes | bytearray,
                       width: int, height: int) -> bytes:
    """Convert NV12 ``(y_plane, uv_plane)`` to tightly packed RGBA8888."""
    from .lut import nv12_to_rgba
    return bytes(nv12_to_rgba(y_plane, uv_plane, width, height))


def integral_image_u32(luma: bytes | bytearray, width: int, height: int):
    """Compute a ``(width+1) x (height+1)`` uint32 summed-area table."""
    validate_luma(luma, width, height)
    simd = _get_simd()
    if simd is not None and hasattr(simd, "integral_image_u32"):
        return simd.integral_image_u32(luma, width, height)

    stride = width + 1
    ii = array("I", [0]) * (stride * (height + 1))
    for py in range(height):
        src_off = py * width
        row_off = (py + 1) * stride
        prev_off = py * stride
        row_sum = 0
        for px in range(width):
            row_sum += luma[src_off + px]
            ii[row_off + px + 1] = ii[prev_off + px + 1] + row_sum
    return memoryview(ii)


def _rect_sum(ii, stride: int, x0: int, y0: int, x1: int, y1: int) -> int:
    """O(1) rectangle sum on ``[x0, x1) x [y0, y1)`` from integral image ``ii``."""
    if x1 <= x0 or y1 <= y0:
        return 0
    return ii[y1 * stride + x1] - ii[y0 * stride + x1] - ii[y1 * stride + x0] + ii[y0 * stride + x0]


def _clamp_roi(w: int, h: int, x: int, y: int, rw: int, rh: int, *, interior: bool = False) -> tuple[int, int, int, int]:
    lo_x = 1 if interior else 0
    lo_y = 1 if interior else 0
    hi_x = (w - 1) if interior else w
    hi_y = (h - 1) if interior else h
    x0 = max(lo_x, int(x))
    y0 = max(lo_y, int(y))
    x1 = min(hi_x, int(x + rw))
    y1 = min(hi_y, int(y + rh))
    return x0, y0, x1, y1


def sharpness_metrics_roi(luma: bytes | bytearray, width: int, height: int,
                          x: int, y: int, rw: int, rh: int) -> tuple[float, float]:
    """Compute ``(tenengrad_energy, laplacian_variance)`` over an ROI.

    Uses ``m11lab._simd.sharpness_metrics_roi`` when available, otherwise an
    equivalent pure-Python implementation over interior pixels.
    """
    validate_luma(luma, width, height)
    simd = _get_simd()
    if simd is not None and hasattr(simd, "sharpness_metrics_roi"):
        return simd.sharpness_metrics_roi(luma, width, height, x, y, rw, rh)

    x0, y0, x1, y1 = _clamp_roi(width, height, x, y, rw, rh, interior=True)
    if x1 <= x0 or y1 <= y0:
        return (0.0, 0.0)

    tenengrad_sum = 0.0
    lap_sum = 0.0
    lap_sq_sum = 0.0
    count = (x1 - x0) * (y1 - y0)

    for py in range(y0, y1):
        r_up = (py - 1) * width
        r_mid = py * width
        r_dn = (py + 1) * width
        for px in range(x0, x1):
            tl = luma[r_up + px - 1]
            tc = luma[r_up + px]
            tr = luma[r_up + px + 1]
            ml = luma[r_mid + px - 1]
            mc = luma[r_mid + px]
            mr = luma[r_mid + px + 1]
            bl = luma[r_dn + px - 1]
            bc = luma[r_dn + px]
            br = luma[r_dn + px + 1]

            gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl)
            gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr)
            tenengrad_sum += gx * gx + gy * gy

            lap = (tc + bc + ml + mr) - 4 * mc
            lap_sum += lap
            lap_sq_sum += lap * lap

    tenengrad = tenengrad_sum / count
    lap_mean = lap_sum / count
    lap_var = max(0.0, (lap_sq_sum / count) - lap_mean * lap_mean)
    return (tenengrad, lap_var)


def _luma_variance_roi(luma: bytes | bytearray, width: int, height: int,
                       x: int, y: int, rw: int, rh: int) -> float:
    simd = _get_simd()
    if simd is not None and hasattr(simd, "luma_variance_roi_simd"):
        return simd.luma_variance_roi_simd(luma, width, height, x, y, rw, rh)
    x0, y0, x1, y1 = _clamp_roi(width, height, x, y, rw, rh, interior=False)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    s = 0.0
    s2 = 0.0
    n = (x1 - x0) * (y1 - y0)
    for py in range(y0, y1):
        row = py * width
        for px in range(x0, x1):
            v = luma[row + px]
            s += v
            s2 += v * v
    mean = s / n
    return max(0.0, (s2 / n) - mean * mean)


def ncc_disparity_1d(left_luma: bytes | bytearray, right_luma: bytes | bytearray,
                     width: int, height: int,
                     x: int, y: int, rw: int, rh: int,
                     max_shift: int = 16) -> tuple[float, float]:
    """1D horizontal ZNCC disparity between ``left_luma`` and ``right_luma``.

    Returns ``(signed_disparity_px, confidence)`` where positive disparity means
    ``right[x + d]`` matches ``left[x]`` (``< 0`` front-focused, ``> 0`` back-focused).
    """
    validate_luma(left_luma, width, height)
    validate_luma(right_luma, width, height)
    if max_shift < 0:
        raise ValueError(f"max_shift must be >= 0, got {max_shift}")
    return _simd.ncc_disparity_1d(left_luma, right_luma, width, height, x, y, rw, rh, max_shift)


def loca_fringe_metrics(rgba: bytes | bytearray, width: int, height: int,
                        x: int, y: int, rw: int, rh: int) -> tuple[float, float]:
    """Scale- & color-invariant Longitudinal Chromatic Aberration (LoCA) metric.

    Returns ``(loca_score, edge_strength)`` where:
    - ``loca_score = (S_g - S_r) / (S_g + S_r + 1e-6)`` in ``[-1.0, +1.0]``
      with ``S_c = tenengrad_c / var_c``.
    - ``< 0`` when G blurs wider than R (green/cyan fringe -> FRONT_FOCUSED).
    - ``> 0`` when R blurs wider than G (warm/magenta fringe -> BACK_FOCUSED).
    - ``0.0`` when in focus, flat, or monochrome.
    """
    validate_rgba(rgba, width, height)
    return _simd.loca_fringe_metrics(rgba, width, height, x, y, rw, rh)


def sobel_focus_peaking_rgba(rgba: bytes | bytearray, width: int, height: int,
                             threshold: int = 48,
                             color_rgba: tuple[int, int, int, int] = (255, 40, 40, 220)) -> bytearray:
    """Highlight crisp in-focus edges via Sobel gradient magnitude peaking."""
    validate_rgba(rgba, width, height)
    simd = _get_simd()
    if simd is not None and hasattr(simd, "sobel_focus_peaking_rgba"):
        return simd.sobel_focus_peaking_rgba(rgba, width, height, int(threshold), color_rgba)

    out = bytearray(rgba)
    if width < 3 or height < 3:
        return out
    luma = rgba_to_luma(rgba, width, height)
    cr, cg, cb, ca = (max(0, min(255, int(c))) for c in color_rgba)
    if ca == 0:
        return out
    inv = 255 - ca
    thr = max(1, int(threshold))

    for py in range(1, height - 1):
        r_up = (py - 1) * width
        r_mid = py * width
        r_dn = (py + 1) * width
        out_row = py * width * 4
        for px in range(1, width - 1):
            tl = luma[r_up + px - 1]
            tc = luma[r_up + px]
            tr = luma[r_up + px + 1]
            ml = luma[r_mid + px - 1]
            mr = luma[r_mid + px + 1]
            bl = luma[r_dn + px - 1]
            bc = luma[r_dn + px]
            br = luma[r_dn + px + 1]

            gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl)
            gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr)
            mag = (abs(gx) + abs(gy)) >> 2
            if mag >= thr:
                off = out_row + px * 4
                out[off] = (cr * ca + out[off] * inv + 127) // 255
                out[off + 1] = (cg * ca + out[off + 1] * inv + 127) // 255
                out[off + 2] = (cb * ca + out[off + 2] * inv + 127) // 255
                out[off + 3] = 255
    return out


# ---------------------------------------------------------------------------
# Subject Detection & Temporal Tracking
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectedSubject:
    """One detected focus target in Live View coordinates."""

    kind: str                               # "eye", "face", or "subject"
    bbox: tuple[int, int, int, int]         # (x, y, w, h) in full-frame pixels
    target_point: tuple[int, int]           # (cx, cy) focus point (e.g. eye or centroid)
    confidence: float                       # 0.0 .. 1.0
    track_id: int = 0
    eyes: tuple[tuple[int, int], ...] = ()


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _downsample_frame(rgba: bytes | bytearray | memoryview, width: int, height: int,
                      max_dim: int = 144) -> tuple[int, int, bytes, bytes, bool]:
    """Downsample RGBA to an analysis grid returning ``(sw, sh, luma, skin, has_chroma)``."""
    simd = _get_simd()
    if simd is not None and hasattr(simd, "downsample_luma_skin_simd"):
        sw, sh, luma_ba, skin_ba, has_chroma = simd.downsample_luma_skin_simd(rgba, width, height, max_dim)
        return sw, sh, bytes(luma_ba), bytes(skin_ba), has_chroma

    scale = max(1, int(math.ceil(max(width, height) / float(max_dim))))
    sw = max(1, width // scale)
    sh = max(1, height // scale)
    luma = bytearray(sw * sh)
    skin = bytearray(sw * sh)
    chroma_sum = 0
    half = scale // 2

    for sy in range(sh):
        fy = min(height - 1, sy * scale + half)
        row_off = fy * width * 4
        dst_row = sy * sw
        for sx in range(sw):
            fx = min(width - 1, sx * scale + half)
            off = row_off + fx * 4
            r = rgba[off]
            g = rgba[off + 1]
            b = rgba[off + 2]
            y = (77 * r + 150 * g + 29 * b) >> 8
            luma[dst_row + sx] = y
            chroma_sum += abs(r - g) + abs(g - b)
            # Broad YCbCr skin-tone chrominance gate (inclusive across skin tones & WB)
            cb = 128 + ((-43 * r - 85 * g + 128 * b) >> 8)
            cr = 128 + ((128 * r - 107 * g - 21 * b) >> 8)
            if 75 <= cb <= 130 and 131 <= cr <= 178 and y >= 35:
                skin[dst_row + sx] = 1

    has_chroma = (chroma_sum / max(1, sw * sh)) >= 4.0
    return sw, sh, bytes(luma), bytes(skin), has_chroma


def _frame_structure_metrics(luma: bytes, sw: int, sh: int) -> tuple[float, float]:
    """Return ``(luma_std, coherence_ratio)`` to reject flat/blank and pure-noise frames."""
    n = sw * sh
    if n < 16:
        return (0.0, 0.0)
    simd = _get_simd()
    if simd is not None and hasattr(simd, "frame_structure_metrics_simd"):
        return simd.frame_structure_metrics_simd(luma, sw, sh)
    s = sum(luma)
    mean = s / n
    var1 = sum((v - mean) * (v - mean) for v in luma) / n
    std1 = math.sqrt(var1)
    if std1 < 3.0:
        return (std1, 0.0)

    # Compare 4x4 block-averaged variance vs pixel variance:
    # Structured images keep most variance (>0.22); pure white noise drops ~1/16 (~0.06).
    bw = sw // 4
    bh = sh // 4
    if bw < 2 or bh < 2:
        return (std1, 1.0)
    bmeans: list[float] = []
    for by in range(bh):
        y0 = by * 4
        for bx in range(bw):
            x0 = bx * 4
            bsum = 0
            for dy in range(4):
                row = (y0 + dy) * sw + x0
                bsum += luma[row] + luma[row + 1] + luma[row + 2] + luma[row + 3]
            bmeans.append(bsum * 0.0625)
    bmean = sum(bmeans) / len(bmeans)
    var4 = sum((v - bmean) * (v - bmean) for v in bmeans) / len(bmeans)
    coherence = var4 / (var1 + 1e-6)
    return (std1, coherence)


class SubjectTracker:
    """Temporal IoU + EMA target tracker with optional target lock."""

    def __init__(self, *, iou_threshold: float = 0.22, smooth_alpha: float = 0.65,
                 max_missed: int = 3):
        self.iou_threshold = iou_threshold
        self.smooth_alpha = max(0.05, min(1.0, smooth_alpha))
        self.max_missed = max(0, int(max_missed))
        self._next_id = 1
        self._tracks: dict[int, dict[str, object]] = {}
        self.locked_track_id: int | None = None

    def reset(self) -> None:
        self._tracks.clear()
        self.locked_track_id = None

    def lock(self, track_id: int | None) -> None:
        self.locked_track_id = track_id

    def update(self, detections: Sequence[DetectedSubject]) -> list[DetectedSubject]:
        matched_tracks: set[int] = set()
        results: list[DetectedSubject] = []

        for det in detections:
            best_tid: int | None = None
            best_score = 0.0
            dx, dy = det.target_point
            dw = max(1, det.bbox[2])
            for tid, tr in self._tracks.items():
                if tid in matched_tracks:
                    continue
                if tr["kind"] != det.kind:
                    continue
                iou = _bbox_iou(tr["bbox"], det.bbox)
                tx, ty = tr["target_point"]
                dist = math.hypot(dx - tx, dy - ty)
                dist_score = max(0.0, 1.0 - dist / (dw * 1.25))
                score = iou * 0.75 + dist_score * 0.25
                if (iou >= self.iou_threshold or dist <= dw * 0.45) and score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is None:
                tid = self._next_id
                self._next_id += 1
                matched_tracks.add(tid)
                sb = det.bbox
                st = det.target_point
                se = det.eyes
            else:
                tid = best_tid
                matched_tracks.add(tid)
                prev = self._tracks[tid]
                a = self.smooth_alpha
                px, py, pw, ph = prev["bbox"]
                nx, ny, nw, nh = det.bbox
                sb = (
                    int(round(a * nx + (1.0 - a) * px)),
                    int(round(a * ny + (1.0 - a) * py)),
                    max(1, int(round(a * nw + (1.0 - a) * pw))),
                    max(1, int(round(a * nh + (1.0 - a) * ph))),
                )
                ptx, pty = prev["target_point"]
                st = (
                    int(round(a * dx + (1.0 - a) * ptx)),
                    int(round(a * dy + (1.0 - a) * pty)),
                )
                se = det.eyes

            updated = DetectedSubject(
                kind=det.kind,
                bbox=sb,
                target_point=st,
                confidence=det.confidence,
                track_id=tid,
                eyes=se,
            )
            self._tracks[tid] = {
                "kind": updated.kind,
                "bbox": updated.bbox,
                "target_point": updated.target_point,
                "confidence": updated.confidence,
                "eyes": updated.eyes,
                "missed": 0,
            }
            results.append(updated)

        # Age unmatched tracks (keep locked track alive briefly across dropouts)
        expired: list[int] = []
        for tid, tr in self._tracks.items():
            if tid in matched_tracks:
                continue
            tr["missed"] = int(tr["missed"]) + 1
            if tr["missed"] > self.max_missed:
                expired.append(tid)
            elif self.locked_track_id == tid:
                decayed = max(0.1, float(tr["confidence"]) * 0.8)
                results.append(DetectedSubject(
                    kind=str(tr["kind"]),
                    bbox=tr["bbox"],
                    target_point=tr["target_point"],
                    confidence=decayed,
                    track_id=tid,
                    eyes=tr["eyes"],
                ))
        for tid in expired:
            self._tracks.pop(tid, None)
            if self.locked_track_id == tid:
                self.locked_track_id = None

        # Prioritize locked track if present, otherwise sort by kind priority & confidence
        kind_rank = {"face": 0, "eye": 1, "subject": 2}
        results.sort(
            key=lambda s: (
                0 if (self.locked_track_id is not None and s.track_id == self.locked_track_id) else 1,
                kind_rank.get(s.kind, 3),
                -s.confidence,
            )
        )
        return results


class SubjectDetector:
    """Fast, deterministic subject detector (face/eye-pair + salient foreground fallback)."""

    def __init__(self, *, use_tracker: bool = True, emit_eye_detections: bool = True,
                 min_confidence: float = 0.25):
        self.emit_eye_detections = emit_eye_detections
        self.min_confidence = min_confidence
        self.tracker = SubjectTracker() if use_tracker else None

    def reset(self) -> None:
        if self.tracker is not None:
            self.tracker.reset()

    def detect_nv12(self, y_plane: bytes | bytearray, uv_plane: bytes | bytearray,
                    width: int, height: int) -> list[DetectedSubject]:
        rgba = nv12_to_rgba_frame(y_plane, uv_plane, width, height)
        return self.detect(rgba, width, height)

    def detect(self, rgba: bytes | bytearray | memoryview, width: int, height: int) -> list[DetectedSubject]:
        """Detect face/eye or salient foreground subjects in an RGBA frame."""
        validate_rgba(rgba, width, height)
        if width < 16 or height < 16:
            return self.tracker.update([]) if self.tracker is not None else []

        sw, sh, luma, skin, has_chroma = _downsample_frame(rgba, width, height, max_dim=144)
        std1, coherence = _frame_structure_metrics(luma, sw, sh)
        if std1 < 3.0 or coherence < 0.16:
            # Flat/black/uniform frame OR pure unstructured random noise
            return self.tracker.update([]) if self.tracker is not None else []

        ii_y = integral_image_u32(luma, sw, sh)
        ii_skin = integral_image_u32(skin, sw, sh) if has_chroma else None
        sx_scale = width / float(sw)
        sy_scale = height / float(sh)

        detections = self._detect_faces(
            luma, ii_y, ii_skin, sw, sh, width, height, sx_scale, sy_scale, has_chroma
        )
        if not detections:
            salient = self._detect_salient_subject(
                luma, sw, sh, width, height, sx_scale, sy_scale, std1, coherence
            )
            if salient is not None:
                detections.append(salient)

        if self.tracker is not None:
            return self.tracker.update(detections)
        return detections

    def _detect_faces(self, luma: bytes, ii_y, ii_skin, sw: int, sh: int,
                      width: int, height: int, sx_scale: float, sy_scale: float,
                      has_chroma: bool) -> list[DetectedSubject]:
        stride = sw + 1
        min_dim = min(sw, sh)
        if min_dim < 20:
            return []

        simd = _get_simd()
        c_cands = (
            simd.detect_face_candidates_simd(luma, ii_y, ii_skin, sw, sh, has_chroma)
            if (simd is not None and hasattr(simd, "detect_face_candidates_simd"))
            else None
        )
        if c_cands is not None:
            raw_candidates: list[tuple[float, int, int, int, int]] = c_cands
        else:
            # Multi-scale face window widths (~14% to ~58% of frame min dimension)
            scales: list[tuple[int, int]] = []
            w_cur = max(12, int(round(min_dim * 0.15)))
            max_w = max(w_cur, int(round(min_dim * 0.58)))
            while w_cur <= max_w:
                h_cur = max(14, int(round(w_cur * 1.12)))
                if h_cur <= sh - 2 and w_cur <= sw - 2:
                    scales.append((w_cur, h_cur))
                w_cur = max(w_cur + 3, int(round(w_cur * 1.22)))

            raw_candidates = []

            def mean_box(ii, x0: int, y0: int, x1: int, y1: int) -> float:
                area = (x1 - x0) * (y1 - y0)
                if area <= 0:
                    return 0.0
                return _rect_sum(ii, stride, x0, y0, x1, y1) / float(area)

            def min_luma_in_box(x0: int, y0: int, x1: int, y1: int) -> float:
                ax0 = max(0, min(sw - 1, x0))
                ay0 = max(0, min(sh - 1, y0))
                ax1 = max(ax0 + 1, min(sw, x1))
                ay1 = max(ay0 + 1, min(sh, y1))
                best = 255
                for py in range(ay0, ay1):
                    row = py * sw
                    v = min(luma[row + ax0 : row + ax1])
                    if v < best:
                        best = v
                return float(best)

            for wf, hf in scales:
                step = max(2, wf // 8)
                # Precompute relative offsets for Haar-like face sub-regions (skin face oval)
                fh_y0, fh_y1 = int(0.06 * hf), max(int(0.22 * hf), int(0.06 * hf) + 1)
                fh_x0, fh_x1 = int(0.20 * wf), max(int(0.80 * wf), int(0.20 * wf) + 1)

                ey_y0, ey_y1 = int(0.20 * hf), max(int(0.48 * hf), int(0.20 * hf) + 1)
                el_x0, el_x1 = int(0.14 * wf), max(int(0.43 * wf), int(0.14 * wf) + 1)
                er_x0, er_x1 = int(0.57 * wf), max(int(0.86 * wf), int(0.57 * wf) + 1)
                br_x0, br_x1 = int(0.43 * wf), max(int(0.57 * wf), int(0.43 * wf) + 1)

                ck_y0, ck_y1 = int(0.50 * hf), max(int(0.68 * hf), int(0.50 * hf) + 1)
                ck_x0, ck_x1 = int(0.16 * wf), max(int(0.84 * wf), int(0.16 * wf) + 1)

                mo_y0, mo_y1 = int(0.66 * hf), max(int(0.86 * hf), int(0.66 * hf) + 1)
                mo_x0, mo_x1 = int(0.26 * wf), max(int(0.74 * wf), int(0.26 * wf) + 1)

                for y in range(1, sh - hf - 1, step):
                    for x in range(1, sw - wf - 1, step):
                        skin_frac = 0.0
                        skin_bg_frac = 0.0
                        if has_chroma and ii_skin is not None:
                            skin_frac = mean_box(ii_skin, x + int(0.15 * wf), y + int(0.12 * hf),
                                                 x + int(0.85 * wf), y + int(0.88 * hf))
                            if skin_frac < 0.42:
                                continue
                            # Both cheeks/sides must carry skin (rejects thin vertical bokeh stripes)
                            skin_l = mean_box(ii_skin, x + int(0.14 * wf), y + ck_y0, x + wf // 2, y + ck_y1)
                            skin_r = mean_box(ii_skin, x + wf // 2, y + ck_y0, x + int(0.86 * wf), y + ck_y1)
                            if skin_l < 0.40 or skin_r < 0.40:
                                continue
                            # Compare face interior skin vs outer ring
                            ox0 = max(0, x - wf // 2)
                            oy0 = max(0, y - hf // 3)
                            ox1 = min(sw, x + wf + wf // 2)
                            oy1 = min(sh, y + hf + hf // 3)
                            outer_area = (ox1 - ox0) * (oy1 - oy0) - wf * hf
                            if outer_area > 0:
                                outer_skin = _rect_sum(ii_skin, stride, ox0, oy0, ox1, oy1) - _rect_sum(
                                    ii_skin, stride, x, y, x + wf, y + hf
                                )
                                skin_bg_frac = outer_skin / float(outer_area)
                            if skin_frac - skin_bg_frac < 0.22:
                                continue

                        fh_m = mean_box(ii_y, x + fh_x0, y + fh_y0, x + fh_x1, y + fh_y1)
                        el_m = mean_box(ii_y, x + el_x0, y + ey_y0, x + el_x1, y + ey_y1)
                        er_m = mean_box(ii_y, x + er_x0, y + ey_y0, x + er_x1, y + ey_y1)
                        br_m = mean_box(ii_y, x + br_x0, y + ey_y0, x + br_x1, y + ey_y1)
                        ck_m = mean_box(ii_y, x + ck_x0, y + ck_y0, x + ck_x1, y + ck_y1)
                        mo_m = mean_box(ii_y, x + mo_x0, y + mo_y0, x + mo_x1, y + mo_y1)

                        eye_avg = 0.5 * (el_m + er_m)
                        surr_avg = max(ck_m, 0.5 * (fh_m + ck_m))
                        el_min = min_luma_in_box(x + el_x0, y + ey_y0, x + el_x1, y + ey_y1)
                        er_min = min_luma_in_box(x + er_x0, y + ey_y0, x + er_x1, y + ey_y1)
                        mo_min = min_luma_in_box(x + mo_x0, y + mo_y0, x + mo_x1, y + mo_y1)

                        # Support BOTH dark-dot eyes (mean darker) AND sclera+iris+brow eyes (local dark minimum)
                        dark_l = max(surr_avg - el_m, 0.42 * (ck_m - el_min))
                        dark_r = max(surr_avg - er_m, 0.42 * (ck_m - er_min))
                        c_eye = min(dark_l, dark_r)
                        if c_eye < 8.0:
                            continue
                        # Nose bridge between eyes should not be darker than the eye pupils
                        if br_m < min(el_min, er_min) + 8.0:
                            continue

                        eye_asym = abs(el_m - er_m)
                        min_asym = abs(el_min - er_min)
                        if eye_asym > 26.0 or min_asym > 36.0:
                            continue

                        # Bilateral cheek symmetry (left vs right cheek should match in a real face)
                        ck_l = mean_box(ii_y, x + int(0.14 * wf), y + ck_y0, x + wf // 2, y + ck_y1)
                        ck_r = mean_box(ii_y, x + wf // 2, y + ck_y0, x + int(0.86 * wf), y + ck_y1)
                        if abs(ck_l - ck_r) > 28.0:
                            continue

                        # Mouth contrast below cheeks
                        c_mo = max(ck_m - mo_m, 0.40 * (ck_m - mo_min))
                        # On monochrome frames, require genuine mouth-band darkness (rejects vertical stripes)
                        # and clear head-vs-surround contrast
                        if not has_chroma:
                            if (ck_m - mo_m) < 4.0 or (br_m - eye_avg) < 3.0:
                                continue
                            ox0 = max(0, x - wf // 3)
                            oy0 = max(0, y - hf // 3)
                            ox1 = min(sw, x + wf + wf // 3)
                            oy1 = min(sh, y + hf + hf // 3)
                            outer_area = (ox1 - ox0) * (oy1 - oy0) - wf * hf
                            if outer_area > 0:
                                outer_y = (
                                    _rect_sum(ii_y, stride, ox0, oy0, ox1, oy1)
                                    - _rect_sum(ii_y, stride, x, y, x + wf, y + hf)
                                ) / float(outer_area)
                                if abs(ck_m - outer_y) < 14.0:
                                    continue

                        contrast_term = min(1.0, c_eye / 42.0)
                        sym_term = max(0.0, 1.0 - (eye_asym + 0.5 * abs(ck_l - ck_r)) / 45.0)
                        mouth_term = max(0.0, min(1.0, c_mo / 26.0))
                        skin_term = max(0.0, min(1.0, (skin_frac - 0.6 * skin_bg_frac) / 0.72)) if has_chroma else 0.55
                        # Mild scale & framing prior (favors well-framed portraits over edge background columns)
                        size_bonus = min(1.0, wf / float(max(12, min_dim * 0.22)))
                        fcx_n = (x + 0.5 * wf - 0.5 * sw) / max(1.0, 0.5 * sw)
                        fcy_n = (y + 0.5 * hf - 0.5 * sh) / max(1.0, 0.5 * sh)
                        frame_prior = math.exp(-0.55 * (fcx_n * fcx_n + fcy_n * fcy_n))

                        score = (
                            0.30 * contrast_term
                            + 0.20 * sym_term
                            + 0.15 * mouth_term
                            + 0.23 * skin_term
                            + 0.05 * size_bonus
                            + 0.07 * frame_prior
                        )
                        if score >= 0.48:
                            raw_candidates.append((score, x, y, wf, hf))

        if not raw_candidates:
            return []

        raw_candidates.sort(key=lambda t: -t[0])
        kept: list[tuple[float, int, int, int, int]] = []
        for cand in raw_candidates:
            _, cx, cy, cw, ch = cand
            if all(_bbox_iou((cx, cy, cw, ch), (kx, ky, kw, kh)) < 0.25 for _, kx, ky, kw, kh in kept):
                kept.append(cand)
                if len(kept) >= 4:
                    break

        out: list[DetectedSubject] = []
        for score, fx, fy, fw, fh in kept:
            # Refine exact left & right eye iris/pupil centers (below brow line)
            el_pt = self._find_darkest_point(
                luma, sw, sh,
                fx + int(0.16 * fw), fy + int(0.24 * fh),
                fx + int(0.44 * fw), fy + int(0.50 * fh),
            )
            er_pt = self._find_darkest_point(
                luma, sw, sh,
                fx + int(0.56 * fw), fy + int(0.24 * fh),
                fx + int(0.84 * fw), fy + int(0.50 * fh),
            )
            # Map back to full-frame pixel coordinates
            bx = max(0, min(width - 1, int(round(fx * sx_scale))))
            by = max(0, min(height - 1, int(round(fy * sy_scale))))
            bw = max(4, min(width - bx, int(round(fw * sx_scale))))
            bh = max(4, min(height - by, int(round(fh * sy_scale))))

            lx = max(bx, min(bx + bw - 1, int(round((el_pt[0] + 0.5) * sx_scale))))
            ly = max(by, min(by + bh - 1, int(round((el_pt[1] + 0.5) * sy_scale))))
            rx = max(bx, min(bx + bw - 1, int(round((er_pt[0] + 0.5) * sx_scale))))
            ry = max(by, min(by + bh - 1, int(round((er_pt[1] + 0.5) * sy_scale))))

            # Prefer the eye closer to frame center (classic mirrorless Eye-AF behavior)
            fcx, fcy = width * 0.5, height * 0.5
            primary_eye = (lx, ly) if math.hypot(lx - fcx, ly - fcy) <= math.hypot(rx - fcx, ry - fcy) else (rx, ry)
            conf = max(self.min_confidence, min(0.99, score))

            out.append(DetectedSubject(
                kind="face",
                bbox=(bx, by, bw, bh),
                target_point=primary_eye,
                confidence=conf,
                eyes=((lx, ly), (rx, ry)),
            ))
            if self.emit_eye_detections:
                ew = max(8, int(round(bw * 0.24)))
                eh = max(6, int(round(bh * 0.16)))
                ex = max(0, min(width - ew, primary_eye[0] - ew // 2))
                ey = max(0, min(height - eh, primary_eye[1] - eh // 2))
                out.append(DetectedSubject(
                    kind="eye",
                    bbox=(ex, ey, ew, eh),
                    target_point=primary_eye,
                    confidence=max(self.min_confidence, min(0.98, conf * 0.96)),
                    eyes=(primary_eye,),
                ))
        return out

    @staticmethod
    def _find_darkest_point(luma: bytes, sw: int, sh: int,
                            x0: int, y0: int, x1: int, y1: int) -> tuple[int, int]:
        x0 = max(1, min(sw - 2, x0))
        y0 = max(1, min(sh - 2, y0))
        x1 = max(x0 + 1, min(sw - 1, x1))
        y1 = max(y0 + 1, min(sh - 1, y1))
        best_val = 1e9
        best_pt = ((x0 + x1) // 2, (y0 + y1) // 2)
        for py in range(y0, y1):
            r_up = (py - 1) * sw
            r_mid = py * sw
            r_dn = (py + 1) * sw
            for px in range(x0, x1):
                # 3x3 smoothed darkness to ignore single-pixel noise
                val = (
                    luma[r_up + px - 1] + luma[r_up + px] + luma[r_up + px + 1]
                    + luma[r_mid + px - 1] + 2 * luma[r_mid + px] + luma[r_mid + px + 1]
                    + luma[r_dn + px - 1] + luma[r_dn + px] + luma[r_dn + px + 1]
                )
                if val < best_val:
                    best_val = val
                    best_pt = (px, py)
        return best_pt

    def _detect_salient_subject(self, luma: bytes, sw: int, sh: int,
                                width: int, height: int,
                                sx_scale: float, sy_scale: float,
                                std1: float, coherence: float) -> DetectedSubject | None:
        """Salient foreground subject fallback using contrast + coarse gradient + gentle center prior."""
        # Estimate border/background luma from outer 2-pixel frame border
        border_vals: list[int] = []
        for px in range(sw):
            border_vals.append(luma[px])
            border_vals.append(luma[(sh - 1) * sw + px])
        for py in range(1, sh - 1):
            border_vals.append(luma[py * sw])
            border_vals.append(luma[py * sw + sw - 1])
        bg_mean = sum(border_vals) / max(1, len(border_vals))

        # 2x2 downsampled saliency map for noise-tolerant, blur-tolerant region clustering
        gw = max(4, sw // 2)
        gh = max(4, sh // 2)
        grid_y = [0.0] * (gw * gh)
        for gy in range(gh):
            y0 = min(sh - 2, gy * 2)
            r0 = y0 * sw
            r1 = (y0 + 1) * sw
            for gx in range(gw):
                x0 = min(sw - 2, gx * 2)
                grid_y[gy * gw + gx] = 0.25 * (
                    luma[r0 + x0] + luma[r0 + x0 + 1] + luma[r1 + x0] + luma[r1 + x0 + 1]
                )

        sal = [0.0] * (gw * gh)
        cx_n = (gw - 1) * 0.5
        cy_n = (gh - 1) * 0.5
        inv_r2 = 1.0 / max(1.0, (cx_n * cx_n + cy_n * cy_n))

        for gy in range(1, gh - 1):
            row = gy * gw
            for gx in range(1, gw - 1):
                c = grid_y[row + gx]
                gx_e = abs(grid_y[row + gx + 1] - grid_y[row + gx - 1])
                gy_e = abs(grid_y[row + gw + gx] - grid_y[row - gw + gx])
                edge = 0.5 * (gx_e + gy_e)
                bg_diff = abs(c - bg_mean)
                # Gentle center prior (0.70 at edges .. 1.0 at center) so off-center subjects win cleanly
                r2 = ((gx - cx_n) ** 2 + (gy - cy_n) ** 2) * inv_r2
                prior = 0.70 + 0.30 * math.exp(-1.2 * r2)
                sal[row + gx] = (0.55 * bg_diff + 0.90 * edge) * prior

        mean_s = sum(sal) / len(sal)
        var_s = sum((v - mean_s) ** 2 for v in sal) / len(sal)
        std_s = math.sqrt(var_s)
        thr = max(10.0, mean_s + 0.85 * std_s)

        active = [v >= thr for v in sal]
        visited = [False] * (gw * gh)
        best_cluster: list[tuple[int, int, float]] = []
        best_weight = 0.0

        for start in range(gw * gh):
            if not active[start] or visited[start]:
                continue
            stack = [start]
            visited[start] = True
            cluster: list[tuple[int, int, float]] = []
            cweight = 0.0
            while stack:
                idx = stack.pop()
                gy, gx = divmod(idx, gw)
                w_val = sal[idx]
                cluster.append((gx, gy, w_val))
                cweight += w_val
                for ny in (gy - 1, gy, gy + 1):
                    if ny < 0 or ny >= gh:
                        continue
                    for nx in (gx - 1, gx, gx + 1):
                        if nx < 0 or nx >= gw:
                            continue
                        nidx = ny * gw + nx
                        if active[nidx] and not visited[nidx]:
                            visited[nidx] = True
                            stack.append(nidx)
            if cweight > best_weight:
                best_weight = cweight
                best_cluster = cluster

        if not best_cluster or len(best_cluster) < 2:
            return None

        xs = [p[0] for p in best_cluster]
        ys = [p[1] for p in best_cluster]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        # Energy-weighted centroid
        wsum = sum(p[2] for p in best_cluster)
        cent_x = sum(p[0] * p[2] for p in best_cluster) / max(1e-6, wsum)
        cent_y = sum(p[1] * p[2] for p in best_cluster) / max(1e-6, wsum)

        # Map 2x2 grid back to full-frame pixel coordinates with small padding
        pad_x = max(2, int(round(width * 0.02)))
        pad_y = max(2, int(round(height * 0.02)))
        gx_scale = width / float(gw)
        gy_scale = height / float(gh)

        bx0 = max(0, int(round(min_x * gx_scale)) - pad_x)
        by0 = max(0, int(round(min_y * gy_scale)) - pad_y)
        bx1 = min(width, int(round((max_x + 1) * gx_scale)) + pad_x)
        by1 = min(height, int(round((max_y + 1) * gy_scale)) + pad_y)
        bw = max(8, bx1 - bx0)
        bh = max(8, by1 - by0)
        tx = max(bx0, min(bx0 + bw - 1, int(round((cent_x + 0.5) * gx_scale))))
        ty = max(by0, min(by0 + bh - 1, int(round((cent_y + 0.5) * gy_scale))))

        peak_sal = max(p[2] for p in best_cluster)
        conf = min(0.95, max(0.20, (peak_sal / 55.0) * min(1.0, coherence * 2.2) * min(1.0, std1 / 20.0)))
        if conf < self.min_confidence:
            return None
        return DetectedSubject(
            kind="subject",
            bbox=(bx0, by0, bw, bh),
            target_point=(tx, ty),
            confidence=conf,
        )


# ---------------------------------------------------------------------------
# Focus Help: Front-Focused vs Back-Focused Estimator
# ---------------------------------------------------------------------------

class FocusState(str, Enum):
    """Focus status reported to the photographer and HUD."""

    IN_FOCUS = "IN_FOCUS"
    FRONT_FOCUSED = "FRONT_FOCUSED"
    BACK_FOCUSED = "BACK_FOCUSED"
    SEARCHING = "SEARCHING"


@dataclass(frozen=True)
class CueBreakdown:
    """Output of one individual focus estimation cue."""

    name: str
    score: float            # signed [-1.0, +1.0]: <0 front, >0 back, 0 in focus
    confidence: float       # 0.0 .. 1.0
    raw_value: float = 0.0  # e.g. disparity px, DFD grad, LoCA score, plane delta
    detail: str = ""


@dataclass(frozen=True)
class FocusAssessment:
    """Complete front/back/in-focus diagnosis for one Live View frame."""

    state: FocusState
    defocus_score: float                    # signed [-1.0, +1.0]
    sharpness: float                        # subject ROI sharpness (higher = sharper)
    confidence: float                       # 0.0 .. 1.0
    method: str                             # "pdaf", "dfd_2frame", "loca_plane", "fused", "none"
    guidance: str                           # human-readable ring direction string
    subject: DetectedSubject | None = None
    roi: tuple[int, int, int, int] = (0, 0, 0, 0)
    cues: Mapping[str, CueBreakdown] = field(default_factory=dict)


def guidance_for_state(state: FocusState) -> str:
    """Return explicit photographer focus-ring guidance text."""
    if state == FocusState.IN_FOCUS:
        return "IN FOCUS"
    if state == FocusState.FRONT_FOCUSED:
        return "FRONT FOCUSED — turn ring FAR (infinity)"
    if state == FocusState.BACK_FOCUSED:
        return "BACK FOCUSED — turn ring NEAR (close)"
    return "SEARCHING — aim at subject or turn focus ring"


class FocusAssistant:
    """Multi-cue front-focus / back-focus / in-focus estimator.

    Fuses all available cues deterministically:
    1. **PDAF Dual-Pixel / Split-Aperture Disparity** (when ``pdaf_left`` and
       ``pdaf_right`` are supplied).
    2. **Multi-Frame / Focus-Ring DFD** (when ``focus_position`` is supplied
       across 2+ frames, e.g. ``focus_distance_m`` or focus-ring step).
    3. **Single-Frame Manual-Focus M11 Cue**:
       - Longitudinal Chromatic Aberration (LoCA) R/G edge-width asymmetry
       - Foreground vs Subject vs Background depth-plane sharpness balance
    """

    def __init__(self, *, detector: SubjectDetector | None = None,
                 in_focus_threshold: float = 0.14,
                 pdaf_scale_px: float = 3.5,
                 pdaf_in_focus_px: float = 0.40,
                 loca_polarity: int = 1,
                 dfd_direction: int = 1,
                 max_dfd_history: int = 16):
        for name, val in (
            ("in_focus_threshold", in_focus_threshold),
            ("pdaf_scale_px", pdaf_scale_px),
            ("pdaf_in_focus_px", pdaf_in_focus_px),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        self.detector = detector if detector is not None else SubjectDetector()
        self.in_focus_threshold = max(0.02, min(0.5, float(in_focus_threshold)))
        self.pdaf_scale_px = max(0.5, float(pdaf_scale_px))
        self.pdaf_in_focus_px = max(0.05, float(pdaf_in_focus_px))
        self.loca_polarity = 1 if loca_polarity >= 0 else -1
        self.dfd_direction = 1 if dfd_direction >= 0 else -1
        self.max_dfd_history = max(2, int(max_dfd_history))
        self._dfd_history: list[tuple[float, float]] = []

    def reset_history(self) -> None:
        """Clear DFD focus-sweep history and subject tracker state."""
        self._dfd_history.clear()
        if self.detector is not None:
            self.detector.reset()

    def analyze_nv12(self, y_plane: bytes | bytearray, uv_plane: bytes | bytearray,
                     width: int, height: int, **kwargs) -> FocusAssessment:
        """Convenience wrapper to analyze an NV12 Live View frame."""
        rgba = nv12_to_rgba_frame(y_plane, uv_plane, width, height)
        return self.analyze(rgba, width, height, luma=y_plane, **kwargs)

    def analyze_simulated_frame(self, frame, *, use_pdaf: bool = True,
                                use_dfd: bool = False, **kwargs) -> FocusAssessment:
        """Analyze a ``m11lab.sensor.SimulatedFrame`` with optional PDAF and DFD."""
        focus_pos = kwargs.pop("focus_position", None)
        if use_dfd and focus_pos is None and getattr(frame, "optics", None) is not None:
            focus_pos = frame.optics.focus_distance_m
        pdaf_l = kwargs.pop("pdaf_left", frame.pdaf_left if use_pdaf else None)
        pdaf_r = kwargs.pop("pdaf_right", frame.pdaf_right if use_pdaf else None)
        return self.analyze(
            frame.rgba, frame.width, frame.height,
            pdaf_left=pdaf_l, pdaf_right=pdaf_r,
            focus_position=focus_pos,
            use_pdaf=use_pdaf, use_dfd=use_dfd,
            **kwargs,
        )

    def analyze(
        self,
        rgba: bytes | bytearray | memoryview,
        width: int,
        height: int,
        *,
        luma: bytes | bytearray | None = None,
        subject: DetectedSubject | None = None,
        roi: tuple[int, int, int, int] | None = None,
        pdaf_left: bytes | bytearray | None = None,
        pdaf_right: bytes | bytearray | None = None,
        focus_position: float | None = None,
        foreground_roi: tuple[int, int, int, int] | None = None,
        background_roi: tuple[int, int, int, int] | None = None,
        use_pdaf: bool = True,
        use_dfd: bool = True,
        use_loca: bool = True,
        use_depth_plane: bool = True,
        max_pdaf_shift: int = 16,
    ) -> FocusAssessment:
        """Analyze one frame and determine IN_FOCUS / FRONT_FOCUSED / BACK_FOCUSED / SEARCHING."""
        validate_rgba(rgba, width, height)
        rgba_bytes = bytes(rgba) if isinstance(rgba, memoryview) else rgba
        if luma is None:
            luma_bytes = rgba_to_luma(rgba_bytes, width, height)
        else:
            validate_luma(luma, width, height)
            luma_bytes = bytes(luma) if isinstance(luma, memoryview) else luma

        # 1. Detect or use supplied subject / ROI
        det_subject = subject
        if det_subject is None and roi is None and self.detector is not None:
            found = self.detector.detect(rgba_bytes, width, height)
            if found:
                # Prefer face or subject box for rich ROI (face already points target_point at eye)
                det_subject = next((s for s in found if s.kind == "face"), found[0])

        if roi is not None:
            rx, ry, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        elif det_subject is not None:
            rx, ry, rw, rh = det_subject.bbox
            if det_subject.kind == "eye":
                # Expand tiny eye box slightly for stable disparity & LoCA statistics
                pad_x = max(8, rw // 2)
                pad_y = max(8, rh // 2)
                rx = max(0, rx - pad_x)
                ry = max(0, ry - pad_y)
                rw = min(width - rx, rw + 2 * pad_x)
                rh = min(height - ry, rh + 2 * pad_y)
        else:
            # Default center AF zone (middle 30% of frame)
            rw = max(8, int(round(width * 0.30)))
            rh = max(8, int(round(height * 0.30)))
            rx = (width - rw) // 2
            ry = (height - rh) // 2

        rx = max(0, min(width - 1, rx))
        ry = max(0, min(height - 1, ry))
        rw = max(1, min(width - rx, rw))
        rh = max(1, min(height - ry, rh))
        active_roi = (rx, ry, rw, rh)

        # 2. Subject ROI sharpness & texture/noise gate
        ten, lap_var = sharpness_metrics_roi(luma_bytes, width, height, rx, ry, rw, rh)
        roi_var = _luma_variance_roi(luma_bytes, width, height, rx, ry, rw, rh)
        sharpness = math.sqrt(ten) + 0.5 * math.sqrt(lap_var)

        # Reject completely flat/black/uniform frames or pure white-noise ROIs
        sw, sh, small_luma, _, has_chroma = _downsample_frame(rgba_bytes, width, height, max_dim=128)
        frame_std, frame_coh = _frame_structure_metrics(small_luma, sw, sh)
        if roi_var < 6.0 or frame_std < 3.0 or frame_coh < 0.16:
            return FocusAssessment(
                state=FocusState.SEARCHING,
                defocus_score=0.0,
                sharpness=0.0,
                confidence=0.0,
                method="none",
                guidance=guidance_for_state(FocusState.SEARCHING),
                subject=det_subject,
                roi=active_roi,
                cues={},
            )

        cues: dict[str, CueBreakdown] = {}

        # 3. Cue 1: PDAF dual-pixel / split-aperture disparity
        if use_pdaf and pdaf_left is not None and pdaf_right is not None:
            cues["pdaf"] = self._estimate_pdaf(
                pdaf_left, pdaf_right, width, height, active_roi, max_pdaf_shift
            )

        # 4. Cue 2: Multi-frame / focus-ring DFD
        if use_dfd and focus_position is not None:
            if isinstance(focus_position, bool) or not math.isfinite(float(focus_position)):
                raise ValueError(f"focus_position must be a finite number, got {focus_position!r}")
            cues["dfd_2frame"] = self._estimate_dfd(float(focus_position), sharpness)

        # 5. Cue 3a: Single-frame LoCA chromatic fringe sign
        if use_loca:
            cues["loca"] = self._estimate_loca(
                rgba_bytes, width, height, active_roi, ten, lap_var, roi_var
            )

        # 6. Cue 3b: Single-frame foreground vs subject vs background depth-plane balance
        if use_depth_plane:
            cues["depth_plane"] = self._estimate_depth_plane(
                luma_bytes, width, height, active_roi, ten, lap_var, roi_var,
                foreground_roi=foreground_roi,
                background_roi=background_roi,
            )

        # 7. Deterministic cue fusion
        return self._fuse_cues(cues, sharpness, det_subject, active_roi)

    def _estimate_pdaf(self, pdaf_left: bytes | bytearray, pdaf_right: bytes | bytearray,
                       width: int, height: int, roi: tuple[int, int, int, int],
                       max_shift: int) -> CueBreakdown:
        rx, ry, rw, rh = roi
        disp, corr = ncc_disparity_1d(pdaf_left, pdaf_right, width, height, rx, ry, rw, rh, max_shift)
        if corr < 0.25:
            return CueBreakdown("pdaf", 0.0, 0.0, disp, f"low corr={corr:.2f}")

        if abs(disp) <= self.pdaf_in_focus_px:
            score = (disp / self.pdaf_in_focus_px) * (self.in_focus_threshold * 0.5)
        else:
            score = math.tanh(disp / self.pdaf_scale_px)
        conf = max(0.0, min(1.0, (corr - 0.15) / 0.75))
        return CueBreakdown(
            "pdaf",
            max(-1.0, min(1.0, score)),
            conf,
            disp,
            f"disp={disp:+.2f}px corr={corr:.2f}",
        )

    def _estimate_dfd(self, focus_position: float, sharpness: float) -> CueBreakdown:
        # Normalize position so larger effective pos always means FARTHER (toward infinity)
        eff_pos = focus_position * self.dfd_direction
        # Record sample; if same focus position repeated, smooth sharpness
        if self._dfd_history and abs(self._dfd_history[-1][0] - eff_pos) < 1e-9:
            prev_p, prev_s = self._dfd_history[-1]
            self._dfd_history[-1] = (prev_p, 0.5 * (prev_s + sharpness))
        else:
            self._dfd_history.append((eff_pos, sharpness))
            if len(self._dfd_history) > self.max_dfd_history:
                self._dfd_history = self._dfd_history[-self.max_dfd_history:]

        if len(self._dfd_history) < 2:
            return CueBreakdown("dfd_2frame", 0.0, 0.0, 0.0, "awaiting 2nd focus step")

        # Check if we have bracketed a focus peak across visited positions
        best_p, best_s = max(self._dfd_history, key=lambda kv: kv[1])
        has_nearer_lower = any(p < best_p - 1e-6 and s < best_s * 0.94 for p, s in self._dfd_history)
        has_farther_lower = any(p > best_p + 1e-6 and s < best_s * 0.94 for p, s in self._dfd_history)

        if has_nearer_lower and has_farther_lower:
            # Peak is bracketed! Compare current position against peak position
            if sharpness >= best_s * 0.93 or abs(eff_pos - best_p) < 1e-6:
                return CueBreakdown(
                    "dfd_2frame", 0.0, 0.92, 0.0,
                    f"peak locked at pos={best_p * self.dfd_direction:.3g} (S={sharpness:.1f})",
                )
            rel_drop = max(0.0, min(1.0, (best_s - sharpness) / max(best_s, 1e-6)))
            sign = -1.0 if eff_pos < best_p else 1.0
            score = sign * max(0.25, min(1.0, rel_drop * 1.6))
            return CueBreakdown(
                "dfd_2frame", score, min(0.95, 0.55 + 0.45 * rel_drop),
                eff_pos - best_p,
                f"peak@{best_p * self.dfd_direction:.3g}, cur@{focus_position:.3g} (drop={rel_drop:.0%})",
            )

        # Standard 2-frame sharpness gradient d(sharpness)/d(focus_position)
        p0, s0 = self._dfd_history[-2]
        p1, s1 = self._dfd_history[-1]
        dp = p1 - p0
        if abs(dp) < 1e-9:
            return CueBreakdown("dfd_2frame", 0.0, 0.0, 0.0, "stationary focus ring")

        ds = s1 - s0
        rel_ds = ds / max(s0, s1, 1e-6)
        grad = ds / dp

        if abs(rel_ds) < 0.025:
            # Tiny sharpness change across step -> near flat peak or low sensitivity
            return CueBreakdown(
                "dfd_2frame", 0.0, 0.0,
                grad, f"flat grad rel_ds={rel_ds:+.3f}",
            )

        # grad > 0 (sharpness grows as focus moves FAR) => still FRONT_FOCUSED (< 0)
        # grad < 0 (sharpness drops as focus moves FAR) => BACK_FOCUSED (> 0)
        direction = -1.0 if grad > 0.0 else 1.0
        mag = max(0.28, min(1.0, abs(rel_ds) * 2.2))
        conf = max(0.35, min(0.90, abs(rel_ds) * 3.0))
        return CueBreakdown(
            "dfd_2frame", direction * mag, conf, grad,
            f"dp={dp:+.3g} rel_ds={rel_ds:+.2f}",
        )

    def _estimate_loca(self, rgba: bytes | bytearray, width: int, height: int,
                       roi: tuple[int, int, int, int],
                       subj_ten: float, subj_lap: float, subj_var: float) -> CueBreakdown:
        rx, ry, rw, rh = roi
        raw_loca, edge_str = loca_fringe_metrics(rgba, width, height, rx, ry, rw, rh)
        if edge_str < 6.0:
            return CueBreakdown("loca", 0.0, 0.0, raw_loca, f"weak edges={edge_str:.1f}")

        signed = raw_loca * self.loca_polarity
        abs_loca = abs(signed)
        edge_factor = min(1.0, edge_str / 30.0)
        crispness = math.sqrt(subj_lap / (subj_var + 25.0)) * math.sqrt(math.sqrt(subj_ten) + 1.0)

        if abs_loca < 0.04:
            # Symmetrical R & G edges only indicate IN_FOCUS when edges are genuinely crisp
            # (prevents blurry monochrome / achromatic scenes from falsely reporting IN_FOCUS).
            if crispness >= 5.0:
                conf = min(0.65, 0.38 + 0.04 * (crispness - 5.0)) * edge_factor
            else:
                conf = 0.0
            return CueBreakdown(
                "loca", signed * 1.5, conf, raw_loca,
                f"in-focus/neutral loca={raw_loca:+.3f} crisp={crispness:.1f}",
            )

        # Map LoCA asymmetry smoothly into [-1, +1]; confidence ramps smoothly above deadband
        # so tiny intrinsic color-albedo offsets (~0.07 on sharp portraits) yield to crisp depth_plane.
        score = math.tanh(signed * 5.0)
        conf = max(0.14, min(0.92, ((abs_loca - 0.08) / 0.17) * edge_factor))
        return CueBreakdown(
            "loca",
            max(-1.0, min(1.0, score)),
            conf,
            raw_loca,
            f"loca={raw_loca:+.3f} edge={edge_str:.1f}",
        )

    @staticmethod
    def _plane_crispness(ten: float, lap: float, var: float) -> float:
        """Monotonic blur-sensitive plane sharpness combining Laplacian-to-variance and Tenengrad."""
        return math.sqrt(lap / (var + 25.0)) * math.sqrt(math.sqrt(ten) + 1.0)

    def _estimate_depth_plane(
        self,
        luma: bytes | bytearray,
        width: int,
        height: int,
        subj_roi: tuple[int, int, int, int],
        subj_ten: float,
        subj_lap: float,
        subj_var: float,
        *,
        foreground_roi: tuple[int, int, int, int] | None = None,
        background_roi: tuple[int, int, int, int] | None = None,
    ) -> CueBreakdown:
        """Compare blur-sensitive crispness across foreground, subject, and background planes."""
        s_subj = self._plane_crispness(subj_ten, subj_lap, subj_var)
        sx, sy, sw_r, sh_r = subj_roi

        def region_norm_sharpness(box: tuple[int, int, int, int]) -> float | None:
            bx, by, bw, bh = box
            if bw < 6 or bh < 6:
                return None
            v = _luma_variance_roi(luma, width, height, bx, by, bw, bh)
            if v < 16.0:
                return None
            ten, lap = sharpness_metrics_roi(luma, width, height, bx, by, bw, bh)
            return self._plane_crispness(ten, lap, v)

        if foreground_roi is not None:
            s_fg = region_norm_sharpness(foreground_roi)
        else:
            # Sample foreground tiles in lower band & lower flanks outside subject bbox
            fg_scores: list[float] = []
            # Lower band below subject (or bottom 28% of frame)
            fg_y0 = max(int(height * 0.68), min(height - 12, sy + sh_r + 2))
            if height - fg_y0 >= 8:
                tile_w = max(12, width // 4)
                for tx in range(0, width - 8, tile_w):
                    sc = region_norm_sharpness((tx, fg_y0, min(tile_w, width - tx), height - fg_y0))
                    if sc is not None:
                        fg_scores.append(sc)
            # Lower-left and lower-right flanking zones (common foreground prop placement)
            flank_y0 = int(height * 0.52)
            flank_h = height - flank_y0
            if sx >= 16 and flank_h >= 12:
                sc = region_norm_sharpness((0, flank_y0, sx - 2, flank_h))
                if sc is not None:
                    fg_scores.append(sc)
            rx_end = sx + sw_r + 2
            if width - rx_end >= 16 and flank_h >= 12:
                sc = region_norm_sharpness((rx_end, flank_y0, width - rx_end, flank_h))
                if sc is not None:
                    fg_scores.append(sc)
            s_fg = max(fg_scores) if fg_scores else None

        if background_roi is not None:
            s_bg = region_norm_sharpness(background_roi)
        else:
            # Sample background tiles in upper band & upper flanks outside subject bbox
            bg_scores: list[float] = []
            bg_y1 = min(int(height * 0.34), max(12, sy - 2))
            if bg_y1 >= 8:
                tile_w = max(12, width // 4)
                for tx in range(0, width - 8, tile_w):
                    sc = region_norm_sharpness((tx, 0, min(tile_w, width - tx), bg_y1))
                    if sc is not None:
                        bg_scores.append(sc)
            flank_h_top = int(height * 0.50)
            if sx >= 16 and flank_h_top >= 12:
                sc = region_norm_sharpness((0, 0, sx - 2, flank_h_top))
                if sc is not None:
                    bg_scores.append(sc)
            rx_end = sx + sw_r + 2
            if width - rx_end >= 16 and flank_h_top >= 12:
                sc = region_norm_sharpness((rx_end, 0, width - rx_end, flank_h_top))
                if sc is not None:
                    bg_scores.append(sc)
            s_bg = max(bg_scores) if bg_scores else None

        if s_fg is None and s_bg is None:
            # No textured foreground or background reference planes; only check if subject is genuinely crisp
            if s_subj >= 4.5:
                return CueBreakdown("depth_plane", 0.0, 0.45, 0.0, f"crisp subject S={s_subj:.2f}")
            return CueBreakdown("depth_plane", 0.0, 0.0, 0.0, "no fg/bg texture")

        fg_v = s_fg if s_fg is not None else 0.0
        bg_v = s_bg if s_bg is not None else 0.0
        best_other = max(fg_v, bg_v)

        # Subject is the sharpest plane and genuinely crisp -> IN_FOCUS!
        if s_subj >= best_other * 0.92 and s_subj >= 3.0:
            margin = (s_subj - best_other) / (s_subj + best_other + 1e-6)
            conf = max(0.45, min(0.90, 0.55 + 0.7 * max(0.0, margin)))
            return CueBreakdown(
                "depth_plane", 0.0, conf, margin,
                f"subj sharpest (fg={fg_v:.2f} subj={s_subj:.2f} bg={bg_v:.2f})",
            )

        # Foreground sharper than subject & background -> FRONT_FOCUSED (< 0)
        if fg_v > s_subj * 1.15 and fg_v > bg_v * 1.12 and fg_v >= (0.65 if foreground_roi is not None else 1.5):
            ratio = (fg_v - max(s_subj, bg_v)) / (fg_v + s_subj + 1e-6)
            score = -max(0.28, min(1.0, ratio * 2.2))
            conf = max(0.35, min(0.88, ratio * 2.4 + 0.25))
            return CueBreakdown(
                "depth_plane", score, conf, -ratio,
                f"fg sharpest (fg={fg_v:.2f} subj={s_subj:.2f} bg={bg_v:.2f})",
            )

        # Background sharper than subject & foreground -> BACK_FOCUSED (> 0)
        if bg_v > s_subj * 1.15 and bg_v > fg_v * 1.12 and bg_v >= (0.65 if background_roi is not None else 1.5):
            ratio = (bg_v - max(s_subj, fg_v)) / (bg_v + s_subj + 1e-6)
            score = max(0.28, min(1.0, ratio * 2.2))
            conf = max(0.35, min(0.88, ratio * 2.4 + 0.25))
            return CueBreakdown(
                "depth_plane", score, conf, ratio,
                f"bg sharpest (fg={fg_v:.2f} subj={s_subj:.2f} bg={bg_v:.2f})",
            )

        return CueBreakdown(
            "depth_plane", 0.0, 0.0, 0.0,
            f"ambiguous/blurred planes (fg={fg_v:.2f} subj={s_subj:.2f} bg={bg_v:.2f})",
        )

    def _fuse_cues(self, cues: dict[str, CueBreakdown], sharpness: float,
                   subject: DetectedSubject | None,
                   roi: tuple[int, int, int, int]) -> FocusAssessment:
        base_weights = {
            "pdaf": 1.00,
            "dfd_2frame": 0.85,
            "loca": 0.65,
            "depth_plane": 0.55,
        }
        # A rising gradient only says which way the ring came; it cannot overrule a subject
        # that is already the sharpest plane.
        plane = cues.get("depth_plane")
        crisp = plane is not None and plane.score == 0.0 and plane.confidence >= 0.45
        active: list[tuple[str, float, CueBreakdown]] = []
        for name, cue in cues.items():
            if name == "dfd_2frame" and crisp and cue.detail.startswith("dp="):
                continue
            eff = base_weights.get(name, 0.5) * cue.confidence
            if eff >= 0.08:
                active.append((name, eff, cue))

        if not active:
            return FocusAssessment(
                state=FocusState.SEARCHING,
                defocus_score=0.0,
                sharpness=sharpness,
                confidence=0.0,
                method="none",
                guidance=guidance_for_state(FocusState.SEARCHING),
                subject=subject,
                roi=roi,
                cues=cues,
            )

        total_w = sum(w for _, w, _ in active)
        defocus = sum(w * cue.score for _, w, cue in active) / total_w
        defocus = max(-1.0, min(1.0, defocus))

        # Check agreement across active cues
        max_conf = max(cue.confidence for _, _, cue in active)
        if len(active) == 1:
            conf = max_conf
        else:
            agree = sum(
                w for _, w, cue in active
                if abs(cue.score - defocus) <= 0.45 or (cue.score * defocus > 0)
            ) / total_w
            conf = max(0.1, min(1.0, max_conf * (0.55 + 0.45 * agree)))

        if abs(defocus) <= self.in_focus_threshold:
            state = FocusState.IN_FOCUS
        elif defocus < 0.0:
            state = FocusState.FRONT_FOCUSED
        else:
            state = FocusState.BACK_FOCUSED

        active_names = {name for name, _, _ in active}
        families = set()
        if "pdaf" in active_names:
            families.add("pdaf")
        if "dfd_2frame" in active_names:
            families.add("dfd_2frame")
        if "loca" in active_names or "depth_plane" in active_names:
            families.add("loca_plane")

        if len(families) == 1:
            method = next(iter(families))
        else:
            method = "fused"

        return FocusAssessment(
            state=state,
            defocus_score=defocus,
            sharpness=sharpness,
            confidence=conf,
            method=method,
            guidance=guidance_for_state(state),
            subject=subject,
            roi=roi,
            cues=cues,
        )


# ---------------------------------------------------------------------------
# Built-in crisp 5x7 bitmap font & RGBA drawing primitives for Live View HUD
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": (".....", ".....", ".....", ".....", ".....", ".....", "....."),
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".####", "#....", "#....", "#....", "#....", "#....", ".####"),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".####", "#....", "#....", "#.###", "#...#", "#...#", ".####"),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": ("..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#...#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "0": (".###.", "#..##", "#.#.#", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    "+": (".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    ":": (".....", "..#..", ".....", ".....", ".....", "..#..", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", "..#..", "....."),
    ",": (".....", ".....", ".....", ".....", ".....", "..#..", ".#..."),
    "/": ("....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."),
    "%": ("##..#", "##.#.", "..#..", ".#...", "#..##", "...##", "....."),
    "<": ("...#.", "..#..", ".#...", "#....", ".#...", "..#..", "...#."),
    ">": (".#...", "..#..", "...#.", "....#", "...#.", "..#..", ".#..."),
    "(": ("..#..", ".#...", "#....", "#....", "#....", ".#...", "..#.."),
    ")": ("..#..", "...#.", "....#", "....#", "....#", "...#.", "..#.."),
    "[": (".###.", ".#...", ".#...", ".#...", ".#...", ".#...", ".###."),
    "]": (".###.", "...#.", "...#.", "...#.", "...#.", "...#.", ".###."),
    "|": ("..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "!": ("..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."),
    "_": (".....", ".....", ".....", ".....", ".....", ".....", "#####"),
    "*": (".....", "..#..", ".###.", "#####", ".###.", "..#..", "....."),
    "=": (".....", ".....", "#####", ".....", "#####", ".....", "....."),
}

PEAKING_COLORS: dict[str, tuple[int, int, int, int]] = {
    "red": (255, 36, 36, 210),
    "yellow": (255, 224, 32, 210),
    "blue": (48, 168, 255, 210),
    "white": (245, 245, 245, 200),
}

STATE_COLORS: dict[FocusState, tuple[int, int, int, int]] = {
    FocusState.IN_FOCUS: (46, 224, 112, 255),        # Leica green
    FocusState.FRONT_FOCUSED: (0, 212, 255, 255),    # Bright cyan
    FocusState.BACK_FOCUSED: (255, 110, 64, 255),    # Warm amber-orange
    FocusState.SEARCHING: (190, 190, 195, 255),      # Neutral silver
}


def _blend_pixel(buf: bytearray, off: int, r: int, g: int, b: int, a: int) -> None:
    if a >= 255:
        buf[off] = r
        buf[off + 1] = g
        buf[off + 2] = b
        buf[off + 3] = 255
    elif a > 0:
        inv = 255 - a
        buf[off] = (r * a + buf[off] * inv + 127) // 255
        buf[off + 1] = (g * a + buf[off + 1] * inv + 127) // 255
        buf[off + 2] = (b * a + buf[off + 2] * inv + 127) // 255
        buf[off + 3] = 255


def _fill_rect(buf: bytearray, w: int, h: int, x: int, y: int, rw: int, rh: int,
               color: tuple[int, int, int, int]) -> None:
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + rw)
    y1 = min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        return
    r, g, b, a = color
    if a <= 0:
        return
    area = (x1 - x0) * (y1 - y0)
    if (a < 255 and area >= 8) or area >= 256:
        simd = _get_simd()
        if simd is not None and hasattr(simd, "fill_rect_rgba_simd"):
            simd.fill_rect_rgba_simd(buf, w, h, x, y, rw, rh, color)
            return
    if a >= 255:
        row_px = bytes((r, g, b, 255)) * (x1 - x0)
        for py in range(y0, y1):
            off = (py * w + x0) * 4
            buf[off : off + len(row_px)] = row_px
    else:
        inv = 255 - a
        ra, ga, ba = r * a + 127, g * a + 127, b * a + 127
        for py in range(y0, y1):
            row = py * w * 4
            for px in range(x0, x1):
                off = row + px * 4
                buf[off] = (ra + buf[off] * inv) // 255
                buf[off + 1] = (ga + buf[off + 1] * inv) // 255
                buf[off + 2] = (ba + buf[off + 2] * inv) // 255
                buf[off + 3] = 255


def _draw_rect_outline(buf: bytearray, w: int, h: int, x: int, y: int, rw: int, rh: int,
                       color: tuple[int, int, int, int], thickness: int = 2) -> None:
    t = max(1, thickness)
    _fill_rect(buf, w, h, x, y, rw, t, color)
    _fill_rect(buf, w, h, x, y + rh - t, rw, t, color)
    _fill_rect(buf, w, h, x, y, t, rh, color)
    _fill_rect(buf, w, h, x + rw - t, y, t, rh, color)


def _draw_corner_brackets(buf: bytearray, w: int, h: int, x: int, y: int, rw: int, rh: int,
                          color: tuple[int, int, int, int], thickness: int = 2) -> None:
    arm_x = max(6, min(rw // 3, 24))
    arm_y = max(6, min(rh // 3, 24))
    t = max(1, thickness)
    # Top-left
    _fill_rect(buf, w, h, x, y, arm_x, t, color)
    _fill_rect(buf, w, h, x, y, t, arm_y, color)
    # Top-right
    _fill_rect(buf, w, h, x + rw - arm_x, y, arm_x, t, color)
    _fill_rect(buf, w, h, x + rw - t, y, t, arm_y, color)
    # Bottom-left
    _fill_rect(buf, w, h, x, y + rh - t, arm_x, t, color)
    _fill_rect(buf, w, h, x, y + rh - arm_y, t, arm_y, color)
    # Bottom-right
    _fill_rect(buf, w, h, x + rw - arm_x, y + rh - t, arm_x, t, color)
    _fill_rect(buf, w, h, x + rw - t, y + rh - arm_y, t, arm_y, color)


def _draw_crosshair(buf: bytearray, w: int, h: int, cx: int, cy: int,
                    color: tuple[int, int, int, int], radius: int = 10, thickness: int = 2) -> None:
    gap = max(2, radius // 3)
    t = max(1, thickness)
    half = t // 2
    _fill_rect(buf, w, h, cx - radius, cy - half, radius - gap, t, color)
    _fill_rect(buf, w, h, cx + gap + 1, cy - half, radius - gap, t, color)
    _fill_rect(buf, w, h, cx - half, cy - radius, t, radius - gap, color)
    _fill_rect(buf, w, h, cx - half, cy + gap + 1, t, radius - gap, color)
    _fill_rect(buf, w, h, cx - half, cy - half, t, t, color)


def _draw_filled_circle(buf: bytearray, w: int, h: int, cx: int, cy: int, radius: int,
                        color: tuple[int, int, int, int]) -> None:
    r2 = radius * radius
    cr, cg, cb, ca = color
    for dy in range(-radius, radius + 1):
        py = cy + dy
        if py < 0 or py >= h:
            continue
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= r2:
                px = cx + dx
                if 0 <= px < w:
                    _blend_pixel(buf, (py * w + px) * 4, cr, cg, cb, ca)


def _text_width(text: str, scale: int = 1) -> int:
    if not text:
        return 0
    return (len(text) * 6 - 1) * scale


def _draw_text(buf: bytearray, w: int, h: int, x: int, y: int, text: str,
               color: tuple[int, int, int, int], scale: int = 1) -> None:
    s = max(1, int(scale))
    cursor = x
    r, g, b, a = color
    if a <= 0:
        return
    if a >= 255:
        px_run = bytes((r, g, b, 255)) * s
        run_bytes = s * 4
        row_stride = w * 4
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for gy, row in enumerate(glyph):
                py0 = y + gy * s
                if py0 >= h or py0 + s <= 0:
                    continue
                for gx, bit in enumerate(row):
                    if bit == "#":
                        px0 = cursor + gx * s
                        if 0 <= px0 and px0 + s <= w and 0 <= py0 and py0 + s <= h:
                            if s == 1:
                                off = py0 * row_stride + px0 * 4
                                buf[off : off + 4] = px_run
                            else:
                                for dy in range(s):
                                    off = (py0 + dy) * row_stride + px0 * 4
                                    buf[off : off + run_bytes] = px_run
                        else:
                            _fill_rect(buf, w, h, px0, py0, s, s, color)
            cursor += 6 * s
        return
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "#":
                    _fill_rect(buf, w, h, cursor + gx * s, y + gy * s, s, s, color)
        cursor += 6 * s


def _draw_focus_loupe(buf: bytearray, src_rgba: bytes | bytearray, w: int, h: int,
                      target_x: int, target_y: int, subject_bbox: tuple[int, int, int, int],
                      zoom: int, loupe_size: int, border_color: tuple[int, int, int, int],
                      top_bar_h: int) -> None:
    z = max(2, min(4, int(zoom)))
    ls = max(48, min(loupe_size, min(w // 3, h // 2)))
    # Place loupe in top-right unless subject overlaps top-right, else top-left
    margin = 12
    lx_right = w - ls - margin
    ly = top_bar_h + margin
    sx, sy, sw_r, _ = subject_bbox
    if sx + sw_r > lx_right - 8 and sy < ly + ls + 8:
        lx = margin
    else:
        lx = lx_right
    if lx < 0 or ly + ls >= h:
        return

    simd = _get_simd()
    if simd is not None and hasattr(simd, "draw_loupe_rgba_simd"):
        simd.draw_loupe_rgba_simd(buf, src_rgba, w, h, target_x, target_y, lx, ly, ls, ls, z)
    else:
        src_span = max(8, ls // z)
        src_x0 = max(0, min(w - src_span, target_x - src_span // 2))
        src_y0 = max(0, min(h - src_span, target_y - src_span // 2))

        # Nearest-neighbor crisp pixel zoom so optical sharpness/blur & LoCA fringes are clearly visible
        for dy in range(ls):
            sy_px = min(h - 1, src_y0 + (dy * src_span) // ls)
            dst_row = (ly + dy) * w * 4
            src_row = sy_px * w * 4
            for dx in range(ls):
                sx_px = min(w - 1, src_x0 + (dx * src_span) // ls)
                d_off = dst_row + (lx + dx) * 4
                s_off = src_row + sx_px * 4
                buf[d_off] = src_rgba[s_off]
                buf[d_off + 1] = src_rgba[s_off + 1]
                buf[d_off + 2] = src_rgba[s_off + 2]
                buf[d_off + 3] = 255

    # Border, mini crosshair, and zoom badge
    _draw_rect_outline(buf, w, h, lx - 2, ly - 2, ls + 4, ls + 4, (12, 12, 14, 240), thickness=2)
    _draw_rect_outline(buf, w, h, lx, ly, ls, ls, border_color, thickness=2)
    _draw_crosshair(buf, w, h, lx + ls // 2, ly + ls // 2, border_color, radius=8, thickness=1)
    badge_txt = f"{z}X"
    bs = 2 if ls >= 180 else 1
    _fill_rect(buf, w, h, lx + 2, ly + 2, _text_width(badge_txt, bs) + 8, 7 * bs + 6, (12, 12, 16, 200))
    _draw_text(buf, w, h, lx + 6, ly + 5, badge_txt, (240, 240, 245, 255), scale=bs)


def render_focus_hud(
    rgba: bytes | bytearray | memoryview,
    width: int,
    height: int,
    assessment: FocusAssessment,
    *,
    peaking_color: str | None = "red",
    peaking_threshold: int = 52,
    sensor_mode_label: str = "M11 60MP LV",
    loupe_zoom: int = 2,
    loupe_size: int = 148,
    show_loupe: bool = True,
    show_bars: bool = True,
    loupe_top: int | None = None,
    in_place: bool = False,
) -> bytearray:
    """Render focus peaking, subject box, crosshair, focus indicator, and optional loupe.

    Parameters
    ----------
    rgba:
        Input RGBA8888 framebuffer (length ``width * height * 4``).
    assessment:
        Output from :meth:`FocusAssistant.analyze`.
    peaking_color:
        ``"red"``, ``"yellow"``, ``"blue"``, ``"white"``, or ``None``/``"none"`` to disable.
    peaking_threshold:
        Sobel magnitude threshold (higher = only crisper edges highlighted).
    sensor_mode_label:
        Badge string rendered in the top-left HUD bar.
    loupe_zoom:
        Magnification factor (``2`` or ``4``) for the optional focus loupe inset.
    show_loupe:
        Draw the magnified inset around the subject target point when frame is large enough.
    show_bars:
        Draw the status bar at the top and the focus indicator at the bottom.
    loupe_top:
        Keep the magnified inset below this row; by default, below the status bar.
    in_place:
        If ``True`` and ``rgba`` is a ``bytearray``, mutate it directly; otherwise return a new ``bytearray``.
    """
    validate_rgba(rgba, width, height)
    if peaking_color is not None and peaking_color.lower() != "none":
        key = peaking_color.lower()
        if key not in PEAKING_COLORS:
            raise ValueError(
                f"unknown peaking_color {peaking_color!r} (expected one of {sorted(PEAKING_COLORS)} or 'none')"
            )
        pcolor = PEAKING_COLORS[key]
    else:
        pcolor = None

    raw_snapshot = bytes(rgba)
    if pcolor is not None:
        peaked = sobel_focus_peaking_rgba(raw_snapshot, width, height, peaking_threshold, pcolor)
        if in_place and isinstance(rgba, bytearray):
            rgba[:] = peaked
            out = rgba
        else:
            out = peaked
    else:
        out = rgba if (in_place and isinstance(rgba, bytearray)) else bytearray(raw_snapshot)

    # Compact HUD layout scaling for small vs HD frames
    scale = 2 if width >= 720 and height >= 420 else 1
    top_bar_h = 30 if scale == 2 else 18
    bot_bar_h = 54 if scale == 2 else 34
    accent = STATE_COLORS.get(assessment.state, (200, 200, 200, 255))

    # 1. Subject bounding box + eye/target crosshair
    subj = assessment.subject
    if subj is not None:
        bx, by, bw, bh = subj.bbox
        tx, ty = subj.target_point
        _draw_corner_brackets(out, width, height, bx, by, bw, bh, accent, thickness=2 if scale == 2 else 1)
        _draw_crosshair(out, width, height, tx, ty, accent, radius=12 if scale == 2 else 7, thickness=2 if scale == 2 else 1)
        # Secondary eye marker if detected
        for ex, ey in subj.eyes:
            if (ex, ey) != (tx, ty):
                _draw_crosshair(out, width, height, ex, ey, (220, 220, 225, 200), radius=6 if scale == 2 else 4, thickness=1)
        # Small label tag above subject box
        tag = f"{subj.kind.upper()} {int(round(subj.confidence * 100))}%"
        tag_h = 6 + 7 * scale
        tw = _text_width(tag, scale) + 8
        ty_tag = max(top_bar_h + 2, by - tag_h - 2)
        _fill_rect(out, width, height, bx, ty_tag, tw, tag_h, (14, 14, 18, 205))
        _draw_text(out, width, height, bx + 4, ty_tag + 3, tag, accent, scale=scale)
        target_pt = (tx, ty)
        subj_box = subj.bbox
    else:
        rx, ry, rw, rh = assessment.roi
        tx, ty = rx + rw // 2, ry + rh // 2
        if rw > 0 and rh > 0:
            _draw_corner_brackets(out, width, height, rx, ry, rw, rh, accent, thickness=2 if scale == 2 else 1)
            _draw_crosshair(out, width, height, tx, ty, accent, radius=10 if scale == 2 else 6, thickness=1)
        target_pt = (tx, ty)
        subj_box = assessment.roi

    # 2. Optional 2x/4x Focus Loupe inset (sampled from unpeaked original for clear blur/LoCA inspection)
    if show_loupe and width >= 220 and height >= 160:
        _draw_focus_loupe(
            out, raw_snapshot, width, height,
            target_pt[0], target_pt[1], subj_box,
            zoom=loupe_zoom, loupe_size=loupe_size,
            border_color=accent, top_bar_h=top_bar_h if loupe_top is None else loupe_top,
        )

    # 3. Top HUD bar (sensor badge, method, sharpness meter)
    if show_bars and height >= top_bar_h + bot_bar_h + 16:
        _fill_rect(out, width, height, 0, 0, width, top_bar_h, (12, 12, 16, 205))
        _fill_rect(out, width, height, 0, top_bar_h - 1, width, 1, (70, 70, 78, 220))

        text_y = (top_bar_h - 7 * scale) // 2
        _draw_text(out, width, height, 10, text_y, sensor_mode_label, (240, 240, 245, 255), scale=scale)

        # Right side: sharpness meter + method badge
        meter_w = 110 if scale == 2 else 56
        meter_h = 10 if scale == 2 else 6
        meter_x = width - meter_w - 12
        meter_y = (top_bar_h - meter_h) // 2
        _fill_rect(out, width, height, meter_x, meter_y, meter_w, meter_h, (45, 45, 52, 230))
        sharp_norm = max(0.0, min(1.0, assessment.sharpness / 95.0))
        fill_w = max(2, int(round(meter_w * sharp_norm)))
        _fill_rect(out, width, height, meter_x, meter_y, fill_w, meter_h, accent)
        _draw_rect_outline(out, width, height, meter_x, meter_y, meter_w, meter_h, (160, 160, 170, 220), thickness=1)

        info_txt = "SHARPNESS"
        iw = _text_width(info_txt, scale)
        info_x = meter_x - iw - 10
        if info_x > width // 3:
            _draw_text(out, width, height, info_x, text_y, info_txt, (205, 205, 212, 255), scale=scale)

        # 4. Bottom focus indicator bar
        by0 = height - bot_bar_h
        _fill_rect(out, width, height, 0, by0, width, bot_bar_h, (12, 12, 16, 215))
        _fill_rect(out, width, height, 0, by0, width, 1, (70, 70, 78, 220))

        # Top row inside bottom bar: NEAR [=====|=====] FAR
        bar_w = min(width - 24, 420 if scale == 2 else 180)
        bar_h = 10 if scale == 2 else 6
        bar_x = (width - bar_w) // 2
        bar_y = by0 + (10 if scale == 2 else 6)

        # Scale track + center in-focus zone + moving defocus needle
        _fill_rect(out, width, height, bar_x, bar_y, bar_w, bar_h, (42, 42, 48, 240))
        mid_x = bar_x + bar_w // 2
        zone_w = max(6, int(round(bar_w * 0.14)))
        _fill_rect(out, width, height, mid_x - zone_w // 2, bar_y, zone_w, bar_h, (32, 110, 62, 240))
        _fill_rect(out, width, height, mid_x - 1, bar_y - 2, 2, bar_h + 4, (230, 230, 235, 240))

        # Needle position mapped from defocus_score in [-1, +1]
        safe_score = assessment.defocus_score if math.isfinite(assessment.defocus_score) else 0.0
        needle_x = int(round(mid_x + max(-1.0, min(1.0, safe_score)) * (bar_w // 2 - 4)))
        needle_r = 6 if scale == 2 else 4
        _draw_filled_circle(out, width, height, needle_x, bar_y + bar_h // 2, needle_r, accent)

        # Side labels on the scale bar
        lbl_scale = scale
        lbl_y = bar_y + (bar_h - 7 * lbl_scale) // 2
        front_lbl = "NEAR"
        back_lbl = "FAR"
        fl_w = _text_width(front_lbl, lbl_scale)
        if bar_x - fl_w - 10 >= 4:
            f_col = accent if assessment.state == FocusState.FRONT_FOCUSED else (155, 155, 165, 255)
            _draw_text(out, width, height, bar_x - fl_w - 10, lbl_y, front_lbl, f_col, scale=lbl_scale)
        if bar_x + bar_w + 10 + _text_width(back_lbl, lbl_scale) <= width - 4:
            b_col = accent if assessment.state == FocusState.BACK_FOCUSED else (155, 155, 165, 255)
            _draw_text(out, width, height, bar_x + bar_w + 10, lbl_y, back_lbl, b_col, scale=lbl_scale)

        # Bottom row inside bottom bar: Explicit Guidance Banner + Directional Arrow
        if assessment.state == FocusState.IN_FOCUS:
            banner = "IN FOCUS"
        elif assessment.state == FocusState.FRONT_FOCUSED:
            banner = "TOO NEAR - TURN FARTHER >>"
        elif assessment.state == FocusState.BACK_FOCUSED:
            banner = "<< TURN NEARER - TOO FAR"
        else:
            banner = "KEEP TURNING"

        b_scale = scale if _text_width(banner, scale) <= width - 16 else 1
        bw_txt = _text_width(banner, b_scale)
        bx_txt = max(4, (width - bw_txt) // 2)
        by_txt = by0 + (28 if scale == 2 else 19)
        _draw_text(out, width, height, bx_txt, by_txt, banner, accent, scale=b_scale)

    return out
