# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Local web UI: a camera back you can operate in the browser.

The server is Python's ``http.server`` and the page (``m11lab/_ui``) is plain HTML,
CSS and JavaScript, so nothing beyond the package itself is needed. There are two modes:

- **Simulation** (default, no firmware needed). A drawn chart or a photo of yours goes
  through the lens, focus and film-look models. Buttons and menus are drawn by this
  module, not by Leica's software.
- **Live firmware** (``m11lab ui camera.FW``). ``VirtualM11`` runs on a worker thread and
  the overlay its RTOS draws is composited over the same simulated scene. Taps, and
  the arrow keys in its Film style menu, are passed to the firmware. The emulated firmware only reaches some screens;
  ``FIRMWARE_SCREENS`` records which of them it fills in.

The server has no login. It listens on loopback by default and refuses requests that a
different website could have caused; see ``_M11RequestHandler._refusal``.
"""
from __future__ import annotations

import errno
import functools
import inspect
import ipaddress
import json
import math
import queue
import re
import secrets
import socket
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import _simd
from .dng import encode_dng, rgba_to_bayer14_rggb
from .focus import (
    FocusAssessment,
    FocusAssistant,
    PEAKING_COLORS,
    _draw_text,
    _fill_rect,
    _text_width,
    render_focus_hud,
)
from .jpeg import decode_jpeg_to_nv12
from .lut import (
    BUILTIN_RECIPES,
    CubeLut,
    FilmRecipe,
    apply_film_effects,
    blend_osd_over_rgba,
    nv12_to_rgba,
    preset_lut,
)
from .menu import FilmProfile
from .sensor import (
    LensOptics,
    SensorMode,
    SensorSimulator,
    SimulatedFrame,
    defocus_rgba,
    get_sensor_mode,
    list_sensor_modes,
    rgba_to_nv12,
)
from .soc import encode_png

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8711
DEFAULT_SENSOR_MODE = "M11_LV_60FPS"
DEFAULT_OUT_DIR = "work/ui_captures"
# Without the native library, rendering at the full size takes seconds per frame.
VIEWFINDER_SIZE = (960, 640)
VIEWFINDER_SIZE_NO_SIMD = (480, 320)
FIRMWARE_SCENE_SIZE = (1080, 720)
FIRMWARE_SCENE_SIZE_NO_SIMD = (540, 360)
FIRMWARE_OSD_WIDTH = 1080
FIRMWARE_OSD_HEIGHT = 720
# FocusAssistant's thresholds suit a frame this size, so focus is always judged on one.
ANALYSIS_SIZE = (480, 320)
CAPTURE_WIDTH = 960
CAPTURE_HEIGHT = 640
MAX_JSON_BODY_BYTES = 64 * 1024
MAX_SCENE_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SCENE_PIXELS = 24_000_000
MAX_CONNECTIONS = 64
FIRMWARE_IDLE_AFTER_S = 3.0  # with no page asking for anything, the emulator then pauses
FIRST_SHOT_ID = 1000001
RAW_FRAME_MAGIC = b"M11R"
_ENCODE_PNG_SUPPORTS_LEVEL: bool = "compress_level" in inspect.signature(encode_png).parameters


def _encode_png_fast(
    width: int,
    height: int,
    rgba: bytes | bytearray,
    *,
    compress_level: int = 1,
) -> bytes:
    """Encode PNG using fast compression level when ``soc.encode_png`` supports it."""
    if _ENCODE_PNG_SUPPORTS_LEVEL:
        return encode_png(width, height, rgba, compress_level=compress_level)
    return encode_png(width, height, rgba)

_SAFE_CAPTURE_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.(png|dng|DNG)\Z")

# Screen names and ids come from the 2.6.4 RTOS string table at 0x41734e00. ``populated`` is
# whether the emulated firmware fills the screen in: the others draw, but the parts of the
# camera that would supply their contents are not emulated.
FIRMWARE_SCREENS: tuple[dict[str, Any], ...] = (
    {"name": "LV_Photo_info", "id": 43, "label": "Live view", "is_liveview": True, "populated": True, "note": ""},
    {"name": "OFF", "id": 0, "label": "No overlay", "is_liveview": True, "populated": True, "note": ""},
    {"name": "Menu_Image_Properties", "id": 35, "label": "Film style", "is_liveview": False, "populated": True,
     "note": ""},
    {"name": "Menu_Main", "id": 5, "label": "Main menu", "is_liveview": False, "populated": False,
     "note": "The firmware draws its main menu template here, but nothing fills in the entries."},
    {"name": "Quick_Access", "id": 1, "label": "Status", "is_liveview": False, "populated": False,
     "note": "The firmware leaves this screen blank in the emulator."},
    {"name": "Menu_Firmware", "id": 25, "label": "Firmware info", "is_liveview": False, "populated": False,
     "note": "The firmware shows an empty confirmation box here in the emulator."},
)
FIRMWARE_SCREEN_BY_NAME: dict[str, dict[str, Any]] = {s["name"]: s for s in FIRMWARE_SCREENS}
FIRMWARE_SCREEN_BY_ID: dict[int, str] = {
    **{s["id"]: s["name"] for s in FIRMWARE_SCREENS},
    44: "LV_Photo_info_Elsie",
    45: "LV_Zoom_Photo_info",
    46: "LV_Zoom_Photo_info_Elsie",
    47: "PLAY_clean",
    48: "PLAY_info_fit",
    60: "Liveview_menu",
    62: "Camera_Info",
}
_LIVEVIEW_SCREEN_IDS: frozenset[int] = frozenset((0, 43, 44, 45, 46))
_MENU_BUTTON_CYCLE: tuple[str, ...] = (
    "LV_Photo_info",
    "Menu_Main",
)
_EXTRA_ALLOWED_SCREENS: frozenset[str] = frozenset(
    ("PLAY_clean", "PLAY_info_fit", "Liveview_menu", "Camera_Info")
)

_BLUR_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="m11-blur")
_RGBA4444_LUT_LOCK = threading.Lock()
_RGBA4444_LUT: list[bytes] | None = None

# All 19 built-in film simulations from m11lab.lut.preset_lut
FILM_SIMULATIONS: tuple[tuple[str, str], ...] = (
    ("muted_slide", "Muted Slide"),
    ("street_print", "Street Print"),
    ("warm_classic", "Warm Classic"),
    ("cool_cinema", "Cool Cinema"),
    ("silver_mono", "Silver Mono"),
    ("vivid", "Vivid"),
    ("teal_cinema", "Teal Cinema"),
    ("amber_print", "Amber Print"),
    ("true_color", "True Color"),
    ("vivid_slide", "Vivid Slide"),
    ("soft_slide", "Soft Slide"),
    ("flat_cinema", "Flat Cinema"),
    ("bleach_bypass", "Bleach Bypass"),
    ("fine_mono", "Fine Mono"),
    ("fine_mono_r", "Fine Mono + R"),
    ("fine_mono_ye", "Fine Mono + Ye"),
    ("fine_mono_g", "Fine Mono + G"),
    ("standard_slide", "Standard Slide"),
    ("identity", "Identity (Neutral)"),
)

_FILM_SIM_LABELS: dict[str, str] = dict(FILM_SIMULATIONS)


def _recipe_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", name.lower().replace("-", "_").replace(" ", "_")).strip("_")
    return slug or "recipe"


def _build_recipe_catalog() -> dict[str, FilmRecipe]:
    out: dict[str, FilmRecipe] = {}
    for rcp in BUILTIN_RECIPES:
        out[f"recipe:{_recipe_slug(rcp.name)}"] = rcp
    return out


RECIPE_CATALOG: dict[str, FilmRecipe] = _build_recipe_catalog()

APERTURE_STOPS: tuple[float, ...] = (1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0)

BUTTON_TO_LEICA_KEY: dict[str, str] = {
    "MENU": "K_Menu_Push",
    "PLAY": "K_Play_Push",
    "FN": "K_Fn_Push",
    "UP": "K_Joystick_Up_Push",
    "DOWN": "K_Joystick_Down_Push",
    "LEFT": "K_Joystick_Left_Push",
    "RIGHT": "K_Joystick_Right_Push",
    "CENTER": "K_Joystick_Center_Push",
    "HALF_SHUTTER": "K_Release_1",
    "SHUTTER": "K_Release_2",
}


def _safe_token(token: str, default: str = "look") -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", token).strip("_")
    return safe[:36] or default


def _parse_finite_float(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        f = float(val)
    except OverflowError:
        raise ValueError(f"{name} is out of range") from None
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite")
    if f < lo or f > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}, got {f}")
    return f


def _parse_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean")
    return val


# ---------------------------------------------------------------------------
# Fast Image Helpers (RGBA4444 LUT, 2x Upscale, Center-Crop Resize, PNG Decode)
# ---------------------------------------------------------------------------

def _get_rgba4444_lut() -> list[bytes]:
    global _RGBA4444_LUT
    lut = _RGBA4444_LUT
    if lut is not None:
        return lut
    with _RGBA4444_LUT_LOCK:
        if _RGBA4444_LUT is None:
            _RGBA4444_LUT = [
                bytes((
                    ((px >> 12) & 0xF) * 17,
                    ((px >> 8) & 0xF) * 17,
                    ((px >> 4) & 0xF) * 17,
                    (px & 0xF) * 17,
                ))
                for px in range(65536)
            ]
        return _RGBA4444_LUT


def _decode_rgba4444_fast(raw_u16: bytes, stride_px: int, width: int, height: int) -> tuple[bytes, float]:
    """Decode 16-bit LE RGBA4444 guest framebuffer to RGBA8888 and return ``(rgba, coverage)``."""
    fn_stats = getattr(_simd, "rgba4444_stats_and_unpack_simd", None)
    if fn_stats is not None:
        rgba, cov = fn_stats(raw_u16, width, height, stride_bytes=stride_px * 2)
        return bytes(rgba), float(cov)
    fn_unpack = getattr(_simd, "rgba4444_to_rgba8888_simd", None)
    if fn_unpack is not None:
        rgba = fn_unpack(raw_u16, width, height, stride_bytes=stride_px * 2)
        opaque = sum(1 for a in rgba[3::32] if a != 0)
        sampled = max(1, len(rgba[3::32]))
        return bytes(rgba), opaque / float(sampled)
    lut = _get_rgba4444_lut()
    words = array("H")
    words.frombytes(raw_u16)
    rows: list[bytes] = []
    opaque = 0
    for y in range(height):
        row_start = y * stride_px
        row_words = words[row_start : row_start + width]
        rows.append(b"".join(map(lut.__getitem__, row_words)))
        opaque += sum(1 for wv in row_words[::8] if (wv & 0xF) != 0)
    sampled = max(1, ((width + 7) // 8) * height)
    return b"".join(rows), opaque / float(sampled)


def _upscale_rgba_2x(src: bytes | bytearray, src_w: int, src_h: int) -> bytes:
    """Fast 2x integer upscale (``540x360`` -> ``1080x720``), NEON-accelerated when available."""
    fn_up = getattr(_simd, "upscale_2x_rgba_simd", None)
    if fn_up is not None:
        return bytes(fn_up(src, src_w, src_h))
    dst_w = src_w * 2
    dst_h = src_h * 2
    src_u32 = array("I")
    src_u32.frombytes(src)
    dst_u32 = array("I", [0]) * (dst_w * dst_h)
    for y in range(src_h):
        srow = src_u32[y * src_w : (y + 1) * src_w]
        drow = array("I", [0]) * dst_w
        drow[0::2] = srow
        drow[1::2] = srow
        r0 = (2 * y) * dst_w
        r1 = r0 + dst_w
        dst_u32[r0 : r0 + dst_w] = drow
        dst_u32[r1 : r1 + dst_w] = drow
    return dst_u32.tobytes()


def _resize_rgba_cover(
    src: bytes | bytearray,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> bytes:
    """Aspect-preserving center-crop + fast resize from ``src_w x src_h`` to ``dst_w x dst_h``."""
    if src_w == dst_w and src_h == dst_h:
        return bytes(src)
    if dst_w == src_w * 2 and dst_h == src_h * 2:
        return _upscale_rgba_2x(src, src_w, src_h)
    fn_ds = getattr(_simd, "downsample_rgba_simd", None)
    if fn_ds is not None:
        return bytes(fn_ds(src, src_w, src_h, dst_w, dst_h, crop_cover=True))

    src_aspect = src_w / float(src_h)
    dst_aspect = dst_w / float(dst_h)
    if src_aspect > dst_aspect:
        crop_h = src_h
        crop_w = max(1, min(src_w, int(round(src_h * dst_aspect))))
    else:
        crop_w = src_w
        crop_h = max(1, min(src_h, int(round(src_w / dst_aspect))))
    x0 = (src_w - crop_w) // 2
    y0 = (src_h - crop_h) // 2

    src_u32 = array("I")
    src_u32.frombytes(src)
    dst_u32 = array("I", [0]) * (dst_w * dst_h)
    x_map = [x0 + min((x * crop_w) // dst_w, crop_w - 1) for x in range(dst_w)]
    for dy in range(dst_h):
        sy = y0 + min((dy * crop_h) // dst_h, crop_h - 1)
        srow_off = sy * src_w
        drow_off = dy * dst_w
        dst_u32[drow_off : drow_off + dst_w] = array("I", (src_u32[srow_off + sx] for sx in x_map))
    return dst_u32.tobytes()


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_to_rgba(data: bytes) -> tuple[int, int, bytes]:
    """Zero-dependency stdlib decoder for 8-bit non-interlaced PNG (Gray/RGB/GA/RGBA)."""
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_chunks: list[bytes] = []
    got_ihdr = False

    while pos + 8 <= len(data):
        length, ctype = struct.unpack_from(">I4s", data, pos)
        pos += 8
        if pos + length + 4 > len(data):
            raise ValueError("truncated PNG chunk")
        chunk = data[pos : pos + length]
        pos += length + 4
        if ctype == b"IHDR":
            if length != 13:
                raise ValueError("invalid PNG IHDR length")
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunk)
            if comp != 0 or flt != 0:
                raise ValueError("unsupported PNG compression/filter method")
            got_ihdr = True
        elif ctype == b"IDAT":
            idat_chunks.append(chunk)
        elif ctype == b"IEND":
            break

    if not got_ihdr or width <= 0 or height <= 0:
        raise ValueError("missing or invalid PNG IHDR")
    if width * height > MAX_SCENE_PIXELS:
        raise ValueError(f"PNG dimensions too large: {width}x{height}")
    if bit_depth != 8:
        raise ValueError(f"unsupported PNG bit depth {bit_depth} (expected 8-bit)")
    if interlace != 0:
        raise ValueError("interlaced PNGs are not supported")
    bpp_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"unsupported PNG color type {color_type} (supported: Gray, RGB, GA, RGBA)")
    bpp = bpp_map[color_type]

    stride = width * bpp
    expected = (stride + 1) * height
    try:
        # Stop at the size the header promised: a small file can inflate to gigabytes.
        raw = zlib.decompressobj().decompress(b"".join(idat_chunks), expected)
    except zlib.error as error:
        raise ValueError(f"damaged PNG image data: {error}") from None
    if len(raw) < expected:
        raise ValueError("truncated PNG image data")

    prev = bytearray(stride)
    out = bytearray(width * height * 4)
    in_off = 0
    for y in range(height):
        ftype = raw[in_off]
        in_off += 1
        row = bytearray(raw[in_off : in_off + stride])
        in_off += stride
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth_predictor(a, b, c)) & 0xFF
        else:
            raise ValueError(f"invalid PNG scanline filter type {ftype}")
        prev = row

        dst_row = y * width * 4
        if color_type == 6:
            out[dst_row : dst_row + width * 4] = row
        elif color_type == 2:
            for x in range(width):
                s = x * 3
                d = dst_row + x * 4
                out[d] = row[s]
                out[d + 1] = row[s + 1]
                out[d + 2] = row[s + 2]
                out[d + 3] = 255
        elif color_type == 0:
            for x in range(width):
                v = row[x]
                d = dst_row + x * 4
                out[d] = v
                out[d + 1] = v
                out[d + 2] = v
                out[d + 3] = 255
        elif color_type == 4:
            for x in range(width):
                v = row[x * 2]
                a = row[x * 2 + 1]
                d = dst_row + x * 4
                out[d] = v
                out[d + 1] = v
                out[d + 2] = v
                out[d + 3] = a

    return width, height, bytes(out)


def decode_image_bytes_to_rgba(data: bytes) -> tuple[int, int, bytes]:
    """Decode baseline JPEG or 8-bit PNG bytes into ``(width, height, rgba_bytes)``."""
    if not data:
        raise ValueError("empty image payload")
    if len(data) > MAX_SCENE_UPLOAD_BYTES:
        raise ValueError(f"image exceeds {MAX_SCENE_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    if data[:2] == b"\xFF\xD8":
        w, h, y_plane, uv_plane = decode_jpeg_to_nv12(data, max_pixels=MAX_SCENE_PIXELS)
        rgba = nv12_to_rgba(y_plane, uv_plane, w, h)
        return w, h, rgba
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return decode_png_to_rgba(data)
    raise ValueError("not a baseline JPEG or 8-bit PNG")


@functools.lru_cache(maxsize=4)
def _build_center_subject_mask(width: int, height: int) -> bytes:
    """Gentle center-subject radial mask for arbitrary uploaded photos."""
    mask = bytearray(width * height)
    cx, cy = 0.5 * width, 0.48 * height
    rx, ry = 0.32 * width, 0.38 * height
    for y in range(height):
        row = y * width
        dy = (y - cy) / ry
        dy2 = dy * dy
        if dy2 >= 1.25 * 1.25:
            continue
        # Rows are symmetrical, so work in from the left edge of the ellipse and mirror.
        left = max(0, int(cx - rx * math.sqrt(1.25 * 1.25 - dy2)) - 1)
        for x in range(left, width // 2 + 1):
            dx = (x - cx) / rx
            d = math.sqrt(dx * dx + dy2)
            if d <= 0.72:
                end = min(width, width - x + 1)
                mask[row + x:row + end] = b"\xff" * (end - x)
                break
            if d < 1.25:
                t = (1.25 - d) / 0.53
                value = int(round(255.0 * t * t * (3.0 - 2.0 * t)))
                mask[row + x] = value
                if x > 0:
                    mask[row + width - x] = value
    return bytes(mask)


def _composite_masked_simd(dst: bytes | bytearray, src: bytes | bytearray, alpha_mask: bytes, w: int, h: int) -> bytes:
    fn_mask = getattr(_simd, "composite_masked_rgba_simd", None)
    if fn_mask is not None:
        return bytes(fn_mask(dst, src, alpha_mask, w, h))
    src_a = bytearray(src)
    src_a[3::4] = alpha_mask
    return blend_osd_over_rgba(bytes(dst), bytes(src_a), w, h)


def _to_monochrome_rgba(rgba: bytes | bytearray, width: int = 0, height: int = 0) -> bytes:
    fn_mono = getattr(_simd, "rgba_to_monochrome_simd", None)
    if fn_mono is not None and width > 0 and height > 0:
        return bytes(fn_mono(rgba, width, height))
    out = bytearray(rgba)
    for i in range(0, len(out), 4):
        y = (77 * out[i] + 150 * out[i + 1] + 29 * out[i + 2]) >> 8
        out[i] = y
        out[i + 1] = y
        out[i + 2] = y
    return bytes(out)


def _json_safe_value(val: Any) -> Any:
    """Convert telemetry values cleanly into JSON-safe primitives."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return round(val, 4) if math.isfinite(val) else "inf"
    if isinstance(val, (list, tuple)):
        return [_json_safe_value(v) for v in val[:64]]
    if isinstance(val, dict):
        return {str(k): _json_safe_value(v) for k, v in list(val.items())[:64]}
    return str(val)


def _collect_isp_telemetry(machine) -> dict[str, Any]:
    """Collect live SC2000A ISP / IMX455 MMIO telemetry gracefully if attached."""
    models = getattr(machine, "models", {}) or {}
    isp = models.get("isp")
    if isp is not None and callable(getattr(isp, "snapshot", None)):
        try:
            snap = isp.snapshot()
            return {"attached": True, "source": "isp_mmio", "blocks": _json_safe_value(snap)}
        except Exception as exc:
            return {"attached": False, "error": str(exc), "blocks": {}}

    blocks: dict[str, Any] = {}
    for key in ("sro", "b2r", "ltm", "r2y", "imx455"):
        dev = models.get(key)
        if dev is None:
            continue
        if callable(getattr(dev, "snapshot", None)):
            try:
                blocks[key] = _json_safe_value(dev.snapshot())
                continue
            except Exception:
                pass
        entry: dict[str, Any] = {"name": getattr(dev, "name", key)}
        if hasattr(dev, "base"):
            entry["base"] = f"0x{int(dev.base):08x}"
        if hasattr(dev, "registers") and isinstance(dev.registers, dict):
            regs = {f"0x{k:04x}": f"0x{v:08x}" for k, v in sorted(dev.registers.items())[:16]}
            entry["registers"] = regs
            entry["register_count"] = len(dev.registers)
        if hasattr(dev, "streaming"):
            entry["streaming"] = bool(dev.streaming)
        if hasattr(dev, "writes_count"):
            entry["writes_count"] = int(dev.writes_count)
        elif hasattr(dev, "writes") and isinstance(dev.writes, (list, dict)):
            entry["writes_count"] = len(dev.writes)
        blocks[key] = entry

    return {
        "attached": bool(blocks),
        "source": "models" if blocks else "none",
        "blocks": blocks,
    }


def _sensor_mode_dict(mode: SensorMode) -> dict[str, Any]:
    return {
        "key": mode.key,
        "camera": mode.camera,
        "sensor_name": mode.sensor_name,
        "description": mode.description,
        "width": mode.width,
        "height": mode.height,
        "sensor_readout_width": mode.sensor_readout_width,
        "sensor_readout_height": mode.sensor_readout_height,
        "megapixels": round(mode.megapixels, 2),
        "fps": mode.fps,
        "bit_depth": mode.bit_depth,
        "cfa": mode.cfa,
        "binning": mode.binning,
        "readout_ms": mode.readout_ms,
        "has_pdaf": mode.has_pdaf,
        "focus_methods": list(mode.focus_methods),
        "firmware_mode_id": (
            f"0x{mode.firmware_mode_id:08x}" if mode.firmware_mode_id is not None else None
        ),
        "firmware_mode_name": mode.firmware_mode_name,
        "firmware_verified": mode.firmware_verified,
        "is_monochrome": mode.is_monochrome,
    }


@dataclass
class CaptureRecord:
    """Metadata for one shutter capture saved to ``out_dir``."""

    shot_id: int
    png_name: str
    dng_name: str | None
    png_bytes: int
    dng_bytes: int
    sensor_mode: str
    film_sim: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "png_name": self.png_name,
            "dng_name": self.dng_name,
            "png_url": f"/api/captures/{urllib.parse.quote(self.png_name)}",
            "dng_url": f"/api/captures/{urllib.parse.quote(self.dng_name)}" if self.dng_name else None,
            "png_bytes": self.png_bytes,
            "dng_bytes": self.dng_bytes,
            "sensor_mode": self.sensor_mode,
            "film_sim": self.film_sim,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True)
class _SceneSetup:
    """Everything that decides how the scene looks before film grading."""

    source: str
    version: int
    photo: tuple[int, int, bytes] | None  # None draws the test chart
    mode: SensorMode
    optics: LensOptics
    subject_m: float
    foreground_m: float
    background_m: float


# ---------------------------------------------------------------------------
# Camera Session (Synthetic + Real Photo + Live Firmware Mode)
# ---------------------------------------------------------------------------

class M11CameraSession:
    """Thread-safe Leica M11 simulator & optional live-firmware session."""

    def __init__(
        self,
        *,
        firmware_path: str | Path | None = None,
        sensor_mode: str | SensorMode = DEFAULT_SENSOR_MODE,
        out_dir: str | Path = DEFAULT_OUT_DIR,
        viewfinder_size: tuple[int, int] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._firmware_path: Path | None = Path(firmware_path) if firmware_path else None
        if viewfinder_size is not None:
            self.vf_width = max(160, int(viewfinder_size[0]) & ~1)
            self.vf_height = max(120, int(viewfinder_size[1]) & ~1)
        else:
            fast = _simd.available()
            if self._firmware_path is not None:
                size = FIRMWARE_SCENE_SIZE if fast else FIRMWARE_SCENE_SIZE_NO_SIMD
            else:
                size = VIEWFINDER_SIZE if fast else VIEWFINDER_SIZE_NO_SIMD
            self.vf_width, self.vf_height = size

        self.out_dir = Path(out_dir)
        if self.out_dir.exists() and not self.out_dir.is_dir():
            raise NotADirectoryError(f"capture folder is not a directory: {self.out_dir}")
        self.sensor_mode: SensorMode = get_sensor_mode(sensor_mode)

        # Read the firmware here rather than on the worker, so a bad file is reported at once.
        self._firmware = None
        if self._firmware_path is not None:
            if not self._firmware_path.is_file():
                raise FileNotFoundError(f"firmware file not found: {self._firmware_path}")
            from .firmware import Firmware

            self._firmware = Firmware(self._firmware_path)

        self._uploaded_photo: tuple[int, int, bytes] | None = None
        self._uploaded_photo_name: str = ""
        self._photo_layers_cache: dict[tuple[Any, ...], tuple[bytes, bytes]] = {}
        self.scene_version: int = 0  # changes when the uploaded photo does
        self._look_cache: dict[tuple[Any, ...], bytes] = {}
        self.scene_source: str = "synthetic"  # or "uploaded"

        # Optics & scene parameters
        self.focal_mm: float = 50.0
        self.f_number: float = 1.4
        self.focus_distance_m: float = 2.0
        self.focus_infinity: bool = False
        self.subject_distance_m: float = 2.0
        self.foreground_distance_m: float = 1.0
        self.background_distance_m: float = 6.0

        # Focus assistant parameters
        self.focus_assist_enabled: bool = True
        self.peaking_color: str = "red"
        self.show_loupe: bool = True
        self.loupe_zoom: int = 2
        self.use_pdaf: bool = False
        self.use_dfd: bool = False
        self.custom_roi: tuple[int, int, int, int] | None = None
        self.focus_assistant = FocusAssistant()

        # Film simulation & effects
        self.film_sim_key: str = "muted_slide"
        self.color_chrome: float = 0.25
        self.color_chrome_blue: float = 0.0
        self.grain: float = 0.10
        self.grain_size: str = "small"
        self.contrast: float = 0.0
        self._lut_cache: dict[str, CubeLut] = {}

        # Capture & Playback state
        self.save_dng: bool = True
        self._capture_lock = threading.Lock()  # one full-size render at a time
        self.shot_counter: int = self._last_saved_shot_id()
        self.capture_total: int = 0
        self.captures: list[CaptureRecord] = []
        self._capture_rgba_cache: dict[str, tuple[int, int, bytes]] = {}
        self.playback_open: bool = False
        self.playback_index: int = 0
        self.synthetic_menu_open: bool = False
        self.menu_index: int = 0

        # Interactive telemetry
        self.last_button: dict[str, Any] = {"name": "", "leica_key": "", "count": 0}
        self.last_touch: dict[str, Any] = {"x": 0, "y": 0, "nx": 0.5, "ny": 0.5, "count": 0}
        self.menu_hint: str = ""

        # Cached render artifacts (raw RGBA primary; PNG encoded lazily on demand)
        self._frame_seq: int = 0
        self._scene_dirty: bool = True
        self._grade_dirty: bool = True
        self._cached_scene_rgba: bytes | None = None
        self._cached_assessment: FocusAssessment | None = None
        self._cached_clean_rgba: bytes = b""
        self._cached_hud_rgba: bytes = b""
        self._cached_raw_clean: bytes | None = None
        self._cached_raw_clean_seq: int = -1
        self._cached_raw_hud: bytes | None = None
        self._cached_raw_hud_seq: int = -1
        self._cached_clean_png: bytes | None = None
        self._cached_clean_png_seq: int = -1
        self._cached_hud_png: bytes | None = None
        self._cached_hud_png_seq: int = -1
        self._output_width: int = self.vf_width
        self._output_height: int = self.vf_height
        self._last_render_ms: float = 0.0
        self._render_ema_ms: float = 0.0

        # Live firmware worker state
        self._fw_boot_stage: str = "booting" if self._firmware_path else "synthetic"
        self._fw_boot_error: str = ""
        self._fw_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=256)
        self._fw_scene: tuple[int, int, bytes, bytes] | None = None  # newest scene not yet sent
        self._fw_last_error: str = ""
        self._fw_wakeup = threading.Event()
        self._fw_burst_done = threading.Event()
        self._fw_stop = threading.Event()
        self._fw_thread: threading.Thread | None = None
        self._live_osd_rgba: bytes | None = None
        self._fw_active_screen_id: int = 0
        self._fw_requested_screen: str = "LV_Photo_info"
        self._fw_in_run: bool = False
        self._fw_last_event: float = 0.0
        self._last_watched: float = time.monotonic()
        self._fw_telemetry: dict[str, Any] = {}

        self._ensure_rendered()

        if self._firmware_path is not None:
            self._fw_thread = threading.Thread(
                target=self._firmware_worker,
                name="m11-webui-emulator",
                daemon=True,
            )
            self._fw_thread.start()

    @property
    def is_firmware_mode(self) -> bool:
        return self._firmware_path is not None

    def close(self) -> None:
        """Stop any background firmware emulation thread cleanly."""
        self._fw_stop.set()
        self._fw_wakeup.set()
        if self._fw_thread is not None and self._fw_thread.is_alive():
            self._fw_thread.join(timeout=3.0)

    def _fw_send(self, kind: str, arg: Any) -> None:
        """Queue an event for the firmware worker, unless it has stopped or is far behind."""
        if self._fw_boot_stage == "error":
            return
        try:
            self._fw_queue.put_nowait((kind, arg))
        except queue.Full:
            pass
        self._fw_wakeup.set()

    # ---- Scene --------------------------------------------------------------

    def set_uploaded_photo(self, raw_bytes: bytes, filename: str = "uploaded.jpg") -> dict[str, Any]:
        """Decode and install a user-uploaded JPEG or PNG as the live viewfinder scene."""
        w, h, rgba = decode_image_bytes_to_rgba(raw_bytes)
        # Nothing here renders larger than the native overlay size.
        size = FIRMWARE_SCENE_SIZE
        rgba = _resize_rgba_cover(rgba, w, h, *size)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:64] or "uploaded.jpg"

        with self._lock:
            self._uploaded_photo = (*size, rgba)
            self._uploaded_photo_name = safe_name
            self.scene_source = "uploaded"
            self.playback_open = False
            self.custom_roi = None
            self.focus_assistant.reset_history()
            self.scene_version += 1
            self._look_cache.clear()
            self._photo_layers_cache.clear()
            self.menu_hint = f"Using {safe_name}."
            self._scene_dirty = True
            self._ensure_rendered()
            return self.get_state()

    def _scene_setup(self) -> _SceneSetup:
        """Snapshot what is being photographed and how. Call with ``_lock`` held."""
        source = self.scene_source
        return _SceneSetup(
            source=source,
            version=self.scene_version,
            photo=self._uploaded_photo if source == "uploaded" else None,
            mode=self.sensor_mode,
            optics=self._build_optics(),
            subject_m=self.subject_distance_m,
            foreground_m=self._plane_distances()[0],
            background_m=self._plane_distances()[1],
        )

    def _plane_distances(self) -> tuple[float, float]:
        """Foreground and background distance, kept on their own sides of the subject."""
        return (min(self.foreground_distance_m, 0.6 * self.subject_distance_m),
                max(self.background_distance_m, 2.0 * self.subject_distance_m))

    def _photo_layers(self, setup: _SceneSetup, w: int, h: int) -> tuple[bytes, bytes]:
        """Return the photo resized to ``w`` x ``h``, and its subject mask."""
        assert setup.photo is not None
        key = (setup.source, setup.version, w, h)
        layers = self._photo_layers_cache.get(key)
        if layers is None:
            pw, ph, rgba = setup.photo
            layers = (_resize_rgba_cover(rgba, pw, ph, w, h), _build_center_subject_mask(w, h))
            self._photo_layers_cache[key] = layers
        return layers

    def _render_scene(self, setup: _SceneSetup, w: int, h: int, *, pdaf: bool = False) -> SimulatedFrame:
        """Render the scene through the lens model at any size. Needs no lock."""
        sim = SensorSimulator(mode=setup.mode, optics=setup.optics)
        if setup.photo is None:
            return sim.render_scene_rgba(
                width=w,
                height=h,
                focus_distance_m=setup.optics.focus_distance_m,
                subject_distance_m=setup.subject_m,
                foreground_distance_m=setup.foreground_m,
                background_distance_m=setup.background_m,
                include_pdaf=pdaf,
            )

        # A photo is treated as a flat subject and background, each blurred for its distance.
        rgba, subject_mask = self._photo_layers(setup, w, h)
        max_rad = max(1, min(64, min(w, h) // 12))
        jobs: dict[tuple[Any, ...], Any] = {}

        def radii_at(distance_m: float) -> tuple[int, int, int]:
            return setup.optics.channel_blur_radii(
                distance_m, w, max_radius=max_rad, monochrome=setup.mode.is_monochrome)

        # The C blur releases the GIL, so the two layers can be blurred side by side.
        for distance_m in (setup.background_m, setup.subject_m):
            radii = radii_at(distance_m)
            if radii not in jobs:
                jobs[radii] = _BLUR_POOL.submit(defocus_rgba, rgba, w, h, *radii, passes=2)

        def blurred(distance_m: float) -> bytes:
            return jobs[radii_at(distance_m)].result()

        out: bytes | bytearray = _composite_masked_simd(
            blurred(setup.background_m), blurred(setup.subject_m), subject_mask, w, h)
        out = _to_monochrome_rgba(out, w, h) if setup.mode.is_monochrome else bytes(out)
        left = right = None
        if pdaf:
            distance_m = setup.subject_m
            if self.custom_roi is not None:
                rx, ry, rw, rh = self.custom_roi
                at = min(h - 1, (ry + rh // 2) * h // self.vf_height) * w + min(w - 1, (rx + rw // 2) * w // self.vf_width)
                if subject_mask[at] < 128:
                    distance_m = setup.background_m
            left, right, _ = sim.simulate_pdaf_pair(out, w, h, object_distance_m=distance_m)
        return SimulatedFrame(
            width=w, height=h, rgba=out, mode=setup.mode, optics=setup.optics, objects=[],
            subject_coc_px=setup.optics.signed_coc_px(setup.subject_m, w),
            pdaf_left=left, pdaf_right=right,
        )

    def _judge_focus(self, frame: SimulatedFrame, source: str) -> FocusAssessment:
        """Judge focus on an ``ANALYSIS_SIZE`` frame; the result is in viewfinder coordinates."""
        w, h = frame.width, frame.height
        sx, sy = self.vf_width / w, self.vf_height / h

        def scaled(box, kx: float, ky: float) -> tuple[int, int, int, int]:
            return (round(box[0] * kx), round(box[1] * ky), round(box[2] * kx), round(box[3] * ky))

        options: dict[str, Any] = {}
        if self.custom_roi is not None:
            options["roi"] = scaled(self.custom_roi, 1 / sx, 1 / sy)
        if source != "synthetic":
            options["use_loca"] = False
        if self.use_dfd:
            options["focus_position"] = 100.0 if self.focus_infinity else self.focus_distance_m
        found = self.focus_assistant.analyze_simulated_frame(
            frame, use_pdaf=self.use_pdaf, use_dfd=self.use_dfd, **options)
        subject = found.subject
        if subject is not None:
            def point(p) -> tuple[int, int]:
                return (round(p[0] * sx), round(p[1] * sy))

            subject = replace(
                subject,
                bbox=scaled(subject.bbox, sx, sy),
                target_point=point(subject.target_point),
                eyes=tuple(point(eye) for eye in subject.eyes),
            )
        return replace(found, subject=subject, roi=scaled(found.roi, sx, sy))

    # ---- LUT & Optics Helpers -----------------------------------------------

    def _effective_focus_m(self) -> float:
        return math.inf if self.focus_infinity else self.focus_distance_m

    def _build_optics(self) -> LensOptics:
        return LensOptics(
            focal_mm=self.focal_mm,
            f_number=self.f_number,
            focus_distance_m=self._effective_focus_m(),
            sensor_width_mm=self.sensor_mode.sensor_width_mm,
        )

    def _get_lut(self, key: str) -> CubeLut:
        cached = self._lut_cache.get(key)
        if cached is not None:
            return cached
        if key in RECIPE_CATALOG:
            cube = RECIPE_CATALOG[key].compile_lut(size=17)
        else:
            cube = preset_lut(key, size=17)
        self._lut_cache[key] = cube
        return cube

    def get_look_png(self, key: str) -> bytes:
        """Return a small PNG of the current scene, everything in focus, with film look ``key``."""
        if key not in RECIPE_CATALOG and key not in _FILM_SIM_LABELS:
            raise KeyError(key)
        with self._lock:
            mode = self.sensor_mode
            source = self.scene_source
            cache_key = (source, self.scene_version, mode.is_monochrome, key)
            cached = self._look_cache.get(cache_key)
            setup = self._scene_setup()
        if cached is not None:
            return cached
        w, h = (240, 160) if _simd.available() else (120, 80)
        if setup.photo is not None:
            rgba = self._photo_layers(setup, w, h)[0]
            if mode.is_monochrome:
                rgba = _to_monochrome_rgba(rgba, w, h)
        else:
            sharp = replace(setup, optics=replace(setup.optics, f_number=16.0, focus_distance_m=2.0), subject_m=2.0)
            rgba = bytes(self._render_scene(sharp, w, h).rgba)
        rgba = self._get_lut(key).apply_rgba(rgba)
        recipe = RECIPE_CATALOG.get(key)
        if recipe is not None:
            rgba = apply_film_effects(rgba, w, h, color_chrome=recipe.color_chrome,
                                      color_chrome_blue=recipe.color_chrome_blue)
        png = _encode_png_fast(w, h, rgba)
        with self._lock:
            if self.scene_version == cache_key[1]:
                self._look_cache[cache_key] = png
        return png

    def _active_film_label(self) -> str:
        if self.film_sim_key in RECIPE_CATALOG:
            return RECIPE_CATALOG[self.film_sim_key].name
        return _FILM_SIM_LABELS.get(self.film_sim_key, self.film_sim_key)

    def _is_firmware_menu_active(self) -> bool:
        if not self.is_firmware_mode or self._live_osd_rgba is None:
            return False
        return self._fw_active_screen_id not in _LIVEVIEW_SCREEN_IDS

    # ---- Playback & Synthetic Menu Overlays ---------------------------------

    def _render_playback_rgba(self, width: int, height: int) -> bytes:
        """Draw the picture being played back, or a notice when there are none."""
        s = max(1, height // 320)
        bar = 15 * s
        blank = bytes((16, 16, 18, 255)) * (width * height)
        if not self.captures:
            buf = bytearray(blank)
            for text, y, scale, colour in (
                ("NO PICTURES YET", height // 2 - 10 * s, s + 1, (235, 235, 235, 255)),
                ("PRESS THE SHUTTER TO TAKE ONE", height // 2 + 12 * s, s, (160, 160, 165, 255)),
            ):
                _draw_text(buf, width, height, (width - _text_width(text, scale)) // 2, y, text, colour, scale=scale)
            return bytes(buf)

        idx = max(0, min(len(self.captures) - 1, self.playback_index))
        self.playback_index = idx
        rec = self.captures[idx]
        cached = self._capture_rgba_cache.get(rec.png_name)
        if cached is None:
            path = self.resolve_capture_path(rec.png_name)
            try:
                if path is not None:
                    cached = decode_png_to_rgba(path.read_bytes())
                    self._capture_rgba_cache[rec.png_name] = cached
            except (OSError, ValueError):
                pass
        if cached is not None:
            buf = bytearray(_resize_rgba_cover(cached[2], cached[0], cached[1], width, height))
        else:
            buf = bytearray(blank)

        ink = (240, 240, 240, 255)
        _fill_rect(buf, width, height, 0, 0, width, bar, (12, 12, 14, 200))
        _fill_rect(buf, width, height, 0, height - bar, width, bar, (12, 12, 14, 200))
        count = f"{idx + 1}/{len(self.captures)}"
        _draw_text(buf, width, height, 6 * s, 4 * s, rec.png_name, ink, scale=s)
        _draw_text(buf, width, height, width - _text_width(count, s) - 6 * s, 4 * s, count, ink, scale=s)
        _draw_text(buf, width, height, 6 * s, height - bar + 4 * s, rec.film_sim, ink, scale=s)
        kind = "PNG+DNG" if rec.dng_name else "PNG"
        _draw_text(buf, width, height, width - _text_width(kind, s) - 6 * s, height - bar + 4 * s, kind, ink, scale=s)
        return bytes(buf)

    def _menu_rows(self) -> list[tuple[str, str]]:
        return [
            ("FILM LOOK", self._active_film_label()),
            ("APERTURE", f"F/{self.f_number:g}"),
            ("PEAKING", self.peaking_color),
            ("MAGNIFIER", f"{self.loupe_zoom}X" if self.show_loupe else "OFF"),
            ("SAVE DNG", "ON" if self.save_dng else "OFF"),
            ("SENSOR MODE", self.sensor_mode.key.replace("_", " ")),
        ]

    def _change_menu_value(self, step: int) -> bool:
        """Step the selected menu row's value; return True if the scene must be re-rendered."""
        def cycle(options: list[Any], current: Any) -> Any:
            at = options.index(current) if current in options else 0
            return options[(at + step) % len(options)]

        row = self.menu_index
        if row == 0:
            self._cycle_film_sim(step)
        elif row == 1:
            nearest = min(APERTURE_STOPS, key=lambda f: abs(f - self.f_number))
            self.f_number = cycle(list(APERTURE_STOPS), nearest)
        elif row == 2:
            self.peaking_color = cycle(["none", *PEAKING_COLORS], self.peaking_color)
        elif row == 3:
            zoom = cycle([0, 2, 4], self.loupe_zoom if self.show_loupe else 0)
            self.show_loupe = zoom > 0
            self.loupe_zoom = zoom or self.loupe_zoom
        elif row == 4:
            self.save_dng = not self.save_dng
        else:
            keys = [m.key for m in list_sensor_modes()]
            self.sensor_mode = get_sensor_mode(cycle(keys, self.sensor_mode.key))
            self.focus_assistant.reset_history()
        name, value = self._menu_rows()[row]
        self.menu_hint = f"{name.capitalize()}: {value}"
        return row in (1, 5)

    def _render_synthetic_menu_overlay(self, rgba: bytes | bytearray, width: int, height: int) -> bytearray:
        """Draw this simulator's own menu (it is not a copy of the camera's)."""
        s = max(1, height // 320)
        buf = bytearray(rgba)
        _fill_rect(buf, width, height, 0, 0, width, height, (14, 14, 16, 235))
        pad = 16 * s
        _draw_text(buf, width, height, pad, 14 * s, "MENU", (240, 240, 240, 255), scale=s + 1)
        rows = self._menu_rows()
        top = 44 * s
        row_h = (height - top - 32 * s) // len(rows)
        for idx, (label, value) in enumerate(rows):
            y = top + idx * row_h
            chosen = idx == self.menu_index
            if chosen:
                _fill_rect(buf, width, height, pad // 2, y, width - pad, row_h, (232, 232, 228, 255))
                value = f"< {value} >"
            else:
                _fill_rect(buf, width, height, pad, y + row_h - 1, width - 2 * pad, 1, (60, 60, 64, 255))
            ink = (18, 18, 20, 255) if chosen else (215, 215, 215, 255)
            ty = y + (row_h - 7 * s) // 2
            _draw_text(buf, width, height, pad, ty, label, ink, scale=s)
            _draw_text(buf, width, height, width - pad - _text_width(value, s), ty, value, ink, scale=s)
        foot = "UP/DOWN SELECT   LEFT/RIGHT CHANGE   MENU CLOSE"
        _draw_text(buf, width, height, max(pad, (width - _text_width(foot, s)) // 2), height - 18 * s, foot,
                   (160, 160, 165, 255), scale=s)
        return buf

    # ---- Viewfinder Rendering Pipeline --------------------------------------

    def _ensure_rendered(self) -> None:
        with self._lock:
            if not self._scene_dirty and not self._grade_dirty and self._cached_hud_rgba:
                return

            t0 = time.perf_counter()
            w, h = self.vf_width, self.vf_height

            # 1. Optical scene + focus analysis (runs on the scene layer only)
            if self._scene_dirty or self._cached_scene_rgba is None:
                setup = self._scene_setup()
                if (w, h) == ANALYSIS_SIZE:
                    frame = small = self._render_scene(setup, w, h, pdaf=self.use_pdaf)
                else:
                    frame = self._render_scene(setup, w, h)
                    small = self._render_scene(setup, *ANALYSIS_SIZE, pdaf=self.use_pdaf)
                self._cached_scene_rgba = bytes(frame.rgba)
                self._cached_assessment = self._judge_focus(small, setup.source)
                self._scene_dirty = False
                if self.is_firmware_mode and self._cached_scene_rgba is not None:
                    y_pl, uv_pl = rgba_to_nv12(self._cached_scene_rgba, w, h)
                    self._fw_scene = (w, h, bytes(y_pl), bytes(uv_pl))
                    self._fw_wakeup.set()

            scene_rgba = self._cached_scene_rgba
            assessment = self._cached_assessment
            assert scene_rgba is not None and assessment is not None

            # 2. Render raw RGBA viewfinder layers (NEVER encode PNG here!)
            if self.playback_open:
                out_w = FIRMWARE_OSD_WIDTH if self.is_firmware_mode else w
                out_h = FIRMWARE_OSD_HEIGHT if self.is_firmware_mode else h
                pb_rgba = self._render_playback_rgba(out_w, out_h)
                self._cached_clean_rgba = pb_rgba
                self._cached_hud_rgba = pb_rgba
                self._output_width = out_w
                self._output_height = out_h
            else:
                # 3. Apply 3D LUT + spatial film effects (SIMD accelerated)
                lut = self._get_lut(self.film_sim_key)
                graded = lut.apply_rgba(scene_rgba)
                if (
                    self.color_chrome > 0.0
                    or self.color_chrome_blue > 0.0
                    or self.grain > 0.0
                    or self.contrast != 0.0
                ):
                    graded = apply_film_effects(
                        graded,
                        w,
                        h,
                        color_chrome=self.color_chrome,
                        color_chrome_blue=self.color_chrome_blue,
                        grain=self.grain,
                        grain_size=self.grain_size,
                        contrast=self.contrast,
                    )

                # 4. Run Focus Assist HUD ONLY on the Live View layer (NEVER on top of Leica RTOS OSD!)
                menu_active = self._is_firmware_menu_active() or (not self.is_firmware_mode and self.synthetic_menu_open)
                if self.focus_assist_enabled and not menu_active:
                    # The firmware's live view has bars of its own, 2/9 of the screen deep at the top.
                    covered = self.is_firmware_mode and self._fw_active_screen_id != 0
                    badge = self.sensor_mode.key.replace("_", " ")
                    live_hud: bytes | bytearray = render_focus_hud(
                        graded,
                        w,
                        h,
                        assessment,
                        peaking_color=self.peaking_color,
                        peaking_threshold=52,
                        sensor_mode_label=badge,
                        loupe_zoom=self.loupe_zoom,
                        loupe_size=max(148, h * 34 // 100),
                        show_loupe=self.show_loupe,
                        show_bars=not covered,
                        loupe_top=h * 2 // 9 if covered else None,
                    )
                else:
                    live_hud = graded

                # 5. Composite native 1080x720 Leica RTOS OSD ON TOP (Live Firmware Mode)
                if self.is_firmware_mode:
                    out_w, out_h = FIRMWARE_OSD_WIDTH, FIRMWARE_OSD_HEIGHT
                    if menu_active:
                        # Menus are drawn for a dark screen, not over a picture.
                        live_hud = graded = bytes((10, 10, 12, 255)) * (out_w * out_h)
                        clean_1080: bytes | bytearray = graded
                    else:
                        clean_1080 = _resize_rgba_cover(graded, w, h, out_w, out_h)
                    same_layer = live_hud is graded
                    hud_1080 = clean_1080 if same_layer else _resize_rgba_cover(live_hud, w, h, out_w, out_h)
                    if self._live_osd_rgba is not None and len(self._live_osd_rgba) == out_w * out_h * 4:
                        clean_1080 = blend_osd_over_rgba(clean_1080, self._live_osd_rgba, out_w, out_h)
                        hud_1080 = (
                            clean_1080
                            if same_layer
                            else blend_osd_over_rgba(hud_1080, self._live_osd_rgba, out_w, out_h)
                        )
                    self._cached_clean_rgba = clean_1080
                    self._cached_hud_rgba = hud_1080
                    self._output_width = out_w
                    self._output_height = out_h
                else:
                    out_w, out_h = w, h
                    if self.synthetic_menu_open:
                        menu_rgba = bytes(self._render_synthetic_menu_overlay(graded, w, h))
                        self._cached_clean_rgba = menu_rgba
                        self._cached_hud_rgba = menu_rgba
                    else:
                        clean_bytes = bytes(graded)
                        self._cached_clean_rgba = clean_bytes
                        self._cached_hud_rgba = clean_bytes if live_hud is graded else bytes(live_hud)
                    self._output_width = out_w
                    self._output_height = out_h

            # Invalidate lazy PNG and packed raw frame caches
            self._cached_clean_png = None
            self._cached_clean_png_seq = -1
            self._cached_hud_png = None
            self._cached_hud_png_seq = -1
            self._cached_raw_clean = None
            self._cached_raw_clean_seq = -1
            self._cached_raw_hud = None
            self._cached_raw_hud_seq = -1

            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._last_render_ms = dt_ms
            if self._render_ema_ms <= 0.0:
                self._render_ema_ms = dt_ms
            else:
                self._render_ema_ms = 0.7 * self._render_ema_ms + 0.3 * dt_ms
            self._grade_dirty = False
            self._frame_seq += 1

    def ensure_frame_meta(self) -> tuple[int, int, int, float]:
        self._note_watched()
        """Ensure the latest dirty frame is rendered and return ``(seq, width, height, render_ms)``."""
        with self._lock:
            self._ensure_rendered()
            return self._frame_seq, self._output_width, self._output_height, self._last_render_ms

    def get_frame_raw(self, *, clean: bool = False) -> tuple[bytes, int, int, int, float]:
        """Return ``(M11R_header + rgba_bytes, width, height, frame_seq, render_ms)`` (zero compression)."""
        with self._lock:
            self._ensure_rendered()
            seq = self._frame_seq
            w, h = self._output_width, self._output_height
            render_ms = self._last_render_ms
            if clean:
                if self._cached_raw_clean is not None and self._cached_raw_clean_seq == seq:
                    return self._cached_raw_clean, w, h, seq, render_ms
                payload = struct.pack("<4sIII", RAW_FRAME_MAGIC, w, h, seq) + self._cached_clean_rgba
                self._cached_raw_clean = payload
                self._cached_raw_clean_seq = seq
                return payload, w, h, seq, render_ms
            if self._cached_raw_hud is not None and self._cached_raw_hud_seq == seq:
                return self._cached_raw_hud, w, h, seq, render_ms
            payload = struct.pack("<4sIII", RAW_FRAME_MAGIC, w, h, seq) + self._cached_hud_rgba
            self._cached_raw_hud = payload
            self._cached_raw_hud_seq = seq
            return payload, w, h, seq, render_ms

    def get_frame_png(self, *, clean: bool = False) -> tuple[bytes, int, float]:
        """Lazily encode and return ``(png_bytes, frame_seq, render_ms)`` (encodes outside ``_lock``)."""
        with self._lock:
            self._ensure_rendered()
            seq = self._frame_seq
            render_ms = self._last_render_ms
            if clean and self._cached_clean_png is not None and self._cached_clean_png_seq == seq:
                return self._cached_clean_png, seq, render_ms
            if not clean and self._cached_hud_png is not None and self._cached_hud_png_seq == seq:
                return self._cached_hud_png, seq, render_ms
            w, h = self._output_width, self._output_height
            same_layer = self._cached_hud_rgba is self._cached_clean_rgba
            rgba = self._cached_clean_rgba if clean else self._cached_hud_rgba

        # Encode PNG outside self._lock so live firmware/control paths never block on zlib
        png_bytes = _encode_png_fast(w, h, rgba, compress_level=1)

        with self._lock:
            if self._frame_seq == seq:
                if clean:
                    self._cached_clean_png = png_bytes
                    self._cached_clean_png_seq = seq
                    if same_layer:
                        self._cached_hud_png = png_bytes
                        self._cached_hud_png_seq = seq
                else:
                    self._cached_hud_png = png_bytes
                    self._cached_hud_png_seq = seq
                    if same_layer:
                        self._cached_clean_png = png_bytes
                        self._cached_clean_png_seq = seq
        return png_bytes, seq, render_ms

    # ---- Shutter Capture (High-Res Graded PNG + Optional 14-bit DNG) --------

    def _last_saved_shot_id(self) -> int:
        """Highest shot number already in ``out_dir``, so a restart continues the numbering."""
        last = FIRST_SHOT_ID - 1
        try:
            for entry in self.out_dir.iterdir():
                match = re.match(r"L(\d{7,9})[_.]", entry.name)
                if match:
                    last = max(last, int(match[1]))
        except OSError:
            pass
        return last

    def _save_shot(self, look: str, png: bytes, dng: bytes | None) -> tuple[int, str, str | None]:
        """Write a shot under the next free number. Never overwrites a file or follows a link."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        while True:
            self.shot_counter += 1
            files = [(f"L{self.shot_counter}_{look}.png", png)]
            if dng is not None:
                files.append((f"L{self.shot_counter}.DNG", dng))
            written: list[Path] = []
            try:
                for name, data in files:
                    path = self.out_dir / name
                    with open(path, "xb") as fh:
                        written.append(path)
                        fh.write(data)
            except BaseException as error:
                for path in written:
                    path.unlink(missing_ok=True)
                if isinstance(error, FileExistsError):
                    continue
                raise
            return self.shot_counter, files[0][0], files[1][0] if dng is not None else None

    def capture_shutter(self) -> CaptureRecord:
        """Render the scene at capture size and save it, without blocking the viewfinder."""
        with self._capture_lock:
            return self._capture_shutter()

    def _capture_shutter(self) -> CaptureRecord:
        # Phase 1: Snapshot the capture settings under a brief lock.
        with self._lock:
            setup = self._scene_setup()
            mode = setup.mode
            film_key = self.film_sim_key
            film_label = self._active_film_label()
            save_dng = self.save_dng
            cc = self.color_chrome
            ccb = self.color_chrome_blue
            grain = self.grain
            grain_size = self.grain_size
            contrast = self.contrast
            lut = self._get_lut(film_key)
            focal_mm = self.focal_mm
            f_number = self.f_number
            focus_infinity = self.focus_infinity
            focus_distance_m = self.focus_distance_m
            w, h = CAPTURE_WIDTH, CAPTURE_HEIGHT

        # Phase 2: Heavy 960x640 render, grading, PNG/DNG encoding, and disk I/O completely outside _lock.
        raw_rgba = bytes(self._render_scene(setup, w, h).rgba)
        graded = lut.apply_rgba(raw_rgba)
        if cc > 0.0 or ccb > 0.0 or grain > 0.0 or contrast != 0.0:
            graded = apply_film_effects(
                graded,
                w,
                h,
                color_chrome=cc,
                color_chrome_blue=ccb,
                grain=grain,
                grain_size=grain_size,
                contrast=contrast,
            )

        png_data = _encode_png_fast(w, h, graded)
        dng_data: bytes | None = None
        if save_dng:
            meta = {
                "camera": mode.camera,
                "sensor_mode": mode.key,
                "scene_source": setup.source,
                "film_sim": film_key,
                "film_label": film_label,
                "focal_mm": focal_mm,
                "f_number": f_number,
                "focus_distance_m": "inf" if focus_infinity else round(focus_distance_m, 3),
                "color_chrome": cc,
                "color_chrome_blue": ccb,
                "grain": grain,
                "grain_size": grain_size,
                "contrast": contrast,
            }
            bayer = rgba_to_bayer14_rggb(raw_rgba, w, h)
            dng_data = encode_dng(
                bayer,
                w,
                h,
                model="LEICA Q2 MONOCHROM" if mode.camera == "Q2M" else "LEICA M11",
                unique_model="Leica Q2 Monochrom" if mode.camera == "Q2M" else "Leica M11",
                description=json.dumps(meta, separators=(",", ":")),
            )

        look = _safe_token(film_key.replace("recipe:", ""))
        next_shot, png_name, dng_name = self._save_shot(look, png_data, dng_data)

        rec = CaptureRecord(
            shot_id=next_shot,
            png_name=png_name,
            dng_name=dng_name,
            png_bytes=len(png_data),
            dng_bytes=len(dng_data) if dng_data is not None else 0,
            sensor_mode=mode.key,
            film_sim=film_label,
            timestamp=time.strftime("%H:%M:%S"),
        )

        # Phase 3: Commit CaptureRecord and playback cache under brief lock.
        with self._lock:
            self.captures.insert(0, rec)
            self.capture_total += 1
            self._capture_rgba_cache[png_name] = (w, h, bytes(graded))
            if len(self.captures) > 24:
                evicted = self.captures[24:]
                self.captures = self.captures[:24]
                for old in evicted:
                    self._capture_rgba_cache.pop(old.png_name, None)
            self.playback_index = 0
        return rec

    # ---- Safe Capture Download Resolution -----------------------------------

    def resolve_capture_path(self, raw_filename: str) -> Path | None:
        """Return a verified, non-symlink path strictly inside ``self.out_dir`` or ``None``."""
        if not raw_filename or any(ch in raw_filename for ch in ("\x00", "\r", "\n", "/", "\\")):
            return None
        if ".." in raw_filename:
            return None
        if not _SAFE_CAPTURE_NAME_RE.match(raw_filename):
            return None
        root = self.out_dir.resolve()
        candidate = root / raw_filename
        if candidate.is_symlink() or not candidate.is_file():
            return None
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            return None
        if resolved.parent != root:
            return None
        return resolved

    # ---- Atomic Two-Phase Control Mutations ---------------------------------

    def apply_control(self, payload: dict[str, Any]) -> tuple[dict[str, Any], CaptureRecord | None]:
        """Validate and atomically apply a JSON control payload, returning ``(state, capture)``."""
        if not isinstance(payload, dict):
            raise ValueError("control payload must be a JSON object")

        # Phase 1: Parse and validate EVERY field before mutating any state.
        action: str | None = None
        if "action" in payload:
            act = payload["action"]
            if not isinstance(act, str):
                raise ValueError("action must be a string")
            if act not in ("reset", "capture"):
                raise ValueError(f"unknown action: {act!r}")
            action = act

        scene_source_val: str | None = None
        if "scene_source" in payload:
            ss = payload["scene_source"]
            if not isinstance(ss, str):
                raise ValueError("scene_source must be a string")
            ss_low = ss.strip().lower()
            if ss_low not in ("synthetic", "uploaded"):
                raise ValueError(f"unknown scene_source: {ss!r}")
            if ss_low == "uploaded" and self._uploaded_photo is None:
                raise ValueError("no uploaded photo loaded yet")
            scene_source_val = ss_low

        screen_val: str | None = None
        if "screen" in payload:
            sc = payload["screen"]
            if not isinstance(sc, str):
                raise ValueError("screen must be a string")
            sc_clean = sc.strip()
            if sc_clean not in FIRMWARE_SCREEN_BY_NAME and sc_clean not in _EXTRA_ALLOWED_SCREENS:
                raise ValueError(f"unknown Leica screen: {sc!r}")
            screen_val = sc_clean

        has_focus_infinity = "focus_infinity" in payload
        focus_infinity_val = (
            _parse_bool(payload["focus_infinity"], "focus_infinity")
            if has_focus_infinity
            else None
        )

        has_focus_dist = "focus_distance_m" in payload
        focus_dist_inf = False
        focus_dist_val: float | None = None
        if has_focus_dist:
            val = payload["focus_distance_m"]
            if isinstance(val, str) and val.strip().lower() in ("inf", "infinity"):
                focus_dist_inf = True
            else:
                focus_dist_val = _parse_finite_float(val, "focus_distance_m", 0.7, 10.0)

        has_focus_delta = "focus_delta_m" in payload
        focus_delta_val = (
            _parse_finite_float(payload["focus_delta_m"], "focus_delta_m", -5.0, 5.0)
            if has_focus_delta
            else None
        )

        has_aperture = "f_number" in payload or "aperture" in payload
        aperture_val: float | None = None
        if "f_number" in payload:
            aperture_val = _parse_finite_float(payload["f_number"], "f_number", 0.95, 22.0)
        if "aperture" in payload:
            ap_alt = _parse_finite_float(payload["aperture"], "aperture", 0.95, 22.0)
            if aperture_val is None:
                aperture_val = ap_alt

        has_subject_dist = "subject_distance_m" in payload
        subject_dist_val = (
            _parse_finite_float(payload["subject_distance_m"], "subject_distance_m", 0.7, 8.0)
            if has_subject_dist
            else None
        )

        new_sensor_mode: SensorMode | None = None
        if "sensor_mode" in payload:
            sm_val = payload["sensor_mode"]
            if not isinstance(sm_val, str):
                raise ValueError("sensor_mode must be a string")
            new_sensor_mode = get_sensor_mode(sm_val)

        new_film_key: str | None = None
        new_film_recipe: FilmRecipe | None = None
        if "film_sim" in payload:
            fs_val = payload["film_sim"]
            if not isinstance(fs_val, str) or not fs_val.strip():
                raise ValueError("film_sim must be a non-empty string")
            norm = fs_val.strip().lower().replace("-", "_").replace(" ", "_")
            if norm in RECIPE_CATALOG:
                new_film_key = norm
                new_film_recipe = RECIPE_CATALOG[norm]
            elif norm in _FILM_SIM_LABELS:
                new_film_key = norm
            elif f"recipe:{norm}" in RECIPE_CATALOG:
                key = f"recipe:{norm}"
                new_film_key = key
                new_film_recipe = RECIPE_CATALOG[key]
            else:
                raise ValueError(f"unknown film_sim: {fs_val!r}")

        color_chrome_val = (
            _parse_finite_float(payload["color_chrome"], "color_chrome", 0.0, 1.0)
            if "color_chrome" in payload
            else None
        )
        color_chrome_blue_val = (
            _parse_finite_float(payload["color_chrome_blue"], "color_chrome_blue", 0.0, 1.0)
            if "color_chrome_blue" in payload
            else None
        )
        grain_val = (
            _parse_finite_float(payload["grain"], "grain", 0.0, 1.0)
            if "grain" in payload
            else None
        )
        grain_size_val: str | None = None
        if "grain_size" in payload:
            gs = payload["grain_size"]
            if not isinstance(gs, str) or gs.lower() not in ("small", "large"):
                raise ValueError("grain_size must be 'small' or 'large'")
            grain_size_val = gs.lower()

        contrast_val = (
            _parse_finite_float(payload["contrast"], "contrast", -2.0, 2.0)
            if "contrast" in payload
            else None
        )
        focus_assist_val = (
            _parse_bool(payload["focus_assist"], "focus_assist")
            if "focus_assist" in payload
            else None
        )
        peaking_color_val: str | None = None
        if "peaking_color" in payload:
            pc = payload["peaking_color"]
            if not isinstance(pc, str):
                raise ValueError("peaking_color must be a string")
            pc_low = pc.strip().lower()
            if pc_low != "none" and pc_low not in PEAKING_COLORS:
                raise ValueError(f"invalid peaking_color: {pc!r}")
            peaking_color_val = pc_low

        show_loupe_val = (
            _parse_bool(payload["show_loupe"], "show_loupe")
            if "show_loupe" in payload
            else None
        )
        loupe_zoom_val: int | None = None
        if "loupe_zoom" in payload:
            lz = payload["loupe_zoom"]
            if isinstance(lz, bool) or not isinstance(lz, int) or lz not in (2, 4):
                raise ValueError("loupe_zoom must be 2 or 4")
            loupe_zoom_val = lz

        use_pdaf_val = (
            _parse_bool(payload["use_pdaf"], "use_pdaf")
            if "use_pdaf" in payload
            else None
        )
        use_dfd_val = (
            _parse_bool(payload["use_dfd"], "use_dfd")
            if "use_dfd" in payload
            else None
        )
        save_dng_val = (
            _parse_bool(payload["save_dng"], "save_dng")
            if "save_dng" in payload
            else None
        )
        clear_touch_roi_val = (
            _parse_bool(payload["clear_touch_roi"], "clear_touch_roi")
            if "clear_touch_roi" in payload
            else False
        )

        touch_coords: tuple[int, int, float, float] | None = None
        if "touch" in payload:
            touch_obj = payload["touch"]
            if not isinstance(touch_obj, dict):
                raise ValueError("touch must be a JSON object with x and y")
            normalized = _parse_bool(touch_obj.get("normalized", False), "touch.normalized")
            if normalized:
                nx = _parse_finite_float(touch_obj.get("x"), "touch.x", 0.0, 1.0)
                ny = _parse_finite_float(touch_obj.get("y"), "touch.y", 0.0, 1.0)
                px = int(round(nx * (self.vf_width - 1)))
                py = int(round(ny * (self.vf_height - 1)))
            else:
                px = int(round(_parse_finite_float(touch_obj.get("x"), "touch.x", 0.0, float(self.vf_width))))
                py = int(round(_parse_finite_float(touch_obj.get("y"), "touch.y", 0.0, float(self.vf_height))))
                px = max(0, min(self.vf_width - 1, px))
                py = max(0, min(self.vf_height - 1, py))
                nx = px / max(1.0, float(self.vf_width - 1))
                ny = py / max(1.0, float(self.vf_height - 1))
            touch_coords = (px, py, nx, ny)

        button_name: str | None = None
        if "button" in payload:
            btn = payload["button"]
            if not isinstance(btn, str):
                raise ValueError("button must be a string")
            btn_up = btn.strip().upper()
            if btn_up not in BUTTON_TO_LEICA_KEY:
                raise ValueError(f"unknown hardware button: {btn_up!r}")
            button_name = btn_up

        # Phase 2: All inputs are valid — commit mutations atomically under lock.
        capture_rec: CaptureRecord | None = None
        do_capture = False
        capture_from_button = False
        wait_fw_burst = False
        with self._lock:
            scene_changed = False
            grade_changed = False

            if action == "reset":
                self.focus_distance_m = 2.0
                self.focus_infinity = False
                self.f_number = 1.4
                self.subject_distance_m = 2.0
                self.custom_roi = None
                self.playback_open = False
                self.synthetic_menu_open = False
                self.focus_assistant.reset_history()
                scene_changed = True

            if scene_source_val is not None and scene_source_val != self.scene_source:
                self.scene_source = scene_source_val
                self.playback_open = False
                self.custom_roi = None
                self.focus_assistant.reset_history()
                self.menu_hint = ""
                scene_changed = True

            if screen_val is not None:
                self.playback_open = False
                self.synthetic_menu_open = not self.is_firmware_mode and screen_val not in ("LV_Photo_info", "OFF")
                self._fw_requested_screen = screen_val
                info = FIRMWARE_SCREEN_BY_NAME.get(screen_val)
                self.menu_hint = info["note"] or info["label"] if info else screen_val
                if self.is_firmware_mode:
                    wait_fw_burst = self._queue_fw_screen(screen_val)
                grade_changed = True

            if has_focus_infinity and focus_infinity_val is not None:
                self.focus_infinity = focus_infinity_val
                scene_changed = True

            if has_focus_dist:
                if focus_dist_inf:
                    self.focus_infinity = True
                elif focus_dist_val is not None:
                    self.focus_distance_m = focus_dist_val
                    self.focus_infinity = False
                scene_changed = True

            if has_focus_delta and focus_delta_val is not None:
                if self.focus_infinity:
                    base = 10.0
                    self.focus_infinity = False
                else:
                    base = self.focus_distance_m
                nxt = base + focus_delta_val
                if nxt > 10.0:
                    self.focus_infinity = True
                    self.focus_distance_m = 10.0
                else:
                    self.focus_distance_m = max(0.7, min(10.0, round(nxt, 3)))
                    self.focus_infinity = False
                scene_changed = True

            if has_aperture and aperture_val is not None:
                if aperture_val != self.f_number:
                    self.focus_assistant.reset_history()  # sharpness is only comparable at one aperture
                self.f_number = aperture_val
                scene_changed = True

            if has_subject_dist and subject_dist_val is not None:
                self.subject_distance_m = subject_dist_val
                self.focus_assistant.reset_history()
                scene_changed = True

            if new_sensor_mode is not None and new_sensor_mode.key != self.sensor_mode.key:
                self.sensor_mode = new_sensor_mode
                self.focus_assistant.reset_history()
                scene_changed = True
                if self.is_firmware_mode:
                    self._fw_send("sensor_mode", new_sensor_mode.key)

            if new_film_key is not None:
                self.film_sim_key = new_film_key
                if new_film_recipe is not None:
                    self.color_chrome = new_film_recipe.color_chrome
                    self.color_chrome_blue = new_film_recipe.color_chrome_blue
                    self.grain = new_film_recipe.grain
                    self.grain_size = new_film_recipe.grain_size
                    self.contrast = 0.0
                grade_changed = True

            if color_chrome_val is not None:
                self.color_chrome = color_chrome_val
                grade_changed = True

            if color_chrome_blue_val is not None:
                self.color_chrome_blue = color_chrome_blue_val
                grade_changed = True

            if grain_val is not None:
                self.grain = grain_val
                grade_changed = True

            if grain_size_val is not None:
                self.grain_size = grain_size_val
                grade_changed = True

            if contrast_val is not None:
                self.contrast = contrast_val
                grade_changed = True

            look_values = (new_film_key, color_chrome_val, color_chrome_blue_val, grain_val, grain_size_val, contrast_val)
            if any(v is not None for v in look_values) and self.is_firmware_mode and self._is_firmware_menu_active():
                self._send_look()

            if focus_assist_val is not None:
                self.focus_assist_enabled = focus_assist_val
                grade_changed = True

            if peaking_color_val is not None:
                self.peaking_color = peaking_color_val
                grade_changed = True

            if show_loupe_val is not None:
                self.show_loupe = show_loupe_val
                grade_changed = True

            if loupe_zoom_val is not None:
                self.loupe_zoom = loupe_zoom_val
                grade_changed = True

            if use_pdaf_val is not None and use_pdaf_val != self.use_pdaf:
                self.use_pdaf = use_pdaf_val
                scene_changed = True

            if use_dfd_val is not None and use_dfd_val != self.use_dfd:
                self.use_dfd = use_dfd_val
                self.focus_assistant.reset_history()
                scene_changed = True

            if save_dng_val is not None:
                self.save_dng = save_dng_val

            if clear_touch_roi_val:
                self.custom_roi = None
                self.focus_assistant.reset_history()
                scene_changed = True

            if touch_coords is not None:
                self._handle_touch(*touch_coords)
                scene_changed = True

            if button_name is not None:
                btn_cap, btn_scene, btn_grade, btn_burst = self._handle_button(button_name)
                if btn_cap:
                    do_capture = True
                    capture_from_button = True
                if btn_scene:
                    scene_changed = True
                if btn_grade:
                    grade_changed = True
                if btn_burst:
                    wait_fw_burst = True

            if action == "capture" and not do_capture:
                self.playback_open = False
                do_capture = True
                grade_changed = True

            if scene_changed:
                self._scene_dirty = True
            if grade_changed:
                self._grade_dirty = True

        # Run high-res shutter capture completely outside _lock so viewfinder/firmware never stall
        if do_capture:
            capture_rec = self.capture_shutter()
            if capture_from_button:
                with self._lock:
                    self.menu_hint = f"Saved {capture_rec.png_name}."

        # Allow the firmware worker a short burst to flush the new Leica RTOS OSD immediately
        if wait_fw_burst and self._fw_boot_stage == "running":
            self._fw_burst_done.wait(timeout=0.75)

        with self._lock:
            self._ensure_rendered()
            return self.get_state(), capture_rec

    def _handle_touch(self, px: int, py: int, nx: float, ny: float) -> None:
        self.last_touch = {
            "x": px,
            "y": py,
            "nx": round(nx, 4),
            "ny": round(ny, 4),
            "count": int(self.last_touch.get("count", 0)) + 1,
        }
        if self.is_firmware_mode:
            lcd_x = int(round(nx * (FIRMWARE_OSD_WIDTH - 1)))
            lcd_y = int(round(ny * (FIRMWARE_OSD_HEIGHT - 1)))
            self._fw_send("touch", (lcd_x, lcd_y))

        if self.playback_open or self.synthetic_menu_open or self._is_firmware_menu_active():
            return  # the tap was on a menu or a saved picture, not on the scene

        # If tap lands on the detected portrait subject, keep Face/Eye detection active;
        # otherwise focus-evaluate a 24% ROI centered on the tapped depth plane.
        self.focus_assistant.reset_history()
        ass = self._cached_assessment
        if ass is not None and ass.subject is not None:
            bx, by, bw, bh = ass.subject.bbox
            pad_x = max(12, bw // 4)
            pad_y = max(12, bh // 4)
            if (bx - pad_x) <= px <= (bx + bw + pad_x) and (by - pad_y) <= py <= (by + bh + pad_y):
                self.custom_roi = None
                return
        rw = max(40, int(round(self.vf_width * 0.24)))
        rh = max(32, int(round(self.vf_height * 0.24)))
        rx = max(0, min(self.vf_width - rw, px - rw // 2))
        ry = max(0, min(self.vf_height - rh, py - rh // 2))
        self.custom_roi = (rx, ry, rw, rh)

    def _cycle_film_sim(self, step: int) -> None:
        all_keys = [k for k, _ in FILM_SIMULATIONS] + list(RECIPE_CATALOG.keys())
        try:
            idx = all_keys.index(self.film_sim_key)
        except ValueError:
            idx = 0
        next_key = all_keys[(idx + step) % len(all_keys)]
        self.film_sim_key = next_key
        if next_key in RECIPE_CATALOG:
            rcp = RECIPE_CATALOG[next_key]
            self.color_chrome = rcp.color_chrome
            self.color_chrome_blue = rcp.color_chrome_blue
            self.grain = rcp.grain
            self.grain_size = rcp.grain_size
            self.contrast = 0.0
        self.menu_hint = f"Look: {self._active_film_label()}"

    def _send_look(self) -> None:
        """Tell the firmware's Film style menu which look and values are in use here."""
        self._fw_send("look", FilmProfile(
            self._active_film_label()[:18], self.film_sim_key, "LUT",
            color_chrome=self.color_chrome, color_chrome_blue=self.color_chrome_blue,
            grain=self.grain, grain_size=self.grain_size, contrast=self.contrast))

    def _queue_fw_screen(self, screen_name: str) -> bool:
        self._fw_requested_screen = screen_name
        self._fw_burst_done.clear()
        if screen_name == "Menu_Image_Properties":
            self._send_look()
        self._fw_send("show_screen", screen_name)
        return self._fw_in_run

    def _handle_button(self, name: str) -> tuple[bool, bool, bool, bool]:
        """Handle one physical M11 button press; returns ``(do_capture, scene_dirty, grade_dirty, wait_burst)``."""
        if name not in BUTTON_TO_LEICA_KEY:
            raise ValueError(f"unknown hardware button: {name!r}")
        leica_key = BUTTON_TO_LEICA_KEY[name]
        self.last_button = {
            "name": name,
            "leica_key": leica_key,
            "count": int(self.last_button.get("count", 0)) + 1,
        }

        if name == "SHUTTER":
            self.playback_open = False
            self.synthetic_menu_open = False
            return True, False, True, self._is_firmware_menu_active() and self._queue_fw_screen("LV_Photo_info")

        if name == "PLAY":
            self.playback_open = not self.playback_open
            if self.playback_open:
                self.synthetic_menu_open = False
                self.playback_index = 0
                if self.captures:
                    self.menu_hint = f"{self.captures[0].png_name}, 1 of {len(self.captures)}"
                else:
                    self.menu_hint = "No pictures yet."
            else:
                self.menu_hint = "Back to live view."
            return False, False, True, False

        if name == "HALF_SHUTTER":
            self.playback_open = False
            self.synthetic_menu_open = False
            if self.is_firmware_mode:
                if self._is_firmware_menu_active():
                    wait_b = self._queue_fw_screen("LV_Photo_info")
                    self.menu_hint = "Back to live view."
                    return False, True, True, wait_b
            self.menu_hint = "Checked focus again."
            return False, True, True, False

        # Playback browsing overrides D-pad / MENU / FN cleanly
        if self.playback_open:
            if name in ("MENU", "CENTER"):
                self.playback_open = False
                self.menu_hint = "Back to live view."
                return False, False, True, False
            if name in ("LEFT", "RIGHT") and self.captures:
                delta = 1 if name == "RIGHT" else -1
                self.playback_index = (self.playback_index + delta) % len(self.captures)
                cur = self.captures[self.playback_index]
                self.menu_hint = f"{cur.png_name}, {self.playback_index + 1} of {len(self.captures)}"
                return False, False, True, False
            return False, False, True, False

        # Live Firmware Mode hardware button routing
        if self.is_firmware_mode:
            if name == "MENU":
                cur_scr = FIRMWARE_SCREEN_BY_ID.get(self._fw_active_screen_id, self._fw_requested_screen)
                try:
                    idx = _MENU_BUTTON_CYCLE.index(cur_scr)
                    next_scr = _MENU_BUTTON_CYCLE[(idx + 1) % len(_MENU_BUTTON_CYCLE)]
                except ValueError:
                    next_scr = "LV_Photo_info"
                info = FIRMWARE_SCREEN_BY_NAME.get(next_scr)
                self.menu_hint = info["note"] or info["label"] if info else next_scr
                return False, False, True, self._queue_fw_screen(next_scr)

            if name == "FN":
                cur_scr = FIRMWARE_SCREEN_BY_ID.get(self._fw_active_screen_id, self._fw_requested_screen)
                next_scr = "LV_Photo_info" if cur_scr == "Menu_Image_Properties" else "Menu_Image_Properties"
                self.menu_hint = FIRMWARE_SCREEN_BY_NAME[next_scr]["label"]
                return False, False, True, self._queue_fw_screen(next_scr)

            # When a real Leica menu is open, D-pad drives the RTOS menu directly!
            if self._is_firmware_menu_active():
                if self._fw_active_screen_id != FIRMWARE_SCREEN_BY_NAME["Menu_Image_Properties"]["id"]:
                    self.menu_hint = "This screen has nothing to select."
                    return False, False, False, False
                self._fw_burst_done.clear()
                self._fw_send("key", leica_key)
                self.menu_hint = f"Sent {leica_key} to the firmware."
                return False, False, True, self._fw_in_run

            # In live view the D-pad works the simulated lens and look. The firmware must not see it:
            # it answers any key there by opening an empty playback screen.

        if self.synthetic_menu_open and name in ("UP", "DOWN"):
            self.menu_index = (self.menu_index + (1 if name == "DOWN" else -1)) % len(self._menu_rows())
            row, value = self._menu_rows()[self.menu_index]
            self.menu_hint = f"{row.capitalize()}: {value}"
            return False, False, True, False
        if self.synthetic_menu_open and name in ("LEFT", "RIGHT", "CENTER"):
            return False, self._change_menu_value(-1 if name == "LEFT" else 1), True, False

        # Shared Live-View / Synthetic Mode physical button responses
        if name == "MENU":
            self.synthetic_menu_open = not self.synthetic_menu_open
            self.menu_hint = "Menu" if self.synthetic_menu_open else "Back to live view."
            return False, False, True, False

        if name == "FN":
            self.synthetic_menu_open = False
            self._cycle_film_sim(1)
            self.menu_hint = f"Look: {self._active_film_label()}"
            return False, False, True, False

        if name in ("LEFT", "RIGHT"):
            self._cycle_film_sim(1 if name == "RIGHT" else -1)
            return False, False, True, False

        if name in ("UP", "DOWN"):
            delta = 0.15 if name == "UP" else -0.15
            if self.focus_infinity:
                base = 10.0
                self.focus_infinity = False
            else:
                base = self.focus_distance_m
            nxt = base + delta
            if nxt > 10.0:
                self.focus_infinity = True
                self.focus_distance_m = 10.0
                self.menu_hint = "Focused at infinity."
            else:
                self.focus_distance_m = max(0.7, min(10.0, round(nxt, 2)))
                self.focus_infinity = False
                self.menu_hint = f"Focused at {self.focus_distance_m:.2f} m."
            return False, True, False, False

        if name == "CENTER":
            self.custom_roi = None
            self.focus_infinity = False
            self.focus_distance_m = self.subject_distance_m
            self.menu_hint = f"Focused on the subject, {self.subject_distance_m:.2f} m."
            return False, True, False, False

        return False, False, False, False

    # ---- State Serialization ------------------------------------------------

    def _note_watched(self) -> None:
        """Remember that someone is looking, and restart the emulator if it had paused."""
        previous, self._last_watched = self._last_watched, time.monotonic()
        if self._last_watched - previous > FIRMWARE_IDLE_AFTER_S:
            self._fw_wakeup.set()

    def get_state(self) -> dict[str, Any]:
        self._note_watched()
        with self._lock:
            self._ensure_rendered()
            optics = self._build_optics()
            dof_near, dof_far = optics.depth_of_field_m()
            hyperfocal = optics.hyperfocal_distance_m()
            coc_px = optics.signed_coc_px(self.subject_distance_m, self.vf_width)
            pdaf_disp = optics.pdaf_disparity_px(self.subject_distance_m, self.vf_width)
            ass = self._cached_assessment
            assert ass is not None

            subj_dict: dict[str, Any] | None = None
            if ass.subject is not None:
                subj_dict = {
                    "kind": ass.subject.kind,
                    "bbox": list(ass.subject.bbox),
                    "target_point": list(ass.subject.target_point),
                    "confidence": round(ass.subject.confidence, 3),
                    "track_id": ass.subject.track_id,
                    "eyes": [list(pt) for pt in ass.subject.eyes],
                }
            cues_dict = {
                k: {
                    "score": round(v.score, 3),
                    "confidence": round(v.confidence, 3),
                    "raw_value": round(v.raw_value, 3),
                    "detail": v.detail,
                }
                for k, v in ass.cues.items()
            }

            simd_raw = _simd.backend_info()
            simd_info = {
                "available": bool(simd_raw.get("available", False)),
                "arch": str(simd_raw.get("arch", "python")),
            }

            eff_ms = self._render_ema_ms if self._render_ema_ms > 0.0 else self._last_render_ms
            est_fps = round(1000.0 / eff_ms, 1) if eff_ms > 0.0 else 0.0

            isp_telemetry = self._fw_telemetry.get("isp") if self.is_firmware_mode else {
                "attached": False,
                "source": "synthetic",
                "blocks": {
                    "sro": {
                        "mode": self.sensor_mode.binning,
                        "readout": f"{self.sensor_mode.sensor_readout_width}x{self.sensor_mode.sensor_readout_height}",
                        "output": f"{self.sensor_mode.width}x{self.sensor_mode.height}",
                    },
                    "b2r": {
                        "cfa": self.sensor_mode.cfa,
                        "bit_depth": self.sensor_mode.bit_depth,
                        "monochrome": self.sensor_mode.is_monochrome,
                    },
                    "r2y": {
                        "lut": self._active_film_label(),
                        "color_chrome": round(self.color_chrome, 2),
                        "color_chrome_blue": round(self.color_chrome_blue, 2),
                        "grain": round(self.grain, 2),
                    },
                    "imx455": {
                        "sensor": self.sensor_mode.sensor_name,
                        "fps": self.sensor_mode.fps,
                        "readout_ms": self.sensor_mode.readout_ms,
                    },
                },
            }

            active_screen_name = FIRMWARE_SCREEN_BY_ID.get(
                self._fw_active_screen_id, self._fw_requested_screen
            )

            return {
                "mode": "firmware" if self.is_firmware_mode else "synthetic",
                "firmware": {
                    "loaded": self.is_firmware_mode,
                    "name": self._firmware_path.name if self._firmware_path else None,
                    "boot_stage": self._fw_boot_stage,
                    "boot_error": self._fw_boot_error,
                    "last_error": self._fw_last_error,
                    "ready": self._fw_boot_stage == "running" and self._fw_in_run,
                    "active_screen_id": self._fw_active_screen_id if self.is_firmware_mode else None,
                    "active_screen": active_screen_name if self.is_firmware_mode else None,
                    "menu_active": self._is_firmware_menu_active(),
                    "screens": list(FIRMWARE_SCREENS),
                },
                "scene": {
                    "source": self.scene_source,
                    "version": self.scene_version,
                    "has_uploaded_photo": self._uploaded_photo is not None,
                    "uploaded_name": self._uploaded_photo_name,
                },
                "frame_seq": self._frame_seq,
                "viewfinder": {
                    "width": self._output_width,
                    "height": self._output_height,
                    "scene_width": self.vf_width,
                    "scene_height": self.vf_height,
                    "render_ms": round(self._last_render_ms, 2),
                    "avg_render_ms": round(eff_ms, 2),
                    "fps": est_fps,
                },
                "sensor_mode": _sensor_mode_dict(self.sensor_mode),
                "sensor_modes": [_sensor_mode_dict(m) for m in list_sensor_modes()],
                "optics": {
                    "focal_mm": self.focal_mm,
                    "f_number": self.f_number,
                    "focus_distance_m": None if self.focus_infinity else round(self.focus_distance_m, 3),
                    "focus_infinity": self.focus_infinity,
                    "subject_distance_m": round(self.subject_distance_m, 3),
                    "foreground_distance_m": round(self._plane_distances()[0], 3),
                    "background_distance_m": round(self._plane_distances()[1], 3),
                    "dof_near_m": round(dof_near, 3) if math.isfinite(dof_near) else None,
                    "dof_far_m": round(dof_far, 3) if math.isfinite(dof_far) else None,
                    "hyperfocal_m": round(hyperfocal, 2),
                    "signed_coc_px": round(coc_px, 2),
                    "pdaf_disparity_px": round(pdaf_disp, 2),
                },
                "focus": {
                    "state": ass.state.value,
                    "defocus_score": round(ass.defocus_score, 3),
                    "sharpness": round(ass.sharpness, 2),
                    "confidence": round(ass.confidence, 3),
                    "method": ass.method,
                    "guidance": ass.guidance,
                    "subject": subj_dict,
                    "roi": list(ass.roi),
                    "cues": cues_dict,
                },
                "focus_assist": {
                    "enabled": self.focus_assist_enabled,
                    "peaking_color": self.peaking_color,
                    "show_loupe": self.show_loupe,
                    "loupe_zoom": self.loupe_zoom,
                    "use_pdaf": self.use_pdaf,
                    "use_dfd": self.use_dfd,
                    "custom_roi": list(self.custom_roi) if self.custom_roi else None,
                },
                "film": {
                    "active_key": self.film_sim_key,
                    "active_label": self._active_film_label(),
                    "is_recipe": self.film_sim_key in RECIPE_CATALOG,
                    "color_chrome": round(self.color_chrome, 2),
                    "color_chrome_blue": round(self.color_chrome_blue, 2),
                    "grain": round(self.grain, 2),
                    "grain_size": self.grain_size,
                    "contrast": round(self.contrast, 2),
                    "simulations": [{"key": k, "label": lbl} for k, lbl in FILM_SIMULATIONS],
                    "recipes": [
                        {
                            "key": k,
                            "label": r.name,
                            "base_sim": r.base_sim,
                            "grain": r.grain,
                            "color_chrome": r.color_chrome,
                        }
                        for k, r in RECIPE_CATALOG.items()
                    ],
                },
                "capture": {
                    "save_dng": self.save_dng,
                    "count": self.capture_total,
                    "recent": [c.to_dict() for c in self.captures],
                },
                "last_button": dict(self.last_button),
                "last_touch": dict(self.last_touch),
                "playback_open": self.playback_open,
                "playback_index": self.playback_index,
                "synthetic_menu_open": self.synthetic_menu_open,
                "menu_hint": self.menu_hint,
                "telemetry": {
                    "simd": simd_info,
                    "isp": isp_telemetry,
                    "firmware_hw": self._fw_telemetry.get("hw", {}) if self.is_firmware_mode else {},
                },
            }

    # ---- Background Live Firmware Emulation Worker --------------------------

    def _firmware_worker(self) -> None:
        """Own and step ``VirtualM11`` exclusively on one thread for live firmware mode."""
        try:
            from .camera import VirtualM11
            from .menu import GUI_ACTIVE_SCREEN_VA

            cam = VirtualM11(
                self._firmware,
                sensor_mode=self.sensor_mode,
                menu_mode="image_properties",
                include_builtin_recipes=True,
            )
            pmc_uart = cam.main.models.get("pmc_uart")
            with self._lock:
                if self._cached_scene_rgba is not None:
                    w, h = self.vf_width, self.vf_height
                    y_pl, uv_pl = rgba_to_nv12(self._cached_scene_rgba, w, h)
                    cam.set_scene_nv12(bytes(y_pl), bytes(uv_pl), w, h)
                else:
                    cam.set_scene_chart(self.vf_width, self.vf_height)
                self._fw_boot_stage = "running"

            last_osd_key: tuple[int, int] = (-1, 0)
            menu_profile = cam.menu.active_profile
            boot_screen_sent = False
            pending_screen_target: int | None = None
            mips_prev_insns = sum(c.executed for c in cam.main.cores)
            mips_prev_ts = time.perf_counter()
            emulation_mips = 0.0

            while not self._fw_stop.is_set():
                self._fw_wakeup.clear()
                had_interactive_event = False
                need_burst = False

                while True:
                    try:
                        kind, arg = self._fw_queue.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        if kind == "key":
                            cam.press_key(str(arg))
                            had_interactive_event = True
                            need_burst = True
                        elif kind == "show_screen":
                            scr_name = str(arg)
                            cam.send_hsk(f"gui_show_screen;{scr_name}")
                            scr_info = FIRMWARE_SCREEN_BY_NAME.get(scr_name)
                            pending_screen_target = scr_info["id"] if scr_info is not None else None
                            had_interactive_event = True
                            need_burst = True
                        elif kind == "touch":
                            tx, ty = arg
                            cam.touch(int(tx), int(ty), pressed=True)
                            cam.touch(int(tx), int(ty), pressed=False)
                            had_interactive_event = True
                            need_burst = True
                        elif kind == "look":
                            cam.menu.select(arg)
                            menu_profile = cam.menu.active_profile
                            need_burst = True
                        elif kind == "sensor_mode":
                            cam.set_sensor_mode(str(arg))
                    except Exception as error:  # one bad event must not stop the emulator
                        self._fw_last_error = f"{kind} {arg}: {error}"

                with self._lock:
                    scene, self._fw_scene = self._fw_scene, None
                if scene is not None:
                    sw, sh, sy, suv = scene
                    cam.set_scene_nv12(sy, suv, sw, sh)

                in_run = cam.main.time >= 45_000_000
                if in_run and not boot_screen_sent:
                    boot_screen_sent = True
                    # Clean Leica M11 Live View boot screen (LV_Photo_info #43, NOT menu #35)
                    try:
                        cam.send_hsk("gui_show_screen;LV_Photo_info")
                        pending_screen_target = 43
                        need_burst = True
                    except Exception as error:
                        self._fw_last_error = f"opening live view: {error}"

                if need_burst and in_run:
                    # High-priority burst: pump RTOS until UART drained & fresh OSD flush arrives
                    start_flushes = cam.osd_flushes
                    for _ in range(14):
                        if self._fw_stop.is_set():
                            return
                        cam.rig.run(max_instructions=400_000)
                        uart_empty = pmc_uart is None or not pmc_uart.rx[0]
                        cur_scr = (
                            cam.main.read(GUI_ACTIVE_SCREEN_VA, 1)[0]
                            if cam.main.is_mapped(GUI_ACTIVE_SCREEN_VA)
                            else 0
                        )
                        target_ok = pending_screen_target is None or cur_scr == pending_screen_target
                        if uart_empty and cam.osd_flushes > start_flushes and target_ok:
                            break
                    pending_screen_target = None
                else:
                    slice_budget = 250_000 if (in_run and not had_interactive_event) else 600_000
                    cam.rig.run(max_instructions=slice_budget)

                # Decode native 1080x720 Leica RTOS OSD framebuffer ONLY when (osd_flushes, back) changes
                osd_rgba_1080: bytes | None = None
                cur_flushes = cam.osd_flushes
                if cur_flushes != last_osd_key[0] and cam.main.is_mapped(0x4331B490):
                    back = cam.main.read_u32(0x4331B490) or cam.disp.registers.get(0x7440, 0)
                    osd_key = (cur_flushes, back)
                    if back and osd_key != last_osd_key and cam.main.is_mapped(back):
                        raw_w = cam.main.read_u32(0x4331B49C)
                        raw_h = cam.main.read_u32(0x4331B4A0)
                        osd_w = min(raw_w, 1280) if raw_w else 1280
                        osd_h = min(raw_h, 960) if raw_h else 720
                        try:
                            cap_w = min(osd_w, FIRMWARE_OSD_WIDTH)
                            cap_h = min(osd_h, FIRMWARE_OSD_HEIGHT)
                            raw_bytes = cam.main.read(back, osd_w * cap_h * 2)
                            decoded, _coverage = _decode_rgba4444_fast(raw_bytes, osd_w, cap_w, cap_h)
                            if (cap_w, cap_h) != (FIRMWARE_OSD_WIDTH, FIRMWARE_OSD_HEIGHT):
                                osd_rgba_1080 = _resize_rgba_cover(
                                    decoded, cap_w, cap_h, FIRMWARE_OSD_WIDTH, FIRMWARE_OSD_HEIGHT
                                )
                            else:
                                osd_rgba_1080 = decoded
                            last_osd_key = osd_key
                        except Exception as error:
                            self._fw_last_error = f"reading the overlay: {error}"
                            osd_rgba_1080 = None

                # Snapshot live MMIO & RTOS hardware telemetry
                gic = cam.main.models.get("gic")
                top_irqs = (
                    {
                        f"IRQ {irq}": cnt
                        for irq, cnt in sorted(
                            gic.raised.items(), key=lambda kv: -kv[1]
                        )[:8]
                    }
                    if gic is not None
                    else {}
                )
                active_screen = (
                    cam.main.read(GUI_ACTIVE_SCREEN_VA, 1)[0]
                    if cam.main.is_mapped(GUI_ACTIVE_SCREEN_VA)
                    else 0
                )
                total_insns = sum(c.executed for c in cam.main.cores)
                now_ts = time.perf_counter()
                dt_mips = now_ts - mips_prev_ts
                if dt_mips >= 0.15 and total_insns >= mips_prev_insns:
                    inst_mips = ((total_insns - mips_prev_insns) / 1_000_000.0) / dt_mips
                    emulation_mips = (
                        inst_mips if emulation_mips <= 0.0 else (0.6 * emulation_mips + 0.4 * inst_mips)
                    )
                    mips_prev_insns = total_insns
                    mips_prev_ts = now_ts
                hw_snap = {
                    "executed_instructions": total_insns,
                    "emulation_mips": round(emulation_mips, 2),
                    "machine_time": cam.main.time,
                    "cores": len(cam.main.cores),
                    "pro_sen_vd_count": cam.pro_sen.vd_count,
                    "osd_flushes": cur_flushes,
                    "active_screen_id": active_screen,
                    "active_screen": FIRMWARE_SCREEN_BY_ID.get(active_screen, f"screen_{active_screen}"),
                    "disp_y_addr": f"0x{cam.disp.registers.get(0x4210, 0):08x}",
                    "disp_osd_addr": f"0x{cam.disp.registers.get(0x7440, 0):08x}",
                    "touch_commands": len(cam.touch_dev.commands),
                    "jpeg_starts": cam.jpeg.starts,
                    "gic_top_irqs": top_irqs,
                }
                isp_snap = _collect_isp_telemetry(cam.main)

                # Follow what was changed in the firmware's Film style menu, and only that.
                old_profile, menu_profile = menu_profile, cam.menu.active_profile

                with self._lock:
                    self._fw_in_run = in_run
                    if active_screen != self._fw_active_screen_id:
                        self._grade_dirty = True
                    self._fw_active_screen_id = active_screen
                    self._fw_telemetry = {"hw": hw_snap, "isp": isp_snap}
                    if osd_rgba_1080 is not None and osd_rgba_1080 != self._live_osd_rgba:
                        self._live_osd_rgba = osd_rgba_1080
                        self._grade_dirty = True
                    if menu_profile != old_profile:
                        new_look = menu_profile.preset_key != old_profile.preset_key
                        if new_look and (menu_profile.preset_key in RECIPE_CATALOG
                                         or menu_profile.preset_key in _FILM_SIM_LABELS):
                            self.film_sim_key = menu_profile.preset_key
                        for name in ("color_chrome", "color_chrome_blue", "grain", "grain_size", "contrast"):
                            if new_look or getattr(menu_profile, name) != getattr(old_profile, name):
                                setattr(self, name, getattr(menu_profile, name))
                        self._grade_dirty = True

                if need_burst:
                    self._fw_burst_done.set()

                now = time.monotonic()
                if had_interactive_event:
                    self._fw_last_event = now
                elif in_run:
                    if now - self._last_watched > FIRMWARE_IDLE_AFTER_S:
                        self._fw_wakeup.wait()  # until a page asks again, an event arrives or close()
                    else:
                        self._fw_wakeup.wait(0.025 if now - self._fw_last_event < FIRMWARE_IDLE_AFTER_S else 0.1)
        except Exception as exc:
            with self._lock:
                self._fw_boot_stage = "error"
                self._fw_boot_error = str(exc) or type(exc).__name__
            self._fw_burst_done.set()


_UI_DIR = Path(__file__).resolve().parent / "_ui"


@functools.lru_cache(maxsize=1)
def _index_html_template() -> str:
    """The page with its stylesheet and script inlined; only the CSP nonce is left to fill in."""
    html = (_UI_DIR / "index.html").read_text(encoding="utf-8")
    for marker, name in (("/*__APP_CSS__*/", "app.css"), ("/*__APP_JS__*/", "app.js")):
        html = html.replace(marker, (_UI_DIR / name).read_text(encoding="utf-8"))
    return html


# ---------------------------------------------------------------------------
# HTTP Request Handler & Threading Server
# ---------------------------------------------------------------------------

class _M11RequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the Leica M11 Local Web UI and JSON/PNG endpoints."""

    server: "M11WebServer"
    timeout = 30  # seconds a client may stall before its connection is dropped

    def _refusal(self) -> str | None:
        """Why this request must be refused, or ``None`` if it may proceed.

        There is no login, so the danger is another website using the visitor's browser to
        reach this server. A hostile page can point its own domain name at 127.0.0.1, so the
        ``Host`` must be one of ours or a literal IP address. It can also send requests here
        directly, which browsers label with ``Origin`` and ``Sec-Fetch-Site``.
        """
        host = self.headers.get("Host", "")
        if not self.server.accepts_host(host):
            return "unrecognised Host header"
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() != f"http://{host}".lower():
            return "cross-origin request"
        site = self.headers.get("Sec-Fetch-Site", "none").lower()
        if self.path.startswith("/api/") and site not in ("none", "same-origin"):
            return "cross-site request"
        return None

    def _dispatch(self, handler) -> None:
        reason = self._refusal()
        if reason is not None:
            self.close_connection = True
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": reason})
            return
        try:
            handler()
        except (TimeoutError, socket.timeout, ConnectionError):
            self.close_connection = True
        except Exception as error:  # answer the page instead of dropping the connection
            print(f"m11lab ui: {self.command} failed: {type(error).__name__}: {error}", file=sys.stderr)
            message = str(error) if isinstance(error, OSError) else "internal error"
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": message})

    def do_GET(self) -> None:
        self._dispatch(self._get)

    def do_POST(self) -> None:
        self._dispatch(self._post)

    def _etag(self, seq: int, clean: bool) -> str:
        return f'"{self.server.instance_id}-{"clean-" if clean else ""}seq-{seq}"'

    def _split_url(self) -> urllib.parse.SplitResult | None:
        try:
            return urllib.parse.urlsplit(self.path)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid URL"})
            return None

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        if self.server.verbose:
            super().log_message(format, *args)

    def _send_security_headers(self, *, csp_nonce: str | None = None) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
        self.send_header("Permissions-Policy", "camera=(), geolocation=(), microphone=()")
        if csp_nonce is not None:
            csp = (
                "default-src 'self'; "
                f"script-src 'nonce-{csp_nonce}' 'strict-dynamic'; "
                f"style-src 'nonce-{csp_nonce}'; "
                "img-src 'self' blob: data:; "
                "connect-src 'self'; "
                "object-src 'none'; "
                "base-uri 'none'; "
                "frame-ancestors 'none'; "
                "form-action 'self'"
            )
            self.send_header("Content-Security-Policy", csp)

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        raw = json.dumps(data, allow_nan=False).encode("utf-8")
        try:
            self.send_response(status)
            self._send_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
        csp_nonce: str | None = None,
    ) -> None:
        try:
            self.send_response(status)
            self._send_security_headers(csp_nonce=csp_nonce)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _etag_matches(self, etag: str) -> bool:
        inm = self.headers.get("If-None-Match")
        if not inm:
            return False
        for token in inm.split(","):
            cand = token.strip()
            if cand == "*":
                return True
            if cand.startswith("W/"):
                cand = cand[2:].strip()
            if cand == etag:
                return True
        return False

    def _send_not_modified(
        self,
        etag: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        try:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self._send_security_headers()
            self.send_header("Cache-Control", "no-store")
            self.send_header("ETag", etag)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _get(self) -> None:
        parsed = self._split_url()
        if parsed is None:
            return
        raw_path = parsed.path
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

        if raw_path == "/":
            nonce = secrets.token_urlsafe(16)
            html = _index_html_template().replace("__CSP_NONCE__", nonce).encode("utf-8")
            self._send_bytes(
                HTTPStatus.OK,
                html,
                "text/html; charset=utf-8",
                csp_nonce=nonce,
            )
            return

        if raw_path == "/api/state":
            self._send_json(HTTPStatus.OK, self.server.describe())
            return

        if raw_path == "/api/look":
            try:
                png = self.server.session.get_look_png(query.get("key", [""])[0])
            except KeyError:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "unknown film look"})
                return
            self._send_bytes(HTTPStatus.OK, png, "image/png")
            return

        if raw_path == "/api/frame.raw":
            clean_flag = query.get("clean", ["0"])[0] in ("1", "true", "yes")
            if_seq = query.get("if_seq", [None])[0]
            seq, width, height, render_ms = self.server.session.ensure_frame_meta()
            etag = self._etag(seq, clean_flag)
            if self._etag_matches(etag) or (if_seq is not None and if_seq == str(seq)):
                self._send_not_modified(
                    etag,
                    extra_headers={
                        "X-Frame-Seq": str(seq),
                        "X-Frame-Width": str(width),
                        "X-Frame-Height": str(height),
                        "X-Render-Ms": f"{render_ms:.2f}",
                    },
                )
                return
            raw_bytes, width, height, seq, render_ms = self.server.session.get_frame_raw(clean=clean_flag)
            etag = self._etag(seq, clean_flag)
            self._send_bytes(
                HTTPStatus.OK,
                raw_bytes,
                "application/octet-stream",
                extra_headers={
                    "ETag": etag,
                    "X-Frame-Seq": str(seq),
                    "X-Frame-Width": str(width),
                    "X-Frame-Height": str(height),
                    "X-Render-Ms": f"{render_ms:.2f}",
                },
            )
            return

        if raw_path == "/api/frame":
            clean_flag = query.get("clean", ["0"])[0] in ("1", "true", "yes")
            if_seq = query.get("if_seq", [None])[0]
            seq, width, height, render_ms = self.server.session.ensure_frame_meta()
            etag = self._etag(seq, clean_flag)
            if self._etag_matches(etag) or (if_seq is not None and if_seq == str(seq)):
                self._send_not_modified(
                    etag,
                    extra_headers={
                        "X-Frame-Seq": str(seq),
                        "X-Frame-Width": str(width),
                        "X-Frame-Height": str(height),
                        "X-Render-Ms": f"{render_ms:.2f}",
                    },
                )
                return
            png_bytes, seq, render_ms = self.server.session.get_frame_png(clean=clean_flag)
            etag = self._etag(seq, clean_flag)
            self._send_bytes(
                HTTPStatus.OK,
                png_bytes,
                "image/png",
                extra_headers={
                    "ETag": etag,
                    "X-Frame-Seq": str(seq),
                    "X-Frame-Width": str(width),
                    "X-Frame-Height": str(height),
                    "X-Render-Ms": f"{render_ms:.2f}",
                },
            )
            return

        if raw_path.startswith("/api/captures/"):
            raw_segment = raw_path[len("/api/captures/") :]
            if any(ch in raw_segment for ch in ("/", "\\", "\r", "\n", "\x00")) or ".." in raw_segment:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid capture filename"})
                return
            decoded = urllib.parse.unquote(raw_segment)
            if any(ch in decoded for ch in ("\r", "\n", "\x00")) or not _SAFE_CAPTURE_NAME_RE.match(decoded):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid capture filename"})
                return
            target = self.server.session.resolve_capture_path(decoded)
            if target is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "capture not found"})
                return
            data = target.read_bytes()
            ctype = "image/png" if target.suffix.lower() == ".png" else "image/x-adobe-dng"
            self._send_bytes(
                HTTPStatus.OK,
                data,
                ctype,
                extra_headers={"Content-Disposition": f'attachment; filename="{target.name}"'},
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

    def _read_body(self, max_bytes: int) -> tuple[bytes | None, int | None, str | None]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return None, HTTPStatus.LENGTH_REQUIRED, "Content-Length required"
        try:
            length = int(raw_len)
        except ValueError:
            return None, HTTPStatus.BAD_REQUEST, "invalid Content-Length"
        if length < 0:
            return None, HTTPStatus.BAD_REQUEST, "negative Content-Length"
        if length > max_bytes:
            return None, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"payload exceeds {max_bytes} bytes"
        body = self.rfile.read(length) if length > 0 else b""
        if len(body) != length:
            return None, HTTPStatus.BAD_REQUEST, "request body ended early"
        return body, None, None

    def _post(self) -> None:
        parsed = self._split_url()
        if parsed is None:
            return
        content_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()

        if parsed.path == "/api/scene":
            if content_type not in ("image/jpeg", "image/png", "application/octet-stream"):
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"ok": False, "error": "send a JPEG or PNG"})
                return
            raw_body, err_status, err_msg = self._read_body(MAX_SCENE_UPLOAD_BYTES)
            if err_status is not None or raw_body is None:
                self._send_json(err_status or HTTPStatus.BAD_REQUEST, {"ok": False, "error": err_msg or "bad request"})
                return
            raw_fname = urllib.parse.unquote(self.headers.get("X-Filename", "uploaded.jpg"))
            try:
                with self.server.upload_lock:
                    self.server.session.set_uploaded_photo(raw_body, filename=raw_fname)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "state": self.server.describe()})
            return

        if parsed.path != "/api/control":
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
            return

        if content_type != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"ok": False, "error": "send application/json"})
            return
        raw_body, err_status, err_msg = self._read_body(MAX_JSON_BODY_BYTES)
        if err_status is not None or raw_body is None:
            self._send_json(err_status or HTTPStatus.BAD_REQUEST, {"ok": False, "error": err_msg or "bad request"})
            return
        if not raw_body:
            raw_body = b"{}"

        def _reject_non_finite(token: str) -> Any:
            raise ValueError(f"non-finite JSON constant not allowed: {token}")

        try:
            payload = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_non_finite)
        except (ValueError, RecursionError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid JSON: {exc}"})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "JSON body must be an object"})
            return

        try:
            _state, capture_rec = self.server.session.apply_control(payload)
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        resp: dict[str, Any] = {"ok": True, "state": self.server.describe()}
        if capture_rec is not None:
            resp["capture"] = capture_rec.to_dict()
        self._send_json(HTTPStatus.OK, resp)


class M11WebServer(ThreadingHTTPServer):
    """Threaded localhost HTTP server hosting the Leica M11 Local Web UI."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        firmware_path: str | Path | None = None,
        sensor_mode: str | SensorMode = DEFAULT_SENSOR_MODE,
        out_dir: str | Path = DEFAULT_OUT_DIR,
        verbose: bool = False,
    ) -> None:
        if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
            raise ValueError(f"port must be in 0..65535, got {port!r}")
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"host must be a non-empty string, got {host!r}")
        host = host.strip().strip("[]")
        if ":" in host:
            self.address_family = socket.AF_INET6
        self.verbose = bool(verbose)
        self.instance_id = secrets.token_hex(4)  # frame numbers restart with the server; this does not
        self.upload_lock = threading.Lock()
        self._connections = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self._bound_host = host.lower()
        self.session = M11CameraSession(
            firmware_path=firmware_path,
            sensor_mode=sensor_mode,
            out_dir=out_dir,
        )
        try:
            super().__init__((host, port), _M11RequestHandler)
        except BaseException as error:
            self.session.close()
            if isinstance(error, OSError) and error.errno == errno.EADDRINUSE:
                raise OSError(f"port {port} on {host} is already in use; choose another with --port") from None
            raise
        self._serve_thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        display_host = f"[{host}]" if ":" in host else host
        return f"http://{display_host}:{port}/"

    def accepts_host(self, header: str) -> bool:
        """Whether a ``Host`` header names this server rather than some website's domain."""
        try:
            name = (urllib.parse.urlsplit(f"//{header}").hostname or "").lower()
        except ValueError:
            return False
        if name in ("localhost", self._bound_host):
            return True
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            return False

    def describe(self) -> dict[str, Any]:
        return {**self.session.get_state(), "instance": self.instance_id}

    def process_request(self, request, client_address) -> None:
        if not self._connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError, socket.timeout)):
            super().handle_error(request, client_address)

    def start_background(self) -> str:
        """Start serving in a daemon thread and return the server URL."""
        if self._serve_thread is None or not self._serve_thread.is_alive():
            self._serve_thread = threading.Thread(
                target=self.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="m11-webui-http",
                daemon=True,
            )
            self._serve_thread.start()
        return self.url

    def stop(self) -> None:
        """Shut down the HTTP server, close sockets, and stop any firmware worker."""
        try:
            if self._serve_thread is not None and self._serve_thread.is_alive():
                self.shutdown()
                self._serve_thread.join(timeout=3.0)
        finally:
            self.server_close()
            self.session.close()
