# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Image pipeline LUT support: standard .cube 1D/3D LUTs and Leica M11 R2Y/DISP helpers.

Pure Python (standard library only):
- ``CubeLut`` parses and saves standard Adobe/DaVinci/Leica ``.cube`` 1D and 3D LUTs
  with trilinear interpolation and fast RGBA8888 image application.
- ``preset_lut(name)`` generates ready-to-use 3D LUTs
  (``warm_classic``, ``cool_cinema``, ``silver_mono``, ``vivid``,
  ``teal_cinema``, ``identity``).
- ``parse_r2y_cc_matrix`` / ``build_r2y_cc_matrix`` / ``apply_lut_to_r2y_cc_matrix``
  read and customize the M11's 132-byte ``img/data/R2Y_CC0_CM.bin`` 3x3 fixed-point
  color correction matrices loaded by the SC2000A ISP.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

from . import _simd


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _clamp_u8(x: float) -> int:
    v = int(x * 255.0 + 0.5)
    return 0 if v < 0 else (255 if v > 255 else v)


def _srgb_eotf(v: float) -> float:
    """IEC 61966-2-1 sRGB to linear light EOTF."""
    v = _clamp01(v)
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _srgb_oetf(v: float) -> float:
    """IEC 61966-2-1 linear light to sRGB OETF."""
    v = _clamp01(v)
    return 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055


_F32_MAX = 3.4028234663852886e38  # LUT entries are stored as 32-bit floats


def _strip_cube_comment(line: str) -> str:
    """Strip inline `#` comments outside double quotes."""
    in_quotes = False
    for idx, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == "#" and not in_quotes:
            return line[:idx].strip()
    return line.strip()


def _parse_cube_title(rest: str) -> str:
    rest = rest.strip()
    if rest.startswith('"'):
        end_q = rest.find('"', 1)
        if end_q > 0:
            return rest[1:end_q]
        return rest.lstrip('"').strip()
    return rest.split("#", 1)[0].strip()


@dataclass
class CubeLut:
    """1D or 3D color lookup table compatible with the ``.cube`` file format."""

    title: str
    size: int
    is_3d: bool
    table: list[tuple[float, float, float]]
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError(f"LUT size must be >= 2, got {self.size}")
        if len(self.domain_min) != 3 or len(self.domain_max) != 3:
            raise ValueError("LUT domain_min and domain_max must each have 3 components")
        for c in range(3):
            if not (math.isfinite(self.domain_min[c]) and math.isfinite(self.domain_max[c])):
                raise ValueError(
                    f"LUT domain bounds must be finite, got domain_min[{c}]={self.domain_min[c]!r}, "
                    f"domain_max[{c}]={self.domain_max[c]!r}"
                )
            if not (self.domain_min[c] < self.domain_max[c]):
                raise ValueError(
                    f"LUT domain_min[{c}]={self.domain_min[c]} must be < domain_max[{c}]={self.domain_max[c]}"
                )
        expected = self.size ** 3 if self.is_3d else self.size
        if len(self.table) != expected:
            raise ValueError(f"LUT table length {len(self.table)} does not match expected {expected}")
        for idx, entry in enumerate(self.table):
            if len(entry) != 3 or not all(abs(v) <= _F32_MAX for v in entry):
                raise ValueError(f"LUT table entry {idx} must contain 3 finite values, got {entry!r}")
        self._axis_luts: tuple[
            tuple[list[int], list[int], list[float]],
            tuple[list[int], list[int], list[float]],
            tuple[list[int], list[int], list[float]],
        ] | None = None
        self._px_cache: dict[int, bytes] = {}
        self._table_f32: bytes | None = None
        self._lut1d_maps: tuple[bytes, bytes, bytes] | None = None

    def _get_table_f32(self) -> bytes:
        if self._table_f32 is None:
            flat = [v for rgb in self.table for v in rgb]
            self._table_f32 = struct.pack(f"<{len(flat)}f", *flat)
        return self._table_f32

    @classmethod
    def from_text(cls, text: str) -> "CubeLut":
        """Parse a ``.cube`` 1D or 3D LUT from text."""
        text = text.lstrip("\ufeff")  # some editors save .cube files with a byte-order mark
        title = "Untitled"
        size_1d = 0
        size_3d = 0
        has_1d = False
        has_3d = False
        domain_min = (0.0, 0.0, 0.0)
        domain_max = (1.0, 1.0, 1.0)
        table: list[tuple[float, float, float]] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            upper = stripped.upper()
            if upper.startswith("TITLE"):
                title = _parse_cube_title(stripped[5:])
                continue
            line = _strip_cube_comment(stripped)
            if not line:
                continue
            upper = line.upper()
            if upper.startswith("LUT_3D_SIZE"):
                parts = line.split()
                if len(parts) != 2 or parts[0].upper() != "LUT_3D_SIZE":
                    raise ValueError(f"invalid LUT_3D_SIZE directive: {line!r}")
                has_3d = True
                size_3d = int(parts[1])
            elif upper.startswith("LUT_1D_SIZE"):
                parts = line.split()
                if len(parts) != 2 or parts[0].upper() != "LUT_1D_SIZE":
                    raise ValueError(f"invalid LUT_1D_SIZE directive: {line!r}")
                has_1d = True
                size_1d = int(parts[1])
            elif upper.startswith("DOMAIN_MIN"):
                parts = line.split()
                if len(parts) != 4 or parts[0].upper() != "DOMAIN_MIN":
                    raise ValueError(f"invalid DOMAIN_MIN directive: {line!r}")
                domain_min = (float(parts[1]), float(parts[2]), float(parts[3]))
            elif upper.startswith("DOMAIN_MAX"):
                parts = line.split()
                if len(parts) != 4 or parts[0].upper() != "DOMAIN_MAX":
                    raise ValueError(f"invalid DOMAIN_MAX directive: {line!r}")
                domain_max = (float(parts[1]), float(parts[2]), float(parts[3]))
            elif upper.startswith(("LUT_3D_INPUT_RANGE", "LUT_1D_INPUT_RANGE")):
                parts = line.split()
                if len(parts) != 3:
                    raise ValueError(f"invalid input range directive: {line!r}")
                domain_min = (float(parts[1]),) * 3
                domain_max = (float(parts[2]),) * 3
            elif upper.startswith("LUT_"):
                continue
            else:
                parts = line.split()
                if len(parts) != 3:
                    raise ValueError(f"malformed .cube LUT data line (expected 3 values): {line!r}")
                rgb = (float(parts[0]), float(parts[1]), float(parts[2]))
                if not all(abs(x) <= _F32_MAX for x in rgb):  # also false for NaN
                    raise ValueError(f"non-finite LUT table entry: {line!r}")
                table.append(rgb)
        if has_1d and has_3d:
            raise ValueError("invalid .cube file: cannot declare both LUT_1D_SIZE and LUT_3D_SIZE")
        if has_3d:
            return cls(title=title, size=size_3d, is_3d=True, table=table,
                       domain_min=domain_min, domain_max=domain_max)
        if has_1d:
            return cls(title=title, size=size_1d, is_3d=False, table=table,
                       domain_min=domain_min, domain_max=domain_max)
        raise ValueError("missing LUT_3D_SIZE or LUT_1D_SIZE in .cube file")

    @classmethod
    def load(cls, path: str | Path) -> "CubeLut":
        # Titles and comments may be in any encoding; the numbers are always ASCII.
        return cls.from_text(Path(path).read_text(encoding="utf-8", errors="replace"))

    def to_text(self) -> str:
        # The format has no way to escape a quote or a line break inside a title.
        title = " ".join(self.title.replace('"', "'").split())
        lines = [f'TITLE "{title}"']
        if self.domain_min != (0.0, 0.0, 0.0):
            lines.append("DOMAIN_MIN {:.6f} {:.6f} {:.6f}".format(*self.domain_min))
        if self.domain_max != (1.0, 1.0, 1.0):
            lines.append("DOMAIN_MAX {:.6f} {:.6f} {:.6f}".format(*self.domain_max))
        lines.append(f"{'LUT_3D_SIZE' if self.is_3d else 'LUT_1D_SIZE'} {self.size}")
        for r, g, b in self.table:
            lines.append(f"{r:.6f} {g:.6f} {b:.6f}")
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_text(), encoding="utf-8")

    def apply_rgb(self, r: float, g: float, b: float) -> tuple[float, float, float]:
        """Evaluate the LUT on normalized RGB values in [0, 1]."""
        dmin = self.domain_min
        dmax = self.domain_max
        rn = _clamp01((r - dmin[0]) / (dmax[0] - dmin[0]))
        gn = _clamp01((g - dmin[1]) / (dmax[1] - dmin[1]))
        bn = _clamp01((b - dmin[2]) / (dmax[2] - dmin[2]))
        n = self.size
        s = n - 1
        if not self.is_3d:
            out = []
            for c_idx, v in enumerate((rn, gn, bn)):
                pos = v * s
                i0 = min(int(pos), s)
                i1 = min(i0 + 1, s)
                f = pos - i0
                out.append(_clamp01(self.table[i0][c_idx] * (1.0 - f) + self.table[i1][c_idx] * f))
            return (out[0], out[1], out[2])

        # Standard .cube 3D layout: R varies fastest, then G, then B
        rx, gx, bx = rn * s, gn * s, bn * s
        r0, g0, b0 = min(int(rx), s), min(int(gx), s), min(int(bx), s)
        r1, g1, b1 = min(r0 + 1, s), min(g0 + 1, s), min(b0 + 1, s)
        fr, fg, fb = rx - r0, gx - g0, bx - b0

        tbl = self.table
        n2 = n * n
        c000 = tbl[r0 + g0 * n + b0 * n2]
        c100 = tbl[r1 + g0 * n + b0 * n2]
        c010 = tbl[r0 + g1 * n + b0 * n2]
        c110 = tbl[r1 + g1 * n + b0 * n2]
        c001 = tbl[r0 + g0 * n + b1 * n2]
        c101 = tbl[r1 + g0 * n + b1 * n2]
        c011 = tbl[r0 + g1 * n + b1 * n2]
        c111 = tbl[r1 + g1 * n + b1 * n2]

        out_r = _trilerp(c000[0], c100[0], c010[0], c110[0], c001[0], c101[0], c011[0], c111[0], fr, fg, fb)
        out_g = _trilerp(c000[1], c100[1], c010[1], c110[1], c001[1], c101[1], c011[1], c111[1], fr, fg, fb)
        out_b = _trilerp(c000[2], c100[2], c010[2], c110[2], c001[2], c101[2], c011[2], c111[2], fr, fg, fb)
        return (_clamp01(out_r), _clamp01(out_g), _clamp01(out_b))

    def _build_axis_luts(self) -> tuple[
        tuple[list[int], list[int], list[float]],
        tuple[list[int], list[int], list[float]],
        tuple[list[int], list[int], list[float]],
    ]:
        if self._axis_luts is None:
            n = self.size
            s = n - 1
            n2 = n * n
            strides = (1, n, n2)
            dmin = self.domain_min
            dmax = self.domain_max
            axes = []
            for c in range(3):
                span = dmax[c] - dmin[c]
                stride = strides[c]
                i0s = [0] * 256
                i1s = [0] * 256
                fs = [0.0] * 256
                for v in range(256):
                    vn = _clamp01((v / 255.0 - dmin[c]) / span)
                    pos = vn * s
                    i0 = min(int(pos), s)
                    i1 = min(i0 + 1, s)
                    i0s[v] = i0 * stride
                    i1s[v] = i1 * stride
                    fs[v] = pos - i0
                axes.append((i0s, i1s, fs))
            self._axis_luts = (axes[0], axes[1], axes[2])
        return self._axis_luts

    def apply_rgba(self, rgba: bytes | bytearray) -> bytes:
        """Apply the LUT to packed RGBA8888 bytes with full 8-bit precision, preserving alpha."""
        if len(rgba) % 4 != 0:
            raise ValueError(f"RGBA buffer length must be a multiple of 4, got {len(rgba)}")
        if len(rgba) == 0:
            return b""
        if not self.is_3d:
            if self._lut1d_maps is None:
                rmap = bytes(_clamp_u8(self.apply_rgb(i / 255.0, 0.0, 0.0)[0]) for i in range(256))
                gmap = bytes(_clamp_u8(self.apply_rgb(0.0, i / 255.0, 0.0)[1]) for i in range(256))
                bmap = bytes(_clamp_u8(self.apply_rgb(0.0, 0.0, i / 255.0)[2]) for i in range(256))
                self._lut1d_maps = (rmap, gmap, bmap)
            rmap, gmap, bmap = self._lut1d_maps
            if _simd.available():
                return bytes(_simd.apply_lut1d_rgba_simd(rgba, rmap, gmap, bmap))
            out = bytearray(len(rgba))
            for i in range(0, len(rgba), 4):
                out[i] = rmap[rgba[i]]
                out[i + 1] = gmap[rgba[i + 1]]
                out[i + 2] = bmap[rgba[i + 2]]
                out[i + 3] = rgba[i + 3]
            return bytes(out)

        if _simd.available() and self.size <= 256:
            return bytes(
                _simd.apply_cube_lut_rgba_simd(
                    rgba, self._get_table_f32(), self.size, self.domain_min, self.domain_max
                )
            )

        out = bytearray(len(rgba))
        (r_i0, r_i1, r_f), (g_i0, g_i1, g_f), (b_i0, b_i1, b_f) = self._build_axis_luts()
        tbl = self.table
        cache = self._px_cache
        for i in range(0, len(rgba), 4):
            r = rgba[i]
            g = rgba[i + 1]
            b = rgba[i + 2]
            key = (r << 16) | (g << 8) | b
            hit = cache.get(key)
            if hit is not None:
                out[i : i + 3] = hit
                out[i + 3] = rgba[i + 3]
                continue
            r0, r1, fr = r_i0[r], r_i1[r], r_f[r]
            g0, g1, fg = g_i0[g], g_i1[g], g_f[g]
            b0, b1, fb = b_i0[b], b_i1[b], b_f[b]
            c000 = tbl[r0 + g0 + b0]
            c100 = tbl[r1 + g0 + b0]
            c010 = tbl[r0 + g1 + b0]
            c110 = tbl[r1 + g1 + b0]
            c001 = tbl[r0 + g0 + b1]
            c101 = tbl[r1 + g0 + b1]
            c011 = tbl[r0 + g1 + b1]
            c111 = tbl[r1 + g1 + b1]
            out_r = _trilerp(c000[0], c100[0], c010[0], c110[0], c001[0], c101[0], c011[0], c111[0], fr, fg, fb)
            out_g = _trilerp(c000[1], c100[1], c010[1], c110[1], c001[1], c101[1], c011[1], c111[1], fr, fg, fb)
            out_b = _trilerp(c000[2], c100[2], c010[2], c110[2], c001[2], c101[2], c011[2], c111[2], fr, fg, fb)
            px = bytes((_clamp_u8(out_r), _clamp_u8(out_g), _clamp_u8(out_b)))
            if len(cache) < 65536:
                cache[key] = px
            out[i : i + 3] = px
            out[i + 3] = rgba[i + 3]
        return bytes(out)


def _trilerp(c000, c100, c010, c110, c001, c101, c011, c111, fr, fg, fb) -> float:
    c00 = c000 + (c100 - c000) * fr
    c10 = c010 + (c110 - c010) * fr
    c01 = c001 + (c101 - c001) * fr
    c11 = c011 + (c111 - c011) * fr
    c0 = c00 + (c10 - c00) * fg
    c1 = c01 + (c11 - c01) * fg
    return c0 + (c1 - c0) * fb


def _s_curve(x: float, strength: float) -> float:
    if strength == 0.0:
        return x
    smooth = x * x * (3.0 - 2.0 * x)
    return _clamp01(x * (1.0 - strength) + smooth * strength)


def make_3d_lut(title: str, fn, size: int = 17) -> CubeLut:
    """Build a 3D ``CubeLut`` by sampling ``fn(r, g, b) -> (r', g', b')`` on an N^3 grid."""
    if size < 2:
        raise ValueError(f"3D LUT size must be >= 2, got {size}")
    table: list[tuple[float, float, float]] = []
    denom = float(size - 1)
    for bi in range(size):
        b = bi / denom
        for gi in range(size):
            g = gi / denom
            for ri in range(size):
                r = ri / denom
                rr, gg, bb = fn(r, g, b)
                table.append((_clamp01(rr), _clamp01(gg), _clamp01(bb)))
    return CubeLut(title=title, size=size, is_3d=True, table=table)


def preset_lut(name: str, size: int = 17) -> CubeLut:
    """Create a built-in 3D LUT by preset name."""
    key = name.lower().replace("-", "_").replace(" ", "_")

    if key == "identity":
        return make_3d_lut("Identity", lambda r, g, b: (r, g, b), size=size)

    if key == "warm_classic":
        def fn(r, g, b):
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            # Gentle S-curve + warm highlights + rich Leica reds
            r1 = _s_curve(r, 0.28) * 1.04 + 0.015 * luma
            g1 = _s_curve(g, 0.25) * 1.00 + 0.005 * luma
            b1 = _s_curve(b, 0.28) * 0.94 + 0.012 * (1.0 - luma)
            return (r1, g1, b1)
        return make_3d_lut("Warm Classic", fn, size=size)

    if key == "cool_cinema":
        def fn(r, g, b):
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            # Desaturated cinema chrome with crisp shadow rolloff and cool blues
            sat = 0.78
            r1 = luma + (r - luma) * sat
            g1 = luma + (g - luma) * sat
            b1 = luma + (b - luma) * (sat + 0.08)
            r1 = _s_curve(r1, 0.42) * 0.98
            g1 = _s_curve(g1, 0.40) * 1.00
            b1 = _s_curve(b1, 0.36) * 1.04
            return (r1, g1, b1)
        return make_3d_lut("Cool Cinema", fn, size=size)

    if key == "silver_mono":
        def fn(r, g, b):
            # High-contrast silver-gelatin panchromatic mix with subtle selenium tone
            y = _clamp01(0.28 * r + 0.62 * g + 0.10 * b)
            y = _s_curve(y, 0.55)
            return (y * 1.01, y * 1.00, y * 0.985 + 0.01 * (1.0 - y))
        return make_3d_lut("Silver Mono", fn, size=size)

    if key == "vivid":
        def fn(r, g, b):
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sat = 1.28
            r1 = _s_curve(_clamp01(luma + (r - luma) * sat), 0.35)
            g1 = _s_curve(_clamp01(luma + (g - luma) * sat), 0.35)
            b1 = _s_curve(_clamp01(luma + (b - luma) * sat), 0.35)
            return (r1, g1, b1)
        return make_3d_lut("Vivid", fn, size=size)

    if key == "teal_cinema":
        def fn(r, g, b):
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            # Lifted cinematic shadows (teal tint) + warm highlights
            r1 = 0.03 + 0.94 * _s_curve(r, 0.22) + 0.025 * luma
            g1 = 0.035 + 0.94 * _s_curve(g, 0.20)
            b1 = 0.055 + 0.88 * _s_curve(b, 0.22) - 0.02 * luma
            return (r1, g1, b1)
        return make_3d_lut("Teal Cinema", fn, size=size)

    if key == "muted_slide":
        def fn(r, g, b):
            # Documentary slide look: muted reds/greens, deep cool blues, crisp shadows
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sat = 0.76
            r1 = luma + (r - luma) * (sat * 0.95)
            g1 = luma + (g - luma) * (sat * 0.86)
            b1 = luma + (b - luma) * (sat * 1.12)
            # Subtle warm highlight bias + cool cyan sky shift
            blue_dom = max(0.0, b - max(r, g))
            g1 += 0.06 * blue_dom
            r1 = _s_curve(_clamp01(r1), 0.45) * 1.01 + 0.015 * luma * luma
            g1 = _s_curve(_clamp01(g1), 0.43) * 0.995
            b1 = _s_curve(_clamp01(b1), 0.40) * 0.985 + 0.012 * (1.0 - luma)
            return (r1, g1, b1)
        return make_3d_lut("Muted Slide", fn, size=size)

    if key == "street_print":
        def fn(r, g, b):
            # Classic color negative: green-tinted shadows, punchy warm reds, hard S-curve
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            shadow = (1.0 - luma) * (1.0 - luma)
            hi = luma * luma
            red_dom = max(0.0, r - g)
            green_dom = max(0.0, g - max(r, b))
            # Shift greens slightly toward olive/teal; boost reds toward warm salmon
            r1 = r + 0.08 * red_dom - 0.04 * shadow + 0.04 * hi
            g1 = g + 0.045 * shadow - 0.06 * green_dom * hi
            b1 = b + 0.03 * shadow - 0.045 * hi - 0.03 * red_dom
            r1 = _s_curve(_clamp01(r1), 0.56)
            g1 = _s_curve(_clamp01(g1), 0.52)
            b1 = _s_curve(_clamp01(b1), 0.50)
            return (r1, g1, b1)
        return make_3d_lut("Street Print", fn, size=size)

    if key == "vivid_slide":
        def fn(r, g, b):
            # High-saturation landscape slide film: rich greens, blues, magentas, deep contrast
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            r1 = luma + (r - luma) * 1.38
            g1 = luma + (g - luma) * 1.42
            b1 = luma + (b - luma) * 1.40
            # Slight magenta/red warmth in mids
            r1 = _s_curve(_clamp01(r1 * 1.02), 0.50)
            g1 = _s_curve(_clamp01(g1 * 1.01), 0.48)
            b1 = _s_curve(_clamp01(b1 * 1.03), 0.50)
            return (r1, g1, b1)
        return make_3d_lut("Vivid Slide", fn, size=size)

    if key == "flat_cinema":
        def fn(r, g, b):
            # Low-contrast cinema film: lifted blacks, soft highlights, cool-neutral palette
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sat = 0.68
            r1 = luma + (r - luma) * sat
            g1 = luma + (g - luma) * (sat * 1.04)
            b1 = luma + (b - luma) * (sat * 1.08)
            # Soft toe lift + highlight shoulder compression
            r1 = 0.045 + 0.89 * (r1 ** 0.94)
            g1 = 0.052 + 0.89 * (g1 ** 0.94)
            b1 = 0.062 + 0.87 * (b1 ** 0.95)
            return (r1, g1, b1)
        return make_3d_lut("Flat Cinema", fn, size=size)

    if key == "fine_mono":
        def fn(r, g, b):
            # Panchromatic B&W with red-filter sky darkening & deep silver-gelatin blacks
            y = _clamp01(0.36 * r + 0.56 * g + 0.08 * b)
            y = _s_curve(y, 0.62)
            # Gentle highlight roll-off above 0.82
            if y > 0.82:
                y = 0.82 + (y - 0.82) * 0.85
            return (y, y, y)
        return make_3d_lut("Fine Mono", fn, size=size)

    if key == "standard_slide":
        def fn(r, g, b):
            # Balanced daylight standard slide film
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            r1 = _s_curve(_clamp01(luma + (r - luma) * 1.08), 0.26)
            g1 = _s_curve(_clamp01(luma + (g - luma) * 1.06), 0.25)
            b1 = _s_curve(_clamp01(luma + (b - luma) * 1.09), 0.26)
            return (r1, g1, b1)
        return make_3d_lut("Standard Slide", fn, size=size)

    if key == "amber_print":
        def fn(r, g, b):
            # 1970s American New Color print look: amber highlights, rich shadows
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            hi = luma * luma
            sh = (1.0 - luma) * (1.0 - luma)
            r1 = r * 1.05 + 0.065 * hi - 0.02 * sh
            g1 = g * 1.01 + 0.025 * hi - 0.015 * sh
            b1 = b * 0.90 - 0.055 * hi + 0.03 * sh
            return (_s_curve(_clamp01(r1), 0.34), _s_curve(_clamp01(g1), 0.32), _s_curve(_clamp01(b1), 0.30))
        return make_3d_lut("Amber Print", fn, size=size)

    if key == "true_color":
        def fn(r, g, b):
            # Faithful modern color negative: neutral skin tones, crisp shadow toe
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            r1 = luma + (r - luma) * 1.02
            g1 = luma + (g - luma) * 1.04
            b1 = luma + (b - luma) * 1.06
            # Slightly firm contrast in shadows, clean linear highlights
            r1 = _s_curve(_clamp01(r1), 0.36)
            g1 = _s_curve(_clamp01(g1), 0.35)
            b1 = _s_curve(_clamp01(b1), 0.35)
            return (r1, g1, b1)
        return make_3d_lut("True Color", fn, size=size)

    if key == "soft_slide":
        def fn(r, g, b):
            # Soft portrait slide: smooth highlight roll-off, warm flattering skin tones
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            r1 = luma + (r - luma) * 1.12
            g1 = luma + (g - luma) * 1.08
            b1 = luma + (b - luma) * 1.14
            r1 = _s_curve(_clamp01(r1 * 1.01), 0.18)
            g1 = _s_curve(_clamp01(g1), 0.18)
            b1 = _s_curve(_clamp01(b1 * 1.01), 0.18)
            return (r1, g1, b1)
        return make_3d_lut("Soft Slide", fn, size=size)

    if key == "bleach_bypass":
        def fn(r, g, b):
            # Silver-retention bleach bypass: low saturation, deep crushed shadows, crisp highlights
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sat = 0.42
            r1 = luma + (r - luma) * sat
            g1 = luma + (g - luma) * (sat * 1.02)
            b1 = luma + (b - luma) * (sat * 0.96)
            r1 = _s_curve(_clamp01(r1), 0.72)
            g1 = _s_curve(_clamp01(g1), 0.72)
            b1 = _s_curve(_clamp01(b1 * 0.98), 0.70)
            return (r1, g1, b1)
        return make_3d_lut("Bleach Bypass", fn, size=size)

    if key == "fine_mono_r":
        def fn(r, g, b):
            # Fine Mono + Red filter: dramatic dark blue skies, bright warm skin/reds
            y = _clamp01(0.62 * r + 0.34 * g + 0.04 * b)
            y = _s_curve(y, 0.68)
            return (y, y, y)
        return make_3d_lut("Fine Mono+R", fn, size=size)

    if key == "fine_mono_ye":
        def fn(r, g, b):
            # Fine Mono + Yellow filter: classic street B&W sky separation
            y = _clamp01(0.46 * r + 0.48 * g + 0.06 * b)
            y = _s_curve(y, 0.64)
            return (y, y, y)
        return make_3d_lut("Fine Mono+Ye", fn, size=size)

    if key == "fine_mono_g":
        def fn(r, g, b):
            # Fine Mono + Green filter: portrait skin tone separation & bright foliage
            y = _clamp01(0.22 * r + 0.68 * g + 0.10 * b)
            y = _s_curve(y, 0.58)
            return (y, y, y)
        return make_3d_lut("Fine Mono+G", fn, size=size)

    raise ValueError(f"unknown preset LUT: {name!r}")


def _tone_curve_gain(x: float, highlight_tone: float, shadow_tone: float) -> float:
    """Smooth C-infinity multiplicative tone gain ``y(x) / x`` for ``x`` in ``[0, 1]``."""
    a = highlight_tone * 0.20
    b = shadow_tone * 0.20
    one_minus_x = 1.0 - x
    return 1.0 + a * (x * x) * one_minus_x - b * (one_minus_x * one_minus_x * one_minus_x)


def _tone_curve(x: float, highlight_tone: float, shadow_tone: float) -> float:
    """Smooth, C-infinity, endpoint-preserving highlight/shadow tone curve on ``[0, 1]``."""
    return _clamp01(x * _tone_curve_gain(x, highlight_tone, shadow_tone))


def _validate_range(name: str, val: object, lo: float, hi: float, *, integer: bool = False) -> None:
    if isinstance(val, bool) or not isinstance(val, int if integer else (int, float)):
        kind = "int" if integer else "number"
        raise TypeError(f"FilmRecipe.{name} must be a {kind}, got {type(val).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"FilmRecipe.{name} must be finite, got {val!r}")
    if not (lo <= val <= hi):
        raise ValueError(f"FilmRecipe.{name}={val} out of range [{lo}, {hi}]")


@dataclass
class FilmRecipe:
    """Film recipe: base sim/LUT + tone curve + WB shift + spatial effects.

    Recipes can be serialized to/from ``SD1:/RECIPES/*.json``, compiled into a
    standard ``.cube`` 3D LUT for liveview/DCIM rendering, and applied directly
    onto Leica M11's native ``img/data/r2y.bin`` ISP tone/saturation tables.
    """

    name: str
    base_sim: str = "muted_slide"
    highlight_tone: float = 0.0         # -2.0 (soft) .. +4.0 (hard)
    shadow_tone: float = 0.0            # -2.0 (lifted) .. +4.0 (deep)
    color: float = 0.0                  # -4.0 .. +4.0 saturation offset
    wb_shift_r: int = 0                 # -9 .. +9 Red/Cyan shift
    wb_shift_b: int = 0                 # -9 .. +9 Blue/Amber shift
    color_chrome: float = 0.0           # 0.0 .. 1.0 (Off / Weak / Strong)
    color_chrome_blue: float = 0.0      # 0.0 .. 1.0 (Color Chrome FX Blue)
    grain: float = 0.0                  # 0.0 .. 1.0
    grain_size: str = "small"           # "small" | "large"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"FilmRecipe.name must be str, got {type(self.name).__name__}")
        if not self.name.strip():
            raise ValueError("FilmRecipe.name must be a non-empty string")
        if not isinstance(self.base_sim, str):
            raise TypeError(f"FilmRecipe.base_sim must be str, got {type(self.base_sim).__name__}")
        if not self.base_sim.strip():
            raise ValueError("FilmRecipe.base_sim must be a non-empty string")
        if not isinstance(self.grain_size, str):
            raise TypeError(f"FilmRecipe.grain_size must be str, got {type(self.grain_size).__name__}")
        if self.grain_size not in ("small", "large"):
            raise ValueError(f"FilmRecipe.grain_size must be 'small' or 'large', got {self.grain_size!r}")
        _validate_range("highlight_tone", self.highlight_tone, -2.0, 4.0)
        _validate_range("shadow_tone", self.shadow_tone, -2.0, 4.0)
        _validate_range("color", self.color, -4.0, 4.0)
        _validate_range("wb_shift_r", self.wb_shift_r, -9, 9, integer=True)
        _validate_range("wb_shift_b", self.wb_shift_b, -9, 9, integer=True)
        _validate_range("color_chrome", self.color_chrome, 0.0, 1.0)
        _validate_range("color_chrome_blue", self.color_chrome_blue, 0.0, 1.0)
        _validate_range("grain", self.grain, 0.0, 1.0)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FilmRecipe":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"FilmRecipe JSON must be an object, got {type(data).__name__}")
        if "name" not in data:
            raise ValueError("FilmRecipe JSON missing required field 'name'")
        try:
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except OverflowError as error:
            raise ValueError(f"FilmRecipe value out of range: {error}") from None

    def compile_lut(self, base_lut: CubeLut | None = None, size: int = 17) -> CubeLut:
        """Bake base simulation/LUT + WB shift + Highlight/Shadow curve + Color into a 3D LUT."""
        base = base_lut if base_lut is not None else preset_lut(self.base_sim, size=size)
        has_wb = self.wb_shift_r != 0 or self.wb_shift_b != 0
        r_gain = math.exp(self.wb_shift_r * 0.038)
        b_gain = math.exp(self.wb_shift_b * 0.038)
        g_gain = math.exp(-(self.wb_shift_r + self.wb_shift_b) * 0.010)
        max_gain = max(r_gain, g_gain, b_gain)
        r_gain /= max_gain
        g_gain /= max_gain
        b_gain /= max_gain
        sat_mult = max(0.0, 1.0 + self.color * 0.12)
        has_tone = self.highlight_tone != 0.0 or self.shadow_tone != 0.0
        hl = self.highlight_tone
        sh = self.shadow_tone

        def fn(r: float, g: float, b: float) -> tuple[float, float, float]:
            # 1. White balance shift in linearized RGB prior to film emulation
            if has_wb:
                r0 = _srgb_oetf(_srgb_eotf(r) * r_gain)
                g0 = _srgb_oetf(_srgb_eotf(g) * g_gain)
                b0 = _srgb_oetf(_srgb_eotf(b) * b_gain)
            else:
                r0, g0, b0 = r, g, b
            # 2. Base film simulation / custom .cube LUT
            r1, g1, b1 = base.apply_rgb(r0, g0, b0)
            # 3. Color / saturation adjustment
            if self.color != 0.0:
                luma = 0.2126 * r1 + 0.7152 * g1 + 0.0722 * b1
                r1 = _clamp01(luma + (r1 - luma) * sat_mult)
                g1 = _clamp01(luma + (g1 - luma) * sat_mult)
                b1 = _clamp01(luma + (b1 - luma) * sat_mult)
            # 4. Highlight & Shadow tone curve
            if has_tone:
                r1 = _tone_curve(r1, hl, sh)
                g1 = _tone_curve(g1, hl, sh)
                b1 = _tone_curve(b1, hl, sh)
            return (r1, g1, b1)

        return make_3d_lut(self.name, fn, size=size)

    def apply_to_r2y(self, r2y) -> None:
        """Patch Leica M11's native ``img/data/r2y.bin`` tone & saturation curves to match."""
        tones = r2y.tone_tables()
        if 0 not in tones:
            raise KeyError("no tone table for contrast=0")
        stock = tones[0]
        hl = self.highlight_tone
        sh = self.shadow_tone
        curve: list[int] = []
        for idx in range(1024):
            factor = _tone_curve_gain(idx / 1023.0, hl, sh)
            gain = int(round(stock[idx] * factor))
            curve.append(max(256, min(16384, gain)))
        r2y.set_tone_table(0, curve)
        sat_scale = max(0.0, 1.0 + self.color * 0.12)
        sim_key = self.base_sim.lower().replace("-", "_").replace(" ", "_")
        if sim_key.startswith(("fine_mono", "silver_mono")):
            sat_scale = 0.0
        r2y.set_saturation_scale(0, sat_scale)


BUILTIN_RECIPES: tuple[FilmRecipe, ...] = (
    FilmRecipe(
        name="Soft Portrait", base_sim="muted_slide",
        highlight_tone=-1.0, shadow_tone=-1.0, color=2.0,
        wb_shift_r=2, wb_shift_b=-4, color_chrome=0.35, color_chrome_blue=0.25,
        grain=0.25, grain_size="small",
    ),
    FilmRecipe(
        name="Warm Street", base_sim="street_print",
        highlight_tone=-2.0, shadow_tone=1.0, color=4.0,
        wb_shift_r=4, wb_shift_b=-5, color_chrome=0.65, color_chrome_blue=0.50,
        grain=0.35, grain_size="large",
    ),
    FilmRecipe(
        name="Tungsten Night", base_sim="flat_cinema",
        highlight_tone=0.0, shadow_tone=1.5, color=1.5,
        wb_shift_r=-3, wb_shift_b=5, color_chrome=0.40, color_chrome_blue=0.40,
        grain=0.40, grain_size="large",
    ),
    FilmRecipe(
        name="Pushed Mono", base_sim="fine_mono_r",
        highlight_tone=2.0, shadow_tone=3.0, color=0.0,
        wb_shift_r=0, wb_shift_b=0, color_chrome=0.0, color_chrome_blue=0.0,
        grain=0.65, grain_size="large",
    ),
    FilmRecipe(
        name="Golden Amber", base_sim="amber_print",
        highlight_tone=-1.5, shadow_tone=0.5, color=1.0,
        wb_shift_r=3, wb_shift_b=-3, color_chrome=0.30, color_chrome_blue=0.20,
        grain=0.20, grain_size="small",
    ),
    FilmRecipe(
        name="Clean Street", base_sim="true_color",
        highlight_tone=-0.5, shadow_tone=1.0, color=0.5,
        wb_shift_r=1, wb_shift_b=-1, color_chrome=0.25, color_chrome_blue=0.35,
        grain=0.15, grain_size="small",
    ),
)


def apply_film_effects(rgba: bytes | bytearray, width: int, height: int,
                       *, color_chrome: float = 0.0, color_chrome_blue: float = 0.0,
                       grain: float = 0.0, grain_size: str = "small",
                       contrast: float = 0.0,
                       seed: int = 42) -> bytes:
    """Apply spatial film effects on top of a LUT-graded RGBA8888 image.

    - ``contrast`` (-2.0..+2.0): smooth S-curve contrast adjustment.
    - ``color_chrome`` (0.0..1.0): darkens strongly saturated colors proportionally
      to ``chroma^2`` for deeper, denser slide/negative tones without clipping.
    - ``color_chrome_blue`` (0.0..1.0): selectively deepens rich blue/cyan hues
      (skies, water) without darkening warm skin tones or green foliage.
    - ``grain`` (0.0..1.0) & ``grain_size`` (``"small"`` | ``"large"``):
      deterministic luminance-weighted procedural film grain (strongest in
      mid-tones, tapering cleanly to zero in blacks and highlights).
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    if len(rgba) != width * height * 4:
        raise ValueError(f"expected {width * height * 4} RGBA bytes, got {len(rgba)}")
    for param_name, val in (
        ("color_chrome", color_chrome),
        ("color_chrome_blue", color_chrome_blue),
        ("grain", grain),
        ("contrast", contrast),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{param_name} must be a finite number, got {type(val).__name__}")
        if not math.isfinite(val):
            raise ValueError(f"{param_name} must be finite, got {val!r}")
    if color_chrome <= 0.0 and color_chrome_blue <= 0.0 and grain <= 0.0 and contrast == 0.0:
        return bytes(rgba)
    if _simd.available():
        return bytes(
            _simd.apply_film_effects_simd(
                rgba,
                width,
                height,
                color_chrome=color_chrome,
                color_chrome_blue=color_chrome_blue,
                grain=grain,
                grain_size=grain_size,
                contrast=contrast,
                seed=seed,
            )
        )
    return _apply_film_effects_python(
        rgba,
        width,
        height,
        color_chrome=color_chrome,
        color_chrome_blue=color_chrome_blue,
        grain=grain,
        grain_size=grain_size,
        contrast=contrast,
        seed=seed,
    )


def _apply_film_effects_python(
    rgba: bytes | bytearray,
    width: int,
    height: int,
    *,
    color_chrome: float = 0.0,
    color_chrome_blue: float = 0.0,
    grain: float = 0.0,
    grain_size: str = "small",
    contrast: float = 0.0,
    seed: int = 42,
) -> bytes:
    out = bytearray(rgba)
    c_amt = max(-2.0, min(2.0, float(contrast)))
    contrast_lut = (
        bytes(_clamp_u8(_s_curve(i / 255.0, c_amt * 0.30)) for i in range(256))
        if c_amt != 0.0
        else None
    )
    cc = max(0.0, min(1.0, color_chrome)) * 0.32
    ccb = max(0.0, min(1.0, color_chrome_blue)) * 0.36
    gr = max(0.0, min(1.0, grain)) * 28.0
    large = grain_size.lower() == "large"
    rng = ((seed ^ 0x9E3779B9) & 0xFFFFFFFF) or 1
    # Precompute 2x2 tile noise row for "large" grain if enabled
    tile_w = (width + 1) // 2
    tile_row = [0.0] * tile_w if (gr > 0.0 and large) else []

    for y in range(height):
        if gr > 0.0 and large and (y & 1) == 0:
            for tx in range(tile_w):
                rng ^= (rng << 13) & 0xFFFFFFFF
                rng ^= (rng >> 17)
                rng ^= (rng << 5) & 0xFFFFFFFF
                tile_row[tx] = ((rng & 0xFF) - ((rng >> 8) & 0xFF)) / 255.0
        row_off = y * width * 4
        for x in range(width):
            o = row_off + x * 4
            r = out[o]
            g = out[o + 1]
            b = out[o + 2]
            if contrast_lut is not None:
                r = contrast_lut[r]
                g = contrast_lut[g]
                b = contrast_lut[b]
            if cc > 0.0 or ccb > 0.0:
                mx = r if r >= g and r >= b else (g if g >= b else b)
                mn = r if r <= g and r <= b else (g if g <= b else b)
                if mx > 0:
                    factor = 1.0
                    if cc > 0.0:
                        sat = (mx - mn) / 255.0
                        factor *= 1.0 - cc * sat * sat
                    if ccb > 0.0 and b > r and (2 * b > r + g):
                        blue_dom = min(b - r, 2 * b - r - g) / 255.0
                        factor *= 1.0 - ccb * blue_dom * blue_dom
                    if factor != 1.0:
                        r = int(r * factor + 0.5)
                        g = int(g * factor + 0.5)
                        b = int(b * factor + 0.5)
            if gr > 0.0:
                if large:
                    noise = tile_row[x >> 1]
                else:
                    rng ^= (rng << 13) & 0xFFFFFFFF
                    rng ^= (rng >> 17)
                    rng ^= (rng << 5) & 0xFFFFFFFF
                    noise = ((rng & 0xFF) - ((rng >> 8) & 0xFF)) / 255.0
                luma = (r * 77 + g * 150 + b * 29) / 65280.0
                weight = 4.0 * luma * (1.0 - luma)
                delta = int(round(noise * gr * weight))
                r = 0 if r + delta < 0 else (255 if r + delta > 255 else r + delta)
                g = 0 if g + delta < 0 else (255 if g + delta > 255 else g + delta)
                b = 0 if b + delta < 0 else (255 if b + delta > 255 else b + delta)
            out[o] = r
            out[o + 1] = g
            out[o + 2] = b
    return bytes(out)


# ---- Leica M11 ISP R2Y_CC0_CM.bin (132 bytes) helpers -----------------------

@dataclass
class R2yColorMatrixBlock:
    """One 11-word block from ``img/data/R2Y_CC0_CM.bin`` (3x3 fixed-point matrix + shift + CCT)."""

    matrix: list[list[float]]  # 3x3 float rows (scaled by 1 / (1 << shift))
    shift: int
    kelvin: int


def parse_r2y_cc_matrix(data: bytes) -> list[R2yColorMatrixBlock]:
    """Parse Leica M11's 132-byte ``img/data/R2Y_CC0_CM.bin``."""
    if len(data) != 132:
        raise ValueError(f"expected 132 bytes for R2Y_CC0_CM.bin, got {len(data)}")
    words = struct.unpack("<33i", data)
    blocks: list[R2yColorMatrixBlock] = []
    for base in range(0, 33, 11):
        m = words[base : base + 9]
        shift = words[base + 9]
        scale = float(1 << shift) if 0 <= shift <= 30 else float(1 << 12)
        rows = [
            [m[0] / scale, m[1] / scale, m[2] / scale],
            [m[3] / scale, m[4] / scale, m[5] / scale],
            [m[6] / scale, m[7] / scale, m[8] / scale],
        ]
        blocks.append(R2yColorMatrixBlock(matrix=rows, shift=shift, kelvin=words[base + 10]))
    return blocks


def build_r2y_cc_matrix(blocks: list[R2yColorMatrixBlock]) -> bytes:
    """Serialize three ``R2yColorMatrixBlock`` entries back to 132-byte ``R2Y_CC0_CM.bin``."""
    if len(blocks) != 3:
        raise ValueError(f"expected 3 R2Y_CC0_CM blocks, got {len(blocks)}")
    words: list[int] = []
    for blk in blocks:
        scale = float(1 << blk.shift) if 0 <= blk.shift <= 30 else float(1 << 12)
        for row in blk.matrix:
            for v in row:
                words.append(int(round(v * scale)))
        words.append(int(blk.shift))
        words.append(int(blk.kelvin))
    return struct.pack("<33i", *words)


def _matmul3(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def linear_matrix_from_lut(lut: CubeLut) -> list[list[float]]:
    """Estimate a white-preserving 3x3 linear RGB color matrix approximating ``lut``."""
    mid = 0.25
    eps = 0.15

    def eval_lin(lr: float, lg: float, lb: float) -> tuple[float, float, float]:
        ro, go, bo = lut.apply_rgb(_srgb_oetf(lr), _srgb_oetf(lg), _srgb_oetf(lb))
        return (_srgb_eotf(ro), _srgb_eotf(go), _srgb_eotf(bo))

    r0 = eval_lin(mid - eps, mid, mid)
    r1 = eval_lin(mid + eps, mid, mid)
    g0 = eval_lin(mid, mid - eps, mid)
    g1 = eval_lin(mid, mid + eps, mid)
    b0 = eval_lin(mid, mid, mid - eps)
    b1 = eval_lin(mid, mid, mid + eps)
    span = 2.0 * eps
    mat = [
        [(r1[0] - r0[0]) / span, (g1[0] - g0[0]) / span, (b1[0] - b0[0]) / span],
        [(r1[1] - r0[1]) / span, (g1[1] - g0[1]) / span, (b1[1] - b0[1]) / span],
        [(r1[2] - r0[2]) / span, (g1[2] - g0[2]) / span, (b1[2] - b0[2]) / span],
    ]
    # Normalize each row so neutral (1, 1, 1) maps to (1, 1, 1), preserving
    # exposure and white-point row sums of R2Y_CC0_CM blocks.
    for i in range(3):
        row_sum = sum(mat[i])
        if row_sum > 1e-6:
            mat[i] = [v / row_sum for v in mat[i]]
    return mat


def apply_lut_to_r2y_cc_matrix(data: bytes, lut: CubeLut) -> bytes:
    """Compose ``lut``'s linear color transform onto Leica's ``R2Y_CC0_CM.bin`` matrices."""
    blocks = parse_r2y_cc_matrix(data)
    m_lut = linear_matrix_from_lut(lut)
    out = [
        R2yColorMatrixBlock(
            matrix=[list(row) for row in blk.matrix] if blk.shift == 0 else _matmul3(m_lut, blk.matrix),
            shift=blk.shift,
            kelvin=blk.kelvin,
        )
        for blk in blocks
    ]
    return build_r2y_cc_matrix(out)


def nv12_to_rgba(y_plane: bytes, uv_plane: bytes, width: int, height: int,
                 y_stride: int | None = None, uv_stride: int | None = None) -> bytes:
    """Convert NV12 (YCbCr 4:2:0 semi-planar, interleaved Cb/Cr) bytes to RGBA8888 (BT.601 full-range)."""
    if width < 0 or height < 0:
        raise ValueError(f"NV12 dimensions must be non-negative, got {width}x{height}")
    min_uv_stride = (width + 1) & ~1
    if y_stride is None:
        y_stride = width
    if uv_stride is None:
        uv_stride = min_uv_stride
    if y_stride < width:
        raise ValueError(f"y_stride ({y_stride}) must be >= width ({width})")
    if uv_stride < min_uv_stride:
        raise ValueError(f"uv_stride ({uv_stride}) must be >= {min_uv_stride}")
    if width == 0 or height == 0:
        return b""
    min_y_size = (height - 1) * y_stride + width
    if len(y_plane) < min_y_size:
        raise ValueError(f"y_plane too short: need at least {min_y_size} bytes, got {len(y_plane)}")
    uv_h = (height + 1) // 2
    min_uv_size = (uv_h - 1) * uv_stride + min_uv_stride
    if len(uv_plane) < min_uv_size:
        raise ValueError(f"uv_plane too short: need at least {min_uv_size} bytes, got {len(uv_plane)}")
    if _simd.available():
        return bytes(_simd.nv12_to_rgba_simd(y_plane, uv_plane, width, height, y_stride, uv_stride))
    out = bytearray(width * height * 4)
    for y in range(height):
        y_row = y * y_stride
        uv_row = (y >> 1) * uv_stride
        dst_row = y * width * 4
        for x in range(width):
            yv = y_plane[y_row + x]
            u_off = uv_row + (x & ~1)
            cb = uv_plane[u_off] - 128
            cr = uv_plane[u_off + 1] - 128
            r = yv + ((359 * cr) >> 8)
            g = yv - ((88 * cb + 183 * cr) >> 8)
            b = yv + ((454 * cb) >> 8)
            o = dst_row + x * 4
            out[o] = 0 if r < 0 else (255 if r > 255 else r)
            out[o + 1] = 0 if g < 0 else (255 if g > 255 else g)
            out[o + 2] = 0 if b < 0 else (255 if b > 255 else b)
            out[o + 3] = 255
    return bytes(out)


def blend_osd_over_rgba(bg_rgba: bytes, osd_rgba: bytes, width: int, height: int) -> bytes:
    """Alpha-composite ``osd_rgba`` over ``bg_rgba`` (both ``width * height * 4``)."""
    if width < 0 or height < 0:
        raise ValueError(f"image dimensions must be non-negative, got {width}x{height}")
    expected = width * height * 4
    if len(bg_rgba) != expected:
        raise ValueError(f"expected {expected} bg_rgba bytes, got {len(bg_rgba)}")
    if len(osd_rgba) != expected:
        raise ValueError(f"expected {expected} osd_rgba bytes, got {len(osd_rgba)}")
    if expected == 0:
        return b""
    if _simd.available():
        return bytes(_simd.blend_osd_over_rgba_simd(bg_rgba, osd_rgba, width, height))
    out = bytearray(bg_rgba)
    for i in range(0, width * height * 4, 4):
        a = osd_rgba[i + 3]
        if a == 0:
            continue
        if a == 255:
            out[i] = osd_rgba[i]
            out[i + 1] = osd_rgba[i + 1]
            out[i + 2] = osd_rgba[i + 2]
            out[i + 3] = 255
        else:
            inv = 255 - a
            out[i] = (osd_rgba[i] * a + out[i] * inv + 127) // 255
            out[i + 1] = (osd_rgba[i + 1] * a + out[i + 1] * inv + 127) // 255
            out[i + 2] = (osd_rgba[i + 2] * a + out[i + 2] * inv + 127) // 255
            out[i + 3] = 255
    return bytes(out)


def generate_test_chart_nv12(width: int = 1536, height: int = 1024) -> tuple[bytes, bytes]:
    """Generate a synthetic ColorChecker + gradient NV12 frame for ISP/DISP LUT testing."""
    if width < 2 or height < 2 or (width & 1) or (height & 1):
        raise ValueError(f"NV12 chart dimensions must be even integers >= 2, got {width}x{height}")

    # 6x4 classic color patches + bottom greyscale ramp
    patches = [
        (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
        (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
        (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
        (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
    ]
    y_buf = bytearray(width * height)
    uv_buf = bytearray(width * (height // 2))
    # Precompute Y, Cb, Cr for each patch
    patch_ycc = []
    for r, g, b in patches:
        yv = max(0, min(255, int(0.299 * r + 0.587 * g + 0.114 * b)))
        cb = max(0, min(255, int(128 - 0.168736 * r - 0.331264 * g + 0.5 * b)))
        cr = max(0, min(255, int(128 + 0.5 * r - 0.418688 * g - 0.081312 * b)))
        patch_ycc.append((yv, cb, cr))

    # Fill 4 rows x 6 cols in upper 80%, smooth rainbow+luma gradient in lower 20%
    grid_h = (height * 4) // 5
    cell_h = grid_h // 4
    cell_w = width // 6
    if cell_h == 0 or cell_w == 0:
        grid_h = 0
        border = 0
    else:
        border = min(10, cell_w // 4, cell_h // 4)
    ramp = bytes((x * 255) // (width - 1) for x in range(width))
    for y in range(height):
        y_row = y * width
        if y < grid_h:
            row_idx = min(y // cell_h, 3)
            in_row = (y % cell_h)
            is_y_border = border > 0 and (in_row < border or in_row >= cell_h - border)
            for c in range(6):
                x0 = c * cell_w
                x1 = width if c == 5 else (c + 1) * cell_w
                if is_y_border:
                    y_buf[y_row + x0 : y_row + x1] = bytes([24]) * (x1 - x0)
                else:
                    yv, _, _ = patch_ycc[row_idx * 6 + c]
                    xb = min(border, (x1 - x0) // 2)
                    if xb:
                        y_buf[y_row + x0 : y_row + x0 + xb] = bytes([24]) * xb
                    y_buf[y_row + x0 + xb : y_row + x1 - xb] = bytes([yv]) * (x1 - x0 - 2 * xb)
                    if xb:
                        y_buf[y_row + x1 - xb : y_row + x1] = bytes([24]) * xb
        else:
            # Smooth horizontal luma ramp
            y_buf[y_row : y_row + width] = ramp

    for y2 in range(height // 2):
        y = y2 * 2
        uv_row = y2 * width
        if y < grid_h:
            row_idx = min(y // cell_h, 3)
            in_row = (y % cell_h)
            is_y_border = border > 0 and (in_row < border or in_row >= cell_h - border)
            for c in range(6):
                x0 = (c * cell_w) & ~1
                x1 = width if c == 5 else ((c + 1) * cell_w) & ~1
                if is_y_border:
                    uv_buf[uv_row + x0 : uv_row + x1] = b"\x80\x80" * ((x1 - x0) // 2)
                else:
                    _, cb, cr = patch_ycc[row_idx * 6 + c]
                    b2 = min(border & ~1, ((x1 - x0) // 2) & ~1)
                    if b2:
                        uv_buf[uv_row + x0 : uv_row + x0 + b2] = b"\x80\x80" * (b2 // 2)
                    mid = x1 - x0 - 2 * b2
                    uv_buf[uv_row + x0 + b2 : uv_row + x1 - b2] = bytes((cb, cr)) * (mid // 2)
                    if b2:
                        uv_buf[uv_row + x1 - b2 : uv_row + x1] = b"\x80\x80" * (b2 // 2)
        else:
            # Neutral chroma for luma ramp, colored hue strip in upper half of ramp
            if y < grid_h + (height - grid_h) // 2:
                strip = bytearray(width)
                for x2 in range(0, width, 2):
                    ang = 2.0 * math.pi * x2 / width
                    strip[x2] = int(128 + 90 * math.cos(ang))
                    strip[x2 + 1] = int(128 + 90 * math.sin(ang))
                uv_buf[uv_row : uv_row + width] = strip
            else:
                uv_buf[uv_row : uv_row + width] = b"\x80\x80" * (width // 2)
    return bytes(y_buf), bytes(uv_buf)
