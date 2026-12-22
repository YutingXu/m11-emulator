# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Zero-dependency 14-bit RGGB Bayer DNG (TIFF/EP + DNG 1.4) writer for VirtualM11.

Encodes an RGBA8888 (or 16-bit Bayer CFA) frame into a spec-compliant Adobe DNG
1.4 file tagged with Leica M11 / IMX455 camera metadata (``Make="Leica Camera AG"``,
``Model="LEICA M11"``, RGGB CFA, 14-bit linear values in ``[512..16383]``, D65
``ColorMatrix1``), which raw converters should be able to
open. The Software tag marks every file as emulated.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

from . import _simd

# TIFF / DNG tag IDs
TAG_NEW_SUBFILE_TYPE = 254
TAG_IMAGE_WIDTH = 256
TAG_IMAGE_LENGTH = 257
TAG_BITS_PER_SAMPLE = 258
TAG_COMPRESSION = 259
TAG_PHOTOMETRIC = 262
TAG_IMAGE_DESCRIPTION = 270
TAG_MAKE = 271
TAG_MODEL = 272
TAG_STRIP_OFFSETS = 273
TAG_ORIENTATION = 274
TAG_SAMPLES_PER_PIXEL = 277
TAG_ROWS_PER_STRIP = 278
TAG_STRIP_BYTE_COUNTS = 279
TAG_PLANAR_CONFIG = 284
TAG_SOFTWARE = 305
TAG_CFA_REPEAT_DIM = 33421
TAG_CFA_PATTERN = 33422
TAG_DNG_VERSION = 50706
TAG_DNG_BACKWARD_VERSION = 50707
TAG_UNIQUE_CAMERA_MODEL = 50708
TAG_CFA_PLANE_COLOR = 50710
TAG_CFA_LAYOUT = 50711
TAG_BLACK_LEVEL_REPEAT_DIM = 50713
TAG_BLACK_LEVEL = 50714
TAG_WHITE_LEVEL = 50717
TAG_COLOR_MATRIX_1 = 50721
TAG_AS_SHOT_NEUTRAL = 50728
TAG_CALIBRATION_ILLUMINANT_1 = 50778

# TIFF field types
TYPE_BYTE = 1
TYPE_ASCII = 2
TYPE_SHORT = 3
TYPE_LONG = 4
TYPE_RATIONAL = 5
TYPE_SBYTE = 6
TYPE_UNDEFINED = 7
TYPE_SSHORT = 8
TYPE_SLONG = 9
TYPE_SRATIONAL = 10
TYPE_FLOAT = 11
TYPE_DOUBLE = 12

# Every file says it was made here. Make and Model name the camera only so that raw
# converters pick a matching colour profile.
SOFTWARE = "m11-emulator (emulated image, not from a camera)"

BLACK_LEVEL = 512
WHITE_LEVEL = 16383

# D65 CIE XYZ to camera colour, scaled by 10000. Approximate: where these numbers first came
# from was not recorded, so do not use them as a measurement of a real M11.
M11_COLOR_MATRIX_D65: tuple[int, ...] = (
    6722, -1931, -674,
    -4568, 12529, 2246,
    -842, 1791, 6755,
)

# CIE D65 white point (matches IEC 61966-2-1 sRGB -> XYZ D65 matrix row sums)
_D65_XYZ: tuple[float, float, float] = (0.95047, 1.0, 1.08883)

# IEC 61966-2-1 Linear sRGB -> CIE XYZ (D65) matrix
_SRGB_TO_XYZ_D65: tuple[tuple[float, float, float], ...] = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)


def _srgb_eotf(v: float) -> float:
    """IEC 61966-2-1 sRGB to linear light EOTF."""
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _cam_white_from_matrix(color_matrix: tuple[int, ...]) -> tuple[float, float, float]:
    if len(color_matrix) != 9:
        raise ValueError(f"color_matrix must have 9 elements, got {len(color_matrix)}")
    return (
        (color_matrix[0] * _D65_XYZ[0] + color_matrix[1] * _D65_XYZ[1] + color_matrix[2] * _D65_XYZ[2]) / 10000.0,
        (color_matrix[3] * _D65_XYZ[0] + color_matrix[4] * _D65_XYZ[1] + color_matrix[5] * _D65_XYZ[2]) / 10000.0,
        (color_matrix[6] * _D65_XYZ[0] + color_matrix[7] * _D65_XYZ[1] + color_matrix[8] * _D65_XYZ[2]) / 10000.0,
    )


def _srgb_to_camera_matrix(
    color_matrix: tuple[int, ...] = M11_COLOR_MATRIX_D65,
) -> tuple[tuple[float, float, float], ...]:
    """Compute Linear sRGB -> CameraRaw matrix normalized by D65 green channel white."""
    cam_white = _cam_white_from_matrix(color_matrix)
    norm = cam_white[1]
    if norm <= 0.0:
        raise ValueError(f"invalid D65 green channel response {norm} in color_matrix")
    rows: list[tuple[float, float, float]] = []
    for i in range(3):
        c0 = color_matrix[i * 3] / 10000.0
        c1 = color_matrix[i * 3 + 1] / 10000.0
        c2 = color_matrix[i * 3 + 2] / 10000.0
        rows.append((
            (c0 * _SRGB_TO_XYZ_D65[0][0] + c1 * _SRGB_TO_XYZ_D65[1][0] + c2 * _SRGB_TO_XYZ_D65[2][0]) / norm,
            (c0 * _SRGB_TO_XYZ_D65[0][1] + c1 * _SRGB_TO_XYZ_D65[1][1] + c2 * _SRGB_TO_XYZ_D65[2][1]) / norm,
            (c0 * _SRGB_TO_XYZ_D65[0][2] + c1 * _SRGB_TO_XYZ_D65[1][2] + c2 * _SRGB_TO_XYZ_D65[2][2]) / norm,
        ))
    return tuple(rows)


_M11_CAM_WHITE_D65 = _cam_white_from_matrix(M11_COLOR_MATRIX_D65)
M11_AS_SHOT_NEUTRAL_D65: tuple[tuple[int, int], ...] = (
    (round(_M11_CAM_WHITE_D65[0] / _M11_CAM_WHITE_D65[1] * 10000), 10000),
    (10000, 10000),
    (round(_M11_CAM_WHITE_D65[2] / _M11_CAM_WHITE_D65[1] * 10000), 10000),
)


def rgba_to_bayer14_rggb(rgba: bytes | bytearray, width: int, height: int,
                         *, black_level: int = BLACK_LEVEL,
                         white_level: int = WHITE_LEVEL,
                         color_matrix: tuple[int, ...] = M11_COLOR_MATRIX_D65) -> bytes:
    """Convert an sRGB RGBA8888 image into 16-bit LE 14-bit linear RGGB Bayer CFA data."""
    if width <= 0 or height <= 0 or (width & 1) or (height & 1):
        raise ValueError(f"Bayer DNG dimensions must be positive even integers, got {width}x{height}")
    if not (0 <= black_level < white_level <= 65535):
        raise ValueError(f"invalid sensor levels black={black_level}, white={white_level}")
    if len(rgba) != width * height * 4:
        raise ValueError(f"expected {width * height * 4} RGBA bytes, got {len(rgba)}")

    # Precompute 8-bit IEC 61966-2-1 sRGB EOTF LUT and Linear sRGB -> CameraRaw matrix
    cam_mat = _srgb_to_camera_matrix(color_matrix)
    if _simd.available():
        flat_mat = tuple(v for row in cam_mat for v in row)
        return bytes(_simd.rgba_to_bayer14_rggb_simd(rgba, width, height, black_level, white_level, flat_mat))

    srgb_to_lin = [_srgb_eotf(v / 255.0) for v in range(256)]
    (r0, r1, r2), (g0, g1, g2), (b0, b1, b2) = cam_mat
    span = white_level - black_level

    out = bytearray(width * height * 2)
    pack_into = struct.pack_into
    for y in range(height):
        y_odd = y & 1
        row_rgba = y * width * 4
        row_out = y * width * 2
        if not y_odd:
            # Even row: R, G, R, G, ...
            for x in range(0, width, 2):
                o0 = row_rgba + x * 4
                lr0, lg0, lb0 = srgb_to_lin[rgba[o0]], srgb_to_lin[rgba[o0 + 1]], srgb_to_lin[rgba[o0 + 2]]
                rv = r0 * lr0 + r1 * lg0 + r2 * lb0
                rv = 0.0 if rv < 0.0 else (1.0 if rv > 1.0 else rv)
                lr1, lg1, lb1 = srgb_to_lin[rgba[o0 + 4]], srgb_to_lin[rgba[o0 + 5]], srgb_to_lin[rgba[o0 + 6]]
                gv = g0 * lr1 + g1 * lg1 + g2 * lb1
                gv = 0.0 if gv < 0.0 else (1.0 if gv > 1.0 else gv)
                pack_into("<HH", out, row_out + x * 2,
                          black_level + int(round(rv * span)),
                          black_level + int(round(gv * span)))
        else:
            # Odd row: G, B, G, B, ...
            for x in range(0, width, 2):
                o0 = row_rgba + x * 4
                lr0, lg0, lb0 = srgb_to_lin[rgba[o0]], srgb_to_lin[rgba[o0 + 1]], srgb_to_lin[rgba[o0 + 2]]
                gv = g0 * lr0 + g1 * lg0 + g2 * lb0
                gv = 0.0 if gv < 0.0 else (1.0 if gv > 1.0 else gv)
                lr1, lg1, lb1 = srgb_to_lin[rgba[o0 + 4]], srgb_to_lin[rgba[o0 + 5]], srgb_to_lin[rgba[o0 + 6]]
                bv = b0 * lr1 + b1 * lg1 + b2 * lb1
                bv = 0.0 if bv < 0.0 else (1.0 if bv > 1.0 else bv)
                pack_into("<HH", out, row_out + x * 2,
                          black_level + int(round(gv * span)),
                          black_level + int(round(bv * span)))
    return bytes(out)


def _inv3x3(m: tuple[tuple[float, float, float], ...]) -> tuple[float, ...]:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        raise ValueError("singular color matrix cannot be inverted")
    return (
        (e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
        (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
        (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det,
    )


def bayer14_to_rgba_preview(
    bayer16: bytes | bytearray,
    width: int,
    height: int,
    *,
    black_level: int = BLACK_LEVEL,
    white_level: int = WHITE_LEVEL,
    color_matrix: tuple[int, ...] | None = M11_COLOR_MATRIX_D65,
) -> bytes:
    """Fast bilinear demosaic of 14-bit RGGB Bayer data into an sRGB RGBA8888 preview."""
    cam_to_srgb: tuple[float, ...] | None = None
    if color_matrix is not None:
        cam_to_srgb = _inv3x3(_srgb_to_camera_matrix(color_matrix))
    return bytes(
        _simd.bayer14_to_rgba_preview_simd(
            bayer16,
            width,
            height,
            black_level=black_level,
            white_level=white_level,
            cam_to_srgb_3x3=cam_to_srgb,
        )
    )


def encode_dng(bayer16: bytes, width: int, height: int, *,
               make: str = "Leica Camera AG",
               model: str = "LEICA M11",
               unique_model: str = "Leica M11",
               software: str = SOFTWARE,
               description: str = "",
               black_level: int = BLACK_LEVEL,
               white_level: int = WHITE_LEVEL,
               color_matrix: tuple[int, ...] = M11_COLOR_MATRIX_D65,
               as_shot_neutral: tuple[tuple[int, int], ...] = M11_AS_SHOT_NEUTRAL_D65) -> bytes:
    """Wrap 16-bit LE uncompressed RGGB Bayer data in a valid Adobe DNG 1.4 file."""
    if width <= 0 or height <= 0 or (width & 1) or (height & 1):
        raise ValueError(f"Bayer DNG dimensions must be positive even integers, got {width}x{height}")
    if width > 0xFFFFFFFF or height > 0xFFFFFFFF:
        raise ValueError(f"DNG dimensions exceed 32-bit TIFF range: {width}x{height}")
    if not (0 <= black_level < white_level <= 65535):
        raise ValueError(f"invalid sensor levels black={black_level}, white={white_level}")
    expected = width * height * 2
    if expected > 0xFFFFFFFF:
        raise ValueError(f"DNG byte count {expected} exceeds 32-bit TIFF range")
    if len(bayer16) != expected:
        raise ValueError(f"expected {expected} bytes of 16-bit Bayer data, got {len(bayer16)}")
    if len(color_matrix) != 9:
        raise ValueError(f"color_matrix must have 9 elements, got {len(color_matrix)}")
    cm_ints: list[int] = []
    for v in color_matrix:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"color_matrix entry {v!r} must be an integer")
        if v < -0x80000000 or v > 0x7FFFFFFF:
            raise ValueError(f"color_matrix value {v} out of int32 range")
        cm_ints.append(v)
    if len(as_shot_neutral) != 3:
        raise ValueError(f"as_shot_neutral must have 3 rationals, got {len(as_shot_neutral)}")
    asn_ints: list[int] = []
    for num, den in as_shot_neutral:
        if isinstance(num, bool) or isinstance(den, bool) or not isinstance(num, int) or not isinstance(den, int):
            raise ValueError(f"invalid AsShotNeutral rational ({num!r}, {den!r})")
        if num <= 0 or den <= 0 or num > 0xFFFFFFFF or den > 0xFFFFFFFF:
            raise ValueError(f"invalid AsShotNeutral rational ({num}, {den})")
        asn_ints.extend((num, den))

    def ascii_bytes(s: str) -> bytes:
        return s.encode("ascii", "replace") + b"\x00"

    # Assemble IFD entries as (tag, field_type, count, raw_bytes)
    entries: list[tuple[int, int, int, bytes]] = [
        (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, struct.pack("<I", 0)),
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, struct.pack("<I", width)),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, struct.pack("<I", height)),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, struct.pack("<H", 16)),
        (TAG_COMPRESSION, TYPE_SHORT, 1, struct.pack("<H", 1)),              # Uncompressed
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, struct.pack("<H", 32803)),          # CFA
        (TAG_MAKE, TYPE_ASCII, len(ascii_bytes(make)), ascii_bytes(make)),
        (TAG_MODEL, TYPE_ASCII, len(ascii_bytes(model)), ascii_bytes(model)),
        (TAG_STRIP_OFFSETS, TYPE_LONG, 1, struct.pack("<I", 0)),             # Patched below
        (TAG_ORIENTATION, TYPE_SHORT, 1, struct.pack("<H", 1)),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, struct.pack("<H", 1)),
        (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, struct.pack("<I", height)),
        (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, struct.pack("<I", expected)),
        (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, struct.pack("<H", 1)),
        (TAG_SOFTWARE, TYPE_ASCII, len(ascii_bytes(software)), ascii_bytes(software)),
        (TAG_CFA_REPEAT_DIM, TYPE_SHORT, 2, struct.pack("<HH", 2, 2)),
        (TAG_CFA_PATTERN, TYPE_BYTE, 4, bytes((0, 1, 1, 2))),                # RGGB
        (TAG_DNG_VERSION, TYPE_BYTE, 4, bytes((1, 4, 0, 0))),
        (TAG_DNG_BACKWARD_VERSION, TYPE_BYTE, 4, bytes((1, 1, 0, 0))),
        (TAG_UNIQUE_CAMERA_MODEL, TYPE_ASCII, len(ascii_bytes(unique_model)), ascii_bytes(unique_model)),
        (TAG_CFA_PLANE_COLOR, TYPE_BYTE, 3, bytes((0, 1, 2))),
        (TAG_CFA_LAYOUT, TYPE_SHORT, 1, struct.pack("<H", 1)),               # Rectangular
        (TAG_BLACK_LEVEL_REPEAT_DIM, TYPE_SHORT, 2, struct.pack("<HH", 2, 2)),
        (TAG_BLACK_LEVEL, TYPE_LONG, 4, struct.pack("<4I", black_level, black_level, black_level, black_level)),
        (TAG_WHITE_LEVEL, TYPE_LONG, 1, struct.pack("<I", white_level)),
        (TAG_COLOR_MATRIX_1, TYPE_SRATIONAL, 9, b"".join(struct.pack("<ii", v, 10000) for v in cm_ints)),
        (TAG_AS_SHOT_NEUTRAL, TYPE_RATIONAL, 3, struct.pack("<6I", *asn_ints)),
        (TAG_CALIBRATION_ILLUMINANT_1, TYPE_SHORT, 1, struct.pack("<H", 21)),  # D65
    ]
    if description:
        desc_b = ascii_bytes(description)
        entries.append((TAG_IMAGE_DESCRIPTION, TYPE_ASCII, len(desc_b), desc_b))

    entries.sort(key=lambda e: e[0])

    # Layout: 8-byte TIFF header | IFD (2 + 12*N + 4 bytes) | extra value payloads | pixel strip
    ifd_offset = 8
    ifd_size = 2 + 12 * len(entries) + 4
    extra_offset = ifd_offset + ifd_size
    extra_buf = bytearray()

    # Reserve exact offsets for out-of-line values (> 4 bytes)
    encoded_entries: list[tuple[int, int, int, bytes]] = []
    for tag, ftype, count, val in entries:
        if len(val) <= 4:
            encoded_entries.append((tag, ftype, count, val.ljust(4, b"\x00")))
        else:
            off = extra_offset + len(extra_buf)
            extra_buf.extend(val)
            if len(extra_buf) & 1:
                extra_buf.append(0)
            encoded_entries.append((tag, ftype, count, struct.pack("<I", off)))

    # Align pixel data to 16 bytes
    pad = (16 - ((extra_offset + len(extra_buf)) % 16)) % 16
    extra_buf.extend(b"\x00" * pad)
    pixel_offset = extra_offset + len(extra_buf)
    if pixel_offset > 0xFFFFFFFF:
        raise ValueError(f"DNG pixel offset {pixel_offset} exceeds 32-bit TIFF range")

    # Patch TAG_STRIP_OFFSETS with exact pixel_offset
    ifd_buf = bytearray()
    ifd_buf.extend(struct.pack("<H", len(encoded_entries)))
    for tag, ftype, count, val4 in encoded_entries:
        if tag == TAG_STRIP_OFFSETS:
            val4 = struct.pack("<I", pixel_offset)
        ifd_buf.extend(struct.pack("<HHI", tag, ftype, count))
        ifd_buf.extend(val4)
    ifd_buf.extend(struct.pack("<I", 0))  # next IFD = 0

    header = struct.pack("<2sHI", b"II", 42, ifd_offset)
    out = bytes(header) + bytes(ifd_buf) + bytes(extra_buf) + bayer16
    # macOS does not recognise a DNG smaller than 100 KiB. Nothing points at the padding.
    return out.ljust(100 * 1024, b"\x00")


def save_rgba_as_dng(path: str | Path, rgba: bytes | bytearray, width: int, height: int, *,
                     recipe_meta: dict | None = None) -> Path:
    """Convert ``rgba`` to a 14-bit Leica M11 Bayer DNG and write it to ``path``."""
    bayer = rgba_to_bayer14_rggb(rgba, width, height)
    desc = json.dumps(recipe_meta, separators=(",", ":")) if recipe_meta else ""
    dng = encode_dng(bayer, width, height, description=desc)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(dng)
    return out


def read_dng_tags(data: bytes) -> dict[int, object]:
    """Parse IFD0 tags from a little-endian TIFF/DNG buffer (for verification/tests)."""
    if len(data) < 8 or data[:2] != b"II" or struct.unpack_from("<H", data, 2)[0] != 42:
        raise ValueError("not a little-endian TIFF/DNG file")
    ifd_off = struct.unpack_from("<I", data, 4)[0]
    if ifd_off + 2 > len(data):
        raise ValueError(f"IFD0 offset {ifd_off} out of bounds (len={len(data)})")
    n_entries = struct.unpack_from("<H", data, ifd_off)[0]
    if ifd_off + 2 + n_entries * 12 > len(data):
        raise ValueError(f"IFD0 entries ({n_entries}) extend past EOF (len={len(data)})")

    type_sizes = {
        TYPE_BYTE: 1,
        TYPE_ASCII: 1,
        TYPE_SHORT: 2,
        TYPE_LONG: 4,
        TYPE_RATIONAL: 8,
        TYPE_SBYTE: 1,
        TYPE_UNDEFINED: 1,
        TYPE_SSHORT: 2,
        TYPE_SLONG: 4,
        TYPE_SRATIONAL: 8,
        TYPE_FLOAT: 4,
        TYPE_DOUBLE: 8,
    }
    scalar_fmts = {
        TYPE_SHORT: "H",
        TYPE_LONG: "I",
        TYPE_SBYTE: "b",
        TYPE_SSHORT: "h",
        TYPE_SLONG: "i",
        TYPE_FLOAT: "f",
        TYPE_DOUBLE: "d",
    }

    tags: dict[int, object] = {}
    for i in range(n_entries):
        pos = ifd_off + 2 + i * 12
        tag, ftype, count, val_or_off = struct.unpack_from("<HHII", data, pos)
        unit = type_sizes.get(ftype)
        if unit is None:
            continue
        size = unit * count
        if size <= 4:
            raw = data[pos + 8 : pos + 8 + size]
        else:
            if val_or_off + size > len(data):
                raise ValueError(f"TIFF tag {tag} payload out of bounds ({val_or_off} + {size} > {len(data)})")
            raw = data[val_or_off : val_or_off + size]

        if ftype == TYPE_ASCII:
            tags[tag] = raw.rstrip(b"\x00").decode("ascii", "replace")
        elif ftype == TYPE_BYTE:
            tags[tag] = tuple(raw)
        elif ftype == TYPE_UNDEFINED:
            tags[tag] = bytes(raw)
        elif ftype in scalar_fmts:
            vals = struct.unpack(f"<{count}{scalar_fmts[ftype]}", raw)
            tags[tag] = vals[0] if count == 1 else vals
        elif ftype in (TYPE_RATIONAL, TYPE_SRATIONAL):
            fmt_ch = "I" if ftype == TYPE_RATIONAL else "i"
            vals = struct.unpack(f"<{count * 2}{fmt_ch}", raw)
            tags[tag] = tuple((vals[j], vals[j + 1]) for j in range(0, len(vals), 2))
    return tags
