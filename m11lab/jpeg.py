# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Pure-Python baseline JPEG (SOF0) to NV12 (YCbCr 4:2:0) decoder.

Zero external dependencies (standard library only). Used by ``JpegCodec``
(Socionext JDSJPG at ``0x298c0000``) to decode real JFIF bitstreams (such as
the M11's ``gui/welcome_video.bin`` frames) directly into guest Y/CbCr RAM.
"""
from __future__ import annotations

import math
import struct

from . import _simd


# Standard JPEG zig-zag order (index in 64-element natural 8x8 block)
_ZIGZAG = (
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
)

# Precomputed 1D cosine matrix C[u][x] = alpha(u) * cos((2x+1)*u*pi/16) / 2
_COS = tuple(
    tuple(
        (0.5 / math.sqrt(2.0) if u == 0 else 0.5) * math.cos((2 * x + 1) * u * math.pi / 16.0)
        for x in range(8)
    )
    for u in range(8)
)


def _idct_8x8(block: list[int], last_nz: int) -> list[int]:
    """Fast 8x8 inverse DCT with DC-only fast path; outputs 64 clamped uint8s."""
    if last_nz == 0:
        v = int(block[0] * 0.125 + 128.5)
        v = 0 if v < 0 else (255 if v > 255 else v)
        return [v] * 64

    # 1D IDCT along rows
    tmp = [0.0] * 64
    c0, c1, c2, c3, c4, c5, c6, c7 = _COS
    for r in range(8):
        off = r * 8
        b0, b1, b2, b3, b4, b5, b6, b7 = block[off : off + 8]
        if not (b0 or b1 or b2 or b3 or b4 or b5 or b6 or b7):
            continue
        if not (b1 or b2 or b3 or b4 or b5 or b6 or b7):
            dc = b0 * c0[0]
            tmp[off : off + 8] = [dc] * 8
            continue
        for x in range(8):
            tmp[off + x] = (
                b0 * c0[x] + b1 * c1[x] + b2 * c2[x] + b3 * c3[x]
                + b4 * c4[x] + b5 * c5[x] + b6 * c6[x] + b7 * c7[x]
            )

    # 1D IDCT along columns
    out = [0] * 64
    for col in range(8):
        t0 = tmp[col]
        t1 = tmp[col + 8]
        t2 = tmp[col + 16]
        t3 = tmp[col + 24]
        t4 = tmp[col + 32]
        t5 = tmp[col + 40]
        t6 = tmp[col + 48]
        t7 = tmp[col + 56]
        for y in range(8):
            val = (
                t0 * c0[y] + t1 * c1[y] + t2 * c2[y] + t3 * c3[y]
                + t4 * c4[y] + t5 * c5[y] + t6 * c6[y] + t7 * c7[y]
            )
            iv = int(val + 128.5)
            out[y * 8 + col] = 0 if iv < 0 else (255 if iv > 255 else iv)
    return out


class _HuffTable:
    """Fast canonical Huffman table with 8-bit prefix acceleration."""

    def __init__(self, counts: bytes, symbols: bytes):
        if len(counts) != 16:
            raise ValueError(f"invalid JPEG DHT counts length {len(counts)}")
        if len(symbols) != sum(counts):
            raise ValueError("invalid JPEG DHT symbol count mismatch")
        self.fast_sym = [-1] * 256
        self.fast_len = [0] * 256
        self.slow: dict[tuple[int, int], int] = {}
        code = 0
        idx = 0
        for bit_len in range(1, 17):
            cnt = counts[bit_len - 1]
            limit = 1 << bit_len
            for _ in range(cnt):
                if code >= limit:
                    raise ValueError("invalid over-committed JPEG Huffman table")
                sym = symbols[idx]
                idx += 1
                if bit_len <= 8:
                    pad = 8 - bit_len
                    base = code << pad
                    for fill in range(1 << pad):
                        self.fast_sym[base | fill] = sym
                        self.fast_len[base | fill] = bit_len
                else:
                    self.slow[(bit_len, code)] = sym
                code += 1
            code <<= 1


class _BitReader:
    """JPEG entropy-coded bit reader handling 0xFF 0x00 byte stuffing."""

    def __init__(self, data: bytes, pos: int):
        self.data = data
        self.pos = pos
        self.end = len(data)
        self.buf = 0
        self.bits = 0
        self.pad_bits = 0

    def _fill(self, need: int) -> None:
        data = self.data
        pos = self.pos
        end = self.end
        buf = self.buf
        bits = self.bits
        pad_bits = self.pad_bits
        while bits < need:
            if pos >= end:
                buf <<= 8
                bits += 8
                pad_bits += 8
                continue
            b = data[pos]
            pos += 1
            if b == 0xFF:
                if pos < end:
                    nxt = data[pos]
                    if nxt == 0x00:
                        pos += 1
                    elif 0xD0 <= nxt <= 0xD7:
                        # Restart marker encountered mid-fill; pad with zeros
                        pos -= 1
                        b = 0
                        pad_bits += 8
                    else:
                        pos -= 1
                        b = 0
                        pad_bits += 8
                else:
                    # Lone 0xFF at EOF: truncated marker or byte-stuffing
                    pos -= 1
                    b = 0
                    pad_bits += 8
            buf = (buf << 8) | b
            bits += 8
        self.pos = pos
        self.buf = buf
        self.bits = bits
        self.pad_bits = pad_bits

    def align_to_restart(self, expected_rst: int | None = None) -> None:
        self.buf = 0
        self.bits = 0
        self.pad_bits = 0
        while self.pos + 1 < self.end:
            if self.data[self.pos] == 0xFF:
                nxt = self.data[self.pos + 1]
                if nxt == 0xFF:
                    self.pos += 1
                    continue
                if nxt == 0x00:
                    self.pos += 2
                    continue
                if 0xD0 <= nxt <= 0xD7:
                    if expected_rst is not None and nxt != expected_rst:
                        raise ValueError(
                            f"unexpected JPEG restart marker 0x{nxt:02X} (expected 0x{expected_rst:02X})"
                        )
                    self.pos += 2
                    return
                raise ValueError("missing JPEG restart marker before next marker segment")
            self.pos += 1
        raise ValueError("missing JPEG restart marker in entropy bitstream")

    def finish_scan_pos(self) -> int:
        """Return byte offset of the next marker segment after the current scan."""
        p = self.pos
        end = self.end
        data = self.data
        while p < end:
            if data[p] == 0xFF:
                if p + 1 < end and data[p + 1] == 0x00:
                    p += 2
                    continue
                return p
            p += 1
        return end

    def get_bits(self, n: int) -> int:
        if n == 0:
            return 0
        if self.bits < n:
            self._fill(n)
        if self.bits - self.pad_bits < n:
            raise ValueError("truncated JPEG entropy bitstream")
        self.bits -= n
        val = (self.buf >> self.bits) & ((1 << n) - 1)
        self.buf &= (1 << self.bits) - 1
        return val

    def decode_huff(self, table: _HuffTable) -> int:
        if self.bits < 16:
            self._fill(16)
        real_bits = self.bits - self.pad_bits
        if real_bits <= 0:
            raise ValueError("truncated JPEG entropy bitstream")
        top8 = (self.buf >> (self.bits - 8)) & 0xFF
        sym = table.fast_sym[top8]
        if sym >= 0:
            length = table.fast_len[top8]
            if length > real_bits:
                raise ValueError("truncated JPEG entropy bitstream")
            self.bits -= length
            self.buf &= (1 << self.bits) - 1
            return sym
        slow = table.slow
        for length in range(9, 17):
            if length > real_bits:
                raise ValueError("truncated JPEG entropy bitstream")
            code = (self.buf >> (self.bits - length)) & ((1 << length) - 1)
            s = slow.get((length, code))
            if s is not None:
                self.bits -= length
                self.buf &= (1 << self.bits) - 1
                return s
        raise ValueError("invalid Huffman code in JPEG bitstream")


def _extend(bits: int, size: int) -> int:
    if size == 0:
        return 0
    if bits < (1 << (size - 1)):
        return bits - ((1 << size) - 1)
    return bits


# Room for a full-resolution M11 still (9528x6328). The limit is applied to the header,
# before anything is allocated: a 141-byte file can declare 65535x65535.
MAX_JPEG_PIXELS = 64_000_000

# Same clamp as m11_simd.c. Real coefficients stay within about +/-2**15.
_COEFF_LIMIT = 1 << 20


def _dequant(v: int, q: int) -> int:
    return max(-_COEFF_LIMIT, min(_COEFF_LIMIT, v * q))


def _decode_block(br: _BitReader, dc_tbl: _HuffTable, ac_tbl: _HuffTable,
                  qt: list[int], prev_dc: int) -> tuple[list[int], int]:
    block = [0] * 64
    s = br.decode_huff(dc_tbl)
    if s > 15:
        raise ValueError(f"invalid JPEG DC magnitude category {s}")
    diff = _extend(br.get_bits(s), s)
    dc = prev_dc + diff
    block[0] = _dequant(dc, qt[0])
    last_nz = 0
    k = 1
    zz = _ZIGZAG
    while k < 64:
        rs = br.decode_huff(ac_tbl)
        if rs == 0:
            break
        run = rs >> 4
        size = rs & 0x0F
        if size == 0:
            if run == 15:
                k += 16
                continue
            break
        k += run
        if k >= 64:
            break
        val = _extend(br.get_bits(size), size)
        idx = zz[k]
        block[idx] = _dequant(val, qt[k])
        last_nz = k
        k += 1
    return _idct_8x8(block, last_nz), dc


def _place_block(px_blk: list[int], comp_idx: int, bx_comp: int, by_comp: int,
                 max_h: int, max_v: int, hs: int, vs: int,
                 width: int, height: int, uv_w: int, uv_h: int,
                 y_plane: bytearray, uv_plane: bytearray) -> None:
    """Copy a decoded 8x8 component block into NV12 ``y_plane`` or ``uv_plane``."""
    div_x = (max_h % hs == 0)
    div_y = (max_v % vs == 0)
    if comp_idx == 0:
        if hs == max_h and vs == max_v:
            max_row = min(8, height - by_comp)
            max_col = min(8, width - bx_comp)
            if max_col == 8:
                for ry in range(max_row):
                    dst = (by_comp + ry) * width + bx_comp
                    src = ry * 8
                    y_plane[dst : dst + 8] = bytes(px_blk[src : src + 8])
            elif max_col > 0:
                for ry in range(max_row):
                    dst = (by_comp + ry) * width + bx_comp
                    src = ry * 8
                    y_plane[dst : dst + max_col] = bytes(px_blk[src : src + max_col])
            return

        scale_x = max_h // hs
        scale_y = max_v // vs
        for ry in range(8):
            y0 = (by_comp + ry) * scale_y if div_y else ((by_comp + ry) * max_v) // vs
            if y0 >= height:
                break
            y1 = min(height, y0 + scale_y if div_y else ((by_comp + ry + 1) * max_v) // vs)
            srow = ry * 8
            for rx in range(8):
                x0 = (bx_comp + rx) * scale_x if div_x else ((bx_comp + rx) * max_h) // hs
                if x0 >= width:
                    break
                x1 = min(width, x0 + scale_x if div_x else ((bx_comp + rx + 1) * max_h) // hs)
                if x0 >= x1:
                    continue
                fill = bytes([px_blk[srow + rx]]) * (x1 - x0)
                for yy in range(y0, y1):
                    y_plane[yy * width + x0 : yy * width + x1] = fill
    elif comp_idx in (1, 2):
        ch_off = 0 if comp_idx == 1 else 1
        if max_h == 2 * hs and max_v == 2 * vs:
            # Exact 4:2:0 direct placement (1 chroma sample per 2x2 luma)
            max_row = min(8, uv_h - by_comp)
            max_col = min(8, (uv_w >> 1) - bx_comp)
            for ry in range(max_row):
                drow = (by_comp + ry) * uv_w + bx_comp * 2 + ch_off
                srow = ry * 8
                for rx in range(max_col):
                    uv_plane[drow + rx * 2] = px_blk[srow + rx]
            return

        # General chroma placement/replication (4:4:4, 4:2:2, 4:1:1, 3:2, etc.) to 4:2:0 NV12
        scale_x = max_h // hs
        scale_y = max_v // vs
        max_cx = uv_w >> 1
        for ry in range(8):
            y0 = (by_comp + ry) * scale_y if div_y else ((by_comp + ry) * max_v) // vs
            if y0 >= height:
                break
            y1 = y0 + scale_y if div_y else ((by_comp + ry + 1) * max_v) // vs
            cy0 = (y0 + 1) >> 1
            cy1 = min(uv_h, (y1 + 1) >> 1)
            if cy0 >= cy1:
                continue
            srow = ry * 8
            for rx in range(8):
                x0 = (bx_comp + rx) * scale_x if div_x else ((bx_comp + rx) * max_h) // hs
                if x0 >= width:
                    break
                x1 = x0 + scale_x if div_x else ((bx_comp + rx + 1) * max_h) // hs
                cx0 = (x0 + 1) >> 1
                cx1 = min(max_cx, (x1 + 1) >> 1)
                if cx0 >= cx1:
                    continue
                val = px_blk[srow + rx]
                for cy in range(cy0, cy1):
                    drow = cy * uv_w + ch_off
                    for cx in range(cx0, cx1):
                        uv_plane[drow + cx * 2] = val


def _lookup_scan_tables(
    scan_order: list[tuple[int, int, int]],
    comps: list[tuple[int, int, int, int]],
    dc_tables: dict[int, _HuffTable],
    ac_tables: dict[int, _HuffTable],
    q_tables: dict[int, list[int]],
) -> list[tuple[int, int, int, _HuffTable, _HuffTable, list[int]]]:
    resolved = []
    for comp_idx, dc_id, ac_id in scan_order:
        _, hs, vs, qt_id = comps[comp_idx]
        dc_tbl = dc_tables.get(dc_id)
        ac_tbl = ac_tables.get(ac_id)
        qt = q_tables.get(qt_id)
        if dc_tbl is None:
            raise ValueError(f"missing JPEG DC Huffman table {dc_id}")
        if ac_tbl is None:
            raise ValueError(f"missing JPEG AC Huffman table {ac_id}")
        if qt is None:
            raise ValueError(f"missing JPEG quantization table {qt_id}")
        resolved.append((comp_idx, hs, vs, dc_tbl, ac_tbl, qt))
    return resolved


def decode_jpeg_to_nv12(
    data: bytes, *, max_pixels: int = MAX_JPEG_PIXELS
) -> tuple[int, int, bytes, bytes]:
    """Decode a baseline JPEG (SOF0) into ``(width, height, y_plane, uv_plane)`` (NV12).

    Grayscale and YCbCr only. Raises ``ValueError`` for anything else, including CMYK,
    progressive files, and images larger than ``max_pixels``.
    """
    if _simd.available():
        return _simd.decode_jpeg_to_nv12_simd(data, max_pixels)
    if len(data) < 4 or data[0:2] != b"\xFF\xD8":
        raise ValueError("not a JPEG bitstream (missing SOI)")

    pos = 2
    end = len(data)
    q_tables: dict[int, list[int]] = {}
    dc_tables: dict[int, _HuffTable] = {}
    ac_tables: dict[int, _HuffTable] = {}
    width = height = 0
    comps: list[tuple[int, int, int, int]] = []  # (cid, h_samp, v_samp, qt_id)
    restart_interval = 0
    has_jfif = adobe_rgb = False
    max_h = max_v = 1
    uv_w = uv_h = 0
    y_plane: bytearray | None = None
    uv_plane: bytearray | None = None
    scans_decoded = 0
    decoded_comps: set[int] = set()

    while pos < end:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < end and data[pos] == 0xFF:
            pos += 1
        if pos >= end:
            raise ValueError("truncated JPEG marker at EOF")
        marker = data[pos]
        pos += 1
        if marker == 0xD9:  # EOI
            break
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
            continue
        if pos + 2 > end:
            raise ValueError(f"truncated JPEG marker 0x{marker:02X} length")
        seg_len = struct.unpack_from(">H", data, pos)[0]
        if seg_len < 2 or pos + seg_len > end:
            raise ValueError(f"invalid or truncated JPEG marker 0x{marker:02X} segment length {seg_len}")
        seg_end = pos + seg_len
        p = pos + 2

        if marker == 0xDB:  # DQT
            while p < seg_end:
                pq_tq = data[p]
                p += 1
                prec = pq_tq >> 4
                tq = pq_tq & 0x0F
                if prec == 0:
                    if p + 64 > seg_end:
                        raise ValueError("truncated JPEG DQT segment")
                    q_tables[tq] = list(data[p : p + 64])
                    p += 64
                elif prec == 1:
                    if p + 128 > seg_end:
                        raise ValueError("truncated JPEG 16-bit DQT segment")
                    q_tables[tq] = list(struct.unpack_from(">64H", data, p))
                    p += 128
                else:
                    raise ValueError(f"invalid JPEG DQT precision {prec}")
        elif marker == 0xC0:  # SOF0 baseline
            if scans_decoded > 0:
                raise ValueError("duplicate JPEG SOF0 marker after scan")
            if p + 6 > seg_end:
                raise ValueError("truncated JPEG SOF0 header")
            prec, height, width, ncomp = struct.unpack_from(">BHHB", data, p)
            if prec != 8:
                raise ValueError(f"unsupported JPEG precision {prec}")
            if width == 0 or height == 0 or ncomp == 0:
                raise ValueError(f"invalid JPEG dimensions/components {width}x{height}x{ncomp}")
            if ncomp not in (1, 3):
                raise ValueError(
                    f"unsupported JPEG colour format with {ncomp} components (expected grayscale or YCbCr)"
                )
            if width * height > max_pixels:
                raise ValueError(f"JPEG dimensions too large: {width}x{height}")
            p += 6
            if p + ncomp * 3 > seg_end:
                raise ValueError("truncated JPEG SOF0 component table")
            comps = []
            seen_cids: set[int] = set()
            for _ in range(ncomp):
                cid, hv, tq = data[p], data[p + 1], data[p + 2]
                if cid in seen_cids:
                    raise ValueError(f"duplicate JPEG component id {cid} in SOF0")
                seen_cids.add(cid)
                hs, vs = hv >> 4, hv & 0x0F
                if not (1 <= hs <= 4 and 1 <= vs <= 4):
                    raise ValueError(f"invalid JPEG sampling factor {hs}x{vs} for component {cid}")
                comps.append((cid, hs, vs, tq))
                p += 3
        elif marker in (0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            raise ValueError("progressive or other non-baseline JPEG; save it again as a baseline JPEG")
        elif marker == 0xE0 and data[p : min(p + 5, seg_end)] == b"JFIF\0":
            has_jfif = True
        elif marker == 0xEE and p + 12 <= seg_end and data[p : p + 5] == b"Adobe":
            adobe_rgb = data[p + 11] == 0
        elif marker == 0xC4:  # DHT
            while p < seg_end:
                if p + 17 > seg_end:
                    raise ValueError("truncated JPEG DHT segment")
                tc_th = data[p]
                p += 1
                tc, th = tc_th >> 4, tc_th & 0x0F
                if tc not in (0, 1):
                    raise ValueError(f"invalid JPEG DHT table class {tc}")
                counts = data[p : p + 16]
                p += 16
                total = sum(counts)
                if p + total > seg_end:
                    raise ValueError("truncated JPEG DHT symbol table")
                syms = data[p : p + total]
                p += total
                tbl = _HuffTable(counts, syms)
                if tc == 0:
                    dc_tables[th] = tbl
                else:
                    ac_tables[th] = tbl
        elif marker == 0xDD:  # DRI
            if p + 2 > seg_end:
                raise ValueError("truncated JPEG DRI segment")
            restart_interval = struct.unpack_from(">H", data, p)[0]
        elif marker == 0xDA:  # SOS
            if not width or not height or not comps:
                raise ValueError("JPEG SOS encountered before SOF0")
            if len(comps) == 3 and adobe_rgb and not has_jfif:
                raise ValueError("JPEG stored as RGB; save it again as a normal (YCbCr) JPEG")
            if p + 1 > seg_end:
                raise ValueError("truncated JPEG SOS header")
            ns = data[p]
            p += 1
            if ns == 0 or p + ns * 2 + 3 > seg_end:
                raise ValueError(f"invalid JPEG SOS component count {ns}")
            cid_to_idx = {c[0]: idx for idx, c in enumerate(comps)}
            scan_order: list[tuple[int, int, int]] = []
            seen_scan_cids: set[int] = set()
            for _ in range(ns):
                cs, td_ta = data[p], data[p + 1]
                p += 2
                if cs not in cid_to_idx:
                    raise ValueError(f"unknown JPEG component id {cs} in SOS")
                if cs in seen_scan_cids:
                    raise ValueError(f"duplicate JPEG component id {cs} in SOS")
                seen_scan_cids.add(cs)
                scan_order.append((cid_to_idx[cs], td_ta >> 4, td_ta & 0x0F))

            if y_plane is None or uv_plane is None:
                max_h = max(c[1] for c in comps)
                max_v = max(c[2] for c in comps)
                y_plane = bytearray(width * height)
                uv_w = (width + 1) & ~1
                uv_h = (height + 1) // 2
                uv_plane = bytearray(b"\x80") * (uv_w * uv_h)

            resolved = _lookup_scan_tables(scan_order, comps, dc_tables, ac_tables, q_tables)
            br = _BitReader(data, seg_end)
            prev_dc = [0] * len(comps)
            mcu_count = 0
            rst_idx = 0

            if ns == 1:
                # Non-interleaved single-component scan: 1x1 8x8 block per MCU
                comp_idx, hs, vs, dc_tbl, ac_tbl, qt = resolved[0]
                comp_w = (width * hs + max_h - 1) // max_h
                comp_h = (height * vs + max_v - 1) // max_v
                blocks_x = (comp_w + 7) // 8
                blocks_y = (comp_h + 7) // 8
                for by_blk in range(blocks_y):
                    by_comp = by_blk * 8
                    for bx_blk in range(blocks_x):
                        if restart_interval and mcu_count and (mcu_count % restart_interval == 0):
                            br.align_to_restart(0xD0 + (rst_idx & 7))
                            rst_idx += 1
                            prev_dc[comp_idx] = 0
                        mcu_count += 1
                        px_blk, prev_dc[comp_idx] = _decode_block(
                            br, dc_tbl, ac_tbl, qt, prev_dc[comp_idx]
                        )
                        _place_block(
                            px_blk, comp_idx, bx_blk * 8, by_comp,
                            max_h, max_v, hs, vs, width, height, uv_w, uv_h,
                            y_plane, uv_plane,
                        )
            else:
                mcu_w = max_h * 8
                mcu_h = max_v * 8
                mcus_x = (width + mcu_w - 1) // mcu_w
                mcus_y = (height + mcu_h - 1) // mcu_h
                for my in range(mcus_y):
                    for mx in range(mcus_x):
                        if restart_interval and mcu_count and (mcu_count % restart_interval == 0):
                            br.align_to_restart(0xD0 + (rst_idx & 7))
                            rst_idx += 1
                            prev_dc = [0] * len(comps)
                        mcu_count += 1
                        for comp_idx, hs, vs, dc_tbl, ac_tbl, qt in resolved:
                            for vy in range(vs):
                                by_comp = (my * vs + vy) * 8
                                for hx in range(hs):
                                    bx_comp = (mx * hs + hx) * 8
                                    px_blk, prev_dc[comp_idx] = _decode_block(
                                        br, dc_tbl, ac_tbl, qt, prev_dc[comp_idx]
                                    )
                                    _place_block(
                                        px_blk, comp_idx, bx_comp, by_comp,
                                        max_h, max_v, hs, vs, width, height, uv_w, uv_h,
                                        y_plane, uv_plane,
                                    )
            for comp_idx, _, _ in scan_order:
                decoded_comps.add(comp_idx)
            scans_decoded += 1
            pos = br.finish_scan_pos()
            continue
        pos = seg_end

    if not width or not height or scans_decoded == 0 or y_plane is None or uv_plane is None:
        raise ValueError("incomplete JPEG headers (missing SOF0 or SOS)")
    if len(decoded_comps) != len(comps):
        raise ValueError(
            f"incomplete JPEG scans: decoded {len(decoded_comps)} of {len(comps)} components"
        )
    return width, height, bytes(y_plane), bytes(uv_plane)
