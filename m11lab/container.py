# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Leica M11 ``.FW`` outer container: header, payload MD5 and LZ stream.

Read-only. The layout and the shape of the decompressor come from
matnetik/m11-firmware-notes (MIT); see THIRD_PARTY_NOTICES.md.

Header (little-endian, ``header_len`` bytes, 0x48 in 2.6.4):
    +0x00 magic 0x2e2caf3e      +0x04 header length
    +0x08 format word (0x10)    +0x0c decompressed size
    +0x14 payload size          +0x18 MD5 of the payload
    +0x28 bundle type (ASCII, stored reversed: 'TSUC' = CUST)
    +0x2c device id             +0x30 bundle version
    +0x34 "from" version        +0x38 "to" version
    +0x3c release label (display text)
    header_len-4: end marker 0xd1d350c1
Payload: first byte is the escape byte E, then the stream.
    byte != E         -> literal
    E, 0              -> literal E
    E, L, D (varints) -> copy L bytes from D bytes back
    Varints are big-endian, 7 bits per byte, top bit = continuation.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

from . import _simd

MAGIC = 0x2E2CAF3E
END_MARKER = 0xD1D350C1


class ContainerError(ValueError):
    pass


@dataclass(frozen=True)
class Header:
    header_len: int
    format_word: int
    decompressed_size: int
    payload_size: int
    payload_md5: bytes
    bundle_type: str
    device_id: int
    bundle_version: int
    from_version: int
    to_version: int
    label: str

    @property
    def bundle_version_text(self) -> str:
        return ".".join(f"{b:02d}" for b in self.bundle_version.to_bytes(4, "big"))


def _printable(raw: bytes) -> str:
    """Text from a file, without control characters that could reach a terminal."""
    return "".join(ch if ch.isprintable() else "?" for ch in raw.decode("ascii", "replace"))


def parse_header(fw: bytes) -> Header:
    if len(fw) < 0x48:
        raise ContainerError("file too short for a .FW header")
    magic, header_len, format_word, dsize, _, psize = struct.unpack_from("<6I", fw, 0)
    if magic != MAGIC:
        raise ContainerError(f"bad magic {magic:#010x}")
    if header_len < 0x48 or header_len > len(fw):
        raise ContainerError(f"bad header length {header_len:#x}")
    if struct.unpack_from("<I", fw, header_len - 4)[0] != END_MARKER:
        raise ContainerError("header end marker missing")
    if len(fw) - header_len != psize:
        raise ContainerError("payload size does not match file size")
    device_id, bundle, from_v, to_v = struct.unpack_from("<4I", fw, 0x2C)
    return Header(
        header_len=header_len,
        format_word=format_word,
        decompressed_size=dsize,
        payload_size=psize,
        payload_md5=bytes(fw[0x18:0x28]),
        bundle_type=_printable(bytes(fw[0x28:0x2C])[::-1]),
        device_id=device_id,
        bundle_version=bundle,
        from_version=from_v,
        to_version=to_v,
        label=_printable(bytes(fw[0x3C:header_len - 4]).split(b"\0")[0]),
    )


def payload_md5_ok(fw: bytes, header: Header | None = None) -> bool:
    header = header or parse_header(fw)
    return hashlib.md5(fw[header.header_len:]).digest() == header.payload_md5


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    value = 0
    n = len(buf)
    while i < n:
        b = buf[i]
        i += 1
        value = (value << 7) | (b & 0x7F)
        if value > 0xFFFFFFFF:
            raise ContainerError(f"varint overflow in LZ stream at {i - 1:#x}")
        if not b & 0x80:
            return value, i
    raise ContainerError("truncated varint in LZ stream")


def decompress_stream(payload: bytes, *, max_output: int | None = 256 * 1024 * 1024) -> bytes:
    """Decompress a raw Leica M11 LZ payload stream (starting at the escape byte)."""
    if not payload:
        return b""
    native = _simd.lz_decompress(payload, max_output)
    return _decompress_stream_python(payload, max_output) if native is None else native


def _decompress_stream_python(payload: bytes, max_output: int | None) -> bytes:
    escape = payload[0]
    marker = bytes([escape])
    limit = float("inf") if max_output is None else max_output
    out = bytearray()
    size = 0
    i, n = 1, len(payload)

    def too_big() -> ContainerError:
        return ContainerError(f"decompressed output exceeds limit ({max_output} bytes)")

    while i < n:
        j = payload.find(marker, i)
        if j < 0:
            j = n
        if j > i:
            size += j - i
            if size > limit:
                raise too_big()
            out += payload[i:j]
        if j == n:
            break
        i = j + 1
        # There are millions of these numbers and most are short, so decode those here.
        if i < n and payload[i] < 0x80:
            length = payload[i]
            i += 1
        else:
            length, i = _varint(payload, i)
        if length == 0:
            size += 1
            if size > limit:
                raise too_big()
            out.append(escape)
            continue
        if i < n and payload[i] < 0x80:
            distance = payload[i]
            i += 1
        elif i + 1 < n and payload[i + 1] < 0x80:
            distance = (payload[i] & 0x7F) << 7 | payload[i + 1]
            i += 2
        elif i + 2 < n and payload[i + 2] < 0x80:
            distance = (payload[i] & 0x7F) << 14 | (payload[i + 1] & 0x7F) << 7 | payload[i + 2]
            i += 3
        else:
            distance, i = _varint(payload, i)
        start = size - distance
        if distance == 0 or start < 0:
            raise ContainerError(f"bad back-reference at {j:#x}")
        size += length
        if size > limit:
            raise too_big()
        if distance >= length:
            out += out[start:start + length]
        else:  # overlapping copy repeats the window
            window = bytes(out[start:])
            out += (window * (length // distance + 1))[:length]
    return bytes(out)


def decompress(fw: bytes, *, max_output: int | None = 256 * 1024 * 1024) -> bytes:
    """Return the decompressed inner image. Verifies the payload MD5 and size."""
    header = parse_header(fw)
    if not payload_md5_ok(fw, header):
        raise ContainerError("payload MD5 mismatch")
    if max_output is not None and header.decompressed_size > max_output:
        raise ContainerError(
            f"decompressed size {header.decompressed_size} exceeds limit ({max_output} bytes)")
    out = decompress_stream(fw[header.header_len:], max_output=header.decompressed_size)
    if len(out) != header.decompressed_size:
        raise ContainerError(
            f"decompressed {len(out)} bytes, header says {header.decompressed_size}")
    return out
