# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Decompressed M11 firmware image: the inner table of contents and its files.

Image header (little-endian):
    +0x00 magic 0x70c4ead3   +0x04 format word (0x10)
    +0x08 table offset       +0x0c entry count
    +0x10 table length       +0x14 MD5 of the table
Each table entry is ``entry_len`` (0x38) bytes:
    +0x00 entry length       +0x04 component type
    +0x08 flags              +0x0c component version
    +0x18 data offset *      +0x1c data size
    +0x20 MD5 of the data    +0x30 name length
    +0x34 name offset *
    (* relative to the end of the table)
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

MAGIC = 0x70C4EAD3

# Component types seen in M11 2.6.4. Roles for the unnamed ones come from the
# published notes (matnetik/m11-firmware-notes); treat them as leads.
TYPE_ROLES = {
    0x02033001: "lens shading table",
    0x02020001: "image parameter block",
    0x01000001: "bootloader",
    0x01010001: "main RTOS",
    0x01050001: "boot/power controller (Cortex-M0)",
    0x01060001: "Linux boot (kernel + device tree)",
    0x01060002: "Linux initramfs",
}


class ImageError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    index: int
    type: int
    flags: int
    version: int
    offset: int          # absolute offset in the image
    size: int
    md5: bytes
    name: str

    @property
    def role(self) -> str:
        return TYPE_ROLES.get(self.type, "")

    @property
    def label(self) -> str:
        return self.name or self.role or f"type {self.type:#010x}"


class Image:
    def __init__(self, data: bytes):
        if len(data) < 0x28:
            raise ImageError("image too short")
        magic, _, table_off, count, table_len = struct.unpack_from("<5I", data, 0)
        if magic != MAGIC:
            raise ImageError(f"bad inner magic {magic:#010x}")
        if table_off < 0x28 or table_off > len(data):
            raise ImageError(f"bad table offset {table_off:#x}")
        self.data = data
        self.table_offset = table_off
        self.table_length = table_len
        self.base = table_off + table_len
        if self.base > len(data):
            raise ImageError("table runs past the end of the image")
        self.entries: list[Entry] = []
        pos = table_off
        total = 0
        for index in range(count):
            if pos + 0x38 > self.base:
                raise ImageError(f"table truncated before entry {index}")
            entry_len, ctype, flags, version = struct.unpack_from("<4I", data, pos)
            if entry_len < 0x38 or pos + entry_len > self.base:
                raise ImageError(f"bad table entry {index}")
            off, size = struct.unpack_from("<2I", data, pos + 0x18)
            name_len, name_off = struct.unpack_from("<2I", data, pos + 0x30)
            if self.base + off + size > len(data):
                raise ImageError(f"entry {index} runs past the end of the image")
            total += size
            if total > len(data):
                raise ImageError("entries overlap: together they are larger than the image")
            name = ""
            if name_len:
                if self.base + name_off + name_len > len(data):
                    raise ImageError(f"entry {index} name runs past the end of the image")
                raw = data[self.base + name_off:self.base + name_off + name_len]
                name = raw.split(b"\0")[0].decode("ascii", "replace")
                name = "".join(ch if ch.isprintable() else "?" for ch in name)
            self.entries.append(Entry(index, ctype, flags, version, self.base + off, size,
                                      bytes(data[pos + 0x20:pos + 0x30]), name))
            pos += entry_len

    def table_md5_ok(self) -> bool:
        table = self.data[self.table_offset:self.base]
        return hashlib.md5(table).digest() == self.data[0x14:0x24]

    def read(self, entry: Entry | int) -> bytes:
        if isinstance(entry, int):
            entry = self.entries[entry]
        return self.data[entry.offset:entry.offset + entry.size]

    def entry_md5_ok(self, entry: Entry) -> bool:
        return hashlib.md5(self.read(entry)).digest() == entry.md5

    def verify(self) -> list[int]:
        """Indexes of entries whose MD5 does not match (empty when all match)."""
        return [e.index for e in self.entries if not self.entry_md5_ok(e)]

    def find(self, *, type: int | None = None, name: str | None = None) -> Entry:
        for e in self.entries:
            if (type is None or e.type == type) and (name is None or e.name == name):
                return e
        wanted = f"type {type:#010x}" if type is not None else f"name {name!r}"
        raise ImageError(f"this firmware has no component with {wanted}")
