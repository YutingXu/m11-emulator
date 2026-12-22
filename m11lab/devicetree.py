# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Minimal flattened device tree (FDT) reader.

The Linux part of the firmware carries a device tree: the SoC vendor's own list
of peripherals and their addresses. It is the cheapest hardware map available,
so the harness uses it to name the memory regions the firmware touches.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

FDT_MAGIC = 0xD00DFEED
_BEGIN, _END_NODE, _PROP, _NOP, _END = 1, 2, 3, 4, 9

MAX_DEPTH = 64      # same limit as the Linux kernel


class DeviceTreeError(ValueError):
    pass


@dataclass
class Node:
    name: str
    parent: "Node | None" = None
    props: dict[str, bytes] = field(default_factory=dict)
    children: list["Node"] = field(default_factory=list)

    @property
    def path(self) -> str:
        if self.parent is None:
            return "/"
        prefix = self.parent.path
        return prefix + ("" if prefix.endswith("/") else "/") + self.name

    def cells(self, prop: str) -> list[int]:
        raw = self.props.get(prop, b"")
        return list(struct.unpack(f">{len(raw) // 4}I", raw[:len(raw) // 4 * 4]))

    def text(self, prop: str) -> list[str]:
        raw = self.props.get(prop, b"")
        return [s.decode("ascii", "replace") for s in raw.split(b"\0") if s]

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


def find_blobs(data: bytes) -> list[tuple[int, int]]:
    """Offsets and sizes of plausible device tree blobs inside ``data``."""
    found, pos = [], 0
    magic = struct.pack(">I", FDT_MAGIC)
    while True:
        pos = data.find(magic, pos)
        if pos < 0:
            return found
        if pos + 40 <= len(data):
            total, off_struct, off_strings, _, version = struct.unpack_from(">5I", data, pos + 4)
            if (40 <= total <= len(data) - pos
                    and 40 <= off_struct < total
                    and 40 <= off_strings < total
                    and 16 <= version <= 17):
                found.append((pos, total))
        pos += 4


def parse(blob: bytes) -> Node:
    if len(blob) < 40 or struct.unpack_from(">I", blob, 0)[0] != FDT_MAGIC:
        raise DeviceTreeError("not a device tree blob")
    total, off_struct, off_strings = struct.unpack_from(">3I", blob, 4)
    if total < 40 or total > len(blob):
        raise DeviceTreeError("device tree is truncated")
    if off_struct < 40 or off_struct > total or off_strings < 40 or off_strings > total:
        raise DeviceTreeError("invalid device tree offsets")

    def string_at(off: int) -> str:
        start = off_strings + off
        if start >= total:
            raise DeviceTreeError("string offset out of bounds")
        end = blob.find(b"\0", start, total)
        if end < 0:
            raise DeviceTreeError("unterminated string in device tree")
        return blob[start:end].decode("ascii", "replace")

    root: Node | None = None
    depth = 0
    current: Node | None = None
    saw_end = False
    pos = off_struct
    while pos + 4 <= total:
        token = struct.unpack_from(">I", blob, pos)[0]
        pos += 4
        if token == _BEGIN:
            end = blob.find(b"\0", pos, total)
            if end < 0:
                raise DeviceTreeError("unterminated node name")
            depth += 1
            if depth > MAX_DEPTH:
                raise DeviceTreeError(f"nodes nested more than {MAX_DEPTH} deep")
            node = Node(blob[pos:end].decode("ascii", "replace"), current)
            pos = (end + 4) & ~3
            if current is None:
                if root is not None:
                    raise DeviceTreeError("multiple root nodes in device tree")
                root = node
            else:
                current.children.append(node)
            current = node
        elif token == _END_NODE:
            if current is None:
                raise DeviceTreeError("unbalanced node end")
            current = current.parent
            depth -= 1
        elif token == _PROP:
            if pos + 8 > total:
                raise DeviceTreeError("truncated property header")
            length, name_off = struct.unpack_from(">2I", blob, pos)
            pos += 8
            if pos + length > total:
                raise DeviceTreeError("property value exceeds device tree bounds")
            if current is None:
                raise DeviceTreeError("property outside a node")
            current.props[string_at(name_off)] = bytes(blob[pos:pos + length])
            pos = (pos + length + 3) & ~3
        elif token == _NOP:
            continue
        elif token == _END:
            saw_end = True
            break
        else:
            raise DeviceTreeError(f"unknown token {token:#x} at {pos - 4:#x}")
    if not saw_end:
        raise DeviceTreeError("device tree missing end marker")
    if current is not None:
        raise DeviceTreeError("unclosed node in device tree")
    if root is None:
        raise DeviceTreeError("empty device tree")
    return root


@dataclass(frozen=True)
class Region:
    path: str
    compatible: str
    base: int
    size: int
    status: str


def _cell_counts(node: Node) -> tuple[int, int]:
    addr = node.cells("#address-cells") or [2]
    size = node.cells("#size-cells") or [1]
    return addr[0], size[0]


def _translate(node: Node, address: int) -> int | None:
    """Translate an address in ``node``'s child address space to the CPU's view."""
    while node.parent is not None:
        if "ranges" not in node.props:
            return None                      # not memory mapped (I2C, SPI, ...)
        ranges = node.cells("ranges")
        if ranges:
            child_cells, size_cells = _cell_counts(node)
            parent_cells, _ = _cell_counts(node.parent)
            step = child_cells + parent_cells + size_cells
            if step == 0:
                raise DeviceTreeError("zero cell count in ranges translation")
            for i in range(0, len(ranges) - step + 1, step):
                child = _join(ranges[i:i + child_cells])
                parent = _join(ranges[i + child_cells:i + child_cells + parent_cells])
                length = _join(ranges[i + child_cells + parent_cells:i + step])
                if child <= address < child + length:
                    address = address - child + parent
                    break
            else:
                return None
        node = node.parent
    return address


def _join(cells: list[int]) -> int:
    value = 0
    for cell in cells:
        value = (value << 32) | cell
    return value


def regions(root: Node) -> list[Region]:
    """Memory-mapped register blocks declared in the tree, sorted by address."""
    out = []
    for node in root.walk():
        if node.parent is None or "reg" not in node.props:
            continue
        addr_cells, size_cells = _cell_counts(node.parent)
        if size_cells == 0:
            continue
        reg, step = node.cells("reg"), addr_cells + size_cells
        compatible = ",".join(node.text("compatible")) or node.text("device_type")[:1] and node.text("device_type")[0] or ""
        status = (node.text("status") or ["okay"])[0]
        for i in range(0, len(reg) - step + 1, step):
            base = _translate(node.parent, _join(reg[i:i + addr_cells]))
            size = _join(reg[i + addr_cells:i + step])
            if base is not None and size:
                out.append(Region(node.path, compatible, base, size, status))
    return sorted(out, key=lambda r: (r.base, r.size))
