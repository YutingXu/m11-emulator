# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Pluggable hardware models.

A device owns a range of addresses. The bus calls ``read``/``write`` with an
offset from the device's base. To model a new peripheral, subclass ``Device``
and add it with ``machine.add_device(...)``; nothing else needs to change.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


class Device:
    """Base class: reads return 0, writes are ignored."""

    def __init__(self, name: str, base: int, size: int):
        self.name, self.base, self.size = name, base, size

    def read(self, offset: int, size: int) -> int:
        return 0

    def write(self, offset: int, size: int, value: int) -> None:
        pass

    def contains(self, address: int) -> bool:
        return self.base <= address < self.base + self.size


class Stub(Device):
    """Register file that remembers writes and reads them back.

    ``reads`` presets values for offsets the firmware polls, for example a
    status bit it waits on: ``Stub("clk", 0x1d021000, 0x4000, reads={0x10: 1})``.
    """

    def __init__(self, name, base, size, reads: dict[int, int] | None = None):
        super().__init__(name, base, size)
        self.values: dict[int, int] = {}
        for off, val in (reads or {}).items():
            val &= 0xFFFFFFFF
            if off & 3 == 0:
                self.values[off] = val
            else:
                width = 4 if val > 0xFFFF else (2 if val > 0xFF else 1)
                self.write(off, width, val)

    def read(self, offset, size):
        if size == 4 and (offset & 3) == 0:
            return self.values.get(offset, 0)
        if (offset & 3) + size <= 4:
            word = self.values.get(offset & ~3, 0)
            return (word >> (8 * (offset & 3))) & ((1 << (8 * size)) - 1)
        out = 0
        for i in range(size):
            pos = offset + i
            word = self.values.get(pos & ~3, 0)
            out |= ((word >> (8 * (pos & 3))) & 0xFF) << (8 * i)
        return out

    def write(self, offset, size, value):
        if size == 4 and (offset & 3) == 0:
            self.values[offset] = value & 0xFFFFFFFF
            return
        if (offset & 3) + size <= 4:
            word_off = offset & ~3
            shift = 8 * (offset & 3)
            mask = ((1 << (8 * size)) - 1) << shift
            cur = self.values.get(word_off, 0)
            self.values[word_off] = (cur & ~mask) | ((value << shift) & mask)
            return
        for i in range(size):
            pos = offset + i
            word_off = pos & ~3
            shift = 8 * (pos & 3)
            cur = self.values.get(word_off, 0)
            self.values[word_off] = (cur & ~(0xFF << shift)) | (((value >> (8 * i)) & 0xFF) << shift)


class Uart(Device):
    """Collects bytes written to a transmit register and reports 'ready' on reads."""

    def __init__(self, name, base, size, tx_offset: int = 0, ready: int = 0xFFFFFFFF):
        super().__init__(name, base, size)
        self.tx_offset, self.ready = tx_offset, ready
        self.output = bytearray()

    def read(self, offset, size):
        return self.ready & ((1 << (8 * size)) - 1)

    def write(self, offset, size, value):
        if offset == self.tx_offset:
            self.output.append(value & 0xFF)

    @property
    def text(self) -> str:
        return self.output.decode("ascii", "replace")


@dataclass
class Access:
    pc: int
    address: int
    size: int
    write: bool
    value: int
    device: str


class Bus:
    """Routes memory-mapped I/O to devices and records what the firmware touches."""

    def __init__(self, log_limit: int = 2000):
        self.devices: list[Device] = []
        self.named_regions: list[tuple[int, int, str]] = []   # labels only, no model
        self.counts: Counter[str] = Counter()
        self.first_pc: dict[str, int] = {}
        self.log: list[Access] = []
        self.log_limit = log_limit
        self.unknown = Stub("unknown", 0, 1 << 32)
        # Answers for unmodelled registers, valid only when read from one area of
        # code: address -> {pc >> 8: value}. See Machine.auto_answer.
        self.answers: dict[int, dict[int, int]] = {}
        self.recent: Counter[int] = Counter()     # unmodelled reads since last cleared
        self.recent_sites: Counter[tuple[int, int]] = Counter()
        self._dev_ranges: list[tuple[int, int, Device, str]] = []
        self._label_ranges: list[tuple[int, int, str]] = []
        self._page_cache: dict[int, tuple[Device, str] | None] = {}
        self._addr_cache: dict[int, tuple[Device, str]] = {}

    def _invalidate_cache(self) -> None:
        self._page_cache.clear()
        self._addr_cache.clear()

    def add(self, device: Device) -> Device:
        self.devices.append(device)
        # Smallest device wins when ranges nest.
        self.devices.sort(key=lambda d: d.size)
        self._dev_ranges = [(d.base, d.base + d.size, d, d.name) for d in self.devices]
        self._invalidate_cache()
        return device

    def label(self, base: int, size: int, name: str) -> None:
        """Name a region for reports without modelling it."""
        self.named_regions.append((base, size, name))
        self.named_regions.sort(key=lambda r: r[1])
        self._label_ranges = [(b, b + s, n) for b, s, n in self.named_regions]
        self._invalidate_cache()

    def _scan_address(self, address: int) -> tuple[Device, str]:
        for lo, hi, device, name in self._dev_ranges:
            if lo <= address < hi:
                return device, name
        for lo, hi, name in self._label_ranges:
            if lo <= address < hi:
                return self.unknown, name
        return self.unknown, f"unknown@{address & ~0xFFF:#010x}"

    def _lookup_uncached(self, address: int) -> tuple[Device, str]:
        page = address >> 12
        if page not in self._page_cache:
            page_start = page << 12
            page_end = page_start + 0x1000
            mixed = False
            for lo, hi, _, _ in self._dev_ranges:
                if lo < page_end and hi > page_start and not (lo <= page_start and hi >= page_end):
                    mixed = True
                    break
            if not mixed:
                for lo, hi, _ in self._label_ranges:
                    if lo < page_end and hi > page_start and not (lo <= page_start and hi >= page_end):
                        mixed = True
                        break
            if not mixed:
                entry = self._scan_address(page_start)
                self._page_cache[page] = entry
                return entry
            self._page_cache[page] = None
        entry = self._scan_address(address)
        if len(self._addr_cache) < 16384:
            self._addr_cache[address] = entry
        return entry

    def lookup(self, address: int) -> tuple[Device, str]:
        entry = self._page_cache.get(address >> 12)
        if entry is not None:
            return entry
        entry = self._addr_cache.get(address)
        if entry is not None:
            return entry
        return self._lookup_uncached(address)

    def access(self, pc: int, address: int, size: int, write: bool, value: int = 0) -> int:
        entry = self._page_cache.get(address >> 12)
        if entry is None:
            entry = self._addr_cache.get(address)
            if entry is None:
                entry = self._lookup_uncached(address)
        device, name = entry
        offset = address - device.base
        if write:
            device.write(offset, size, value)
        else:
            value = device.read(offset, size)
            if device is self.unknown:
                self.recent[address] += 1
                blk = pc >> 8
                self.recent_sites[(address, blk)] += 1
                answer = self.answers.get(address)
                if answer is not None:
                    ans = answer.get(blk)
                    if ans is not None:
                        value = ans & ((1 << (8 * size)) - 1)
        self.counts[name] += 1
        if name not in self.first_pc:
            self.first_pc[name] = pc
        if len(self.log) < self.log_limit:
            self.log.append(Access(pc, address, size, write, value, name))
        return value
