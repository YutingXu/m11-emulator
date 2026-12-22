# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Models of the Socionext SC2000A blocks the main program needs to start.

They are small behavioural models written from public descriptions (the ARM
generic interrupt controller specification and the Linux drivers for the
Milbeaut timer and USIO serial port) plus what the firmware was seen to do.
Each can be replaced: build the machine with ``models=False`` and add your own.
"""
from __future__ import annotations

import math
from array import array
import re
import struct
import zlib

from unicorn import UcError

from .devices import Device, Stub


def clean_text(raw: bytes) -> str:
    """Decode serial output and drop terminal colour codes and carriage returns."""
    return re.sub(r"\x1b\[[0-9;]*m", "", raw.decode("ascii", "replace")).replace("\r", "")


def _read_lanes(get_word, offset: int, size: int, limit: int | None = None) -> int:
    """Extract ``size`` little-endian bytes starting at ``offset`` from 32-bit words."""
    if (offset & 3) == 0 and size == 4 and (limit is None or offset + 4 <= limit):
        return get_word(offset) & 0xFFFFFFFF
    end = offset + size if limit is None else min(limit, offset + size)
    val = 0
    for i in range(max(0, end - offset)):
        pos = offset + i
        word = get_word(pos & ~3)
        val |= ((word >> (8 * (pos & 3))) & 0xFF) << (8 * i)
    return val


def _iter_merged_words(get_word, offset: int, size: int, value: int, limit: int | None = None):
    """Yield ``(word_off, merged, lanes)`` for each 32-bit word touched by a write."""
    if (offset & 3) == 0 and size == 4 and (limit is None or offset + 4 <= limit):
        yield offset, value & 0xFFFFFFFF, (0, 1, 2, 3)
        return
    end = offset + size if limit is None else min(limit, offset + size)
    pos = offset
    while pos < end:
        word_off = pos & ~3
        word_end = min(end, word_off + 4)
        cur = get_word(word_off)
        mask = shifted = 0
        lanes = []
        for p in range(pos, word_end):
            lane = p & 3
            lanes.append(lane)
            byte_val = (value >> (8 * (p - offset))) & 0xFF
            mask |= 0xFF << (8 * lane)
            shifted |= byte_val << (8 * lane)
        yield word_off, (cur & ~mask) | shifted, tuple(lanes)
        pos = word_end


def _wrap_countdown(overflow: float, period: int) -> tuple[int, float]:
    """Return ``(wraps, new_count)`` after ``overflow`` counts past zero."""
    q, rem = divmod(overflow, period)
    if rem == 0:
        return int(q), 0.0
    return int(q) + 1, min(period - rem, math.nextafter(float(period), 0.0))


def _trim_log(entries: list, limit: int = 20_000) -> None:
    """Drop the older half of a record that would otherwise grow for as long as the firmware runs."""
    if len(entries) > limit:
        del entries[: limit // 2]


class Gic(Device):
    """ARM generic interrupt controller: distributor and CPU interfaces.

    Covers enable/pending/active state, priorities, CPU targets,
    software-generated interrupts between cores, acknowledge and end of
    interrupt. Interrupts 0-31 are per core; the rest are shared.

    The firmware never switches the controller on or sets the priority mask
    itself (the bootloader has done that before it runs), so both start open.
    """

    DISTRIBUTOR, CPU_INTERFACE = 0x1000, 0x2000

    def __init__(self, machine, base: int = 0x1D000000, lines: int = 512, name: str = "interrupt-controller"):
        super().__init__(name, base, 0x3000)
        self.machine = machine
        self.cpus = len(machine.cores)
        self.lines = lines
        self.dist_ctlr = 1
        self.cpu_ctlr = [1] * self.cpus
        self.enabled = [set() for _ in range(self.cpus)]          # per core, for 0-31; shared ones in all
        self.pending = [dict() for _ in range(self.cpus)]         # irq -> list of source cores
        self.active = [list() for _ in range(self.cpus)]          # stack of (irq, source)
        self.priority = [dict() for _ in range(self.cpus)]        # irq -> 0..255
        self.targets: dict[int, int] = {}                         # irq -> core bit mask
        self.level: set[int] = set()                              # lines held high by devices
        self.mask = [0xFF] * self.cpus                            # priority mask per core
        self.registers: dict[int, int] = {}                       # everything else, read back
        self.raised: dict[int, int] = {}                          # irq -> times taken, for reports
        machine.interrupt_source = self.has_pending

    # ---- lines from devices -------------------------------------------------
    def set_level(self, irq: int, high: bool) -> None:
        """A device raises or lowers its (level-sensitive) interrupt line."""
        if high:
            self.level.add(irq)
        else:
            self.level.discard(irq)

    def pulse(self, irq: int, cpu: int | None = None, source: int = 0) -> None:
        """Make an interrupt pending once (edge-triggered or software-generated)."""
        for index in self._target_cpus(irq, cpu):
            sources = self.pending[index].setdefault(irq, [])
            if irq < 16:
                if source not in sources:
                    sources.append(source)
            else:
                sources[:] = [source]

    def _target_cpus(self, irq: int, cpu: int | None = None) -> list[int]:
        if cpu is not None:
            return [cpu]
        if irq < 32:
            return list(range(self.cpus))
        mask = self.targets.get(irq, 1)
        return [i for i in range(self.cpus) if mask >> i & 1]

    # ---- what a core would take next -----------------------------------------
    def _best(self, cpu: int) -> tuple[int, int] | None:
        if not (self.dist_ctlr & 1) or not (self.cpu_ctlr[cpu] & 1):
            return None
        pend = self.pending[cpu]
        lvl = self.level
        if not pend and not lvl:
            return None
        my_active = self.active[cpu]
        has_any_active = False
        for stack in self.active:
            if stack:
                has_any_active = True
                break
        prio_map = self.priority[cpu]
        if not has_any_active:
            active_pairs = ()
            active_irqs = ()
            running = 0x100
        else:
            active_pairs = {(irq, src) for irq, src in my_active} if my_active else ()
            local_active_irqs = {irq for irq, _ in my_active} if my_active else set()
            active_spis = {i for stack in self.active for i, _ in stack if i >= 32}
            active_irqs = local_active_irqs | active_spis
            running = min((prio_map.get(irq, 0) for irq in local_active_irqs), default=0x100)
        enabled = self.enabled[cpu]
        mask_prio = self.mask[cpu]
        limit_prio = mask_prio if mask_prio < running else running
        best_prio = 0x100
        best_irq = 0
        best_src = 0
        found = False
        if pend:
            for irq, sources in pend.items():
                if irq not in enabled:
                    continue
                for source in sources:
                    if has_any_active and ((irq, source) in active_pairs if irq < 16 else irq in active_irqs):
                        continue
                    priority = prio_map.get(irq, 0)
                    if priority >= limit_prio:
                        continue
                    if not found or priority < best_prio or (priority == best_prio and irq < best_irq):
                        best_prio, best_irq, best_src, found = priority, irq, source, True
                    break
        if lvl:
            targets = self.targets
            cpu_bit = 1 << cpu
            for irq in lvl:
                if irq in pend or irq not in enabled or (has_any_active and irq in active_irqs):
                    continue
                if irq >= 32 and not (targets.get(irq, 1) & cpu_bit):
                    continue
                priority = prio_map.get(irq, 0)
                if priority >= limit_prio:
                    continue
                if not found or priority < best_prio or (priority == best_prio and irq < best_irq):
                    best_prio, best_irq, best_src, found = priority, irq, 0, True
        return (best_irq, best_src) if found else None

    def has_pending(self, cpu: int) -> bool:
        return self._best(cpu) is not None

    # ---- registers -----------------------------------------------------------
    def read(self, offset, size):
        cpu = self.machine.current.index
        if offset >= self.CPU_INTERFACE:
            reg = offset - self.CPU_INTERFACE
            if reg == 0x00:
                return self.cpu_ctlr[cpu] & ((1 << (8 * size)) - 1)
            if reg == 0x04:
                return self.mask[cpu]
            if reg == 0x0C:                                       # acknowledge
                best = self._best(cpu)
                if best is None:
                    return 1023
                irq, source = best
                if irq < 16:
                    sources = self.pending[cpu].get(irq)
                    if sources is not None:
                        if source in sources:
                            sources.remove(source)
                        if not sources:
                            self.pending[cpu].pop(irq, None)
                elif irq < 32:
                    self.pending[cpu].pop(irq, None)
                else:
                    for pending in self.pending:
                        pending.pop(irq, None)
                self.active[cpu].append((irq, source))
                self.raised[irq] = self.raised.get(irq, 0) + 1
                return irq | (source << 10 if irq < 16 else 0)
            if reg == 0x18:                                       # highest pending
                best = self._best(cpu)
                if best is None:
                    return 1023
                irq, source = best
                return irq | (source << 10 if irq < 16 else 0)
            return self.registers.get(offset, 0)
        reg = offset - self.DISTRIBUTOR
        if reg == 0x000:
            return self.dist_ctlr & ((1 << (8 * size)) - 1)
        if reg == 0x004:                                          # type: lines and cores
            return (self.lines // 32 - 1) | (self.cpus - 1) << 5
        if 0x100 <= reg < 0x200:                                  # enable set/clear read back
            return self._bits(self.enabled[cpu], (reg & 0x7F) // 4)
        if 0x200 <= reg < 0x300:
            level_for_cpu = {irq for irq in self.level if cpu in self._target_cpus(irq)}
            return self._bits(set(self.pending[cpu]) | level_for_cpu, (reg & 0x7F) // 4)
        if 0x300 <= reg < 0x400:
            active_spis = {i for stack in self.active for i, _ in stack if i >= 32}
            return self._bits({irq for irq, _ in self.active[cpu]} | active_spis, (reg & 0x7F) // 4)
        if 0x400 <= reg < 0x800:
            first = reg - 0x400
            n = min(size, 0x800 - reg)
            return sum(self.priority[cpu].get(first + i, 0) << 8 * i for i in range(n))
        if 0x800 <= reg < 0xC00:
            first = reg - 0x800
            n = min(size, 0xC00 - reg)
            return sum((self.targets.get(first + i, 1 << cpu if first + i < 32 else 1)) << 8 * i
                       for i in range(n))
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        cpu = self.machine.current.index
        if offset >= self.CPU_INTERFACE:
            reg = offset - self.CPU_INTERFACE
            if reg == 0x00:
                mask = (1 << (8 * size)) - 1
                self.cpu_ctlr[cpu] = (self.cpu_ctlr[cpu] & ~mask) | (value & mask)
            elif reg == 0x04:
                self.mask[cpu] = value & 0xFF
            elif reg == 0x10:                                     # end of interrupt
                irq = value & 0x3FF
                src = (value >> 10) & 0x7
                match_idx = None
                for i in range(len(self.active[cpu]) - 1, -1, -1):
                    a_irq, a_src = self.active[cpu][i]
                    if a_irq == irq and (irq >= 16 or a_src == src):
                        match_idx = i
                        break
                if match_idx is None and irq < 16 and src == 0:
                    for i in range(len(self.active[cpu]) - 1, -1, -1):
                        if self.active[cpu][i][0] == irq:
                            match_idx = i
                            break
                if match_idx is not None:
                    del self.active[cpu][match_idx]
            else:
                self.registers[offset] = value
            return
        reg = offset - self.DISTRIBUTOR
        if reg == 0x000:
            mask = (1 << (8 * size)) - 1
            self.dist_ctlr = (self.dist_ctlr & ~mask) | (value & mask)
        elif 0x100 <= reg < 0x200:
            for irq in self._each(value, (reg & 0x7F) // 4):
                for index in ([cpu] if irq < 32 else range(self.cpus)):
                    (self.enabled[index].add if reg < 0x180 else self.enabled[index].discard)(irq)
        elif 0x200 <= reg < 0x280:
            for irq in self._each(value, (reg & 0x7F) // 4):
                self.pulse(irq, cpu if irq < 32 else None)
        elif 0x280 <= reg < 0x300:
            for irq in self._each(value, (reg & 0x7F) // 4):
                for index in ([cpu] if irq < 32 else range(self.cpus)):
                    self.pending[index].pop(irq, None)
        elif 0x300 <= reg < 0x400:
            pass                                                  # active bits: left to acknowledge/end
        elif 0x400 <= reg < 0x800:
            for i in range(min(size, 0x800 - reg)):
                irq = reg - 0x400 + i
                for index in ([cpu] if irq < 32 else range(self.cpus)):
                    self.priority[index][irq] = value >> 8 * i & 0xFF
        elif 0x800 <= reg < 0xC00:
            for i in range(min(size, 0xC00 - reg)):
                irq = reg - 0x800 + i
                if irq >= 32:
                    self.targets[irq] = value >> 8 * i & 0xFF
        elif reg == 0xF00:                                        # software-generated interrupt
            irq, mode = value & 0xF, value >> 24 & 3
            if mode == 0:
                cpus = [i for i in range(self.cpus) if value >> 16 + i & 1]
            elif mode == 1:
                cpus = [i for i in range(self.cpus) if i != cpu]
            elif mode == 2:
                cpus = [cpu]
            else:
                return
            for index in cpus:
                sources = self.pending[index].setdefault(irq, [])
                if cpu not in sources:
                    sources.append(cpu)
        else:
            self.registers[offset] = value

    @staticmethod
    def _bits(numbers, word: int) -> int:
        return sum(1 << (irq - 32 * word) for irq in numbers if irq // 32 == word)

    @staticmethod
    def _each(value: int, word: int):
        base = 32 * word
        out = []
        v = value & 0xFFFFFFFF
        while v:
            lsb = v & -v
            out.append(base + lsb.bit_length() - 1)
            v ^= lsb
        return out


class ReloadTimers(Device):
    """The sixteen 32-bit reload timers at 0x1e000000 (0x10 bytes each).

    Per channel: control/status at +0, count at +4, reload0 at +8, reload1 at +c.
    Control bits used here: 0 trigger, 1 count enable, 2 underflow flag (write 0
    to clear), 3 interrupt enable, 4 reload. Channel n raises interrupt
    ``first_irq + n``.

    Time is counted in executed instructions: one timer count passes every
    ``instructions_per_count`` instructions. Lower it to make firmware time run
    faster compared with the work the cores do.
    """

    TRG, CNTE, UF, INTE, RELD = 1, 2, 4, 8, 16

    def __init__(self, machine, gic: Gic, base: int = 0x1E000000, channels: int = 16,
                 first_irq: int = 118, instructions_per_count: float = 15.0, name: str = "reload-timers"):
        super().__init__(name, base, 0x10 * channels)
        self.machine, self.gic = machine, gic
        self.first_irq = first_irq
        self.instructions_per_count = instructions_per_count
        self.control = [0] * channels
        self.reload = [0] * channels
        self.reload1 = [0] * channels
        self.count = [0.0] * channels
        self.underflows = [0] * channels
        self._halted = [False] * channels
        self._active: list[int] = []
        self._last = machine.time
        machine.add_ticker(self.tick, self.next_event)

    def _refresh_active(self, channel: int) -> None:
        running = bool(self.control[channel] & self.CNTE) and not self._halted[channel]
        if running:
            if channel not in self._active:
                self._active.append(channel)
        elif channel in self._active:
            self._active.remove(channel)

    def _sync(self, now: int) -> None:
        if now <= self._last:
            return
        elapsed = (now - self._last) / self.instructions_per_count
        self._last = now
        active = self._active
        if not active:
            return
        controls = self.control
        counts = self.count
        halted = self._halted
        reloads = self.reload
        underflows = self.underflows
        cnte = self.CNTE
        uf = self.UF
        reld = self.RELD
        stopped = None
        for channel in active:
            control = controls[channel]
            if not (control & cnte):
                if stopped is None:
                    stopped = []
                stopped.append(channel)
                continue
            if halted[channel]:
                counts[channel] = 0.0
                if stopped is None:
                    stopped = []
                stopped.append(channel)
                continue
            new_c = counts[channel] - elapsed
            if new_c < 0.0:
                overflow = -new_c
                controls[channel] = control | uf
                if control & reld:
                    period = reloads[channel] + 1
                    wraps, new_val = _wrap_countdown(overflow, period)
                    underflows[channel] += wraps
                    counts[channel] = new_val
                else:
                    underflows[channel] += 1
                    counts[channel] = 0.0
                    halted[channel] = True
                    if stopped is None:
                        stopped = []
                    stopped.append(channel)
                self._update_line(channel)
            else:
                counts[channel] = new_c
        if stopped is not None:
            for ch in stopped:
                if ch in active:
                    active.remove(ch)

    def tick(self, machine) -> None:
        self._sync(machine.time)

    def next_event(self) -> float | None:
        """Instructions of time until the next underflow of a running channel (side-effect-free)."""
        active = self._active
        if not active:
            return None
        ipc = self.instructions_per_count
        dt = self.machine.time - self._last
        elapsed = (dt / ipc) if dt > 0 else 0.0
        controls = self.control
        counts = self.count
        halted = self._halted
        cnte = self.CNTE
        min_wait: float | None = None
        for c in active:
            if not (controls[c] & cnte) or halted[c]:
                continue
            rem = counts[c] - elapsed
            w = 0.0 if rem < 0.0 else (1.0 if rem == 0.0 else rem)
            if min_wait is None or w < min_wait:
                min_wait = w
        return min_wait * ipc if min_wait is not None else None

    def _update_line(self, channel: int) -> None:
        control = self.control[channel]
        self.gic.set_level(self.first_irq + channel, bool(control & self.UF and control & self.INTE))

    def _read_word(self, channel: int, word_off: int) -> int:
        if word_off == 0x0:
            return self.control[channel] & 0xFFFFFFFF
        if word_off == 0x4:
            return int(self.count[channel]) & 0xFFFFFFFF
        if word_off == 0x8:
            return self.reload[channel] & 0xFFFFFFFF
        if word_off == 0xC:
            return self.reload1[channel] & 0xFFFFFFFF
        return 0

    def read(self, offset, size):
        self._sync(self.machine.time)
        channel = offset >> 4
        if channel >= len(self.control):
            return 0
        reg = offset & 0xF
        if size == 4 and (reg & 3) == 0:
            if reg == 0x0:
                return self.control[channel] & 0xFFFFFFFF
            if reg == 0x4:
                return int(self.count[channel]) & 0xFFFFFFFF
            if reg == 0x8:
                return self.reload[channel] & 0xFFFFFFFF
            if reg == 0xC:
                return self.reload1[channel] & 0xFFFFFFFF
            return 0
        return _read_lanes(lambda w: self._read_word(channel, w), reg, size, limit=0x10)

    def _write_word(self, channel: int, word_off: int, merged: int, wrote_byte0: bool) -> None:
        if word_off == 0x0:
            if wrote_byte0:
                cur_ctrl = self.control[channel]
                flag = cur_ctrl & self.UF & merged          # writing 1 keeps, 0 clears
                trg = bool(merged & self.TRG)
                self.control[channel] = (merged & ~(self.UF | self.TRG)) | flag
                if trg:
                    self.count[channel] = float(self.reload[channel])
                    self._halted[channel] = False
                elif self.control[channel] & self.RELD:
                    self._halted[channel] = False
            else:
                self.control[channel] = merged & ~self.TRG
            self._refresh_active(channel)
            self._update_line(channel)
        elif word_off == 0x4:
            self.count[channel] = float(merged & 0xFFFFFFFF)
            self._halted[channel] = False
            self._refresh_active(channel)
        elif word_off == 0x8:
            self.reload[channel] = merged & 0xFFFFFFFF
        elif word_off == 0xC:
            self.reload1[channel] = merged & 0xFFFFFFFF

    def write(self, offset, size, value):
        self._sync(self.machine.time)
        channel = offset >> 4
        if channel >= len(self.control):
            return
        reg = offset & 0xF
        if size == 4 and (reg & 3) == 0:
            self._write_word(channel, reg, value & 0xFFFFFFFF, True)
            return
        for word_off, merged, lanes in _iter_merged_words(
            lambda w: self._read_word(channel, w), reg, size, value, limit=0x10
        ):
            self._write_word(channel, word_off, merged, 0 in lanes)


class UsioUarts(Device):
    """Socionext USIO serial ports (0x10 bytes per channel).

    Status (+3) reports "transmitter empty" (bits 0..1) plus "receive data
    ready" (bit 2) while RX bytes are queued; FIFO control (+0xd) reports
    "room for data". Bytes written to +4 are collected per channel; bytes
    queued with ``feed()`` are read back at +4 and raise an optional per-channel
    RX interrupt line whenever SCR (+1) bit 4 (RIE) is set.
    """

    def __init__(self, base: int = 0x1E700000, channels: int = 8, name: str = "usio-uarts"):
        super().__init__(name, base, 0x10 * channels)
        self.output = [bytearray() for _ in range(channels)]
        self.rx = [bytearray() for _ in range(channels)]
        self.registers: dict[int, int] = {}
        self.rx_lines: dict[int, object] = {}
        self.on_line = None                                   # called with each finished line of text
        self._line = [bytearray() for _ in range(channels)]

    def connect_rx(self, channel: int, line) -> None:
        self.rx_lines[channel] = line
        self._update_rx(channel)

    def _update_rx(self, channel: int) -> None:
        line = self.rx_lines.get(channel)
        if line is None:
            return
        scr = self.registers.get(channel * 0x10 + 1, 0)
        line(bool(self.rx[channel] and (scr & 0x10)))

    def feed(self, data: bytes | str, channel: int = 0) -> None:
        """Queue incoming bytes (or ASCII text) on ``channel``."""
        raw = data.encode("ascii") if isinstance(data, str) else bytes(data)
        self.rx[channel].extend(raw)
        self._update_rx(channel)

    def read(self, offset, size):
        channel = offset >> 4
        if channel >= len(self.rx):
            return 0
        reg = offset & 0xF
        if size == 1:
            if reg == 3:
                return 0x07 if self.rx[channel] else 0x03
            if reg == 4:
                buf = self.rx[channel]
                byte = buf.pop(0) if buf else 0
                self._update_rx(channel)
                return byte
            if reg == 5:
                return 0
            if reg == 0xD:
                return self.registers.get(offset, 0) | 0x04
            return self.registers.get(offset, 0) & 0xFF
        value = 0
        popped = False
        for i in range(size):
            r = reg + i
            if r >= 0x10:
                break
            if r == 4:
                byte = self.rx[channel].pop(0) if self.rx[channel] else 0
                popped = True
            elif r == 5:
                byte = 0
            elif r == 3:
                byte = 0x03 | (0x04 if self.rx[channel] else 0x00)
            elif r == 0xD:
                byte = self.registers.get(channel * 0x10 + r, 0) | 0x04  # transmit FIFO asks for data
            else:
                byte = self.registers.get(channel * 0x10 + r, 0)
            value |= (byte & 0xFF) << (8 * i)
        if popped:
            self._update_rx(channel)
        return value & ((1 << (8 * size)) - 1)

    def write(self, offset, size, value):
        channel = offset >> 4
        if channel >= len(self.output):
            return
        reg = offset & 0xF
        if size == 1:
            b = value & 0xFF
            if reg == 4:
                self.output[channel].append(b)
                if b == 0x0A:
                    if self.on_line:
                        self.on_line(clean_text(bytes(self._line[channel])))
                    self._line[channel].clear()
                else:
                    self._line[channel].append(b)
            elif reg != 5:
                self.registers[offset] = b
                if reg == 1:
                    self._update_rx(channel)
            return
        value &= (1 << (8 * size)) - 1
        scr_written = False
        for i in range(size):
            r = reg + i
            if r >= 0x10:
                break
            b = (value >> (8 * i)) & 0xFF
            if r == 4:
                self.output[channel].append(b)
                if b == 0x0A:
                    if self.on_line:
                        self.on_line(clean_text(bytes(self._line[channel])))
                    self._line[channel].clear()
                else:
                    self._line[channel].append(b)
            elif r == 5:
                pass                                          # upper byte of 16-bit TDR (+0x04..+0x05)
            else:
                self.registers[channel * 0x10 + r] = b
                if r == 1:
                    scr_written = True
        if scr_written:
            self._update_rx(channel)

    @property
    def text(self) -> str:
        parts = [f"[port {i}] " + clean_text(bytes(out))
                 for i, out in enumerate(self.output) if out]
        return "\n".join(parts)

    def lines(self, channel: int = 0) -> list[str]:
        """Text sent on one port, without colour codes, one entry per line."""
        return [line for line in clean_text(bytes(self.output[channel])).split("\n") if line.strip()]


class Scs(Device):
    """System control space of a microcontroller core: SysTick and the NVIC.

    Covers the SysTick timer, interrupt enable/pending bits, priorities, and
    the PendSV and SysTick pending bits. Exception numbers follow the
    architecture: 14 PendSV, 15 SysTick, 16 + n for interrupt n. One handler
    runs at a time; nesting is not modelled.

    As with ``ReloadTimers``, time is counted in executed instructions.
    """

    def __init__(self, machine, instructions_per_count: float = 1.0, name: str = "system-control"):
        super().__init__(name, 0xE000E000, 0x1000)
        self.machine = machine
        self.instructions_per_count = instructions_per_count
        self.csr = self.rvr = 0
        self.cvr = 0.0
        self._reload_wait = 1.0
        self._oneshot_halted = False
        self.enabled: set[int] = set()
        self.pending: set[int] = set()
        self.level: set[int] = set()
        self.pendsv = self.pendst = False
        self.registers: dict[int, int] = {}
        self.raised: dict[int, int] = {}
        self.ticks = 0
        self._last = machine.time
        machine.interrupt_source = self.next_exception
        machine.interrupt_taken = self.taken
        machine.add_ticker(self.tick, self.next_event)

    # ---- lines from devices -------------------------------------------------
    def set_level(self, irq: int, high: bool) -> None:
        (self.level.add if high else self.level.discard)(irq)

    def pulse(self, irq: int) -> None:
        self.pending.add(irq)

    # ---- time ---------------------------------------------------------------
    def _sync(self, now: int) -> None:
        if now <= self._last:
            return
        elapsed = (now - self._last) / self.instructions_per_count
        self._last = now
        if not (self.csr & 1):
            return
        if self._reload_wait > 0.0:
            if self.rvr == 0:
                self.cvr = 0.0
                return
            if elapsed < self._reload_wait:
                self._reload_wait -= elapsed
                return
            elapsed -= self._reload_wait
            self._reload_wait = 0.0
            self.cvr = float(self.rvr)
        if self._oneshot_halted:
            self.cvr = 0.0
            return
        self.cvr -= elapsed
        if self.cvr < 0:
            if self.rvr == 0:
                self.cvr = 0.0
                self._oneshot_halted = True
                self.csr |= 1 << 16
                self.ticks += 1
                if self.csr & 2:
                    self.pendst = True
                return
            overflow = -self.cvr
            period = self.rvr + 1
            wraps, new_val = _wrap_countdown(overflow, period)
            self.cvr = new_val
            self.csr |= 1 << 16
            self.ticks += wraps
            if self.csr & 2:
                self.pendst = True

    def tick(self, machine) -> None:
        self._sync(machine.time)

    def next_event(self) -> float | None:
        """Instructions of time until the next SysTick underflow (side-effect-free)."""
        if not (self.csr & 1):
            return None
        elapsed = max(0, self.machine.time - self._last) / self.instructions_per_count
        if self._reload_wait > 0.0:
            if self.rvr == 0:
                return None
            if elapsed < self._reload_wait:
                return ((self._reload_wait - elapsed) + self.rvr) * self.instructions_per_count
            elapsed -= self._reload_wait
            rem = float(self.rvr) - elapsed
        else:
            if self._oneshot_halted:
                return None
            rem = self.cvr - elapsed
        if rem < 0.0:
            return 0.0
        if rem == 0.0:
            return 1.0 * self.instructions_per_count
        return rem * self.instructions_per_count

    # ---- what the core would take next ---------------------------------------
    def _priority(self, number: int) -> int:
        if number == 15:
            return self.registers.get(0xD20, 0) >> 30 & 3
        if number == 14:
            return self.registers.get(0xD20, 0) >> 22 & 3
        irq = number - 16
        return self.registers.get(0x400 + (irq & ~3), 0) >> (8 * (irq & 3) + 6) & 3

    def next_exception(self, core: int = 0) -> int:
        if not self.pendst and not self.pendsv and not self.pending and not self.level:
            return 0
        candidates = [16 + irq for irq in (self.pending | self.level) & self.enabled] if (self.pending or self.level) else []
        if self.pendst:
            candidates.append(15)
        if self.pendsv:
            candidates.append(14)
        if not candidates:
            return 0
        if len(candidates) == 1:
            return candidates[0]
        return min(candidates, key=lambda n: (self._priority(n), n))

    def taken(self, core: int, number: int) -> None:
        self.raised[number] = self.raised.get(number, 0) + 1
        if number == 15:
            self.pendst = False
        elif number == 14:
            self.pendsv = False
        else:
            self.pending.discard(number - 16)

    # ---- registers -----------------------------------------------------------
    def read(self, offset, size):
        self._sync(self.machine.time)
        if offset == 0x10:
            value, self.csr = self.csr, self.csr & ~(1 << 16)      # count flag clears on read
            return value
        if offset == 0x14:
            return self.rvr
        if offset == 0x18:
            return int(self.cvr) & 0xFFFFFF
        if offset in (0x100, 0x180):
            return sum(1 << irq for irq in self.enabled)
        if offset in (0x200, 0x280):
            return sum(1 << irq for irq in self.pending | self.level)
        if offset == 0xD00:
            return 0x410CC200                                      # Cortex-M0
        if offset == 0xD04:
            return (self.pendsv << 28 | self.pendst << 26
                    | (self.machine.current.reg("ipsr") & 0x3F if self.machine.current.micro else 0))
        for bank_start, bank_end in ((0x400, 0x420), (0xD1C, 0xD24)):
            if offset < bank_end and offset + size > bank_start:
                lo = max(offset, bank_start)
                hi = min(offset + size, bank_end)
                sub = _read_lanes(lambda w: self.registers.get(w, 0), lo, hi - lo, limit=bank_end)
                return sub << (8 * (lo - offset))
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        self._sync(self.machine.time)
        if offset == 0x10:
            self.csr = (self.csr & 1 << 16) | (value & 7)
        elif offset == 0x14:
            self.rvr = value & 0xFFFFFF
            if self.rvr > 0 and self._oneshot_halted:
                self._reload_wait = 1.0
                self._oneshot_halted = False
        elif offset == 0x18:
            self.cvr = 0.0
            self._reload_wait = 1.0
            self._oneshot_halted = False
            self.csr &= ~(1 << 16)
        elif offset in (0x100, 0x180, 0x200, 0x280):
            bits = []
            v = value & 0xFFFFFFFF
            while v:
                lsb = v & -v
                bits.append(lsb.bit_length() - 1)
                v ^= lsb
            if offset == 0x100:
                self.enabled.update(bits)
            elif offset == 0x180:
                self.enabled.difference_update(bits)
            elif offset == 0x200:
                self.pending.update(bits)
            else:
                self.pending.difference_update(bits)
        elif offset == 0xD04:
            if value >> 28 & 1:
                self.pendsv = True
            if value >> 27 & 1:
                self.pendsv = False
            if value >> 26 & 1:
                self.pendst = True
            if value >> 25 & 1:
                self.pendst = False
        else:
            for bank_start, bank_end in ((0x400, 0x420), (0xD1C, 0xD24)):
                if offset < bank_end and offset + size > bank_start:
                    lo = max(offset, bank_start)
                    hi = min(offset + size, bank_end)
                    shifted_val = value >> (8 * (lo - offset))
                    for word_off, merged, _lanes in _iter_merged_words(
                        lambda w: self.registers.get(w, 0), lo, hi - lo, shifted_val, limit=bank_end
                    ):
                        self.registers[word_off] = merged
                    return
            self.registers[offset] = value


class Alias(Device):
    """The same device seen at another address, for example by another machine."""

    def __init__(self, device: Device, base: int, name: str | None = None):
        super().__init__(name or device.name, base, device.size)
        self.device = device

    def read(self, offset, size):
        return self.device.read(offset, size)

    def write(self, offset, size, value):
        self.device.write(offset, size, value)


class Ipcu(Device):
    """Inter-processor mailbox unit: eight mailboxes between sixteen interfaces.

    A sender claims a mailbox (writes its interface bit to "source"), names
    the destination interfaces, fills nine data words and writes 1 to "send".
    Each destination interface then gets its interrupt. The receiver reads the
    data and clears its destination bit. In modes 0 and 1 it then sets its
    acknowledge bit itself; in the other modes the unit does that for it. The
    source interface then gets an interrupt, and the sender clears the
    acknowledge bits and frees the mailbox by writing 0 to "source".

    Registers per mailbox, from 0x100 in steps of 0x80: +0x00 source, +0x04
    mode, +0x08 send, +0x10/+0x14/+0x18 destination set/clear/status,
    +0x20/+0x24/+0x28 mask set/clear/status, +0x30/+0x34/+0x38 acknowledge
    set/clear/status, +0x40.. nine data words. Per interface at 0x80 in steps
    of 4: the offset of the mailbox that wants this interface's attention in
    the low 12 bits (0 when none), with bit 12 set when it is a request.

    This is what the two programs' own handlers read and write; it is not from
    a data sheet. One object serves every processor: add it to one machine and
    an ``Alias`` of it to the others. ``connect(interface, line)`` wires an
    interface to ``line(high)``, for example an interrupt controller's
    ``set_level``.
    """

    MAILBOXES, INTERFACES = 8, 16
    FIRST, STEP, REQUEST = 0x100, 0x80, 1 << 12

    def __init__(self, base: int, name: str = "mailbox"):
        super().__init__(name, base, 0x1000)
        n = self.MAILBOXES
        self.source, self.mode, self.send = [0] * n, [0] * n, [0] * n
        self.dest, self.mask, self.ack = [0] * n, [0] * n, [0] * n
        self.data = [[0] * 9 for _ in range(n)]
        self.registers: dict[int, int] = {}
        self.lines: dict[int, object] = {}
        self.sent: list[tuple[int, int, int, tuple]] = []     # (mailbox, source, destination, data)
        self.on_send = None

    def connect(self, interface: int, line) -> None:
        self.lines[interface] = line

    def attention(self, interface: int) -> int:
        """What the per-interface register reads: mailbox offset and request flag."""
        bit = 1 << interface
        for m in range(self.MAILBOXES):
            if self.mask[m] & bit:
                continue
            if self.send[m] & 1 and self.dest[m] & bit:
                return (self.FIRST + self.STEP * m) | self.REQUEST
        for m in range(self.MAILBOXES):
            if self.mask[m] & bit:
                continue
            if self.ack[m] and self.source[m] & bit:
                return self.FIRST + self.STEP * m
        return 0

    def _update(self) -> None:
        for interface, line in self.lines.items():
            line(bool(self.attention(interface)))

    def read(self, offset, size):
        end = self.FIRST + self.STEP * self.MAILBOXES
        if self.FIRST <= offset < end:
            rel = offset - self.FIRST
            m = rel >> 7
            reg = rel & 0x7F
            if reg >= 0x40:
                return self.data[m][(reg - 0x40) >> 2] if reg < 0x64 else 0
            if reg == 0x00:
                return self.source[m]
            if reg == 0x04:
                return self.mode[m]
            if reg == 0x08:
                return self.send[m]
            if reg in (0x10, 0x14, 0x18):
                return self.dest[m]
            if reg in (0x20, 0x24, 0x28):
                return self.mask[m]
            if reg in (0x30, 0x34, 0x38):
                return self.ack[m]
            return 0
        if 0x80 <= offset < 0x80 + 4 * self.INTERFACES:
            return self.attention((offset - 0x80) >> 2)
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        if not self.FIRST <= offset < self.FIRST + self.STEP * self.MAILBOXES:
            self.registers[offset] = value
            return
        rel = offset - self.FIRST
        m = rel >> 7
        reg = rel & 0x7F
        if 0x40 <= reg < 0x64:
            self.data[m][(reg - 0x40) >> 2] = value
            return
        if reg == 0x04:
            self.mode[m] = value
            return
        if reg == 0x00:
            if value == 0:                                        # free the mailbox
                self.source[m] = self.dest[m] = self.mask[m] = self.send[m] = self.ack[m] = 0
            elif self.source[m] == 0:                             # claim it; first come, first served
                self.source[m] = value
        elif reg == 0x08:
            self.send[m] = value & 3
            if value & 1:
                entry = (m, self.source[m], self.dest[m], tuple(self.data[m]))
                self.sent.append(entry)
                self._update()
                if self.on_send:
                    self.on_send(*entry)
                return
        elif reg == 0x10:
            self.dest[m] |= value
        elif reg == 0x14:
            cleared = self.dest[m] & value
            was_sending = bool(self.send[m] & 1)
            self.dest[m] &= ~value
            if cleared and was_sending and self.mode[m] & 7 > 1:
                self.ack[m] |= cleared                            # the unit acknowledges by itself
            if not self.dest[m]:
                self.send[m] &= ~1
        elif reg == 0x20:
            self.mask[m] |= value
        elif reg == 0x24:
            self.mask[m] &= ~value
        elif reg == 0x30:
            self.ack[m] |= value
        elif reg == 0x34:
            self.ack[m] &= ~value
        self._update()


class PmcAdc(Device):
    """Eight-channel 10-bit PMC ADC at 0x1dff5000 (0x4dff5000 on the controller).

    Writing bit 8 (0x100) to control (+0x00) starts a conversion; this model
    completes it at once, sets bit 1 of the interrupt status (+0x0c) and raises
    any connected interrupt lines. Clearing bits 1..3 of +0x0c lowers the lines.
    Channel readings live at +0x10..+0x2c.
    """

    def __init__(self, base: int = 0x1DFF5000, channels: tuple[int, ...] = (512,) * 8,
                 name: str = "pmc-adc"):
        super().__init__(name, base, 0x100)
        self.channels = list(channels)
        self.registers: dict[int, int] = {}
        self.lines: list = []
        self.conversions = 0

    def connect(self, line) -> None:
        self.lines.append(line)

    def _notify(self) -> None:
        high = bool(self.registers.get(0x0C, 0) & 0x0E)
        for line in self.lines:
            line(high)

    def read(self, offset, size):
        if 0x10 <= offset < 0x30:
            ch = (offset - 0x10) // 4
            if ch < len(self.channels):
                return self.channels[ch] & 0x3FF
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        self.registers[offset] = value
        if offset == 0x00 and value & 0x100:
            self.conversions += 1
            self.registers[0x0C] = self.registers.get(0x0C, 0) | 0x02
            self._notify()
        elif offset == 0x0C:
            self._notify()


class SniSpi(Device):
    """Socionext SC2000A SPI controllers at 0x1e800000 (3 channels, 0x100 bytes each).

    TX writes to +0x00 complete immediately and push a response byte (0 by
    default, or from an optional per-channel ``handler(channel, value)``) into
    that channel's RX FIFO. Status (+0x14) reports bit 2 (TX empty) = 1, bit 4
    (TX full) = 0, and bit 5 (RX empty) = 0 while RX data is queued.
    """

    def __init__(self, base: int = 0x1E800000, channels: int = 3, name: str = "sni-spi"):
        super().__init__(name, base, 0x100 * channels)
        self.channels = channels
        self.rx: list[list[int]] = [[] for _ in range(channels)]
        self.registers: dict[int, int] = {}
        self.handler = None                                   # optional (channel, value) -> response
        self.transfers = [0] * channels

    def read(self, offset, size):
        channel = offset >> 8
        if channel >= self.channels:
            return 0
        reg = offset & 0xFF
        mask = 0xFFFFFFFF if size == 4 else ((1 << (8 * size)) - 1)
        if reg == 0x04:
            val = self.rx[channel].pop(0) if self.rx[channel] else 0
            return val & mask
        if reg == 0x14:
            status = 0x04                                     # TX FIFO empty, not full
            if not self.rx[channel]:
                status |= 0x20                                # RX FIFO empty
            return status & mask
        return self.registers.get(offset, 0) & mask

    def write(self, offset, size, value):
        channel = offset >> 8
        if channel >= self.channels:
            return
        reg = offset & 0xFF
        value &= 0xFFFFFFFF if size == 4 else ((1 << (8 * size)) - 1)
        if reg == 0x00:
            self.transfers[channel] += 1
            reply = self.handler(channel, value) if self.handler else 0
            if len(self.rx[channel]) >= 64:
                self.rx[channel].pop(0)
            self.rx[channel].append(reply & 0xFFFFFFFF)
            return
        if reg == 0x3C and not (value & 1):
            self.rx[channel].clear()
        self.registers[offset] = value


class Imx455Sensor:
    """Sony IMX455 full-frame CMOS image sensor SPI register file.

    Leica M11 communicates with the IMX455 over 32-bit SPI words packed
    little-endian as ``[cmd, addr_hi, addr_lo, data]``:
      - ``cmd == 0x81``: write ``data`` to 16-bit register ``(addr_hi << 8) | addr_lo``
      - ``cmd == 0x82``: read 16-bit register, returning ``val << 24`` in byte 3
    """

    def __init__(self, channel: int | None = None):
        self.channel = channel
        self.regs: dict[int, int] = {}
        self.writes = 0
        self.reads = 0

    def __call__(self, channel: int, value: int) -> int:
        if self.channel is not None and channel != self.channel:
            return 0
        cmd = value & 0xFF
        reg = ((value >> 8) & 0xFF) << 8 | ((value >> 16) & 0xFF)
        if cmd == 0x81:
            self.regs[reg] = (value >> 24) & 0xFF
            self.writes += 1
            return 0
        if cmd == 0x82:
            self.reads += 1
            return (self.regs.get(reg, 0) & 0xFF) << 24
        return 0


class Tca9555:
    """TI TCA9555 16-bit I2C GPIO expander (e.g. camera keys/control at 0x26).

    Implements the eight standard command registers (0..7) with paired-byte
    auto-toggle (0<->1, 2<->3, 4<->5, 6<->7). Input pins default high (0xFFFF,
    released for active-low keys) and can be toggled with ``set_pin(pin, level)``.
    """

    def __init__(self, initial_inputs: int = 0xFFFF):
        self.inputs = initial_inputs & 0xFFFF
        self.regs = [0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF]
        self.ext_regs: dict[int, int] = {}
        self.command = 0
        self._expect_cmd = True

    def set_pin(self, pin: int, high: bool) -> None:
        if not 0 <= pin < 16:
            raise ValueError(f"TCA9555 pin out of range: {pin}")
        if high:
            self.inputs |= 1 << pin
        else:
            self.inputs &= ~(1 << pin)

    def get_output_pin(self, pin: int) -> bool:
        if not 0 <= pin < 16:
            raise ValueError(f"TCA9555 pin out of range: {pin}")
        port, bit = divmod(pin, 8)
        return bool(self.regs[2 + port] >> bit & 1)

    def start(self, read: bool) -> None:
        if not read:
            self._expect_cmd = True

    def write_byte(self, value: int) -> None:
        if self._expect_cmd:
            self.command = value & 0xFF
            self._expect_cmd = False
            return
        reg = self.command
        if reg < 8:
            if reg >= 2:
                self.regs[reg] = value & 0xFF
        else:
            self.ext_regs[reg] = value & 0xFF
        self.command ^= 1

    def read_byte(self) -> int:
        reg = self.command
        if reg in (0, 1):
            in_byte = (self.inputs >> (8 * reg)) & 0xFF
            cfg = self.regs[6 + reg]
            out_byte = self.regs[2 + reg]
            pol = self.regs[4 + reg]
            val = ((in_byte & cfg) | (out_byte & ~cfg)) ^ pol
        elif reg < 8:
            val = self.regs[reg]
        else:
            val = self.ext_regs.get(reg, 0)
        self.command ^= 1
        return val & 0xFF

    def stop(self) -> None:
        self._expect_cmd = True


class TouchComm:
    """Synaptics TouchComm v1 touchscreen controller (BOE TD4320 at I2C2 0x25, GIC IRQ 95).

    Emits a power-on ``REPORT_IDENTIFY`` (0x10) packet carrying part number
    ``TD4320`` so the firmware identifies the BOE LCD module, and replies to
    subsequent TouchComm commands (``IDENTIFY``, ``RESET``, ``GET_APP_INFO``,
    etc.) by queueing a 4-byte header + continued-read payload and pulsing ATTN.
    """

    IRQ = 95

    def __init__(self, gic: Gic | None = None, part_number: bytes = b"TD4320",
                 irq: int = IRQ):
        self.gic = gic
        self.irq = irq
        self.part_number = part_number
        self._tx: bytearray = bytearray()
        self._rx_queue: list[bytes] = []
        self._rx_buf: bytes = b""
        self._rx_pos = 0
        self.commands: list[bytes] = []
        # Queue unsolicited power-on REPORT_IDENTIFY (0x10) so ATTN fires once enabled
        self._queue_packet(0x10, self._identify_payload())

    def _identify_payload(self) -> bytes:
        # version(1)=1, mode(1)=1 (app), part_number(16), build_id(4)=1, max_write(2)=256, max_read(2)=256
        return struct.pack("<BB16sIHH", 1, 1, self.part_number[:16], 1, 256, 256)

    def _update_irq(self) -> None:
        if self.gic is not None:
            self.gic.set_level(self.irq, bool(self._rx_queue))

    def _queue_packet(self, status: int, payload: bytes) -> None:
        self._rx_queue.append(struct.pack("<BBH", 0xA5, status, len(payload)))
        if payload:
            self._rx_queue.append(b"\xA5\x03" + payload + b"\x5A")
        self._update_irq()

    def inject_touch(self, x: int, y: int, pressed: bool = True) -> None:
        """Queue a Synaptics TouchComm ``REPORT_TOUCH`` (0x11) single-finger event.

        Matches ``drv_disp_tp_tcomm_TOUCH_report`` (``0x41088aa0``):
          byte 0: report header (0x00)
          byte 1: finger status (0x00 = touch down, 0x01 = release)
          byte 2: x[7:0]
          byte 3: (y[3:0] << 4) | x[11:8]
          byte 4: y[11:4]
        """
        x = max(0, min(0xFFF, int(x)))
        y = max(0, min(0xFFF, int(y)))
        payload = bytes((
            0x00,
            0x00 if pressed else 0x01,
            x & 0xFF,
            ((y & 0x0F) << 4) | ((x >> 8) & 0x0F),
            (y >> 4) & 0xFF,
        ))
        self._queue_packet(0x11, payload)

    def start(self, read: bool) -> None:
        if read:
            self._rx_buf = self._rx_queue.pop(0) if self._rx_queue else b"\xA5\x00\x00\x00"
            self._rx_pos = 0
            self._update_irq()
        else:
            self._tx.clear()

    def write_byte(self, value: int) -> None:
        self._tx.append(value & 0xFF)

    def read_byte(self) -> int:
        if self._rx_pos < len(self._rx_buf):
            b = self._rx_buf[self._rx_pos]
            self._rx_pos += 1
            return b
        return 0

    def stop(self) -> None:
        if not self._tx:
            return
        cmd_bytes = bytes(self._tx)
        self._tx.clear()
        self.commands.append(cmd_bytes)
        cmd = cmd_bytes[0]
        if cmd == 0x02:          # CMD_IDENTIFY
            self._queue_packet(0x01, self._identify_payload())
        elif cmd == 0x04:        # CMD_RESET -> unsolicited REPORT_IDENTIFY
            self._queue_packet(0x10, self._identify_payload())
        elif cmd == 0x20:        # CMD_GET_APP_INFO (48 bytes, version 1)
            payload = struct.pack(
                "<8H16s8H",
                1,          # AppInfoPacketVersion
                0,          # Status
                0,          # StaticConfigurationLength
                0,          # DynamicConfigurationLength
                0,          # AppConfigStartingWriteBlock
                0,          # AppConfigLength
                128,        # TouchReportConfigMaxLength
                128,        # TouchReportPayloadMaxLength
                b"\x00" * 16,  # CustomConfigID
                1280,       # MaxReportedXCoordinates
                960,        # MaxReportedYCoordinates
                10,         # MaxNumberObjects
                0,          # MaxNumberButtons
                18,         # NumberSensorRows
                32,         # NumberSensorColumns
                0,          # HasProfiles
                0,          # NumberForceElectrodes
            )
            self._queue_packet(0x01, payload)
        else:
            self._queue_packet(0x01, b"")


class SniI2c(Device):
    """Socionext SC2000A F_I2C controllers at 0x1e003000 (3 channels, 0x400 stride).

    Models master-mode START, repeated START, 7-bit addressing, multi-byte TX
    and RX, ACK/NACK, STOP, and per-channel GIC interrupts (133, 134, 135).
    Slaves attach with ``attach(channel, addr7, slave)``; unattached addresses
    ACK and return 0x00 by default (set ``default_ack=False`` to NACK them).
    """

    ST_START = 0x01
    ST_RESTART = 0x02
    ST_TX_ADDR_ACK = 0x04
    ST_TX_ADDR_NACK = 0x05
    ST_TX_DATA_ACK = 0x06
    ST_RX_ACK = 0x0A
    ST_RX_NACK = 0x0B

    def __init__(self, gic: Gic, base: int = 0x1E003000, channels: int = 3,
                 first_irq: int = 133, default_ack: bool = True, name: str = "sni-i2c"):
        super().__init__(name, base, 0x400 * channels)
        self.gic = gic
        self.channels = channels
        self.first_irq = first_irq
        self.default_ack = default_ack
        self.slaves: dict[tuple[int, int], object] = {}
        self.transactions: list[tuple[int, int, str, bytes]] = []
        self._ch = [{
            "sdat": 0, "st": 0, "cst": 0, "ctl1": 0, "regs": {},
            "phase": "idle", "pending_start": False, "pending_stop": False,
            "addr": 0, "rw": 0, "slave": None, "buf": bytearray(),
        } for _ in range(channels)]

    def attach(self, channel: int, addr7: int, slave) -> None:
        self.slaves[(channel, addr7 & 0x7F)] = slave

    def _update_irq(self, channel: int) -> None:
        ch = self._ch[channel]
        high = bool(ch["st"] != 0 and (ch["ctl1"] & 0x04))
        self.gic.set_level(self.first_irq + channel, high)

    def _finish_segment(self, channel: int) -> None:
        ch = self._ch[channel]
        if ch["phase"] in ("tx", "rx"):
            self.transactions.append((channel, ch["addr"], ch["phase"], bytes(ch["buf"])))
            _trim_log(self.transactions)
            ch["buf"].clear()

    def _advance(self, channel: int) -> None:
        ch = self._ch[channel]
        if ch["pending_stop"]:
            self._finish_segment(channel)
            if ch["slave"] is not None:
                ch["slave"].stop()
            ch["pending_stop"] = False
            ch["pending_start"] = False
            ch["ctl1"] &= ~0x02
            ch["phase"] = "idle"
            ch["slave"] = None
            ch["st"] = 0
            return
        if ch["pending_start"]:
            self._finish_segment(channel)
            ch["pending_start"] = False
            ch["ctl1"] &= ~0x01
            ch["phase"] = "addr"
            ch["st"] = self.ST_RESTART
            return
        phase = ch["phase"]
        if phase == "addr":
            addr7 = (ch["sdat"] >> 1) & 0x7F
            rw = ch["sdat"] & 1
            slave = self.slaves.get((channel, addr7))
            if slave is None and not self.default_ack:
                ch["st"] = self.ST_TX_ADDR_NACK
                return
            ch["addr"], ch["rw"], ch["slave"] = addr7, rw, slave
            ch["buf"].clear()
            if slave is not None:
                slave.start(bool(rw))
            if rw == 0:
                ch["phase"] = "tx"
                ch["st"] = self.ST_TX_ADDR_ACK
            else:
                ch["phase"] = "rx"
                ch["st"] = self.ST_RX_ACK
        elif phase == "tx":
            byte = ch["sdat"] & 0xFF
            ch["buf"].append(byte)
            if ch["slave"] is not None:
                ch["slave"].write_byte(byte)
            ch["st"] = self.ST_TX_DATA_ACK
        elif phase == "rx":
            byte = ch["slave"].read_byte() if ch["slave"] is not None else 0
            ch["sdat"] = byte & 0xFF
            ch["buf"].append(ch["sdat"])
            ch["st"] = self.ST_RX_NACK if (ch["ctl1"] & 0x10) else self.ST_RX_ACK
        else:
            ch["st"] = 0

    def read(self, offset, size):
        channel = offset >> 10
        if channel >= self.channels:
            return 0
        reg = offset & 0x3FF
        ch = self._ch[channel]
        if reg == 0x00:
            return ch["sdat"]
        if reg == 0x04:
            return ch["st"]
        if reg == 0x08:
            bb = 1 if ch["phase"] != "idle" else 0
            return (ch["cst"] & ~1) | bb
        if reg == 0x0C:
            return ch["ctl1"] & ~0x80
        return ch["regs"].get(reg, 0)

    def write(self, offset, size, value):
        channel = offset >> 10
        if channel >= self.channels:
            return
        reg = offset & 0x3FF
        ch = self._ch[channel]
        if reg == 0x00:
            ch["sdat"] = value & 0xFF
        elif reg == 0x08:
            ch["cst"] = value & 0xFF
        elif reg == 0x0C:
            start_req = bool(value & 0x01)
            stop_req = bool(value & 0x02)
            clrst = bool(value & 0x80)
            ch["ctl1"] = value & ~0x80
            if start_req:
                if ch["phase"] == "idle":
                    ch["pending_start"] = False
                    ch["pending_stop"] = False
                    ch["ctl1"] &= ~0x01
                    ch["phase"] = "addr"
                    ch["st"] = self.ST_START
                else:
                    ch["pending_start"] = True
            if stop_req:
                if ch["phase"] == "idle":
                    ch["pending_start"] = False
                    ch["pending_stop"] = False
                    ch["ctl1"] &= ~0x02
                    ch["st"] = 0
                else:
                    ch["pending_stop"] = True
            if clrst and ch["phase"] != "idle":
                self._advance(channel)
            self._update_irq(channel)
        else:
            ch["regs"][reg] = value


class Xch(Device):
    """Socionext SC2000A XCH 2D DMA fill/copy engine at 0x288c0000 (2 channels).

    Each channel occupies 0x44 bytes starting at +0x0c (ch 0) and +0x50 (ch 1).
    The trigger register (+0x00 of channel) reads 2 when idle; writing 1 runs
    the configured 2D fill (mode 7) or 2D copy directly in guest RAM, sets the
    channel bit in XCHINTF (+0x08, bit 0 / bit 4), and raises GIC IRQ 250 when
    enabled in XCHINTE (+0x04).
    """

    CH_BASES = (0x0C, 0x50)
    CH_SIZE = 0x44
    MODE_FILL = 7

    def __init__(self, machine, gic: Gic, base: int = 0x288C0000, irq: int = 250,
                 name: str = "xch"):
        super().__init__(name, base, 0x100)
        self.access_errors = 0        # fills and copies that touched unmapped memory
        self.machine = machine
        self.gic = gic
        self.irq = irq
        self.inte = 0
        self.intf = 0
        self.registers: dict[int, int] = {}
        self.ops: list[dict] = []

    def _update_irq(self) -> None:
        self.gic.set_level(self.irq, bool(self.inte & self.intf & 0x11))

    def _execute(self, ch: int) -> None:
        cbase = self.CH_BASES[ch]
        mode = self.registers.get(cbase + 0x0C, 0) & 7
        fill_val = self.registers.get(cbase + 0x10, 0) & 0xFF
        src_stride = self.registers.get(cbase + 0x20, 0) & 0xFFFF
        dst_stride = self.registers.get(cbase + 0x24, 0) & 0xFFFF
        height = self.registers.get(cbase + 0x28, 0) & 0x3FFF
        width = self.registers.get(cbase + 0x2C, 0) & 0x7FFF
        src_addr = self.registers.get(cbase + 0x30, 0)
        dst_addr = self.registers.get(cbase + 0x34, 0)
        self.ops.append({
            "ch": ch, "mode": mode, "dst": dst_addr, "src": src_addr,
            "width": width, "height": height,
            "dst_stride": dst_stride, "src_stride": src_stride, "fill": fill_val,
        })
        _trim_log(self.ops)
        if width == 0 or height == 0 or dst_addr == 0:
            return
        if dst_stride == 0:
            dst_stride = width
        if mode == self.MODE_FILL:
            row = bytes([fill_val]) * width
            errors = self.access_errors
            for y in range(height):
                self._try_write(dst_addr + y * dst_stride, row, invalidate=False)
            if self.access_errors - errors < height:          # one flush for the whole rectangle
                self.machine.invalidate_code(dst_addr, (height - 1) * dst_stride + width)
        elif src_addr:
            if src_stride == 0:
                src_stride = width
            src_end = src_addr + (height - 1) * src_stride + width
            dst_end = dst_addr + (height - 1) * dst_stride + width
            if src_addr < dst_end and dst_addr < src_end:
                rows = [self._try_read(src_addr + y * src_stride, width) for y in range(height)]
                for y, data in enumerate(rows):
                    if data is not None:
                        self._try_write(dst_addr + y * dst_stride, data)
            else:
                for y in range(height):
                    data = self._try_read(src_addr + y * src_stride, width)
                    if data is not None:
                        self._try_write(dst_addr + y * dst_stride, data)

    def _try_read(self, address: int, size: int) -> bytes | None:
        try:
            return self.machine.read(address, size)
        except (ValueError, UcError):
            self.access_errors += 1
            return None

    def _try_write(self, address: int, data: bytes, invalidate: bool = True) -> None:
        try:
            self.machine.write(address, data, invalidate=invalidate)
        except (ValueError, UcError):
            self.access_errors += 1

    def read(self, offset, size):
        if offset == 0x04:
            return self.inte
        if offset == 0x08:
            return self.intf
        if offset in self.CH_BASES:
            return 2                                          # idle / ready
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        if offset == 0x04:
            self.inte = value & 0x11
            self._update_irq()
            return
        if offset == 0x08:
            self.intf &= ~(value & 0x11)                      # write-1-to-clear
            self._update_irq()
            return
        for ch, cbase in enumerate(self.CH_BASES):
            if offset == cbase:
                if (value & 3) == 1:
                    self._execute(ch)
                    self.intf |= 1 if ch == 0 else 0x10
                    self._update_irq()
                return
        self.registers[offset] = value


def encode_png(width: int, height: int, rgba: bytes, compress_level: int = 6) -> bytes:
    """Encode a raw RGBA8888 buffer (``width * height * 4`` bytes) as PNG."""
    if isinstance(compress_level, bool) or not isinstance(compress_level, int) or not (0 <= compress_level <= 9):
        raise ValueError(f"compress_level must be an int in 0..9, got {compress_level!r}")
    if len(rgba) != width * height * 4:
        raise ValueError(f"expected {width * height * 4} RGBA bytes, got {len(rgba)}")

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(payload, zlib.crc32(tag)) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    stride = width * 4
    mv = memoryview(rgba)
    raw = b"".join(b"\x00" + mv[y * stride : (y + 1) * stride].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, level=compress_level))
            + chunk(b"IEND", b""))


class Disp(Device):
    """Socionext SC2000A DISP display controller register store & framebuffer helper.

    Stores writes across the DISP block at 0x28900000 (0x10000 bytes) and offers
    ``capture_rgba(address, width, height, stride, fmt)`` / ``save_png(...)`` to
    read live RGBA8888, BGRA8888, or RGB565 framebuffers directly from guest RAM.
    """

    LTRG_OFFSETS = (0x0100, 0x4100)
    TRG_OFFSETS = (0x1200, 0x5200)
    GRTRG_OFFSETS = (0x2100, 0x3100, 0x6100, 0x7100)
    _TRIGGER_OFFSETS = frozenset(LTRG_OFFSETS + TRG_OFFSETS + GRTRG_OFFSETS)

    def __init__(self, machine, base: int = 0x28900000, size: int = 0x10000,
                 name: str = "disp"):
        super().__init__(name, base, size)
        self.machine = machine
        # Block 0/1 SR reset registers (+0x1000/+0x5000) default to 1 (in reset);
        # Main (LTRG), output (TRG), and OSD (GRTRG) trigger registers default to 2 (stopped/idle) at POR.
        self.registers: dict[int, int] = {
            0x0100: 2, 0x4100: 2,
            0x1000: 1, 0x5000: 1,
            0x1200: 2, 0x5200: 2,
            0x2100: 2, 0x3100: 2, 0x6100: 2, 0x7100: 2,
        }
        self.writes = 0
        self.lut = None

    def _read_word(self, aligned: int) -> int:
        # Synopsys DesignWare MIPI DSI host sits at DISP + 0xC000 (0x2890C000):
        # +0xC074 CMD_PKT_STATUS: GEN_CMD_EMPTY (bit 0) + FIFO empty flags = 0x15
        # +0xC0B0 PHY_STATUS: PHY_LOCK + stop-state on clock and data lanes 0..3
        if aligned == 0xC074:
            return 0x15
        if aligned == 0xC0B0:
            return 0x0A95
        return self.registers.get(aligned, 0) & 0xFFFFFFFF

    def read(self, offset, size):
        if size == 4 and (offset & 3) == 0 and offset + 4 <= self.size:
            if offset == 0xC074:
                return 0x15
            if offset == 0xC0B0:
                return 0x0A95
            return self.registers.get(offset, 0) & 0xFFFFFFFF
        return _read_lanes(self._read_word, offset, size, limit=self.size)

    def write(self, offset, size, value):
        if size == 4 and (offset & 3) == 0 and offset + 4 <= self.size:
            merged = value & 0xFFFFFFFF
            if offset in self._TRIGGER_OFFSETS:
                merged = (merged & ~3) | (3 if (merged & 3) == 1 else 2)
            self.registers[offset] = merged
            self.writes += 1
            return
        for word_off, merged, lanes in _iter_merged_words(
            lambda w: self.registers.get(w, 0), offset, size, value, limit=self.size
        ):
            if word_off in self._TRIGGER_OFFSETS and 0 in lanes:
                # Writing 0/2 stops layer (reads back 2); writing 1 starts it (reads back 3)
                merged = (merged & ~3) | (3 if (merged & 3) == 1 else 2)
            self.registers[word_off] = merged & 0xFFFFFFFF
        self.writes += 1

    def capture_rgba(self, address: int, width: int, height: int,
                     stride: int | None = None, fmt: str = "rgba",
                     lut=None, bg_rgb: tuple[int, int, int] | None = None) -> bytes:
        """Read a framebuffer from guest RAM and convert it to RGBA8888 bytes.

        Supports ``rgba``, ``bgra``, ``argb``, ``rgb565``, ``rgba4444`` (the M11
        OSD format), and ``argb4444``. Pass ``bg_rgb=(0, 0, 0)`` to flatten
        transparent alpha onto a solid background, and ``lut`` (a ``CubeLut``,
        or ``False`` to bypass ``self.lut``) to color-grade the output.
        """
        if fmt not in ("rgba", "bgra", "argb", "rgb565", "rgba4444", "argb4444"):
            raise ValueError(f"unsupported pixel format: {fmt}")
        if width < 0 or height < 0:
            raise ValueError(f"width and height must be non-negative, got {width}x{height}")
        bpp = 2 if fmt in ("rgb565", "rgba4444", "argb4444") else 4
        row_bytes = width * bpp
        if stride is None:
            stride = row_bytes
        if stride < row_bytes:
            raise ValueError(f"stride ({stride}) must be >= row_bytes ({row_bytes})")
        if width == 0 or height == 0:
            return b""
        raw = self.machine.read(address, (height - 1) * stride + row_bytes)
        if fmt == "rgba" and stride == row_bytes:
            out = raw
        elif fmt == "rgba4444":
            out_simd = None
            try:
                from . import _simd
                if _simd.available():
                    out_simd = bytes(_simd.rgba4444_to_rgba8888_simd(raw, width, height, stride))
            except Exception:
                out_simd = None
            if out_simd is not None:
                out = out_simd
            else:
                buf = bytearray(width * height * 4)
                for y in range(height):
                    src_off = y * stride
                    dst_off = y * width * 4
                    row = raw[src_off : src_off + row_bytes]
                    for x in range(width):
                        px = row[2 * x] | (row[2 * x + 1] << 8)
                        r = ((px >> 12) & 0xF) * 17
                        g = ((px >> 8) & 0xF) * 17
                        b = ((px >> 4) & 0xF) * 17
                        a = (px & 0xF) * 17
                        buf[dst_off + 4 * x : dst_off + 4 * x + 4] = bytes((r, g, b, a))
                out = bytes(buf)
        else:
            buf = bytearray(width * height * 4)
            for y in range(height):
                src_off = y * stride
                dst_off = y * width * 4
                row = raw[src_off : src_off + row_bytes]
                if fmt == "rgba":
                    buf[dst_off : dst_off + width * 4] = row
                elif fmt == "bgra":
                    for x in range(width):
                        b, g, r, a = row[4 * x : 4 * x + 4]
                        buf[dst_off + 4 * x : dst_off + 4 * x + 4] = bytes((r, g, b, a))
                elif fmt == "argb":
                    for x in range(width):
                        a, r, g, b = row[4 * x : 4 * x + 4]
                        buf[dst_off + 4 * x : dst_off + 4 * x + 4] = bytes((r, g, b, a))
                elif fmt == "rgb565":
                    for x in range(width):
                        px = row[2 * x] | (row[2 * x + 1] << 8)
                        r = ((px >> 11) & 0x1F) * 255 // 31
                        g = ((px >> 5) & 0x3F) * 255 // 63
                        b = (px & 0x1F) * 255 // 31
                        buf[dst_off + 4 * x : dst_off + 4 * x + 4] = bytes((r, g, b, 255))
                elif fmt == "argb4444":
                    for x in range(width):
                        px = row[2 * x] | (row[2 * x + 1] << 8)
                        a = ((px >> 12) & 0xF) * 17
                        r = ((px >> 8) & 0xF) * 17
                        g = ((px >> 4) & 0xF) * 17
                        b = (px & 0xF) * 17
                        buf[dst_off + 4 * x : dst_off + 4 * x + 4] = bytes((r, g, b, a))
            out = bytes(buf)
        if bg_rgb is not None:
            br, bg_c, bb = bg_rgb
            flat = bytearray(len(out))
            for i in range(0, len(out), 4):
                a = out[i + 3]
                inv = 255 - a
                flat[i] = (out[i] * a + br * inv) // 255
                flat[i + 1] = (out[i + 1] * a + bg_c * inv) // 255
                flat[i + 2] = (out[i + 2] * a + bb * inv) // 255
                flat[i + 3] = 255
            out = bytes(flat)
        active_lut = None if lut is False else (lut if lut is not None else self.lut)
        if active_lut is not None:
            out = active_lut.apply_rgba(out)
        return out

    def save_png(self, path, address: int, width: int, height: int,
                 stride: int | None = None, fmt: str = "rgba",
                 lut=None, bg_rgb: tuple[int, int, int] | None = None) -> bytes:
        """Capture a guest framebuffer to PNG and write it to ``path``."""
        rgba = self.capture_rgba(address, width, height, stride, fmt, lut=lut, bg_rgb=bg_rgb)
        png = encode_png(width, height, rgba)
        with open(path, "wb") as fh:
            fh.write(png)
        return png

    def capture_composite_rgba(self, width: int = 1080, height: int = 720,
                               lut=None, osd_address: int | None = None,
                               osd_stride: int | None = None,
                               osd_fmt: str = "rgba4444",
                               color_chrome: float = 0.0,
                               color_chrome_blue: float = 0.0,
                               grain: float = 0.0,
                               grain_size: str = "small",
                               grain_seed: int = 42,
                               contrast: float = 0.0) -> bytes:
        """Composite DISP Block 1 main NV12 image layer (through ``lut`` + film effects) + OSD overlay.

        Reads the main layer pointers from DISP Block 1 (``0x4210`` Y, ``0x4220``
        CbCr, ``0x4240`` Y stride, ``0x4250`` C stride, ``0x4208`` HxW), applies
        ``lut`` (or ``self.lut``) and optional ``color_chrome`` / ``color_chrome_blue`` /
        ``grain`` / ``contrast`` to the image layer, resamples to ``width x height``, and
        alpha-blends the live OSD layer (``0x7440``, stride ``0x7500``) on top.
        """
        if width < 0 or height < 0:
            raise ValueError(f"width and height must be non-negative, got {width}x{height}")
        if width == 0 or height == 0:
            return b""
        from .lut import apply_film_effects, blend_osd_over_rgba, nv12_to_rgba

        y_addr = self.registers.get(0x4210, 0)
        c_addr = self.registers.get(0x4220, 0)
        y_stride = self.registers.get(0x4240, 0) or 1536
        c_stride = self.registers.get(0x4250, 0) or y_stride
        lch_size = self.registers.get(0x4208, 0)
        src_w = ((lch_size & 0xFFFF) + 2) if lch_size else y_stride
        src_h = (((lch_size >> 16) & 0xFFFF) + 2) if lch_size else 1024

        if y_addr and c_addr:
            if y_stride < src_w:
                raise ValueError(f"y_stride ({y_stride}) must be >= src_w ({src_w})")
            min_c_stride = (src_w + 1) & ~1
            if c_stride < min_c_stride:
                raise ValueError(f"c_stride ({c_stride}) must be >= {min_c_stride}")
            y_buf = self.machine.read(y_addr, (src_h - 1) * y_stride + src_w)
            c_rows = (src_h + 1) // 2
            c_buf = self.machine.read(c_addr, (c_rows - 1) * c_stride + min_c_stride)
            if any(y_buf) or any(c_buf):
                src_rgba = nv12_to_rgba(y_buf, c_buf, src_w, src_h, y_stride, c_stride)
                active_lut = None if lut is False else (lut if lut is not None else self.lut)
                if active_lut is not None:
                    src_rgba = active_lut.apply_rgba(src_rgba)
                if (src_w, src_h) == (width, height):
                    bg = src_rgba
                else:
                    # Nearest-neighbour resize, a whole pixel at a time
                    pixels = memoryview(src_rgba).cast("I")
                    x_map = [(x * src_w) // width for x in range(width)]
                    rows: dict[int, bytes] = {}
                    for sy in {(dy * src_h) // height for dy in range(height)}:
                        row = pixels[sy * src_w : (sy + 1) * src_w].tolist()
                        rows[sy] = array("I", [row[x] for x in x_map]).tobytes()
                    bg = b"".join([rows[(dy * src_h) // height] for dy in range(height)])
                if color_chrome > 0.0 or color_chrome_blue > 0.0 or grain > 0.0 or contrast != 0.0:
                    effect_kwargs: dict = dict(
                        color_chrome=color_chrome,
                        color_chrome_blue=color_chrome_blue,
                        grain=grain,
                        grain_size=grain_size,
                        seed=grain_seed,
                    )
                    if contrast != 0.0:
                        effect_kwargs["contrast"] = contrast
                    bg = apply_film_effects(bg, width, height, **effect_kwargs)
            else:
                bg = bytes((0, 0, 0, 255)) * (width * height)
        else:
            bg = bytes((0, 0, 0, 255)) * (width * height)

        osd_addr = osd_address if osd_address is not None else self.registers.get(0x7440, 0)
        if osd_addr:
            stride = osd_stride if osd_stride is not None else (self.registers.get(0x7500, 0) or 2560)
            osd = self.capture_rgba(osd_addr, width, height, stride=stride, fmt=osd_fmt, lut=False)
            return blend_osd_over_rgba(bg, osd, width, height)
        return bg

    def save_composite_png(self, path, width: int = 1080, height: int = 720,
                           lut=None, osd_address: int | None = None,
                           osd_stride: int | None = None,
                           osd_fmt: str = "rgba4444",
                           color_chrome: float = 0.0,
                           color_chrome_blue: float = 0.0,
                           grain: float = 0.0,
                           grain_size: str = "small",
                           grain_seed: int = 42,
                           contrast: float = 0.0) -> bytes:
        """Composite the live DISP NV12 layer (through ``lut`` + film effects) + OSD overlay to PNG."""
        rgba = self.capture_composite_rgba(width=width, height=height, lut=lut,
                                           osd_address=osd_address, osd_stride=osd_stride,
                                           osd_fmt=osd_fmt, color_chrome=color_chrome,
                                           color_chrome_blue=color_chrome_blue,
                                           grain=grain, grain_size=grain_size,
                                           grain_seed=grain_seed,
                                           contrast=contrast)
        png = encode_png(width, height, rgba)
        with open(path, "wb") as fh:
            fh.write(png)
        return png


class JpegCodec(Device):
    """Socionext SC2000A JDSJPG hardware JPEG codec at 0x298c0000 (GIC IRQ 246).

    Writing bit 0 of ``JPCMD`` (+0x004) starts an encode/decode operation; this
    model reports completion immediately, sets the enabled completion flag in
    ``JPINTF`` (+0x480, bit 12 = frame end) and raises GIC IRQ 246. Writing 1
    bits to ``JPINTF`` clears those flags and lowers the IRQ when none remain.

    Completion is signalled whether or not there is a picture: encoding is not
    modelled, decoding is off unless ``decode_enabled``, and a failed decode leaves
    memory untouched. ``decoded_frames`` and ``decode_errors`` count what happened.
    """

    IRQ = 246

    def __init__(self, gic: Gic | None = None, base: int = 0x298C0000, name: str = "jpeg",
                 machine=None, decode_enabled: bool = False):
        super().__init__(name, base, 0x2000)
        self.gic = gic
        self.machine = machine
        self.decode_enabled = decode_enabled
        self.registers: dict[int, int] = {}
        self.intf = 0
        self.starts = 0
        self.decoded_frames = 0
        self.decode_errors = 0
        self.last_error = ""
        self.last_decode: tuple[int, int, int, int, int] | None = None  # (src, y, c, w, h)

    def _update_irq(self) -> None:
        if self.gic:
            inta = self.registers.get(0x484, 0)
            self.gic.set_level(self.IRQ, bool(self.intf & inta))

    def _try_decode(self) -> None:
        if not (self.decode_enabled and self.machine is not None):
            return
        y_addr = self.registers.get(0x430, 0)
        c_addr = self.registers.get(0x434, 0)
        src_addr = self.registers.get(0x440, 0)
        if not (src_addr and y_addr and c_addr):
            return
        reg_len = self.registers.get(0x454, 0)
        try:
            if reg_len:
                blob = self.machine.read(src_addr, min(reg_len, 2_000_000))
            else:
                chunks: list[bytes] = []
                pos = src_addr
                remaining = 2_000_000
                page = 0x1000
                checked_soi = False
                while remaining > 0 and self.machine.is_mapped(pos):
                    page_end = (pos & ~(page - 1)) + page
                    step = min(remaining, page_end - pos)
                    chunks.append(self.machine.read(pos, step))
                    if not checked_soi and (len(chunks[0]) >= 2 or len(chunks) >= 2):
                        if b"".join(chunks)[:2] != b"\xFF\xD8":
                            return
                        checked_soi = True
                    pos += step
                    remaining -= step
                blob = b"".join(chunks)
            if blob[:2] != b"\xFF\xD8":
                return
            if reg_len:
                eoi = blob.rfind(b"\xFF\xD9", 2)
                if eoi > 0 and all(b == 0 for b in blob[eoi + 2 :]):
                    blob = blob[: eoi + 2]
            else:
                eoi = blob.rfind(b"\xFF\xD9", 2)
                if eoi > 0:
                    blob = blob[: eoi + 2]
            from .jpeg import decode_jpeg_to_nv12
            w, h, y_plane, uv_plane = decode_jpeg_to_nv12(blob)
            self.machine.write(y_addr, y_plane)
            self.machine.write(c_addr, uv_plane)
            self.decoded_frames += 1
            self.last_decode = (src_addr, y_addr, c_addr, w, h)
        except (ValueError, IndexError, UcError) as error:
            self.decode_errors += 1
            self.last_error = str(error)

    def read(self, offset, size):
        if offset == 0x008:
            return 0                                          # JPSTATUS: idle
        if offset == 0x480:
            return self.intf
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        if offset == 0x480:
            self.intf &= ~value                               # write-1-to-clear
            self._update_irq()
            return
        if offset == 0x004:
            self.registers[offset] = value & ~0x80000003
            if (value & 1) and not (value & 0x80000002):      # JPCMD start
                self.starts += 1
                self._try_decode()
                self.intf |= 0x1000
                self._update_irq()
            return
        self.registers[offset] = value
        if offset == 0x484:
            self._update_irq()
            return


class Xdmac(Device):
    """Socionext SC2000A XDMAC memory-to-memory DMA engine (0x1c250000 / 0x19140000).

    Four channels at offsets ``0x10 + ch * 0x30`` (ch 0..3):
      +0x00 XDTBC  transfer byte count minus 1
      +0x04 XDSSA  source address
      +0x08 XDDSA  destination address
      +0x18 XDDES  enable/start (bit 28 = CE triggers immediate RAM copy; bit 0 = TI IRQ enable)
      +0x20 XDDSS  status (bit 16 = busy, bits 3:0 = stop status; 4 = normal end, clear lowers IRQ)
    """

    CHANNELS = 4
    CH_BASE = 0x10
    CH_STRIDE = 0x30

    def __init__(self, machine, base: int = 0x19140000, gic: Gic | None = None,
                 irqs: tuple[int, ...] = (), name: str = "xdmac"):
        super().__init__(name, base, 0x1000)
        self.machine = machine
        self.gic = gic
        self.irqs = irqs
        self.registers: dict[int, int] = {0x00: 0x10000000}
        self.transfers: list[tuple[int, int, int, int]] = []  # (ch, src, dst, count)

    def read(self, offset, size):
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        if offset >= self.CH_BASE:
            rel = offset - self.CH_BASE
            ch, reg = divmod(rel, self.CH_STRIDE)
            if ch < self.CHANNELS:
                ch_off = self.CH_BASE + ch * self.CH_STRIDE
                if reg == 0x20:
                    if not (value & 0xF):
                        self.registers[offset] = self.registers.get(offset, 0) & ~0xF
                        if self.gic and ch < len(self.irqs):
                            self.gic.set_level(self.irqs[ch], False)
                    return
                if reg == 0x18:
                    self.registers[offset] = value & ~0x10000000
                    if value & 0x10000000:
                        if not (self.registers.get(0x00, 0) & 0x10000000):
                            return
                        count = (self.registers.get(ch_off + 0x00, 0) & 0x00FFFFFF) + 1
                        src = self.registers.get(ch_off + 0x04, 0)
                        dst = self.registers.get(ch_off + 0x08, 0)
                        status = 4
                        if count and src and dst:
                            try:
                                data = self.machine.read(src, count)
                                self.machine.write(dst, data)
                            except Exception:
                                status = 1
                            else:
                                self.transfers.append((ch, src, dst, count))
                                _trim_log(self.transfers)
                        else:
                            status = 1
                        # Clear busy (bit 16), set stop status (4 = normal end, 1 = transfer error)
                        self.registers[ch_off + 0x20] = (self.registers.get(ch_off + 0x20, 0) & ~0x0001000F) | status
                        irq_en = (value & 0x3) if status == 1 else (value & 0x1)
                        if self.gic and ch < len(self.irqs) and irq_en:
                            self.gic.set_level(self.irqs[ch], True)
                    return
                self.registers[offset] = value
                return
        self.registers[offset] = value


class ProSen(Device):
    """Socionext SC2000A PRO SEN sensor timing & VD VSync interrupt block (0x28008000, IRQ 211).

    Models the VD / HD / SGVD interrupt enable and write-1-to-clear flag pairs
    read by ``Im_PRO_SEN_VD_Int_Handler`` (0x41585ec0):
      +0x40 VDINTENB / +0x48 VDINTFLG
      +0xA0 HDINTENB / +0xA4 HDINTFLG
      +0xCC SGVDINTENB / +0xD0 SGVDINTFLG
    Periodically pulses VD whenever any VD enable bit is set so liveview
    (``LV_B2B_OTFCNR``) receives real frame-sync interrupts instead of hitting
    the readout watchdog.
    """

    IRQ = 211

    def __init__(self, machine, gic: Gic | None = None, base: int = 0x28008000,
                 vd_period: int = 4_000_000, name: str = "pro-sen"):
        super().__init__(name, base, 0x1000)
        self.machine = machine
        self.gic = gic
        self.vd_period = vd_period
        self.registers: dict[int, int] = {}
        self.vd_flg = 0
        self.hd_flg = 0
        self.sgvd_flg = 0
        self.vd_count = 0
        self._next_vd = 0
        self.on_vd = None
        machine.add_ticker(self._tick, next_event=self.next_event)

    def _update_irq(self) -> None:
        if self.gic is None:
            return
        vd_en = self.registers.get(0x40, 0)
        hd_en = self.registers.get(0xA0, 0)
        sg_en = self.registers.get(0xCC, 0)
        active = bool((self.vd_flg & vd_en) or (self.hd_flg & hd_en) or (self.sgvd_flg & sg_en))
        self.gic.set_level(self.IRQ, active)

    def pulse_vd(self) -> None:
        """Assert enabled VD / SGVD flags and raise GIC IRQ 211."""
        vd_en = self.registers.get(0x40, 0)
        sg_en = self.registers.get(0xCC, 0)
        if not (vd_en or sg_en):
            return
        self.vd_flg |= vd_en
        self.sgvd_flg |= sg_en
        self.vd_count += 1
        if self.on_vd is not None:
            self.on_vd(self)
        self._update_irq()

    def _sync(self, now: int) -> None:
        regs = self.registers
        if not (regs.get(0x40, 0) or regs.get(0xCC, 0)):
            self._next_vd = 0
            return
        period = max(1, self.vd_period)
        if self._next_vd == 0:
            self._next_vd = now + max(1, period // 4)
        if now >= self._next_vd:
            steps = 1 + (now - self._next_vd) // period
            self._next_vd += steps * period
            self.pulse_vd()

    def _tick(self, machine) -> None:
        if self._next_vd == 0:
            regs = self.registers
            if not (regs.get(0x40, 0) or regs.get(0xCC, 0)):
                return
        elif machine.time < self._next_vd:
            return
        self._sync(machine.time)

    def next_event(self) -> float | None:
        regs = self.registers
        if not (regs.get(0x40, 0) or regs.get(0xCC, 0)):
            return None
        if self._next_vd == 0:
            period = max(1, self.vd_period)
            return float(max(1, period // 4))
        rem = self._next_vd - self.machine.time
        return float(rem) if rem > 0 else 0.0

    def read(self, offset, size):
        if offset == 0x48:
            return self.vd_flg
        if offset == 0xA4:
            return self.hd_flg
        if offset == 0xD0:
            return self.sgvd_flg
        return self.registers.get(offset, 0)

    def write(self, offset, size, value):
        if offset == 0x48:
            self.vd_flg &= ~value
            self._update_irq()
            return
        if offset == 0xA4:
            self.hd_flg &= ~value
            self._update_irq()
            return
        if offset == 0xD0:
            self.sgvd_flg &= ~value
            self._update_irq()
            return
        self.registers[offset] = value
        if offset in (0x40, 0xA0, 0xCC):
            if offset in (0x40, 0xCC):
                if self.registers.get(0x40, 0) or self.registers.get(0xCC, 0):
                    if self._next_vd == 0:
                        self._next_vd = self.machine.time + max(1, self.vd_period // 4)
                else:
                    self._next_vd = 0
            self._update_irq()


class ClkStop(Device):
    """Socionext SC2000A CLKSTOP1..14 clock-gate bank at 0x1d021054..0x1d02108b.

    Each 2-bit pair ``[2k+1:2k]`` uses bit ``2k+1`` as write-enable and bit
    ``2k`` as the stop state (0 = running, 1 = stopped). Odd write-enable bits
    always read back 0.
    """

    def __init__(self, base: int = 0x1D021054, size: int = 0x38, name: str = "clkstop"):
        super().__init__(name, base, size)
        self.registers: dict[int, int] = {}

    def read(self, offset, size):
        if size == 4 and (offset & 3) == 0 and offset + 4 <= self.size:
            return self.registers.get(offset, 0) & 0xFFFFFFFF
        return _read_lanes(lambda w: self.registers.get(w, 0), offset, size, limit=self.size)

    def write(self, offset, size, value):
        if size == 4 and (offset & 3) == 0 and offset + 4 <= self.size:
            cur = self.registers.get(offset, 0)
            merged = value & 0xFFFFFFFF
            we = (merged >> 1) & 0x55555555
            self.registers[offset] = (cur & ~we) | (merged & we)
            return
        for word_off, merged, lanes in _iter_merged_words(
            lambda w: self.registers.get(w, 0), offset, size, value, limit=self.size
        ):
            cur = self.registers.get(word_off, 0)
            lane_mask = sum(0xFF << (8 * lane) for lane in lanes)
            we = ((merged & lane_mask) >> 1) & 0x55555555
            self.registers[word_off] = (cur & ~we) | (merged & we)


class ResetRelease(Device):
    """A register whose write lets other processor cores out of reset.

    ``on_release(value)`` is called the first time a write sets any bit of ``mask``.
    """

    def __init__(self, base: int, on_release, mask: int = 0xFFFFFFFF, name: str = "core-reset"):
        super().__init__(name, base, 4)
        self.on_release, self.mask = on_release, mask
        self.value = 0
        self.released = False

    def read(self, offset, size):
        return self.value

    def write(self, offset, size, value):
        self.value = value
        if value & self.mask and not self.released:
            self.released = True
            self.on_release(value)


def add_sc2000a(machine) -> dict[str, Device]:
    """Add the standard set of models to a machine; returns them by name."""
    gic = machine.add_device(Gic(machine))
    timers = machine.add_device(ReloadTimers(machine, gic))
    uarts = machine.add_device(UsioUarts())
    spi = machine.add_device(SniSpi())
    imx455 = Imx455Sensor()
    spi.handler = imx455
    i2c = machine.add_device(SniI2c(gic))
    tca9555 = Tca9555()
    i2c.attach(2, 0x26, tca9555)
    touch = TouchComm(gic)
    i2c.attach(2, 0x25, touch)
    xch = machine.add_device(Xch(machine, gic))
    jpeg = machine.add_device(JpegCodec(gic, machine=machine))
    xdmac1 = machine.add_device(Xdmac(machine, base=0x1C250000, gic=gic, irqs=(49, 50, 51, 52), name="xdmac1"))
    xdmac = machine.add_device(Xdmac(machine, base=0x19140000, gic=gic, irqs=(285, 286, 287, 288), name="xdmac"))
    disp = machine.add_device(Disp(machine))
    pro_sen = machine.add_device(ProSen(machine, gic))
    clkstop = machine.add_device(ClkStop())
    # SDIO1 (external SD card slot + PHY glue)
    sdio1 = machine.add_device(Stub("sdio1", 0x19130000, 0x1000))
    sdio1_phy = machine.add_device(Stub("sdio1-phy", 0x1B020000, 0x1000))
    return {"gic": gic, "timers": timers, "uarts": uarts, "spi": spi,
            "imx455": imx455, "i2c": i2c, "tca9555": tca9555, "touch": touch,
            "xch": xch, "jpeg": jpeg, "xdmac1": xdmac1, "xdmac": xdmac,
            "disp": disp, "pro_sen": pro_sen, "clkstop": clkstop,
            "sdio1": sdio1, "sdio1_phy": sdio1_phy}
