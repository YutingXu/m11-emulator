# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""A small multi-core ARMv7 machine built on Unicorn.

It provides what experiments build on:

* memory: ``map_ram`` and ``load``; RAM is shared by every core;
* hardware: a ``Bus`` of pluggable ``Device`` models, with every access to an
  address nobody models recorded instead of crashing the run;
* control: ``call`` a firmware function with arguments, ``on`` to observe or
  replace a function with Python, ``run`` one core, or ``run_all`` to take
  turns between cores;
* exceptions: supervisor calls and interrupts are handed to the firmware's own
  handlers through its vector table.

Each core is its own Unicorn instance mapped onto the same host memory. Cores
take turns in short slices, so the result is deterministic.
"""
from __future__ import annotations

import ctypes
import mmap
import struct
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable

from unicorn import (Uc, UcError, UC_ARCH_ARM, UC_MODE_ARM, UC_MODE_MCLASS, UC_MODE_THUMB, UC_HOOK_BLOCK, UC_HOOK_CODE, UC_HOOK_INSN_INVALID,
                     UC_HOOK_INTR, UC_HOOK_MEM_FETCH_UNMAPPED, UC_HOOK_MEM_READ, UC_HOOK_MEM_WRITE, UC_HOOK_MEM_READ_UNMAPPED,
                     UC_HOOK_MEM_WRITE_UNMAPPED, UC_PROT_ALL)
from unicorn import UC_MEM_WRITE
from unicorn import arm_const as A
try:
    from unicorn.unicorn_py3.unicorn import uclib as _UCLIB
except Exception:
    _UCLIB = None

from . import _simd
from .devices import Bus, Device

PAGE = 0x1000
RETURN_ADDRESS = 0xFFFF0000          # calls return here; nothing else lives there
MICRO_RETURN_ADDRESS = 0x1FFF0000    # Cortex-M return trampoline in executable Code region

_REGS = {f"r{i}": getattr(A, f"UC_ARM_REG_R{i}") for i in range(13)}
_REGS.update(sp=A.UC_ARM_REG_SP, lr=A.UC_ARM_REG_LR, pc=A.UC_ARM_REG_PC, cpsr=A.UC_ARM_REG_CPSR,
             spsr=A.UC_ARM_REG_SPSR)
_REG_BY_NUMBER = [f"r{i}" for i in range(13)] + ["sp", "lr", "pc"]
_REG_IDS = tuple(_REGS[name] for name in _REG_BY_NUMBER)
_REG_PC = A.UC_ARM_REG_PC
_REG_CPSR = A.UC_ARM_REG_CPSR
_REG_SPSR = A.UC_ARM_REG_SPSR
_REG_LR = A.UC_ARM_REG_LR
_REG_SP = A.UC_ARM_REG_SP
_REG_R0 = A.UC_ARM_REG_R0
_REG_PRIMASK = A.UC_ARM_REG_PRIMASK
_REG_XPSR = A.UC_ARM_REG_XPSR
_REG_IPSR = A.UC_ARM_REG_IPSR
_REG_CONTROL = A.UC_ARM_REG_CONTROL
_REG_MSP = A.UC_ARM_REG_MSP
_REG_PSP = A.UC_ARM_REG_PSP

# ARM permanently undefined (UDF) sentinels used to trap MPIDR reads and NEON
# vshl.{u,s}64 via UC_HOOK_INSN_INVALID instead of per-site UC_HOOK_CODE hooks.
_UDF_MPIDR = 0xE7F0A1F0
_UDF_NEON_VSHL64 = 0xE7F0A2F0

# Unicorn's exception numbers (QEMU EXCP_*).
EXCP_UDEF, EXCP_SWI, EXCP_PREFETCH_ABORT, EXCP_DATA_ABORT = 1, 2, 3, 4
_EXCEPTION_NAMES = {1: "undefined instruction", 2: "supervisor call", 3: "prefetch abort",
                    4: "data abort", 5: "IRQ", 6: "FIQ", 7: "breakpoint"}

_CPU_MODELS = {
    "cortex-a7": A.UC_CPU_ARM_CORTEX_A7,
    "cortex-a9": A.UC_CPU_ARM_CORTEX_A9,
    "cortex-a15": A.UC_CPU_ARM_CORTEX_A15,
    "cortex-m0": A.UC_CPU_ARM_CORTEX_M0,
    "cortex-m3": A.UC_CPU_ARM_CORTEX_M3,
}
_M_REGS = dict(xpsr=A.UC_ARM_REG_XPSR, ipsr=A.UC_ARM_REG_IPSR, primask=A.UC_ARM_REG_PRIMASK,
               control=A.UC_ARM_REG_CONTROL, msp=A.UC_ARM_REG_MSP, psp=A.UC_ARM_REG_PSP)
_ALL_REGS = {**_REGS, **_M_REGS}
EXCP_EXCEPTION_EXIT = 8               # a microcontroller core branched to a "return from handler" value


_GateHit = ctypes.CFUNCTYPE(None, ctypes.c_uint64, ctypes.c_uint32)


class _CodeGate(ctypes.Structure):               # m11_code_gate in _native/m11_simd.c
    _fields_ = [("executed", ctypes.c_uint64), ("budget", ctypes.c_uint64), ("stop", ctypes.c_void_p),
                ("hit", _GateHit), ("filter", ctypes.c_uint8 * 8192)]


def _word_sites(table: dict[int, int], start: int, end: int):
    """Keys of ``table`` (word addresses) that a write to ``start .. end`` might touch."""
    words = range(start & ~3, end, 4)
    return [site for site in (words if len(words) < len(table) else list(table)) if site in table]


@dataclass
class RunResult:
    reason: str                       # "returned", "budget", "stopped", "fault", "hot loop", "all waiting"
    pc: int
    instructions: int
    detail: str = ""
    hot: list[tuple[int, int]] = field(default_factory=list)   # (pc, samples)
    core: int = 0


class Core:
    """One CPU: its own registers, sharing the machine's memory and bus."""

    def __init__(self, machine: "Machine", index: int, cpu: str):
        self.machine, self.index = machine, index
        self.micro = cpu.startswith("cortex-m")  # microcontroller core: Thumb only, own exception model
        self.uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS if self.micro else UC_MODE_ARM)
        self.handler_depth = 0                   # nested exception handlers (microcontroller cores)
        self.uc.ctl_set_cpu_model(_CPU_MODELS[cpu])
        self.core_id = 0x80000F00 | index       # value the firmware reads from MPIDR
        self.io_pages: set[int] = set()
        self.stop_reason: str | None = None
        self.resume: int | None = None           # next pc, with the Thumb bit
        self.executed = 0
        self.halted = False                      # stopped by a fault; skipped by run_all
        self.samples: Counter[int] = Counter()
        self.interrupts_taken = 0
        self.waits = 0
        self.waiting = False                     # last turn ended in a wait hint
        self.sleeping = False                    # microcontroller core halted at WFI until an interrupt
        self.poll: tuple | None = None           # (address, code area) being polled, slices
        self.history: deque[int] = deque(maxlen=0)   # recent code blocks, see Machine.trace
        self._in_emu = False
        self._pending_tb_flushes: list[tuple[int, int]] = []
        self._slice_start_pc = 0
        self._exc_return_pc: int | None = None
        self._wait_hits: set[int] = set()
        self._wait_hooks: set[int] = set()
        uc = self.uc
        self._u32_cell = ctypes.c_uint32()
        self._u32_ptr = ctypes.byref(self._u32_cell)
        self._uch = getattr(uc, "_uch", None) if _UCLIB is not None else None
        self._uc_reg_read = _UCLIB.uc_reg_read if (self._uch is not None and _UCLIB is not None) else None
        self._uc_reg_write = _UCLIB.uc_reg_write if (self._uch is not None and _UCLIB is not None) else None
        self._do_reg_read = getattr(uc, "_do_reg_read", None)
        self._do_reg_write = getattr(uc, "_do_reg_write", None)
        self._last_pc = 0
        self._code_hooks: dict[int, list[tuple[Callable, object]]] = {}
        self._gate = self._install_gate()
        uc.hook_add(UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED, self._on_unmapped)
        uc.hook_add(UC_HOOK_MEM_FETCH_UNMAPPED, self._on_bad_fetch)
        uc.hook_add(UC_HOOK_INSN_INVALID, self._on_invalid)
        uc.hook_add(UC_HOOK_INTR, self._on_exception)

    # code hooks
    def _install_gate(self) -> "_CodeGate | None":
        """Count instructions and filter hooked addresses in one native hook, if we can."""
        lib = _simd._get_lib() if self._uch is not None else None
        if lib is None:
            return None
        uc, hooks = self.uc, self._code_hooks

        def hit(address, size):
            try:
                for callback, user in hooks.get(address, ()):
                    callback(uc, address, size, user)
            except BaseException as error:           # as Unicorn's own binding does
                if getattr(uc, "_hook_exception", None) is None:
                    uc._hook_exception = error
                uc.emu_stop()

        gate = _CodeGate(hit=_GateHit(hit), stop=ctypes.cast(_UCLIB.uc_emu_stop, ctypes.c_void_p).value)
        handle = ctypes.c_size_t()
        status = _UCLIB.uc_hook_add(self._uch, ctypes.byref(handle), UC_HOOK_CODE,
                                    ctypes.cast(lib.m11_code_hook, ctypes.c_void_p), ctypes.byref(gate),
                                    ctypes.c_uint64(1), ctypes.c_uint64(0))
        return gate if status == 0 else None

    def hook_code(self, address: int, callback, user=None) -> None:
        """Call ``callback(uc, address, size, user)`` before the instruction at ``address``."""
        gate = self._gate
        if gate is None:
            self.uc.hook_add(UC_HOOK_CODE, callback, user, address, address)
            return
        self._code_hooks.setdefault(address, []).append((callback, user))
        bit = (address >> 1) & 0xFFFF
        gate.filter[bit >> 3] |= 1 << (bit & 7)

    # registers
    def _read_u32_reg(self, reg_id: int) -> int:
        uc_rr = self._uc_reg_read
        if uc_rr is not None:
            status = uc_rr(self._uch, reg_id, self._u32_ptr)
            if status:
                raise UcError(status, reg_id)
            return self._u32_cell.value
        do_read = self._do_reg_read
        if do_read is not None:
            status = do_read(reg_id, self._u32_ptr)
            if status:
                raise UcError(status, reg_id)
            return self._u32_cell.value
        return self.uc.reg_read(reg_id)

    def _write_u32_reg(self, reg_id: int, value: int) -> None:
        uc_rw = self._uc_reg_write
        if uc_rw is not None:
            self._u32_cell.value = value & 0xFFFFFFFF
            status = uc_rw(self._uch, reg_id, self._u32_ptr)
            if status:
                raise UcError(status, reg_id)
            return
        do_write = self._do_reg_write
        if do_write is not None:
            self._u32_cell.value = value & 0xFFFFFFFF
            status = do_write(reg_id, self._u32_ptr)
            if status:
                raise UcError(status, reg_id)
            return
        self.uc.reg_write(reg_id, value & 0xFFFFFFFF)

    def reg(self, name: str) -> int:
        return self._read_u32_reg(_ALL_REGS[name])

    def set_reg(self, name: str, value: int) -> None:
        if self.micro and name == "pc":
            value |= 1                           # an even value would switch Thumb state off
        self._write_u32_reg(_ALL_REGS[name], value)

    @property
    def pc(self) -> int:
        return self._read_u32_reg(_REG_PC)

    @property
    def thumb(self) -> int:
        return 1 if self.micro else (self._read_u32_reg(_REG_CPSR) >> 5) & 1

    @property
    def irq_masked(self) -> bool:
        if self.micro:                           # masked, or already in a handler (no nesting here)
            return self.handler_depth > 0 or bool(self._read_u32_reg(_REG_PRIMASK) & 1)
        return bool(self._read_u32_reg(_REG_CPSR) & 0x80)

    # hardware
    def _map_io_page(self, address: int) -> None:
        page = address & ~(PAGE - 1)
        if page not in self.io_pages:
            self.uc.mmio_map(page, PAGE, self._io_read, page, self._io_write, page)
            self.io_pages.add(page)

    def _io_read(self, uc, offset, size, page):
        self.machine.current = self
        return self.machine.bus.access(self.pc, page + offset, size, False)

    def _io_write(self, uc, offset, size, value, page):
        self.machine.current = self
        self.machine.bus.access(self.pc, page + offset, size, True, value)

    def _on_unmapped(self, uc, access, address, size, value, _):
        # First touch of an address nobody mapped: treat the page as hardware,
        # route it through the bus, and let the instruction run again.
        self._map_io_page(address)
        if (address + size - 1) & ~(PAGE - 1) != address & ~(PAGE - 1):
            self._map_io_page(address + size - 1)
        return True

    def _on_bad_fetch(self, uc, access, address, size, value, _):
        self.stop_reason = f"jumped to unmapped address {address:#010x}"
        return False

    def _ensure_wait_hook(self, wait_pc: int) -> None:
        if wait_pc in self._wait_hooks:
            return
        self._wait_hooks.add(wait_pc)
        self.hook_code(wait_pc, self._on_wait_hook)
        if self._in_emu:
            self._pending_tb_flushes.append((wait_pc, wait_pc + 4))
        else:
            self.uc.ctl_remove_cache(wait_pc, wait_pc + 4)

    def _on_wait_hook(self, uc, address, size, _):
        self._wait_hits.add(address)

    def _wait_hint_executed(self, pc: int, wait_pc: int) -> bool:
        if wait_pc in self._wait_hooks:
            return wait_pc in self._wait_hits
        return pc != self._slice_start_pc and pc != self._exc_return_pc

    def _on_invalid(self, uc, _):
        # System-register accesses the emulated CPU refuses (for example writes
        # that need the secure world) are skipped and recorded, so one missing
        # privilege does not end a run. Anything else is a real stop.
        machine = self.machine
        raw_pc = self._read_u32_reg(_REG_PC)
        if not self.micro:
            # Fast path for MPIDR traps known not to be preceded by a wait hint.
            fast_reg = machine._core_id_regs_fast.get(raw_pc)
            if fast_reg is not None and not (self._read_u32_reg(_REG_CPSR) & 0x20):
                if machine._read_u32_if_mapped(raw_pc) == _UDF_MPIDR:
                    self._write_u32_reg(fast_reg, self.core_id)
                    self._write_u32_reg(_REG_PC, raw_pc + 4)
                    return True
                machine._core_id_regs_fast.pop(raw_pc, None)
                machine._core_id_regs.pop(raw_pc, None)
        thumb = bool(self.thumb)
        pc = raw_pc & ~1 if thumb else raw_pc
        # Unicorn reports WFE/YIELD wait hints here with PC already past them.
        # Only treat them as a wait if this slice actually executed the hint
        # (not when resuming directly onto an invalid/refused instruction after it).
        wait_pc = machine._wait_hint_before(self, pc, thumb=thumb, kinds="invalid")
        if wait_pc is not None and self._wait_hint_executed(pc, wait_pc):
            self.waits += 1
            self.waiting = True
            uc.emu_stop()
            return True
        if thumb:
            self.stop_reason = f"invalid Thumb instruction at {pc:#010x}"
            return False
        word = machine.read_u32(pc)
        if word == _UDF_MPIDR:
            rt = machine._core_id_regs.get(pc)
            if rt is not None:
                self._write_u32_reg(_REG_IDS[rt], self.core_id)
                self._write_u32_reg(_REG_PC, pc + 4)
                return True
        elif word == _UDF_NEON_VSHL64:
            neon_word = machine._neon_words.get(pc)
            if neon_word is not None:
                machine._exec_neon_vshl64(uc, neon_word)
                self._write_u32_reg(_REG_PC, pc + 4)
                return True
        else:
            machine._core_id_regs_fast.pop(pc, None)
            machine._core_id_regs.pop(pc, None)
            machine._neon_words.pop(pc, None)
        if word & 0x0F000010 != 0x0E000010 or (word >> 8) & 15 not in (14, 15):
            self.stop_reason = f"invalid instruction {word:#010x} at {pc:#010x}"
            return False
        read = bool(word & (1 << 20))
        cp, crn, crm = (word >> 8) & 15, (word >> 16) & 15, word & 15
        opc1, opc2, rt = (word >> 21) & 7, (word >> 5) & 7, (word >> 12) & 15
        name = f"{'mrc' if read else 'mcr'} p{cp}, {opc1}, c{crn}, c{crm}, {opc2}"
        machine.skipped_sysreg[(pc, name)] += 1
        if read and rt < 15:
            self._write_u32_reg(_REG_IDS[rt], 0)
        self._write_u32_reg(_REG_PC, pc + 4)
        return True

    def _enter_exception(self, mode: int, vector: int, return_address: int) -> None:
        # What the CPU does on exception entry: bank the status word, switch
        # mode with IRQs masked, ARM state and cleared IT bits, continue at the vector.
        old = self._read_u32_reg(_REG_CPSR)
        self._write_u32_reg(_REG_CPSR, (old & ~0x0600FC3F) | mode | 0x80)
        self._write_u32_reg(_REG_SPSR, old)
        self._write_u32_reg(_REG_LR, return_address)
        self._write_u32_reg(_REG_PC, self.machine.vector_base + vector)

    def _on_exception(self, uc, number, _):
        machine, pc = self.machine, self.pc
        machine.current = self
        if self.micro and machine.vector_base is not None and number in (EXCP_SWI, EXCP_EXCEPTION_EXIT):
            if number == EXCP_SWI:
                machine.supervisor_calls[(machine.read(pc - 2, 1)[0], self.reg("r12"))] += 1
                self._enter_handler(11, pc)
            else:
                self._leave_handler()
            return
        if number == EXCP_SWI and machine.vector_base is not None:
            if self.thumb:
                imm = int.from_bytes(machine.read(pc - 2, 2), "little") & 0xFF
            else:
                imm = machine.read_u32(pc - 4) & 0xFFFFFF
            machine.supervisor_calls[(imm, self.reg("r12"))] += 1
            self._enter_exception(0x13, 0x08, pc)
            return
        self.stop_reason = f"{_EXCEPTION_NAMES.get(number, f'exception {number}')} at {pc:#010x}"
        uc.emu_stop()

    # Microcontroller cores: Unicorn leaves exception entry and return to us.
    def _enter_handler(self, number: int, return_pc: int) -> None:
        """Push the eight-word frame and continue at the handler for exception ``number``."""
        machine = self.machine
        sp, xpsr = self.reg("sp"), self.reg("xpsr") | 1 << 24
        if sp & 4:
            sp, xpsr = sp - 4, xpsr | 1 << 9
        sp -= 32
        frame = [self.reg(n) for n in ("r0", "r1", "r2", "r3", "r12", "lr")] + [return_pc & ~1, xpsr]
        machine.write(sp, b"".join(v.to_bytes(4, "little") for v in frame))
        self.set_reg("sp", sp)
        use_psp = self.handler_depth == 0 and bool(self.reg("control") & 2)
        self.set_reg("lr", 0xFFFFFFF1 if self.handler_depth else (0xFFFFFFFD if use_psp else 0xFFFFFFF9))
        self.set_reg("control", self.reg("control") & ~2)
        self.set_reg("xpsr", (self.reg("xpsr") & ~0x0600FDFF) | (1 << 24) | (number & 0x1FF))
        self.set_reg("ipsr", number & 0x1FF)
        self.set_reg("pc", machine.read_u32(machine.vector_base + 4 * number) & ~1)
        self.handler_depth += 1

    def _leave_handler(self, exc_return: int | None = None) -> None:
        machine = self.machine
        if exc_return is None:
            exc_return = self.pc
        to_thread = bool(exc_return & 8)
        use_psp = to_thread and bool(exc_return & 4)
        sp = self.reg("psp" if use_psp else "msp")
        r0, r1, r2, r3, r12, lr, pc, xpsr = (machine.read_u32(sp + 4 * i) for i in range(8))
        for name, value in (("r0", r0), ("r1", r1), ("r2", r2), ("r3", r3), ("r12", r12), ("lr", lr)):
            self.set_reg(name, value)
        self.set_reg("psp" if use_psp else "msp", sp + 32 + (4 if xpsr >> 9 & 1 else 0))
        if to_thread:
            control = self.reg("control")
            self.set_reg("control", (control | 2) if use_psp else (control & ~2))
        self.set_reg("xpsr", xpsr & ~(1 << 9))
        self.set_reg("ipsr", xpsr & 0x1FF)
        self.set_reg("pc", pc)
        self.handler_depth = max(0, self.handler_depth - 1)
        ret_pc = pc & ~1
        self._exc_return_pc = ret_pc
        wait_pc = machine._wait_hint_before(self, ret_pc, thumb=True)
        if wait_pc is not None:
            self._ensure_wait_hook(wait_pc)
            self._wait_hits.discard(wait_pc)

    def take_interrupt(self, number: int = 0) -> None:
        """Deliver an interrupt now. The caller has checked that interrupts are unmasked."""
        if self.micro:
            pc = (self.resume if self.resume is not None else self.pc) & ~1
            wait_pc = self.machine._wait_hint_before(self, pc, thumb=True, kinds="all")
            if wait_pc is not None:
                self._ensure_wait_hook(wait_pc)
            self._enter_handler(number, pc)
            self.resume = self.pc | 1
            self.interrupts_taken += 1
            return
        raw_pc = self.resume if self.resume is not None else self.pc
        is_thumb = bool(raw_pc & 1) if self.resume is not None else bool(self.thumb)
        pc = raw_pc & ~1
        wait_pc = self.machine._wait_hint_before(self, pc, thumb=is_thumb, kinds="all")
        if wait_pc is not None:
            self._ensure_wait_hook(wait_pc)
        self._enter_exception(0x12, 0x18, pc + 4)
        self.resume = self.machine.vector_base + 0x18
        self.interrupts_taken += 1


class Machine:
    def __init__(self, cpu: str = "cortex-a7", cores: int = 1, name: str = ""):
        self.name = name
        self.bus = Bus()
        self.mapped: list[tuple[int, int, str]] = []
        self._mapped_ranges: list[tuple[int, int]] = []
        self._ram_views: list[tuple[int, int, mmap.mmap, int]] = []  # (base, end, buf, buf_off)
        self._buffers: list = []                 # keeps shared RAM alive
        self.symbols: dict[int, str] = {}
        self._hooks: dict[int, list[Callable[["Machine"], None]]] = {}
        self._core_id_regs: dict[int, int] = {}
        self._core_id_regs_fast: dict[int, int] = {}
        self._neon_words: dict[int, int] = {}
        self.skipped_sysreg: Counter[tuple[int, str]] = Counter()
        self.supervisor_calls: Counter[tuple[int, int]] = Counter()   # (svc number, r12)
        self.vector_base: int | None = None      # set to deliver exceptions to the guest
        self.time = 0                            # instructions executed, all cores
        self.tickers: list[Callable[["Machine"], None]] = []
        self.next_events: list[Callable[[], float | None]] = []
        self.skipped_time = 0                    # idle time skipped, in instructions
        self.last_turn = 0
        # core index -> pending interrupt (true, or the exception number on microcontroller cores)
        self.interrupt_source: Callable[[int], int | bool] | None = None
        self.interrupt_taken: Callable[[int, int], None] | None = None   # (core index, number)
        # When a core sits in a loop reading one unmodelled register, try values
        # until the loop exits, and remember what was made up.
        # Code ranges where a core only waits for work. A core found there gets
        # short turns, so busy cores get most of the host's time.
        self.idle_ranges: list[tuple[int, int]] = []
        self.idle_slice = 400
        self.auto_answer = False
        self.assumptions: dict[tuple[int, int], int] = {}     # (address, pc >> 8) -> value
        self._trials: dict[tuple[int, int], list[int]] = {}
        self.models: dict[str, Device] = {}      # named hardware models, see m11lab.soc
        self.log = None                          # firmware log capture, see m11lab.guestlog
        self.cores = [Core(self, i, cpu) for i in range(cores)]
        self.current = self.cores[0]
        self._idle_blocks: list[int | None] = [None] * cores
        self._idle_slices = 0
        self.last_busy = False
        self.map_ram(MICRO_RETURN_ADDRESS if self.current.micro else RETURN_ADDRESS, PAGE, "return trampoline")

    @property
    def idle_slice(self) -> int:
        return self._idle_slice

    @idle_slice.setter
    def idle_slice(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"idle_slice must be >= 1, got {value!r}")
        self._idle_slice = value

    @property
    def uc(self) -> Uc:
        return self.current.uc

    # ---- memory -----------------------------------------------------------
    def map_ram(self, base: int, size: int, name: str = "ram") -> None:
        start, end = base & ~(PAGE - 1), (base + size + PAGE - 1) & ~(PAGE - 1)
        length = end - start
        buffer = mmap.mmap(-1, length)
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
        for core in self.cores:
            core.uc.mem_map_ptr(start, length, UC_PROT_ALL, pointer)
        self._buffers.append((start, length, buffer, pointer))
        self.mapped.append((start, length, name))
        self._mapped_ranges.append((start, start + length))
        self._ram_views.append((start, start + length, buffer, 0))

    def map_shared(self, base: int, size: int, other: "Machine", other_base: int | None = None,
                   name: str = "shared") -> None:
        """Map memory that ``other`` already has, so both machines see the same bytes.
        ``other_base`` is where it sits in the other machine (default: same address)."""
        other_base = base if other_base is None else other_base
        if base % PAGE or other_base % PAGE or size <= 0 or size % PAGE:
            raise ValueError(f"shared mapping {base:#x}+{size:#x} -> {other_base:#x} must be non-empty and page-aligned")
        for start, length, buffer, pointer in other._buffers:
            if start <= other_base and other_base + size <= start + length:
                target_ptr = pointer + other_base - start
                for core in self.cores:
                    core.uc.mem_map_ptr(base, size, UC_PROT_ALL, target_ptr)
                self._buffers.append((base, size, buffer, target_ptr))
                self.mapped.append((base, size, name))
                self._mapped_ranges.append((base, base + size))
                buf_base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
                self._ram_views.append((base, base + size, buffer, target_ptr - buf_base_ptr))
                return
        raise ValueError(f"the other machine has no RAM covering {other_base:#x}+{size:#x}")

    def is_mapped(self, address: int) -> bool:
        for start, end in self._mapped_ranges:
            if start <= address < end:
                return True
        return False

    def load(self, base: int, data: bytes, name: str = "image") -> None:
        """Write ``data`` at ``base``, mapping RAM for it first if needed."""
        if not data:
            return
        start = base & ~(PAGE - 1)
        end = (base + len(data) + PAGE - 1) & ~(PAGE - 1)
        run_start: int | None = None
        for page in range(start, end, PAGE):
            if self.is_mapped(page):
                if run_start is not None:
                    self.map_ram(run_start, page - run_start, name)
                    run_start = None
            elif run_start is None:
                run_start = page
        if run_start is not None:
            self.map_ram(run_start, end - run_start, name)
        self.write(base, data)

    def read(self, address: int, size: int) -> bytes:
        if size > 0:
            end_addr = address + size
            for start, end, buf, buf_off in self._ram_views:
                if start <= address and end_addr <= end:
                    off = address - start + buf_off
                    return buf[off : off + size]
        return bytes(self.cores[0].uc.mem_read(address, size))

    def invalidate_code(self, address: int, size: int = 4) -> None:
        """Invalidate translation-block caches covering ``address .. address+size``."""
        if size <= 0:
            return
        end = address + size
        if self._core_id_regs_fast:
            # Drop fast-path MPIDR entries whose site or preceding word was overwritten.
            for site in _word_sites(self._core_id_regs_fast, address, end + 4):
                if address < site + 4 and end > site - 4:
                    del self._core_id_regs_fast[site]
        if self._core_id_regs:
            for site in _word_sites(self._core_id_regs, address, end):
                if address < site + 4 and end > site:
                    del self._core_id_regs[site]
        if self._neon_words:
            for site in _word_sites(self._neon_words, address, end):
                if address < site + 4 and end > site:
                    del self._neon_words[site]
        for core in self.cores:
            if core._in_emu:
                core._pending_tb_flushes.append((address, end))
            else:
                core.uc.ctl_remove_cache(address, end)

    def write(self, address: int, data: bytes, *, invalidate: bool = True) -> None:
        if not data:
            return
        raw = bytes(data)
        n = len(raw)
        end_addr = address + n
        written = False
        for start, end, buf, buf_off in self._ram_views:
            if start <= address and end_addr <= end:
                off = address - start + buf_off
                buf[off : off + n] = raw
                written = True
                break
        if not written:
            self.cores[0].uc.mem_write(address, raw)
        if invalidate:
            self.invalidate_code(address, n)

    def read_u32(self, address: int) -> int:
        end_addr = address + 4
        for start, end, buf, buf_off in self._ram_views:
            if start <= address and end_addr <= end:
                return struct.unpack_from("<I", buf, address - start + buf_off)[0]
        return int.from_bytes(self.read(address, 4), "little")

    def _read_u32_if_mapped(self, address: int) -> int | None:
        end_addr = address + 4
        for start, end, buf, buf_off in self._ram_views:
            if start <= address and end_addr <= end:
                return struct.unpack_from("<I", buf, address - start + buf_off)[0]
        if self.is_mapped(address) and self.is_mapped(end_addr - 1):
            return int.from_bytes(self.cores[0].uc.mem_read(address, 4), "little")
        return None

    def _read_u16_if_mapped(self, address: int) -> int | None:
        end_addr = address + 2
        for start, end, buf, buf_off in self._ram_views:
            if start <= address and end_addr <= end:
                return struct.unpack_from("<H", buf, address - start + buf_off)[0]
        if self.is_mapped(address) and self.is_mapped(end_addr - 1):
            return int.from_bytes(self.cores[0].uc.mem_read(address, 2), "little")
        return None

    def write_u32(self, address: int, value: int) -> None:
        self.write(address, (value & 0xFFFFFFFF).to_bytes(4, "little"))

    def read_cstring(self, address: int, limit: int = 512) -> str:
        if limit <= 0:
            return ""
        chunks: list[bytes] = []
        pos = address
        remaining = limit
        while remaining > 0 and self.is_mapped(pos):
            page_end = (pos & ~(PAGE - 1)) + PAGE
            step = min(remaining, page_end - pos)
            chunk = self.read(pos, step)
            nul = chunk.find(b"\0")
            if nul >= 0:
                chunks.append(chunk[:nul])
                break
            chunks.append(chunk)
            pos += step
            remaining -= step
        return b"".join(chunks).decode("utf-8", "replace")

    # ---- registers of the current core --------------------------------------
    def reg(self, name: str) -> int:
        return self.current.reg(name)

    def set_reg(self, name: str, value: int) -> None:
        self.current.set_reg(name, value)

    @property
    def pc(self) -> int:
        return self.current.pc

    # ---- hardware ---------------------------------------------------------
    def add_device(self, device: Device) -> Device:
        return self.bus.add(device)

    def answer(self, address: int, value: int, near: int) -> None:
        """Make reads of an unmodelled register return ``value`` when they come from
        code in the same 256-byte aligned block as ``near`` (a status poll, usually)."""
        self.bus.answers.setdefault(address, {})[near >> 8] = value

    def add_ticker(self, ticker: Callable[["Machine"], None],
                   next_event: Callable[[], float | None] | None = None) -> None:
        """Call ``ticker(machine)`` between slices, for timers and the like.

        ``next_event()`` may return how many instructions of time remain until
        the device next does something; when every core is idle the machine
        skips straight to the earliest such moment.
        """
        self.tickers.append(ticker)
        if next_event:
            self.next_events.append(next_event)

    def answer_core_id_reads(self, sites: list[int]) -> None:
        """Make ``mrc p15,0,Rt,c0,c0,5`` at each site return the reading core's id.

        Every Unicorn instance reports itself as core 0, so the firmware's
        "which core am I" reads are answered here instead. Replacing each site
        with an ARM permanently-undefined ``udf`` sentinel traps directly into
        ``UC_HOOK_INSN_INVALID`` with zero per-site ``UC_HOOK_CODE`` overhead.
        """
        new_sites: list[tuple[int, int]] = []
        seen_new: set[int] = set()
        for site in sites:
            if site in self._core_id_regs or site in seen_new:
                continue
            rt = (self.read_u32(site) >> 12) & 15
            new_sites.append((site, rt))
            seen_new.add(site)
        for site, _ in new_sites:
            self.write_u32(site, _UDF_MPIDR)
        for site, rt in new_sites:
            self._core_id_regs[site] = rt
            prev = self._read_u32_if_mapped(site - 4)
            if prev is None or (prev & 0x0FFFFFFF) not in (0x0320F001, 0x0320F002):
                self._core_id_regs_fast[site] = _REG_IDS[rt]

    def emulate_neon_vshl64(self, sites: list[int]) -> None:
        """Emulate ARM NEON 64-bit register shifts (``vshl.{u,s}64``) in Python.

        Unicorn's AArch64 TCG backend raises SIGILL on 64-bit NEON register
        shifts. Replacing each site with an ARM ``udf`` sentinel prevents TCG
        from ever translating the broken opcode and traps via
        ``UC_HOOK_INSN_INVALID`` with zero per-site ``UC_HOOK_CODE`` overhead.
        """
        new_sites: list[tuple[int, int]] = []
        seen_new: set[int] = set()
        for site in sites:
            if site in self._neon_words or site in seen_new:
                continue
            new_sites.append((site, self.read_u32(site)))
            seen_new.add(site)
        for site, _ in new_sites:
            self.write_u32(site, _UDF_NEON_VSHL64)
        for site, word in new_sites:
            self._neon_words[site] = word

    @staticmethod
    def _exec_neon_vshl64(uc, word: int) -> None:
        unsigned = bool((word >> 24) & 1)
        quad = bool((word >> 6) & 1)
        vd = ((word >> 22) & 1) << 4 | ((word >> 12) & 0xF)
        vn = ((word >> 7) & 1) << 4 | ((word >> 16) & 0xF)
        vm = ((word >> 5) & 1) << 4 | (word & 0xF)
        if quad:
            vd &= 0x1E
            vn &= 0x1E
            vm &= 0x1E
        for lane in range(2 if quad else 1):
            value = uc.reg_read(A.UC_ARM_REG_D0 + vm + lane)
            shift = uc.reg_read(A.UC_ARM_REG_D0 + vn + lane) & 0xFF
            if shift >= 128:
                shift -= 256
            if shift >= 0:
                result = (value << shift) & 0xFFFFFFFFFFFFFFFF if shift < 64 else 0
            else:
                rshift = -shift
                if unsigned:
                    result = (value >> rshift) if rshift < 64 else 0
                else:
                    signed = value - (1 << 64) if value >> 63 else value
                    result = (signed >> min(rshift, 63)) & 0xFFFFFFFFFFFFFFFF
            uc.reg_write(A.UC_ARM_REG_D0 + vd + lane, result)

    def watch(self, address: int, size: int, handler: Callable[["Machine", int, int, int, bool], None],
              *, reads: bool = False) -> None:
        """Call ``handler(machine, address, size, value, is_write)`` when any core
        writes (and optionally reads) RAM in ``address .. address+size``."""
        if size <= 0:
            raise ValueError("watch size must be positive")
        def on_access(uc, access, where, width, value, core):
            self.current = core
            is_write = access == UC_MEM_WRITE
            handler(self, where, width, value & ((1 << 8 * width) - 1) if is_write else 0, is_write)
        kinds = UC_HOOK_MEM_WRITE | (UC_HOOK_MEM_READ if reads else 0)
        for core in self.cores:
            core.uc.hook_add(kinds, on_access, core, address, address + size - 1)

    def trace(self, depth: int = 64) -> None:
        """Remember the last ``depth`` code blocks each core ran (slower)."""
        for core in self.cores:
            core.history = deque(maxlen=depth)
            core.uc.hook_add(UC_HOOK_BLOCK, lambda uc, address, size, c: c.history.append(address), core)

    def describe(self, core: Core | None = None) -> str:
        """Registers of a core, for reports."""
        core = core or self.current
        names = [f"r{i}" for i in range(13)] + ["sp", "lr", "pc", "cpsr"]
        parts = [f"{n}={core.reg(n):08x}" for n in names]
        return "\n".join("   " + "  ".join(parts[i:i + 6]) for i in range(0, len(parts), 6))

    # ---- control ----------------------------------------------------------
    def on(self, address: int, handler: Callable[["Machine"], None], name: str = "",
           *, replace: bool = False) -> None:
        """Run ``handler(machine)`` whenever any core reaches ``address``.

        It runs before the instruction there, so if it calls ``machine.stop()`` every time,
        the next run stops at the same place again.

        The handler may call ``machine.ret(value)`` to skip the firmware's own
        function body, or just observe and return to let it run.
        ``machine.current`` is the core that got there. Multiple handlers can
        be attached to one address unless ``replace=True`` is passed.
        """
        address &= ~1
        if name:
            self.symbols[address] = name
        first = address not in self._hooks
        if replace:
            self._hooks[address] = [handler]
        else:
            self._hooks.setdefault(address, []).append(handler)
        if first:
            for core in self.cores:
                core.hook_code(address, self._on_code, core)
            self.invalidate_code(address, 4)

    def _on_code(self, uc, address, size, core: Core):
        handlers = self._hooks.get(address)
        if not handlers:
            return
        self.current = core
        start_pc, start_thumb = core.pc, core.thumb
        for handler in list(handlers):
            handler(self)
            if (core.stop_reason is not None or core.halted
                    or core.pc != start_pc or core.thumb != start_thumb):
                break

    def ret(self, value: int | None = None) -> None:
        """Return from the current function, optionally with a result in r0."""
        lr = self.reg("lr")
        if self.current.micro:
            if (lr & 0xFFFFFFF0) == 0xFFFFFFF0 and self.current.handler_depth > 0:
                self.current._leave_handler(lr)
            else:
                self.set_reg("pc", lr)
        else:
            cpsr = self.reg("cpsr")
            self.set_reg("pc", lr)
            self.set_reg("cpsr", (cpsr | 0x20) if lr & 1 else (cpsr & ~0x20))
        if value is not None:
            self.set_reg("r0", value)

    def stop(self, reason: str = "stopped") -> None:
        self.current.stop_reason = reason
        self.current.uc.emu_stop()

    def arg(self, index: int) -> int:
        """Argument ``index`` of the function being entered (AAPCS)."""
        if index < 4:
            return self.reg(f"r{index}")
        return self.read_u32(self.reg("sp") + 4 * (index - 4))

    def _wait_hint_before(self, core: Core, pc: int, *, thumb: bool, kinds: str = "all") -> int | None:
        """If the instruction immediately before ``pc`` is a matching wait hint, return its address."""
        if thumb:
            hint16 = self._read_u16_if_mapped(pc - 2)
            if hint16 is not None:
                if kinds in ("all", "invalid") and hint16 in (0xBF10, 0xBF20):
                    return pc - 2
                if kinds in ("all", "wfi") and hint16 == 0xBF30:
                    return pc - 2
            word = self._read_u32_if_mapped(pc - 4)
            if word is not None and (word & 0xFFFF) == 0xF3AF:
                hw2 = word >> 16
                if kinds in ("all", "invalid") and hw2 in (0x8001, 0x8002):
                    return pc - 4
                if kinds in ("all", "wfi") and hw2 == 0x8003:
                    return pc - 4
            return None
        word = self._read_u32_if_mapped(pc - 4)
        if word is not None:
            op = word & 0x0FFFFFFF
            if kinds in ("all", "invalid") and op in (0x0320F001, 0x0320F002):
                return pc - 4
            if kinds in ("all", "wfi") and op == 0x0320F003:
                return pc - 4
        return None

    def _slice(self, core: Core, start: int, until: int, budget: int) -> str | None:
        """Run one core for up to ``budget`` instructions. Returns a fault text or None."""
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError(f"slice budget must be >= 1, got {budget!r}")
        self.current = core
        core.stop_reason = None
        core.waiting = False
        s = start & ~1
        core._slice_start_pc = s
        core._exc_return_pc = None
        core._wait_hits.clear()
        start_thumb = bool(core.micro or (start & 1))
        wait_pc = self._wait_hint_before(core, s, thumb=start_thumb, kinds="all")
        if wait_pc is not None:
            core._ensure_wait_hook(wait_pc)
        if core._pending_tb_flushes:
            for start_a, end_a in core._pending_tb_flushes:
                core.uc.ctl_remove_cache(start_a, end_a)
            core._pending_tb_flushes.clear()
        core._in_emu = True
        emu_until = until if until else 0xFFFFFFFF
        gate = core._gate
        if gate is not None:
            gate.executed, gate.budget = 0, budget
        try:
            core.uc.emu_start(start | 1 if core.micro else start, emu_until,
                              count=budget if gate is None else 0)
        except UcError as error:
            return core.stop_reason or str(error)
        finally:
            core._in_emu = False
        end_pc = core._read_u32_reg(_REG_PC)
        end_thumb = 1 if core.micro else ((core._read_u32_reg(_REG_CPSR) >> 5) & 1)
        clean_pc = end_pc & ~1 if end_thumb else end_pc
        if core.stop_reason is None and not core.waiting:
            wait_pc = self._wait_hint_before(core, clean_pc, thumb=bool(end_thumb), kinds="wfi")
            if wait_pc is not None and core._wait_hint_executed(clean_pc, wait_pc):
                core.waiting = True                  # WFI halts the CPU without a callback
                core.waits += 1
                if core.micro:
                    core.sleeping = True
        if core.waiting:
            hit_pc = self._wait_hint_before(core, clean_pc, thumb=bool(end_thumb), kinds="all")
            if hit_pc is not None:
                core._ensure_wait_hook(hit_pc)
        # Unicorn does not report how many instructions ran. A turn that ended in
        # a wait hint is counted as a short one; any other as the full budget.
        ran = min(budget, 64) if core.waiting else budget
        core.executed += ran
        self.time += ran
        self.last_turn = ran
        core._last_pc = end_pc
        core.resume = end_pc | end_thumb
        return None

    def run(self, start: int, *, until: int = 0, max_instructions: int = 1_000_000,
            slice_size: int = 50_000, hot_loop_slices: int = 40) -> RunResult:
        """Execute the current core from ``start``. Stops at ``until``, on a fault,
        when the budget runs out, or when the program counter stays in one small
        area for ``hot_loop_slices`` slices in a row (usually a wait on hardware)."""
        if isinstance(slice_size, bool) or not isinstance(slice_size, int) or slice_size < 1:
            raise ValueError(f"slice_size must be >= 1, got {slice_size!r}")
        core = self.current
        pc, executed = start, 0
        samples: Counter[int] = Counter()
        stuck_block, stuck = None, 0
        until &= ~1
        while executed < max_instructions:
            budget = min(slice_size, max_instructions - executed)
            fault = self._slice(core, pc, until, budget)
            if fault:
                return RunResult("fault", core.pc, executed, fault, samples.most_common(8), core.index)
            executed += self.last_turn
            here = core.pc
            if core.stop_reason:
                return RunResult("stopped", here, executed, core.stop_reason,
                                 samples.most_common(8), core.index)
            if until and here == until:
                return RunResult("returned", here, executed, "", samples.most_common(8), core.index)
            samples[here] += 1
            block = here >> 8
            stuck = stuck + 1 if block == stuck_block else 1
            stuck_block = block
            if hot_loop_slices and stuck >= hot_loop_slices:
                return RunResult("hot loop", here, executed,
                                 f"program counter stayed near {here:#010x}",
                                 samples.most_common(8), core.index)
            pc = core.resume
        return RunResult("budget", core.pc, executed, "", samples.most_common(8), core.index)

    def _hardware_wait(self, core: Core, here: int, poll_slices: int) -> str | None:
        """Called after a slice to detect a core stuck polling one unmodelled
        register. Returns a description if no (further) answer can be tried."""
        recent_sites = self.bus.recent_sites
        if not recent_sites:
            core.poll = None
            return None
        polled = recent_sites.most_common(1)
        if not polled or polled[0][1] < 50:
            core.poll = None
            return None
        key = polled[0][0]
        core.poll = (key, core.poll[1] + 1) if core.poll and core.poll[0] == key else (key, 1)
        if core.poll[1] < poll_slices:
            return None
        core.poll = None
        address, block = key
        _, name = self.bus.lookup(address)
        text = (f"core {core.index} near {here:#010x} keeps reading {address:#010x} ({name}), "
                f"which reads {self.bus.unknown.read(address, 4):#x}")
        if not self.auto_answer:
            return text
        if key not in self._trials:
            stored = self.bus.unknown.read(address, 4)
            candidates = [0xFFFFFFFF, 0] + [stored ^ 1 << b for b in range(32)]
            self._trials[key] = list(dict.fromkeys(v for v in candidates if v != stored))
        if not self._trials[key]:
            self._trials.pop(key, None)
            self.bus.answers.get(address, {}).pop(block, None)
            self.assumptions.pop(key, None)
            return text + "; no single-register answer gets it out of the loop"
        value = self._trials[key].pop(0)
        self.bus.answers.setdefault(address, {})[block] = value
        self.assumptions[key] = value
        return None

    def run_all(self, entry: int | None = None, *, max_instructions: int = 10_000_000,
                slice_size: int = 20_000, waiting_rounds: int = 200, poll_slices: int = 3,
                until_time: int | None = None) -> RunResult:
        """Take turns between all cores. ``entry`` starts every core there;
        without it, cores continue from where they were.

        Stops when the total budget runs out, when a core faults, when a core
        spends ``poll_slices`` turns in a row reading one unmodelled register
        ("waiting on hardware"; with ``auto_answer`` set, values are tried first),
        when no core has left its current small area of code for
        ``waiting_rounds`` rounds and no interrupt was delivered ("all waiting"),
        or when ``machine.time`` reaches ``until_time`` ("time").
        """
        if isinstance(slice_size, bool) or not isinstance(slice_size, int) or slice_size < 1:
            raise ValueError(f"slice_size must be >= 1, got {slice_size!r}")
        if isinstance(self.idle_slice, bool) or not isinstance(self.idle_slice, int) or self.idle_slice < 1:
            raise ValueError(f"idle_slice must be >= 1, got {self.idle_slice!r}")
        for core in self.cores:
            core.stop_reason = None
            if entry is not None:
                core.resume, core.halted, core.sleeping = entry, False, False
        if entry is not None:
            self._idle_blocks = [None] * len(self.cores)
            self._idle_slices = 0
        self.last_busy = False
        spent, quiet = 0, 0
        skipped = 0
        zero_exec_skipped = 0
        zero_exec_turns = 0
        cores = self.cores
        last_blocks: list[int | None] = [None] * len(cores)
        bus_recent = self.bus.recent
        bus_recent_sites = self.bus.recent_sites
        while spent < max_instructions:
            if until_time is not None and self.time >= until_time:
                return RunResult("time", cores[0].pc, spent)
            moved = busy = ran_any = False
            idle_ranges = self.idle_ranges
            irq_src = self.interrupt_source
            vbase = self.vector_base
            has_irq_src = irq_src is not None and vbase is not None
            idle_slice = self._idle_slice
            auto_answer = self.auto_answer
            for core in cores:
                if spent >= max_instructions:
                    break
                if core.halted or core.resume is None:
                    continue
                if has_irq_src:
                    pending = irq_src(core.index)
                    if pending:
                        core.sleeping = False
                        if not core.irq_masked:
                            self.current = core
                            core.take_interrupt(int(pending))
                            if self.interrupt_taken:
                                self.interrupt_taken(core.index, int(pending))
                            moved = True
                            self.last_busy = True
                            self._idle_slices = 0
                if core.sleeping:
                    continue
                ran_any = True
                if bus_recent:
                    bus_recent.clear()
                if bus_recent_sites:
                    bus_recent_sites.clear()
                resume_pc = core.resume & ~1
                idle = False
                for lo, hi in idle_ranges:
                    if lo <= resume_pc < hi:
                        idle = True
                        break
                rem = max_instructions - spent
                base_turn = idle_slice if idle else slice_size
                turn = base_turn if base_turn < rem else rem
                fault = self._slice(core, core.resume, 0, turn)
                spent += turn if fault else self.last_turn
                busy = busy or not (idle or core.waiting)
                if fault or core.stop_reason:
                    if fault:
                        core.halted = True
                    return RunResult("fault" if fault else "stopped", core.pc, spent,
                                     fault or core.stop_reason, core.samples.most_common(6), core.index)
                here = core._last_pc
                core.samples[here] += 1
                here_blk = here >> 8
                if here_blk != last_blocks[core.index]:
                    last_blocks[core.index] = here_blk
                    moved = True
                if bus_recent_sites:
                    trials_before = sum(len(v) for v in self._trials.values()) if auto_answer else 0
                    waiting = self._hardware_wait(core, here, poll_slices)
                    if waiting:
                        return RunResult("waiting on hardware", here, spent, waiting,
                                         core.samples.most_common(6), core.index)
                    if auto_answer and sum(len(v) for v in self._trials.values()) != trials_before:
                        moved = True
                elif core.poll is not None:
                    core.poll = None
            if busy:
                self.last_busy = True
                self._idle_slices = 0
            else:
                idle_moved = False
                for core in cores:
                    if core.halted or core.sleeping or core.resume is None:
                        continue
                    blk = core.pc >> 8
                    if blk != self._idle_blocks[core.index]:
                        self._idle_blocks[core.index] = blk
                        rpc = core.resume & ~1
                        in_idle = False
                        for lo, hi in idle_ranges:
                            if lo <= rpc < hi:
                                in_idle = True
                                break
                        if not in_idle:
                            idle_moved = True
                if idle_moved:
                    self._idle_slices = 0
                else:
                    self._idle_slices += 1
            owed = False
            if has_irq_src:
                for c in cores:
                    if not c.halted and c.resume is not None and irq_src(c.index):
                        owed = True
                        break
            skip = 0
            if not busy and not owed:
                min_wait: float | None = None
                for event in self.next_events:
                    w = event()
                    if w is not None and (min_wait is None or w < min_wait):
                        min_wait = w
                if min_wait is not None and min_wait >= 0:
                    skip = max(1, int(min_wait) + 1)
                    if until_time is not None:
                        skip = min(skip, max(0, until_time - self.time))
                    self.time += skip
                    self.skipped_time += skip
                elif until_time is not None:
                    all_inactive = True
                    for c in cores:
                        if not (c.sleeping or c.halted or c.resume is None):
                            all_inactive = False
                            break
                    if all_inactive:
                        skip = max(0, until_time - self.time)
                        self.time += skip
                        self.skipped_time += skip
            skipped += skip
            for ticker in self.tickers:
                ticker(self)
                if self.current.stop_reason:
                    c = self.current
                    reason = c.stop_reason
                    c.stop_reason = None
                    return RunResult("stopped", c.pc, spent, reason,
                                     c.samples.most_common(6), c.index)
            quiet = 0 if moved else quiet + 1
            if waiting_rounds and quiet >= waiting_rounds:
                where = ", ".join(f"core {c.index} at {c.pc:#010x}" for c in cores)
                return RunResult("all waiting", cores[0].pc, spent, where)
            if until_time is not None and self.time >= until_time:
                return RunResult("time", cores[0].pc, spent)
            if not ran_any and not moved:
                zero_exec_skipped += skip
                zero_exec_turns += 1
                wake_pending = False
                if self.interrupt_source is not None and self.vector_base is not None:
                    src = self.interrupt_source
                    for c in cores:
                        if not c.halted and c.resume is not None and src(c.index):
                            wake_pending = True
                            break
                if not wake_pending:
                    if waiting_rounds == 0 and skip == 0:
                        where = ", ".join(f"core {c.index} at {c.pc:#010x}" for c in cores)
                        return RunResult("all waiting", cores[0].pc, spent, where)
                    if (
                        (until_time is None and spent + skipped >= max_instructions)
                        or spent + zero_exec_skipped >= max_instructions
                        or zero_exec_turns >= 10_000
                    ):
                        return RunResult("budget", cores[0].pc, spent, "virtual time budget exhausted")
            else:
                zero_exec_skipped = 0
                zero_exec_turns = 0
        return RunResult("budget", cores[0].pc, spent)

    def call(self, address: int, *args: int, stack_top: int | None = None,
             max_instructions: int = 5_000_000) -> tuple[int, RunResult]:
        """Call a firmware function on the current core; returns (r0, result).

        This uses the core's registers and does not put them back, so a program
        paused on that core cannot be continued afterwards.
        """
        if stack_top is None:
            stack_top = self._default_stack()
        extra = args[4:]
        sp = (stack_top - 4 * len(extra)) & ~7
        for i, value in enumerate(extra):
            self.write_u32(sp + 4 * i, value)
        for i, value in enumerate(args[:4]):
            self.set_reg(f"r{i}", value)
        self.set_reg("sp", sp)
        ret_addr = MICRO_RETURN_ADDRESS if self.current.micro else RETURN_ADDRESS
        if not self.is_mapped(ret_addr):
            self.map_ram(ret_addr, PAGE, "return trampoline")
        self.set_reg("lr", ret_addr | 1 if self.current.micro else ret_addr)
        result = self.run(address, until=ret_addr, max_instructions=max_instructions,
                          hot_loop_slices=0)
        return self.reg("r0"), result

    def _default_stack(self) -> int:
        base, size = 0xFFE00000, 0x100000
        if not self.is_mapped(base):
            self.map_ram(base, size, "call stack")
        return base + size - 0x100

    # ---- reporting --------------------------------------------------------
    def io_report(self) -> list[tuple[str, int, int]]:
        """(region name, access count, first program counter), busiest first."""
        return [(name, count, self.bus.first_pc[name])
                for name, count in self.bus.counts.most_common()]
