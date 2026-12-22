# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Load a Leica ``.FW`` file and build a machine from it.

Known firmware files are listed in ``PROFILES`` by SHA-256. A profile records
only identities and addresses, never firmware content. Add an entry to support
another model or version.
"""
from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

from . import devicetree, isp_mmio, soc, storage
from .container import Header, decompress, parse_header
from .guestlog import LogCapture
from .image import Image, ImageError
from .machine import Machine

TYPE_BOOTLOADER = 0x01000001
TYPE_RTOS = 0x01010001
TYPE_CM0 = 0x01050001
TYPE_LINUX = 0x01060001
TYPE_INITRAMFS = 0x01060002

# 3-byte anchor for ARM NEON vshl.{u,s}64 (word & 0xFEB00F10 == 0xF2300400):
# byte 1 in {?4}, byte 2 in {0x30..0x3F, 0x70..0x7F}, byte 3 in {0xF2, 0xF3}.
# Non-overlapping with any 4-byte-aligned match at 4*k+1 because byte 3 ({0xF2,0xF3})
# is disjoint from byte 1 ({?4}) and byte 2 ({3?,7?}).
_NEON_VSHL64_RE = re.compile(
    b"[\x04\x14\x24\x34\x44\x54\x64\x74\x84\x94\xa4\xb4\xc4\xd4\xe4\xf4]"
    b"[\x30-\x3f\x70-\x7f][\xf2\xf3]"
)


@dataclass(frozen=True)
class Profile:
    name: str
    sha256: str
    rtos_base: int = 0x41000000
    bootloader_base: int = 0x40000000
    bootloader_load: int = 0                  # bootloader's eMMC image loader (runs on core 3)
    bootloader_linux_jump: int = 0            # where core 3 jumps to Linux after releasing cores 0..2
    bootloader_answers: tuple[tuple[int, int, int], ...] = ()
    ram: tuple[tuple[int, int, str], ...] = (
        (0x40000000, 0x40000000, "ddr"),
        (0x80000000, 0x7FE00000, "ddr-high"),          # upper DRAM pools (MEM allocations)
        (0x01000000, 0x10000, "low shared RAM"),       # holds the words the cores signal through
        (0x31000000, 0x20000, "on-chip RAM"),          # "ocmcram" in the device tree
    )
    verified: str = ""                # what has been checked for this profile
    idle_loops: tuple[tuple[int, int], ...] = ()   # code where a core only waits for a task
    log_function: int = 0             # log(level, format, ...) in the main RTOS, if known
    # Assumed answers for registers of hardware nobody models yet:
    # (register address, address of the code that polls it, value to read).
    answers: tuple[tuple[int, int, int], ...] = ()
    # The boot/power controller (a Cortex-M0 program in the same package).
    controller_base: int = 0                  # where its image is loaded; 0 = not known
    controller_ram: tuple[int, int] = (0x3FFE0000, 0x20000)
    # Memory the controller shares with the main cores: (its address, size, main address, name).
    controller_shared: tuple[tuple[int, int, int, str], ...] = ()
    controller_load: int = 0                  # its "load the next boot stage from eMMC" function
    controller_uart: int = 0
    controller_answers: tuple[tuple[int, int, int], ...] = ()   # like ``answers``, for the controller
    controller_core_reset: int = 0            # register the controller writes to start the main cores
    controller_core_reset_mask: int = 0xFFFFFFFF
    controller_idle_loops: tuple[tuple[int, int], ...] = ()   # its "wait for the tick counter" loops
    # The mailbox unit both processors use: its address on each side, the main
    # interrupt number of interface 0, and the controller's interrupt per interface.
    mailbox_main: int = 0
    mailbox_controller: int = 0
    mailbox_main_irq0: int = 0
    mailbox_controller_irqs: tuple[tuple[int, int], ...] = ()
    pmc_adc_main: int = 0
    pmc_adc_main_irq: int = 0
    pmc_adc_controller: int = 0
    pmc_adc_controller_irq: int = 0
    pmc_uart_main: int = 0
    pmc_uart_rx_irq: int = 0
    uart_printer_enable: int = 0              # SimpleUart printer enabled byte in hsk_debug
    spin_delays: tuple[int, ...] = ()         # pure CPU countdown loops (subs r0,#1; bne .; bx lr)
    mwem: dict[str, int] = field(default_factory=dict)  # MWEM eMMC middleware hooks for virtual eMMC
    mwsdio1: dict[str, int] = field(default_factory=dict)  # MWSDIO1 external SD card hooks
    symbols: dict[int, str] = field(default_factory=dict)


PROFILES = {p.sha256: p for p in (
    Profile(
        name="Leica M11 2.6.4",
        sha256="6c14c9ed8288c20ad38ba70c58495e3c99c745ec04e824a4c51fb04b0e21a91b",
        verified="container, table and all 89 component checksums; boots controller, bootloader and main RTOS to RUN",
        bootloader_load=0x40000D20,
        bootloader_linux_jump=0x40000248,
        bootloader_answers=((0x1DFF4000, 0x40001500, 1),),   # boot mode pin: eMMC boot
        idle_loops=(
            (0x41498254, 0x4149827C),         # the kernel's "no task ready" loop
            (0x4133E818, 0x4133E820),         # usermain's permanent WFE loop after boot
        ),
        log_function=0x4111EA48,
        controller_base=0x3FFE0300,
        controller_shared=(
            (0x20000000, 0x10000, 0x01000000, "low shared RAM"),
            (0x31000000, 0x20000, 0x31000000, "on-chip RAM"),
            (0x60000000, 0x20000000, 0x40000000, "main memory"),
        ),
        controller_load=0x3FFE378C,
        controller_uart=0x4DE00000,
        controller_answers=((0x4DFFF00C, 0x3FFE0C00, 0xFFFFFFFF),),   # clock block reports "stable"
        controller_core_reset=0x4D021090,
        controller_idle_loops=(
            (0x3FFE09DE, 0x3FFE09E4),         # delay loop: waits for the tick count
            (0x3FFE1C38, 0x3FFE1C50),         # wait for CA7 IPCU sync marker
            (0x3FFE7490, 0x3FFE74A0),         # read IPCU sync marker helper
        ),
        mailbox_main=0x1C252000,
        mailbox_controller=0x4C252000,
        mailbox_main_irq0=70,                 # device tree: unit 1 starts at shared interrupt 38
        mailbox_controller_irqs=((14, 29), (15, 30)),
        pmc_adc_main=0x1DFF5000,
        pmc_adc_main_irq=112,
        pmc_adc_controller=0x4DFF5000,
        pmc_adc_controller_irq=10,
        pmc_uart_main=0x1DE00000,
        pmc_uart_rx_irq=107,
        uart_printer_enable=0x43323109,
        spin_delays=(0x4100F4BC, 0x4100F4C8),
        mwem={
            "state": 0x4344B500,
            "info": 0x4344BB40,
            "cur_part": 0x4344BB6C,
            "drv_init": 0x413EFCD8,
            "init_global": 0x41406340,
            "get_ext_csd_hw": 0x41400748,
            "switch_hw": 0x41400DE0,
            "set_ext_csd": 0x41406244,
            "read_inner": 0x414053B8,
            "write_inner": 0x4140582C,
        },
        mwsdio1={
            "info": 0x4345D044,
            "max_lba": 0x433D70BC,
            "init": 0x41442F10,
            "card_check": 0x4143C67C,
            "read": 0x4143E5C8,
            "write": 0x4143EA64,
            "phy_format": 0x41440AA4,
        },
        controller_core_reset_mask=0xF00,     # it writes 0x3f early on and 0xf3f to start the main cores
        # Found with `boot --auto-answer` on 2026-12-15. Seven blocks are reset and
        # then polled until bit 0 of their +0x38 register is set; one more is
        # polled at +0x364. What these blocks are is not established.
        answers=tuple((base + 0x38, 0x4154EA84, 0xFFFFFFFF) for base in (
            0x28000000, 0x28400000, 0x28500000, 0x28810000, 0x28814000, 0x28818000, 0x2881C000,
        )) + (
            (0x28828364, 0x4160D800, 0xFFFFFFFF),
            (0x28828364, 0x4160DA00, 0xFFFFFFFF),
            (0x28848364, 0x4160D800, 0xFFFFFFFF),
            (0x28848364, 0x4160DA00, 0xFFFFFFFF),
        ),
    ),
)}


class Firmware:
    _rtos_cache: bytes | None = None
    _bootloader_cache: bytes | None = None
    _dt_regions_cache: list | None = None
    _rtos_core_id_cache: tuple[int, bytes, list[int]] | None = None
    _rtos_neon_cache: tuple[int, bytes, list[int]] | None = None

    def __init__(self, path: str | Path, *, verify: bool = True):
        """Open a ``.FW`` file. Damaged components raise unless ``verify`` is False."""
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.header: Header = parse_header(raw)
        self.image = Image(decompress(raw))
        if verify:
            bad = self.image.verify()
            if bad or not self.image.table_md5_ok():
                what = "the component table" if not bad else "component " + ", ".join(map(str, bad[:8]))
                raise ImageError(f"{self.path.name} is damaged: wrong checksum for {what}")
        self.profile: Profile | None = PROFILES.get(self.sha256)
        self._rtos_cache = None
        self._bootloader_cache = None
        self._dt_regions_cache = None
        self._rtos_core_id_cache = None
        self._rtos_neon_cache = None

    @property
    def rtos(self) -> bytes:
        if self._rtos_cache is None:
            self._rtos_cache = self.image.read(self.image.find(type=TYPE_RTOS))
        return self._rtos_cache

    @property
    def bootloader(self) -> bytes:
        if self._bootloader_cache is None:
            self._bootloader_cache = self.image.read(self.image.find(type=TYPE_BOOTLOADER))
        return self._bootloader_cache

    def device_tree(self) -> devicetree.Node:
        linux = self.image.read(self.image.find(type=TYPE_LINUX))
        blobs = devicetree.find_blobs(linux)
        if not blobs:
            raise ValueError("no device tree found in the Linux component")
        offset, size = blobs[-1]
        return devicetree.parse(linux[offset:offset + size])

    def _hardware_regions(self) -> list:
        cached = getattr(self, "_dt_regions_cache", None)
        if cached is None:
            cached = devicetree.regions(self.device_tree())
            self._dt_regions_cache = cached
        return cached

    def find_words(self, value: int, mask: int = 0xFFFFFFFF, base: int | None = None) -> list[int]:
        """Addresses in the main RTOS of 32-bit words equal to ``value`` under ``mask``.

        Handy for locating every use of one instruction encoding.
        """
        if base is None:
            base = self.profile.rtos_base if self.profile else 0x41000000
        rtos = self.rtos
        words = struct.unpack_from(f"<{len(rtos) // 4}I", rtos, 0)
        return [base + 4 * i for i, word in enumerate(words) if word & mask == value]

    def core_id_read_sites(self, base: int, data: bytes | None = None) -> list[int]:
        """Addresses in ``data`` (default: the main RTOS) of ``mrc p15,0,Rt,c0,c0,5`` (read MPIDR)."""
        buf = self.rtos if data is None else data
        cache = getattr(self, "_rtos_core_id_cache", None)
        if data is None and cache is not None and cache[0] == base and cache[1] is buf:
            return list(cache[2])
        # word & 0xFFFF0FFF == 0xEE100FB0 -> LE bytes [0xB0, ?F, 0x10, 0xEE]
        n = len(buf) & ~3
        sites: list[int] = []
        find = buf.find
        pos = 2
        while pos < n:
            idx = find(b"\x10\xee", pos)
            if idx < 0 or idx >= n:
                break
            if (idx & 3) == 2 and buf[idx - 2] == 0xB0 and (buf[idx - 1] & 0x0F) == 0x0F:
                sites.append(base + idx - 2)
            pos = idx + 1
        if data is None:
            self._rtos_core_id_cache = (base, buf, sites)
            return list(sites)
        return sites

    def neon_vshl64_sites(self, base: int) -> list[int]:
        """Addresses in the main RTOS of 64-bit NEON ``vshl.{u,s}64`` (register)."""
        rtos = self.rtos
        cache = getattr(self, "_rtos_neon_cache", None)
        if cache is not None and cache[0] == base and cache[1] is rtos:
            return list(cache[2])
        n = len(rtos) & ~3
        sites: list[int] = []
        unpack_u32 = struct.Struct("<I").unpack_from
        for m in _NEON_VSHL64_RE.finditer(rtos, 1, n):
            idx = m.start()
            if (idx & 3) != 1:
                continue
            off = idx - 1
            if (rtos[off] & 0x10) == 0:
                word = unpack_u32(rtos, off)[0]
                if not ((word & 0x40) and (word & 0x00011001)):
                    sites.append(base + off)
        self._rtos_neon_cache = (base, rtos, sites)
        return list(sites)

    def machine(self, *, cores: int | None = None, label_hardware: bool = True, models: bool = True,
                bootloader: bool = False) -> Machine:
        """A machine with RAM mapped, the main RTOS loaded and hardware regions named.

        The main RTOS starts three cores (the fourth runs Linux), so three is the
        default; with ``bootloader=True``, four cores start at the bootloader
        (0x40000000), core 3 sets up the shared flags and releases cores 0..2
        into the RTOS, then parks at the Linux jump. With more than one core,
        the firmware's "which core am I" reads are answered per core. ``models``
        adds the interrupt controller, timers, serial ports, SPI and PMC ADC
        from ``m11lab.soc``; they end up in ``machine.models``.
        """
        profile = self.profile or Profile(name="unknown firmware", sha256=self.sha256)
        if cores is None:
            cores = 4 if bootloader else 3
        if cores < 1:
            raise ValueError(f"cores must be at least 1, got {cores}")
        if bootloader and cores < 4:
            raise ValueError("bootloader runs on core 3 and needs 4 cores")
        machine = Machine(cores=cores, name="main")
        for base, size, name in profile.ram:
            machine.map_ram(base, size, name)
        machine.load(profile.rtos_base, self.rtos, "main RTOS")
        machine.vector_base = profile.bootloader_base if bootloader else profile.rtos_base
        machine.entry = profile.bootloader_base if bootloader else profile.rtos_base
        machine.symbols.update(profile.symbols)
        machine.idle_ranges = list(profile.idle_loops)
        for address, near, value in profile.answers:
            machine.answer(address, value, near)
        machine.log = LogCapture(machine, profile.log_function) if profile.log_function else None
        mpidr_sites = self.core_id_read_sites(profile.rtos_base) if cores > 1 else []
        if bootloader:
            bl = self.bootloader
            machine.load(profile.bootloader_base, bl, "bootloader")
            mpidr_sites.extend(self.core_id_read_sites(profile.bootloader_base, bl))
            for address, near, value in profile.bootloader_answers:
                machine.answer(address, value, near)
            def enter_rtos(m):
                m.vector_base = profile.rtos_base
            machine.on(profile.rtos_base, enter_rtos,
                       "" if profile.rtos_base in machine.symbols else "rtos_entry")
            if profile.bootloader_load:
                def bl_loaded(m):
                    m.write_u32(0x0100FFFC, 3)                  # __ld_bootstrap_partition
                    m.write_u32(0x40008F44, profile.rtos_base)  # RTOS entry for cores 0..2
                    m.write_u32(0x40008F48, 0)                  # Linux entry (core 3 parks)
                    m.write_u32(0x40008F28, 0xD1C3B5A7)         # release cores 0..2
                    m.ret(0)
                machine.on(profile.bootloader_load, bl_loaded, "bootloader_load_images")
            if profile.bootloader_linux_jump:
                def park_linux_core(m):
                    if m.current.index == 3:
                        m.current.halted = True
                        m.current.uc.emu_stop()
                machine.on(profile.bootloader_linux_jump, park_linux_core, "bootloader_jump_linux")
        if mpidr_sites:
            machine.answer_core_id_reads(mpidr_sites)
        machine.emulate_neon_vshl64(self.neon_vshl64_sites(profile.rtos_base))
        for addr in profile.spin_delays:
            sym = f"spin_delay_{addr:x}"
            if (
                machine.read_u32(addr) == 0xE2500001
                and machine.read_u32(addr + 4) == 0x1AFFFFFD
                and machine.read_u32(addr + 8) == 0xE12FFF1E
            ):
                # Patch pure countdown loop directly to `mov r0, #0; bx lr` (zero hook overhead).
                machine.write(addr, struct.pack("<II", 0xE3A00000, 0xE12FFF1E))
                machine.symbols[addr] = sym
            else:
                machine.on(addr, lambda m: m.ret(0), sym)
        machine.models = soc.add_sc2000a(machine) if models else {}
        if models:
            isp_mmio.attach_isp_mmio(
                machine,
                machine.models.get("gic"),
                spi=machine.models.get("spi"),
            )
        if models and profile.pmc_adc_main:
            adc = machine.add_device(soc.PmcAdc(profile.pmc_adc_main))
            if profile.pmc_adc_main_irq:
                gic = machine.models["gic"]
                adc.connect(lambda high, irq=profile.pmc_adc_main_irq: gic.set_level(irq, high))
            machine.models["pmc_adc"] = adc
        if models and profile.pmc_uart_main:
            pmc_uart = machine.add_device(
                soc.UsioUarts(base=profile.pmc_uart_main, channels=1, name="pmc-uart"))
            if profile.pmc_uart_rx_irq:
                gic = machine.models["gic"]
                pmc_uart.connect_rx(0, lambda high, irq=profile.pmc_uart_rx_irq: gic.set_level(irq, high))
            machine.models["pmc_uart"] = pmc_uart
        if models and profile.mwem:
            emmc = storage.VirtualEmmc()
            emmc.populate_from_firmware(self)
            storage.attach_mwem(machine, emmc, profile.mwem)
            machine.models["emmc"] = emmc
        if models and profile.mwsdio1:
            sd = storage.VirtualSdCard()
            storage.attach_mwsdio1(machine, sd, profile.mwsdio1)
            machine.models["sd1"] = sd
        if label_hardware:
            for region in self._hardware_regions():
                name = region.path.strip("/").split("/")[-1]
                machine.bus.label(region.base, region.size, name)
        return machine

    def controller(self, main: Machine | None = None) -> Machine:
        """The boot/power controller as its own machine.

        Given the main machine, the memory both processors can reach is shared
        with it. The controller's entry point is in ``machine.entry``.

        One step is replaced: loading the next boot stage from eMMC. There is no
        eMMC here and the harness loads the main program itself, so the load
        function is answered with "done, entry at the bootloader address".
        """
        profile = self.profile
        if not profile or not profile.controller_base:
            raise ValueError("no controller layout is known for this firmware")
        image = self.image.read(self.image.find(type=TYPE_CM0).index)
        machine = Machine(cpu="cortex-m0", name="controller")
        machine.map_ram(*profile.controller_ram, "controller RAM")
        for base, size, main_base, name in profile.controller_shared:
            if main is not None:
                machine.map_shared(base, size, main, main_base, name)
            else:
                machine.map_ram(base, size, name)
        machine.map_ram(0x48000000, 0x1000, "boot parameter")
        machine.write(profile.controller_base, image)
        machine.vector_base = profile.controller_base + 4
        machine.set_reg("sp", machine.read_u32(machine.vector_base))
        machine.entry = profile.controller_base
        machine.idle_ranges = list(profile.controller_idle_loops)
        for address, near, value in profile.controller_answers:
            machine.answer(address, value, near=near)
        machine.models = {"scs": machine.add_device(soc.Scs(machine))}
        if profile.controller_uart:
            if main is not None and "pmc_uart" in main.models:
                pmc_uart = main.models["pmc_uart"]
                machine.add_device(soc.Alias(pmc_uart, profile.controller_uart, name="controller-uart"))
                machine.models["uarts"] = pmc_uart
            else:
                machine.models["uarts"] = machine.add_device(
                    soc.UsioUarts(base=profile.controller_uart, channels=1, name="controller-uart"))
        if profile.controller_load:
            def loaded(m):
                m.write_u32(m.reg("r0"), profile.bootloader_base)
                m.ret(1)
            machine.on(profile.controller_load, loaded, "load_next_stage")
        return machine

    def rig(self, *, cores: int | None = None, bootloader: bool = False):
        """Controller and main program together, started in the camera's order:
        the controller runs alone until it lets the main cores out of reset.

        With ``bootloader=True``, all four main cores start at the real
        bootloader (0x40000000), which initializes the interrupt controller and
        boot flags before handing cores 0..2 to the main RTOS. Otherwise the
        main cores start directly at the RTOS.
        """
        from .rig import Rig
        main = self.machine(cores=cores, bootloader=bootloader)
        controller = self.controller(main)
        rig = Rig()
        rig.add(controller, controller.entry, slice_size=200, quantum=2_000)
        rig.add(main, main.entry, held=True, slice_size=5_000, quantum=20_000)
        profile = self.profile
        if profile.mailbox_main:
            mailbox = main.add_device(soc.Ipcu(profile.mailbox_main))
            controller.add_device(soc.Alias(mailbox, profile.mailbox_controller))
            gic, scs = main.models["gic"], controller.models["scs"]
            taken = dict(profile.mailbox_controller_irqs)
            for interface in range(soc.Ipcu.INTERFACES):
                if interface in taken:
                    def on_ctrl(high, irq=taken[interface], iface=interface):
                        scs.set_level(irq, high)
                        rig.set_urgent("controller", ("ipcu", iface), high)
                    mailbox.connect(interface, on_ctrl)
                else:
                    def on_main(high, irq=profile.mailbox_main_irq0 + interface, iface=interface):
                        gic.set_level(irq, high)
                        rig.set_urgent("main", ("ipcu", iface), high)
                    mailbox.connect(interface, on_main)
            main.models["mailbox"] = controller.models["mailbox"] = mailbox
        if profile.pmc_adc_main and "pmc_adc" in main.models:
            adc = main.models["pmc_adc"]
            controller.add_device(soc.Alias(adc, profile.pmc_adc_controller))
            if profile.pmc_adc_controller_irq:
                scs = controller.models["scs"]
                adc.connect(lambda high, irq=profile.pmc_adc_controller_irq: scs.set_level(irq, high))
            controller.models["pmc_adc"] = adc
        if profile.controller_core_reset:
            controller.add_device(soc.ResetRelease(profile.controller_core_reset,
                                                   lambda value: rig.release("main"),
                                                   profile.controller_core_reset_mask))
        return rig
