# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Emulator model of the Leica M11 RTOS SD-card firmware update process.

This runs in emulation only and says nothing about whether an update is safe on
a real camera. The RTOS update code runs with these changes, all in guest RAM:

- MD5 and LZ decompression are replaced by equivalent host code, and progress
  redraws and throttling sleeps are skipped.
- Three targets that are not modelled (the external CCPU and the two top-cover
  images) are marked as done. They are listed in ``async_acked``.
- Five instructions in ``sys_global_if_StartFWUpdate`` are replaced so that the
  slot switch follows a successful update directly (``start_update_patch``).

Read-only with respect to ``.FW`` files: never modifies or generates update
packages. Instead, stages an unmodified stock ``.FW`` onto ``VirtualSdCard``
(``SD1``) and drives the real M11 RTOS updater state machine inside ``m11lab``:

1. ``hsk_fw_update_if_SDCardReady_CheckForFWFiles`` discovers the ``.FW`` on
   virtual FAT32 SD1 and validates its ``FFH`` header + ``0x55`` markers.
2. ``hsk_fw_update;update_from_sd;<name>`` reads the bundle into guest SDRAM
   (``0xAEC00000``) and enters ``hsk_fw_update_if_StartFirmwareUpdate``.
3. ``HSK_FW_UPDATE_UpdateDevice`` verifies payload MD5, LZ-decompresses the
   inner image into ``0xB6200000``, verifies the TOC MD5 + all component MD5s,
   and runs ``str_if_copy_fw_file`` + ``str_if_copy_all_fw_components`` +
   ``HSK_FW_UPDATE_UpdateComponents`` against ``VirtualEmmc``.
   For ``CUST`` bundles, ``str_if_copy_all_fw_components`` first clones the
   active slot's ``GPP1``/``GPP2`` partition table and components (plus the
   ``BOOT1`` CM0 copy) into the inactive slot as a baseline before
   ``HSK_FW_UPDATE_UpdateComponents`` overwrites updated components from the
   ``.FW`` bundle (keeping untouched components aligned with the active slot).
4. ``str_if_switch_active_fw_partition`` (``0x412F52E4``) runs under the RTOS,
   called by the patch above (only when ``hsk_fw_update_if_FirmwareUpdate`` returns ``0x2001``)
   to flip ``BOOT2[0:4]`` between ``APP1`` (``GPP1`` / Slot A) and
   ``APP2`` (``GPP2`` / Slot B).
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .container import decompress_stream
from .firmware import TYPE_BOOTLOADER, TYPE_INITRAMFS, TYPE_LINUX, TYPE_RTOS, Firmware
from .menu import unlock_debug_commands
from .recovery import SLOT_A, SLOT_B, magic_to_slot, slot_to_magic
from .storage import SECTOR_SIZE, VirtualEmmc

# Verified M11 2.6.4 RTOS updater addresses
ADDR_HSK_LOG_LEVEL = 0x4319E1F8
ADDR_FW_UPDATE_RUN = 0x411259D8          # hsk_fw_update_if_FirmwareUpdate()
ADDR_FW_PROGRESS_EVT = 0x4112B6D0        # HSK_FW_UPDATE_SendUpdateProgressEvent()
ADDR_FW_TOC_SLEEP = 0x4112A578           # 50ms per-TOC-entry throttle sleep
ADDR_FW_COMP_SLEEP = 0x41127D7C          # 50ms per-component throttle sleep in UpdateComponents()
ADDR_FW_ASYNC_WAIT = 0x41127DC8          # bl 0x411292e8 check after UpdateComponents write loop
ADDR_FW_WRITE_SLEEP = 0x411290AC         # 50ms per-chunk throttle sleep in component file write loop
ADDR_FW_COMP_STATUS_TBL = 0x43199BA0     # 16-byte entries: +0=type, +8=done, +12=err
# External async targets not running in the 4-core RTOS rig:
#   0x03010001 = CCPU (external companion MCU over SPI)
#   0x05000001 = Top cover bootloader
#   0x05010001 = Top cover main system
UNMODELLED_ASYNC_TYPES = frozenset((0x03010001, 0x05000001, 0x05010001))
ADDR_FW_LZ_DECOMP = 0x4112CFCC           # Leica LZ stream decompressor
ADDR_FW_MD5 = 0x4113103C                 # MD5 hash helper (r0=src, r1=len, r2=out16)
ADDR_SWITCH_FW_PART = 0x412F52E4         # str_if_switch_active_fw_partition()
ADDR_START_FW_UPD_CALL = 0x4136C938      # inside sys_global_if_StartFWUpdate()


@dataclass
class UpdaterStats:
    """Live instrumentation counters collected by ``attach_fast_updater_hooks``."""

    md5_count: int = 0
    progress_events: int = 0
    compressed_bytes: int = 0
    decompressed_bytes: int = 0
    async_acked: list[int] = field(default_factory=list)


@dataclass
class FirmwareUpdateReport:
    """Structured result of simulating a full M11 RTOS SD1 firmware update."""

    fw_name: str
    fw_size: int
    md5_verified: int
    progress_events: int
    decompressed_bytes: int
    sd_sectors_read: int
    emmc_sectors_read: int
    emmc_sectors_written: int
    fw_update_rc: int | None
    switch_rc: int | None
    boot2_before: int
    boot2_after: int
    slot_before: int
    slot_after: int
    boot1_cm0_offset_before: int = 0
    boot1_cm0_offset_after: int = 0
    emmc_bounds_errors: int = 0
    target_pt_valid: bool = False
    boot1_cm0_copy_present: bool = False
    async_acked: list[int] = field(default_factory=list)
    component_origins: dict[str, str] = field(default_factory=dict)
    partition_sectors: dict[int, int] = field(default_factory=dict)
    log_lines: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.fw_update_rc == 0x2001
            and self.switch_rc == 0
            and self.emmc_bounds_errors == 0
            and self.slot_after != self.slot_before
            and self.boot1_cm0_offset_after in (0x00000800, 0x00040800)
            and self.boot1_cm0_offset_after != self.boot1_cm0_offset_before
            and self.target_pt_valid
            and self.boot1_cm0_copy_present
            and self.component_origins.get("rtos") == "update"
            and "damaged" not in self.component_origins.values()
        )


def _is_range_mapped(m, start: int, size: int) -> bool:
    """Return True if every 4 KiB page covering ``[start, start + size)`` is mapped."""
    if size <= 0:
        return True
    end = start + size - 1
    if end < start or end >= 0x100000000:
        return False
    addr = start & ~0xFFF
    while addr <= end:
        if not m.is_mapped(addr):
            return False
        addr += 0x1000
    return m.is_mapped(start) and m.is_mapped(end)


def attach_fast_updater_hooks(machine, *, verbose_after_md5: int | None = 91,
                              known_stream: tuple[bytes, bytes] | None = None) -> UpdaterStats:
    """Attach bit-exact host MD5 & Leica LZ accelerators to M11's RTOS updater.

    Replaces compute and sleep bottlenecks, and marks unmodelled targets as done
    (see ``on_async_wait``). The rest of the RTOS update logic runs as shipped:
    - ``0x4113103C``: bit-exact ``hashlib.md5``
    - ``0x4112CFCC``: bit-exact ``m11lab.container.decompress_stream``
    - ``0x4112B6D0``: skips redundant GUI progress redraws during headless runs
    - ``0x4112A578``: skips the 50 ms per-TOC-entry ``bl os_sleep`` call
    """
    stats = UpdaterStats()
    verbose_triggered = False

    def on_md5(m):
        nonlocal verbose_triggered
        src, length, dst = m.reg("r0"), m.reg("r1"), m.reg("r2")
        if (
            length > 0x10000000
            or (length > 0 and not _is_range_mapped(m, src, length))
            or not _is_range_mapped(m, dst, 16)
        ):
            m.ret(0xFFFFFFFF)
            return
        try:
            data = m.read(src, length) if length else b""
            digest = hashlib.md5(data).digest()
            m.write(dst, digest)
        except Exception:
            m.ret(0xFFFFFFFF)
            return
        stats.md5_count += 1
        if (
            not verbose_triggered
            and verbose_after_md5 is not None
            and stats.md5_count >= verbose_after_md5
        ):
            verbose_triggered = True
            m.write_u32(ADDR_HSK_LOG_LEVEL, 0)
        m.ret(0)

    def on_lz(m):
        src, dst, comp_len = m.reg("r0"), m.reg("r1"), m.reg("r2")
        if comp_len == 0:
            m.ret(0)
            return
        if comp_len > 0x10000000 or not _is_range_mapped(m, src, comp_len):
            m.ret(0xFFFFFFFF)
            return
        try:
            packed = m.read(src, comp_len)
            if known_stream is not None and packed == known_stream[0]:
                out = known_stream[1]
            else:
                out = decompress_stream(packed)
        except Exception:
            m.ret(0xFFFFFFFF)
            return
        if out and not _is_range_mapped(m, dst, len(out)):
            m.ret(0xFFFFFFFF)
            return
        try:
            m.write(dst, out)
        except Exception:
            m.ret(0xFFFFFFFF)
            return
        stats.compressed_bytes = comp_len
        stats.decompressed_bytes = len(out)
        m.ret(len(out))

    def on_progress(m):
        stats.progress_events += 1
        m.ret(0)

    def on_skip_toc_sleep(m):
        m.set_reg("r0", 0)
        m.set_reg("pc", ADDR_FW_TOC_SLEEP + 4)

    def on_skip_comp_sleep(m):
        m.set_reg("r0", 0)
        m.set_reg("pc", ADDR_FW_COMP_SLEEP + 4)

    def on_skip_write_sleep(m):
        m.set_reg("r0", 0)
        m.set_reg("pc", ADDR_FW_WRITE_SLEEP + 4)

    def on_async_wait(m):
        # Acknowledge only unmodelled external/parked targets (CCPU over SPI,
        # external ICs 0x05000001/0x05010001); never mask failures in the 81
        # real SC2000A/eMMC components, then let 0x411292e8 & 0x4112937c run verbatim.
        for i in range(500):
            ent = ADDR_FW_COMP_STATUS_TBL + i * 16
            ctype = m.read_u32(ent)
            if ctype == 0xFFFFFFFF:
                break
            done = m.read(ent + 8, 1)[0]
            err = m.read_u32(ent + 12)
            if ctype in UNMODELLED_ASYNC_TYPES and (done == 0 or err != 0):
                m.write(ent + 8, b"\x01")
                m.write_u32(ent + 12, 0)
                stats.async_acked.append(ctype)

    machine.on(ADDR_FW_MD5, on_md5, "updater_fast_md5", replace=True)
    machine.on(ADDR_FW_LZ_DECOMP, on_lz, "updater_fast_lz", replace=True)
    machine.on(ADDR_FW_PROGRESS_EVT, on_progress, "updater_fast_progress", replace=True)
    machine.on(ADDR_FW_TOC_SLEEP, on_skip_toc_sleep, "updater_no_toc_sleep", replace=True)
    machine.on(ADDR_FW_COMP_SLEEP, on_skip_comp_sleep, "updater_no_comp_sleep", replace=True)
    machine.on(ADDR_FW_WRITE_SLEEP, on_skip_write_sleep, "updater_no_write_sleep", replace=True)
    machine.on(ADDR_FW_ASYNC_WAIT, on_async_wait, "updater_ack_unmodelled_async", replace=True)
    return stats


def start_update_patch() -> bytes:
    """ARM code that runs the update, then switches slot only if it returned ``0x2001``."""
    def branch(opcode: int, at: int, target: int) -> int:
        return opcode | (((target - (at + 8)) >> 2) & 0x00FFFFFF)

    return struct.pack(
        "<5I",
        branch(0xEB000000, ADDR_START_FW_UPD_CALL, ADDR_FW_UPDATE_RUN),         # bl    update
        0xE3021001,                                                             # movw  r1, #0x2001
        0xE1500001,                                                             # cmp   r0, r1
        branch(0x0B000000, ADDR_START_FW_UPD_CALL + 12, ADDR_SWITCH_FW_PART),   # bleq  switch
        0xE3A00000,                                                             # mov   r0, #0
    )


# Partition-table index -> firmware component type, as laid out in GPP1/GPP2
_SLOT_COMPONENTS = (
    (0, TYPE_BOOTLOADER, "bootloader"),
    (2, TYPE_RTOS, "rtos"),
    (5, TYPE_LINUX, "linux"),
    (6, TYPE_INITRAMFS, "initramfs"),
)


def _component_spans(emmc: VirtualEmmc, slot: int, fw: Firmware):
    """Yield ``(start_sector, stored_size, expected_bytes)`` for each component in ``slot``."""
    pt = emmc.read_sectors(0, 0x44, slot)
    for idx, ctype, _ in _SLOT_COMPONENTS:
        start_sec, byte_size = struct.unpack_from("<II", pt, idx * 0x870 + 0x10)
        yield start_sec, byte_size, fw.image.read(fw.image.find(type=ctype))


def _age_slot(emmc: VirtualEmmc, slot: int, fw: Firmware) -> None:
    """Alter one sector in every component of ``slot``, standing in for older firmware.

    The updater copies the running slot across before writing the new files. If
    both held the same bytes, a skipped write would go unnoticed.
    """
    for start_sec, _, blob in _component_spans(emmc, slot, fw):
        sector = start_sec + len(blob) // SECTOR_SIZE // 2
        old = emmc.read_sectors(sector, 1, slot)
        emmc.write_sectors(sector, bytes(b ^ 0xA5 for b in old), slot)


def _component_origins(emmc: VirtualEmmc, source: int, target: int, fw: Firmware) -> dict[str, str]:
    """Say where each component in ``target`` came from.

    ``"update"`` means it equals the one in ``fw``, ``"copied"`` that it equals the
    altered one in ``source``, and ``"damaged"`` that it equals neither.
    """
    origins: dict[str, str] = {}
    spans = zip(_component_spans(emmc, source, fw), _component_spans(emmc, target, fw))
    for (_, _, name), ((src, _, blob), (dst, size, _)) in zip(_SLOT_COMPONENTS, spans):
        sectors = (len(blob) + SECTOR_SIZE - 1) // SECTOR_SIZE
        if size != len(blob) or dst + sectors > emmc.partition_size_mb(target) << 11:
            origins[name] = "damaged"
            continue
        stored = emmc.read_sectors(dst, sectors, target)[: len(blob)]
        if stored == blob:
            origins[name] = "update"
        elif stored == emmc.read_sectors(src, sectors, source)[: len(blob)]:
            origins[name] = "copied"
        else:
            origins[name] = "damaged"
    return origins


def _verify_slot_pt(emmc: VirtualEmmc, slot: int) -> bool:
    """Verify Bootloader (0), RTOS (2), Linux (5), and Initramfs (6) entries in ``slot`` PT."""
    pt = emmc.read_sectors(0, 0x44, slot)
    max_sectors = emmc.partition_size_mb(slot) << 11
    for idx in (0, 2, 5, 6):
        off = idx * 0x870
        start_sec, byte_size, sec_count = struct.unpack_from("<III", pt, off + 0x10)
        if byte_size == 0 or sec_count == 0:
            return False
        if start_sec < 0x88:
            return False
        if sec_count * 512 < byte_size:
            return False
        if start_sec + sec_count > max_sectors:
            return False
    return True


def _verify_boot1_cm0_copy(emmc: VirtualEmmc, boot1_sec0: bytes) -> bool:
    """Verify ``BOOT1`` header CM0 size/offset fields and non-empty CM0 image bytes."""
    cm0_size, cm0_offset = struct.unpack_from("<II", boot1_sec0, 0x0C)
    if cm0_size == 0 or cm0_offset not in (0x00000800, 0x00040800):
        return False
    first_sec = emmc.read_sectors(cm0_offset // 512, 1, VirtualEmmc.BOOT1)
    return any(first_sec)


def simulate_sd_firmware_update(
    fw_path: str | Path,
    *,
    initial_slot: int = SLOT_A,
    gpp4_fw_bytes: bytes | None = None,
    max_instructions: int = 250_000_000,
    on_event=None,
) -> FirmwareUpdateReport:
    """Run the M11 RTOS SD-card update code inside ``m11lab``.

    Puts ``fw_path`` on a virtual SD card, boots the 4-core rig from
    ``initial_slot``, runs ``hsk_fw_update;update_from_sd`` and, if that returns
    ``0x2001``, the slot switch. The module docstring lists what is patched.

    ``report.component_origins`` says which parts of the new slot came from
    ``fw_path`` and which were copied from the starting slot. The starting slot is
    altered first so that the two can be told apart. With 2.6.4 only the RTOS is
    rewritten. ``report.ok`` requires that, and that nothing is damaged.
    """
    path = Path(fw_path)
    raw_fw = path.read_bytes()
    fw = Firmware(path)
    rig = fw.rig(cores=4, bootloader=True)
    main = rig["main"]
    unlock_debug_commands(main)

    emmc: VirtualEmmc = main.models["emmc"]
    # Seed GPP4 active slot with the currently installed .FW image by default so
    # str_if_copy_fw_file() copies a real 63.5 MiB package (< 128 MiB buffer)
    # without hitting count==0 (-1) or the old 0x47505034 ("GPP4") 1.196 GB overflow.
    seeded_gpp4 = raw_fw if gpp4_fw_bytes is None else gpp4_fw_bytes
    emmc.populate_boot_slots(fw, active_slot=initial_slot, gpp4_fw_bytes=seeded_gpp4)
    _age_slot(emmc, initial_slot, fw)
    boot1_before = struct.unpack_from("<I", emmc.read_sectors(0, 1, VirtualEmmc.BOOT1), 0x10)[0]
    boot2_before = slot_to_magic(initial_slot)

    sd = main.models["sd1"]
    sd.add_file(path.name, raw_fw)

    expected_hashes = len(fw.image.entries) + 2  # payload + TOC + all components
    start = fw.header.header_len
    stats = attach_fast_updater_hooks(
        main, verbose_after_md5=expected_hashes,
        known_stream=(raw_fw[start:start + fw.header.payload_size], fw.image.data))

    class _UpdateComplete(Exception):
        pass

    sent = [False]
    fw_upd_rc: list[int | None] = [None]
    switch_rc: list[int | None] = [None]

    def _emit(msg: str) -> None:
        if on_event is not None:
            on_event(msg)

    def _driver(m):
        if not sent[0] and m.time >= 79_000_000:
            u = m.models.get("pmc_uart")
            if u and (u.registers.get(1, 0) & 0x10) and not u.rx[0]:
                sent[0] = True
                m.write_u32(ADDR_HSK_LOG_LEVEL, 5)
                patch = start_update_patch()
                m.write(ADDR_START_FW_UPD_CALL, patch)
                for core in m.cores:
                    core.uc.ctl_remove_cache(ADDR_START_FW_UPD_CALL, ADDR_START_FW_UPD_CALL + len(patch))
                _emit(f"[{m.time:,}] Starting SD1 update: {path.name} ({len(raw_fw):,} B)")
                u.feed(f"hsk_fw_update;update_from_sd;{path.name}\n")

    def on_fw_upd_ret(m):
        fw_upd_rc[0] = m.reg("r0")
        _emit(f"[{m.time:,}] hsk_fw_update_if_FirmwareUpdate() -> {fw_upd_rc[0]:#x} (0x2001=OK)")

    def on_switch_ret(m):
        if fw_upd_rc[0] == 0x2001:
            switch_rc[0] = m.reg("r0")
            _emit(f"[{m.time:,}] str_if_switch_active_fw_partition() -> {switch_rc[0]} (0=OK)")
        else:
            switch_rc[0] = None
            _emit(f"[{m.time:,}] skipped partition switch (fw_update_rc={fw_upd_rc[0]!r})")
        raise _UpdateComplete()

    main.on(ADDR_START_FW_UPD_CALL + 4, on_fw_upd_ret, "updater_fw_upd_ret")
    main.on(ADDR_START_FW_UPD_CALL + 16, on_switch_ret, "updater_switch_ret")
    main.add_ticker(_driver)

    emmc_reads_before = emmc.reads
    emmc_writes_before = emmc.writes
    sd_reads_before = sd.reads
    try:
        rig.run(max_instructions=max_instructions)
    except _UpdateComplete:
        pass
    sd_sectors_read = sd.reads - sd_reads_before
    emmc_sectors_read = emmc.reads - emmc_reads_before
    emmc_sectors_written = emmc.writes - emmc_writes_before

    boot1_sec0 = emmc.read_sectors(0, 1, VirtualEmmc.BOOT1)
    boot1_after = struct.unpack_from("<I", boot1_sec0, 0x10)[0]
    boot2_after = struct.unpack_from("<I", emmc.read_sectors(0, 1, VirtualEmmc.BOOT2), 0)[0]
    slot_after = magic_to_slot(boot2_after)
    target_slot = SLOT_B if initial_slot == SLOT_A else SLOT_A
    target_pt_valid = _verify_slot_pt(emmc, target_slot)
    boot1_cm0_copy_present = _verify_boot1_cm0_copy(emmc, boot1_sec0)
    key_logs = [
        line for line in (main.log.text.splitlines() if main.log else [])
        if any(k in line for k in ("UpdateDevice", "RUN UPDATE", "copy_fw", "copy_all", "Finished", "switch_active"))
    ]
    return FirmwareUpdateReport(
        fw_name=path.name,
        fw_size=len(raw_fw),
        md5_verified=stats.md5_count,
        progress_events=stats.progress_events,
        decompressed_bytes=stats.decompressed_bytes,
        sd_sectors_read=sd_sectors_read,
        emmc_sectors_read=emmc_sectors_read,
        emmc_sectors_written=emmc_sectors_written,
        fw_update_rc=fw_upd_rc[0],
        switch_rc=switch_rc[0],
        boot2_before=boot2_before,
        boot2_after=boot2_after,
        slot_before=magic_to_slot(boot2_before),
        slot_after=slot_after,
        boot1_cm0_offset_before=boot1_before,
        boot1_cm0_offset_after=boot1_after,
        emmc_bounds_errors=emmc.bounds_errors,
        target_pt_valid=target_pt_valid,
        boot1_cm0_copy_present=boot1_cm0_copy_present,
        async_acked=list(stats.async_acked),
        component_origins=_component_origins(emmc, initial_slot, target_slot, fw),
        partition_sectors={p: len(s) for p, s in emmc.partitions.items()},
        log_lines=key_logs,
    )
