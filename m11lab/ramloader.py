# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Volatile SD1-to-SDRAM module loader simulation for Leica M11 (emulator/harness-only).

Models a Magic Lantern-style transient RAM loader inside ``m11lab``
(requires host support; does not run on unmodified stock hardware):
- Reads ``SD1:/M11MOD/AUTOEXEC.BIN`` (or a data-only ``M11MOD`` recipe bundle)
  directly from the virtual FAT32 ``VirtualSdCard`` sectors once the M11 RTOS
  mounts SD1.
- Assumes identity-mapped ``PA == VA`` for the volatile scratch SDRAM window
  (``0x45F20000..0x46000000``).
- The loader itself performs zero eMMC writes (while any ``FLAG_CODE`` ARM
  payload executes directly in guest RAM):
  1. **Key-hold bypass**: holding ``Play`` / ``Menu`` / ``Recovery`` (including
     Leica key names such as ``K_Play_Push``) skips loading completely so the
     emulated camera runs 100% stock.
  2. **SD-absent / file-absent bypass**: ejecting SD1 or removing ``M11MOD/``
     returns cleanly to 100% stock on the next power cycle.
  3. **Double CRC32 + SDRAM bounds check**: validates both the 32-byte ``M11M``
     header CRC32 and payload CRC32, rejects trailing bytes or non-zero
     reserved header fields, enforces role matching (``FLAG_CODE`` vs
     ``FLAG_DATA_ONLY``), and restricts ``load_addr`` strictly to mapped
     volatile scratch SDRAM (``0x45F20000..0x45FFF000``).
"""
from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Mapping
from dataclasses import dataclass

from unicorn import arm_const

from .storage import SECTOR_SIZE, VirtualSdCard, _lfn_checksum

RAM_MOD_MAGIC = b"M11M"
RAM_MOD_VERSION = 1
RAM_MOD_HEADER_FMT = "<4sHHIIIIII"  # 32 bytes (24-byte body + 4-byte hdr_crc + 4-byte reserved)
RAM_MOD_HEADER_SIZE = struct.calcsize(RAM_MOD_HEADER_FMT)

FLAG_CODE = 1 << 0          # Executable ARMv7 code payload loaded into SDRAM
FLAG_DATA_ONLY = 1 << 1     # Pure data payload (JSON film recipe / LUT manifest, no code exec)
VALID_FLAGS = (FLAG_CODE, FLAG_DATA_ONLY)

# Volatile scratch SDRAM window above GUI framebuffers (0x45500050 / 0x457580b0).
# Top 4 KiB (0x45FFF000..0x46000000) is reserved for the loader stack & return trampoline.
SAFE_SDRAM_START = 0x45F20000
SAFE_SDRAM_END = 0x46000000
SAFE_PAYLOAD_END = SAFE_SDRAM_END - 0x1000
DEFAULT_LOAD_ADDR = 0x45F40000
DEFAULT_DATA_LOAD_ADDR = 0x45FC0000
MAX_PAYLOAD_SIZE = 512 * 1024

# Entry of the 2.6.4 function that looks for update files once SD1 is mounted
HSK_SD_READY_CHECK_FW = 0x411241EC

_ALL_ARM_REGS = (
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7",
    "r8", "r9", "r10", "r11", "r12", "sp", "lr", "pc",
)
_VFP_REGS = (*(getattr(arm_const, f"UC_ARM_REG_D{n}") for n in range(32)), arm_const.UC_ARM_REG_FPSCR)
_RECOVERY_KEY_TOKENS = frozenset({"play", "menu", "recovery"})


def _normalize_held_keys(held_keys) -> tuple[str, ...]:
    if isinstance(held_keys, (str, bytes, bytearray, Mapping)):
        raise TypeError("held_keys must be a sequence/iterable of key names, not a bare str/bytes/mapping")
    out: list[str] = []
    for key in held_keys:
        if not isinstance(key, str):
            raise TypeError(f"held_keys entries must be str, got {type(key).__name__}")
        out.append(key)
    return tuple(out)


def _has_recovery_key(held_keys) -> bool:
    for key in _normalize_held_keys(held_keys):
        kl = key.strip().lower()
        if kl in _RECOVERY_KEY_TOKENS:
            return True
        if kl.startswith("k_") and any(tok in _RECOVERY_KEY_TOKENS for tok in kl.split("_")):
            return True
    return False


class RamModuleError(ValueError):
    """Raised when an ``M11M`` volatile RAM module fails header, CRC, or bounds validation."""


@dataclass(frozen=True)
class RamModule:
    """Parsed ``M11M`` volatile SDRAM module."""

    version: int
    flags: int
    load_addr: int
    entry_offset: int
    payload: bytes
    payload_crc32: int

    @property
    def is_code(self) -> bool:
        return bool(self.flags & FLAG_CODE)

    @property
    def is_data_only(self) -> bool:
        return bool(self.flags & FLAG_DATA_ONLY)

    @property
    def entry_addr(self) -> int:
        return self.load_addr + self.entry_offset


def pack_ram_module(payload: bytes, *, flags: int = FLAG_CODE,
                    load_addr: int | None = None,
                    entry_offset: int = 0) -> bytes:
    """Build a CRC32-protected ``M11M`` volatile SDRAM module image."""
    if flags not in VALID_FLAGS:
        raise RamModuleError(f"invalid flags {flags:#x} (expected FLAG_CODE or FLAG_DATA_ONLY)")
    if entry_offset < 0:
        raise RamModuleError(f"negative entry_offset {entry_offset}")
    if load_addr is None:
        load_addr = DEFAULT_DATA_LOAD_ADDR if flags == FLAG_DATA_ONLY else DEFAULT_LOAD_ADDR
    if not payload or len(payload) > MAX_PAYLOAD_SIZE:
        raise RamModuleError(f"payload size {len(payload)} out of range (1..{MAX_PAYLOAD_SIZE})")
    if load_addr < SAFE_SDRAM_START or load_addr + len(payload) > SAFE_PAYLOAD_END:
        raise RamModuleError(
            f"load range {load_addr:#x}..{load_addr + len(payload):#x} outside safe volatile SDRAM "
            f"{SAFE_SDRAM_START:#x}..{SAFE_PAYLOAD_END:#x}"
        )
    if flags == FLAG_CODE and ((load_addr & 3) or (entry_offset & 3) or entry_offset >= len(payload)):
        raise RamModuleError(
            f"invalid ARM load_addr/entry_offset ({load_addr:#x}+{entry_offset:#x}) for payload length {len(payload)}"
        )
    p_crc = zlib.crc32(payload) & 0xFFFFFFFF
    body = struct.pack(
        "<4sHHIIII",
        RAM_MOD_MAGIC,
        RAM_MOD_VERSION,
        flags & 0xFFFF,
        load_addr,
        entry_offset,
        len(payload),
        p_crc,
    )
    h_crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<II", h_crc, 0) + payload


def parse_ram_module(blob: bytes) -> RamModule:
    """Verify and parse an ``M11M`` volatile RAM module."""
    if len(blob) < RAM_MOD_HEADER_SIZE:
        raise RamModuleError("module shorter than 32-byte M11M header")
    magic, ver, flags, load_addr, entry_off, plen, p_crc, h_crc, reserved = struct.unpack_from(
        RAM_MOD_HEADER_FMT, blob, 0
    )
    if magic != RAM_MOD_MAGIC:
        raise RamModuleError(f"bad M11M magic {magic!r}")
    if ver != RAM_MOD_VERSION:
        raise RamModuleError(f"unsupported M11M version {ver}")
    expected_hcrc = zlib.crc32(blob[:24]) & 0xFFFFFFFF
    if h_crc != expected_hcrc:
        raise RamModuleError(f"header CRC32 mismatch ({h_crc:#010x} != {expected_hcrc:#010x})")
    if reserved != 0:
        raise RamModuleError(f"non-zero reserved header field {reserved:#x}")
    if flags not in VALID_FLAGS:
        raise RamModuleError(f"invalid M11M flags {flags:#x}")
    if entry_off < 0:
        raise RamModuleError(f"negative entry_offset {entry_off}")
    if plen == 0 or plen > MAX_PAYLOAD_SIZE or len(blob) != RAM_MOD_HEADER_SIZE + plen:
        raise RamModuleError(f"invalid payload length {plen} (blob={len(blob)})")
    if load_addr < SAFE_SDRAM_START or load_addr + plen > SAFE_PAYLOAD_END:
        raise RamModuleError(f"load range {load_addr:#x}..{load_addr + plen:#x} outside safe SDRAM")
    if flags == FLAG_CODE and ((load_addr & 3) or (entry_off & 3) or entry_off >= plen):
        raise RamModuleError(f"invalid ARM load_addr/entry_offset ({load_addr:#x}+{entry_off:#x})")
    payload = bytes(blob[RAM_MOD_HEADER_SIZE : RAM_MOD_HEADER_SIZE + plen])
    actual_pcrc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_pcrc != p_crc:
        raise RamModuleError(f"payload CRC32 mismatch ({actual_pcrc:#010x} != {p_crc:#010x})")
    return RamModule(
        version=ver,
        flags=flags,
        load_addr=load_addr,
        entry_offset=entry_off,
        payload=payload,
        payload_crc32=p_crc,
    )


# ---- Minimal FAT32 reader operating directly on VirtualSdCard sectors -------

def _is_valid_fat32_bpb(bpb: bytes) -> bool:
    if len(bpb) < SECTOR_SIZE or bpb[510:512] != b"\x55\xAA":
        return False
    byts_per_sec = struct.unpack_from("<H", bpb, 11)[0]
    spc = bpb[13]
    rsvd = struct.unpack_from("<H", bpb, 14)[0]
    num_fats = bpb[16]
    root_ent_cnt = struct.unpack_from("<H", bpb, 17)[0]
    fat_sz16 = struct.unpack_from("<H", bpb, 22)[0]
    fat_sz = struct.unpack_from("<I", bpb, 36)[0]
    root_clus = struct.unpack_from("<I", bpb, 44)[0]
    return (
        byts_per_sec == SECTOR_SIZE
        and spc > 0
        and spc <= 128
        and (spc & (spc - 1)) == 0
        and rsvd > 0
        and num_fats > 0
        and root_ent_cnt == 0
        and fat_sz16 == 0
        and fat_sz > 0
        and root_clus >= 2
        and bpb[82:87] == b"FAT32"
    )


def _decode_lfn_sequence(lfn_entries: list[bytes], short11: bytes) -> str | None:
    """Validate VFAT LFN sequence & checksums and decode UTF-16LE bytes as a whole."""
    expected_chksum = _lfn_checksum(short11)
    total = len(lfn_entries)
    raw_utf16 = bytearray()
    for idx, ent in enumerate(lfn_entries):
        expected_order = (total - idx) | (0x40 if idx == 0 else 0x00)
        if ent[0] != expected_order or ent[12] != 0 or ent[13] != expected_chksum or ent[26:28] != b"\x00\x00":
            return None
    for ent in reversed(lfn_entries):
        raw_utf16.extend(ent[1:11])
        raw_utf16.extend(ent[14:26])
        raw_utf16.extend(ent[28:32])
    # Trim at first 0x0000 UTF-16 code unit on a 2-byte boundary
    end = len(raw_utf16)
    for pos in range(0, len(raw_utf16), 2):
        if raw_utf16[pos] == 0 and raw_utf16[pos + 1] == 0:
            end = pos
            break
    try:
        return bytes(raw_utf16[:end]).decode("utf-16-le", errors="strict")
    except UnicodeDecodeError:
        return None


def _decode_short_name(entry: bytes) -> str:
    first = 0xE5 if entry[0] == 0x05 else entry[0]
    stem_bytes = bytes([first]) + entry[1:8]
    stem = stem_bytes.decode("latin-1").rstrip(" ")
    ext = entry[8:11].decode("latin-1").rstrip(" ")
    return f"{stem}.{ext}" if ext else stem


def _read_fat32_file_checked(
    sd: VirtualSdCard,
    path: str,
    *,
    max_size: int = MAX_PAYLOAD_SIZE + RAM_MOD_HEADER_SIZE,
) -> tuple[str, bytes | None, str]:
    """Read a file from ``sd``, distinguishing ``ok``, ``missing``, and ``corrupt``."""
    total_sectors = getattr(sd, "total_sectors", 0)
    if total_sectors <= 0:
        return ("missing", None, "")
    sec0 = sd.read_sectors(0, 1)
    if sec0[510:512] != b"\x55\xAA":
        return ("missing", None, "")

    part_start = -1
    bpb = b""
    if _is_valid_fat32_bpb(sec0):
        part_start = 0
        bpb = sec0
    else:
        for slot in range(4):
            off = 0x1BE + slot * 16
            part_type = sec0[off + 4]
            cand_start = struct.unpack_from("<I", sec0, off + 8)[0]
            if part_type == 0 or cand_start == 0 or cand_start >= total_sectors:
                continue
            cand_bpb = sd.read_sectors(cand_start, 1)
            if _is_valid_fat32_bpb(cand_bpb):
                part_start = cand_start
                bpb = cand_bpb
                break
    if part_start < 0:
        return ("missing", None, "")

    spc = bpb[13]
    rsvd = struct.unpack_from("<H", bpb, 14)[0]
    num_fats = bpb[16]
    fat_sz = struct.unpack_from("<I", bpb, 36)[0]
    root_clus = struct.unpack_from("<I", bpb, 44)[0]
    fat_start = part_start + rsvd
    data_start = fat_start + num_fats * fat_sz
    if data_start >= total_sectors:
        return ("missing", None, "")

    def read_cluster_chain(first_cluster: int, max_bytes: int | None = None) -> bytes | None:
        out = bytearray()
        clus = first_cluster & 0x0FFFFFFF
        if clus < 2 or clus >= 0x0FFFFFF7:
            return None
        seen: set[int] = set()
        limit = 4 * 1024 * 1024 if max_bytes is None else max_bytes
        while 2 <= clus < 0x0FFFFFF7:
            if clus in seen:
                return None
            seen.add(clus)
            sec = data_start + (clus - 2) * spc
            if sec < data_start or sec + spc > total_sectors:
                return None
            fat_sec_idx = fat_start + (clus * 4) // SECTOR_SIZE
            if fat_sec_idx >= fat_start + fat_sz:
                return None
            fat_sec = sd.read_sectors(fat_sec_idx, 1)
            next_clus = struct.unpack_from("<I", fat_sec, (clus * 4) % SECTOR_SIZE)[0] & 0x0FFFFFFF
            if next_clus < 2 or next_clus == 0x0FFFFFF7 or next_clus in seen:
                return None
            out.extend(sd.read_sectors(sec, spc))
            if len(out) >= limit:
                return bytes(out[:limit])
            clus = next_clus
        return bytes(out[:limit])

    def list_dir(cluster: int) -> dict[str, tuple[bool, int, int]] | None:
        raw = read_cluster_chain(cluster)
        if raw is None:
            return None
        entries: dict[str, tuple[bool, int, int]] = {}
        lfn_entries: list[bytes] = []
        for off in range(0, len(raw), 32):
            ent = raw[off : off + 32]
            if len(ent) < 32:
                break
            first = ent[0]
            if first == 0x00:
                break
            if first == 0xE5:
                lfn_entries.clear()
                continue
            attr = ent[11]
            if attr == 0x0F:
                lfn_entries.append(ent)
                continue
            if attr & 0x08:  # volume label
                lfn_entries.clear()
                continue
            short_name = _decode_short_name(ent)
            lfn_name = _decode_lfn_sequence(lfn_entries, ent[0:11]) if lfn_entries else None
            lfn_entries.clear()
            hi = struct.unpack_from("<H", ent, 20)[0]
            lo = struct.unpack_from("<H", ent, 26)[0]
            clus = (hi << 16) | lo
            is_dir = bool(attr & 0x10)
            if is_dir and short_name == ".." and clus == 0:
                clus = root_clus
            size = struct.unpack_from("<I", ent, 28)[0]
            val = (is_dir, clus, size)
            entries.setdefault(short_name.upper(), val)
            if lfn_name:
                entries[lfn_name.upper()] = val
        return entries

    parts = [p for p in path.strip("/").split("/") if p]
    if not parts:
        return ("missing", None, "")
    cur_clus = root_clus
    for idx, part in enumerate(parts):
        if idx < len(parts) - 1 and part == ".":
            continue
        if idx < len(parts) - 1 and part == ".." and cur_clus == root_clus:
            continue
        table = list_dir(cur_clus)
        if table is None:
            return ("corrupt", None, f"corrupt FAT32 directory chain at cluster {cur_clus:#x}")
        hit = table.get(part.upper())
        if hit is None:
            return ("missing", None, "")
        is_dir, clus, size = hit
        if idx < len(parts) - 1:
            if not is_dir:
                return ("missing", None, "")
            if clus < 2 or clus >= 0x0FFFFFF7:
                return ("corrupt", None, f"corrupt directory cluster {clus:#x} for {part!r}")
            cur_clus = clus
        else:
            if is_dir:
                return ("missing", None, "")
            if size > max_size:
                return ("corrupt", None, f"module file size {size} exceeds maximum {max_size}")
            if size == 0:
                return ("ok", b"", "")
            data = read_cluster_chain(clus, max_bytes=size)
            if data is None or len(data) != size:
                return ("corrupt", None, f"corrupt or truncated FAT32 cluster chain for {path}")
            return ("ok", data, "")
    return ("missing", None, "")


def read_fat32_file(
    sd: VirtualSdCard,
    path: str,
    *,
    max_size: int = MAX_PAYLOAD_SIZE + RAM_MOD_HEADER_SIZE,
) -> bytes | None:
    """Read a file directly from ``sd``'s MBR/superfloppy + FAT32 sectors (supports VFAT LFN)."""
    status, data, _detail = _read_fat32_file_checked(sd, path, max_size=max_size)
    return data if status == "ok" else None


@dataclass
class RamLoadResult:
    """Outcome of one volatile SD1-to-SDRAM load attempt."""

    status: str                         # loaded_code | loaded_data | skipped_key_bypass | skipped_no_sd | skipped_no_file | rejected_corrupt
    path: str = ""
    load_addr: int = 0
    payload_size: int = 0
    return_value: int | None = None
    recipe_name: str = ""
    detail: str = ""


class VolatileSdRamLoader:
    """Transient SD1 -> SDRAM loader attached to an emulated M11 ``Machine``.

    Runs strictly in volatile SDRAM on top of unmodified stock firmware, leaving
    virtual eMMC untouched by the loader itself.
    """

    def __init__(self, machine, *,
                 code_path: str = "M11MOD/AUTOEXEC.BIN",
                 data_path: str = "M11MOD/RECIPE.M11M",
                 held_keys: tuple[str, ...] = ()):
        self.machine = machine
        self.code_path = code_path
        self.data_path = data_path
        self.held_keys = _normalize_held_keys(held_keys)
        self.results: list[RamLoadResult] = []
        self.executed = False
        self._running = False
        self._pending = False
        self._pending_core = None
        self._hook_installed = False

    def install_hook(self, address: int = HSK_SD_READY_CHECK_FW) -> None:
        """Install a safe SD-mount code hook that defers loading to a post-slice ticker.

        Calling ``machine.run()`` synchronously inside ``UC_HOOK_CODE`` would
        nest ``uc.emu_start()`` and corrupt Unicorn CPU/resume state. Instead,
        the code hook marks a pending flag and yields out of the slice so the
        post-slice ticker runs ``run_once()`` cleanly between slices.
        """
        if self._hook_installed:
            return
        self._hook_installed = True

        def _on_trigger(m):
            if not self.executed and not self._running:
                if not self._pending:
                    self._pending = True
                    self._pending_core = m.current
                m.current.uc.emu_stop()

        def _on_post_slice(m):
            if self._pending and not self.executed and not self._running:
                self._pending = False
                prev_current = m.current
                if self._pending_core is not None:
                    m.current = self._pending_core
                self._pending_core = None
                try:
                    self.run_once()
                finally:
                    m.current = prev_current

        self.machine.on(address, _on_trigger, "ramloader_sd_ready")
        self.machine.add_ticker(_on_post_slice)

    def run_once(self, *, force: bool = False) -> list[RamLoadResult]:
        """Inspect virtual SD1 and load any valid volatile ``M11M`` modules into SDRAM."""
        if self._running:
            return list(self.results)
        if self.executed and not force:
            return list(self.results)

        keys = _normalize_held_keys(self.held_keys)
        self._running = True
        try:
            self.results.clear()

            if _has_recovery_key(keys):
                res = RamLoadResult(
                    status="skipped_key_bypass",
                    detail=f"emergency key held ({', '.join(keys)}) -> running 100% stock",
                )
                self.results.append(res)
                return list(self.results)

            sd = self.machine.models.get("sd1")
            if sd is None:
                res = RamLoadResult(status="skipped_no_sd", detail="SD1 ejected -> running 100% stock")
                self.results.append(res)
                return list(self.results)

            found_any = False
            for path, expected_flag in ((self.code_path, FLAG_CODE), (self.data_path, FLAG_DATA_ONLY)):
                status, blob, detail = _read_fat32_file_checked(
                    sd, path, max_size=MAX_PAYLOAD_SIZE + RAM_MOD_HEADER_SIZE
                )
                if status == "missing":
                    continue
                found_any = True
                if status != "ok" or blob is None:
                    self.results.append(RamLoadResult(
                        status="rejected_corrupt",
                        path=path,
                        detail=detail or "corrupt or oversized FAT32 module file",
                    ))
                    continue
                self.results.append(self._load_blob(path, blob, expected_flag=expected_flag))

            if not found_any:
                self.results.append(RamLoadResult(
                    status="skipped_no_file",
                    path=self.code_path,
                    detail="no M11MOD module on SD1 -> running 100% stock",
                ))
            return list(self.results)
        finally:
            self._pending = False
            self.executed = True
            self._running = False

    def _is_range_mapped(self, start: int, size: int) -> bool:
        if size <= 0:
            return False
        end = start + size - 1
        # Check every 4 KiB page boundary covered by [start, end]
        addr = start & ~0xFFF
        while addr <= end:
            if not self.machine.is_mapped(addr):
                return False
            addr += 0x1000
        return self.machine.is_mapped(start) and self.machine.is_mapped(end)

    def _load_blob(self, path: str, blob: bytes, *, expected_flag: int | None = None) -> RamLoadResult:
        try:
            mod = parse_ram_module(blob)
        except RamModuleError as err:
            return RamLoadResult(status="rejected_corrupt", path=path, detail=str(err))

        if expected_flag is not None and mod.flags != expected_flag:
            return RamLoadResult(
                status="rejected_corrupt",
                path=path,
                detail=f"module flags {mod.flags:#x} do not match expected role {expected_flag:#x}",
            )

        if not self._is_range_mapped(mod.load_addr, len(mod.payload)):
            return RamLoadResult(
                status="rejected_corrupt",
                path=path,
                detail=f"payload target {mod.load_addr:#x}+{len(mod.payload):#x} is not mapped",
            )

        if mod.is_code:
            ret_trampoline = SAFE_SDRAM_END - 0x100
            tmp_stack = SAFE_SDRAM_END - 0x200
            if not self._is_range_mapped(SAFE_PAYLOAD_END, SAFE_SDRAM_END - SAFE_PAYLOAD_END):
                return RamLoadResult(
                    status="rejected_corrupt",
                    path=path,
                    detail=f"reserved trampoline/stack window {SAFE_PAYLOAD_END:#x}..{SAFE_SDRAM_END:#x} is not mapped",
                )

            # Write payload & trampoline into mapped SDRAM and flush JIT cache across all cores
            self.machine.write(mod.load_addr, mod.payload)
            self.machine.write(ret_trampoline, struct.pack("<I", 0xE1A00000))  # nop
            for core in self.machine.cores:
                core.uc.ctl_remove_cache(mod.load_addr, mod.load_addr + len(mod.payload))
                core.uc.ctl_remove_cache(ret_trampoline, ret_trampoline + 4)

            core = self.machine.current
            saved_core_state = (
                core.resume,
                core.waiting,
                core.stop_reason,
                core.halted,
                core.executed,
                core.waits,
                core.sleeping,
                self.machine.time,
                self.machine.last_turn,
            )
            saved_cpsr = core.reg("cpsr")
            saved_regs = {r: core.reg(r) for r in _ALL_ARM_REGS}
            saved_vfp = {r: core.uc.reg_read(r) for r in _VFP_REGS}
            try:
                core.set_reg("cpsr", saved_cpsr & ~0x0700FE20)  # clear IT/J/E/T for ARM entry
                core.set_reg("sp", tmp_stack)
                core.set_reg("lr", ret_trampoline)
                run_res = self.machine.run(
                    mod.entry_addr,
                    until=ret_trampoline,
                    max_instructions=200_000,
                    hot_loop_slices=0,
                )
                ret_val = core.reg("r0")
            finally:
                for reg, val in saved_vfp.items():
                    core.uc.reg_write(reg, val)
                # Restore CPSR BEFORE banked sp/lr so the original mode's registers are written
                core.set_reg("cpsr", saved_cpsr)
                for reg, val in saved_regs.items():
                    core.set_reg(reg, val)
                # Re-apply CPSR after PC because Unicorn's reg_write(PC, even) clears CPSR.T
                core.set_reg("cpsr", saved_cpsr)
                (
                    core.resume,
                    core.waiting,
                    core.stop_reason,
                    core.halted,
                    core.executed,
                    core.waits,
                    core.sleeping,
                    self.machine.time,
                    self.machine.last_turn,
                ) = saved_core_state
                self.machine.current = core

            if run_res.reason != "returned":
                return RamLoadResult(
                    status="faulted",
                    path=path,
                    load_addr=mod.load_addr,
                    payload_size=len(mod.payload),
                    detail=f"ARM payload stopped: {run_res.reason} ({run_res.detail})",
                )
            return RamLoadResult(
                status="loaded_code",
                path=path,
                load_addr=mod.load_addr,
                payload_size=len(mod.payload),
                return_value=ret_val,
                detail=f"executed {len(mod.payload)} B ARM payload @ {mod.entry_addr:#x} -> r0={ret_val:#x}",
            )

        if mod.is_data_only:
            from .lut import FilmRecipe
            try:
                data = json.loads(mod.payload.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("recipe JSON must be an object")
                rcp = FilmRecipe(**{k: v for k, v in data.items() if k in FilmRecipe.__dataclass_fields__})
                lut = rcp.compile_lut(size=17)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError, OverflowError, RecursionError) as err:
                return RamLoadResult(
                    status="rejected_corrupt",
                    path=path,
                    detail=f"invalid recipe data: {err}",
                )

            self.machine.write(mod.load_addr, mod.payload)
            disp = self.machine.models.get("disp")
            if disp is not None:
                disp.lut = lut
            return RamLoadResult(
                status="loaded_data",
                path=path,
                load_addr=mod.load_addr,
                payload_size=len(mod.payload),
                recipe_name=rcp.name,
                detail=f"applied volatile film recipe {rcp.name!r} to DISP LUT (zero eMMC writes)",
            )

        return RamLoadResult(
            status="rejected_corrupt",
            path=path,
            detail=f"unsupported module flags {mod.flags:#x}",
        )
