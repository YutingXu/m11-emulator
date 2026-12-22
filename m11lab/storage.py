# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Virtual eMMC and FAT16/FAT32 image builder for Leica M11 firmware assets.

The M11 stores image-processing parameter maps (``img/data/*.bin``), GUI
assets (``gui/version.bin``, ``gui/icons/question_mark.ycc``, ...), and lens
databases (``lens/LensMaster.llf``, ``*.shb``) in an eMMC partition (GPP3,
partition index 5 in the firmware's ``MWEM`` middleware) formatted as FAT16.

This module builds a sparse in-memory eMMC device with real JEDEC Extended CSD
metadata, Leica partition headers, and standard FAT16/FAT32 volumes populated
directly from a ``.FW`` package, and hooks the ``MWEM`` block-layer functions
so the firmware's own FAT filesystem driver (``BF_Mdf_Wrapper`` / ``FS_*``)
mounts and reads every file natively.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field


SECTOR_SIZE = 512


def _require_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    return value


def _lfn_checksum(short11: bytes) -> int:
    s = 0
    for b in short11:
        s = (((s & 1) << 7) | (s >> 1)) + b
        s &= 0xFF
    return s


def _make_short_name(name: str, used: set[bytes]) -> tuple[bytes, bool]:
    """Return (11-byte 8.3 short name, needs_lfn)."""
    if "." in name:
        stem, ext = name.rsplit(".", 1)
    else:
        stem, ext = name, ""
    valid_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!#$%&'()-@^_`{}~")

    def clean(part: str) -> str:
        return "".join(c for c in part.upper() if c in valid_chars)

    c_stem = clean(stem) or "FILE"
    c_ext = clean(ext)[:3]
    is_exact_83 = (
        name == name.upper()
        and not name.startswith(".")
        and not name.endswith(".")
        and 0 < len(stem) <= 8
        and len(ext) <= 3
        and stem == c_stem
        and ext == c_ext
        and "." not in stem
    )
    if is_exact_83:
        cand = c_stem.ljust(8).encode("ascii") + c_ext.ljust(3).encode("ascii")
        if cand not in used:
            used.add(cand)
            return cand, False
    for n in range(1, 10000):
        suffix = f"~{n}"
        prefix = c_stem[: 8 - len(suffix)]
        cand = (prefix + suffix).ljust(8).encode("ascii") + c_ext.ljust(3).encode("ascii")
        if cand not in used:
            used.add(cand)
            return cand, True
    raise ValueError(f"cannot allocate 8.3 short name for {name!r}")


def _encode_lfn_entries(name: str, short11: bytes) -> bytes:
    """Encode VFAT Long File Name directory entries (in reverse order before 8.3 entry)."""
    if name in (".", "..") or "\x00" in name:
        raise ValueError(f"invalid VFAT filename {name!r}")
    chksum = _lfn_checksum(short11)
    utf16 = name.encode("utf-16-le")
    units = [int.from_bytes(utf16[i : i + 2], "little") for i in range(0, len(utf16), 2)]
    if not units or len(units) > 255:
        raise ValueError(f"VFAT LFN length {len(units)} out of range (1..255 UTF-16 code units)")
    # Pad to multiple of 13 UTF-16 code units: NUL terminator then 0xFFFF
    if len(units) % 13 != 0:
        units.append(0x0000)
        while len(units) % 13 != 0:
            units.append(0xFFFF)
    chunks = [units[i : i + 13] for i in range(0, len(units), 13)]
    out = bytearray()
    total = len(chunks)
    for seq in range(total, 0, -1):
        chunk = chunks[seq - 1]
        order = seq | (0x40 if seq == total else 0x00)
        entry = bytearray(32)
        entry[0] = order
        for i, u in enumerate(chunk[0:5]):
            struct.pack_into("<H", entry, 1 + 2 * i, u)
        entry[11] = 0x0F                                      # ATTR_LONG_NAME
        entry[12] = 0
        entry[13] = chksum
        for i, u in enumerate(chunk[5:11]):
            struct.pack_into("<H", entry, 14 + 2 * i, u)
        struct.pack_into("<H", entry, 26, 0)
        for i, u in enumerate(chunk[11:13]):
            struct.pack_into("<H", entry, 28 + 2 * i, u)
        out.extend(entry)
    return bytes(out)


def _make_dir_entry(short11: bytes, attr: int, first_cluster: int, size: int) -> bytes:
    entry = bytearray(32)
    entry[0:11] = short11
    entry[11] = attr
    struct.pack_into("<H", entry, 20, (first_cluster >> 16) & 0xFFFF)
    struct.pack_into("<H", entry, 22, 0x0000)                 # write time
    struct.pack_into("<H", entry, 24, 0x5821)                 # write date (2024-01-01)
    struct.pack_into("<H", entry, 26, first_cluster & 0xFFFF)
    struct.pack_into("<I", entry, 28, size)
    return bytes(entry)


@dataclass
class _Node:
    is_dir: bool
    data: bytes = b""
    children: dict[str, _Node] = field(default_factory=dict)
    cluster: int = 0


def _find_child_ci(node: _Node, name: str) -> str | None:
    target = name.lower()
    for key in node.children:
        if key.lower() == target:
            return key
    return None


class _FatVolumeBase:
    """Shared directory-tree helpers with case-insensitive collision checks."""

    root: _Node

    @staticmethod
    def _validate_segment(part: str) -> None:
        if (
            not part
            or part[-1] in ". "
            or any(ch < " " or ch in '"*/:<>?\\|' for ch in part)
        ):
            raise ValueError(f"invalid FAT path segment {part!r}")
        try:
            utf16 = part.encode("utf-16-le")
        except UnicodeEncodeError as err:
            raise ValueError(f"invalid FAT path segment {part!r}: {err}") from err
        code_units = len(utf16) // 2
        if not (1 <= code_units <= 255):
            raise ValueError(f"VFAT filename length {code_units} out of range (1..255 UTF-16 code units)")

    def _validate_dir_chain(self, parts: list[str]) -> None:
        for part in parts:
            self._validate_segment(part)
        cur: _Node | None = self.root
        for part in parts:
            if cur is None:
                continue
            existing_key = _find_child_ci(cur, part)
            if existing_key is None:
                cur = None
                continue
            child = cur.children[existing_key]
            if not child.is_dir:
                raise ValueError(f"cannot traverse or create directory {part!r}: {existing_key!r} is a file")
            if existing_key != part:
                raise ValueError(f"directory {part!r} conflicts case-insensitively with {existing_key!r}")
            cur = child

    def _ensure_dir_step(self, cur: _Node, part: str, created: list[tuple[_Node, str]] | None = None) -> _Node:
        self._validate_segment(part)
        existing_key = _find_child_ci(cur, part)
        if existing_key is not None:
            child = cur.children[existing_key]
            if not child.is_dir:
                raise ValueError(f"cannot traverse or create directory {part!r}: {existing_key!r} is a file")
            if existing_key != part:
                raise ValueError(f"directory {part!r} conflicts case-insensitively with {existing_key!r}")
            return child
        child = _Node(is_dir=True)
        cur.children[part] = child
        if created is not None:
            created.append((cur, part))
        return child

    def _mkdir_tracked(self, path: str) -> tuple[_Node, list[tuple[_Node, str]]]:
        if "\x00" in path:
            raise ValueError(f"invalid FAT path {path!r}")
        parts = [p for p in path.strip("/").split("/") if p]
        self._validate_dir_chain(parts)
        created: list[tuple[_Node, str]] = []
        cur = self.root
        for part in parts:
            cur = self._ensure_dir_step(cur, part, created)
        return cur, created

    def mkdir(self, path: str) -> _Node:
        node, _created = self._mkdir_tracked(path)
        return node

    def _add_file_tracked(self, path: str, data: bytes) -> list[tuple[_Node, str]]:
        if "\x00" in path:
            raise ValueError(f"invalid FAT path {path!r}")
        parts = [p for p in path.strip("/").split("/") if p]
        if not parts:
            raise ValueError("empty file path")
        for part in parts:
            self._validate_segment(part)
        self._validate_dir_chain(parts[:-1])
        leaf = parts[-1]
        # Check leaf collision if all parent directories already exist
        cur: _Node | None = self.root
        for part in parts[:-1]:
            existing_key = _find_child_ci(cur, part)
            if existing_key is None:
                cur = None
                break
            cur = cur.children[existing_key]
        if cur is not None:
            existing_leaf = _find_child_ci(cur, leaf)
            if existing_leaf is not None:
                raise ValueError(f"duplicate entry {leaf!r} conflicts with existing {existing_leaf!r}")
        raw = bytes(data)
        created: list[tuple[_Node, str]] = []
        parent = self.root
        for part in parts[:-1]:
            parent = self._ensure_dir_step(parent, part, created)
        parent.children[leaf] = _Node(is_dir=False, data=raw)
        created.append((parent, leaf))
        return created

    def add_file(self, path: str, data: bytes) -> None:
        self._add_file_tracked(path, data)


class Fat16Volume(_FatVolumeBase):
    """In-memory FAT16 filesystem builder emitting sparse 512-byte sectors.

    Default geometry matches the Leica M11 GPP3 partition layout (16 KiB
    clusters = 32 sectors/cluster, 512 root directory entries, 256 MiB total).
    """

    def __init__(self, total_sectors: int = 0x7FFE0, sectors_per_cluster: int = 32,
                 root_entries: int = 512, label: str = "SETTINGS M",
                 hidden_sectors: int = 0):
        total_sectors = _require_int("total_sectors", total_sectors)
        sectors_per_cluster = _require_int("sectors_per_cluster", sectors_per_cluster)
        root_entries = _require_int("root_entries", root_entries)
        hidden_sectors = _require_int("hidden_sectors", hidden_sectors)
        if not (1 <= total_sectors <= 0xFFFFFFFF):
            raise ValueError(f"total_sectors must be in 1..0xFFFFFFFF, got {total_sectors!r}")
        if not (1 <= sectors_per_cluster <= 128) or (sectors_per_cluster & (sectors_per_cluster - 1)) != 0:
            raise ValueError(f"sectors_per_cluster must be a power of 2 in 1..128, got {sectors_per_cluster!r}")
        if not (1 <= root_entries <= 0xFFFF):
            raise ValueError(f"root_entries must be in 1..65535, got {root_entries!r}")
        if not (0 <= hidden_sectors <= 0xFFFFFFFF):
            raise ValueError(f"hidden_sectors must be in 0..0xFFFFFFFF, got {hidden_sectors!r}")
        self.total_sectors = total_sectors
        self.spc = sectors_per_cluster
        self.root_entries = root_entries
        self.label = label[:11].ljust(11)
        self.hidden_sectors = hidden_sectors
        self.root = _Node(is_dir=True)

    def build_sectors(self) -> dict[int, bytearray]:
        """Build the FAT16 volume and return a sparse map of sector -> 512 bytes."""
        rsvd = 1
        num_fats = 2
        root_dir_sectors = (self.root_entries * 32 + SECTOR_SIZE - 1) // SECTOR_SIZE
        cluster_bytes = self.spc * SECTOR_SIZE
        # Compute FAT size in sectors for FAT16
        approx_clusters = (self.total_sectors - rsvd - root_dir_sectors) // self.spc
        fat_sectors = ((approx_clusters + 2) * 2 + SECTOR_SIZE - 1) // SECTOR_SIZE
        data_start = rsvd + num_fats * fat_sectors + root_dir_sectors
        total_clusters = (self.total_sectors - data_start) // self.spc
        if not (4085 <= total_clusters <= 65524):
            raise ValueError(f"FAT16 cluster count out of range: {total_clusters}")

        fat = [0] * (total_clusters + 2)
        fat[0] = 0xFFF8
        fat[1] = 0xFFFF
        next_cluster = 2
        sectors: dict[int, bytearray] = {}

        def write_bytes(start_sector: int, data: bytes) -> None:
            for i in range(0, len(data), SECTOR_SIZE):
                chunk = data[i : i + SECTOR_SIZE]
                if any(chunk):
                    sec = bytearray(SECTOR_SIZE)
                    sec[: len(chunk)] = chunk
                    sectors[start_sector + i // SECTOR_SIZE] = sec

        def alloc_chain(data: bytes) -> int:
            nonlocal next_cluster
            if not data:
                return 0
            count = (len(data) + cluster_bytes - 1) // cluster_bytes
            first = next_cluster
            if first + count > total_clusters + 2:
                raise ValueError("FAT16 volume out of space")
            for idx in range(count):
                c = first + idx
                fat[c] = (c + 1) if idx + 1 < count else 0xFFFF
                chunk = data[idx * cluster_bytes : (idx + 1) * cluster_bytes]
                write_bytes(data_start + (c - 2) * self.spc, chunk)
            next_cluster += count
            return first

        def build_dir(node: _Node, parent_cluster: int, is_root: bool) -> bytes:
            buf = bytearray()
            used: set[bytes] = set()
            if is_root:
                buf.extend(_make_dir_entry(self.label.encode("ascii"), 0x08, 0, 0))
            else:
                buf.extend(_make_dir_entry(b".          ", 0x10, node.cluster, 0))
                buf.extend(_make_dir_entry(b"..         ", 0x10, parent_cluster, 0))
            for name, child in sorted(node.children.items()):
                short11, needs_lfn = _make_short_name(name, used)
                if child.is_dir:
                    build_dir_recursive(child, 0 if is_root else node.cluster)
                    if needs_lfn:
                        buf.extend(_encode_lfn_entries(name, short11))
                    buf.extend(_make_dir_entry(short11, 0x10, child.cluster, 0))
                else:
                    first = alloc_chain(child.data)
                    if needs_lfn:
                        buf.extend(_encode_lfn_entries(name, short11))
                    buf.extend(_make_dir_entry(short11, 0x20, first, len(child.data)))
            return bytes(buf)

        def build_dir_recursive(node: _Node, parent_cluster: int) -> bytes:
            nonlocal next_cluster
            # Reserve the directory's first cluster now so '.' points to it accurately.
            if next_cluster >= total_clusters + 2:
                raise ValueError("FAT16 volume out of space")
            first = next_cluster
            node.cluster = first
            next_cluster += 1
            fat[first] = 0xFFFF
            raw = build_dir(node, parent_cluster, is_root=False)
            if len(raw) <= cluster_bytes:
                write_bytes(data_start + (first - 2) * self.spc, raw)
            else:
                # Write first cluster, allocate continuation chain for rest
                write_bytes(data_start + (first - 2) * self.spc, raw[:cluster_bytes])
                rest = raw[cluster_bytes:]
                rest_first = alloc_chain(rest)
                fat[first] = rest_first
            return raw

        root_bytes = build_dir(self.root, 0, is_root=True)
        # Enforce the exact BPB_RootEntCnt entry cap (not rounded up to whole sectors).
        if len(root_bytes) > self.root_entries * 32:
            raise ValueError(
                f"FAT16 root directory overflow: {len(root_bytes) // 32} entries exceed root_entries={self.root_entries}"
            )
        write_bytes(rsvd + num_fats * fat_sectors, root_bytes)

        # Boot sector (BPB)
        bpb = bytearray(SECTOR_SIZE)
        bpb[0:3] = b"\xEB\x3C\x90"
        bpb[3:11] = b"MSDOS5.0"
        struct.pack_into("<H", bpb, 11, SECTOR_SIZE)
        bpb[13] = self.spc
        struct.pack_into("<H", bpb, 14, rsvd)
        bpb[16] = num_fats
        struct.pack_into("<H", bpb, 17, self.root_entries)
        struct.pack_into("<H", bpb, 19, self.total_sectors if self.total_sectors < 65536 else 0)
        bpb[21] = 0xF8
        struct.pack_into("<H", bpb, 22, fat_sectors)
        struct.pack_into("<H", bpb, 24, 63)
        struct.pack_into("<H", bpb, 26, 255)
        struct.pack_into("<I", bpb, 28, self.hidden_sectors)
        struct.pack_into("<I", bpb, 32, 0 if self.total_sectors < 65536 else self.total_sectors)
        bpb[36] = 0x80
        bpb[38] = 0x29
        struct.pack_into("<I", bpb, 39, 0x4D313121)
        bpb[43:54] = self.label.encode("ascii")
        bpb[54:62] = b"FAT16   "
        bpb[510] = 0x55
        bpb[511] = 0xAA
        sectors[0] = bpb

        # Two FAT copies
        fat_bytes = struct.pack(f"<{len(fat)}H", *fat)
        write_bytes(rsvd, fat_bytes)
        write_bytes(rsvd + fat_sectors, fat_bytes)
        return sectors


class Fat32Volume(_FatVolumeBase):
    """Spec-compliant sparse FAT32 volume builder (for UDA and SD1)."""

    def __init__(self, total_sectors: int = 0x620000, sectors_per_cluster: int = 64,
                 label: str = "LEICA M11", hidden_sectors: int = 0):
        total_sectors = _require_int("total_sectors", total_sectors)
        sectors_per_cluster = _require_int("sectors_per_cluster", sectors_per_cluster)
        hidden_sectors = _require_int("hidden_sectors", hidden_sectors)
        if not (1 <= total_sectors <= 0xFFFFFFFF):
            raise ValueError(f"total_sectors must be in 1..0xFFFFFFFF, got {total_sectors!r}")
        if not (1 <= sectors_per_cluster <= 128) or (sectors_per_cluster & (sectors_per_cluster - 1)) != 0:
            raise ValueError(f"sectors_per_cluster must be a power of 2 in 1..128, got {sectors_per_cluster!r}")
        if not (0 <= hidden_sectors <= 0xFFFFFFFF):
            raise ValueError(f"hidden_sectors must be in 0..0xFFFFFFFF, got {hidden_sectors!r}")
        self.total_sectors = total_sectors
        self.spc = sectors_per_cluster
        self.label = label[:11].ljust(11)
        self.hidden_sectors = hidden_sectors
        self.root = _Node(is_dir=True)

    def build_volume(self) -> tuple[dict[int, bytearray], list[tuple[int, int, bytes]]]:
        """Build FAT32 metadata sectors plus zero-copy file data extents.

        Returns ``(sectors, extents)`` where ``extents`` is a list of
        ``(rel_start_sector, sector_count, backing_bytes)`` for file payloads.
        """
        rsvd = 32
        num_fats = 2
        cluster_bytes = self.spc * SECTOR_SIZE
        approx_clusters = (self.total_sectors - rsvd) // self.spc
        fat_sectors = ((approx_clusters + 2) * 4 + SECTOR_SIZE - 1) // SECTOR_SIZE
        data_start = rsvd + num_fats * fat_sectors
        total_clusters = (self.total_sectors - data_start) // self.spc
        if total_clusters < 65525:
            raise ValueError(f"FAT32 cluster count too small: {total_clusters}")
        if total_clusters > 0x0FFFFFF4:
            raise ValueError(f"FAT32 cluster count too large: {total_clusters}")
        sectors: dict[int, bytearray] = {}
        extents: list[tuple[int, int, bytes]] = []

        def set_fat(cluster: int, value: int) -> None:
            byte_off = cluster * 4
            rel_sec = byte_off // SECTOR_SIZE
            in_sec = byte_off % SECTOR_SIZE
            for fat_base in (rsvd, rsvd + fat_sectors):
                sec = sectors.get(fat_base + rel_sec)
                if sec is None:
                    sec = bytearray(SECTOR_SIZE)
                    sectors[fat_base + rel_sec] = sec
                struct.pack_into("<I", sec, in_sec, value & 0x0FFFFFFF)

        def write_meta_bytes(start_sector: int, data: bytes) -> None:
            for i in range(0, len(data), SECTOR_SIZE):
                chunk = data[i : i + SECTOR_SIZE]
                if any(chunk):
                    sec = bytearray(SECTOR_SIZE)
                    sec[: len(chunk)] = chunk
                    sectors[start_sector + i // SECTOR_SIZE] = sec

        # Reserve FAT[0], FAT[1], and root cluster 2
        set_fat(0, 0x0FFFFFF8)
        set_fat(1, 0x0FFFFFFF)
        set_fat(2, 0x0FFFFFFF)
        next_cluster = 3

        def alloc_file_chain(data: bytes) -> int:
            nonlocal next_cluster
            if not data:
                return 0
            count = (len(data) + cluster_bytes - 1) // cluster_bytes
            first = next_cluster
            if first + count > total_clusters + 2:
                raise ValueError("FAT32 volume out of space")
            for idx in range(count):
                c = first + idx
                set_fat(c, (c + 1) if idx + 1 < count else 0x0FFFFFFF)
            next_cluster += count
            sec_count = (len(data) + SECTOR_SIZE - 1) // SECTOR_SIZE
            extents.append((data_start + (first - 2) * self.spc, sec_count, data))
            return first

        def write_dir_chain(first_cluster: int, raw: bytes) -> None:
            nonlocal next_cluster
            if len(raw) <= cluster_bytes:
                write_meta_bytes(data_start + (first_cluster - 2) * self.spc, raw)
                return
            write_meta_bytes(data_start + (first_cluster - 2) * self.spc, raw[:cluster_bytes])
            prev = first_cluster
            pos = cluster_bytes
            while pos < len(raw):
                if next_cluster >= total_clusters + 2:
                    raise ValueError("FAT32 volume out of space")
                c = next_cluster
                next_cluster += 1
                set_fat(prev, c)
                set_fat(c, 0x0FFFFFFF)
                write_meta_bytes(data_start + (c - 2) * self.spc, raw[pos : pos + cluster_bytes])
                prev = c
                pos += cluster_bytes

        def build_dir(node: _Node, parent_cluster: int, is_root: bool) -> bytes:
            nonlocal next_cluster
            buf = bytearray()
            used: set[bytes] = set()
            if is_root:
                buf.extend(_make_dir_entry(self.label.encode("ascii"), 0x08, 0, 0))
            else:
                buf.extend(_make_dir_entry(b".          ", 0x10, node.cluster, 0))
                buf.extend(_make_dir_entry(b"..         ", 0x10, parent_cluster, 0))
            for name, child in sorted(node.children.items()):
                short11, needs_lfn = _make_short_name(name, used)
                if child.is_dir:
                    if next_cluster >= total_clusters + 2:
                        raise ValueError("FAT32 volume out of space")
                    child.cluster = next_cluster
                    next_cluster += 1
                    set_fat(child.cluster, 0x0FFFFFFF)
                    child_raw = build_dir(child, 0 if is_root else node.cluster, is_root=False)
                    write_dir_chain(child.cluster, child_raw)
                    if needs_lfn:
                        buf.extend(_encode_lfn_entries(name, short11))
                    buf.extend(_make_dir_entry(short11, 0x10, child.cluster, 0))
                else:
                    first = alloc_file_chain(child.data)
                    if needs_lfn:
                        buf.extend(_encode_lfn_entries(name, short11))
                    buf.extend(_make_dir_entry(short11, 0x20, first, len(child.data)))
            return bytes(buf)

        self.root.cluster = 2
        root_raw = build_dir(self.root, 0, is_root=True)
        write_dir_chain(2, root_raw)

        # Boot sector (sector 0) and backup (sector 6)
        bpb = bytearray(SECTOR_SIZE)
        bpb[0:3] = b"\xEB\x58\x90"
        bpb[3:11] = b"MSDOS5.0"
        struct.pack_into("<H", bpb, 11, SECTOR_SIZE)
        bpb[13] = self.spc
        struct.pack_into("<H", bpb, 14, rsvd)
        bpb[16] = num_fats
        struct.pack_into("<H", bpb, 17, 0)                    # root_ent_cnt = 0 for FAT32
        struct.pack_into("<H", bpb, 19, 0)
        bpb[21] = 0xF8
        struct.pack_into("<H", bpb, 22, 0)                    # FATSz16 = 0
        struct.pack_into("<H", bpb, 24, 63)
        struct.pack_into("<H", bpb, 26, 255)
        struct.pack_into("<I", bpb, 28, self.hidden_sectors)
        struct.pack_into("<I", bpb, 32, self.total_sectors)
        struct.pack_into("<I", bpb, 36, fat_sectors)          # BPB_FATSz32
        struct.pack_into("<H", bpb, 40, 0)                    # ExtFlags
        struct.pack_into("<H", bpb, 42, 0)                    # FSVer
        struct.pack_into("<I", bpb, 44, 2)                    # RootClus = 2
        struct.pack_into("<H", bpb, 48, 1)                    # FSInfo = 1
        struct.pack_into("<H", bpb, 50, 6)                    # BkBootSec = 6
        bpb[64] = 0x80
        bpb[66] = 0x29
        struct.pack_into("<I", bpb, 67, 0x4D313100)
        bpb[71:82] = self.label.encode("ascii")
        bpb[82:90] = b"FAT32   "
        bpb[510] = 0x55
        bpb[511] = 0xAA
        sectors[0] = bpb
        sectors[6] = bytearray(bpb)

        # FSInfo (sector 1) and backup (sector 7)
        fsi = bytearray(SECTOR_SIZE)
        struct.pack_into("<I", fsi, 0, 0x41615252)            # FSI_LeadSig
        struct.pack_into("<I", fsi, 484, 0x61417272)          # FSI_StrucSig
        struct.pack_into("<I", fsi, 488, max(0, total_clusters - (next_cluster - 2)))
        nxt_free = next_cluster if next_cluster < total_clusters + 2 else 0xFFFFFFFF
        struct.pack_into("<I", fsi, 492, nxt_free)            # FSI_Nxt_Free
        struct.pack_into("<I", fsi, 508, 0xAA550000)          # FSI_TrailSig
        sectors[1] = fsi
        sectors[7] = bytearray(fsi)
        return sectors, extents

    def build_sectors(self) -> dict[int, bytearray]:
        sectors, extents = self.build_volume()
        for rel_sec, _count, data in extents:
            for i in range(0, len(data), SECTOR_SIZE):
                chunk = data[i : i + SECTOR_SIZE]
                if any(chunk):
                    sec = bytearray(SECTOR_SIZE)
                    sec[: len(chunk)] = chunk
                    sectors[rel_sec + i // SECTOR_SIZE] = sec
        return sectors


class VirtualEmmc:
    """Sparse multi-partition virtual eMMC device for the Leica M11.

    Hardware partition indices match the firmware's ``MWEM`` convention:
    0=UDA, 1=BOOT1, 2=BOOT2, 3=GPP1, 4=GPP2, 5=GPP3, 6=GPP4, 7=RPMB.
    """

    UDA, BOOT1, BOOT2, GPP1, GPP2, GPP3, GPP4, RPMB = range(8)

    DEFAULT_GPP_SIZES_MB = (512, 512, 256, 512)
    # Verified in CM0 NOVA (0x3FFE3948..0x3FFE3A9C): 6 LE u32 words matching
    # big-endian "LeicaLeicaLeicaLeicaBOOT" -> bytes "cieLieLaeLacLaciacieTOOB".
    BOOT1_MAGIC = struct.pack(
        "<6I", 0x4C656963, 0x614C6569, 0x63614C65, 0x6963614C, 0x65696361, 0x424F4F54
    )

    def __init__(
        self,
        uda_mb: int = 4096,
        boot_mb: int = 4,
        gpp_mb: int | None = None,
        gpp_sizes_mb: tuple[int, int, int, int] | None = None,
    ):
        uda_mb = _require_int("uda_mb", uda_mb)
        boot_mb = _require_int("boot_mb", boot_mb)
        if uda_mb <= 0 or uda_mb * 2048 > 0xFFFFFFFF:
            raise ValueError(f"uda_mb must be positive and fit in 32-bit sector count, got {uda_mb!r}")
        if not (1 <= boot_mb <= 31):
            raise ValueError(f"boot_mb must be in 1..31, got {boot_mb!r}")
        self.uda_mb = uda_mb
        self.boot_mb = boot_mb
        if gpp_sizes_mb is not None:
            sizes = tuple(gpp_sizes_mb)
            if len(sizes) != 4:
                raise ValueError(f"gpp_sizes_mb must be 4 positive MiB values, got {gpp_sizes_mb!r}")
            validated: list[int] = []
            for s in sizes:
                sv = _require_int("gpp_sizes_mb entry", s)
                if sv <= 0 or sv * 2048 > 0xFFFFFFFF or sv * 2 > 0xFFFFFF:
                    raise ValueError(f"gpp_sizes_mb must be 4 positive MiB values fitting in 32-bit sectors, got {gpp_sizes_mb!r}")
                validated.append(sv)
            self.gpp_sizes_mb = tuple(validated)
            if gpp_mb is not None:
                gm = _require_int("gpp_mb", gpp_mb)
                if gm <= 0 or gm * 2048 > 0xFFFFFFFF or gm * 2 > 0xFFFFFF:
                    raise ValueError(f"gpp_mb must be positive and fit in 32-bit sectors, got {gpp_mb!r}")
                self.gpp_mb = gm
            else:
                self.gpp_mb = self.gpp_sizes_mb[2]
        elif gpp_mb is not None:
            gm = _require_int("gpp_mb", gpp_mb)
            if gm <= 0 or gm * 2048 > 0xFFFFFFFF or gm * 2 > 0xFFFFFF:
                raise ValueError(f"gpp_mb must be positive and fit in 32-bit sectors, got {gpp_mb!r}")
            self.gpp_mb = gm
            self.gpp_sizes_mb = (self.gpp_mb, self.gpp_mb, self.gpp_mb, self.gpp_mb)
        else:
            self.gpp_sizes_mb = self.DEFAULT_GPP_SIZES_MB
            self.gpp_mb = self.gpp_sizes_mb[2]
        self.current_partition = self.UDA
        self.partitions: dict[int, dict[int, bytearray]] = {i: {} for i in range(8)}
        self.ext_csd = bytearray(512)
        self.cid = bytes.fromhex("1501004d313156450012345678010000")
        self.csd = bytes.fromhex("d02701320f5903fff6dbffef8e404000")
        self.reads = 0
        self.writes = 0
        self.bounds_errors = 0
        self._init_ext_csd()
        self._init_leica_headers()

    def _init_ext_csd(self) -> None:
        uda_sectors = self.uda_mb * 2048
        struct.pack_into("<I", self.ext_csd, 212, uda_sectors)  # SEC_COUNT
        self.ext_csd[226] = max(1, self.boot_mb * 8)            # BOOT_SIZE_MULT (128 KiB units)
        self.ext_csd[221] = 1                                   # HC_WP_GRP_SIZE
        self.ext_csd[224] = 1                                   # HC_ERASE_GRP_SIZE
        # GP_SIZE_MULT_1..4 (512 KiB units -> size_mb * 2)
        for off, size_mb in zip((143, 146, 149, 152), self.gpp_sizes_mb):
            mult = size_mb * 2
            self.ext_csd[off] = mult & 0xFF
            self.ext_csd[off + 1] = (mult >> 8) & 0xFF
            self.ext_csd[off + 2] = (mult >> 16) & 0xFF
        self.ext_csd[155] = 1                                   # PARTITION_SETTING_COMPLETED
        self.ext_csd[160] = 0x07                                # PARTITIONING_SUPPORT
        self.ext_csd[179] = 0x00                                # PARTITION_CONFIG (UDA)
        self.ext_csd[192] = 0x08                                # EXT_CSD_REV (eMMC 5.1)

    def _init_leica_headers(self) -> None:
        # UDA header at sector 0xD0000: "UDA1", "UDA2", count=2 (only when UDA is large enough)
        if 0xD0000 < self.uda_mb * 2048:
            uda_hdr = bytearray(SECTOR_SIZE)
            struct.pack_into("<III", uda_hdr, 0, 0x55444131, 0x55444132, 2)
            self.partitions[self.UDA][0xD0000] = uda_hdr
        # GPP3 header at sector 0: "GPP3", 0, count=1
        gpp3_hdr = bytearray(SECTOR_SIZE)
        struct.pack_into("<III", gpp3_hdr, 0, 0x47505033, 0, 1)
        self.partitions[self.GPP3][0] = gpp3_hdr
        # GPP4 header at sector 0: "GPP4", 0, count=1
        gpp4_hdr = bytearray(SECTOR_SIZE)
        struct.pack_into("<III", gpp4_hdr, 0, 0x47505034, 0, 1)
        self.partitions[self.GPP4][0] = gpp4_hdr

    def partition_size_mb(self, part: int | None = None) -> int:
        p = self.current_partition if part is None else part
        if p == self.UDA:
            return self.uda_mb
        if p in (self.BOOT1, self.BOOT2):
            return self.boot_mb
        if p in (self.GPP1, self.GPP2, self.GPP3, self.GPP4):
            return self.gpp_sizes_mb[p - self.GPP1]
        if p == self.RPMB:
            return 4
        raise ValueError(f"invalid eMMC partition index {p}")

    def mount_volume(self, part: int, start_sector: int, volume: Fat16Volume | Fat32Volume) -> None:
        """Write a built FAT volume into ``part`` starting at ``start_sector``."""
        max_sectors = self.partition_size_mb(part) << 11
        if start_sector < 0 or start_sector + volume.total_sectors > max_sectors:
            raise ValueError(
                f"volume range [{start_sector}, {start_sector + volume.total_sectors}) "
                f"exceeds partition {part} size ({max_sectors} sectors)"
            )
        built = volume.build_sectors()  # may raise: keep the old volume until it succeeds
        target = self.partitions[part]
        end_sector = start_sector + volume.total_sectors
        for sector in [s for s in target if start_sector <= s < end_sector]:
            del target[sector]
        for rel_sec, data in built.items():
            target[start_sector + rel_sec] = data

    def populate_from_firmware(self, fw, lut=None, r2y_patch=None) -> int:
        """Populate GPP3 (partition 5) with all parameter, lens, and GUI assets from ``fw``.

        When ``lut`` (a ``CubeLut``) is supplied, ``img/data/R2Y_CC0_CM.bin`` is
        transformed with ``lut``'s linear 3x3 color matrix so the camera's own
        SC2000A ISP loads the custom color transform. When ``r2y_patch`` is
        supplied, it is called with the parsed ``R2yFile`` for ``img/data/r2y.bin``
        so custom native tone/saturation tables are written into GPP3.

        Returns the number of files placed into GPP3.
        """
        vol = Fat16Volume(total_sectors=0x7FFE0, sectors_per_cluster=32,
                          root_entries=512, label="SETTINGS M")
        vol.mkdir("settings/permanent")
        vol.mkdir("settings/episodic")
        # Presence of /settings/permanent/settings.lcse unlocks CfgCalibAdjParamData
        # storage access (0x4331ec2c) for ISP parameter maps, LensMaster, and GUI assets.
        vol.add_file(
            "settings/permanent/settings.lcse",
            b'{"Camera":"LEICA M11","Version":1,"Settings":{}}\n',
        )
        vol.mkdir("lens")
        vol.mkdir("img/data")
        vol.mkdir("img/calib")
        vol.mkdir("gui/icons")
        count = 0
        default_sdm: bytes | None = None
        for entry in fw.image.entries:
            if not entry.name:
                continue
            data = fw.image.read(entry)
            if entry.type in (0x02030001, 0x02031001, 0x02033001):
                path = f"lens/{entry.name}"
            else:
                path = entry.name
            if lut is not None and path == "img/data/R2Y_CC0_CM.bin":
                from .lut import apply_lut_to_r2y_cc_matrix
                data = apply_lut_to_r2y_cc_matrix(data, lut)
            if r2y_patch is not None and path == "img/data/r2y.bin":
                from .r2y import R2yFile
                r2y = R2yFile.parse(data)
                r2y_patch(r2y)
                data = r2y.to_bytes()
            vol.add_file(path, data)
            if path == "img/data/default_sdm.bin":
                default_sdm = data
            count += 1
        # Provide a synthetic factory sensor data map from default_sdm.bin so
        # img_parameter_load_map and sys_optical_liveview can run without per-unit calib data.
        if default_sdm is not None:
            vol.add_file("img/calib/sdm.bin", default_sdm)
            count += 1
        # GPP3 FAT16 volume starts at sector 0x20 (per 0x413f3100)
        self.mount_volume(self.GPP3, 0x20, vol)
        # UDA FAT32 volume starts at sector 0xD2020 (0xD0020 + 0x2000 boundary offset)
        self.mount_volume(
            self.UDA,
            0xD2020,
            Fat32Volume(total_sectors=0x620000, label="LEICA M11", hidden_sectors=0xD2020),
        )
        return count

    def populate_boot_slots(
        self,
        fw,
        *,
        active_slot: int | None = None,
        gpp4_fw_bytes: bytes | None = None,
    ) -> dict[str, int]:
        """Populate realistic ``BOOT1``, ``BOOT2``, ``GPP4``, and active ``GPP1``/``GPP2`` images.

        Matches the exact binary structures verified from ``str_if_copy_all_fw_components``
        (``0x412f92c0..0x412f9b70``), ``CM0 NOVA`` (``0x3ffe34ce..0x3ffe3a9c``), and the
        M11 Bootloader (``0x40000ec8..0x40001598``):
        - ``BOOT1`` sector 0: ``+0x0C = CM0-Size``, ``+0x10 = CM0-Offset``
          (``0x00000800`` for Slot A / ``0x00040800`` for Slot B), ``+0x14 = CM0-SizeCopy``,
          ``+0x18 = CM0-OffsetCopy``, ``+0x20:0x38 = BOOT1_MAGIC``, and ``+0x40:0x4C``
          = ``(active_pt_copy=0, pt0_sector=0, pt1_sector=0x44)``, with ``CM0 NOVA``
          placed at both ``CM0-Offset >> 9`` and ``CM0-OffsetCopy >> 9``.
        - ``BOOT2`` sector 0: ``0x41505031`` (``APP1`` -> ``GPP1``) or ``0x41505032`` (``APP2`` -> ``GPP2``).
        - Active ``GPP1`` (or ``GPP2``): ``0x44``-sector (``0x8800``-byte) partition table
          holding 16 entries of ``0x870`` bytes (``0x8700`` bytes total) with
          ``+0x00 = assigned_flag (1)``, ``+0x08 = load_addr``, ``+0x0C = entry_addr``,
          ``+0x10 = start_sector``, ``+0x14 = byte_size``, ``+0x18 = sector_count`` for
          Bootloader (0), RTOS (2), Linux (5), and Initramfs (6), written to PT0 (sector 0)
          and PT1 (sector ``0x44``).
        - ``GPP4`` active slot (sector ``0`` for Slot A, ``0x40000`` for Slot B): either
          zeroed length header (``len = 0``) when ``gpp4_fw_bytes is None``, or a 512-byte
          length-prefixed ``.FW`` payload followed by ``gpp4_fw_bytes`` at ``header_sector + 1``.
        """
        from .firmware import TYPE_BOOTLOADER, TYPE_CM0, TYPE_INITRAMFS, TYPE_LINUX, TYPE_RTOS

        slot = self.GPP1 if active_slot is None else active_slot
        if slot not in (self.GPP1, self.GPP2):
            raise ValueError(f"active_slot must be GPP1 ({self.GPP1}) or GPP2 ({self.GPP2}), got {slot}")
        is_slot_b = (slot == self.GPP2)

        bl_base = fw.profile.bootloader_base if getattr(fw, "profile", None) else 0x40000000
        rtos_base = fw.profile.rtos_base if getattr(fw, "profile", None) else 0x41000000

        # 1. BOOT1 header + CM0 NOVA images (active + copy)
        cm0_data = fw.image.read(fw.image.find(type=TYPE_CM0))
        cm0_offset = 0x00040800 if is_slot_b else 0x00000800
        cm0_offset_copy = 0x00000800 if is_slot_b else 0x00040800
        boot1_hdr = bytearray(SECTOR_SIZE * 2)
        struct.pack_into("<IIII", boot1_hdr, 0x0C, len(cm0_data), cm0_offset, len(cm0_data), cm0_offset_copy)
        boot1_hdr[0x20:0x38] = self.BOOT1_MAGIC
        struct.pack_into("<III", boot1_hdr, 0x40, 0, 0, 0x44)
        self.write_sectors(0, bytes(boot1_hdr), self.BOOT1)
        cm0_padded = cm0_data + b"\x00" * ((SECTOR_SIZE - len(cm0_data) % SECTOR_SIZE) % SECTOR_SIZE)
        self.write_sectors(cm0_offset // SECTOR_SIZE, cm0_padded, self.BOOT1)
        self.write_sectors(cm0_offset_copy // SECTOR_SIZE, cm0_padded, self.BOOT1)

        # 2. BOOT2 active slot magic
        boot2 = bytearray(SECTOR_SIZE)
        struct.pack_into("<I", boot2, 0, 0x41505032 if is_slot_b else 0x41505031)
        self.write_sectors(0, bytes(boot2), self.BOOT2)

        # 3. Active GPP1/GPP2 partition table (0x44 sectors = 0x8800 B, 16 x 0x870 entries)
        pt = bytearray(0x44 * SECTOR_SIZE)
        components = [
            (0, "bootloader", fw.image.read(fw.image.find(type=TYPE_BOOTLOADER)), bl_base, bl_base),
            (2, "rtos", fw.image.read(fw.image.find(type=TYPE_RTOS)), rtos_base, rtos_base),
            (5, "linux", fw.image.read(fw.image.find(type=TYPE_LINUX)), 0x48008000, 0x48008000),
            (6, "initramfs", fw.image.read(fw.image.find(type=TYPE_INITRAMFS)), 0x4A000000, 0),
        ]
        cur_sector = 0x100
        summary: dict[str, int] = {"cm0_bytes": len(cm0_data)}
        for idx, name, blob, load_addr, entry_addr in components:
            sec_count = (len(blob) + SECTOR_SIZE - 1) // SECTOR_SIZE
            slot_sectors = (sec_count + 15) & ~15
            slot_bytes = slot_sectors * SECTOR_SIZE
            off = idx * 0x870
            # +0x00 is max_partition_bytes (non-zero also marks the slot assigned
            # for CM0 0x3FFE34CE and bounds str_if_write_fw_component 0x412F89AC).
            struct.pack_into("<IIII", pt, off + 0x00, slot_bytes, 0, load_addr, entry_addr)
            struct.pack_into("<III", pt, off + 0x10, cur_sector, len(blob), sec_count)
            padded = blob + b"\x00" * (sec_count * SECTOR_SIZE - len(blob))
            self.write_sectors(cur_sector, padded, slot)
            summary[f"{name}_sectors"] = sec_count
            cur_sector += slot_sectors
        self.write_sectors(0, bytes(pt), slot)
        self.write_sectors(0x44, bytes(pt), slot)

        # 4. GPP4 active slot header (clear 0x47505034 so str_if_copy_fw_file does not read 1.196 GB)
        gpp4_hdr_sector = 0x40000 if is_slot_b else 0
        if gpp4_fw_bytes is not None:
            hdr = bytearray(SECTOR_SIZE)
            struct.pack_into("<I", hdr, 0, len(gpp4_fw_bytes))
            self.write_sectors(gpp4_hdr_sector, bytes(hdr), self.GPP4)
            fw_padded = gpp4_fw_bytes + b"\x00" * ((SECTOR_SIZE - len(gpp4_fw_bytes) % SECTOR_SIZE) % SECTOR_SIZE)
            if fw_padded:
                self.write_sectors(gpp4_hdr_sector + 1, fw_padded, self.GPP4)
            summary["gpp4_fw_bytes"] = len(gpp4_fw_bytes)
        else:
            self.write_sectors(gpp4_hdr_sector, b"\x00" * SECTOR_SIZE, self.GPP4)
            summary["gpp4_fw_bytes"] = 0
        return summary

    def read_sectors(self, sector: int, count: int, part: int | None = None) -> bytes:
        p = self.current_partition if part is None else part
        max_sectors = self.partition_size_mb(p) << 11
        if sector < 0 or count < 0 or sector + count > max_sectors:
            self.bounds_errors += 1
            raise ValueError(
                f"eMMC read out of bounds on part {p}: sector={sector} count={count} max={max_sectors}"
            )
        if count == 0:
            return b""
        self.reads += count
        store = self.partitions[p]
        out = bytearray(count * SECTOR_SIZE)
        for i in range(count):
            sec = store.get(sector + i)
            if sec is not None:
                out[i * SECTOR_SIZE : (i + 1) * SECTOR_SIZE] = sec
        return bytes(out)

    def write_sectors(self, sector: int, data: bytes, part: int | None = None) -> None:
        if len(data) % SECTOR_SIZE != 0:
            raise ValueError(f"eMMC write data length {len(data)} is not a multiple of {SECTOR_SIZE}")
        p = self.current_partition if part is None else part
        count = len(data) // SECTOR_SIZE
        max_sectors = self.partition_size_mb(p) << 11
        if sector < 0 or sector + count > max_sectors:
            self.bounds_errors += 1
            raise ValueError(
                f"eMMC write out of bounds on part {p}: sector={sector} count={count} max={max_sectors}"
            )
        if count == 0:
            return
        self.writes += count
        store = self.partitions[p]
        for i in range(count):
            chunk = data[i * SECTOR_SIZE : (i + 1) * SECTOR_SIZE]
            if any(chunk):
                store[sector + i] = bytearray(chunk)
            else:
                store.pop(sector + i, None)


def attach_mwem(machine, emmc: VirtualEmmc, hooks: dict[str, int]) -> None:
    """Attach ``emmc`` underneath the firmware's ``MWEM`` eMMC middleware.

    ``hooks`` supplies the firmware-specific addresses of the MWEM state block
    and low-level block functions (from ``Profile.mwem``).
    """
    state_addr = hooks["state"]                # 0x4344b500
    info_addr = hooks["info"]                  # 0x4344bb40 (8-byte ptr+size_mb struct)
    cur_part_addr = hooks["cur_part"]          # 0x4344bb6c

    def sync_state(m):
        # Populate MWEM state struct so MWEM_GetExtendedCSD / GetCID / GetCSD / GetDeviceSize succeed
        m.write(state_addr + 0x200, bytes(emmc.ext_csd))
        m.write(state_addr + 0x400, emmc.cid)
        m.write(state_addr + 0x410, emmc.csd)
        m.write(state_addr + 0x659, b"\x01")
        m.write_u32(state_addr + 0x624, info_addr)
        m.write_u32(info_addr, state_addr)
        m.write_u32(info_addr + 4, emmc.partition_size_mb())
        m.write(cur_part_addr, struct.pack("<H", emmc.current_partition))

    def on_drv_init(m):
        sync_state(m)
        m.ret(0)

    def on_init_global(m):
        sync_state(m)
        m.ret(0)

    def on_get_ext_csd_hw(m):
        # Inner hardware EXT_CSD read (0x41400748): refresh buffer at state+0x200
        m.write(state_addr + 0x200, bytes(emmc.ext_csd))
        m.ret(0)

    def on_switch_hw(m):
        # Inner hardware partition switch (0x41400de0(state, part))
        # Verified switch table at 0x41400e8c: MWEM index 0..6 -> JEDEC EXT_CSD[179]
        mwem_to_jedec = {0: 0, 1: 1, 2: 2, 3: 4, 4: 5, 5: 6, 6: 7}
        part = m.reg("r1") & 0xFFFF
        if part not in mwem_to_jedec:
            m.ret(1)
            return
        emmc.current_partition = part
        emmc.ext_csd[179] = (emmc.ext_csd[179] & ~7) | mwem_to_jedec[part]
        sync_state(m)
        m.ret(0)

    def on_set_ext_csd(m):
        # MWEM_Set_ExtendedCSD(index, value, mask)
        index = m.reg("r0") & 0xFF
        value = m.reg("r1") & 0xFF
        mask = m.reg("r2") & 0xFF
        emmc.ext_csd[index] = (emmc.ext_csd[index] & ~mask) | (value & mask)
        if index == 179:
            # JEDEC PARTITION_CONFIG: 0=UDA, 1=BOOT1, 2=BOOT2, 3=RPMB, 4=GPP1..7=GPP4
            jedec_to_mwem = {0: 0, 1: 1, 2: 2, 3: 7, 4: 3, 5: 4, 6: 5, 7: 6}
            emmc.current_partition = jedec_to_mwem.get(emmc.ext_csd[179] & 7, 0)
        sync_state(m)
        m.ret(0)

    def on_read_inner(m):
        # 0x414053b8(sector, count, dst_buf)
        sector = m.reg("r0")
        count = m.reg("r1")
        dst = m.reg("r2")
        if count == 0:
            m.ret(0)
            return
        max_sectors = emmc.partition_size_mb() << 11
        if sector < 0 or count < 0 or sector + count > max_sectors:
            emmc.bounds_errors += 1
            m.ret(4)
            return
        m.write(dst, emmc.read_sectors(sector, count))
        m.ret(0)

    def on_write_inner(m):
        # 0x4140582c(sector, count, src_buf)
        sector = m.reg("r0")
        count = m.reg("r1")
        src = m.reg("r2")
        if count == 0:
            m.ret(0)
            return
        max_sectors = emmc.partition_size_mb() << 11
        if sector < 0 or count < 0 or sector + count > max_sectors:
            emmc.bounds_errors += 1
            m.ret(4)
            return
        data = m.read(src, count * SECTOR_SIZE)
        emmc.write_sectors(sector, data)
        m.ret(0)

    machine.on(hooks["drv_init"], on_drv_init, "MWEM_DrvInit", replace=True)
    machine.on(hooks["init_global"], on_init_global, "MWEM_InitWithGlobalInfo", replace=True)
    machine.on(hooks["get_ext_csd_hw"], on_get_ext_csd_hw, "MWEM_GetExtCSD_hw", replace=True)
    machine.on(hooks["switch_hw"], on_switch_hw, "MWEM_SwitchPartition_hw", replace=True)
    machine.on(hooks["set_ext_csd"], on_set_ext_csd, "MWEM_SetExtendedCSD", replace=True)
    machine.on(hooks["read_inner"], on_read_inner, "MWEM_ReadSectors_hw", replace=True)
    machine.on(hooks["write_inner"], on_write_inner, "MWEM_WriteSectors_hw", replace=True)


def _choose_fat32_spc(part_sectors: int, size_mb: int) -> int:
    """Pick a valid FAT32 sectors_per_cluster for ``part_sectors``."""
    candidates = (64, 32, 16, 8, 4, 2, 1) if size_mb > 2048 else (32, 16, 8, 4, 2, 1)
    for spc in candidates:
        rsvd = 32
        approx_clusters = (part_sectors - rsvd) // spc
        fat_sectors = ((approx_clusters + 2) * 4 + SECTOR_SIZE - 1) // SECTOR_SIZE
        data_start = rsvd + 2 * fat_sectors
        if part_sectors > data_start and (part_sectors - data_start) // spc >= 65525:
            return spc
    return 1


class VirtualSdCard:
    """Sparse virtual SDHC/SDXC card with MBR + FAT32 partition (for SDIO1 / Drive 2)."""

    def __init__(self, size_mb: int = 4096, label: str = "LEICA SD",
                 part_start: int = 0x2000):
        size_mb = _require_int("size_mb", size_mb)
        part_start = _require_int("part_start", part_start)
        if size_mb <= 0 or size_mb * 2048 > 0xFFFFFFFF:
            raise ValueError(f"size_mb must be positive and fit in 32-bit sector count, got {size_mb!r}")
        if part_start < 1:
            raise ValueError(f"part_start must be >= 1, got {part_start!r}")
        self.size_mb = size_mb
        self.label = label
        self.total_sectors = size_mb * 2048
        self.part_start = part_start
        self.part_sectors = self.total_sectors - part_start
        if self.part_sectors <= 0:
            raise ValueError(f"SD size_mb={size_mb} too small for part_start={part_start:#x}")
        self.cid = bytes.fromhex("03534453443034478012345678015100")
        spc = _choose_fat32_spc(self.part_sectors, size_mb)
        self.volume = Fat32Volume(
            total_sectors=self.part_sectors,
            sectors_per_cluster=spc,
            label=label,
            hidden_sectors=part_start,
        )
        self.sectors: dict[int, bytearray] = {}
        self.extents: list[tuple[int, int, bytes]] = []
        self.reads = 0
        self.writes = 0
        self.bounds_errors = 0
        self._guest_written = False
        self.rebuild()

    def mkdir(self, path: str, *, rebuild: bool = True, force_rebuild: bool = False) -> None:
        if rebuild and self._guest_written and not force_rebuild:
            raise RuntimeError("cannot rebuild VirtualSdCard after guest writes without force_rebuild=True")
        _node, created = self.volume._mkdir_tracked(path)
        if rebuild:
            try:
                self.rebuild(force=force_rebuild)
            except Exception:
                for parent, key in reversed(created):
                    parent.children.pop(key, None)
                raise

    def add_file(self, path: str, data: bytes, *, rebuild: bool = True, force_rebuild: bool = False) -> None:
        """Add a file to the virtual FAT32 SD1 card (zero-copy for large files)."""
        if rebuild and self._guest_written and not force_rebuild:
            raise RuntimeError("cannot rebuild VirtualSdCard after guest writes without force_rebuild=True")
        created = self.volume._add_file_tracked(path, data)
        if rebuild:
            try:
                self.rebuild(force=force_rebuild)
            except Exception:
                for parent, key in reversed(created):
                    parent.children.pop(key, None)
                raise

    def rebuild(self, *, force: bool = False) -> None:
        if self._guest_written and not force:
            raise RuntimeError("cannot rebuild VirtualSdCard after guest writes without force=True")
        meta_secs, rel_extents = self.volume.build_volume()
        new_sectors: dict[int, bytearray] = {}
        new_extents: list[tuple[int, int, bytes]] = []
        mbr = bytearray(SECTOR_SIZE)
        # Partition entry 0 at 0x1BE: status=0x00, type=0x0C (FAT32 LBA)
        mbr[0x1BE + 4] = 0x0C
        struct.pack_into("<II", mbr, 0x1BE + 8, self.part_start, self.part_sectors)
        mbr[510] = 0x55
        mbr[511] = 0xAA
        new_sectors[0] = mbr
        for rel_sec, data in meta_secs.items():
            new_sectors[self.part_start + rel_sec] = data
        for rel_sec, sec_count, data in rel_extents:
            new_extents.append((self.part_start + rel_sec, sec_count, data))
        self.sectors = new_sectors
        self.extents = new_extents
        if force:
            self._guest_written = False

    def _read_one_sector(self, sector: int) -> bytes | None:
        sec = self.sectors.get(sector)
        if sec is not None:
            return bytes(sec)
        for start, count, data in self.extents:
            if start <= sector < start + count:
                off = (sector - start) * SECTOR_SIZE
                chunk = data[off : off + SECTOR_SIZE]
                if len(chunk) == SECTOR_SIZE:
                    return chunk
                return chunk + b"\x00" * (SECTOR_SIZE - len(chunk))
        return None

    def read_sectors(self, sector: int, count: int) -> bytes:
        if sector < 0 or count < 0 or sector + count > self.total_sectors:
            self.bounds_errors += 1
            raise ValueError(
                f"SD1 read out of bounds: sector={sector} count={count} total={self.total_sectors}"
            )
        if count == 0:
            return b""
        self.reads += count
        # Fast path when the entire range falls cleanly inside one unmodified extent
        if count > 1:
            for start, ext_count, data in self.extents:
                if start <= sector and sector + count <= start + ext_count:
                    if not any((sector + i) in self.sectors for i in range(count)):
                        off = (sector - start) * SECTOR_SIZE
                        need = count * SECTOR_SIZE
                        chunk = data[off : off + need]
                        if len(chunk) == need:
                            return chunk
                        return chunk + b"\x00" * (need - len(chunk))
        out = bytearray(count * SECTOR_SIZE)
        for i in range(count):
            sec = self._read_one_sector(sector + i)
            if sec is not None:
                out[i * SECTOR_SIZE : (i + 1) * SECTOR_SIZE] = sec
        return bytes(out)

    def write_sectors(self, sector: int, data: bytes) -> None:
        if len(data) % SECTOR_SIZE != 0:
            raise ValueError(f"SD1 write data length {len(data)} is not a multiple of {SECTOR_SIZE}")
        count = len(data) // SECTOR_SIZE
        if sector < 0 or sector + count > self.total_sectors:
            self.bounds_errors += 1
            raise ValueError(
                f"SD1 write out of bounds: sector={sector} count={count} total={self.total_sectors}"
            )
        if count == 0:
            return
        self._guest_written = True
        self.writes += count
        for i in range(count):
            chunk = data[i * SECTOR_SIZE : (i + 1) * SECTOR_SIZE]
            if any(chunk):
                self.sectors[sector + i] = bytearray(chunk)
            else:
                # Preserve explicit zero overwrite if this sector shadows an extent
                if any(s <= sector + i < s + c for s, c, _ in self.extents):
                    self.sectors[sector + i] = bytearray(SECTOR_SIZE)
                else:
                    self.sectors.pop(sector + i, None)


def attach_mwsdio1(machine, sd: VirtualSdCard, hooks: dict[str, int]) -> None:
    """Attach ``sd`` underneath the firmware's ``MWSDIO1`` external SD card middleware."""
    info_addr = hooks["info"]                  # 0x4345d044
    max_lba_addr = hooks["max_lba"]            # 0x433d70bc

    def sync_info(m):
        buf = bytearray(0x48)
        buf[0x00] = 0x0C                       # FAT32 LBA partition type
        struct.pack_into("<I", buf, 0x04, sd.part_start)
        buf[0x14] = 0                          # not write-protected
        struct.pack_into("<HHHH", buf, 0x16, 255, 63, 1024, SECTOR_SIZE)
        struct.pack_into("<I", buf, 0x20, sd.total_sectors)
        au_shift = max((k for k in range(21) if (0x800 << k) < sd.total_sectors), default=0)
        struct.pack_into("<H", buf, 0x24, au_shift)
        buf[0x30:0x40] = sd.cid
        buf[0x40] = 10                         # speed class
        buf[0x41] = 3 if sd.size_mb > 32768 else 2  # SDXC (>32 GiB) / SDHC
        struct.pack_into("<I", buf, 0x44, sd.size_mb)
        m.write(info_addr, bytes(buf))
        m.write_u32(max_lba_addr, sd.total_sectors)

    def on_init(m):
        sync_info(m)
        m.ret(0)

    def on_card_check(m):
        m.ret(0)

    def _clear_err_out(m):
        p_err_sec = m.reg("r3")
        if p_err_sec and m.is_mapped(p_err_sec) and m.is_mapped(p_err_sec + 3):
            m.write_u32(p_err_sec, 0)
        sp = m.reg("sp")
        if m.is_mapped(sp) and m.is_mapped(sp + 3):
            p_stat = m.read_u32(sp)
            if p_stat and m.is_mapped(p_stat):
                m.write(p_stat, b"\x00")

    def on_read(m):
        # MWSDIO1_ReadSectors(sector, count, dst_buf, p_err_sec, p_stat)
        _clear_err_out(m)
        sector = m.reg("r0")
        count = m.reg("r1")
        dst = m.reg("r2")
        if count == 0:
            m.ret(0)
            return
        if sector < 0 or count < 0 or sector + count > sd.total_sectors:
            sd.bounds_errors += 1
            m.ret(0xFFF20006)
            return
        m.write(dst, sd.read_sectors(sector, count))
        m.ret(0)

    def on_write(m):
        # MWSDIO1_WriteSectors(sector, count, src_buf, p_err_sec, p_stat)
        _clear_err_out(m)
        sector = m.reg("r0")
        count = m.reg("r1")
        src = m.reg("r2")
        if count == 0:
            m.ret(0)
            return
        if sector < 0 or count < 0 or sector + count > sd.total_sectors:
            sd.bounds_errors += 1
            m.ret(0xFFF20006)
            return
        sd.write_sectors(sector, m.read(src, count * SECTOR_SIZE))
        m.ret(0)

    machine.on(hooks["init"], on_init, "SD1_sdio_init", replace=True)
    machine.on(hooks["card_check"], on_card_check, "MWSDIO1_CardCheck", replace=True)
    machine.on(hooks["read"], on_read, "MWSDIO1_ReadSectors", replace=True)
    machine.on(hooks["write"], on_write, "MWSDIO1_WriteSectors", replace=True)
    if "phy_format" in hooks:
        machine.on(hooks["phy_format"], on_init, "MWSDIO1_PhyFormat", replace=True)
