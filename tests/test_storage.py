# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for VirtualEmmc, MWEM, VirtualSdCard, MWSDIO1, Fat16Volume, and Fat32Volume."""
from __future__ import annotations

import hashlib
import struct
import unittest

from m11lab.firmware import TYPE_BOOTLOADER, TYPE_CM0, TYPE_INITRAMFS, TYPE_LINUX, TYPE_RTOS
from m11lab.image import Image
from m11lab.machine import Machine
from m11lab.ramloader import read_fat32_file
from m11lab.storage import (
    SECTOR_SIZE,
    Fat16Volume,
    Fat32Volume,
    VirtualEmmc,
    VirtualSdCard,
    _encode_lfn_entries,
    _make_short_name,
    attach_mwem,
    attach_mwsdio1,
)


def _make_synthetic_fw():
    """Create a minimal synthetic Firmware-like object for populate_boot_slots / populate_from_firmware."""
    files = [
        (TYPE_CM0, b"\x00\x40\x00\x20\x31\x03\xfe\x3f" + b"\x11" * 1024, ""),
        (TYPE_BOOTLOADER, b"\x00\x00\xa0\xe1" * 256, ""),
        (TYPE_RTOS, b"\x01\x00\xa0\xe1" * 512, ""),
        (TYPE_LINUX, b"\x28\x00\x00\xea" + b"\x22" * 2048, ""),
        (TYPE_INITRAMFS, b"-rom1fs-" + b"\x33" * 2048, ""),
        (0x02020001, b"R2YDATA", "img/data/default_sdm.bin"),
    ]
    table_len = 0x38 * len(files)
    body, entries = bytearray(), []
    for ctype, data, name in files:
        off = len(body)
        body += data + b"\0" * (-len(data) % 8)
        name_off = len(body)
        raw_name = name.encode() + b"\0" if name else b""
        body += raw_name + b"\0" * (-len(raw_name) % 8)
        entry = bytearray(0x38)
        struct.pack_into("<4I", entry, 0, 0x38, ctype, 0, 7)
        struct.pack_into("<2I", entry, 0x18, off, len(data))
        entry[0x20:0x30] = hashlib.md5(data).digest()
        struct.pack_into("<2I", entry, 0x30, len(raw_name), name_off if name else 0)
        entries.append(bytes(entry))
    table = b"".join(entries)
    header = bytearray(0x28)
    struct.pack_into("<5I", header, 0, 0x70C4EAD3, 0x10, 0x28, len(files), table_len)
    header[0x14:0x24] = hashlib.md5(table).digest()

    class _FakeFw:
        def __init__(self, img):
            self.image = img
            self.profile = None

    return _FakeFw(Image(bytes(header) + table + bytes(body)))


def _mwem_hooks() -> dict[str, int]:
    return {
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
    }


def _mwsdio1_hooks() -> dict[str, int]:
    return {
        "info": 0x4345D044,
        "max_lba": 0x433D70BC,
        "init": 0x41442F10,
        "card_check": 0x4143C67C,
        "read": 0x4143E5C8,
        "write": 0x4143EA64,
        "phy_format": 0x41440AA4,
    }


class VirtualEmmcAndMwemTests(unittest.TestCase):
    def test_default_hardware_gpp_sizes_and_ext_csd(self):
        emmc = VirtualEmmc()
        self.assertEqual(
            [emmc.partition_size_mb(p) for p in (emmc.GPP1, emmc.GPP2, emmc.GPP3, emmc.GPP4)],
            [512, 512, 256, 512],
        )
        self.assertEqual(emmc.ext_csd[155], 1)  # PARTITION_SETTING_COMPLETED
        gp_mults = [
            emmc.ext_csd[off] | (emmc.ext_csd[off + 1] << 8) | (emmc.ext_csd[off + 2] << 16)
            for off in (143, 146, 149, 152)
        ]
        self.assertEqual(gp_mults, [1024, 1024, 512, 1024])

        # Backwards compatibility with gpp_mb and custom gpp_sizes_mb
        legacy = VirtualEmmc(gpp_mb=128)
        self.assertEqual(
            [legacy.partition_size_mb(p) for p in (legacy.GPP1, legacy.GPP2, legacy.GPP3, legacy.GPP4)],
            [128, 128, 128, 128],
        )
        custom = VirtualEmmc(gpp_sizes_mb=(64, 128, 256, 512))
        self.assertEqual(
            [custom.partition_size_mb(p) for p in (custom.GPP1, custom.GPP2, custom.GPP3, custom.GPP4)],
            [64, 128, 256, 512],
        )

    def test_mwem_bounds_checks_and_set_ext_csd_bitmask(self):
        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x01000000, "code")
        m.map_ram(0x43000000, 0x01000000, "data")
        m.map_ram(0x45000000, 0x00100000, "buf")
        emmc = VirtualEmmc()
        hooks = _mwem_hooks()
        attach_mwem(m, emmc, hooks)

        # Preserve BOOT_ACK / BOOT_PARTITION_ENABLE bits when setting PARTITION_CONFIG (index 179)
        emmc.ext_csd[179] = 0x78
        rc, res = m.call(hooks["set_ext_csd"], 179, 0x05, 0x07)  # 5 -> GPP2 (MWEM 4)
        self.assertEqual((rc, res.reason), (0, "returned"))
        self.assertEqual(emmc.ext_csd[179], 0x7D)
        self.assertEqual(emmc.current_partition, emmc.GPP2)

        # Value bits outside mask must be masked off
        rc, _ = m.call(hooks["set_ext_csd"], 179, 0xFF, 0x06)  # changes bit 1..2 from 101 to 111
        self.assertEqual(rc, 0)
        self.assertEqual(emmc.ext_csd[179], 0x7F)
        self.assertEqual(emmc.current_partition, emmc.GPP4)

        # Switch to BOOT1 (4 MiB = 8192 sectors) and test OOB read/write -> error 4
        m.call(hooks["switch_hw"], hooks["state"], emmc.BOOT1)
        max_sec = emmc.partition_size_mb(emmc.BOOT1) << 11
        self.assertEqual(max_sec, 8192)
        m.write(0x45000000, b"\xAA" * 512)
        rc_oob_r, _ = m.call(hooks["read_inner"], max_sec, 1, 0x45000000)
        self.assertEqual(rc_oob_r, 4)
        self.assertEqual(m.read(0x45000000, 16), b"\xAA" * 16)
        rc_oob_w, _ = m.call(hooks["write_inner"], max_sec - 1, 2, 0x45000000)
        self.assertEqual(rc_oob_w, 4)
        self.assertEqual(emmc.bounds_errors, 2)
        self.assertNotIn(max_sec - 1, emmc.partitions[emmc.BOOT1])

        # Zero-count returns 0 cleanly
        rc_zero, _ = m.call(hooks["read_inner"], 0, 0, 0x45000000)
        self.assertEqual(rc_zero, 0)

        # Direct Python API also enforces bounds & alignment
        with self.assertRaises(ValueError):
            emmc.read_sectors(max_sec, 1, emmc.BOOT1)
        with self.assertRaises(ValueError):
            emmc.write_sectors(0, b"unaligned", emmc.BOOT1)

    def test_emmc_init_and_mount_volume_bounds_validation(self):
        for bad_uda in (0, -1, True):
            with self.assertRaises(ValueError):
                VirtualEmmc(uda_mb=bad_uda)
        for bad_boot in (0, -1, 32, 64, True):
            with self.assertRaises(ValueError):
                VirtualEmmc(boot_mb=bad_boot)
        self.assertEqual(VirtualEmmc(boot_mb=1).ext_csd[226], 8)
        self.assertEqual(VirtualEmmc(boot_mb=31).ext_csd[226], 248)

        emmc = VirtualEmmc()
        vol = Fat16Volume(total_sectors=0x7FFE0, sectors_per_cluster=32, root_entries=512)
        gpp3_max = emmc.partition_size_mb(emmc.GPP3) << 11  # 0x80000
        with self.assertRaises(ValueError):
            emmc.mount_volume(emmc.GPP3, -1, vol)
        with self.assertRaises(ValueError):
            emmc.mount_volume(emmc.GPP3, gpp3_max - vol.total_sectors + 1, vol)
        # Exact boundary fit succeeds
        emmc.mount_volume(emmc.GPP3, 0x20, vol)
        self.assertIn(0x20, emmc.partitions[emmc.GPP3])

    def test_populate_boot_slots_magic_pt_and_gpp4(self):
        fw = _make_synthetic_fw()
        emmc = VirtualEmmc()
        with self.assertRaises(ValueError):
            emmc.populate_boot_slots(fw, active_slot=emmc.UDA)

        summary = emmc.populate_boot_slots(fw, active_slot=emmc.GPP1, gpp4_fw_bytes=None)
        self.assertEqual(summary["gpp4_fw_bytes"], 0)

        # BOOT1 header checks (+0x0C..+0x1C, +0x20:0x38 magic, +0x40..+0x4C PT copy/sectors)
        boot1 = emmc.read_sectors(0, 1, emmc.BOOT1)
        cm0_sz, cm0_off, copy_sz, copy_off = struct.unpack_from("<IIII", boot1, 0x0C)
        self.assertEqual((cm0_off, copy_off), (0x00000800, 0x00040800))
        self.assertEqual(cm0_sz, copy_sz)
        self.assertEqual(boot1[0x20:0x38], VirtualEmmc.BOOT1_MAGIC)
        self.assertEqual(struct.unpack_from("<III", boot1, 0x40), (0, 0, 0x44))
        # Both CM0 copies are present
        self.assertTrue(any(emmc.read_sectors(0x800 // 512, 1, emmc.BOOT1)))
        self.assertTrue(any(emmc.read_sectors(0x40800 // 512, 1, emmc.BOOT1)))

        # GPP1 PT0 (sector 0) & PT1 (sector 0x44) entries have assigned_flag=1, load_addr, entry_addr
        pt0 = emmc.read_sectors(0, 0x44, emmc.GPP1)
        pt1 = emmc.read_sectors(0x44, 0x44, emmc.GPP1)
        self.assertEqual(pt0, pt1)
        expected = {
            0: (0x40000000, 0x40000000),
            2: (0x41000000, 0x41000000),
            5: (0x48008000, 0x48008000),
            6: (0x4A000000, 0),
        }
        for idx, (load_a, entry_a) in expected.items():
            off = idx * 0x870
            max_bytes, sub_idx, laddr, eaddr, start_sec, byte_sz, sec_cnt = struct.unpack_from(
                "<7I", pt0, off
            )
            self.assertGreaterEqual(max_bytes, byte_sz)
            self.assertEqual(sub_idx, 0)
            self.assertEqual((laddr, eaddr), (load_a, entry_a))
            self.assertGreaterEqual(start_sec, 0x100)
            self.assertGreater(byte_sz, 0)
            self.assertGreater(sec_cnt, 0)

        # GPP4 slot A header sector 0 must be 0 (not 0x47505034 = 1.196 GB!)
        self.assertEqual(struct.unpack_from("<I", emmc.read_sectors(0, 1, emmc.GPP4), 0)[0], 0)

        # With gpp4_fw_bytes provided for Slot B
        fw_blob = b"FFH_TEST_FW_PAYLOAD" * 40
        emmc.populate_boot_slots(fw, active_slot=emmc.GPP2, gpp4_fw_bytes=fw_blob)
        self.assertEqual(struct.unpack_from("<I", emmc.read_sectors(0x40000, 1, emmc.GPP4), 0)[0], len(fw_blob))
        read_back = emmc.read_sectors(0x40001, 2, emmc.GPP4)[: len(fw_blob)]
        self.assertEqual(read_back, fw_blob)


class FatVolumeAndSdCardTests(unittest.TestCase):
    def test_a_volume_that_cannot_be_built_leaves_the_old_one(self):
        emmc = VirtualEmmc()
        good = Fat16Volume(total_sectors=0x10000, sectors_per_cluster=4)
        good.add_file("KEEP.TXT", b"keep")
        emmc.mount_volume(VirtualEmmc.GPP3, 0x20, good)
        before = dict(emmc.partitions[VirtualEmmc.GPP3])
        full = Fat16Volume(total_sectors=0x10000, sectors_per_cluster=4)
        with self.assertRaises(ValueError):
            for i in range(600):
                full.add_file(f"F{i}.TXT", b"x")
            emmc.mount_volume(VirtualEmmc.GPP3, 0x20, full)
        self.assertEqual(emmc.partitions[VirtualEmmc.GPP3], before)

    def test_short_names_that_need_a_long_name_entry(self):
        for name in (".HIDDEN", "TRAILING.", "lower.txt", "A.B.C", "SPACE D.TXT"):
            short, needs_long = _make_short_name(name, set())
            self.assertTrue(needs_long, name)
            self.assertEqual(len(short), 11, name)
        self.assertEqual(_make_short_name("README.TXT", set()), (b"README  TXT", False))

    def test_mounting_again_leaves_nothing_of_the_old_volume(self):
        emmc = VirtualEmmc()
        first = Fat16Volume(total_sectors=0x10000, sectors_per_cluster=4)
        first.add_file("SECRET.BIN", b"old contents" * 4000)
        second = Fat16Volume(total_sectors=0x10000, sectors_per_cluster=4)
        second.add_file("NEW.BIN", b"new")
        emmc.mount_volume(VirtualEmmc.GPP3, 0x20, first)
        emmc.partitions[VirtualEmmc.GPP3][0x10] = bytearray(b"k" * 512)      # outside the volume
        emmc.mount_volume(VirtualEmmc.GPP3, 0x20, second)
        left = b"".join(bytes(s) for s in emmc.partitions[VirtualEmmc.GPP3].values())
        self.assertNotIn(b"old contents", left)
        self.assertNotIn(b"SECRET", left)
        self.assertIn(b"new", left)
        self.assertEqual(emmc.read_sectors(0x10, 1, VirtualEmmc.GPP3), b"k" * 512)

    def test_make_short_name_and_lfn_utf16_surrogates(self):
        used: set[bytes] = set()
        # Exact 8.3
        s1, lfn1 = _make_short_name("AUTOEXEC.BIN", used)
        self.assertEqual((s1, lfn1), (b"AUTOEXECBIN", False))

        # Leading/trailing spaces and leading/trailing dots MUST trigger LFN
        for edge in (" FOO.TXT", "FOO.TXT ", ".FOO", "FOO."):
            _, needs_lfn = _make_short_name(edge, set())
            self.assertTrue(needs_lfn, f"{edge!r} should require LFN")

        # Non-BMP emoji encodes cleanly without struct.error
        short11, _ = _make_short_name("M11_📷_Test.json", set())
        lfn_bytes = _encode_lfn_entries("M11_📷_Test.json", short11)
        self.assertEqual(len(lfn_bytes) % 32, 0)

        # Over 255 UTF-16 code units rejected
        with self.assertRaises(ValueError):
            _encode_lfn_entries("A" * 256, short11)
        with self.assertRaises(ValueError):
            # 128 non-BMP chars = 256 UTF-16 code units
            _encode_lfn_entries("📷" * 128, short11)

    def test_fat_case_insensitive_duplicates_file_traversal_and_cluster_limit(self):
        for cls in (Fat16Volume, Fat32Volume):
            vol = cls()
            vol.mkdir("LUTS")
            vol.add_file("LUTS/recipe.json", b"{}")
            with self.assertRaises(ValueError):
                vol.add_file("LUTS/RECIPE.JSON", b"{}")
            with self.assertRaises(ValueError):
                vol.mkdir("luts")
            with self.assertRaises(ValueError):
                vol.mkdir("LUTS/recipe.json/sub")
            with self.assertRaises(ValueError):
                vol.add_file("LUTS/recipe.json/child.txt", b"x")

        # Cluster limit overflow in directory writer raises ValueError (not IndexError)
        tiny16 = Fat16Volume(total_sectors=0x25000, sectors_per_cluster=32)  # ~4730 clusters
        tiny16.add_file("BIG.BIN", b"\x01" * (4700 * 32 * 512))
        for i in range(40):
            tiny16.mkdir(f"D{i}")
        with self.assertRaises(ValueError):
            tiny16.build_sectors()

        tiny32 = Fat32Volume(total_sectors=0x10500, sectors_per_cluster=1)  # ~65780 clusters
        tiny32.add_file("BIG.BIN", b"\x01" * (65750 * 512))
        for i in range(40):
            tiny32.mkdir(f"D{i}")
        with self.assertRaises(ValueError):
            tiny32.build_volume()

        # FAT32 upper cluster limit > 0x0FFFFFF4 rejected
        huge32 = Fat32Volume(total_sectors=0x0FFFFFF5 + 0x500000, sectors_per_cluster=1)
        with self.assertRaises(ValueError):
            huge32.build_volume()

        # Reject ".", "..", and NUL in path segments and LFN entries
        for cls in (Fat16Volume, Fat32Volume):
            vol = cls()
            for bad_path in (".", "..", "A/./B", "A/../B", "A\x00B", "DIR/F\x00O"):
                with self.assertRaises(ValueError):
                    vol.mkdir(bad_path)
                with self.assertRaises(ValueError):
                    vol.add_file(bad_path, b"x")
        short11, _ = _make_short_name("VALID.TXT", set())
        for bad_lfn in (".", "..", "BAD\x00NAME"):
            with self.assertRaises(ValueError):
                _encode_lfn_entries(bad_lfn, short11)

    def test_hidden_sectors_in_uda_and_sd1(self):
        fw = _make_synthetic_fw()
        emmc = VirtualEmmc()
        emmc.populate_from_firmware(fw)
        uda_bpb = emmc.read_sectors(0xD2020, 1, emmc.UDA)
        self.assertEqual(struct.unpack_from("<I", uda_bpb, 28)[0], 0xD2020)

        sd = VirtualSdCard(size_mb=1024)  # <= 2048 MiB must auto-select valid FAT32 spc
        sd_bpb = sd.read_sectors(sd.part_start, 1)
        self.assertEqual(struct.unpack_from("<I", sd_bpb, 28)[0], 0x2000)
        self.assertEqual(sd_bpb[82:90], b"FAT32   ")
        sd.add_file("M11_📷_Test.json", b'{"ok":true}\n')
        self.assertEqual(read_fat32_file(sd, "M11_📷_Test.json"), b'{"ok":true}\n')

        # 2049..2052 MiB cards must fall back from spc=64 to spc=32 so cluster count >= 65525
        for size_mb in (2049, 2050, 2051, 2052):
            sd_edge = VirtualSdCard(size_mb=size_mb)
            self.assertEqual(sd_edge.volume.spc, 32)
            sd_edge.add_file("EDGE.BIN", b"OK")
            self.assertEqual(read_fat32_file(sd_edge, "EDGE.BIN"), b"OK")

        # part_start < 1 must be rejected so MBR at sector 0 is never overwritten
        for bad_start in (0, -1, True):
            with self.assertRaises(ValueError):
                VirtualSdCard(size_mb=1024, part_start=bad_start)

    def test_sd1_guest_write_protection_bounds_and_mwsdio1(self):
        sd = VirtualSdCard(size_mb=1024)
        sd.add_file("A.BIN", b"111", rebuild=False)
        sd.add_file("B.BIN", b"222", rebuild=False)
        sd.rebuild()
        self.assertEqual(read_fat32_file(sd, "A.BIN"), b"111")
        self.assertEqual(read_fat32_file(sd, "B.BIN"), b"222")

        # Guest writes set _guest_written -> add_file/mkdir refuse silent rebuild
        sd.write_sectors(0x50, b"\x5A" * 512)
        with self.assertRaises(RuntimeError):
            sd.add_file("C.BIN", b"333")
        with self.assertRaises(RuntimeError):
            sd.mkdir("NEWDIR")
        sd.add_file("C.BIN", b"333", force_rebuild=True)
        self.assertEqual(read_fat32_file(sd, "C.BIN"), b"333")

        with self.assertRaises(ValueError):
            sd.read_sectors(sd.total_sectors, 1)
        with self.assertRaises(ValueError):
            sd.write_sectors(0, b"bad_len")

        # attach_mwsdio1 SDHC vs SDXC and p_err_sec / p_stat clearing + OOB error
        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x01000000, "code")
        m.map_ram(0x43000000, 0x01000000, "data")
        m.map_ram(0x45000000, 0x00100000, "buf")
        hooks = _mwsdio1_hooks()

        sdhc32 = VirtualSdCard(size_mb=32768)
        attach_mwsdio1(m, sdhc32, hooks)
        m.call(hooks["init"])
        self.assertEqual(m.read(hooks["info"] + 0x41, 1)[0], 2)  # 32 GiB is SDHC

        sdxc64 = VirtualSdCard(size_mb=65536)
        attach_mwsdio1(m, sdxc64, hooks)
        m.call(hooks["init"])
        self.assertEqual(m.read(hooks["info"] + 0x41, 1)[0], 3)  # >32 GiB is SDXC

        # Populate sentinel values at p_err_sec and p_stat to verify both are zeroed
        p_err_sec = 0x45001000
        p_stat = 0x45001004
        m.write_u32(p_err_sec, 0xDEADBEEF)
        m.write(p_stat, b"\x99")
        rc_ok, _ = m.call(hooks["read"], 0, 1, 0x45000000, p_err_sec, p_stat)
        self.assertEqual(rc_ok, 0)
        self.assertEqual(m.read_u32(p_err_sec), 0)
        self.assertEqual(m.read(p_stat, 1), b"\x00")
        self.assertEqual(m.read(0x45000000 + 510, 2), b"\x55\xAA")

        m.write_u32(p_err_sec, 0xCAFEBABE)
        m.write(p_stat, b"\x77")
        rc_oob, _ = m.call(hooks["write"], sdxc64.total_sectors, 1, 0x45000000, p_err_sec, p_stat)
        self.assertEqual(rc_oob, 0xFFF20006)
        self.assertEqual(m.read_u32(p_err_sec), 0)
        self.assertEqual(m.read(p_stat, 1), b"\x00")
        self.assertEqual(sdxc64.bounds_errors, 1)

        # _clear_err_out must check 4-byte mapped span (addr and addr+3) on p_err_sec & sp
        straddle_err = 0x450FFFFE  # +0..+1 mapped, +2..+3 unmapped (0x45100000)
        m.write(straddle_err, b"\xAB\xCD")
        rc_straddle, res_straddle = m.call(hooks["read"], 0, 1, 0x45000000, straddle_err, 0)
        self.assertEqual((rc_straddle, res_straddle.reason), (0, "returned"))
        self.assertEqual(m.read(straddle_err, 2), b"\xAB\xCD")  # untouched, no UcError

        # sp straddling 4-byte page boundary during direct call
        m.set_reg("r0", 0)
        m.set_reg("r1", 1)
        m.set_reg("r2", 0x45000000)
        m.set_reg("r3", 0)
        m.set_reg("sp", 0x450FFFFE)
        m.set_reg("lr", 0xFFFF0000)
        res_sp = m.run(hooks["read"], until=0xFFFF0000, max_instructions=1000, hot_loop_slices=0)
        self.assertEqual((m.reg("r0"), res_sp.reason), (0, "returned"))

    def test_round3_atomic_sd_rebuild_emmc_bounds_and_validation(self):
        # M1: Atomic VirtualSdCard.rebuild() & pre-mutation filename validation
        sd = VirtualSdCard(size_mb=40)
        sd.add_file("KEEP.TXT", b"INTACT_DATA")
        before_mbr = sd.read_sectors(0, 1)
        before_bpb = sd.read_sectors(sd.part_start, 1)
        # Failing LFN (>255 UTF-16 code units) must not mutate volume.root or clear sectors
        with self.assertRaises(ValueError):
            sd.add_file("NEWDIR/" + "A" * 260, b"nope")
        self.assertNotIn("NEWDIR", sd.volume.root.children)
        self.assertEqual(sd.read_sectors(0, 1), before_mbr)
        self.assertEqual(sd.read_sectors(sd.part_start, 1), before_bpb)
        # Out-of-space add_file rolls back volume.root and leaves sectors/extents intact
        with self.assertRaises(ValueError):
            sd.add_file("TOO_BIG/HUGE.BIN", b"\x01" * (45 * 1024 * 1024))
        self.assertNotIn("TOO_BIG", sd.volume.root.children)
        self.assertEqual(sd.read_sectors(0, 1), before_mbr)
        self.assertEqual(sd.read_sectors(sd.part_start, 1), before_bpb)

        # L4: add_file coerces bytes(data) so read_sectors fast-path returns immutable bytes
        mut = bytearray(b"X" * 2048)
        sd.add_file("MUT.BIN", mut)
        mut[:] = b"Y" * 2048
        ext_start = sd.extents[-1][0]
        got = sd.read_sectors(ext_start, 4)
        self.assertIs(type(got), bytes)
        self.assertEqual(got, b"X" * 2048)

        # M2: VirtualEmmc._init_leica_headers guards UDA sector 0xD0000 when uda_mb <= 416
        small_emmc = VirtualEmmc(uda_mb=256)
        self.assertNotIn(0xD0000, small_emmc.partitions[VirtualEmmc.UDA])
        exact_emmc = VirtualEmmc(uda_mb=416)
        self.assertNotIn(0xD0000, exact_emmc.partitions[VirtualEmmc.UDA])
        big_emmc = VirtualEmmc(uda_mb=512)
        self.assertIn(0xD0000, big_emmc.partitions[VirtualEmmc.UDA])

        # L3: Reject bool/non-int and total_sectors > 0xFFFFFFFF across storage constructors
        for kwargs in (
            {"uda_mb": True}, {"uda_mb": 1.5}, {"uda_mb": 2 * 1024 * 1024},
            {"boot_mb": True}, {"boot_mb": 2.0},
            {"gpp_mb": True}, {"gpp_mb": 1.5}, {"gpp_mb": 2 * 1024 * 1024},
            {"gpp_sizes_mb": (True, 64, 64, 64)}, {"gpp_sizes_mb": (64, 64.0, 64, 64)},
        ):
            with self.assertRaises(ValueError):
                VirtualEmmc(**kwargs)
        for kwargs in ({"size_mb": True}, {"size_mb": 4096.5}, {"size_mb": 2 * 1024 * 1024}):
            with self.assertRaises(ValueError):
                VirtualSdCard(**kwargs)
        with self.assertRaises(ValueError):
            Fat16Volume(total_sectors=0x100000000)
        with self.assertRaises(ValueError):
            Fat32Volume(total_sectors=0x100000000)

        # L4: Fat16Volume enforces exact BPB root_entries cap (not rounded up to sector multiple of 16)
        vol16 = Fat16Volume(total_sectors=0x20000, sectors_per_cluster=16, root_entries=10)
        # 1 volume label entry + 9 short files = 10 entries -> fits
        for i in range(9):
            vol16.add_file(f"F{i}.BIN", b"ok")
        self.assertIn(0, vol16.build_sectors())
        # Adding 10th file -> 11 entries (> 10, even though <= 16 in 1 sector) -> must raise!
        vol16.add_file("F9.BIN", b"overflow")
        with self.assertRaises(ValueError):
            vol16.build_sectors()


if __name__ == "__main__":
    unittest.main()
