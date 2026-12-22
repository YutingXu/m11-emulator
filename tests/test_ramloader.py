# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for volatile SD1-to-SDRAM module loading (m11lab.ramloader)."""
from __future__ import annotations

import json
import struct
import unittest
from dataclasses import asdict

from unicorn import arm_const

from m11lab.lut import BUILTIN_RECIPES
from m11lab.machine import Machine
from m11lab.ramloader import (
    DEFAULT_DATA_LOAD_ADDR,
    DEFAULT_LOAD_ADDR,
    FLAG_CODE,
    FLAG_DATA_ONLY,
    HSK_SD_READY_CHECK_FW,
    MAX_PAYLOAD_SIZE,
    RAM_MOD_HEADER_SIZE,
    RAM_MOD_MAGIC,
    RAM_MOD_VERSION,
    SAFE_SDRAM_START,
    RamModuleError,
    VolatileSdRamLoader,
    pack_ram_module,
    parse_ram_module,
    read_fat32_file,
)
from m11lab.soc import Disp
from m11lab.storage import SECTOR_SIZE, Fat32Volume, VirtualSdCard, _lfn_checksum


def _make_arm_marker_payload(marker_addr: int = 0x45F50000,
                             marker_val: int = 0x4D313152,
                             ret_val: int = 0x1100C0DE) -> bytes:
    """Assemble tiny ARMv7 routine: *(u32*)marker_addr = marker_val; return ret_val."""
    def movw(rd: int, imm16: int) -> int:
        return 0xE3000000 | ((imm16 >> 12) << 16) | (rd << 12) | (imm16 & 0xFFF)

    def movt(rd: int, imm16: int) -> int:
        return 0xE3400000 | ((imm16 >> 12) << 16) | (rd << 12) | (imm16 & 0xFFF)

    insns = [
        movw(1, marker_addr & 0xFFFF),
        movt(1, (marker_addr >> 16) & 0xFFFF),
        movw(2, marker_val & 0xFFFF),
        movt(2, (marker_val >> 16) & 0xFFFF),
        0xE5812000,                             # str r2, [r1]
        movw(0, ret_val & 0xFFFF),
        movt(0, (ret_val >> 16) & 0xFFFF),
        0xE12FFF1E,                             # bx lr
    ]
    return struct.pack(f"<{len(insns)}I", *insns)


class RamLoaderTests(unittest.TestCase):
    def test_payload_cannot_disturb_floating_point_registers(self):
        m = Machine(cores=1)
        m.map_ram(0x45000000, 0x01000000, "sdram")
        sd = VirtualSdCard(size_mb=4096)
        sd.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(struct.pack(
            "<5I", 0xE3A00055,       # mov r0, #0x55
            0xE3A01000,              # mov r1, #0
            0xEC410B10,              # vmov d0, r0, r1
            0xEC410B3F,              # vmov d31, r0, r1
            0xE12FFF1E)))            # bx lr
        m.models = {"sd1": sd}
        uc = m.cores[0].uc
        uc.reg_write(arm_const.UC_ARM_REG_C1_C0_2, 0x00F00000)      # switch floating point on
        uc.reg_write(arm_const.UC_ARM_REG_FPEXC, 0x40000000)
        uc.reg_write(arm_const.UC_ARM_REG_D0, 0x1111222233334444)
        uc.reg_write(arm_const.UC_ARM_REG_D31, 0x5555666677778888)
        result, = VolatileSdRamLoader(m).run_once()
        self.assertEqual((result.status, result.return_value), ("loaded_code", 0x55))
        self.assertEqual(uc.reg_read(arm_const.UC_ARM_REG_D0), 0x1111222233334444)
        self.assertEqual(uc.reg_read(arm_const.UC_ARM_REG_D31), 0x5555666677778888)

    def test_pack_parse_and_corruption_rejection(self):
        code = _make_arm_marker_payload()
        blob = pack_ram_module(code, flags=FLAG_CODE, load_addr=DEFAULT_LOAD_ADDR)
        mod = parse_ram_module(blob)
        self.assertTrue(mod.is_code)
        self.assertEqual(mod.load_addr, DEFAULT_LOAD_ADDR)
        self.assertEqual(mod.payload, code)

        # Corrupt one byte in payload -> rejected
        bad_payload = bytearray(blob)
        bad_payload[-1] ^= 0xFF
        with self.assertRaises(RamModuleError):
            parse_ram_module(bytes(bad_payload))

        # Corrupt header -> rejected
        bad_hdr = bytearray(blob)
        bad_hdr[8] ^= 0x01
        with self.assertRaises(RamModuleError):
            parse_ram_module(bytes(bad_hdr))

        # Load address outside safe SDRAM window -> rejected
        with self.assertRaises(RamModuleError):
            pack_ram_module(code, flags=FLAG_CODE, load_addr=0x41000000)

        # Load address colliding with reserved top-4KiB trampoline/stack -> rejected
        with self.assertRaises(RamModuleError):
            pack_ram_module(code, flags=FLAG_CODE, load_addr=0x45FFF800)

        # Invalid flags, negative entry_offset, non-zero reserved, and trailing bytes -> rejected
        for bad_flags in (0, FLAG_CODE | FLAG_DATA_ONLY, 0x80):
            with self.assertRaises(RamModuleError):
                pack_ram_module(code, flags=bad_flags)
        with self.assertRaises(RamModuleError):
            pack_ram_module(code, flags=FLAG_CODE, entry_offset=-4)

        bad_rsvd = bytearray(blob)
        struct.pack_into("<I", bad_rsvd, 28, 1)
        with self.assertRaises(RamModuleError):
            parse_ram_module(bytes(bad_rsvd))

        with self.assertRaises(RamModuleError):
            parse_ram_module(blob + b"\x00")

        bad_flag_blob = bytearray(blob)
        struct.pack_into("<H", bad_flag_blob, 6, 0)
        import zlib
        struct.pack_into("<I", bad_flag_blob, 24, zlib.crc32(bad_flag_blob[:24]) & 0xFFFFFFFF)
        with self.assertRaises(RamModuleError):
            parse_ram_module(bytes(bad_flag_blob))

    def test_fat32_reader_reads_nested_and_lfn_files(self):
        sd = VirtualSdCard(size_mb=4096)
        big = bytes(range(256)) * 200  # 51,200 B (> 1 FAT32 cluster of 32 KiB)
        sd.add_file("M11MOD/AUTOEXEC.BIN", big)
        sd.add_file("M11MOD/Long_Recipe_Name.json", b'{"name":"Test"}\n')
        sd.add_file("M11MOD/📷_Emoji_LUT.json", b'{"emoji":true}\n')
        self.assertEqual(read_fat32_file(sd, "M11MOD/AUTOEXEC.BIN"), big)
        self.assertEqual(read_fat32_file(sd, "m11mod/long_recipe_name.json"), b'{"name":"Test"}\n')
        self.assertEqual(read_fat32_file(sd, "M11MOD/📷_Emoji_LUT.json"), b'{"emoji":true}\n')
        # 8.3 short-name alias works even when LFN is present
        self.assertEqual(read_fat32_file(sd, "M11MOD/LONG_R~1.JSO"), b'{"name":"Test"}\n')
        # '..' with clus == 0 maps back to root_clus
        self.assertEqual(read_fat32_file(sd, "M11MOD/../M11MOD/AUTOEXEC.BIN"), big)
        self.assertIsNone(read_fat32_file(sd, "M11MOD/MISSING.BIN"))
        # Enforces max_size
        self.assertIsNone(read_fat32_file(sd, "M11MOD/AUTOEXEC.BIN", max_size=1024))

    def test_fat32_reader_superfloppy_corrupt_bpb_cycles_bad_cluster_and_0x05(self):
        # 1. Superfloppy BPB at sector 0 (no MBR)
        vol = Fat32Volume(total_sectors=0x100000, sectors_per_cluster=8, label="SUPER")
        vol.add_file("M11MOD/HELLO.BIN", b"SUPERFLOPPY")

        class _RawCard:
            def __init__(self, sectors_dict, total_sectors):
                self.sectors = sectors_dict
                self.total_sectors = total_sectors

            def read_sectors(self, sec, cnt):
                out = bytearray(cnt * SECTOR_SIZE)
                for i in range(cnt):
                    s = self.sectors.get(sec + i)
                    if s is not None:
                        out[i * SECTOR_SIZE : (i + 1) * SECTOR_SIZE] = s
                return bytes(out)

        raw_sd = _RawCard(vol.build_sectors(), 0x100000)
        self.assertEqual(read_fat32_file(raw_sd, "M11MOD/HELLO.BIN"), b"SUPERFLOPPY")

        # Invalid BPB (wrong BytsPerSec or non-pow2 spc or fat_sz == 0) returns None
        bad_bpb = bytearray(raw_sd.sectors[0])
        struct.pack_into("<H", bad_bpb, 11, 1024)
        self.assertIsNone(read_fat32_file(_RawCard({0: bad_bpb}, 0x100000), "M11MOD/HELLO.BIN"))

        # 2. Bad cluster 0x0FFFFFF7, cycle, truncation, corrupt LFN checksum, 0x05 lead byte
        sd = VirtualSdCard(size_mb=4096)
        payload = b"A" * 40000  # 2 clusters (spc=64 => 32768 B/cluster)
        sd.add_file("M11MOD/TWO_CLUS.BIN", payload)
        sd.add_file("M11MOD/Long_Corrupt_LFN.txt", b"ALIAS_OK")
        bpb = sd.read_sectors(sd.part_start, 1)
        rsvd = struct.unpack_from("<H", bpb, 14)[0]
        fat_sz = struct.unpack_from("<I", bpb, 36)[0]
        fat_start = sd.part_start + rsvd
        data_start = fat_start + 2 * fat_sz
        spc = bpb[13]

        # Locate TWO_CLUS.BIN first cluster from M11MOD directory
        # Root cluster is 2, M11MOD is cluster 3
        m11mod_sec = data_start + (3 - 2) * spc
        dir_buf = bytearray(sd.read_sectors(m11mod_sec, spc))
        two_clus_first = None
        for off in range(0, len(dir_buf), 32):
            ent = dir_buf[off : off + 32]
            if ent[0] == 0:
                break
            if ent[11] == 0x0F:
                # Corrupt LFN checksum on Long_Corrupt_LFN.txt -> falls back to 8.3
                if ent[1] == ord("L") and ent[3] == ord("o"):
                    dir_buf[off + 13] ^= 0xFF
                continue
            if ent[0:8] == b"TWO_CLUS":
                two_clus_first = (struct.unpack_from("<H", ent, 20)[0] << 16) | struct.unpack_from("<H", ent, 26)[0]
        sd.write_sectors(m11mod_sec, bytes(dir_buf))
        self.assertIsNotNone(two_clus_first)
        # Corrupt LFN is ignored while 8.3 short name still works
        self.assertIsNone(read_fat32_file(sd, "M11MOD/Long_Corrupt_LFN.txt"))
        self.assertEqual(read_fat32_file(sd, "M11MOD/LONG_C~1.TXT"), b"ALIAS_OK")

        # Point first cluster to 0x0FFFFFF7 (bad cluster) -> returns None (truncated)
        fat_sec_idx = fat_start + (two_clus_first * 4) // SECTOR_SIZE
        fat_sec = bytearray(sd.read_sectors(fat_sec_idx, 1))
        struct.pack_into("<I", fat_sec, (two_clus_first * 4) % SECTOR_SIZE, 0x0FFFFFF7)
        sd.write_sectors(fat_sec_idx, bytes(fat_sec))
        self.assertIsNone(read_fat32_file(sd, "M11MOD/TWO_CLUS.BIN"))

        # Point first cluster to itself (cycle) -> returns None cleanly without hang
        struct.pack_into("<I", fat_sec, (two_clus_first * 4) % SECTOR_SIZE, two_clus_first)
        sd.write_sectors(fat_sec_idx, bytes(fat_sec))
        self.assertIsNone(read_fat32_file(sd, "M11MOD/TWO_CLUS.BIN"))

        # 1-cluster file (len(out) >= limit on first cluster) must STILL validate FAT[clus]
        sd_one = VirtualSdCard(size_mb=4096)
        sd_one.add_file("M11MOD/ONE_CLUS.BIN", b"ONE_CLUSTER_PAYLOAD")
        self.assertEqual(read_fat32_file(sd_one, "M11MOD/ONE_CLUS.BIN"), b"ONE_CLUSTER_PAYLOAD")
        bpb1 = sd_one.read_sectors(sd_one.part_start, 1)
        rsvd1 = struct.unpack_from("<H", bpb1, 14)[0]
        fat_sz1 = struct.unpack_from("<I", bpb1, 36)[0]
        fat_start1 = sd_one.part_start + rsvd1
        data_start1 = fat_start1 + 2 * fat_sz1
        spc1 = bpb1[13]
        dir1 = sd_one.read_sectors(data_start1 + (3 - 2) * spc1, spc1)
        one_clus_first = None
        for off in range(0, len(dir1), 32):
            ent = dir1[off : off + 32]
            if ent[0] == 0:
                break
            if ent[11] != 0x0F and ent[0:8] == b"ONE_CLUS":
                one_clus_first = (struct.unpack_from("<H", ent, 20)[0] << 16) | struct.unpack_from("<H", ent, 26)[0]
        self.assertIsNotNone(one_clus_first)
        fidx1 = fat_start1 + (one_clus_first * 4) // SECTOR_SIZE
        fsec1 = bytearray(sd_one.read_sectors(fidx1, 1))
        for bad_val in (0x0FFFFFF7, 0, 1, one_clus_first):
            struct.pack_into("<I", fsec1, (one_clus_first * 4) % SECTOR_SIZE, bad_val)
            sd_one.write_sectors(fidx1, bytes(fsec1))
            self.assertIsNone(read_fat32_file(sd_one, "M11MOD/ONE_CLUS.BIN"), f"FAT={bad_val:#x} should be rejected")

        # fat_sec_idx >= fat_start + fat_sz must be rejected even if < data_start (into FAT2)
        fat_oob_vol = Fat32Volume(total_sectors=0x100000, sectors_per_cluster=8, label="FATOOB")
        fat_oob_vol.add_file("HELLO.BIN", b"OOBFAT")
        oob_secs = fat_oob_vol.build_sectors()
        # Craft root dir entry pointing HELLO.BIN to cluster 130 (FAT sector 1), with BPB_FATSz32=1 & NumFATs=2
        oob_bpb = bytearray(oob_secs[0])
        rsvd_o = struct.unpack_from("<H", oob_bpb, 14)[0]
        orig_fat_sz = struct.unpack_from("<I", oob_bpb, 36)[0]
        orig_data_start = rsvd_o + 2 * orig_fat_sz
        struct.pack_into("<I", oob_bpb, 36, 1)  # fat_sz = 1 -> fat_start + fat_sz == rsvd_o + 1, data_start == rsvd_o + 2
        oob_secs[0] = oob_bpb
        new_data_start = rsvd_o + 2
        # Copy root dir from orig_data_start to new_data_start and point HELLO.BIN to cluster 130
        root_o = bytearray(oob_secs[orig_data_start])
        for off in range(0, len(root_o), 32):
            if root_o[off : off + 5] == b"HELLO":
                struct.pack_into("<H", root_o, off + 20, 0)
                struct.pack_into("<H", root_o, off + 26, 130)
        oob_secs[new_data_start] = root_o
        # Write payload at cluster 130 and put EOC in FAT2 (sector rsvd_o + 1)
        data_sec_130 = new_data_start + (130 - 2) * 8
        oob_secs[data_sec_130] = bytearray(b"OOBFAT".ljust(SECTOR_SIZE, b"\x00"))
        fake_fat2 = bytearray(SECTOR_SIZE)
        struct.pack_into("<I", fake_fat2, (130 * 4) % SECTOR_SIZE, 0x0FFFFFFF)
        oob_secs[rsvd_o + 1] = fake_fat2
        self.assertIsNone(read_fat32_file(_RawCard(oob_secs, 0x100000), "HELLO.BIN"))

        # Direct 0x05 -> 0xE5 short-name decoding test in root directory
        sd2 = VirtualSdCard(size_mb=4096)
        sd2.add_file("PLACEHOLDER.BIN", b"\x05DATA")
        bpb2 = sd2.read_sectors(sd2.part_start, 1)
        rsvd2 = struct.unpack_from("<H", bpb2, 14)[0]
        fat_sz2 = struct.unpack_from("<I", bpb2, 36)[0]
        root_sec2 = sd2.part_start + rsvd2 + 2 * fat_sz2
        root_buf = bytearray(sd2.read_sectors(root_sec2, bpb2[13]))
        for off in range(0, len(root_buf), 32):
            if root_buf[off : off + 8] == b"PLACEH~1":
                root_buf[off] = 0x05
        sd2.write_sectors(root_sec2, bytes(root_buf))
        self.assertEqual(read_fat32_file(sd2, "\xe5LACEH~1.BIN"), b"\x05DATA")

    def test_volatile_loader_executes_arm_code_and_applies_recipe(self):
        m = Machine(cores=1)
        m.map_ram(0x45000000, 0x01000000, "sdram")
        disp = m.add_device(Disp(m))
        sd = VirtualSdCard(size_mb=4096)
        m.models = {"sd1": sd, "disp": disp}

        marker_addr = 0x45F50000
        code_blob = pack_ram_module(
            _make_arm_marker_payload(marker_addr=marker_addr, marker_val=0x4D313152, ret_val=0x1100C0DE),
            flags=FLAG_CODE,
            load_addr=DEFAULT_LOAD_ADDR,
        )
        rcp = BUILTIN_RECIPES[2]  # Tungsten Night
        data_blob = pack_ram_module(
            json.dumps(asdict(rcp)).encode("utf-8"),
            flags=FLAG_DATA_ONLY,
            load_addr=SAFE_SDRAM_START + 0x1000,
        )
        sd.add_file("M11MOD/AUTOEXEC.BIN", code_blob)
        sd.add_file("M11MOD/RECIPE.M11M", data_blob)

        loader = VolatileSdRamLoader(m)
        results = loader.run_once()
        self.assertEqual([r.status for r in results], ["loaded_code", "loaded_data"])
        self.assertEqual(results[0].return_value, 0x1100C0DE)
        self.assertEqual(m.read_u32(marker_addr), 0x4D313152)
        self.assertEqual(results[1].recipe_name, "Tungsten Night")
        self.assertEqual(disp.lut.title, "Tungsten Night")

    def test_key_hold_and_sd_removal_leave_sdram_untouched(self):
        m = Machine(cores=1)
        m.map_ram(0x45000000, 0x01000000, "sdram")
        sd = VirtualSdCard(size_mb=4096)
        sd.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(_make_arm_marker_payload()))
        m.models = {"sd1": sd}

        # Cycle A: Play key held -> completely bypassed
        res_bypass = VolatileSdRamLoader(m, held_keys=("Play",)).run_once()
        self.assertEqual(res_bypass[0].status, "skipped_key_bypass")
        self.assertEqual(m.read_u32(DEFAULT_LOAD_ADDR), 0)
        self.assertEqual(m.read_u32(0x45F50000), 0)

        # Cycle B: SD1 ejected -> completely bypassed
        m.models["sd1"] = None
        res_no_sd = VolatileSdRamLoader(m).run_once()
        self.assertEqual(res_no_sd[0].status, "skipped_no_sd")
        self.assertEqual(m.read_u32(0x45F50000), 0)

        # Cycle C: Clean SD1 without M11MOD -> completely bypassed
        m.models["sd1"] = VirtualSdCard(size_mb=4096)
        res_clean = VolatileSdRamLoader(m).run_once()
        self.assertEqual(res_clean[0].status, "skipped_no_file")

        # Cycle D: Leica key name K_Play_Push bypasses; bare str rejected with TypeError
        m.models["sd1"] = sd
        res_leica_key = VolatileSdRamLoader(m, held_keys=("K_Play_Push",)).run_once()
        self.assertEqual(res_leica_key[0].status, "skipped_key_bypass")
        with self.assertRaises(TypeError):
            VolatileSdRamLoader(m, held_keys="Play")

    def test_distinct_defaults_role_matching_corrupt_json_and_unmapped_safety(self):
        m = Machine(cores=1)
        m.map_ram(0x45000000, 0x01000000, "sdram")
        disp = m.add_device(Disp(m))
        sd = VirtualSdCard(size_mb=4096)
        m.models = {"sd1": sd, "disp": disp}

        # Distinct default load addresses prevent RECIPE.M11M from overwriting AUTOEXEC.BIN
        code = _make_arm_marker_payload(ret_val=0x1234)
        code_blob = pack_ram_module(code, flags=FLAG_CODE)
        rcp_bytes = json.dumps(asdict(BUILTIN_RECIPES[0])).encode("utf-8")
        data_blob = pack_ram_module(rcp_bytes, flags=FLAG_DATA_ONLY)
        self.assertEqual(parse_ram_module(code_blob).load_addr, DEFAULT_LOAD_ADDR)
        self.assertEqual(parse_ram_module(data_blob).load_addr, DEFAULT_DATA_LOAD_ADDR)
        self.assertNotEqual(DEFAULT_LOAD_ADDR, DEFAULT_DATA_LOAD_ADDR)

        sd.add_file("M11MOD/AUTOEXEC.BIN", code_blob, rebuild=False)
        sd.add_file("M11MOD/RECIPE.M11M", data_blob, rebuild=False)
        sd.rebuild()
        res = VolatileSdRamLoader(m).run_once()
        self.assertEqual([r.status for r in res], ["loaded_code", "loaded_data"])
        self.assertEqual(m.read(DEFAULT_LOAD_ADDR, len(code)), code)
        self.assertEqual(m.read(DEFAULT_DATA_LOAD_ADDR, len(rcp_bytes)), rcp_bytes)

        # Role mismatch: FLAG_DATA_ONLY at code_path and FLAG_CODE at data_path -> rejected_corrupt
        sd2 = VirtualSdCard(size_mb=4096)
        sd2.add_file("M11MOD/AUTOEXEC.BIN", data_blob, rebuild=False)
        sd2.add_file("M11MOD/RECIPE.M11M", code_blob, rebuild=False)
        sd2.rebuild()
        m.models["sd1"] = sd2
        res_mismatch = VolatileSdRamLoader(m).run_once()
        self.assertEqual([r.status for r in res_mismatch], ["rejected_corrupt", "rejected_corrupt"])

        # Corrupt JSON / non-dict JSON / invalid FilmRecipe in FLAG_DATA_ONLY rejected BEFORE SDRAM write
        for bad_json in (b"\xff\xfe", b"{bad json", b"[1, 2, 3]", b'{"name": "X", "highlight_tone": "oops"}',
                         b'{"name": "X", "color": 1' + b"0" * 400 + b"}"):
            m.write(DEFAULT_DATA_LOAD_ADDR, b"\x00" * 64)
            sd_bad = VirtualSdCard(size_mb=4096)
            sd_bad.add_file("M11MOD/RECIPE.M11M", pack_ram_module(bad_json, flags=FLAG_DATA_ONLY))
            m.models["sd1"] = sd_bad
            res_bad = VolatileSdRamLoader(m).run_once()
            self.assertEqual(res_bad[0].status, "rejected_corrupt")
            self.assertEqual(m.read(DEFAULT_DATA_LOAD_ADDR, 16), b"\x00" * 16)

        # Unmapped SDRAM range rejected cleanly without crash
        m_unmapped = Machine(cores=1)
        m_unmapped.models = {"sd1": sd}
        res_unmapped = VolatileSdRamLoader(m_unmapped).run_once()
        self.assertEqual([r.status for r in res_unmapped], ["rejected_corrupt", "rejected_corrupt"])

        # Oversized M11M files (MAX_PAYLOAD_SIZE + 1 payload) reach parse_ram_module -> rejected_corrupt
        import zlib
        oversized_payload = b"\x00" * (MAX_PAYLOAD_SIZE + 1)
        for path, flag, addr in (
            ("M11MOD/AUTOEXEC.BIN", FLAG_CODE, DEFAULT_LOAD_ADDR),
            ("M11MOD/RECIPE.M11M", FLAG_DATA_ONLY, DEFAULT_DATA_LOAD_ADDR),
        ):
            body = struct.pack(
                "<4sHHIIII",
                RAM_MOD_MAGIC,
                RAM_MOD_VERSION,
                flag,
                addr,
                0,
                len(oversized_payload),
                zlib.crc32(oversized_payload) & 0xFFFFFFFF,
            )
            hcrc = zlib.crc32(body) & 0xFFFFFFFF
            oversized_blob = body + struct.pack("<II", hcrc, 0) + oversized_payload
            sd_big = VirtualSdCard(size_mb=4096)
            sd_big.add_file(path, oversized_blob)
            m.models["sd1"] = sd_big
            res_big = VolatileSdRamLoader(m).run_once()
            self.assertEqual(len(res_big), 1)
            self.assertEqual(res_big[0].status, "rejected_corrupt")
            self.assertEqual(res_big[0].path, path)

    def test_idempotency_reentrancy_tb_invalidation_and_live_run_all_resume(self):
        # 1. Reload TB invalidation & idempotency
        m = Machine(cores=2)
        m.map_ram(0x41000000, 0x00100000, "rtos")
        m.map_ram(0x45000000, 0x01000000, "sdram")
        sd = VirtualSdCard(size_mb=4096)
        m.models = {"sd1": sd}

        # Payload A increments counter at 0x45F60000 and returns 0x1111
        def make_inc_payload(ret_val: int) -> bytes:
            return struct.pack(
                "<9I",
                0xE3001000, 0xE34415F6,  # movw r1, #0; movt r1, #0x45F6
                0xE5912000,              # ldr r2, [r1]
                0xE2822001,              # add r2, r2, #1
                0xE5812000,              # str r2, [r1]
                0xE3000000 | (ret_val & 0xFFF) | (((ret_val >> 12) & 0xF) << 16),
                0xE3400000,              # movt r0, #0
                0xE3A040AA,              # clobber r4 = 0xAA
                0xE12FFF1E,              # bx lr
            )

        sd.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(make_inc_payload(0x1111)))
        loader = VolatileSdRamLoader(m)
        r1 = loader.run_once()
        self.assertEqual(r1[0].return_value, 0x1111)
        self.assertEqual(m.read_u32(0x45F60000), 1)
        # Second call is idempotent (cached result, counter stays 1)
        r1_cached = loader.run_once()
        self.assertEqual(r1_cached[0].return_value, 0x1111)
        self.assertEqual(m.read_u32(0x45F60000), 1)

        # Replace payload at SAME DEFAULT_LOAD_ADDR and force=True -> TB cache invalidated!
        sd2 = VirtualSdCard(size_mb=4096)
        sd2.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(make_inc_payload(0x2222)))
        m.models["sd1"] = sd2
        r2 = loader.run_once(force=True)
        self.assertEqual(r2[0].return_value, 0x2222)
        self.assertEqual(m.read_u32(0x45F60000), 2)

        # Re-entrancy guard when _running is True
        loader._running = True
        r_reent = loader.run_once(force=True)
        self.assertEqual(m.read_u32(0x45F60000), 2)
        self.assertEqual(r_reent[0].return_value, 0x2222)
        loader._running = False

        # 2. Live run_all() with install_hook(HSK_SD_READY_CHECK_FW):
        #    Firmware starts in SVC mode (0x13), sets r4..r12, sp, & CPSR Z=0, calls
        #    HSK_SD_READY_CHECK_FW twice inside run_all(); payload switches CPSR mode
        #    to SYS (0x1F), clobbers sp/r4/r12 & Z=1, then returns. Verify CPSR is
        #    restored BEFORE banked sp/lr and execution resumes cleanly without loop!
        m2 = Machine(cores=1)
        m2.map_ram(0x41000000, 0x00800000, "rtos")
        m2.map_ram(0x45000000, 0x01000000, "sdram")
        marker_addr = 0x45F50000
        # Payload saves return addr in r3, writes marker, switches to SYS mode (0xDF),
        # clobbers sp_usr/r4/r12/Z=1, and returns via bx r3 STILL in SYS mode!
        clobber_payload = struct.pack(
            "<12I",
            0xE1A0300E,              # mov r3, lr (save ret_trampoline before mode switch)
            0xE3001000, 0xE34415F5,  # r1 = 0x45F50000
            0xE30C20DE, 0xE34C2AFE,  # r2 = 0xCAFEC0DE
            0xE5812000,              # str r2, [r1]
            0xE321F0DF,              # msr cpsr_c, #0xDF (SYS mode, IRQ/FIQ disabled)
            0xE3A0D000,              # mov sp, #0 (clobbers SYS sp)
            0xE3A040FF,              # clobber r4 = 0xFF
            0xE3A0C0EE,              # clobber r12 = 0xEE
            0xE1500000,              # cmp r0, r0 (sets Z=1)
            0xE12FFF13,              # bx r3 (returns while still in SYS mode!)
        )
        sd3 = VirtualSdCard(size_mb=4096)
        sd3.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(clobber_payload))
        m2.models = {"sd1": sd3}

        m2.write_u32(HSK_SD_READY_CHECK_FW, 0xE12FFF1E)  # bx lr
        start = 0x41124900
        bl_off1 = (((HSK_SD_READY_CHECK_FW - (start + 0x10 + 8)) >> 2) & 0x00FFFFFF) | 0xEB000000
        bl_off2 = (((HSK_SD_READY_CHECK_FW - (start + 0x14 + 8)) >> 2) & 0x00FFFFFF) | 0xEB000000
        prog = struct.pack(
            "<13I",
            0xE3A04042,              # +00: mov r4, #0x42
            0xE3A0C077,              # +04: mov r12, #0x77
            0xE3A00001,              # +08: mov r0, #1
            0xE3500002,              # +0C: cmp r0, #2  (Z=0)
            bl_off1,                 # +10: bl HSK_SD_READY_CHECK_FW
            bl_off2,                 # +14: bl HSK_SD_READY_CHECK_FW
            0x0A000003,              # +18: beq fail (+0x2C)
            0xE59F500C,              # +1C: ldr r5, [pc, #12] -> +0x30 (marker_addr)
            0xE5956000,              # +20: ldr r6, [r5]
            0xEAFFFFFE,              # +24: b . (ok)
            0xE1A00000,              # +28: nop
            0xEAFFFFFE,              # +2C: fail: b .
            marker_addr,             # +30: .word marker_addr
        )
        m2.write(start, prog)
        m2.set_reg("cpsr", (m2.reg("cpsr") & ~0x1F) | 0x13)  # SVC mode
        m2.set_reg("sp", 0x45FF0000)

        live_loader = VolatileSdRamLoader(m2)
        live_loader.install_hook(HSK_SD_READY_CHECK_FW)
        time_before = m2.time
        res_run = m2.run_all(start, max_instructions=20_000, slice_size=50, waiting_rounds=3)
        self.assertEqual(res_run.reason, "all waiting")
        self.assertTrue(live_loader.executed)
        self.assertEqual(live_loader.results[0].status, "loaded_code")
        self.assertEqual(m2.cores[0].pc, start + 0x24)  # did NOT take beq fail!
        self.assertEqual(m2.reg("cpsr") & 0x1F, 0x13)    # SVC mode restored!
        self.assertEqual(m2.reg("sp"), 0x45FF0000)       # banked SVC sp restored!
        self.assertEqual(m2.reg("r4"), 0x42)
        self.assertEqual(m2.reg("r12"), 0x77)
        self.assertEqual(m2.reg("r6"), 0xCAFEC0DE)
        self.assertLess(m2.time - time_before, 1000)     # loader overhead not charged to machine.time!

    def test_thumb_cpsr_t_and_it_preservation_across_run_once_and_live_hook(self):
        # 1. Direct run_once() from Thumb SVC state with IT bits set:
        #    payload must observe IT/J/E/T cleared, and caller's CPSR (including T & IT)
        #    plus banked SVC sp/lr/pc must be preserved on return.
        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x00100000, "rtos")
        m.map_ram(0x45000000, 0x01000000, "sdram")
        marker_addr = 0x45F50000
        # ARM payload: capture cpsr into marker_addr, return 0x54484D42
        payload = struct.pack(
            "<9I",
            0xE10F1000,              # mrs r1, cpsr
            0xE3002000, 0xE34425F5,  # r2 = 0x45F50000
            0xE5821000,              # str r1, [r2]
            0xE3040D42, 0xE3450448,  # r0 = 0x54484D42
            0xE12FFF1E,              # bx lr
            0xE1A00000,
            0xE1A00000,
        )
        sd = VirtualSdCard(size_mb=4096)
        sd.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(payload))
        m.models = {"sd1": sd}

        saved_cpsr = (m.reg("cpsr") & ~0x1F) | 0x13 | 0x20 | 0x07000400  # SVC + Thumb + J + IT bits
        m.set_reg("pc", 0x41000100)
        m.set_reg("cpsr", saved_cpsr)
        m.set_reg("sp", 0x45FF0000)
        m.set_reg("lr", 0x41000201)
        saved_cpsr = m.reg("cpsr")
        self.assertEqual(saved_cpsr & 0x20, 0x20)

        res = VolatileSdRamLoader(m).run_once()
        self.assertEqual(res[0].status, "loaded_code")
        self.assertEqual(res[0].return_value, 0x54484D42)
        payload_cpsr = m.read_u32(marker_addr)
        self.assertEqual(payload_cpsr & 0x0700FE20, 0)  # IT/J/E/T cleared inside ARM payload
        self.assertEqual(m.reg("cpsr") & 0x20, 0x20)    # CPSR.T preserved!
        self.assertEqual(m.reg("cpsr"), saved_cpsr)
        self.assertEqual(m.reg("sp"), 0x45FF0000)
        self.assertEqual(m.reg("lr"), 0x41000201)
        self.assertEqual(m.reg("pc"), 0x41000100)

        # 2. Live Thumb caller hitting install_hook(HSK_SD_READY_CHECK_FW) inside run_all()
        m2 = Machine(cores=1)
        m2.map_ram(0x41000000, 0x00800000, "rtos")
        m2.map_ram(0x45000000, 0x01000000, "sdram")
        sd2 = VirtualSdCard(size_mb=4096)
        sd2.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(_make_arm_marker_payload(marker_addr=marker_addr, marker_val=0x13572468)))
        m2.models = {"sd1": sd2}

        # Thumb bx lr at HSK_SD_READY_CHECK_FW, 0x18 bytes after the program
        m2.write(HSK_SD_READY_CHECK_FW, struct.pack("<H", 0x4770))
        start = HSK_SD_READY_CHECK_FW - 0x18
        # Thumb program:
        #   +00: movs r4, #0x42 (0x2442)
        #   +02: movs r0, #1    (0x2001)
        #   +04: cmp  r0, #2    (0x2802)  -> Z=0
        #   +06: bl   +18 (offset = 0x18 - (0x06 + 4) = 0x0E -> imm11 = 7)
        #   +0A: bl   +18 (offset = 0x18 - (0x0A + 4) = 0x0A -> imm11 = 5)
        #   +0E: beq  fail (+4 -> +14) (0xD001)
        #   +10: b    .         (0xE7FE)  -> ok
        #   +12: nop            (0xBF00)
        #   +14: b    .         (0xE7FE)  -> fail
        thumb_prog = struct.pack(
            "<11H",
            0x2442,
            0x2001,
            0x2802,
            0xF000, 0xF807,
            0xF000, 0xF805,
            0xD001,
            0xE7FE,
            0xBF00,
            0xE7FE,
        )
        m2.write(start, thumb_prog)
        m2.set_reg("cpsr", (m2.reg("cpsr") & ~0x1F) | 0x13 | 0x20)  # SVC + Thumb
        m2.set_reg("sp", 0x45FF0000)

        live_loader = VolatileSdRamLoader(m2)
        live_loader.install_hook(HSK_SD_READY_CHECK_FW)
        res_run = m2.run_all(start | 1, max_instructions=20_000, slice_size=50, waiting_rounds=3)
        self.assertEqual(res_run.reason, "all waiting")
        self.assertTrue(live_loader.executed)
        self.assertEqual(live_loader.results[0].status, "loaded_code")
        self.assertEqual(m2.cores[0].pc, start + 0x10)
        self.assertEqual(m2.reg("cpsr") & 0x20, 0x20)   # Thumb state preserved!
        self.assertEqual(m2.reg("cpsr") & 0x1F, 0x13)   # SVC mode preserved!
        self.assertEqual(m2.reg("sp"), 0x45FF0000)
        self.assertEqual(m2.reg("r4"), 0x42)
        self.assertEqual(m2.read_u32(marker_addr), 0x13572468)

    def test_round3_oversized_corrupt_fat_multicore_and_validation(self):
        from m11lab.ramloader import _has_recovery_key, _normalize_held_keys

        m = Machine(cores=1)
        m.map_ram(0x45000000, 0x01000000, "sdram")

        # H1: Huge oversized file (> MAX_PAYLOAD_SIZE + RAM_MOD_HEADER_SIZE) -> rejected_corrupt (not skipped_no_file)
        sd_huge = VirtualSdCard(size_mb=4096)
        sd_huge.add_file("M11MOD/AUTOEXEC.BIN", b"\x00" * (MAX_PAYLOAD_SIZE + RAM_MOD_HEADER_SIZE + 8192))
        m.models = {"sd1": sd_huge}
        res_huge = VolatileSdRamLoader(m).run_once()
        self.assertEqual([r.status for r in res_huge], ["rejected_corrupt"])
        self.assertEqual(res_huge[0].path, "M11MOD/AUTOEXEC.BIN")

        # H1: Existing file with corrupt FAT chain -> rejected_corrupt (not skipped_no_file)
        sd_corrupt = VirtualSdCard(size_mb=4096)
        sd_corrupt.add_file("M11MOD/AUTOEXEC.BIN", pack_ram_module(_make_arm_marker_payload()))
        bpb = sd_corrupt.read_sectors(sd_corrupt.part_start, 1)
        rsvd = struct.unpack_from("<H", bpb, 14)[0]
        fat_sz = struct.unpack_from("<I", bpb, 36)[0]
        fat_start = sd_corrupt.part_start + rsvd
        data_start = fat_start + 2 * fat_sz
        spc = bpb[13]
        dir_buf = sd_corrupt.read_sectors(data_start + (3 - 2) * spc, spc)
        file_clus = None
        for off in range(0, len(dir_buf), 32):
            ent = dir_buf[off : off + 32]
            if ent[0] == 0:
                break
            if ent[11] != 0x0F and ent[0:8] == b"AUTOEXEC":
                file_clus = (struct.unpack_from("<H", ent, 20)[0] << 16) | struct.unpack_from("<H", ent, 26)[0]
        self.assertIsNotNone(file_clus)
        fsec_idx = fat_start + (file_clus * 4) // SECTOR_SIZE
        fsec = bytearray(sd_corrupt.read_sectors(fsec_idx, 1))
        struct.pack_into("<I", fsec, (file_clus * 4) % SECTOR_SIZE, 0x0FFFFFF7)
        sd_corrupt.write_sectors(fsec_idx, bytes(fsec))
        m.models = {"sd1": sd_corrupt}
        res_corrupt = VolatileSdRamLoader(m).run_once()
        self.assertEqual([r.status for r in res_corrupt], ["rejected_corrupt"])

        # L3: Arbitrary corrupt subdir entry with clus == 0 must NOT remap to root_clus
        sd_sub0 = VirtualSdCard(size_mb=4096)
        sd_sub0.add_file("AUTOEXEC.BIN", b"ROOT_FILE")
        sd_sub0.mkdir("M11MOD")
        bpb0 = sd_sub0.read_sectors(sd_sub0.part_start, 1)
        rsvd0 = struct.unpack_from("<H", bpb0, 14)[0]
        fat_sz0 = struct.unpack_from("<I", bpb0, 36)[0]
        root_sec0 = sd_sub0.part_start + rsvd0 + 2 * fat_sz0
        rbuf = bytearray(sd_sub0.read_sectors(root_sec0, bpb0[13]))
        for off in range(0, len(rbuf), 32):
            if rbuf[off : off + 6] == b"M11MOD":
                struct.pack_into("<H", rbuf, off + 20, 0)
                struct.pack_into("<H", rbuf, off + 26, 0)
        sd_sub0.write_sectors(root_sec0, bytes(rbuf))
        self.assertIsNone(read_fat32_file(sd_sub0, "M11MOD/AUTOEXEC.BIN"))
        m.models = {"sd1": sd_sub0}
        res_sub0 = VolatileSdRamLoader(m).run_once()
        self.assertEqual([r.status for r in res_sub0], ["rejected_corrupt", "rejected_corrupt"])

        # L4: Unaligned load_addr for FLAG_CODE rejected in pack & parse
        code = _make_arm_marker_payload()
        with self.assertRaises(RamModuleError):
            pack_ram_module(code, flags=FLAG_CODE, load_addr=DEFAULT_LOAD_ADDR + 2)
        import zlib
        bad_body = struct.pack(
            "<4sHHIIII", RAM_MOD_MAGIC, RAM_MOD_VERSION, FLAG_CODE,
            DEFAULT_LOAD_ADDR + 2, 0, len(code), zlib.crc32(code) & 0xFFFFFFFF,
        )
        bad_blob = bad_body + struct.pack("<II", zlib.crc32(bad_body) & 0xFFFFFFFF, 0) + code
        with self.assertRaises(RamModuleError):
            parse_ram_module(bad_blob)

        # L5: dict rejected in _normalize_held_keys / _has_recovery_key / VolatileSdRamLoader
        with self.assertRaises(TypeError):
            _normalize_held_keys({"Play": False})
        with self.assertRaises(TypeError):
            _has_recovery_key({"Play": False})
        with self.assertRaises(TypeError):
            VolatileSdRamLoader(m, held_keys={"Play": False})

        # M2: Multi-core install_hook pauses sibling core hitting address while _pending is True
        m2 = Machine(cores=2)
        m2.map_ram(0x41000000, 0x00800000, "rtos")
        m2.map_ram(0x45000000, 0x01000000, "sdram")
        marker_addr = 0x45F50000
        sd_mc = VirtualSdCard(size_mb=4096)
        sd_mc.add_file(
            "M11MOD/AUTOEXEC.BIN",
            pack_ram_module(_make_arm_marker_payload(marker_addr=marker_addr, marker_val=0x55AA55AA)),
        )
        m2.models = {"sd1": sd_mc}
        # Both cores execute HSK_SD_READY_CHECK_FW (nop), then read marker_addr into r6, then loop.
        m2.write(
            HSK_SD_READY_CHECK_FW,
            struct.pack(
                "<5I",
                0xE1A00000,  # +00: nop (hook target)
                0xE59F5004,  # +04: ldr r5, [pc, #4] -> +10 (marker_addr)
                0xE5956000,  # +08: ldr r6, [r5]
                0xEAFFFFFE,  # +0C: b .
                marker_addr,  # +10: .word marker_addr
            ),
        )
        mc_loader = VolatileSdRamLoader(m2)
        mc_loader.install_hook(HSK_SD_READY_CHECK_FW)
        res_mc = m2.run_all(HSK_SD_READY_CHECK_FW, max_instructions=20_000, slice_size=50, waiting_rounds=3)
        self.assertEqual(res_mc.reason, "all waiting")
        self.assertTrue(mc_loader.executed)
        self.assertEqual(m2.cores[0].reg("r6"), 0x55AA55AA)
        self.assertEqual(m2.cores[1].reg("r6"), 0x55AA55AA)


if __name__ == "__main__":
    unittest.main()
