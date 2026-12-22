# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for the A/B slot-selection model and the SD update simulation."""
import struct
import unittest
from dataclasses import replace

from m11lab import recovery
from m11lab.storage import VirtualEmmc


class Boot2RecoveryTests(unittest.TestCase):
    def test_cm0_magic_math_matches_firmware(self):
        self.assertEqual(recovery.magic_to_slot(0x41505031), recovery.SLOT_A)
        self.assertEqual(recovery.magic_to_slot(0x41505032), recovery.SLOT_B)
        # Unknown/uninitialized BOOT2 defaults safely to Slot A (GPP1)
        self.assertEqual(recovery.magic_to_slot(0x00000000), recovery.SLOT_A)
        self.assertEqual(recovery.magic_to_slot(0xFFFFFFFF), recovery.SLOT_A)

    def test_boot2_sector_roundtrip_and_crc_guard(self):
        emmc = VirtualEmmc()
        cfg = recovery.stage_trial_boot(emmc, target_slot=recovery.SLOT_B, max_attempts=2)
        self.assertEqual(cfg.active_slot, recovery.SLOT_B)
        self.assertTrue(cfg.trial_pending)
        self.assertEqual(cfg.attempts_left, 2)

        raw = emmc.read_sectors(0, 1, VirtualEmmc.BOOT2)
        self.assertEqual(struct.unpack_from("<I", raw, 0)[0], recovery.SLOT_B_MAGIC)
        parsed = recovery.Boot2Config.read_from(emmc)
        self.assertEqual(parsed, cfg)

        # Corrupting the trial record CRC sets corrupt=True and select_boot_slot fails safe
        bad = bytearray(raw)
        bad[recovery.TRIAL_OFFSET + 5] ^= 0xFF
        emmc.write_sectors(0, bytes(bad), VirtualEmmc.BOOT2)
        corrupted = recovery.Boot2Config.read_from(emmc)
        self.assertEqual(corrupted.active_slot, recovery.SLOT_B)
        self.assertFalse(corrupted.trial_pending)
        self.assertTrue(corrupted.corrupt)
        slot_fb, act_fb, cfg_fb = recovery.select_boot_slot(emmc)
        self.assertEqual((slot_fb, act_fb), (recovery.SLOT_A, "corrupt_rollback"))
        self.assertFalse(cfg_fb.corrupt)
        self.assertEqual(cfg_fb.rollback_count, 1)

        # Non-zero garbage in [0x10:0x20] without M11R magic also reports corrupt=True
        garbage = bytearray(512)
        struct.pack_into("<I", garbage, 0, recovery.SLOT_B_MAGIC)
        garbage[recovery.TRIAL_OFFSET : recovery.TRIAL_OFFSET + 4] = b"JUNK"
        parsed_garbage = recovery.Boot2Config.from_sector(garbage)
        self.assertTrue(parsed_garbage.corrupt)

    def test_boot2_preserves_other_bytes_and_syncs_boot1(self):
        emmc = VirtualEmmc()
        # Seed BOOT1 header with distinct Slot A / Slot B CM0 sizes and magic
        boot1 = bytearray(512)
        struct.pack_into("<IIII", boot1, 0x0C, 0x1111, 0x00000800, 0x2222, 0x00040800)
        boot1[0x20:0x38] = VirtualEmmc.BOOT1_MAGIC
        emmc.write_sectors(0, bytes(boot1), VirtualEmmc.BOOT1)

        # Seed BOOT2 with custom bytes outside [0:4] and [0x10:0x20]
        boot2 = bytearray(512)
        struct.pack_into("<I", boot2, 0, recovery.SLOT_A_MAGIC)
        boot2[0x04:0x10] = b"KEEP_HEAD_12"
        boot2[0x20:0x30] = b"KEEP_TAIL_16BYTE"
        emmc.write_sectors(0, bytes(boot2), VirtualEmmc.BOOT2)

        recovery.stage_trial_boot(emmc, target_slot=recovery.SLOT_B, max_attempts=1)
        b2_staged = emmc.read_sectors(0, 1, VirtualEmmc.BOOT2)
        self.assertEqual(b2_staged[0x04:0x10], b"KEEP_HEAD_12")
        self.assertEqual(b2_staged[0x20:0x30], b"KEEP_TAIL_16BYTE")
        b1_staged = emmc.read_sectors(0, 1, VirtualEmmc.BOOT1)
        self.assertEqual(struct.unpack_from("<IIII", b1_staged, 0x0C), (0x2222, 0x00040800, 0x1111, 0x00000800))
        self.assertEqual(b1_staged[0x20:0x38], VirtualEmmc.BOOT1_MAGIC)

        # Exhaust attempts -> auto rollback flips BOTH BOOT2 and BOOT1 back to Slot A
        recovery.select_boot_slot(emmc)
        slot_rb, act_rb, _ = recovery.select_boot_slot(emmc)
        self.assertEqual((slot_rb, act_rb), (recovery.SLOT_A, "auto_rollback"))
        b1_rb = emmc.read_sectors(0, 1, VirtualEmmc.BOOT1)
        self.assertEqual(struct.unpack_from("<IIII", b1_rb, 0x0C), (0x1111, 0x00000800, 0x2222, 0x00040800))
        b2_rb = emmc.read_sectors(0, 1, VirtualEmmc.BOOT2)
        self.assertEqual(b2_rb[0x04:0x10], b"KEEP_HEAD_12")
        self.assertEqual(b2_rb[0x20:0x30], b"KEEP_TAIL_16BYTE")

    def test_power_loss_safe_auto_rollback_on_failed_trial(self):
        emmc = VirtualEmmc()
        recovery.stage_trial_boot(emmc, target_slot=recovery.SLOT_B, max_attempts=1)

        # Cycle 1: selects Slot B, decrements attempts_left to 0 BEFORE launching Slot B
        slot1, action1, cfg1 = recovery.select_boot_slot(emmc)
        self.assertEqual((slot1, action1), (recovery.SLOT_B, "trial_boot"))
        self.assertEqual(cfg1.attempts_left, 0)
        self.assertTrue(cfg1.trial_pending)

        # Simulate hard crash / power loss (confirm_boot_ok is NEVER called!)
        recovery.record_boot_failure(emmc, recovery.ERR_FAULT)

        # Cycle 2: automatically flips BOOT2[0:4] back to Slot A (0x41505031)
        slot2, action2, cfg2 = recovery.select_boot_slot(emmc)
        self.assertEqual((slot2, action2), (recovery.SLOT_A, "auto_rollback"))
        self.assertFalse(cfg2.trial_pending)
        self.assertEqual(cfg2.rollback_count, 1)
        self.assertEqual(cfg2.last_error, recovery.ERR_FAULT)
        raw = emmc.read_sectors(0, 1, VirtualEmmc.BOOT2)
        self.assertEqual(struct.unpack_from("<I", raw, 0)[0], recovery.SLOT_A_MAGIC)

    def test_healthy_trial_boot_confirms_slot_b_permanently(self):
        emmc = VirtualEmmc()
        recovery.stage_trial_boot(emmc, target_slot=recovery.SLOT_B, max_attempts=1)
        slot1, action1, _ = recovery.select_boot_slot(emmc)
        self.assertEqual((slot1, action1), (recovery.SLOT_B, "trial_boot"))
        recovery.confirm_boot_ok(emmc)

        # Next boot stays permanently on Slot B as normal_boot
        slot2, action2, cfg2 = recovery.select_boot_slot(emmc)
        self.assertEqual((slot2, action2), (recovery.SLOT_B, "normal_boot"))
        self.assertFalse(cfg2.trial_pending)
        self.assertEqual(cfg2.rollback_count, 0)

    def test_emergency_key_hold_bypasses_broken_slot_b(self):
        emmc = VirtualEmmc()
        recovery.stage_trial_boot(emmc, target_slot=recovery.SLOT_B, max_attempts=3)
        slot, action, cfg = recovery.select_boot_slot(emmc, held_keys=("K_Play_Push",))
        self.assertEqual((slot, action), (recovery.SLOT_A, "key_bypass_rollback"))
        self.assertEqual(cfg.last_error, recovery.ERR_KEY_BYPASS)
        self.assertEqual(cfg.rollback_count, 1)
        self.assertFalse(cfg.trial_pending)

        # Pressing recovery key when already on fallback returns already_on_fallback without bumping rollback_count
        slot2, action2, cfg2 = recovery.select_boot_slot(emmc, held_keys=("K_Menu_Push",))
        self.assertEqual((slot2, action2), (recovery.SLOT_A, "already_on_fallback"))
        self.assertEqual(cfg2.rollback_count, 1)

        # Bare str or sequence with non-str entry rejected with TypeError
        with self.assertRaises(TypeError):
            recovery.select_boot_slot(emmc, held_keys="Play")
        with self.assertRaises(TypeError):
            recovery.select_boot_slot(emmc, held_keys=("Play", 123))
        with self.assertRaises(TypeError):
            recovery.select_boot_slot(emmc, held_keys=(k for k in ("K_Menu_Push", None)))

    def test_stage_validation_and_rollback_saturation(self):
        emmc = VirtualEmmc()
        for kwargs in (
            {"target_slot": VirtualEmmc.UDA, "fallback_slot": recovery.SLOT_A},
            {"target_slot": recovery.SLOT_B, "fallback_slot": VirtualEmmc.GPP3},
            {"target_slot": recovery.SLOT_A, "fallback_slot": recovery.SLOT_A},
            {"max_attempts": 0},
            {"max_attempts": 256},
            {"max_attempts": True},
        ):
            with self.assertRaises(ValueError):
                recovery.stage_trial_boot(emmc, **kwargs)

        # Saturate rollback_count at 255
        recovery.Boot2Config(
            active_slot=recovery.SLOT_B,
            trial_pending=True,
            attempts_left=0,
            fallback_slot=recovery.SLOT_A,
            rollback_count=255,
        ).write_to(emmc)
        _, action, cfg = recovery.select_boot_slot(emmc)
        self.assertEqual(action, "auto_rollback")
        self.assertEqual(cfg.rollback_count, 255)


class ABBootSupervisorTests(unittest.TestCase):
    def _make_fake_fw(self, slot_behavior: dict[int, str]):
        from m11lab.guestlog import LogCapture
        from m11lab.machine import Machine

        class _FakeRig:
            def __init__(self, main, emmc):
                self._main = main
                self._emmc = emmc

            def __getitem__(self, name):
                return self._main

            def run(self, max_instructions=40_000_000):
                slot = recovery.Boot2Config.read_from(self._emmc).active_slot
                mode = slot_behavior[slot]
                if mode == "healthy":
                    self._main.log.lines.append((self._main.time, 0, 2, "Go to RUN received"))
                    res = self._main.run_all(0x41000000, max_instructions=10_000, slice_size=100, waiting_rounds=0)
                    return self._main, res
                if mode == "stuck":
                    res = self._main.run_all(0x41000000, max_instructions=10_000, slice_size=100, waiting_rounds=2)
                    return self._main, res
                if mode == "fault":
                    self._main.write_u32(0x41000000, 0xE7F000F0)  # UDF
                    res = self._main.run_all(0x41000000, max_instructions=10_000, slice_size=100)
                    return self._main, res
                res = self._main.run_all(0x41000000, max_instructions=500, slice_size=100, waiting_rounds=0)
                return self._main, res

        class _FakeFw:
            def rig(self, cores=4, bootloader=True):
                m = Machine(cores=1, name="main")
                m.map_ram(0x41000000, 0x10000, "code")
                # Infinite loop (b .)
                m.write_u32(0x41000000, 0xEAFFFFFE)
                m.log = LogCapture(m, 0x4100F000)
                emmc = VirtualEmmc()
                m.models = {"emmc": emmc}
                return _FakeRig(m, emmc)

        return _FakeFw()

    def test_supervisor_error_mapping_and_last_error_preservation(self):
        emmc = VirtualEmmc()
        fw = self._make_fake_fw({recovery.SLOT_A: "healthy", recovery.SLOT_B: "stuck"})
        sup = recovery.ABBootSupervisor(fw, emmc=emmc)

        with self.assertRaises(ValueError):
            sup.boot_with_auto_recovery(max_cycles=0)
        with self.assertRaises(ValueError):
            sup.boot_cycle(max_instructions=0)

        recovery.stage_trial_boot(emmc, target_slot=recovery.SLOT_B, max_attempts=1)
        results = sup.boot_with_auto_recovery(max_instructions=10_000, max_cycles=2)
        self.assertEqual([r.slot for r in results], [recovery.SLOT_B, recovery.SLOT_A])
        self.assertEqual([r.healthy for r in results], [False, True])
        self.assertEqual(results[1].action, "auto_rollback")
        self.assertEqual(results[1].reason, "confirmed_run")
        self.assertLess(results[1].instructions, 10_000)

        # Cycle 2 auto_rollback to healthy Slot A must preserve ERR_STUCK from Slot B
        cfg_after_rb = recovery.Boot2Config.read_from(emmc)
        self.assertEqual(cfg_after_rb.last_error, recovery.ERR_STUCK)
        self.assertEqual(cfg_after_rb.rollback_count, 1)

        # Subsequent normal_boot on Slot A must ALSO preserve last_error and stop early
        r3 = sup.boot_cycle(max_instructions=10_000)
        self.assertTrue(r3.healthy)
        self.assertEqual(r3.action, "normal_boot")
        self.assertEqual(r3.reason, "confirmed_run")
        self.assertLess(r3.instructions, 10_000)
        self.assertEqual(recovery.Boot2Config.read_from(emmc).last_error, recovery.ERR_STUCK)


class UpdaterHooksTests(unittest.TestCase):
    def test_fast_updater_md5_lz_sleep_skip_and_conditional_switch(self):
        import hashlib
        from m11lab.machine import Machine
        from m11lab.updater import (
            ADDR_FW_LZ_DECOMP,
            ADDR_FW_MD5,
            ADDR_FW_TOC_SLEEP,
            ADDR_FW_UPDATE_RUN,
            ADDR_HSK_LOG_LEVEL,
            ADDR_START_FW_UPD_CALL,
            ADDR_SWITCH_FW_PART,
            FirmwareUpdateReport,
            attach_fast_updater_hooks,
            start_update_patch,
        )

        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x01000000, "rtos")
        m.map_ram(0x43000000, 0x01000000, "data")
        m.map_ram(0x45000000, 0x00100000, "buf")
        m.write_u32(ADDR_HSK_LOG_LEVEL, 5)
        stats = attach_fast_updater_hooks(m, verbose_after_md5=2)

        # Test MD5 hook at 0x4113103c(src, len, dst16) & verbose_after_md5 >= trigger once
        payload = b"Leica M11 updater MD5 test payload"
        m.write(0x45000000, payload)
        rc, res = m.call(ADDR_FW_MD5, 0x45000000, len(payload), 0x45001000)
        self.assertEqual(res.reason, "returned")
        self.assertEqual(rc, 0)
        self.assertEqual(m.read(0x45001000, 16), hashlib.md5(payload).digest())
        self.assertEqual(stats.md5_count, 1)
        self.assertEqual(m.read_u32(ADDR_HSK_LOG_LEVEL), 5)

        m.call(ADDR_FW_MD5, 0x45000000, len(payload), 0x45001000)
        self.assertEqual(stats.md5_count, 2)
        self.assertEqual(m.read_u32(ADDR_HSK_LOG_LEVEL), 0)
        m.write_u32(ADDR_HSK_LOG_LEVEL, 3)
        m.call(ADDR_FW_MD5, 0x45000000, len(payload), 0x45001000)
        self.assertEqual(m.read_u32(ADDR_HSK_LOG_LEVEL), 3)  # triggered only once

        # Test Leica LZ stream hook at 0x4112cfcc(src, dst, comp_len)
        lz_stream = bytes([0xFF, ord("A"), ord("B"), ord("C"), 0xFF, 3, 3])
        m.write(0x45002000, lz_stream)
        out_len, res2 = m.call(ADDR_FW_LZ_DECOMP, 0x45002000, 0x45003000, len(lz_stream))
        self.assertEqual(res2.reason, "returned")
        self.assertEqual(out_len, 6)
        self.assertEqual(m.read(0x45003000, 6), b"ABCABC")
        self.assertEqual(stats.decompressed_bytes, 6)

        # Corrupt LZ stream and unmapped buffer return 0xFFFFFFFF instead of crashing
        m.write(0x45002000, bytes([0xFF, 0xFF]))  # truncated escape
        bad_len, bad_res = m.call(ADDR_FW_LZ_DECOMP, 0x45002000, 0x45003000, 2)
        self.assertEqual(bad_res.reason, "returned")
        self.assertEqual(bad_len, 0xFFFFFFFF)
        oob_len, oob_res = m.call(ADDR_FW_LZ_DECOMP, 0x70000000, 0x45003000, 16)
        self.assertEqual(oob_res.reason, "returned")
        self.assertEqual(oob_len, 0xFFFFFFFF)

        # Test ADDR_FW_TOC_SLEEP skips bl cleanly (pc += 4) without entering sleep target
        sleep_target = 0x413EB048
        m.write_u32(sleep_target, 0xE5801000)  # would fault if executed
        bl_sleep = 0xEB000000 | (((sleep_target - (ADDR_FW_TOC_SLEEP + 8)) >> 2) & 0x00FFFFFF)
        m.write_u32(ADDR_FW_TOC_SLEEP - 4, 0xE3A00032)  # mov r0, #0x32
        m.write_u32(ADDR_FW_TOC_SLEEP, bl_sleep)
        m.write_u32(ADDR_FW_TOC_SLEEP + 4, 0xE3A04077)  # mov r4, #0x77
        m.write_u32(ADDR_FW_TOC_SLEEP + 8, 0xE12FFF1E)  # bx lr
        rc_sleep, res_sleep = m.call(ADDR_FW_TOC_SLEEP - 4)
        self.assertEqual((rc_sleep, res_sleep.reason, m.reg("r4")), (0, "returned", 0x77))

        # Test conditional switch patch at ADDR_START_FW_UPD_CALL
        switch_calls = [0]
        upd_ret_val = [0x2002]
        m.on(ADDR_FW_UPDATE_RUN, lambda mach: mach.ret(upd_ret_val[0]), "mock_upd")
        m.on(ADDR_SWITCH_FW_PART, lambda mach: (switch_calls.__setitem__(0, switch_calls[0] + 1), mach.ret(0)), "mock_sw")
        m.write(ADDR_START_FW_UPD_CALL, start_update_patch())
        m.write_u32(ADDR_START_FW_UPD_CALL + 20, 0xE12FFF1E)  # bx lr
        m.call(ADDR_START_FW_UPD_CALL)
        self.assertEqual(switch_calls[0], 0)  # 0x2002 != 0x2001 -> switch NOT called
        upd_ret_val[0] = 0x2001
        m.call(ADDR_START_FW_UPD_CALL)
        self.assertEqual(switch_calls[0], 1)  # 0x2001 -> switch called

        rep = FirmwareUpdateReport(
            fw_name="TEST.FW", fw_size=100, md5_verified=91, progress_events=12,
            decompressed_bytes=200, sd_sectors_read=10, emmc_sectors_read=20,
            emmc_sectors_written=30, fw_update_rc=0x2001, switch_rc=0,
            boot2_before=recovery.SLOT_A_MAGIC, boot2_after=recovery.SLOT_B_MAGIC,
            slot_before=recovery.SLOT_A, slot_after=recovery.SLOT_B,
            boot1_cm0_offset_before=0x00000800, boot1_cm0_offset_after=0x00040800,
            emmc_bounds_errors=0, target_pt_valid=True, boot1_cm0_copy_present=True,
            component_origins={"bootloader": "copied", "rtos": "update"},
        )
        self.assertTrue(rep.ok)
        for origins in ({}, {"rtos": "copied"}, {"rtos": "update", "linux": "damaged"}):
            self.assertFalse(replace(rep, component_origins=origins).ok, origins)
        self.assertFalse(replace(rep, emmc_bounds_errors=1).ok)

    def test_fast_updater_interior_unmapped_holes_and_verify_slot_pt(self):
        from m11lab.machine import Machine
        from m11lab.updater import (
            ADDR_FW_LZ_DECOMP,
            ADDR_FW_MD5,
            _verify_slot_pt,
            attach_fast_updater_hooks,
        )

        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x01000000, "rtos")
        m.map_ram(0x43000000, 0x01000000, "data")
        m.map_ram(0x45000000, 0x00010000, "buf")
        # Map two disjoint 4 KiB pages with an interior unmapped hole at 0x45101000..0x45102000
        m.map_ram(0x45100000, 0x1000, "hole_left")
        m.map_ram(0x45102000, 0x1000, "hole_right")
        stats = attach_fast_updater_hooks(m, verbose_after_md5=None)

        # on_lz must reject dst spanning an interior unmapped hole (start & end mapped, middle unmapped)
        lz_big = bytes([0xFF]) + b"Z" * 0x2100
        m.write(0x45002000, lz_big)
        rc_hole_dst, res_hole_dst = m.call(ADDR_FW_LZ_DECOMP, 0x45002000, 0x45100000, len(lz_big))
        self.assertEqual((rc_hole_dst, res_hole_dst.reason), (0xFFFFFFFF, "returned"))
        self.assertEqual(m.read(0x45100000, 16), b"\x00" * 16)
        self.assertEqual(m.read(0x45102000, 16), b"\x00" * 16)

        # on_lz must also reject src spanning an interior unmapped hole
        rc_hole_src, res_hole_src = m.call(ADDR_FW_LZ_DECOMP, 0x45100000, 0x45003000, 0x2100)
        self.assertEqual((rc_hole_src, res_hole_src.reason), (0xFFFFFFFF, "returned"))

        # on_md5 must return cleanly on unmapped src, unmapped dst, and interior hole without incrementing md5_count
        for src, length, dst in (
            (0x70000000, 16, 0x45001000),
            (0x45000000, 16, 0x70000000),
            (0x45100000, 0x2100, 0x45001000),
            (0x45000000, 16, 0x45100FFF),  # 16-byte dst crosses into unmapped 0x45101000
        ):
            rc_md5, res_md5 = m.call(ADDR_FW_MD5, src, length, dst)
            self.assertEqual((rc_md5, res_md5.reason), (0xFFFFFFFF, "returned"))
        self.assertEqual(stats.md5_count, 0)

        # 0-length MD5 into valid dst succeeds cleanly
        import hashlib
        rc_z, res_z = m.call(ADDR_FW_MD5, 0, 0, 0x45001000)
        self.assertEqual((rc_z, res_z.reason), (0, "returned"))
        self.assertEqual(m.read(0x45001000, 16), hashlib.md5(b"").digest())
        self.assertEqual(stats.md5_count, 1)

        # _verify_slot_pt must reject byte_size == 0 OR sec_count == 0
        emmc = VirtualEmmc()
        pt = bytearray(0x44 * 512)
        for idx in (0, 2, 5, 6):
            struct.pack_into("<III", pt, idx * 0x870 + 0x10, 0x100 + idx, 512, 1)
        emmc.write_sectors(0, bytes(pt), VirtualEmmc.GPP1)
        self.assertTrue(_verify_slot_pt(emmc, VirtualEmmc.GPP1))

        # byte_size == 0 with non-zero sec_count -> False
        pt_zero_bytes = bytearray(pt)
        struct.pack_into("<III", pt_zero_bytes, 5 * 0x870 + 0x10, 0x105, 0, 1)
        emmc.write_sectors(0, bytes(pt_zero_bytes), VirtualEmmc.GPP1)
        self.assertFalse(_verify_slot_pt(emmc, VirtualEmmc.GPP1))

        # sec_count == 0 with non-zero byte_size -> False
        pt_zero_secs = bytearray(pt)
        struct.pack_into("<III", pt_zero_secs, 6 * 0x870 + 0x10, 0x106, 512, 0)
        emmc.write_sectors(0, bytes(pt_zero_secs), VirtualEmmc.GPP1)
        self.assertFalse(_verify_slot_pt(emmc, VirtualEmmc.GPP1))

        # start_sec < 0x88 (overlapping PT1 at 0x44..0x87) -> False
        pt_overlap = bytearray(pt)
        struct.pack_into("<III", pt_overlap, 0 * 0x870 + 0x10, 0x44, 512, 1)
        emmc.write_sectors(0, bytes(pt_overlap), VirtualEmmc.GPP1)
        self.assertFalse(_verify_slot_pt(emmc, VirtualEmmc.GPP1))

        # sec_count * 512 < byte_size -> False
        pt_short = bytearray(pt)
        struct.pack_into("<III", pt_short, 2 * 0x870 + 0x10, 0x102, 1024, 1)
        emmc.write_sectors(0, bytes(pt_short), VirtualEmmc.GPP1)
        self.assertFalse(_verify_slot_pt(emmc, VirtualEmmc.GPP1))

        # start_sec + sec_count > partition capacity -> False
        max_secs = emmc.partition_size_mb(VirtualEmmc.GPP1) << 11
        pt_oob = bytearray(pt)
        struct.pack_into("<III", pt_oob, 5 * 0x870 + 0x10, max_secs - 1, 1024, 2)
        emmc.write_sectors(0, bytes(pt_oob), VirtualEmmc.GPP1)
        self.assertFalse(_verify_slot_pt(emmc, VirtualEmmc.GPP1))


if __name__ == "__main__":
    unittest.main()
