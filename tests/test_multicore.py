# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Several cores, interrupts, hardware waits, watches and log capture.

Hand-assembled ARM only; no firmware needed.
"""
import struct
import unittest

from m11lab.guestlog import LogCapture, format_message
from m11lab.machine import Machine
from m11lab.rig import Rig
from m11lab.soc import Gic, ReloadTimers, Scs, UsioUarts

BASE = 0x41000000
NOP, LOOP, BX_LR = 0xE1A00000, 0xEAFFFFFE, 0xE12FFF1E


def code(*words):
    return struct.pack(f"<{len(words)}I", *words)


def machine(program: bytes, cores: int = 1) -> Machine:
    m = Machine(cores=cores)
    m.map_ram(BASE, 0x10000)
    m.write(BASE, program)
    return m


class CoreTests(unittest.TestCase):
    def test_cores_share_memory_and_know_who_they_are(self):
        # mrc p15,0,r0,c0,c0,5; and r0,r0,#3; add r2,r0,#1; ldr r1,=table;
        # str r2,[r1,r0,lsl #2]; b .
        m = machine(code(0xEE100FB0, 0xE2000003, 0xE2802001, 0xE59F1004, 0xE7812100, LOOP,
                         BASE + 0x8000), cores=3)
        m.answer_core_id_reads([BASE])
        result = m.run_all(BASE, max_instructions=6000, slice_size=100, waiting_rounds=3)
        self.assertEqual(result.reason, "all waiting")
        self.assertEqual([m.read_u32(BASE + 0x8000 + 4 * i) for i in range(3)], [1, 2, 3])

    def test_core_id_goes_into_any_register(self):
        # mrc p15,0,lr,c0,c0,5; and r0,lr,#3; b .
        m = machine(code(0xEE10EFB0, 0xE20E0003, LOOP), cores=2)
        m.answer_core_id_reads([BASE])
        m.run_all(BASE, max_instructions=400, slice_size=100, waiting_rounds=0)
        self.assertEqual([core.reg("r0") for core in m.cores], [0, 1])

    def test_wait_hint_ends_the_turn(self):
        m = machine(code(0xE320F002, 0xEAFFFFFD))                  # wfe; b back
        result = m.run_all(BASE, max_instructions=5000, slice_size=1000, waiting_rounds=4)
        self.assertEqual(result.reason, "all waiting")
        self.assertGreaterEqual(m.cores[0].waits, 4)


class InterruptTests(unittest.TestCase):
    def test_timer_interrupt_reaches_the_guest_handler(self):
        counter = BASE + 0x8000
        m = machine(code(
            0xEA000006, NOP, NOP, NOP, NOP, NOP,          # +0x00 b main
            0xEA000008, NOP,                              # +0x18 interrupt vector: b handler
            0xF1080080, LOOP,                             # +0x20 main: cpsie i; b .
            NOP, NOP, NOP, NOP, NOP, NOP,
            0xE59FC024, 0xE59C000C,                       # +0x40 handler: acknowledge
            0xE59F1020, 0xE3A0201A, 0xE5812000,           #   clear the timer's underflow flag
            0xE58C0010,                                   #   end of interrupt
            0xE59F1014, 0xE5912000, 0xE2822001, 0xE5812000,   # count it
            0xE25EF004,                                   #   subs pc, lr, #4
            0x1D002000, 0x1E0000D0, counter))
        m.vector_base = BASE
        gic = m.add_device(Gic(m))
        timers = m.add_device(ReloadTimers(m, gic, instructions_per_count=1))
        gic.write(0x1110, 4, 1 << 3)                               # enable interrupt 131
        gic.write(0x1880, 4, 1 << 24)                              # ... on core 0
        timers.write(0xD8, 4, 500)                                 # channel 13 period
        timers.write(0xD0, 4, 0x1B)                                # reload, interrupt, run, start
        m.run_all(BASE, max_instructions=20_000, slice_size=200, waiting_rounds=0)
        taken = m.read_u32(counter)
        self.assertGreaterEqual(taken, 5)
        self.assertEqual(gic.raised, {131: taken})
        self.assertEqual(m.cores[0].interrupts_taken, taken)
        self.assertEqual(m.cores[0].pc, BASE + 0x24)               # back in the main loop

    def test_interrupt_between_cores_carries_the_sender(self):
        m = machine(code(LOOP), cores=3)
        gic = m.add_device(Gic(m))
        m.current = m.cores[1]
        gic.write(0x1100, 4, 1 << 5)                               # core 1 enables interrupt 5
        self.assertFalse(gic.has_pending(1))
        m.current = m.cores[2]
        gic.write(0x1F00, 4, 1 << 17 | 5)                          # core 2 sends it to core 1
        self.assertTrue(gic.has_pending(1))
        self.assertFalse(gic.has_pending(0))
        m.current = m.cores[1]
        self.assertEqual(gic.read(0x200C, 4), 5 | 2 << 10)
        self.assertFalse(gic.has_pending(1))                       # active until end of interrupt
        gic.write(0x2010, 4, 5)
        self.assertEqual(gic.read(0x200C, 4), 1023)                # nothing left

    def test_idle_time_is_skipped_to_the_next_timer_event(self):
        m = machine(code(0xE320F003, 0xEAFFFFFD))                  # wfi; b back
        gic = m.add_device(Gic(m))
        timers = m.add_device(ReloadTimers(m, gic, instructions_per_count=100))
        timers.write(0xD8, 4, 999)
        timers.write(0xD0, 4, 0x13)                                # reload, run, start; no interrupt
        m.run_all(BASE, max_instructions=5000, slice_size=1000, waiting_rounds=0)
        self.assertGreater(m.skipped_time, 100_000)
        self.assertGreater(timers.underflows[13], 1)

    def test_zero_next_event_wait_still_advances_and_waiting_rounds_zero_exits(self):
        m = Machine(cpu="cortex-m0")
        m.map_ram(0x20000000, 0x1000)
        m.vector_base = 0x20000000
        # Vector 15 -> 0x20000120: bx lr
        m.write_u32(0x20000000 + 4 * 15, 0x20000121)
        m.write(0x20000120, struct.pack("<H", 0x4770))
        m.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))    # wfi; b .
        m.set_reg("sp", 0x20000800)
        scs = m.add_device(Scs(m))
        scs.write(0x14, 4, 100)
        scs.write(0x18, 4, 0)                                       # cvr == 0 -> next_event == 0.0
        scs.write(0x10, 4, 7)
        res = m.run_all(0x20000100, max_instructions=2000, slice_size=50, waiting_rounds=0)
        self.assertGreater(scs.raised.get(15, 0), 0)
        self.assertEqual(res.reason, "budget")

        # Sleeping with no events and waiting_rounds=0 must exit cleanly instead of hanging.
        m2 = Machine(cpu="cortex-m0")
        m2.map_ram(0x20000000, 0x1000)
        m2.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))
        res2 = m2.run_all(0x20000100, max_instructions=5000, slice_size=50, waiting_rounds=0)
        self.assertEqual(res2.reason, "all waiting")

        # Sleeping Cortex-M0 with armed non-interrupting timer (TICKINT=0) and waiting_rounds=0
        # must exit cleanly with "budget" instead of hanging forever.
        m3 = Machine(cpu="cortex-m0")
        m3.map_ram(0x20000000, 0x1000)
        m3.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))    # wfi; b .
        scs3 = m3.add_device(Scs(m3))
        scs3.write(0x14, 4, 50)
        scs3.write(0x10, 4, 5)                                       # ENABLE + CLKSOURCE, TICKINT=0
        res3 = m3.run_all(0x20000100, max_instructions=1000, slice_size=50, waiting_rounds=0)
        self.assertEqual(res3.reason, "budget")
        self.assertGreater(m3.skipped_time, 0)

    def test_run_all_budget_clamp_stop_vs_fault_halted_and_trials_pop(self):
        # 4-core run_all respects max_instructions strictly across cores.
        m = machine(code(0xE2800001, LOOP), cores=4)
        res = m.run_all(BASE, max_instructions=500, slice_size=10_000, waiting_rounds=0)
        self.assertEqual(res.reason, "budget")
        self.assertLessEqual(res.instructions, 500)

        # User stop() does NOT permanently halt the core and clears stop_reason on resume/ticker.
        m_stop = machine(code(0xE2800001, 0xEAFFFFFD))
        stopped_once = [False]
        def stop_at_first(mach):
            if not stopped_once[0]:
                stopped_once[0] = True
                mach.stop("pause")
        m_stop.on(BASE, stop_at_first)
        res_s1 = m_stop.run_all(BASE, max_instructions=500, slice_size=50, waiting_rounds=0)
        self.assertEqual(res_s1.reason, "stopped")
        self.assertFalse(m_stop.cores[0].halted)
        res_s2 = m_stop.run_all(None, max_instructions=200, slice_size=50, waiting_rounds=0)
        self.assertEqual(res_s2.reason, "budget")
        self.assertGreater(m_stop.cores[0].reg("r0"), 0)

        # Ticker stop() clears core.stop_reason before returning.
        m_tick = machine(code(LOOP))
        m_tick.add_ticker(lambda mach: mach.stop("tick stop"))
        res_t = m_tick.run_all(BASE, max_instructions=500, slice_size=50, waiting_rounds=0)
        self.assertEqual((res_t.reason, res_t.detail), ("stopped", "tick stop"))
        self.assertIsNone(m_tick.current.stop_reason)

        # Fault DOES set core.halted = True.
        m_fault = machine(code(0xE7F000F0))
        res_f = m_fault.run_all(BASE, max_instructions=500, slice_size=50)
        self.assertEqual(res_f.reason, "fault")
        self.assertTrue(m_fault.cores[0].halted)

        # _hardware_wait pops exhausted self._trials[key] when no single-register answer works.
        # Loop compares r1 == 0x12345678 (none of 0xFFFFFFFF, 0, or single-bit flips matches).
        m_hw = machine(code(0xE5901000, 0xE59F2008, 0xE1510002, 0x1AFFFFFB, LOOP, 0x12345678))
        m_hw.auto_answer = True
        m_hw.set_reg("r0", 0x50000000)
        res_hw = m_hw.run_all(BASE, max_instructions=200_000, slice_size=500, poll_slices=1, waiting_rounds=0)
        self.assertEqual(res_hw.reason, "waiting on hardware")
        self.assertNotIn((0x50000000, BASE >> 8), m_hw._trials)


class HardwareWaitTests(unittest.TestCase):
    # ldr r1,[r0]; tst r1,#4; beq back; mov r5,#1; b .
    PROGRAM = code(0xE5901000, 0xE3110004, 0x0AFFFFFC, 0xE3A05001, LOOP)

    def test_poll_on_unmodelled_register_is_reported(self):
        m = machine(self.PROGRAM)
        m.set_reg("r0", 0x50000000)
        result = m.run_all(BASE, max_instructions=100_000, slice_size=1000)
        self.assertEqual(result.reason, "waiting on hardware")
        self.assertIn("0x50000000", result.detail)

    def test_auto_answer_finds_a_value_and_records_it(self):
        m = machine(self.PROGRAM)
        m.auto_answer = True
        m.set_reg("r0", 0x50000000)
        m.run_all(BASE, max_instructions=100_000, slice_size=1000, waiting_rounds=5)
        self.assertEqual(m.reg("r5"), 1)
        self.assertEqual(m.assumptions, {(0x50000000, BASE >> 8): 0xFFFFFFFF})

    def test_recorded_answer_applies_only_near_its_code(self):
        m = machine(self.PROGRAM)
        m.answer(0x50000000, 4, near=BASE)
        m.set_reg("r0", 0x50000000)
        m.run_all(BASE, max_instructions=20_000, slice_size=1000, waiting_rounds=5)
        self.assertEqual(m.reg("r5"), 1)
        self.assertEqual(m.bus.access(BASE + 0x4000, 0x50000000, 4, False), 0)

    def test_auto_answer_advances_to_zero_and_single_bit_trials(self):
        # Write 1 to register, then poll until register reads 0:
        # str r2,[r0]; ldr r1,[r0]; cmp r1,#0; bne -8; mov r5,#1; b .
        prog_zero = code(0xE5802000, 0xE5901000, 0xE3510000, 0x1AFFFFFC, 0xE3A05001, LOOP)
        m = machine(prog_zero)
        m.auto_answer = True
        m.set_reg("r0", 0x50000000)
        m.set_reg("r2", 1)
        m.run_all(BASE, max_instructions=200_000, slice_size=1000, waiting_rounds=10)
        self.assertEqual(m.reg("r5"), 1)
        self.assertEqual(m.assumptions, {(0x50000000, BASE >> 8): 0})
        # Bus.recent_sites still records unmodelled reads even while an answer is active.
        m.bus.recent_sites.clear()
        self.assertEqual(m.bus.access(BASE, 0x50000000, 4, False), 0)
        self.assertEqual(m.bus.recent_sites[(0x50000000, BASE >> 8)], 1)

        # Poll until (val & 0xC) == 4 (neither 0xFFFFFFFF nor 0 works; needs bit 2 = 4):
        # ldr r1,[r0]; and r1,r1,#0xC; cmp r1,#4; bne -12; mov r5,#1; b .
        prog_bit = code(0xE5901000, 0xE201100C, 0xE3510004, 0x1AFFFFFB, 0xE3A05001, LOOP)
        m2 = machine(prog_bit)
        m2.auto_answer = True
        m2.set_reg("r0", 0x50000000)
        m2.run_all(BASE, max_instructions=200_000, slice_size=1000, waiting_rounds=10)
        self.assertEqual(m2.reg("r5"), 1)
        self.assertEqual(m2.assumptions, {(0x50000000, BASE >> 8): 4})

    def test_cross_0x100_boundary_polling_loop_is_detected_and_answered(self):
        # Place ldr at BASE+0xFC (block BASE>>8), tst/beq at BASE+0x100, BASE+0x104 (next block)
        m = machine(b"")
        m.write(BASE + 0xFC, code(0xE5901000, 0xE3110004, 0x0AFFFFFC, 0xE3A05001, LOOP))
        m.set_reg("r0", 0x50000000)
        res = m.run_all(BASE + 0xFC, max_instructions=100_000, slice_size=1000)
        self.assertEqual(res.reason, "waiting on hardware")

        m2 = machine(b"")
        m2.write(BASE + 0xFC, code(0xE5901000, 0xE3110004, 0x0AFFFFFC, 0xE3A05001, LOOP))
        m2.auto_answer = True
        m2.set_reg("r0", 0x50000000)
        m2.run_all(BASE + 0xFC, max_instructions=100_000, slice_size=1000, waiting_rounds=5)
        self.assertEqual(m2.reg("r5"), 1)
        self.assertEqual(m2.assumptions, {(0x50000000, BASE >> 8): 0xFFFFFFFF})


class RigHardeningTests(unittest.TestCase):
    def test_sleeping_machines_do_not_spin_forever_in_rig(self):
        m = Machine(cpu="cortex-m0", name="ctrl")
        m.map_ram(0x20000000, 0x1000)
        m.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))    # wfi; b .
        rig = Rig()
        rig.add(m, 0x20000100, slice_size=100, quantum=500)
        stopped, res = rig.run(max_instructions=10_000, quantum=2_000)
        self.assertIs(stopped, m)
        self.assertEqual(res.reason, "all waiting")

        # Armed timer with TICKINT=0 advances virtual time cleanly until budget.
        m2 = Machine(cpu="cortex-m0", name="ctrl")
        m2.map_ram(0x20000000, 0x1000)
        m2.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))
        scs = m2.add_device(Scs(m2))
        scs.write(0x14, 4, 50)
        scs.write(0x10, 4, 5)                                       # enable counter, no IRQ
        rig2 = Rig()
        rig2.add(m2, 0x20000100, slice_size=100, quantum=500)
        _, res2 = rig2.run(max_instructions=2_000, quantum=2_000)
        self.assertEqual(res2.reason, "budget")

    def test_rig_guards_and_single_active_tuning(self):
        with self.assertRaises(ValueError):
            Rig().run()

        m = Machine(name="one")
        m.map_ram(BASE, 0x1000)
        m.write(BASE, code(0xE2800001, LOOP))                         # add r0,#1; b .
        rig_held = Rig()
        rig_held.add(m, BASE, held=True)
        _, res_held = rig_held.run(max_instructions=1000)
        self.assertEqual(res_held.reason, "all waiting")

        with self.assertRaises(ValueError):
            rig_held.add(Machine(name="one"), BASE)

        # Single active machine still honors per-machine slice_size/quantum.
        m2 = Machine(name="solo")
        m2.map_ram(BASE, 0x1000)
        m2.write(BASE, code(0xE5901000, 0xE3110004, 0x0AFFFFFC))    # poll loop
        m2.set_reg("r0", 0x50000000)
        rig_solo = Rig()
        rig_solo.add(m2, BASE, slice_size=300, quantum=900)
        _, res_solo = rig_solo.run(max_instructions=5_000, quantum=100_000)
        self.assertEqual(res_solo.reason, "waiting on hardware")
        self.assertLessEqual(m2.cores[0].executed, 1_500)

    def test_rig_does_not_abort_when_one_machine_idles_in_wfi_or_idle_ranges(self):
        # Machine A idles in wfi; b back while Machine B increments r0.
        a = Machine(name="idle_wfi")
        a.map_ram(BASE, 0x1000)
        a.write(BASE, code(0xE320F003, 0xEAFFFFFD))                 # wfi; b back
        b = Machine(name="busy")
        b.map_ram(BASE, 0x1000)
        b.write(BASE, code(0xE2800001, 0xEAFFFFFD))                 # add r0, #1; b back
        rig = Rig()
        rig.add(a, BASE)
        rig.add(b, BASE)
        _, res = rig.run(max_instructions=60_000, quantum=2_000)
        self.assertEqual(res.reason, "budget")
        self.assertGreater(b.reg("r0"), 0)

        # Machine A sits in idle_ranges while Machine B increments r0.
        a2 = Machine(name="idle_loop")
        a2.map_ram(BASE, 0x1000)
        a2.write(BASE, code(NOP, 0xEAFFFFFD))
        a2.idle_ranges = [(BASE, BASE + 8)]
        b2 = Machine(name="busy2")
        b2.map_ram(BASE, 0x1000)
        b2.write(BASE, code(0xE2800001, 0xEAFFFFFD))
        rig2 = Rig()
        rig2.add(a2, BASE)
        rig2.add(b2, BASE)
        _, res2 = rig2.run(max_instructions=60_000, quantum=2_000)
        self.assertEqual(res2.reason, "budget")
        self.assertGreater(b2.reg("r0"), 0)

        # When ALL active machines idle in wfi with no timers/IRQs, Rig exits "all waiting".
        a3 = Machine(name="wfi_a")
        a3.map_ram(BASE, 0x1000)
        a3.write(BASE, code(0xE320F003, 0xEAFFFFFD))
        b3 = Machine(name="wfi_b")
        b3.map_ram(BASE, 0x1000)
        b3.write(BASE, code(0xE320F003, 0xEAFFFFFD))
        rig3 = Rig()
        rig3.add(a3, BASE)
        rig3.add(b3, BASE)
        _, res3 = rig3.run(max_instructions=100_000, quantum=2_000)
        self.assertEqual(res3.reason, "all waiting")

    def test_round3_rig_sleeping_first_turn_virtual_budget_and_validation(self):
        # H3: Cortex-M executes instructions and lands on WFI on turn 1 (delta_exec > 0,
        # delta_skipped == 0) with an armed SysTick -> must NOT return "all waiting" prematurely!
        m = Machine(cpu="cortex-m0", name="cm0")
        m.map_ram(0x20000000, 0x10000)
        m.vector_base = 0x20000000
        m.write_u32(0x20000000 + 4 * 15, 0x20000201)
        m.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))      # wfi; b .
        m.write(0x20000200, struct.pack("<H", 0x4770))               # bx lr
        m.set_reg("sp", 0x20008000)
        scs = m.add_device(Scs(m))
        scs.write(0x14, 4, 500)                                      # fires after 501 ticks
        scs.write(0x10, 4, 7)                                        # ENABLE | TICKINT
        rig = Rig()
        # quantum=64 matches first WFI slice (ran=64), so turn 1 has delta_exec=64, delta_skipped=0
        rig.add(m, 0x20000100, slice_size=64, quantum=64)
        _, res = rig.run(max_instructions=500, quantum=64)
        self.assertEqual(res.reason, "budget")
        self.assertGreaterEqual(scs.raised.get(15, 0), 1)

        # M6: Rig.run respects run_all's "virtual time budget exhausted" without 10000x10000 amplification
        m2 = Machine(cpu="cortex-m0", name="tiny")
        m2.map_ram(0x20000000, 0x1000)
        m2.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))
        scs2 = m2.add_device(Scs(m2))
        scs2.write(0x14, 4, 1)                                       # period=2, no IRQ (TICKINT=0)
        scs2.write(0x10, 4, 5)
        rig2 = Rig()
        rig2.add(m2, 0x20000100, slice_size=64, quantum=500_000)
        _, res2 = rig2.run(max_instructions=50_000_000, quantum=500_000)
        self.assertEqual(res2.reason, "budget")
        self.assertEqual(res2.detail, "virtual time budget exhausted")
        self.assertLess(m2.skipped_time, 100_000)

        # H4: slice_size / quantum <= 0 or bool rejected in Rig.add and Rig.run
        for bad in (0, -5, True, False):
            r_val = Rig()
            with self.assertRaises(ValueError):
                r_val.add(Machine(name="bad_s"), BASE, slice_size=bad)
            with self.assertRaises(ValueError):
                r_val.add(Machine(name="bad_q"), BASE, quantum=bad)
            r_val.add(Machine(name="ok"), BASE)
            with self.assertRaises(ValueError):
                r_val.run(max_instructions=100, quantum=bad)


class ObservationTests(unittest.TestCase):
    def test_watch_sees_writes_to_memory(self):
        m = machine(code(0xE5801000, BX_LR))                       # str r1,[r0]
        seen = []
        m.watch(BASE + 0x100, 8, lambda m, address, size, value, is_write: seen.append((address, value)))
        m.call(BASE, BASE + 0x104, 0xCAFE)
        m.call(BASE, BASE + 0x200, 1)                              # outside the watch
        self.assertEqual(seen, [(BASE + 0x104, 0xCAFE)])

    def test_trace_remembers_recent_blocks(self):
        m = machine(code(0xEA000000, NOP, BX_LR))                  # b +8; nop; bx lr
        m.trace(8)
        m.call(BASE)
        self.assertEqual(list(m.cores[0].history)[:2], [BASE, BASE + 8])

    def test_log_capture_formats_like_printf(self):
        m = machine(code(BX_LR))
        m.write(BASE + 0x100, b"n=%d s=%-4s| x=%04x %u%%\0")
        m.write(BASE + 0x200, b"abc\0")
        log = LogCapture(m, BASE)
        m.call(BASE, 2, BASE + 0x100, 0xFFFFFFFE, BASE + 0x200, 0xBEE, 7)
        self.assertEqual([(level, text) for _, _, level, text in log.lines],
                         [(2, "n=-2 s=abc | x=0bee 7%")])

    def test_serial_port_collects_text(self):
        m = machine(code(0xE5C01004, BX_LR))                       # strb r1,[r0,#4]
        uarts = m.add_device(UsioUarts())
        for char in b"ok":
            m.call(BASE, 0x1E700010, char)
        self.assertEqual(uarts.text, "[port 1] ok")
        self.assertEqual(uarts.read(0x13, 1), 0x03)                # transmitter ready

    def test_log_capture_edge_cases_and_printf_specifiers(self):
        m = machine(code(BX_LR))
        m.write(BASE + 0x100, b"hi\0")
        # Negative zero-padding, hh/h masking & sign-ext, * width/precision (incl negative & huge)
        fmt = "%04d %hhd %hhu %hd %hu %*d %.*s %*s\0"
        args = [
            0xFFFFFFFE,        # -2 -> -002
            0x000001FE,        # hh signed -> -2
            0xFFFFFFFE,        # hhu -> 254
            0xFFFF8000,        # hd -> -32768
            0x12348000,        # hu -> 32768
            0xFFFFFFFC, 7,     # * width = -4 -> "7   "
            0xFFFFFFFF, BASE + 0x100,  # * prec = -1 -> "hi"
            0x7FFFFFFF, BASE + 0x100,  # huge width clamped without MemoryError
        ]
        it = iter(args)
        out = format_message(m, fmt[:-1], lambda: next(it))
        self.assertTrue(out.startswith("-002 -2 254 -32768 32768 7    hi "))
        self.assertTrue(out.endswith(" " * 4094 + "hi"))

        # AAPCS 8-byte alignment for %lld and %f/%g/%e
        dbl_lo, dbl_hi = struct.unpack("<2I", struct.pack("<d", -1.5))
        fmt2 = "%d %lld %d %06.2f %.2g %.1e"
        args2 = [
            1, 0xDEAD, 0xFFFFFFFE, 0xFFFFFFFF,    # r2=1, r3=pad, [sp+0..4]=-2
            2, 0xBEEF, dbl_lo, dbl_hi,            # [sp+8]=2, [sp+12]=pad, [sp+16..20]=-1.5
            dbl_lo, dbl_hi,
            *struct.unpack("<2I", struct.pack("<d", 125.0)),
        ]
        it2 = iter(args2)
        out2 = format_message(m, fmt2, lambda: next(it2))
        self.assertEqual(out2, "1 -2 2 -01.50 -1.5 1.2e+02")

        # _on_call except fallback never calls read_cstring outside try/except
        log = LogCapture(m, BASE)
        broken_calls = []
        orig_read_cstring = m.read_cstring
        def failing_read(addr, limit=512):
            broken_calls.append(addr)
            raise RuntimeError("boom")
        m.read_cstring = failing_read
        m.call(BASE, 1, BASE + 0x100)
        m.read_cstring = orig_read_cstring
        self.assertEqual(len(broken_calls), 1)
        self.assertIn("could not format: boom", log.lines[0][3])

        # Bare-dot precision, '#' alt float forms, and %o / %b specifiers
        dbl_zero = struct.unpack("<2I", struct.pack("<d", 0.0))
        dbl_twelve = struct.unpack("<2I", struct.pack("<d", 12.0))
        fmt3 = "%4.f %#4.f %#.0e %#.2g %#.0F %#G %.d %o %#o %#.0o %05o %b %#b %#08b %.0b"
        args3 = [
            *dbl_zero,
            *dbl_zero,
            *dbl_twelve,
            *dbl_twelve,
            *dbl_zero,
            *dbl_twelve,
            0,
            8, 8, 0, 8,
            5, 5, 5, 0,
        ]
        it3 = iter(args3)
        out3 = format_message(m, fmt3, lambda: next(it3))
        self.assertEqual(out3, "   0   0. 1.e+01 12. 0. 12.0000  10 010 0 00010 101 0b101 0b000101 ")


if __name__ == "__main__":
    unittest.main()
