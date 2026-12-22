# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Microcontroller cores, the mailbox between processors, and running two
machines together.

Hand-assembled code only; no firmware needed.
"""
import struct
import unittest

from unicorn import arm_const as A

from m11lab.machine import Machine
from m11lab.rig import Rig
from m11lab.soc import Alias, Ipcu, PmcAdc, ResetRelease, Scs, SniSpi, UsioUarts

RAM = 0x20000000
COUNTER = RAM + 0x8000
# A handler that adds one to COUNTER:
#   ldr r1,[pc,#8]; ldr r2,[r1]; adds r2,#1; str r2,[r1]; bx lr; nop; .word COUNTER
HANDLER = struct.pack("<6HI", 0x4902, 0x680A, 0x3201, 0x600A, 0x4770, 0x46C0, COUNTER)


def micro(main: bytes, vectors: dict[int, int]) -> Machine:
    """A Cortex-M0 machine: vector table at RAM, ``main`` at +0x100, HANDLER at +0x120."""
    m = Machine(cpu="cortex-m0", name="micro")
    m.map_ram(RAM, 0x10000)
    m.vector_base = RAM
    for number, address in vectors.items():
        m.write_u32(RAM + 4 * number, address | 1)
    m.write(RAM + 0x100, main)
    m.write(RAM + 0x120, HANDLER)
    m.set_reg("sp", RAM + 0x4000)
    return m


class MicroCoreTests(unittest.TestCase):
    def test_supervisor_call_runs_the_handler_and_returns(self):
        # movs r0,#1; svc #0; adds r0,#4; b .
        m = micro(struct.pack("<4H", 0x2001, 0xDF00, 0x3004, 0xE7FE), {11: RAM + 0x120})
        result = m.run_all(RAM + 0x100, max_instructions=5000, slice_size=100, waiting_rounds=3)
        self.assertEqual(result.reason, "all waiting")
        self.assertEqual(m.read_u32(COUNTER), 1)
        self.assertEqual(m.reg("r0"), 5)                 # r0 came back from the saved frame
        self.assertEqual(m.pc & ~1, RAM + 0x106)
        self.assertEqual(m.reg("sp"), RAM + 0x4000)
        self.assertEqual(m.cores[0].handler_depth, 0)

    def test_tick_timer_interrupts_the_main_loop(self):
        m = micro(struct.pack("<H", 0xE7FE), {15: RAM + 0x120})      # b .
        scs = m.add_device(Scs(m))
        scs.write(0x14, 4, 99)                           # period: 100 counts
        scs.write(0x18, 4, 0)
        scs.write(0x10, 4, 7)                            # run, interrupt, processor clock
        m.run_all(RAM + 0x100, max_instructions=3000, slice_size=50, waiting_rounds=0)
        taken = m.read_u32(COUNTER)
        self.assertGreaterEqual(taken, 10)
        self.assertEqual(scs.raised, {15: taken})
        self.assertEqual(m.pc & ~1, RAM + 0x100)

    def test_interrupt_line_is_taken_only_when_enabled(self):
        m = micro(struct.pack("<H", 0xE7FE), {16 + 5: RAM + 0x120})
        scs = m.add_device(Scs(m))
        scs.pulse(5)
        m.run_all(RAM + 0x100, max_instructions=400, slice_size=50, waiting_rounds=0)
        self.assertEqual(m.read_u32(COUNTER), 0)
        scs.write(0x100, 4, 1 << 5)                      # enable interrupt 5
        m.run_all(None, max_instructions=400, slice_size=50, waiting_rounds=0)
        self.assertEqual(m.read_u32(COUNTER), 1)
        self.assertEqual(scs.raised, {21: 1})

    def test_scs_cvr_write_reload_sync_multi_wrap_and_subword_priorities(self):
        m = micro(struct.pack("<H", 0xE7FE), {})
        scs = m.add_device(Scs(m, instructions_per_count=1.0))

        # Write RVR & CVR while ENABLE=1 -> ARMv6-M clears CVR=0 and COUNTFLAG=0, reloads on next tick
        scs.write(0x14, 4, 99)                           # period = 100
        scs.write(0x18, 4, 0x12345)                      # any write clears CVR=0, COUNTFLAG=0
        scs.write(0x10, 4, 7)                            # ENABLE + TICKINT + CLKSOURCE
        self.assertEqual(scs.read(0x18, 4), 0)
        self.assertEqual(scs.next_event(), 100.0)        # 1 tick reload + 99 counts (non-zero when cvr==0)

        # Next tick (1 cycle) reloads CVR = 99 without setting COUNTFLAG
        m.time = 1
        self.assertEqual(scs.read(0x18, 4), 99)
        self.assertEqual(scs.read(0x10, 4) & (1 << 16), 0)

        # Live intra-slice CVR read after 49 more cycles
        m.time = 50
        self.assertEqual(scs.read(0x18, 4), 50)
        self.assertEqual(scs.ticks, 0)

        # Mid-slice CVR write clears CVR=0 & COUNTFLAG=0 again without losing alignment
        scs.write(0x18, 4, 777)
        self.assertEqual(scs.read(0x18, 4), 0)

        # Multi-period wrap accumulation: 250 cycles later -> 1 tick reload + 249 counts -> 2 wraps, cvr=50
        m.time = 300
        scs.tick(m)
        self.assertEqual(scs.ticks, 2)
        self.assertEqual(scs.read(0x18, 4), 50)
        self.assertTrue(scs.read(0x10, 4) & (1 << 16))   # COUNTFLAG set
        self.assertEqual(scs.read(0x10, 4) & (1 << 16), 0)  # cleared on read

        # When RVR == 0 and CVR == 0, next_event() returns None (disabled)
        scs.write(0x14, 4, 0)
        scs.write(0x18, 4, 0)
        self.assertIsNone(scs.next_event())

        # Byte & halfword priority writes merge into aligned NVIC_IPR / SHPR3 words
        scs.write(0x401, 1, 0xC0)                        # IRQ 1 prio = 3
        scs.write(0x402, 1, 0x40)                        # IRQ 2 prio = 1
        scs.write(0xD22, 2, 0x80C0)                      # PendSV prio = 3, SysTick prio = 2
        self.assertEqual(scs.read(0x400, 4), 0x0040C000)
        self.assertEqual(scs.read(0x401, 1), 0xC0)
        self.assertEqual(scs.read(0xD20, 4), 0x80C00000)
        self.assertEqual(scs.read(0xD22, 2), 0x80C0)
        scs.write(0x100, 4, (1 << 1) | (1 << 2))
        scs.pulse(1)
        scs.pulse(2)
        self.assertEqual(scs.next_exception(), 16 + 2)   # IRQ 2 (prio 1) beats IRQ 1 (prio 3)

    def test_scs_exact_boundary_multi_wrap_fp_cap_and_priority_bank_bounds(self):
        # M2: exact-boundary multi-wrap and FP rounding overflow cap
        m = micro(struct.pack("<H", 0xE7FE), {})
        scs = m.add_device(Scs(m, instructions_per_count=1.0))
        scs.write(0x14, 4, 9)                            # period = 10
        scs.write(0x18, 4, 0)
        scs.write(0x10, 4, 7)                            # ENABLE | TICKINT | CLKSOURCE
        m.time = 1
        scs.tick(m)                                      # reloads CVR = 9.0
        self.assertEqual(scs.read(0x18, 4), 9)
        self.assertEqual(scs.ticks, 0)
        # Advance exactly 19 counts (9 -> -10 -> overflow = 10.0, rem == 0): 1 wrap, cvr = 0.0
        m.time = 20
        scs.tick(m)
        self.assertEqual(scs.ticks, 1)
        self.assertEqual(scs.read(0x18, 4), 0)
        self.assertEqual(scs.cvr, 0.0)
        # 1 more cycle wraps again to cvr = 9.0
        m.time = 21
        scs.tick(m)
        self.assertEqual(scs.ticks, 2)
        self.assertEqual(scs.read(0x18, 4), 9)

        # Tiny FP overflow where period - rem == float(period) must still read <= rvr
        m2 = micro(struct.pack("<H", 0xE7FE), {})
        scs2 = m2.add_device(Scs(m2, instructions_per_count=1e17))
        scs2.write(0x14, 4, 9)
        scs2.write(0x18, 4, 0)
        scs2.write(0x10, 4, 5)
        scs2._reload_wait = 0.0
        scs2.cvr = 0.0
        m2.time = 1
        scs2.tick(m2)
        self.assertLess(scs2.cvr, 10.0)
        self.assertLessEqual(scs2.read(0x18, 4), 9)

        # L5: priority banks enforce 0x420 / 0xD24 end limits on straddling subword accesses
        scs.registers[0x420] = 0xCAFEBABE
        scs.registers[0xD24] = 0xDEADBEEF
        scs.write(0x41E, 4, 0x11223344)
        scs.write(0xD22, 4, 0x55667788)
        self.assertEqual(scs.registers[0x420], 0xCAFEBABE)
        self.assertEqual(scs.registers[0xD24], 0xDEADBEEF)
        self.assertEqual(scs.read(0x41E, 4), 0x00003344)
        self.assertEqual(scs.read(0xD22, 4), 0x00007788)

    def test_round3_scs_next_event_side_effect_free_rvr_zero_and_lower_edge(self):
        # H: Scs.next_event() is strictly side-effect-free even when machine.time > _last
        m = Machine(cpu="cortex-m0")
        scs = m.add_device(Scs(m, instructions_per_count=2.0))
        scs.write(0x14, 4, 5)
        scs.write(0x18, 4, 0)
        scs.write(0x10, 4, 7)                                        # ENABLE | TICKINT
        self.assertEqual(scs.next_event(), 12.0)                     # (1 + 5) * 2
        m.time = 20                                                  # well past expiry (12)
        self.assertEqual(scs.next_event(), 0.0)                      # already expired -> 0.0
        # Zero state mutation!
        self.assertEqual(scs._last, 0)
        self.assertEqual(scs.ticks, 0)
        self.assertFalse(scs.pendst)
        self.assertEqual(scs.csr & (1 << 16), 0)

        # M: rvr == 0 mid-countdown stepping onto cvr == 0.0 must NOT drop final SysTick tick
        m2 = Machine(cpu="cortex-m0")
        scs2 = m2.add_device(Scs(m2, instructions_per_count=1.0))
        scs2.write(0x14, 4, 10)
        scs2.write(0x18, 4, 0)
        scs2.write(0x10, 4, 7)
        m2.time = 6                                                  # 1 reload + 5 counts -> cvr=5.0
        scs2.tick(m2)
        self.assertEqual(scs2.cvr, 5.0)
        scs2.write(0x14, 4, 0)                                       # set RVR=0 mid-countdown
        m2.time = 11                                                 # step right onto cvr == 0.0
        scs2.tick(m2)
        self.assertEqual(scs2.cvr, 0.0)
        self.assertEqual(scs2.ticks, 0)
        self.assertEqual(scs2.next_event(), 1.0)                     # armed for final tick!
        m2.time = 12                                                 # final wrap fires once
        scs2.tick(m2)
        self.assertEqual(scs2.ticks, 1)
        self.assertTrue(scs2.pendst)
        self.assertIsNone(scs2.next_event())                         # now halted
        scs2.pendst = False
        m2.time = 50
        scs2.tick(m2)
        self.assertEqual(scs2.ticks, 1)                              # never double-ticks
        # Writing RVR > 0 re-arms cleanly
        scs2.write(0x14, 4, 4)
        self.assertEqual(scs2.next_event(), 5.0)

        # L: Scs priority banks handle lower-edge overlap (0x3FE -> 0x400, 0xD1A -> 0xD1C)
        scs2.write(0x3FE, 4, 0xAABBCCDD)
        self.assertEqual(scs2.registers.get(0x400, 0), 0x0000AABB)
        self.assertNotIn(0x3FE, scs2.registers)
        self.assertEqual(scs2.read(0x3FE, 4), 0xAABB0000)
        scs2.write(0xD1A, 4, 0x11223344)
        self.assertEqual(scs2.registers.get(0xD1C, 0), 0x00001122)
        self.assertNotIn(0xD1A, scs2.registers)
        self.assertEqual(scs2.read(0xD1A, 4), 0x11220000)


class SharedMemoryTests(unittest.TestCase):
    def test_two_machines_see_the_same_memory_at_different_addresses(self):
        a = Machine(name="a")
        a.map_ram(0x41000000, 0x10000)
        a.map_ram(0x10000000, 0x1000, "shared")
        b = Machine(cpu="cortex-m0", name="b")
        b.map_shared(0x60000000, 0x1000, a, 0x10000000, "shared")
        b.write_u32(0x60000010, 0x12345678)
        self.assertEqual(a.read_u32(0x10000010), 0x12345678)
        # ldr r1,=0x10000020; mov r2,#0x5a; str r2,[r1]; b .
        a.write(0x41000000, struct.pack("<5I", 0xE59F1008, 0xE3A0205A, 0xE5812000, 0xEAFFFFFE, 0x10000020))
        a.run_all(0x41000000, max_instructions=200, slice_size=50, waiting_rounds=2)
        self.assertEqual(b.read_u32(0x60000020), 0x5A)


class MailboxTests(unittest.TestCase):
    def setUp(self):
        self.box = Ipcu(0x1000)
        self.lines = {}
        for interface in (12, 13, 14, 15):
            self.box.connect(interface, lambda high, i=interface: self.lines.__setitem__(i, high))

    def send(self, mailbox, source, dest, mode, first_word):
        block = 0x100 + 0x80 * mailbox
        self.box.write(block, 4, 1 << source)
        self.box.write(block + 0x10, 4, 1 << dest)
        self.box.write(block + 0x04, 4, mode)
        self.box.write(block + 0x40, 4, first_word)
        self.box.write(block + 0x08, 4, 1)
        return block

    def test_request_then_automatic_acknowledge(self):
        block = self.send(7, source=14, dest=12, mode=4, first_word=0x1234)
        self.assertEqual(block, 0x480)
        self.assertEqual(self.box.read(0x80 + 4 * 12, 4), 0x480 | 1 << 12)
        self.assertTrue(self.lines[12])
        self.assertFalse(self.lines[14])
        self.assertEqual(self.box.read(block + 0x40, 4), 0x1234)
        self.box.write(block + 0x14, 4, 1 << 12)          # receiver: done with it
        self.assertFalse(self.lines[12])
        self.assertTrue(self.lines[14])                   # sender is told
        self.assertEqual(self.box.read(0x80 + 4 * 14, 4), 0x480)
        self.assertEqual(self.box.read(block + 0x38, 4), 1 << 12)
        self.box.write(block + 0x34, 4, 1 << 12)
        self.box.write(block, 4, 0)                       # sender frees the mailbox
        self.assertFalse(self.lines[14])
        self.assertEqual(self.box.read(block, 4), 0)
        self.assertEqual(self.box.sent, [(7, 1 << 14, 1 << 12, (0x1234, 0, 0, 0, 0, 0, 0, 0, 0))])

    def test_manual_mode_needs_the_receiver_to_acknowledge(self):
        block = self.send(6, source=13, dest=15, mode=1, first_word=7)
        self.box.write(block + 0x14, 4, 1 << 15)
        self.assertFalse(self.lines[13])
        self.box.write(block + 0x30, 4, 1 << 15)
        self.assertTrue(self.lines[13])

    def test_a_claimed_mailbox_cannot_be_taken(self):
        self.box.write(0x400, 4, 0x2000)
        self.box.write(0x400, 4, 0x4000)
        self.assertEqual(self.box.read(0x400, 4), 0x2000)

    def test_alias_is_the_same_device_elsewhere(self):
        alias = Alias(self.box, 0x4C252000)
        alias.write(0x400, 4, 0x2000)
        self.assertEqual(self.box.read(0x400, 4), 0x2000)
        self.assertEqual((alias.base, alias.size), (0x4C252000, self.box.size))

    def test_ipcu_mask_polarity_send_clear_and_on_send_ordering(self):
        observed_during_send = []
        self.box.on_send = lambda m, src, dst, data: observed_during_send.append(
            (self.lines[12], self.box.attention(12))
        )
        # Mask interface 12 (bit 1 = masked); interface 13 stays unmasked
        block = 0x100 + 0x80 * 2
        self.box.write(block, 4, 1 << 14)                # source = 14
        self.box.write(block + 0x10, 4, (1 << 12) | (1 << 13))
        self.box.write(block + 0x20, 4, 1 << 12)         # MASK SET: suppress interface 12
        self.box.write(block + 0x04, 4, 4)               # auto-ack mode
        self.box.write(block + 0x08, 4, 1)               # SEND
        self.assertEqual(observed_during_send, [(False, 0)])
        self.assertFalse(self.lines[12])                 # masked
        self.assertTrue(self.lines[13])                  # unmasked destination notified
        self.assertEqual(self.box.attention(12), 0)
        self.assertEqual(self.box.attention(13), block | self.box.REQUEST)

        # Unmask interface 12 via MASK CLR (+0x24) -> immediately asserted
        self.box.write(block + 0x24, 4, 1 << 12)
        self.assertTrue(self.lines[12])
        self.assertEqual(self.box.attention(12), block | self.box.REQUEST)

        # Partial destination clear keeps send[m] bit 0 active; clearing last bit clears send[m] & 1 and auto-acks
        self.box.write(block + 0x14, 4, 1 << 12)
        self.assertEqual(self.box.read(block + 0x08, 4) & 1, 1)
        self.box.write(block + 0x14, 4, 1 << 13)
        self.assertEqual(self.box.read(block + 0x08, 4) & 1, 0)
        self.assertTrue(self.lines[14])
        self.assertEqual(self.box.read(block + 0x38, 4), (1 << 12) | (1 << 13))

        # Verify on_send sees asserted destination line before callback runs
        observed_during_send.clear()
        self.send(3, source=14, dest=12, mode=4, first_word=0xCAFE)
        self.assertEqual(observed_during_send, [(True, (0x100 + 0x80 * 3) | self.box.REQUEST)])


class RigTests(unittest.TestCase):
    def test_held_machine_starts_when_the_other_releases_it(self):
        first = Machine(name="first")
        first.map_ram(0x41000000, 0x1000)
        # ldr r1,=0x50000000; mov r2,#0x3f; str r2,[r1]; mov r2,#0xf00; str r2,[r1]; b .
        first.write(0x41000000, struct.pack("<8I", 0xE59F1014, 0xE3A0203F, 0xE5812000, 0xE3A02C0F,
                                            0xE5812000, 0xEAFFFFFE, 0, 0x50000000))
        second = Machine(name="second")
        second.map_ram(0x41000000, 0x1000)
        second.write(0x41000000, struct.pack("<3I", 0xE2800001, 0xE2800001, 0xEAFFFFFE))   # add r0,#1 twice; b .
        rig = Rig()
        rig.add(first, 0x41000000)
        rig.add(second, 0x41000000, held=True)
        values = []
        release = first.add_device(ResetRelease(
            0x50000000, lambda value: (values.append(value), rig.release("second")), mask=0xF00))
        rig.run(max_instructions=6000, quantum=500)
        self.assertEqual(values, [0xF00])                 # the earlier 0x3f write did not count
        self.assertEqual(release.value, 0xF00)
        self.assertEqual(rig.held, set())
        self.assertEqual(second.reg("r0"), 2)
        self.assertLessEqual(abs(first.time - second.time), 1000)

    def test_run_stops_at_a_time_limit(self):
        m = Machine()
        m.map_ram(0x41000000, 0x1000)
        m.write(0x41000000, struct.pack("<I", 0xEAFFFFFE))
        result = m.run_all(0x41000000, max_instructions=100_000, slice_size=100, until_time=1000)
        self.assertEqual(result.reason, "time")
        self.assertGreaterEqual(m.time, 1000)
        self.assertLess(m.time, 1200)


class SerialTests(unittest.TestCase):
    def test_port_asks_for_data_and_reports_clean_lines(self):
        uart = UsioUarts(base=0x4DE00000, channels=1)
        self.assertTrue(uart.read(0xD, 1) & 4)
        got = []
        uart.on_line = got.append
        for byte in b"\x1b[32mI: ready\x1b[39m\r\nnext\r\n":
            uart.write(4, 1, byte)
        self.assertEqual(got, ["I: ready", "next"])
        self.assertEqual(uart.lines(), ["I: ready", "next"])


class PeripheralAndWorkaroundTests(unittest.TestCase):
    def test_pmc_adc_converts_and_raises_and_clears_interrupt(self):
        adc = PmcAdc(0x1DFF5000, channels=(100, 200, 300, 400, 500, 600, 700, 800))
        levels = []
        adc.connect(levels.append)
        adc.write(0x00, 4, 0x300)                        # enable interrupt + start conversion
        self.assertEqual(adc.conversions, 1)
        self.assertTrue(adc.read(0x0C, 4) & 0x02)
        self.assertEqual(levels, [True])
        self.assertEqual(adc.read(0x10 + 4 * 7, 4), 800)
        adc.write(0x0C, 4, adc.read(0x0C, 4) & 0xFFF1)   # clear conversion-complete status
        self.assertEqual(levels, [True, False])

    def test_sni_spi_tx_rx_status_and_handler(self):
        spi = SniSpi(0x1E800000)
        spi.handler = lambda ch, val: (ch << 8) | (val ^ 0xFF)
        self.assertEqual(spi.read(0x114, 4), 0x24)       # TX empty, RX empty
        spi.write(0x100, 4, 0x5A)                        # channel 1 TX
        self.assertEqual(spi.transfers[1], 1)
        self.assertEqual(spi.read(0x114, 4), 0x04)       # TX empty, RX non-empty
        self.assertEqual(spi.read(0x100, 4), 0)          # reading TXDATA does NOT pop RX FIFO
        self.assertEqual(spi.read(0x114, 4), 0x04)
        self.assertEqual(spi.read(0x104, 4), 0x1A5)      # RXDATA (+0x04) pops reply
        self.assertEqual(spi.read(0x114, 4), 0x24)       # RX empty again

    def test_usio_uarts_size_masking_halfword_dr_and_channel_boundary(self):
        uart = UsioUarts(base=0x4DE00000, channels=2)
        uart.feed(b"AB", channel=0)
        # 16-bit DR (+0x04) read pops 1 byte (low byte), zero-extends upper byte
        self.assertEqual(uart.read(0x04, 2), ord("A"))
        self.assertEqual(uart.read(0x04, 2), ord("B"))
        # 16-bit DR (+0x04) write emits only low byte, ignores upper byte (+0x05)
        uart.write(0x04, 2, 0xFF00 | ord("X"))
        uart.write(0x04, 1, ord("\n"))
        self.assertEqual(uart.lines(0), ["X"])
        # Multi-byte write/read at 0x0E stops at channel boundary (does not touch ch1 0x10..0x11)
        uart.write(0x11, 1, 0xAA)
        uart.write(0x0E, 4, 0x11223344)
        self.assertEqual(uart.read(0x11, 1), 0xAA)
        self.assertEqual(uart.read(0x0E, 4), 0x00003344)

    def test_emulate_neon_vshl64_shifts_unsigned_and_signed(self):
        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x1000)
        # Enable VFP/NEON
        m.uc.reg_write(A.UC_ARM_REG_C1_C0_2, 0x00F00000)
        m.uc.reg_write(A.UC_ARM_REG_FPEXC, 0x40000000)
        # vshl.u64 d16, d16, d17 (0xf37104a0); vshl.s64 d18, d18, d19 (0xf27324a2); b .
        m.write(0x41000000, struct.pack("<3I", 0xF37104A0, 0xF27324A2, 0xEAFFFFFE))
        m.emulate_neon_vshl64([0x41000000, 0x41000004])
        m.uc.reg_write(A.UC_ARM_REG_D16, 1)
        m.uc.reg_write(A.UC_ARM_REG_D17, 40)             # left shift by 40
        m.uc.reg_write(A.UC_ARM_REG_D18, 0x8000000000000000)
        m.uc.reg_write(A.UC_ARM_REG_D19, 0xFC)           # -4 -> arithmetic right shift by 4
        m.run_all(0x41000000, max_instructions=200, slice_size=50, waiting_rounds=2)
        self.assertEqual(m.uc.reg_read(A.UC_ARM_REG_D16), 1 << 40)
        self.assertEqual(m.uc.reg_read(A.UC_ARM_REG_D18), 0xF800000000000000)

    def test_micro_wfi_sleeps_until_interrupt_and_caps_skip_to_until_time(self):
        # wfi; b .
        m = micro(struct.pack("<2H", 0xBF30, 0xE7FD), {15: RAM + 0x120})
        scs = m.add_device(Scs(m))
        scs.write(0x14, 4, 10_000)                       # tick every 10,001 cycles
        scs.write(0x18, 4, 0)
        scs.write(0x10, 4, 7)
        res = m.run_all(RAM + 0x100, max_instructions=5000, slice_size=100, until_time=2_000)
        self.assertEqual(res.reason, "time")
        self.assertLess(m.time, 2_200)                   # idle skip did not overshoot until_time
        self.assertTrue(m.cores[0].sleeping)
        before = m.cores[0].executed
        res = m.run_all(None, max_instructions=5000, slice_size=100, until_time=4_000)
        self.assertEqual(res.reason, "time")
        self.assertEqual(m.cores[0].executed, before)    # stayed asleep without burning instructions
        res = m.run_all(None, max_instructions=5000, slice_size=100, until_time=12_000)
        self.assertGreaterEqual(m.read_u32(COUNTER), 1)  # woke on SysTick and ran handler

    def test_rig_set_urgent_prioritizes_receiving_machine(self):
        a = Machine(name="a")
        a.map_ram(0x41000000, 0x1000)
        a.write(0x41000000, struct.pack("<I", 0xEAFFFFFE))
        b = Machine(name="b")
        b.map_ram(0x41000000, 0x1000)
        b.write(0x41000000, struct.pack("<2I", 0xE2800001, 0xEAFFFFFD))   # add r0,#1; b back
        rig = Rig()
        rig.add(a, 0x41000000)
        rig.add(b, 0x41000000)
        b.time = 50_000                                  # b is far ahead of a
        rig.set_urgent("b", "irq", True)
        rig.run(max_instructions=2_000, quantum=2_000)
        self.assertGreater(b.reg("r0"), 0)               # b ran immediately despite being ahead


if __name__ == "__main__":
    unittest.main()
