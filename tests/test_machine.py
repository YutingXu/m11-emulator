# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""The machine, exercised with a few hand-assembled ARM instructions."""
import os
import struct
import unittest
from unittest import mock

from unicorn import arm_const as A

from m11lab.devices import Device, Stub, Uart
from m11lab.machine import MICRO_RETURN_ADDRESS, Machine
from m11lab.soc import Scs

BASE = 0x41000000


def code(*words):
    return struct.pack(f"<{len(words)}I", *words)


BX_LR = 0xE12FFF1E


class MachineTests(unittest.TestCase):
    def machine(self, program: bytes) -> Machine:
        m = Machine()
        m.map_ram(BASE, 0x10000)
        m.write(BASE, program)
        return m

    def test_call_passes_arguments_and_returns_r0(self):
        m = self.machine(code(0xE0800001, BX_LR))                   # add r0, r0, r1
        value, result = m.call(BASE, 40, 2)
        self.assertEqual((value, result.reason), (42, "returned"))

    def test_fifth_argument_goes_on_the_stack(self):
        m = self.machine(code(0xE59D0000, BX_LR))                   # ldr r0, [sp]
        value, _ = m.call(BASE, 1, 2, 3, 4, 0xCAFE)
        self.assertEqual(value, 0xCAFE)

    def test_hooks_and_budgets_are_exact_with_and_without_the_native_hook(self):
        # loop: add r0, r0, #1; add r1, r1, #1; b loop
        program = code(0xE2800001, 0xE2811001, 0xEAFFFFFC)
        for disabled in ("", "1"):
            with self.subTest(disabled=disabled), mock.patch.dict(os.environ, M11LAB_DISABLE_SIMD=disabled):
                m = self.machine(program)
                seen = []
                m.on(BASE + 4, lambda m: seen.append(m.reg("r0")))
                # This address shares its slot in the native filter with the one above.
                m.on(BASE + 4 + 0x20000, lambda m: seen.append("wrong address"))
                result = m.run(BASE, max_instructions=100, slice_size=7, hot_loop_slices=0)
                self.assertEqual((result.reason, m.reg("r0"), m.reg("r1")), ("budget", 34, 33))
                self.assertEqual(seen, list(range(1, 34)))

                def broken(_m):
                    raise KeyError("from a handler")

                m.on(BASE + 8, broken)
                with self.assertRaises(KeyError):
                    m.run(BASE, max_instructions=100)

    def test_unmodelled_hardware_is_recorded_not_fatal(self):
        # ldr r1,[r0]; add r1,r1,#1; str r1,[r0]; ldr r0,[r0]; bx lr
        m = self.machine(code(0xE5901000, 0xE2811001, 0xE5801000, 0xE5900000, BX_LR))
        m.bus.label(0x1E700000, 0x100, "uart-block")
        value, result = m.call(BASE, 0x1E700010)
        self.assertEqual((value, result.reason), (1, "returned"))   # write is remembered
        self.assertEqual(m.bus.counts["uart-block"], 3)
        self.assertEqual(m.bus.log[0].pc, BASE)

    def test_custom_device_model(self):
        class Constant(Device):
            def read(self, offset, size):
                return 0x1234 + offset

        m = self.machine(code(0xE5900000, BX_LR))                   # ldr r0, [r0]
        m.add_device(Constant("constant", 0x20000000, 0x1000))
        self.assertEqual(m.call(BASE, 0x20000008)[0], 0x123C)

    def test_stub_preset_and_uart_capture(self):
        # ldr r2,[r0]; strb r1,[r0,#4]; mov r0,r2; bx lr
        m = self.machine(code(0xE5902000, 0xE5C01004, 0xE1A00002, BX_LR))
        m.add_device(Stub("status", 0x30000000, 0x1000, reads={0: 7}))
        uart = m.add_device(Uart("uart", 0x30001000, 0x10, tx_offset=4))
        self.assertEqual(m.call(BASE, 0x30000000, ord("x"))[0], 7)
        m.call(BASE, 0x30001000, ord("M"))
        self.assertEqual(uart.text, "M")

    def test_hook_can_replace_a_function(self):
        m = self.machine(code(0xE3A00001, BX_LR))                   # mov r0, #1
        seen = []

        def fake(machine):
            seen.append(machine.arg(0))
            machine.ret(99)

        m.on(BASE, fake, "replaced")
        self.assertEqual(m.call(BASE, 5)[0], 99)
        self.assertEqual(seen, [5])

    def test_hook_can_observe_without_replacing(self):
        m = self.machine(code(0xE0800001, BX_LR))
        seen = []
        m.on(BASE, lambda machine: seen.append(machine.arg(1)))
        self.assertEqual(m.call(BASE, 1, 2)[0], 3)
        self.assertEqual(seen, [2])

    def test_supervisor_call_reaches_the_guest_handler(self):
        # vectors: +8 is the SVC slot -> "add r0, r0, #100 ; movs pc, lr"
        vectors = code(0xE1A00000, 0xE1A00000, 0xEA000005) + b"\0" * 20   # b +0x1c -> BASE+0x24
        handler = code(0xE2800064, 0xE1B0F00E)
        # function at +0x40: push {lr}; svc #6; pop {lr}; bx lr
        function = code(0xE52DE004, 0xEF000006, 0xE49DE004, BX_LR)
        m = self.machine(vectors.ljust(0x24, b"\0") + handler)
        m.write(BASE + 0x40, function)
        m.vector_base = BASE
        value, result = m.call(BASE + 0x40, 1)
        self.assertEqual((value, result.reason), (101, "returned"))
        self.assertEqual(sum(m.supervisor_calls.values()), 1)
        self.assertEqual(next(iter(m.supervisor_calls))[0], 6)

    def test_refused_system_register_write_is_skipped(self):
        # mcr p15,0,r3,c1,c1,2 (secure-only register); mov r0,#7; bx lr
        m = self.machine(code(0xEE013F51, 0xE3A00007, BX_LR))
        value, result = m.call(BASE)
        self.assertEqual((value, result.reason), (7, "returned"))

    def test_wait_on_missing_hardware_is_reported_as_hot_loop(self):
        # ldr r1,[r0]; cmp r1,#0; beq back
        m = self.machine(code(0xE5901000, 0xE3510000, 0x0AFFFFFC))
        m.set_reg("r0", 0x1E000000)
        result = m.run(BASE, max_instructions=1_000_000, slice_size=1000, hot_loop_slices=5)
        self.assertEqual(result.reason, "hot loop")

    def test_jump_to_unmapped_code_stops_with_a_reason(self):
        m = self.machine(code(0xE12FFF10))                          # bx r0
        value, result = m.call(BASE, 0x00500000)
        self.assertEqual(result.reason, "fault")
        self.assertIn("0x00500000", result.detail)

    def test_ret_preserves_thumb_mode_on_cortex_a7(self):
        m = self.machine(b"")
        # Thumb caller at BASE+0x100: blx callee (+0xFC -> BASE+0x200); adds r0, #1; bx r1
        # Wait: blx BASE+0x200 from BASE+0x100: offset = 0x100 - 4 = 0xFC -> F000 E87E
        m.write(BASE + 0x100, struct.pack("<4H", 0xF000, 0xE87E, 0x3001, 0x4708))
        # ARM callee at BASE+0x200 (hooked with m.ret(41))
        m.write(BASE + 0x200, code(0xE3A00000, BX_LR))
        m.on(BASE + 0x200, lambda mach: mach.ret(41))
        m.set_reg("r1", 0xFFFF0000)
        value, result = m.call(BASE + 0x101)
        self.assertEqual((value, result.reason), (42, "returned"))

    def test_micro_call_works_with_and_without_vector_base(self):
        for with_vtor in (False, True):
            m = Machine(cpu="cortex-m0")
            m.map_ram(0x20000000, 0x10000)
            # adds r0, r0, r1; bx lr
            m.write(0x20000100, struct.pack("<2H", 0x1840, 0x4770))
            if with_vtor:
                m.vector_base = 0x20000000
                m.write_u32(0x20000000, 0x20008000)
            value, result = m.call(0x20000100, 19, 23)
            self.assertEqual((value, result.reason), (42, "returned"))
            self.assertEqual(m.pc & ~1, MICRO_RETURN_ADDRESS)

    def test_multiple_hooks_chain_short_circuit_and_replace(self):
        m = self.machine(code(0xE3A00001, BX_LR))
        events = []
        m.on(BASE, lambda mach: events.append("first"))
        m.on(BASE, lambda mach: events.append("second"))
        self.assertEqual(m.call(BASE)[0], 1)
        self.assertEqual(events, ["first", "second"])

        events.clear()
        m2 = self.machine(code(0xE3A00001, BX_LR))
        m2.on(BASE, lambda mach: (events.append("ret"), mach.ret(77)))
        m2.on(BASE, lambda mach: events.append("skipped"))
        self.assertEqual(m2.call(BASE)[0], 77)
        self.assertEqual(events, ["ret"])

        events.clear()
        m3 = self.machine(code(0xE3A00001, BX_LR))
        m3.on(BASE, lambda mach: events.append("old"))
        m3.on(BASE, lambda mach: (events.append("new"), mach.ret(88)), replace=True)
        self.assertEqual(m3.call(BASE)[0], 88)
        self.assertEqual(events, ["new"])

    def test_write_invalidates_jit_cache_across_cores(self):
        m = Machine(cores=2)
        m.map_ram(BASE, 0x1000)
        m.write(BASE, code(0xE3A00001, BX_LR))                      # mov r0, #1; bx lr
        for value in (1, 99):
            m.write(BASE, code(0xE3A00000 | value, BX_LR))
            for core in m.cores:
                m.current = core
                self.assertEqual(m.call(BASE)[0], value, core.index)

    def test_fpu_instructions_are_not_skipped_as_system_registers(self):
        m = self.machine(code(0xEE100A10, BX_LR))                   # vmov r0, s0 with the FPU off
        _, result = m.call(BASE)
        self.assertEqual(result.reason, "fault")
        self.assertFalse(m.skipped_sysreg)

    def test_answer_core_id_and_emulate_neon_are_idempotent(self):
        m = Machine(cores=2)
        m.map_ram(BASE, 0x1000)
        # mrc p15,0,lr,c0,c0,5; mov r0, lr; bx lr  (note: target reg is lr=14, NOT r0!)
        m.write(BASE, code(0xEE10EFB0, 0xE1A0000E, BX_LR))
        m.answer_core_id_reads([BASE])
        m.answer_core_id_reads([BASE])                              # must preserve lr target
        self.assertEqual(m.call(BASE)[0], m.cores[0].core_id)

        m2 = Machine(cores=1)
        m2.map_ram(BASE, 0x1000)
        m2.uc.reg_write(A.UC_ARM_REG_C1_C0_2, 0x00F00000)
        m2.uc.reg_write(A.UC_ARM_REG_FPEXC, 0x40000000)
        m2.write(BASE, code(0xF37104A0, BX_LR))                     # vshl.u64 d16, d16, d17
        m2.emulate_neon_vshl64([BASE])
        m2.emulate_neon_vshl64([BASE])
        m2.uc.reg_write(A.UC_ARM_REG_D16, 3)
        m2.uc.reg_write(A.UC_ARM_REG_D17, 4)
        m2.call(BASE)
        self.assertEqual(m2.uc.reg_read(A.UC_ARM_REG_D16), 48)

    def test_thumb_wait_hint_at_region_start_and_micro_wfi(self):
        m = Machine()
        m.map_ram(BASE, 0x1000)
        m.write(BASE, struct.pack("<2H", 0xBF20, 0xE7FD))           # wfe; b back at BASE!
        m.set_reg("cpsr", m.reg("cpsr") | 0x20)
        res = m.run_all(BASE | 1, max_instructions=500, slice_size=50, waiting_rounds=3)
        self.assertEqual(res.reason, "all waiting")
        self.assertGreaterEqual(m.cores[0].waits, 3)

        m0 = Machine(cpu="cortex-m0")
        m0.map_ram(0x20000000, 0x1000)
        m0.write(0x20000000, struct.pack("<2H", 0xBF30, 0xE7FD))    # wfi at exact region start
        res0 = m0.run_all(0x20000000, max_instructions=500, slice_size=50, waiting_rounds=3)
        self.assertEqual(res0.reason, "all waiting")
        self.assertTrue(m0.cores[0].sleeping)

    def test_run_uses_last_turn_for_wait_instruction_accounting(self):
        m = self.machine(code(0xE320F003, 0xEAFFFFFD))              # wfi; b back
        res = m.run(BASE, max_instructions=10_000, slice_size=1000, hot_loop_slices=3)
        self.assertEqual(res.reason, "hot loop")
        self.assertEqual(res.instructions, m.cores[0].executed)
        self.assertEqual(res.instructions, 3 * 64)

    def test_load_partial_overlap_and_empty_and_map_shared_alignment(self):
        m = Machine()
        m.load(BASE, b"")
        self.assertFalse(m.is_mapped(BASE))
        m.map_ram(BASE, 0x1000)
        m.map_ram(BASE + 0x2000, 0x1000)
        payload = bytes(i & 0xFF for i in range(0x3000))
        m.load(BASE, payload)                                       # bridges hole at +0x1000
        self.assertEqual(m.read(BASE, 0x3000), payload)

        other = Machine()
        with self.assertRaises(ValueError):
            other.map_shared(0x60000100, 0x1000, m, BASE)           # unaligned base
        with self.assertRaises(ValueError):
            other.map_shared(0x60000000, 0x100, m, BASE)            # unaligned size

    def test_read_cstring_near_end_of_mapped_page(self):
        m = Machine()
        m.map_ram(BASE, 0x1000)
        m.write(BASE + 0xFF8, b"edge\0abc")
        self.assertEqual(m.read_cstring(BASE + 0xFF8, 512), "edge")
        m.write(BASE + 0xFFC, b"abcd")                              # no NUL before page end
        self.assertEqual(m.read_cstring(BASE + 0xFFC, 512), "abcd")
        self.assertEqual(m.read_cstring(BASE + 0x2000, 64), "")     # unmapped

    def test_stub_subword_reads_and_writes(self):
        stub = Stub("reg", 0x30000000, 0x100, reads={0x10: 0x12345678})
        self.assertEqual(stub.read(0x10, 1), 0x78)
        self.assertEqual(stub.read(0x11, 1), 0x56)
        self.assertEqual(stub.read(0x12, 2), 0x1234)
        stub.write(0x11, 1, 0xAA)
        self.assertEqual(stub.read(0x10, 4), 0x1234AA78)
        stub.write(0x12, 2, 0xBEEF)
        self.assertEqual(stub.read(0x10, 4), 0xBEEFAA78)

        m = self.machine(code(0xE5D02011, 0xE5C01012, 0xE5900010, BX_LR))  # ldrb r2,[r0,#0x11]; strb r1,[r0,#0x12]; ldr r0,[r0,#0x10]
        m.add_device(Stub("hw", 0x30000000, 0x100, reads={0x10: 0x11223344}))
        val, _ = m.call(BASE, 0x30000000, 0x99)
        self.assertEqual(val, 0x11993344)

    def test_cortex_a7_exception_clears_thumb2_it_bits(self):
        # Vector +0x08 -> handler at +0x40; +0x40: add r0, r0, #10; movs pc, lr
        m = self.machine(code(0xE1A00000, 0xE1A00000, 0xEA00000C))
        m.write(BASE + 0x40, code(0xE280000A, 0xE1B0F00E))
        seen = []
        m.on(BASE + 0x40, lambda mach: seen.append((mach.reg("cpsr"), mach.reg("spsr"))))
        # Thumb caller at +0x100: push {lr}; cmp r0, #0; itt eq; svceq #0; adds r0, #1; pop {pc}
        m.write(BASE + 0x100, struct.pack("<6H", 0xB500, 0x2800, 0xBF04, 0xDF00, 0x3001, 0xBD00))
        m.vector_base = BASE
        val, res = m.call(BASE + 0x101, 0)
        self.assertEqual((val, res.reason), (11, "returned"))
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0] & 0x0600FC00, 0)
        self.assertNotEqual(seen[0][1] & 0x0600FC00, 0)

    def test_micro_psp_exception_entry_and_exc_return_fd(self):
        m = Machine(cpu="cortex-m0")
        m.map_ram(0x20000000, 0x10000)
        m.vector_base = 0x20000000
        # SVC (#11) handler at +0x200: push {r4, lr}; movs r0, #0; pop {r4, pc}
        # Main at +0x100 (using PSP): movs r0, #10; svc #0; adds r0, #5; bx lr
        m.write_u32(0x20000000 + 4 * 11, 0x20000201)
        m.write(0x20000100, struct.pack("<4H", 0x200A, 0xDF00, 0x3005, 0x4770))
        m.write(0x20000200, struct.pack("<3H", 0xB510, 0x2000, 0xBD10))
        m.set_reg("msp", 0x20008000)
        m.set_reg("psp", 0x20004000)
        m.set_reg("control", 2)
        val, res = m.call(0x20000100, stack_top=0x20004000)
        self.assertEqual((val, res.reason), (15, "returned"))
        self.assertEqual(m.reg("control") & 2, 2)
        self.assertEqual(m.reg("msp"), 0x20008000)
        self.assertEqual(m.reg("psp"), 0x20004000)

    def test_wfe_followed_by_mcr_or_udf_and_arm_nop_followed_by_udf(self):
        # wfe; mcr p15,0,r3,c1,c1,2; mov r0,#7; bx lr
        m = self.machine(code(0xE320F002, 0xEE013F51, 0xE3A00007, BX_LR))
        val, res = m.call(BASE)
        self.assertEqual((val, res.reason), (7, "returned"))
        self.assertEqual(m.cores[0].waits, 1)
        self.assertEqual(m.skipped_sysreg[(BASE + 4, "mcr p15, 0, c1, c1, 2")], 1)

        # Direct call starting at mcr right after wfe must not mistake wfe for wait
        m_direct = self.machine(code(0xE320F002, 0xEE013F51, 0xE3A00009, BX_LR))
        val_d, res_d = m_direct.call(BASE + 4)
        self.assertEqual((val_d, res_d.reason), (9, "returned"))
        self.assertEqual(m_direct.cores[0].waits, 0)

        # wfe; udf faults at BASE+4 instead of spinning in wait loop
        m_udf = self.machine(code(0xE320F002, 0xE7F000F0))
        _, res_udf = m_udf.call(BASE)
        self.assertEqual(res_udf.reason, "fault")
        self.assertEqual(res_udf.pc, BASE + 4)

        # Thumb wfe; udf faults at BASE+2
        m_thumb = self.machine(struct.pack("<2H", 0xBF20, 0xDE00))
        m_thumb.set_reg("cpsr", m_thumb.reg("cpsr") | 0x20)
        _, res_t = m_thumb.call(BASE | 1)
        self.assertEqual(res_t.reason, "fault")
        self.assertEqual(res_t.pc & ~1, BASE + 2)

        # ARM NOP (0xE320F000) followed by udf is NOT a wait hint
        m_nop = self.machine(code(0xE320F000, 0xE7F000F0))
        _, res_nop = m_nop.call(BASE)
        self.assertEqual(res_nop.reason, "fault")
        self.assertEqual(res_nop.pc, BASE + 4)

    def test_cortex_m0_wfi_irq_resume_and_ret_exc_return(self):
        # 1. wfi; b back on Cortex-M0 wakes on SysTick, handles IRQ, and sleeps again.
        m = Machine(cpu="cortex-m0")
        m.map_ram(0x20000000, 0x10000)
        m.vector_base = 0x20000000
        m.write_u32(0x20000000 + 4 * 15, 0x20000201)
        m.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))   # wfi; b .
        m.write(0x20000200, struct.pack("<H", 0x4770))            # bx lr
        m.set_reg("sp", 0x20008000)
        scs = m.add_device(Scs(m))
        scs.write(0x14, 4, 40)
        scs.write(0x10, 4, 7)
        res = m.run_all(0x20000100, max_instructions=500, slice_size=50, waiting_rounds=0)
        self.assertEqual(res.reason, "budget")
        self.assertGreaterEqual(scs.raised.get(15, 0), 2)
        self.assertTrue(m.cores[0].sleeping)

        # 2. Returning from EXC_RETURN onto wfi+2 at exact slice budget must NOT mark sleeping.
        m2 = Machine(cpu="cortex-m0")
        m2.map_ram(0x20000000, 0x10000)
        m2.vector_base = 0x20000000
        m2.write_u32(0x20000000 + 4 * 15, 0x20000201)
        m2.write(0x20000100, struct.pack("<3H", 0xBF30, 0x202A, 0x4770))  # wfi; movs r0,#42; bx lr
        m2.write(0x20000200, struct.pack("<H", 0x4770))
        m2.set_reg("sp", 0x20008000)
        m2.cores[0]._enter_handler(15, 0x20000102)
        fault = m2._slice(m2.cores[0], m2.cores[0].pc, 0, 1)    # executes only bx lr -> pc=0x20000102
        self.assertIsNone(fault)
        self.assertEqual(m2.cores[0].pc & ~1, 0x20000102)
        self.assertFalse(m2.cores[0].sleeping)

        # 3. Machine.ret() inside Cortex-M handler uses _leave_handler(lr) instead of writing EXC_RETURN to pc.
        m3 = Machine(cpu="cortex-m0")
        m3.map_ram(0x20000000, 0x10000)
        m3.vector_base = 0x20000000
        m3.write_u32(0x20000000 + 4 * 11, 0x20000201)
        # Main: movs r0,#10; svc #0; adds r0,#5; bx lr
        m3.write(0x20000100, struct.pack("<4H", 0x200A, 0xDF00, 0x3005, 0x4770))
        m3.write(0x20000200, struct.pack("<H", 0xE7FE))
        m3.on(0x20000200, lambda mach: mach.ret(40))
        m3.set_reg("msp", 0x20008000)
        m3.set_reg("psp", 0x20004000)
        m3.set_reg("control", 2)
        val3, res3 = m3.call(0x20000100, stack_top=0x20004000)
        self.assertEqual((val3, res3.reason), (45, "returned"))
        self.assertEqual(m3.cores[0].handler_depth, 0)
        self.assertEqual(m3.reg("control") & 2, 2)

        # Value=None preserves caller's stacked r0
        m4 = Machine(cpu="cortex-m0")
        m4.map_ram(0x20000000, 0x10000)
        m4.vector_base = 0x20000000
        m4.write_u32(0x20000000 + 4 * 11, 0x20000201)
        m4.write(0x20000100, struct.pack("<4H", 0x200A, 0xDF00, 0x3005, 0x4770))
        m4.write(0x20000200, struct.pack("<H", 0xE7FE))
        m4.on(0x20000200, lambda mach: mach.ret())
        val4, res4 = m4.call(0x20000100, stack_top=0x20004000)
        self.assertEqual((val4, res4.reason), (15, "returned"))

    def test_cortex_m3_9bit_ipsr_and_on_after_tb_warmup_and_validation(self):
        # Cortex-M3 9-bit IPSR (> 63) in _enter_handler / _leave_handler
        m = Machine(cpu="cortex-m3")
        m.map_ram(0x20000000, 0x10000)
        m.vector_base = 0x20000000
        m.write_u32(0x20000000 + 4 * 80, 0x20000201)
        seen = []
        m.write(0x20000200, struct.pack("<H", 0x4770))             # bx lr
        m.on(0x20000200, lambda mach: seen.append((mach.reg("ipsr"), mach.reg("xpsr") & 0x1FF)))
        m.write(0x20000100, struct.pack("<H", 0xE7FE))             # b .
        m.set_reg("sp", 0x20008000)
        fired = [False]
        m.interrupt_source = lambda idx: 80 if not fired[0] else 0
        m.interrupt_taken = lambda idx, num: fired.__setitem__(0, True)
        m.run_all(0x20000100, max_instructions=200, slice_size=50, waiting_rounds=0)
        self.assertEqual(seen, [(80, 80)])
        self.assertEqual(m.reg("ipsr"), 0)

        # Machine.on() after TB warmup fires immediately at mid-TB address
        m_warm = self.machine(code(0xE3A00001, 0xE2800002, 0xE2800003, BX_LR))
        self.assertEqual(m_warm.call(BASE)[0], 6)
        hits = []
        m_warm.on(BASE + 8, lambda mach: hits.append(mach.reg("r0")))
        self.assertEqual(m_warm.call(BASE)[0], 6)
        self.assertEqual(hits, [3])

        # Machine.run(..., until=0) does not falsely treat jumping to 0x0 as "returned":
        # unmapped 0x0 faults cleanly, while mapped 0x0 executes instead of hitting emu_start(0,0) no-op.
        m_zero_unmapped = self.machine(code(0xE3A00000, 0xE12FFF10))  # mov r0,#0; bx r0
        res_zu = m_zero_unmapped.run(BASE, until=0, max_instructions=200, slice_size=50, hot_loop_slices=2)
        self.assertEqual(res_zu.reason, "fault")

        m_zero = self.machine(code(0xE3A00000, 0xE12FFF10))
        m_zero.map_ram(0x0, 0x1000, "lowvec")
        m_zero.write(0x0, code(0xE3A0002A, 0xEAFFFFFE))            # mov r0,#42; b .
        res_z = m_zero.run(BASE, until=0, max_instructions=200, slice_size=50, hot_loop_slices=2)
        self.assertEqual(res_z.reason, "hot loop")
        self.assertEqual(m_zero.reg("r0"), 42)
        res_z0 = m_zero.run(0, until=0, max_instructions=2, slice_size=1, hot_loop_slices=0)
        self.assertEqual(res_z0.reason, "budget")
        self.assertEqual(m_zero.reg("r0"), 42)

        # Stub odd-offset 16-bit preset, negative preset masking, map_shared alignment, watch size
        odd_stub = Stub("odd", 0x30000000, 0x100, reads={1: 0x1234, 5: -1})
        self.assertEqual(odd_stub.read(1, 2), 0x1234)
        self.assertEqual(odd_stub.read(5, 4), 0xFFFFFFFF)
        other = Machine()
        with self.assertRaises(ValueError):
            other.map_shared(0x60000000, 0x1000, m_warm, BASE + 0x100)
        with self.assertRaises(ValueError):
            m_warm.watch(BASE, 0, lambda *args: None)
        with self.assertRaises(ValueError):
            m_warm.watch(BASE, -4, lambda *args: None)

    def test_round3_wait_hooks_cortex_a_irq_start_thumb_and_validation(self):
        # H1: Cortex-M _leave_handler unconditionally installs wait hook on return onto wfi+2
        m = Machine(cpu="cortex-m0")
        m.map_ram(0x20000000, 0x10000)
        m.vector_base = 0x20000000
        m.write_u32(0x20000000 + 4 * 15, 0x20000201)
        m.write(0x20000100, struct.pack("<2H", 0xBF30, 0xE7FD))     # wfi; b 0x20000100
        m.write(0x20000200, struct.pack("<H", 0x4770))              # bx lr
        m.set_reg("sp", 0x20008000)
        m.cores[0]._enter_handler(15, 0x20000102)
        self.assertNotIn(0x20000100, m.cores[0]._wait_hooks)
        # Returning from handler, looping back to wfi, and executing wfi in the SAME slice marks sleeping!
        fault = m._slice(m.cores[0], m.cores[0].pc, 0, 10)
        self.assertIsNone(fault)
        self.assertIn(0x20000100, m.cores[0]._wait_hooks)
        self.assertTrue(m.cores[0].sleeping)

        # H2: Cortex-A7 take_interrupt + subs pc, lr, #4 onto wfe+4 (udf) must NOT misclassify as wait
        ma = Machine(cpu="cortex-a7")
        ma.map_ram(0x41000000, 0x10000)
        ma.vector_base = 0x41000000
        # IRQ vector (+0x18): subs pc, lr, #4 (0xE25EF004)
        ma.write_u32(0x41000018, 0xE25EF004)
        # Main code: wfe (0x41000100); udf (0x41000104)
        ma.write(0x41000100, code(0xE320F002, 0xE7F000F0))
        ma.cores[0].resume = 0x41000104
        ma.cores[0].take_interrupt(0)
        self.assertIn(0x41000100, ma.cores[0]._wait_hooks)
        fault_a = ma._slice(ma.cores[0], ma.cores[0].resume, 0, 10)
        self.assertIsNotNone(fault_a)
        self.assertFalse(ma.cores[0].waiting)

        # H2: Non-start branch onto watched wfe+4 (udf) must fault instead of misclassifying as wait
        mb = Machine(cpu="cortex-a7")
        mb.map_ram(0x41000000, 0x10000)
        # 0x41000100: b 0x41000108; 0x41000104: wfe; 0x41000108: udf
        mb.write(0x41000100, code(0xEA000000, 0xE320F002, 0xE7F000F0))
        mb.cores[0]._ensure_wait_hook(0x41000104)
        fault_b = mb._slice(mb.cores[0], 0x41000100, 0, 10)
        self.assertIsNotNone(fault_b)
        self.assertFalse(mb.cores[0].waiting)

        # L7: _slice computes start_thumb from start&1 on Cortex-A (even PC clears Thumb)
        mc = Machine(cpu="cortex-a7")
        mc.map_ram(0x41000000, 0x10000)
        # At 0x41000100: ARM wfe; at 0x41000104: ARM mov r0, #9; b .
        mc.write(0x41000100, code(0xE320F002, 0xE3A00009, 0xEAFFFFFE))
        mc.set_reg("cpsr", mc.reg("cpsr") | 0x20)                   # stale Thumb bit
        mc._slice(mc.cores[0], 0x41000104, 0, 2)
        self.assertEqual(mc.reg("r0"), 9)
        self.assertIn(0x41000100, mc.cores[0]._wait_hooks)          # found ARM wfe, not Thumb!

        # H4: slice_size / idle_slice <= 0 or bool rejected with ValueError
        for bad in (0, -1, True, False):
            with self.assertRaises(ValueError):
                mc.run(0x41000104, slice_size=bad)
            with self.assertRaises(ValueError):
                mc.run_all(0x41000104, slice_size=bad)
            with self.assertRaises(ValueError):
                mc.idle_slice = bad

    def test_wfe_before_mpidr_trap_and_shared_mmap_rw(self):
        # WFE immediately followed by MPIDR read (patched to UDF trap) must record
        # the WFE wait and then return core.core_id cleanly on the next slice.
        m = Machine(cores=2)
        m.map_ram(BASE, 0x1000)
        # wfe; mrc p15,0,r0,c0,c0,5; bx lr
        m.write(BASE, code(0xE320F002, 0xEE100FB0, BX_LR))
        m.answer_core_id_reads([BASE + 4])
        m.current = m.cores[1]
        val, res = m.call(BASE)
        self.assertEqual((val, res.reason), (m.cores[1].core_id, "returned"))
        self.assertEqual(m.cores[1].waits, 1)

        # Overwriting site-4 with WFE AFTER answer_core_id_reads invalidates fast-path.
        m2 = Machine(cores=2)
        m2.map_ram(BASE, 0x1000)
        m2.write(BASE, code(0xE1A00000, 0xEE100FB0, BX_LR))          # nop; mrc; bx lr
        m2.answer_core_id_reads([BASE + 4])
        self.assertIn(BASE + 4, m2._core_id_regs_fast)
        m2.write_u32(BASE, 0xE320F002)                               # replace nop with wfe
        self.assertNotIn(BASE + 4, m2._core_id_regs_fast)
        m2.current = m2.cores[1]
        val2, res2 = m2.call(BASE)
        self.assertEqual((val2, res2.reason), (m2.cores[1].core_id, "returned"))
        self.assertEqual(m2.cores[1].waits, 1)

        # Direct mmap read/write across map_shared with non-zero offset inside buffer.
        a = Machine()
        a.map_ram(0x40000000, 0x10000)
        b = Machine()
        b.map_shared(0x60000000, 0x4000, a, 0x40004000)
        b.write_u32(0x60000120, 0xDEADBEEF)
        self.assertEqual(a.read_u32(0x40004120), 0xDEADBEEF)
        a.write(0x40004200, b"M11FAST!")
        self.assertEqual(b.read(0x60000200, 8), b"M11FAST!")

    def test_overwriting_mpidr_or_neon_trap_evicts_stale_entry_and_faults(self):
        # Host overwrite of an MPIDR trap site with a real UDF must fault, not return core_id.
        m = Machine(cores=2)
        m.map_ram(BASE, 0x1000)
        m.write(BASE, code(0xEE100FB0, BX_LR))
        m.answer_core_id_reads([BASE])
        m.write_u32(BASE, 0xE7F000F0)                                # real UDF
        self.assertNotIn(BASE, m._core_id_regs)
        self.assertNotIn(BASE, m._core_id_regs_fast)
        _, res = m.call(BASE)
        self.assertEqual(res.reason, "fault")
        self.assertEqual(res.pc, BASE)

        # Guest self-modifying overwrite of an MPIDR trap site (via ARM str) must also fault!
        m_smc = Machine(cores=2)
        m_smc.map_ram(BASE, 0x1000)
        # +0x00: str r1, [r0]; +0x04: mrc p15,0,r0,c0,c0,5; +0x08: bx lr
        m_smc.write(BASE, code(0xE5801000, 0xEE100FB0, BX_LR))
        m_smc.answer_core_id_reads([BASE + 4])
        _, res_smc = m_smc.call(BASE, BASE + 4, 0xE7F000F0)
        self.assertEqual(res_smc.reason, "fault")
        self.assertEqual(res_smc.pc, BASE + 4)
        self.assertNotIn(BASE + 4, m_smc._core_id_regs)
        self.assertNotIn(BASE + 4, m_smc._core_id_regs_fast)

        # Host overwrite of a NEON vshl64 trap site with a real UDF must fault.
        m_neon = Machine(cores=1)
        m_neon.map_ram(BASE, 0x1000)
        m_neon.uc.reg_write(A.UC_ARM_REG_C1_C0_2, 0x00F00000)
        m_neon.uc.reg_write(A.UC_ARM_REG_FPEXC, 0x40000000)
        m_neon.write(BASE, code(0xF37104A0, BX_LR))
        m_neon.emulate_neon_vshl64([BASE])
        m_neon.write_u32(BASE, 0xE7F000F0)                           # real UDF
        self.assertNotIn(BASE, m_neon._neon_words)
        _, res_n = m_neon.call(BASE)
        self.assertEqual(res_n.reason, "fault")
        self.assertEqual(res_n.pc, BASE)


if __name__ == "__main__":
    unittest.main()
