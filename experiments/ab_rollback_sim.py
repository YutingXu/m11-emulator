# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""A trial boot from slot B that falls back to slot A when slot B is broken.

Run with::

    .venv/bin/python experiments/ab_rollback_sim.py

This cannot recover a real camera. The ``M11R`` trial-boot record at ``BOOT2[0x10:0x20]`` and the ``Play``
key-hold bypass are host-supervisor / proposed custom-CM0 simulations
(``ABBootSupervisor``). The camera's own boot code has neither.

Two cases, booting the real LEICA_M11_2.6.4.FW in the emulator:
1. **Broken slot B, automatic fallback to slot A**:
   Slot B (GPP2) has a deliberately broken RTOS entry jumping to unmapped RAM
   (0x20000000). Cycle 1 faults immediately; Cycle 2 sees ``trial_pending=True``
   with ``attempts_left=0``, flips ``BOOT2[0:4]`` from ``0x41505032`` (APP2)
   back to ``0x41505031`` (APP1), and boots stock Slot A (GPP1) cleanly to
   ``E_SYS_STATE_run`` (``Go to RUN received``).
2. **Holding ``Play`` at power-on skips slot B**:
   Stages broken Slot B again, powers on holding ``Play``, skips Slot B
   entirely, restores ``BOOT2[0:4]`` to ``APP1``, and boots stock Slot A
   cleanly on Cycle 1.
"""
from __future__ import annotations

import struct

from m11lab.firmware import Firmware
from m11lab.recovery import (
    ABBootSupervisor,
    Boot2Config,
    ERR_FAULT,
    SLOT_A,
    SLOT_B,
    stage_trial_boot,
)
from m11lab.storage import VirtualEmmc


def break_slot_b(rig) -> None:
    """Deliberately break Slot B's RTOS entry (0x41000000 -> jump to 0x20000000)."""
    main = rig["main"]
    # ARM: ldr pc, [pc, #-4]; .word 0x20000000 -> immediate unmapped-memory fault!
    main.write(0x41000000, struct.pack("<II", 0xE51FF004, 0x20000000))


def main() -> None:
    fw = Firmware("firmware/LEICA_M11_2.6.4.FW")

    print("=== Case 1: slot B is broken, so the supervisor falls back to slot A ===", flush=True)
    sup1 = ABBootSupervisor(fw, slot_patches={SLOT_B: break_slot_b})
    cfg0 = stage_trial_boot(sup1.emmc, target_slot=SLOT_B, fallback_slot=SLOT_A, max_attempts=1)
    print(f"  Staged trial boot: active=Slot {'B (GPP2)' if cfg0.active_slot == SLOT_B else 'A'} "
          f"BOOT2[0:4]={struct.unpack_from('<I', sup1.emmc.read_sectors(0, 1, VirtualEmmc.BOOT2), 0)[0]:#010x} "
          f"trial={cfg0.trial_pending} attempts={cfg0.attempts_left}", flush=True)

    results1 = sup1.boot_with_auto_recovery(max_instructions=40_000_000, max_cycles=2)
    for r in results1:
        sname = "A (GPP1 stock)" if r.slot == SLOT_A else "B (GPP2 broken)"
        print(f"  Cycle {r.cycle}: slot={sname} action={r.action:20s} healthy={r.healthy} "
              f"reason={r.reason} insns={r.instructions:,} time={r.machine_time:,} | {r.detail}", flush=True)
    final1 = Boot2Config.read_from(sup1.emmc)
    magic1 = struct.unpack_from("<I", sup1.emmc.read_sectors(0, 1, VirtualEmmc.BOOT2), 0)[0]
    print(f"  Post-recovery BOOT2: magic={magic1:#010x} active=Slot {'A' if final1.active_slot == SLOT_A else 'B'} "
          f"trial={final1.trial_pending} rollbacks={final1.rollback_count} last_err={final1.last_error}", flush=True)
    assert len(results1) == 2
    assert results1[0].slot == SLOT_B and not results1[0].healthy
    assert results1[0].reason == "fault"
    assert final1.last_error == ERR_FAULT
    assert results1[1].slot == SLOT_A and results1[1].action == "auto_rollback" and results1[1].healthy

    print("\n=== Case 2: holding Play at power-on skips slot B ===", flush=True)
    sup2 = ABBootSupervisor(fw, slot_patches={SLOT_B: break_slot_b})
    stage_trial_boot(sup2.emmc, target_slot=SLOT_B, fallback_slot=SLOT_A, max_attempts=3)
    results2 = sup2.boot_with_auto_recovery(max_instructions=40_000_000, max_cycles=1, held_keys=("Play",))
    for r in results2:
        sname = "A (GPP1 stock)" if r.slot == SLOT_A else "B (GPP2 broken)"
        print(f"  Cycle {r.cycle}: slot={sname} action={r.action:20s} healthy={r.healthy} "
              f"reason={r.reason} insns={r.instructions:,} time={r.machine_time:,} | {r.detail}", flush=True)
    assert len(results2) == 1
    assert results2[0].slot == SLOT_A and results2[0].action == "key_bypass_rollback" and results2[0].healthy
    print("\nBoth simulated cases behaved as expected.", flush=True)


if __name__ == "__main__":
    main()
