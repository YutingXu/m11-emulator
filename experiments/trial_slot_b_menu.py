# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Trial-boot a simulated Slot B (GPP2) Film Simulation build & inspect Menu_Firmware.

Run with::

    .venv/bin/python experiments/trial_slot_b_menu.py

NOTE: The ``M11R`` trial protection (``ABBootSupervisor``) and live
``InteractiveLutMenu`` RAM hooks are host-harness / proposed custom-firmware
simulations, not something the camera's own boot code does.

Demonstrates:
1. Staging a simulated Slot B build (InteractiveLutMenu + Leica/Film Sim LUTs)
   into ``BOOT2`` as ``0x41505032`` (``APP2`` -> ``GPP2``) with ``M11R`` trial
   protection via ``ABBootSupervisor``.
2. Running Cycle 1: Slot B boots cleanly to ``Go to RUN received`` and promotes
   from ``trial_pending=True`` to confirmed ``SLOT_B`` (``GPP2``).
3. Capturing the real M11 ``Menu_Firmware`` (screen #25) and the customized
   Slot B ``FILM SIMULATION`` menu live on the emulated LCD after ``GUI_FLUSH_FB``.
4. Showing stock ``Menu_Firmware`` behavior when ``hsk_fw_update;check_sd_for_fw``
   runs via the HSK debug console.
"""
from __future__ import annotations

import struct
from pathlib import Path

from m11lab.camera import VirtualM11
from m11lab.firmware import Firmware
from m11lab.menu import (
    GUI_ACTIVE_SCREEN_VA,
    GUI_FLUSH_FB,
    SCREEN_MENU_FIRMWARE,
    SCREEN_MENU_MAIN,
    InteractiveLutMenu,
    unlock_debug_commands,
)
from m11lab.recovery import (
    ABBootSupervisor,
    Boot2Config,
    SLOT_A,
    SLOT_B,
    stage_trial_boot,
)
from m11lab.storage import VirtualEmmc


def apply_slot_b_film_sim_mod(rig) -> None:
    """Apply the experimental Film Simulation / LUT menu mod to Slot B."""
    main = rig["main"]
    unlock_debug_commands(main)
    InteractiveLutMenu(main, headline="SLOT B: FILM SIM").install()


def main() -> None:
    fw = Firmware("firmware/LEICA_M11_2.6.4.FW")

    print("=== Phase 1: Trial-boot live Film Simulation mod in Slot B (GPP2) ===", flush=True)
    sup = ABBootSupervisor(fw, slot_patches={SLOT_B: apply_slot_b_film_sim_mod})
    cfg0 = stage_trial_boot(sup.emmc, target_slot=SLOT_B, fallback_slot=SLOT_A, max_attempts=1)
    magic0 = struct.unpack_from("<I", sup.emmc.read_sectors(0, 1, VirtualEmmc.BOOT2), 0)[0]
    print(f"  Staged BOOT2: magic={magic0:#010x} (APP2 -> GPP2) trial={cfg0.trial_pending} attempts={cfg0.attempts_left}", flush=True)

    results = sup.boot_with_auto_recovery(max_instructions=40_000_000, max_cycles=2)
    for r in results:
        sname = "B (GPP2 Film Sim)" if r.slot == SLOT_B else "A (GPP1 stock)"
        print(f"  Cycle {r.cycle}: slot={sname} action={r.action} healthy={r.healthy} "
              f"reason={r.reason} insns={r.instructions:,} time={r.machine_time:,}", flush=True)

    cfg1 = Boot2Config.read_from(sup.emmc)
    magic1 = struct.unpack_from("<I", sup.emmc.read_sectors(0, 1, VirtualEmmc.BOOT2), 0)[0]
    print(f"  Confirmed BOOT2: magic={magic1:#010x} active=Slot {'B (GPP2)' if cfg1.active_slot == SLOT_B else 'A'} "
          f"trial={cfg1.trial_pending} rollbacks={cfg1.rollback_count}", flush=True)
    assert len(results) == 1 and results[0].slot == SLOT_B and results[0].healthy
    assert not cfg1.trial_pending and cfg1.active_slot == SLOT_B

    print("\n=== Phase 2: Render M11 Menu_Firmware (screen #25) & inspect HSK updater ===", flush=True)
    cam = VirtualM11(fw, headline="SLOT B: FILM SIM")
    cam.set_scene_chart()

    # Sync confirmed Slot B BOOT2 sector into this VirtualM11 instance
    rig_emmc = cam.main.models.get("emmc")
    if rig_emmc is not None:
        rig_emmc.partitions[VirtualEmmc.BOOT2][0] = bytearray(
            sup.emmc.read_sectors(0, 1, VirtualEmmc.BOOT2)
        )

    steps = [
        ("check_fw", None),
        ("open_fw_menu", None),
        ("snap_fw_menu", None),
        ("open_lut_menu", None),
        ("snap_lut_menu", None),
    ]
    idx = [0]
    wait_flush = [0]
    min_time = [46_000_000]
    last_flushed_screen = [None]
    out_dir = Path("work")
    out_dir.mkdir(exist_ok=True)

    def _on_flush_screen(mach):
        last_flushed_screen[0] = mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0]

    cam.main.on(GUI_FLUSH_FB, _on_flush_screen, "trial_slot_b_flush_screen")

    def _driver(mach):
        if idx[0] >= len(steps):
            return
        if mach.time < min_time[0]:
            return
        act, _ = steps[idx[0]]
        pmc_uart = mach.models.get("pmc_uart")
        if act in ("check_fw", "open_fw_menu", "open_lut_menu") and (
            not pmc_uart or not (pmc_uart.registers.get(1, 0) & 0x10) or pmc_uart.rx[0]
        ):
            return
        if act in ("open_fw_menu", "open_lut_menu", "snap_fw_menu", "snap_lut_menu") and (
            cam.osd_flushes < wait_flush[0] or cam._osd_dirty or (pmc_uart and pmc_uart.rx[0])
        ):
            return
        if act == "snap_fw_menu" and (
            mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] != SCREEN_MENU_FIRMWARE
            or last_flushed_screen[0] != SCREEN_MENU_FIRMWARE
        ):
            return
        if act == "snap_lut_menu" and (
            mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] != SCREEN_MENU_MAIN
            or last_flushed_screen[0] != SCREEN_MENU_MAIN
        ):
            return
        idx[0] += 1
        if act == "check_fw":
            print(f"[{mach.time:,}] HSK cmd: hsk_fw_update;check_sd_for_fw", flush=True)
            pmc_uart.feed("hsk_fw_update;check_sd_for_fw\n")
            min_time[0] = mach.time + 2_000_000
        elif act == "open_fw_menu":
            print(f"[{mach.time:,}] HSK cmd: gui_show_screen;Menu_Firmware", flush=True)
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.open_firmware_menu()
        elif act == "snap_fw_menu":
            p = cam.capture_screen(out_dir / "slot_b_menu_firmware.png")
            print(f"[{mach.time:,}] saved {p}", flush=True)
            min_time[0] = mach.time + 1_000_000
        elif act == "open_lut_menu":
            print(f"[{mach.time:,}] HSK cmd: gui_show_screen;5 (Slot B Film Sim Menu)", flush=True)
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.open_menu()
        elif act == "snap_lut_menu":
            p = cam.capture_screen(out_dir / "slot_b_film_sim_menu.png")
            print(f"[{mach.time:,}] saved {p}", flush=True)

    cam.main.add_ticker(_driver)
    cam.rig.run(max_instructions=130_000_000)
    assert idx[0] == len(steps), f"completed only {idx[0]}/{len(steps)} Phase 2 steps"

    print("\n=== Relevant HSK FW_UPDATE / GUI log lines ===", flush=True)
    for line in cam.main.log.text.splitlines():
        if any(k in line for k in ("FW UPD", "Menu_Firmware", "Firmware", "hsk_fw_update")):
            print(" ", line, flush=True)


if __name__ == "__main__":
    main()
