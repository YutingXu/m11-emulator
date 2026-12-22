# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""End-to-end M11 RTOS SD1 firmware update simulation inside m11lab.

Run with::

    .venv/bin/python experiments/sd_firmware_update_sim.py

Puts ``firmware/LEICA_M11_2.6.4.FW`` on a simulated SD card and lets the
firmware's own update code read it, check it, unpack it and write it to simulated
storage, then switch ``BOOT2[0:4]`` from slot A to slot B.

The emulator helps in places: it answers some hardware requests that nothing
models, and supplies some components itself. The report counts both, so read a
successful run as "the update code ran to the end in the emulator", not as
evidence about a real camera.
"""
from __future__ import annotations

from collections import Counter

from m11lab.recovery import SLOT_A
from m11lab.updater import simulate_sd_firmware_update


def main() -> None:
    report = simulate_sd_firmware_update(
        "firmware/LEICA_M11_2.6.4.FW",
        initial_slot=SLOT_A,
        on_event=lambda msg: print(msg, flush=True),
    )
    print(f"\nMD5 hashes verified: {report.md5_verified}  |  Decompressed: {report.decompressed_bytes:,} B", flush=True)
    print(f"SD1 reads:  {report.sd_sectors_read:,} sectors (~{report.sd_sectors_read * 512 / (1024 * 1024):.1f} MiB)", flush=True)
    print(f"eMMC reads: {report.emmc_sectors_read:,} sectors  |  eMMC writes: {report.emmc_sectors_written:,} sectors", flush=True)
    print(f"BOOT1 CM0-Offset: {report.boot1_cm0_offset_before:#010x} -> {report.boot1_cm0_offset_after:#010x}", flush=True)
    print(f"BOOT2[0:4]:       {report.boot2_before:#010x} (slot {report.slot_before}) -> "
          f"{report.boot2_after:#010x} (slot {report.slot_after})  |  ok={report.ok}", flush=True)
    origins = Counter(report.component_origins.values())
    print(f"Component origins: {dict(origins)}  |  requests answered by the emulator: {report.async_acked}", flush=True)
    print(f"eMMC non-empty sectors per partition: {report.partition_sectors}", flush=True)
    print("\n=== Key HSK FW UPD log lines ===", flush=True)
    for line in report.log_lines:
        print(" ", line, flush=True)
    assert report.ok, f"update simulation failed: {report}"


if __name__ == "__main__":
    main()
