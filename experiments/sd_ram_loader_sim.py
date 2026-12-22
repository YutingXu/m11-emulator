# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Load a small program and a recipe from a simulated SD card into emulated RAM.

Run with::

    .venv/bin/python experiments/sd_ram_loader_sim.py

This works only in the emulator. The emulator's own code (``VolatileSdRamLoader``)
does the loading and watches for ``Play``. A real M11 ignores ``SD1:/M11MOD/``.

Demonstrates:
1. Cycle 1 (SD1 with ``M11MOD/AUTOEXEC.BIN`` ARM payload + ``M11MOD/RECIPE.M11M``):
   Boots stock M11 to ``Go to RUN received``, reads both files directly from
   virtual FAT32 SD1 sectors, validates double CRC32 + SDRAM bounds, executes
   the ARMv7 payload transiently in SDRAM ``0x45F40000``, activates the
   ``Warm Street`` film recipe on ``disp.lut``, proves **zero eMMC
   writes** during loading, and saves a 14-bit Leica M11 Bayer RAW ``.DNG``.
2. Cycle 2 (same SD1 card, holding ``Play`` at power-on):
   Skips loading completely (``skipped_key_bypass``), leaving SDRAM and
   ``disp.lut`` untouched.
3. Cycle 3 (clean SD1 card without ``M11MOD/``):
   Skips loading completely (``skipped_no_file``), so nothing carries
   over once the card is removed.
"""
from __future__ import annotations

import json
import struct
from dataclasses import asdict
from pathlib import Path

from m11lab.dng import read_dng_tags, save_rgba_as_dng
from m11lab.firmware import Firmware
from m11lab.lut import BUILTIN_RECIPES, generate_test_chart_nv12, nv12_to_rgba
from m11lab.ramloader import (
    DEFAULT_LOAD_ADDR,
    FLAG_CODE,
    FLAG_DATA_ONLY,
    SAFE_SDRAM_START,
    VolatileSdRamLoader,
    pack_ram_module,
)


def _make_arm_payload(marker_addr: int = 0x45F50000,
                      marker_val: int = 0x4D313152,
                      ret_val: int = 0x1100C0DE) -> bytes:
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


def _boot_to_run(fw: Firmware):
    rig = fw.rig(cores=4, bootloader=True)
    main = rig["main"]
    reached = [False]

    class _RunReached(Exception):
        pass

    def _watch(m):
        if m.log and "Go to RUN received" in m.log.text:
            reached[0] = True
            raise _RunReached()

    main.add_ticker(_watch)
    try:
        _, res = rig.run(max_instructions=45_000_000)
    except _RunReached:
        res = None
    assert reached[0], f"firmware did not reach 'Go to RUN received' (time={main.time:,}, res={res})"
    return rig, main


def main() -> None:
    fw = Firmware("firmware/LEICA_M11_2.6.4.FW")
    marker_addr = 0x45F50000
    code_blob = pack_ram_module(
        _make_arm_payload(marker_addr=marker_addr),
        flags=FLAG_CODE,
        load_addr=DEFAULT_LOAD_ADDR,
    )
    recipe = BUILTIN_RECIPES[1]  # Warm Street
    data_blob = pack_ram_module(
        json.dumps(asdict(recipe)).encode("utf-8"),
        flags=FLAG_DATA_ONLY,
        load_addr=SAFE_SDRAM_START + 0x1000,
    )

    print("=== Cycle 1: SD card with a program and a recipe in M11MOD ===", flush=True)
    _, m1 = _boot_to_run(fw)
    sd1 = m1.models["sd1"]
    emmc1 = m1.models["emmc"]
    sd1.add_file("M11MOD/AUTOEXEC.BIN", code_blob)
    sd1.add_file("M11MOD/RECIPE.M11M", data_blob)
    writes_before = emmc1.writes
    res1 = VolatileSdRamLoader(m1).run_once()
    writes_after = emmc1.writes
    for r in res1:
        print(f"  [{r.status}] {r.path}: {r.detail}", flush=True)
    print(f"  SDRAM marker @ {marker_addr:#x} = {m1.read_u32(marker_addr):#010x}  "
          f"| disp.lut = {m1.models['disp'].lut.title!r}  "
          f"| eMMC writes during RAM load = {writes_after - writes_before}", flush=True)
    assert [r.status for r in res1] == ["loaded_code", "loaded_data"]
    assert m1.read_u32(marker_addr) == 0x4D313152
    assert m1.models["disp"].lut.title == "Warm Street"
    assert writes_after == writes_before

    # Save a sample 14-bit Bayer DNG with embedded volatile recipe metadata
    y, uv = generate_test_chart_nv12(320, 240)
    rgba = nv12_to_rgba(y, uv, 320, 240)
    dng_path = save_rgba_as_dng(
        Path("work/sd1/DCIM/100LEICA/L1000099_RAMMOD.DNG"),
        rgba, 320, 240,
        recipe_meta={"mode": "volatile_ram", **asdict(recipe)},
    )
    tags = read_dng_tags(dng_path.read_bytes())
    print(f"  Saved 14-bit DNG: {dng_path} ({dng_path.stat().st_size:,} B, Model={tags[272]!r})", flush=True)

    print("\n=== Cycle 2: same SD card, holding Play ===", flush=True)
    _, m2 = _boot_to_run(fw)
    m2.models["sd1"].add_file("M11MOD/AUTOEXEC.BIN", code_blob)
    m2.models["sd1"].add_file("M11MOD/RECIPE.M11M", data_blob)
    res2 = VolatileSdRamLoader(m2, held_keys=("Play",)).run_once()
    print(f"  [{res2[0].status}] {res2[0].detail}", flush=True)
    print(f"  SDRAM marker = {m2.read_u32(marker_addr):#010x}  | disp.lut = {m2.models['disp'].lut}", flush=True)
    assert res2[0].status == "skipped_key_bypass"
    assert m2.read_u32(marker_addr) == 0 and m2.models["disp"].lut is None

    print("\n=== Cycle 3: SD card without M11MOD ===", flush=True)
    _, m3 = _boot_to_run(fw)
    res3 = VolatileSdRamLoader(m3).run_once()
    print(f"  [{res3[0].status}] {res3[0].detail}", flush=True)
    print(f"  SDRAM marker = {m3.read_u32(marker_addr):#010x}  | disp.lut = {m3.models['disp'].lut}", flush=True)
    assert res3[0].status == "skipped_no_file"
    assert m3.read_u32(marker_addr) == 0 and m3.models["disp"].lut is None

    print("\nAll three simulated cycles behaved as expected.", flush=True)


if __name__ == "__main__":
    main()
