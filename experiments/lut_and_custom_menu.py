# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Experiment: custom film looks (LUT) menu screen + 3D .cube LUT image pipeline.

Run with::

    .venv/bin/m11lab boot firmware/LEICA_M11_2.6.4.FW --controller --bootloader \
        --instructions 65000000 --script experiments/lut_and_custom_menu.py

Writes to ``work/`` (gitignored):
- ``work/m11_custom_lut_menu.png``: live customized Leica M11 menu screen
  rendered by the camera's own NEBULA ARM/NEON GUI engine.
- ``work/cool_cinema.cube``: exported standard 3D ``.cube`` LUT file.
- ``work/m11_lut_<preset>.png``: synthetic ISP NV12 ColorChecker graded through
  each Leica 3D LUT preset via ``Disp.save_composite_png(...)``.
"""
from __future__ import annotations

from pathlib import Path

from m11lab.lut import generate_test_chart_nv12, preset_lut
from m11lab.menu import MenuCustomizer, MenuTheme, lut_menu_entries, patch_ui_strings


def setup(machine, firmware) -> None:
    out_dir = Path("work")
    out_dir.mkdir(exist_ok=True)

    # 1. Patch a real UTF-32LE localization string in guest RAM
    patched = patch_ui_strings(machine, {"Film Style": "Leica LUTs"})
    print(f"[lut_menu] patched RTOS UTF-32LE strings: {patched}", flush=True)

    # 2. Customize the live Menu_Main screen as a film looks / 3D LUT selector
    active_look = "Cool Cinema"
    lut = preset_lut("cool_cinema", size=17)
    lut.save(out_dir / "cool_cinema.cube")

    # Apply LUT's linear color transform to R2Y_CC0_CM.bin in virtual eMMC too
    emmc = machine.models.get("emmc")
    if emmc is not None:
        emmc.populate_from_firmware(firmware, lut=lut)

    disp = machine.models["disp"]
    disp.lut = lut

    custom = MenuCustomizer(
        machine,
        headline="FILM LOOKS (LUT)",
        entries=lut_menu_entries(active_look),
        theme=MenuTheme(accent=0xF00F, selected=0xFFFF, normal=0x999F, disabled=0x444F),
    )
    custom.install(unlock_debug=True)

    # 3. Trigger Menu_Main once RTOS is in RUN and capture the rendered PNG
    triggered = [False]
    captured = [False]

    def _ticker(mach):
        pmc_uart = mach.models.get("pmc_uart")
        if (
            not triggered[0]
            and mach.time >= 46_000_000
            and pmc_uart
            and (pmc_uart.registers.get(1, 0) & 0x10)
            and not pmc_uart.rx[0]
        ):
            triggered[0] = True
            custom.show("Menu_Main")

    def _on_flush(mach):
        if captured[0] or not triggered[0]:
            return
        back = mach.read_u32(0x4331B490)
        w = mach.read_u32(0x4331B49C)
        h = mach.read_u32(0x4331B4A0)
        if not (back and w and h):
            return
        buf = mach.read(back, w * h * 2)
        if not any(buf):
            return
        captured[0] = True
        menu_png = out_dir / "m11_custom_lut_menu.png"
        disp.save_png(menu_png, back, 1080, 720, stride=w * 2, fmt="rgba4444",
                      lut=False, bg_rgb=(0, 0, 0))
        print(f"[lut_menu] saved live custom M11 menu -> {menu_png}", flush=True)

        # Also seed DISP Block 1 NV12 layer with a ColorChecker chart and save LUT previews
        y_buf, uv_buf = generate_test_chart_nv12(1536, 1024)
        mach.write(0x95400000, y_buf)
        mach.write(0x95580000, uv_buf)
        disp.registers[0x4210] = 0x95400000
        disp.registers[0x4220] = 0x95580000
        disp.registers[0x4240] = 1536
        disp.registers[0x4250] = 1536
        disp.registers[0x4208] = ((1024 - 2) << 16) | (1536 - 2)
        for preset in ("identity", "warm_classic", "cool_cinema", "silver_mono", "teal_cinema"):
            p_path = out_dir / f"m11_lut_{preset}.png"
            disp.save_composite_png(
                p_path, width=1080, height=720, lut=preset_lut(preset, size=17),
                osd_address=back, osd_stride=w * 2, osd_fmt="rgba4444",
            )
            print(f"[lut_menu] saved LUT composite -> {p_path}", flush=True)

    machine.add_ticker(_ticker)
    machine.on(0x41102FB0, _on_flush, "capture_custom_menu_and_luts")
