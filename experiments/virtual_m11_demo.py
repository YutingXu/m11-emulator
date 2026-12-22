# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""End-to-end VirtualM11 demo: SD1 .cube LUT loading, touch tap, joystick nav, shutter release, and JDSJPG decode.

Run with::

    .venv/bin/python experiments/virtual_m11_demo.py
"""
from __future__ import annotations

from pathlib import Path

from m11lab.camera import VirtualM11
from m11lab.firmware import Firmware
from m11lab.lut import make_3d_lut
from m11lab.menu import GUI_ACTIVE_SCREEN_VA, GUI_FLUSH_FB, SCREEN_MENU_MAIN


def _make_golden_hour_lut():
    """Warm golden-hour negative 3D LUT saved onto simulated SD1:/LUTS/."""
    def fn(r, g, b):
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        r1 = min(1.0, r * 1.07 + 0.03 * luma + 0.015)
        g1 = min(1.0, g * 1.02 + 0.01 * luma + 0.01)
        b1 = min(1.0, b * 0.86 + 0.02 * (1.0 - luma))
        return (r1, g1, b1)
    return make_3d_lut("Golden Hour", fn, size=17)


def main() -> None:
    sd_luts = Path("work/virtual_m11_demo/LUTS")
    sd_luts.mkdir(parents=True, exist_ok=True)
    for stale in sd_luts.glob("*.cube"):
        stale.unlink()
    _make_golden_hour_lut().save(sd_luts / "golden_hour.cube")

    fw = Firmware("firmware/LEICA_M11_2.6.4.FW")
    cam = VirtualM11(fw, lut_dir=sd_luts, decode_jpeg=True)
    cam.set_scene_chart()

    print("Loaded menu profiles (SD1 LUTs + built-ins):",
          [(p.label, p.badge) for p in cam.menu.profiles], flush=True)

    # Sequence:
    # - open FILM SIMULATION menu (Golden Hour from SD1 is Row 1 ACTIVE!)
    # - wait for GUI_FLUSH_FB, capture LCD with Golden Hour + shoot photo #1
    # - tap BOE touchscreen (540, 260) via TouchComm IRQ 95
    # - Joystick Down x2 -> Street Print + Center -> activate Street Print
    # - wait for GUI_FLUSH_FB, capture LCD with Street Print + shoot photo #2
    steps = [
        ("open", None),
        ("snap_gold", None),
        ("touch_down", None),
        ("touch_up", None),
        ("down", None),
        ("down", None),
        ("center", None),
        ("snap_neg", None),
    ]
    idx = [0]
    wait_flush = [0]
    min_time = [46_000_000]
    last_flushed_screen = [None]

    def _on_flush_screen(mach):
        last_flushed_screen[0] = mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0]

    cam.main.on(GUI_FLUSH_FB, _on_flush_screen, "virtual_m11_flush_screen")

    def _driver(mach):
        if idx[0] >= len(steps):
            return
        if mach.time < min_time[0]:
            return
        act, _ = steps[idx[0]]
        pmc_uart = mach.models.get("pmc_uart")
        if act in ("open", "down", "center") and (not pmc_uart or not (pmc_uart.registers.get(1, 0) & 0x10) or pmc_uart.rx[0]):
            return
        if act in ("down", "center", "snap_gold", "snap_neg") and (
            cam.osd_flushes < wait_flush[0] or cam._osd_dirty or (pmc_uart and pmc_uart.rx[0])
        ):
            return
        if act in ("snap_gold", "snap_neg") and (
            mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] != SCREEN_MENU_MAIN
            or last_flushed_screen[0] != SCREEN_MENU_MAIN
        ):
            return
        idx[0] += 1
        if act == "open":
            print(f"[{mach.time:,}] open FILM SIMULATION menu", flush=True)
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.open_menu()
        elif act == "snap_gold":
            lcd = cam.capture_screen("work/virtual_m11_golden_hour_lcd.png")
            photo = cam.shutter_release("work/virtual_m11_demo/sd1")
            print(f"[{mach.time:,}] saved LCD={lcd}  DCIM photo={photo}", flush=True)
            min_time[0] = mach.time + 2_000_000
        elif act == "touch_down":
            print(f"[{mach.time:,}] BOE TD4320 touch down (540, 260)", flush=True)
            cam.touch(540, 260, pressed=True)
            min_time[0] = mach.time + 1_000_000
        elif act == "touch_up":
            print(f"[{mach.time:,}] BOE TD4320 touch release (540, 260)", flush=True)
            cam.touch(540, 260, pressed=False)
            min_time[0] = mach.time + 2_000_000
        elif act == "down":
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.press_key("K_Joystick_Down_Push")
            min_time[0] = mach.time + 500_000
        elif act == "center":
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.press_key("K_Joystick_Center_Push")
            min_time[0] = mach.time + 500_000
        elif act == "snap_neg":
            lcd = cam.capture_screen("work/virtual_m11_street_print_lcd.png")
            photo = cam.shutter_release("work/virtual_m11_demo/sd1")
            print(f"[{mach.time:,}] saved LCD={lcd}  DCIM photo={photo}", flush=True)

    cam.main.add_ticker(_driver)
    stopped, res = cam.rig.run(max_instructions=140_000_000)
    assert idx[0] == len(steps), f"completed only {idx[0]}/{len(steps)} steps"
    print(f"DONE: {stopped.name} {res.reason} time={cam.main.time:,}", flush=True)
    print(f"GIC IRQs: {sorted(cam.main.models['gic'].raised.items())}", flush=True)
    print(f"JpegCodec: starts={cam.jpeg.starts}, decoded_frames={cam.jpeg.decoded_frames}, last={cam.jpeg.last_decode}", flush=True)
    print(f"ProSen VD count: {cam.pro_sen.vd_count}", flush=True)
    print(f"DCIM photos saved: {[str(p) for p in cam.shots_saved]}", flush=True)
    # If JpegCodec decoded a live welcome_video frame into guest RAM, dump it straight from DISP!
    if cam.jpeg.decoded_frames > 0 and cam.jpeg.last_decode is not None:
        _, y_addr, c_addr, w, h = cam.jpeg.last_decode
        cam.disp.registers[0x4210] = y_addr
        cam.disp.registers[0x4220] = c_addr
        cam.disp.registers[0x4240] = w
        cam.disp.registers[0x4250] = w
        cam.disp.registers[0x4208] = ((h - 2) << 16) | (w - 2)
        cam.disp.save_composite_png("work/virtual_m11_live_jdsjpg.png", width=1080, height=720,
                                    lut=False, osd_address=0)
        print("Saved live guest-decoded JDSJPG frame -> work/virtual_m11_live_jdsjpg.png", flush=True)


if __name__ == "__main__":
    main()
