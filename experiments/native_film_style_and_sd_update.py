# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Live M11 simulation: native Menu_Image_Properties SD .cube LUTs + SD1 Menu_Firmware update.

Run with::

    .venv/bin/python experiments/native_film_style_and_sd_update.py

Demonstrates both workflows cleanly inside ``m11lab`` against unmodified
``firmware/LEICA_M11_2.6.4.FW``:
1. Native ``Menu_Image_Properties`` (screen #35) populated with SD1 ``.cube``
   LUT profiles (``Golden Hour``, ``Muted Slide``, ``Street Print``, ...)
   plus live Contrast / Color Chrome / Film Grain controls while leaving
   ``Menu_Main`` completely untouched.
2. Unmodified stock ``LEICA_M11_2.6.4.FW`` (63.5 MB) staged onto the virtual
   FAT32 SD1 card (zero-copy extent), automatically discovered by the real M11
   RTOS ``hsk_fw_update_if_SDCardReady_CheckForFWFiles``, confirmed on
   ``Menu_Firmware`` (#25), and loaded into SDRAM by
   ``hsk_fw_update_if_StartFirmwareUpdate``.
"""
from __future__ import annotations

from pathlib import Path

from m11lab.camera import VirtualM11
from m11lab.firmware import Firmware
from m11lab.lut import make_3d_lut
from m11lab.menu import (
    GUI_ACTIVE_SCREEN_VA,
    GUI_FLUSH_FB,
    IMG_PROP_HEADLINE_WID,
    SCREEN_MENU_FIRMWARE,
    SCREEN_MENU_IMAGE_PROPERTIES,
    WIDGET_STRIDE,
    WIDGET_TABLE_BASE,
    WIDGET_TEXT_PTR_OFF,
)
from m11lab.updater import attach_fast_updater_hooks


def _read_wid_str(mach, wid: int) -> str:
    ptr = mach.read_u32(WIDGET_TABLE_BASE + wid * WIDGET_STRIDE + WIDGET_TEXT_PTR_OFF)
    if not ptr or not mach.is_mapped(ptr):
        return ""
    raw = mach.read(ptr, 80)
    chars = []
    for i in range(0, len(raw), 4):
        cp = int.from_bytes(raw[i : i + 4], "little")
        if cp == 0:
            break
        chars.append(chr(cp))
    return "".join(chars)


def _make_golden_hour_lut():
    def fn(r, g, b):
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        r1 = min(1.0, r * 1.07 + 0.03 * luma + 0.015)
        g1 = min(1.0, g * 1.02 + 0.01 * luma + 0.01)
        b1 = min(1.0, b * 0.86 + 0.02 * (1.0 - luma))
        return (r1, g1, b1)
    return make_3d_lut("Golden Hour", fn, size=17)


def main() -> None:
    sd_luts = Path("work/native_film_style_demo/LUTS")
    sd_luts.mkdir(parents=True, exist_ok=True)
    for stale in sd_luts.glob("*.cube"):
        stale.unlink()
    _make_golden_hour_lut().save(sd_luts / "golden_hour.cube")

    fw_path = Path("firmware/LEICA_M11_2.6.4.FW")
    fw = Firmware(fw_path)
    cam = VirtualM11(fw, lut_dir=sd_luts, menu_mode="image_properties")
    cam.set_scene_chart()

    # Accelerate MD5 / LZ / 50 ms TOC sleep bottlenecks while running real RTOS updater logic.
    attach_fast_updater_hooks(cam.main, verbose_after_md5=len(fw.image.entries) + 2)

    # Stage unmodified stock LEICA_M11_2.6.4.FW onto virtual FAT32 SD1 root before guest writes.
    cam.stage_sd_file(fw_path.name, fw_path.read_bytes())
    print(f"Virtual SD1 ready: {len(cam.sd1.extents)} file extents "
          f"(includes LUTS/golden_hour.cube + {fw_path.name})", flush=True)

    steps = [
        ("open_img_prop", None),
        ("snap_golden_hour", None),
        ("key", "K_Joystick_Right_Push"),    # -> Muted Slide
        ("key", "K_Joystick_Right_Push"),    # -> Street Print
        ("key", "K_Joystick_Down_Push"),     # focus Contrast
        ("key", "K_Joystick_Right_Push"),    # Contrast -> +1
        ("snap_street_print", None),
        ("check_fw", None),
        ("open_fw_menu", None),
        ("snap_fw_menu", None),
        ("start_fw_update", None),
    ]
    idx = [0]
    wait_flush = [0]
    min_time = [46_000_000]
    last_flushed_screen = [None]

    def _on_flush_screen(mach):
        last_flushed_screen[0] = mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0]

    cam.main.on(GUI_FLUSH_FB, _on_flush_screen, "native_film_style_flush_screen")

    def _driver(mach):
        if idx[0] >= len(steps):
            return
        if mach.time < min_time[0]:
            return
        act, arg = steps[idx[0]]
        pmc_uart = mach.models.get("pmc_uart")
        needs_uart = act in ("open_img_prop", "key", "check_fw", "open_fw_menu", "start_fw_update")
        if needs_uart and (not pmc_uart or not (pmc_uart.registers.get(1, 0) & 0x10) or pmc_uart.rx[0]):
            return
        if act in ("key", "check_fw", "open_fw_menu", "start_fw_update", "snap_golden_hour", "snap_street_print", "snap_fw_menu") and (
            cam.osd_flushes < wait_flush[0] or cam._osd_dirty or (pmc_uart and pmc_uart.rx[0])
        ):
            return
        if act in ("snap_golden_hour", "snap_street_print") and (
            mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] != SCREEN_MENU_IMAGE_PROPERTIES
            or last_flushed_screen[0] != SCREEN_MENU_IMAGE_PROPERTIES
        ):
            return
        if act == "snap_fw_menu" and (
            mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] != SCREEN_MENU_FIRMWARE
            or last_flushed_screen[0] != SCREEN_MENU_FIRMWARE
        ):
            return
        idx[0] += 1
        if act == "open_img_prop":
            print(f"[{mach.time:,}] Open native Menu_Image_Properties (#35)", flush=True)
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.open_menu()
        elif act == "snap_golden_hour":
            headline = _read_wid_str(mach, IMG_PROP_HEADLINE_WID)
            assert headline == "FILM STYLE", f"0x4F1 headline overwritten: {headline!r}"
            p = cam.capture_screen("work/native_film_style_golden_hour.png")
            photo = cam.shutter_release("work/native_film_style_demo/sd1")
            print(
                f"[{mach.time:,}] Captured {p} + photo {photo} "
                f"(profile={cam.menu.active_profile.label} row={cam.menu.focused_row} "
                f"contrast={cam.menu.contrast:+d}, 0x4F1={headline!r})",
                flush=True,
            )
        elif act == "key":
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.press_key(arg)
            min_time[0] = mach.time + 500_000
            print(f"[{mach.time:,}] Queued key {arg}", flush=True)
        elif act == "snap_street_print":
            headline = _read_wid_str(mach, IMG_PROP_HEADLINE_WID)
            assert headline == "FILM STYLE", f"0x4F1 headline overwritten: {headline!r}"
            p = cam.capture_screen("work/native_film_style_street_print.png")
            photo = cam.shutter_release("work/native_film_style_demo/sd1")
            print(
                f"[{mach.time:,}] Captured {p} + photo {photo} "
                f"(profile={cam.menu.active_profile.label} row={cam.menu.focused_row} "
                f"contrast={cam.menu.contrast:+d}, 0x4F1={headline!r})",
                flush=True,
            )
        elif act == "check_fw":
            print(f"[{mach.time:,}] HSK cmd: hsk_fw_update;check_sd_for_fw", flush=True)
            cam.check_sd_firmware()
            min_time[0] = mach.time + 1_500_000
        elif act == "open_fw_menu":
            print(f"[{mach.time:,}] Open native Menu_Firmware (#25)", flush=True)
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.open_firmware_menu()
        elif act == "snap_fw_menu":
            p = cam.capture_screen("work/sd1_menu_firmware_confirm.png")
            print(f"[{mach.time:,}] Captured {p}", flush=True)
        elif act == "start_fw_update":
            print(f"[{mach.time:,}] HSK cmd: hsk_fw_update;update_from_sd;{fw_path.name}", flush=True)
            cam.start_sd_firmware_update(fw_path.name)

    cam.main.add_ticker(_driver)
    cam.rig.run(max_instructions=160_000_000)
    assert idx[0] == len(steps), f"completed only {idx[0]}/{len(steps)} steps"

    print(f"\nSD1 reads={cam.sd1.reads:,} sectors (~{cam.sd1.reads * 512 / (1024 * 1024):.1f} MiB), "
          f"writes={cam.sd1.writes} sectors", flush=True)
    print("=== HSK FW UPD log lines ===", flush=True)
    for line in cam.main.log.text.splitlines():
        if "FW UPD" in line:
            print(" ", line, flush=True)


if __name__ == "__main__":
    main()
