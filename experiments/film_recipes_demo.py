# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Film recipe demo inside VirtualM11 (native Menu_Image_Properties + SD1:/RECIPES).

Run with::

    .venv/bin/python experiments/film_recipes_demo.py

Demonstrates:
1. Saving film JSON recipes (``Soft Portrait``, ``Warm Street``,
   ``Tungsten Night``, ``Pushed Mono``) onto ``SD1:/RECIPES/*.json`` and
   baking each recipe's WB shift + Highlight/Shadow curve + Color into a
   17x17x17 3D LUT + native M11 ``img/data/r2y.bin`` ISP curves.
2. Displaying and cycling the recipes natively inside Leica M11's
   ``Menu_Image_Properties`` (screen #35) while leaving ``Menu_Main`` stock.
3. Capturing live LCD + full-res DCIM shots with Color Chrome, Color Chrome FX
   Blue, and Small/Large procedural film grain.
"""
from __future__ import annotations

from pathlib import Path

from m11lab.camera import VirtualM11
from m11lab.firmware import Firmware
from m11lab.lut import BUILTIN_RECIPES
from m11lab.menu import GUI_ACTIVE_SCREEN_VA, GUI_FLUSH_FB, SCREEN_MENU_IMAGE_PROPERTIES


def main() -> None:
    recipe_dir = Path("work/film_recipes_demo/RECIPES")
    recipe_dir.mkdir(parents=True, exist_ok=True)
    for stale in recipe_dir.glob("*.json"):
        stale.unlink()
    expected_recipes = list(BUILTIN_RECIPES[:4])
    for idx_rcp, rcp in enumerate(expected_recipes, 1):
        slug = rcp.name.lower().replace("-", "_").replace(" ", "_")
        rcp.save(recipe_dir / f"{idx_rcp:02d}_{slug}.json")

    fw = Firmware("firmware/LEICA_M11_2.6.4.FW")
    cam = VirtualM11(fw, recipe_dir=recipe_dir, menu_mode="image_properties")
    cam.set_scene_chart()

    print("Loaded film SD1 recipes:", [(p.label, p.badge, p.grain_size) for p in cam.menu.profiles[:5]], flush=True)

    steps = [
        ("open", None, None),
        ("snap", "work/recipe_soft_portrait_lcd.png", expected_recipes[0].name),
        ("key", "K_Joystick_Right_Push", None),  # -> Warm Street
        ("snap", "work/recipe_warm_street_lcd.png", expected_recipes[1].name),
        ("key", "K_Joystick_Right_Push", None),  # -> Tungsten Night
        ("snap", "work/recipe_tungsten_night_lcd.png", expected_recipes[2].name),
        ("key", "K_Joystick_Right_Push", None),  # -> Pushed Mono (Fine Mono+R)
        ("snap", "work/recipe_pushed_mono_lcd.png", expected_recipes[3].name),
    ]
    idx = [0]
    wait_flush = [0]
    min_time = [46_000_000]
    last_flushed_screen = [None]

    def _on_flush_screen(mach):
        last_flushed_screen[0] = mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0]

    cam.main.on(GUI_FLUSH_FB, _on_flush_screen, "film_recipes_flush_screen")

    def _driver(mach):
        if idx[0] >= len(steps):
            return
        if mach.time < min_time[0]:
            return
        act, arg, expected_label = steps[idx[0]]
        u = mach.models.get("pmc_uart")
        if act in ("open", "key") and (not u or not (u.registers.get(1, 0) & 0x10) or u.rx[0]):
            return
        if act in ("key", "snap") and (
            cam.osd_flushes < wait_flush[0] or cam._osd_dirty or (u and u.rx[0])
        ):
            return
        if act == "snap" and (
            mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] != SCREEN_MENU_IMAGE_PROPERTIES
            or last_flushed_screen[0] != SCREEN_MENU_IMAGE_PROPERTIES
        ):
            return
        idx[0] += 1
        if act == "open":
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.open_menu()
            print(f"[{mach.time:,}] Opened native Menu_Image_Properties (active={cam.menu.active_profile.label})", flush=True)
        elif act == "key":
            last_flushed_screen[0] = None
            wait_flush[0] = cam.osd_flushes + 1
            cam.press_key(arg)
            min_time[0] = mach.time + 500_000
            print(f"[{mach.time:,}] Queued key {arg}", flush=True)
        elif act == "snap":
            assert cam.menu.active_profile.label == expected_label[:18], (
                f"expected {expected_label!r}, got {cam.menu.active_profile.label!r}"
            )
            lcd = cam.capture_screen(arg)
            photo = cam.shutter_release("work/film_recipes_demo/sd1")
            print(f"[{mach.time:,}] Saved LCD={lcd}  DCIM={photo} ({cam.menu.active_profile.label})", flush=True)

    cam.main.add_ticker(_driver)
    cam.rig.run(max_instructions=150_000_000)
    assert idx[0] == len(steps), f"completed only {idx[0]}/{len(steps)} steps"


if __name__ == "__main__":
    main()
