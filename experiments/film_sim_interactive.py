# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Experiment: interactive joystick-driven Film Simulation LUT menu + native r2y.bin patch.

Run with::

    .venv/bin/m11lab boot firmware/LEICA_M11_2.6.4.FW --controller --bootloader \
        --instructions 125000000 --script experiments/film_sim_interactive.py

Demonstrates:
1. Decoding and patching Leica's real ``img/data/r2y.bin`` (``R2YS``) native
   Tone Control LUT & saturation table inside virtual eMMC.
2. Displaying a custom ``FILM SIMULATION`` menu rendered by M11's NEBULA GUI.
3. Driving live joystick navigation (``K_Joystick_Down_Push``,
   ``K_Joystick_Center_Push``) over PMC UART to move the selection bar and
   switch the live 3D ``.cube`` LUT + Color Chrome + procedural Film Grain
   on the DISP pipeline, saving composite PNGs for each selected film stock
   (``Muted Slide``, ``Street Print``, ``Fine Mono``) to ``work/``.
"""
from __future__ import annotations

from pathlib import Path

from m11lab.lut import generate_test_chart_nv12, preset_lut
from m11lab.menu import InteractiveLutMenu


def setup(machine, firmware) -> None:
    out_dir = Path("work")
    out_dir.mkdir(exist_ok=True)

    # 1. Patch native img/data/r2y.bin (gentle filmic toe lift on contrast=0)
    #    and R2Y_CC0_CM.bin inside virtual eMMC before the RTOS mounts GPP3
    def _patch_r2y(r2y):
        summary = r2y.summary()
        print(f"[film_sim] decoded native r2y.bin: {summary}", flush=True)
        tones = r2y.tone_tables()
        # Slightly deepen lower shadows + smooth highlight rolloff on contrast 0
        c0 = [int(round(v * (0.94 if i < 128 else 1.0))) for i, v in enumerate(tones[0])]
        r2y.set_tone_table(0, c0)
        r2y.set_saturation_scale(0, 0.90)  # Muted Slide-inspired gentle chroma

    emmc = machine.models.get("emmc")
    if emmc is not None:
        emmc.populate_from_firmware(firmware, lut=preset_lut("muted_slide", size=17),
                                    r2y_patch=_patch_r2y)

    # 2. Seed DISP Block 1 NV12 layer with our ColorChecker + gradient chart
    #    and refresh it on every ProSen VD pulse + capture (RTOS img_manager
    #    clears NV12 buffers during liveview startup).
    disp = machine.models["disp"]
    y_buf, uv_buf = generate_test_chart_nv12(1536, 1024)

    def _seed_scene() -> None:
        machine.write(0x95400000, y_buf)
        machine.write(0x95580000, uv_buf)
        disp.registers[0x4210] = 0x95400000
        disp.registers[0x4220] = 0x95580000
        disp.registers[0x4240] = 1536
        disp.registers[0x4250] = 1536
        disp.registers[0x4208] = ((1024 - 2) << 16) | (1536 - 2)

    _seed_scene()
    pro_sen = machine.models.get("pro_sen")
    if pro_sen is not None:
        pro_sen.on_vd = lambda _ps: _seed_scene()

    # 3. Install interactive joystick-driven Film Simulation menu
    nav = InteractiveLutMenu(machine, headline="FILM SIMULATION")
    nav.install()

    # Scripted joystick sequence:
    # - t=46M: open menu (Muted Slide active, cursor=0) -> capture step 0
    # - t=54M: Down (cursor=1 Street Print) + Center (activate Street Print!) -> capture step 1
    # - t=98M: Down x3 (cursor=4 Fine Mono) + Center (activate Fine Mono + Grain!) -> capture step 2
    actions = [
        (46_000_000, "show", None),
        (54_000_000, "key", "K_Joystick_Down_Push"),
        (56_500_000, "key", "K_Joystick_Center_Push"),
        (98_000_000, "key", "K_Joystick_Down_Push"),
        (100_000_000, "key", "K_Joystick_Down_Push"),
        (102_000_000, "key", "K_Joystick_Down_Push"),
        (104_000_000, "key", "K_Joystick_Center_Push"),
    ]
    act_idx = [0]
    last_captured = [(-1, -1)]  # (cursor, active)

    def _ticker(mach):
        pmc_uart = mach.models.get("pmc_uart")
        if act_idx[0] >= len(actions) or not pmc_uart or not (pmc_uart.registers.get(1, 0) & 0x10):
            return
        t, kind, arg = actions[act_idx[0]]
        if mach.time < t or pmc_uart.rx[0]:
            return
        act_idx[0] += 1
        if kind == "show":
            print(f"[film_sim t={mach.time:,}] open FILM SIMULATION menu", flush=True)
            nav.show()
        elif kind == "key":
            print(f"[film_sim t={mach.time:,}] press {arg}", flush=True)
            nav.send_key(arg)

    def _on_flush(mach):
        if act_idx[0] == 0:
            return
        state = (nav.cursor, nav.active)
        if state == last_captured[0]:
            return
        back = mach.read_u32(0x4331B490)
        w = mach.read_u32(0x4331B49C)
        h = mach.read_u32(0x4331B4A0)
        if not (back and w and h):
            return
        buf = mach.read(back, w * h * 2)
        if not any(buf):
            return
        # Only snapshot when active look matches cursor (clean post-select states)
        if nav.cursor != nav.active:
            return
        last_captured[0] = state
        _seed_scene()
        prof = nav.active_profile
        out_png = out_dir / f"m11_filmsim_{prof.preset_key}.png"
        disp.save_composite_png(
            out_png, width=1080, height=720,
            osd_address=back, osd_stride=w * 2, osd_fmt="rgba4444",
            color_chrome=prof.color_chrome,
            color_chrome_blue=prof.color_chrome_blue,
            grain=prof.grain,
            grain_size=prof.grain_size,
            contrast=prof.contrast,
        )
        print(
            f"[film_sim t={mach.time:,}] captured {prof.label} "
            f"(cc={prof.color_chrome}, ccb={prof.color_chrome_blue}, "
            f"grain={prof.grain}/{prof.grain_size}, contrast={prof.contrast}) -> {out_png}",
            flush=True,
        )

    machine.add_ticker(_ticker)
    machine.on(0x41102FB0, _on_flush, "capture_interactive_film_sim")
