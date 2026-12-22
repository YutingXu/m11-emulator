# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for LUT image pipeline, ProSen VD interrupt, DISP compositing, and MenuCustomizer."""
import struct
import tempfile
import unittest
from pathlib import Path

from m11lab import lut, menu, r2y, soc
from m11lab.machine import Machine


class LutPipelineTests(unittest.TestCase):
    def test_cube_3d_parse_serialize_and_trilinear(self):
        orig = lut.preset_lut("cool_cinema", size=9)
        text = orig.to_text()
        self.assertIn('TITLE "Cool Cinema"', text)
        self.assertIn("LUT_3D_SIZE 9", text)
        parsed = lut.CubeLut.from_text(text)
        self.assertEqual(parsed.size, 9)
        self.assertTrue(parsed.is_3d)
        r1, g1, b1 = orig.apply_rgb(0.37, 0.62, 0.81)
        r2, g2, b2 = parsed.apply_rgb(0.37, 0.62, 0.81)
        self.assertAlmostEqual(r1, r2, places=4)
        self.assertAlmostEqual(g1, g2, places=4)
        self.assertAlmostEqual(b1, b2, places=4)

    def test_cube_1d_invert_and_apply_rgba(self):
        cube_text = "\n".join([
            'TITLE "Invert 1D"',
            "LUT_1D_SIZE 2",
            "1.0 1.0 1.0",
            "0.0 0.0 0.0",
        ])
        inv = lut.CubeLut.from_text(cube_text)
        self.assertFalse(inv.is_3d)
        rgba = bytes((255, 0, 128, 200))
        out = inv.apply_rgba(rgba)
        self.assertEqual(out[0], 0)
        self.assertEqual(out[1], 255)
        self.assertIn(out[2], (127, 128))
        self.assertEqual(out[3], 200)  # alpha preserved

    def test_monochrome_preset_desaturates(self):
        mono = lut.preset_lut("silver_mono", size=9)
        r, g, b = mono.apply_rgb(0.9, 0.2, 0.1)
        self.assertLess(abs(r - g), 0.04)
        self.assertLess(abs(g - b), 0.04)

    def test_r2y_cc_matrix_roundtrip_and_lut_composition(self):
        # Build synthetic 132-byte identity R2Y_CC0_CM.bin (3 blocks)
        ident = [4096, 0, 0, 0, 4096, 0, 0, 0, 4096, 12, 6500]
        raw = struct.pack("<33i", *(ident * 3))
        blocks = lut.parse_r2y_cc_matrix(raw)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0].kelvin, 6500)
        self.assertEqual(lut.build_r2y_cc_matrix(blocks), raw)
        # Applying Silver Mono collapses rows toward luminance weights
        patched = lut.apply_lut_to_r2y_cc_matrix(raw, lut.preset_lut("silver_mono", size=9))
        self.assertEqual(len(patched), 132)
        pblocks = lut.parse_r2y_cc_matrix(patched)
        self.assertGreater(pblocks[0].matrix[0][1], 0.3)  # G contributes to R in B&W

    def test_disp_rgba4444_and_composite_nv12_with_lut(self):
        m = Machine(cores=1)
        m.map_ram(0x45500000, 0x10000)
        m.map_ram(0x95400000, 0x20000)
        disp = m.add_device(soc.Disp(m))
        # Seed a small 16x16 NV12 chart at 0x95400000 / 0x95410000
        y_buf, uv_buf = lut.generate_test_chart_nv12(16, 16)
        m.write(0x95400000, y_buf)
        m.write(0x95410000, uv_buf)
        disp.registers[0x4210] = 0x95400000
        disp.registers[0x4220] = 0x95410000
        disp.registers[0x4240] = 16
        disp.registers[0x4250] = 16
        disp.registers[0x4208] = ((16 - 2) << 16) | (16 - 2)
        # Seed a 16x16 RGBA4444 OSD with pixel (0,0) = opaque Leica red (0xF00F), rest transparent
        osd = bytearray(16 * 16 * 2)
        struct.pack_into("<H", osd, 0, menu.rgba4444(255, 0, 0, 255))
        m.write(0x45500000, bytes(osd))
        disp.registers[0x7440] = 0x45500000
        disp.registers[0x7500] = 32

        comp = disp.capture_composite_rgba(16, 16, lut=lut.preset_lut("silver_mono", size=5))
        # Pixel (0,0) is the OSD overlay -> stays bright Leica Red even under B&W image LUT!
        self.assertEqual(comp[:4], bytes((255, 0, 0, 255)))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "comp.png"
            png = disp.save_composite_png(p, 16, 16, lut=lut.preset_lut("warm_classic", size=5))
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(p.exists())


class ProSenAndMenuTests(unittest.TestCase):
    def test_pro_sen_vd_pulse_and_w1c_clear(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        sen = m.add_device(soc.ProSen(m, gic, vd_period=100))
        sen.write(0x40, 4, 0x01)      # enable VD bit 0
        sen.pulse_vd()
        self.assertEqual(sen.vd_count, 1)
        self.assertEqual(sen.read(0x48, 4), 0x01)
        self.assertIn(sen.IRQ, gic.level)
        sen.write(0x48, 4, 0x01)      # W1C clear
        self.assertEqual(sen.read(0x48, 4), 0)
        self.assertNotIn(sen.IRQ, gic.level)

    def test_menu_customizer_sync_and_utf32_patch(self):
        m = Machine(cores=1)
        m.map_ram(0x416D8000, 0x1000)
        m.map_ram(0x42168000, 0x1000)
        m.map_ram(0x45F00000, 0x4000)
        # Seed a UTF-32LE string in the table and verify safe in-place patching
        m.write(0x416D8020, menu.encode_utf32le("Film Style"))
        counts = menu.patch_ui_strings(m, {"Film Style": "Leica LUTs"},
                                       start=0x416D8000, end=0x416D9000)
        self.assertEqual(counts, {"Film Style": 1})
        self.assertEqual(m.read(0x416D8020, 44), menu.encode_utf32le("Leica LUTs"))
        with self.assertRaises(ValueError):
            menu.patch_ui_strings(m, {"Film Style": "Way Too Long Name"},
                                  start=0x416D8000, end=0x416D9000)

        custom = menu.MenuCustomizer(
            m,
            headline="FILM LOOKS (LUT)",
            entries=menu.lut_menu_entries("Cool Cinema"),
            theme=menu.MenuTheme(accent=0xFC0F),
        )
        custom.install()
        self.assertEqual(m.read(menu.PALETTE_ACCENT_VA, 2), (0xFC0F).to_bytes(2, "little"))
        self.assertTrue(m.read(custom._headline_va, 72).startswith(menu.encode_utf32le("FILM LOOKS (LUT)")))
        self.assertEqual(len(custom._label_vas), 6)

    def test_film_simulation_presets_and_effects(self):
        for name in ("muted_slide", "street_print", "vivid_slide", "flat_cinema", "fine_mono", "standard_slide"):
            c = lut.preset_lut(name, size=5)
            r, g, b = c.apply_rgb(0.8, 0.3, 0.2)
            self.assertTrue(0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0)
        # Fine Mono must be achromatic
        ar, ag, ab = lut.preset_lut("fine_mono", size=5).apply_rgb(0.9, 0.2, 0.1)
        self.assertAlmostEqual(ar, ag, places=5)
        self.assertAlmostEqual(ag, ab, places=5)
        # Color Chrome darkens saturated red more than neutral grey
        sat_px = bytes((240, 20, 20, 255))
        grey_px = bytes((128, 128, 128, 255))
        sat_cc = lut.apply_film_effects(sat_px, 1, 1, color_chrome=1.0)
        grey_cc = lut.apply_film_effects(grey_px, 1, 1, color_chrome=1.0)
        self.assertLess(sat_cc[0], sat_px[0] - 30)
        self.assertEqual(grey_cc[:3], grey_px[:3])
        # Grain is deterministic and leaves pure black untouched
        mid = bytes((128, 128, 128, 255)) * 16
        g1 = lut.apply_film_effects(mid, 4, 4, grain=0.8, seed=7)
        g2 = lut.apply_film_effects(mid, 4, 4, grain=0.8, seed=7)
        self.assertEqual(g1, g2)
        self.assertNotEqual(g1, mid)
        black = bytes((0, 0, 0, 255)) * 4
        self.assertEqual(lut.apply_film_effects(black, 2, 2, grain=1.0), black)

    def test_r2y_synthetic_parse_and_patch(self):
        # Build a minimal valid R2YS file with YC matrix (pid=24), gamma (pid=20),
        # tone table (type=1026, pid=6, contrast=0), and saturation table (type=518, pid=42, sat=0)
        yc = struct.pack("<9h", 77, 150, 29, -43, -85, 128, 128, -107, -21)
        gamma = struct.pack("<256H", *(i * 4 for i in range(256)))
        tone = struct.pack("<1024H", *([4096] * 1024))
        sat = struct.pack("<22H", 1, 8, 0, *([500] * 19))
        # Index: 4 records at 0x50
        # rec 0: type=2, len=20, data=yc
        # rec 1: type=2, len=20, data=gamma
        # rec 2: type=1026, len=24 (1 cond: 0), data=tone
        # rec 3: type=518, len=32 (3 conds: 0, 200000, 0), data=sat
        data_start = 0x50 + 20 + 20 + 24 + 32
        off_yc = data_start
        off_gamma = off_yc + len(yc)
        off_tone = off_gamma + len(gamma)
        off_sat = off_tone + len(tone)
        total = off_sat + len(sat)
        hdr = bytearray(0x50)
        hdr[0:4] = b"R2YS"
        struct.pack_into("<I", hdr, 4, total)
        hdr[8:24] = b"img/data/r2y.bin"
        struct.pack_into("<4I", hdr, 0x40, 0, 1, 8, 4)
        idx = (
            struct.pack("<5I", 2, 20, len(yc), off_yc, 24)
            + struct.pack("<5I", 2, 20, len(gamma), off_gamma, 20)
            + struct.pack("<5Ii", 1026, 24, len(tone), off_tone, 6, 0)
            + struct.pack("<5I3i", 518, 32, len(sat), off_sat, 42, 0, 200000, 0)
        )
        raw = bytes(hdr) + idx + yc + gamma + tone + sat
        parsed = r2y.R2yFile.parse(raw)
        self.assertEqual(parsed.to_bytes(), raw)
        self.assertEqual(parsed.yc_matrix()[0], [77, 150, 29])
        self.assertEqual(len(parsed.gamma_lut()), 256)
        self.assertEqual(parsed.tone_tables()[0][0], 4096)
        parsed.set_tone_table(0, [2048] * 1024)
        parsed.set_saturation_scale(0, 0.5)
        reparsed = r2y.R2yFile.parse(parsed.to_bytes())
        self.assertEqual(reparsed.tone_tables()[0][0], 2048)
        self.assertEqual(reparsed.saturation_tables()[0][3], 250)

    def test_interactive_lut_menu_navigation(self):
        m = Machine(cores=1)
        m.map_ram(0x42168000, 0x1000)
        m.map_ram(0x45F00000, 0x4000)
        disp = m.add_device(soc.Disp(m))
        m.models = {"disp": disp}
        nav = menu.InteractiveLutMenu(m, lut_size=5)
        nav.install()
        self.assertEqual(nav.active_profile.preset_key, "muted_slide")
        self.assertEqual(disp.lut.title, "Muted Slide")
        nav.handle_key("K_Joystick_Down_Push")
        self.assertEqual(nav.cursor, 1)
        self.assertEqual(nav.active, 0)  # not confirmed yet
        nav.handle_key("K_Joystick_Center_Push")
        self.assertEqual(nav.active, 1)
        self.assertEqual(nav.active_profile.preset_key, "street_print")
        self.assertEqual(disp.lut.title, "Street Print")
        nav.handle_key("K_Joystick_Up_Push")
        self.assertEqual(nav.cursor, 0)

    def test_film_presets_recipes_and_effects(self):
        import tempfile
        from pathlib import Path

        # Verify all new film presets compile cleanly
        for key in (
            "amber_print", "true_color", "soft_slide", "bleach_bypass",
            "fine_mono_r", "fine_mono_ye", "fine_mono_g",
        ):
            cube = lut.preset_lut(key, size=5)
            self.assertEqual(cube.size, 5)
            r, g, b = cube.apply_rgb(0.6, 0.4, 0.8)
            self.assertTrue(0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0)
            if key.startswith("fine_mono"):
                self.assertAlmostEqual(r, g, places=5)
                self.assertAlmostEqual(g, b, places=5)

        # Fine Mono+R should darken pure blue skies more than Fine Mono+G
        r_blue = lut.preset_lut("fine_mono_r", size=5).apply_rgb(0.1, 0.2, 0.9)[0]
        g_blue = lut.preset_lut("fine_mono_g", size=5).apply_rgb(0.1, 0.2, 0.9)[0]
        self.assertLess(r_blue, g_blue)

        # Recipe JSON roundtrip + compile_lut + Color Chrome FX Blue + Large Grain
        rcp = lut.BUILTIN_RECIPES[1]  # Warm Street
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "warm_street.json"
            rcp.save(p)
            loaded = lut.FilmRecipe.load(p)
            self.assertEqual(loaded, rcp)
        compiled = rcp.compile_lut(size=5)
        self.assertEqual(compiled.title, rcp.name)

        # Color Chrome FX Blue darkens saturated blue without altering pure red
        blue_px = bytes((20, 40, 240, 255)) * 4
        red_px = bytes((240, 40, 20, 255)) * 4
        b_out = lut.apply_film_effects(blue_px, 2, 2, color_chrome_blue=1.0)
        r_out = lut.apply_film_effects(red_px, 2, 2, color_chrome_blue=1.0)
        self.assertLess(b_out[2], 240)
        self.assertEqual(r_out[:3], red_px[:3])

        # Large grain applies identical noise delta across 2x2 pixel blocks
        mid_grey = bytes((128, 128, 128, 255)) * 4
        g_large = lut.apply_film_effects(mid_grey, 2, 2, grain=1.0, grain_size="large", seed=7)
        self.assertEqual(g_large[0:4], g_large[4:8])
        self.assertEqual(g_large[0:4], g_large[8:12])

    def test_patch_ui_strings_validation_boundaries_and_non_transitive(self):
        m = Machine(cores=1)
        m.map_ram(0x416D8000, 0x2000)
        self.assertEqual(menu.UI_STRING_TABLE_END, 0x41734DC4)

        with self.assertRaises(ValueError):
            menu.patch_ui_strings(m, {"": "nope"}, start=0x416D8000, end=0x416D9000)
        with self.assertRaises(ValueError):
            menu.patch_ui_strings(m, {"Film": "Clip"}, start=0x416D8002, end=0x416D9000)

        # Suffix "Style" inside "Film Style" must not be matched because no NUL precedes it
        m.write(0x416D8020, menu.encode_utf32le("Film Style"))
        # Non-transitive test: "Alpha" -> "Bravo" and "Bravo" -> "Delta"
        m.write(0x416D8100, menu.encode_utf32le("Alpha"))
        m.write(0x416D8140, menu.encode_utf32le("Bravo"))
        counts = menu.patch_ui_strings(
            m,
            {"Style": "Looks", "Alpha": "Bravo", "Bravo": "Delta"},
            start=0x416D8000,
            end=0x416D9000,
        )
        self.assertEqual(counts, {"Style": 0, "Alpha": 1, "Bravo": 1})
        self.assertEqual(m.read(0x416D8020, 44), menu.encode_utf32le("Film Style"))
        self.assertEqual(m.read(0x416D8100, 24), menu.encode_utf32le("Bravo"))
        self.assertEqual(m.read(0x416D8140, 24), menu.encode_utf32le("Delta"))

    def test_menu_customizer_ping_pong_dirty_flags_and_arm_hooks(self):
        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x05000000, "ddr")
        # Install tiny ARM function epilogues (`bx lr`) at hooked GUI addresses
        for addr in (
            menu.HSK_CMD_ENABLED_CHECK,
            menu.GUI_SET_TEXT,
            menu.GUI_SET_TEXT_PRINTF,
            menu.MENU_ROW_STATE_DISPATCH,
            menu.GUI_FLUSH_FB,
        ):
            m.write_u32(addr, 0xE12FFF1E)  # bx lr

        # Observe final r1/r3 passed to firmware body after MenuCustomizer hooks run
        seen_text: list[tuple[int, int]] = []
        seen_rows: list[int] = []

        custom = menu.MenuCustomizer(
            m,
            headline="LOOK 50%",
            entries=[
                menu.MenuEntry("A" * 40, "B" * 25, "selected"),
                menu.MenuEntry("Item 100%", "50%", "normal"),
            ],
        )
        custom.install()

        # Verify ping-pong banks, padding to 6 rows, capacity clamping, and dirty/redraw flags
        va0 = custom._headline_va
        self.assertEqual(va0, menu.DEFAULT_STRING_POOL)
        self.assertEqual(len(custom._label_vas), 6)
        self.assertEqual(len(custom._value_vas), 6)
        # Headline is not printf-formatted, so "%" must not be doubled
        self.assertEqual(m.read(va0, 36), menu.encode_utf32le("LOOK 50%"))
        # Clamped to 30 / 20 chars and "%" escaped for printf rows
        self.assertEqual(m.read(custom._label_vas[0], 124), menu.encode_utf32le("A" * 30))
        self.assertEqual(m.read(custom._value_vas[0], 84), menu.encode_utf32le("B" * 20))
        self.assertEqual(m.read(custom._label_vas[1], 44), menu.encode_utf32le("Item 100%%"))
        self.assertEqual(m.read(custom._value_vas[1], 20), menu.encode_utf32le("50%%"))
        # Unused rows 2..5 hold empty strings so stock "Entry N" never leaks
        for idx in range(2, 6):
            self.assertEqual(m.read(custom._label_vas[idx], 4), b"\x00\x00\x00\x00")
            self.assertEqual(m.read(custom._value_vas[idx], 4), b"\x00\x00\x00\x00")

        # Dirty flags on 0x4DB and 0x3CC..0x40A plus GUI_REDRAW_FLAG_VA
        self.assertEqual(m.read(menu.GUI_REDRAW_FLAG_VA, 1), b"\x01")
        for wid in (menu.MENU_MAIN_HEADLINE_WID,) + tuple(w for pair in menu.MENU_MAIN_ROW_WIDS for w in pair):
            self.assertEqual(m.read(menu.WIDGET_TABLE_BASE + wid * menu.WIDGET_STRIDE + menu.WIDGET_DIRTY_OFF, 1), b"\x01")

        # Update must ping-pong to bank 1 and back to bank 0
        custom.update(headline="LOOK 2")
        va1 = custom._headline_va
        self.assertEqual(va1, menu.DEFAULT_STRING_POOL + 0x2000)
        self.assertNotEqual(va0, va1)
        custom.update(headline="LOOK 3")
        self.assertEqual(custom._headline_va, menu.DEFAULT_STRING_POOL)

        # Attach observer hooks after customizer hooks to inspect post-hook ARM registers
        m.on(menu.GUI_SET_TEXT, lambda mach: seen_text.append(("head", mach.reg("r1"))))
        m.on(menu.GUI_SET_TEXT_PRINTF, lambda mach: seen_text.append(("printf", mach.reg("r1"))))
        m.on(menu.MENU_ROW_STATE_DISPATCH, lambda mach: seen_rows.append(mach.reg("r3")))

        # When Menu_Firmware (#25) is active, MenuCustomizer must NOT rewrite headline/rows
        m.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_FIRMWARE]))
        m.call(menu.GUI_SET_TEXT, menu.MENU_MAIN_HEADLINE_WID, menu.STR_HEADLINE_VA)
        m.call(menu.GUI_SET_TEXT_PRINTF, 0x3CC, menu.STR_ENTRY_FMT_VA, 1)
        m.call(menu.MENU_ROW_STATE_DISPATCH, 0, 0, 0, 0)
        self.assertEqual(seen_text, [("head", menu.STR_HEADLINE_VA), ("printf", menu.STR_ENTRY_FMT_VA)])
        self.assertEqual(seen_rows, [0])
        seen_text.clear()
        seen_rows.clear()

        # When Menu_Main (#5) is active, MenuCustomizer rewrites headline, rows, and row states
        m.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_MAIN]))
        m.call(menu.GUI_SET_TEXT, menu.MENU_MAIN_HEADLINE_WID, menu.STR_HEADLINE_VA)
        m.call(menu.GUI_SET_TEXT_PRINTF, 0x3CC, menu.STR_ENTRY_FMT_VA, 1)
        m.call(menu.GUI_SET_TEXT_PRINTF, 0x3E4, menu.STR_ENTRY_FMT_VA, 3)  # unused row 2 -> ""
        for row_idx in range(6):
            m.call(menu.MENU_ROW_STATE_DISPATCH, 0, 0, 0, row_idx)
        m.call(menu.GUI_FLUSH_FB)

        self.assertEqual(seen_text[0], ("head", custom._headline_va))
        self.assertEqual(seen_text[1], ("printf", custom._label_vas[0]))
        self.assertEqual(seen_text[2], ("printf", custom._label_vas[2]))
        self.assertEqual(seen_rows, [1, 0, 0, 0, 0, 0])
        self.assertEqual(custom.flushes, 1)

    def test_interactive_and_image_props_screen_gating_suppression_and_protection(self):
        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x05000000, "ddr")
        disp = m.add_device(soc.Disp(m))
        uarts = m.add_device(soc.UsioUarts())
        m.models = {"disp": disp, "pmc_uart": uarts}

        with self.assertRaises(ValueError):
            menu.InteractiveLutMenu(m, profiles=[])
        with self.assertRaises(ValueError):
            menu.ImagePropertiesLutMenu(m, profiles=[])

        # Stock SYS_KEY_EVENT stub returns 99 unless suppressed by mach.ret(0)
        m.write(menu.SYS_KEY_EVENT, struct.pack("<2I", 0xE3A00063, 0xE12FFF1E))  # mov r0,#99; bx lr
        m.write_u32(menu.GUI_SET_TEXT, 0xE12FFF1E)
        m.write_u32(menu.IMG_PROP_UPDATE_HANDLER, 0xE12FFF1E)

        key_va = 0x45F30000
        m.write(key_va, b"K_Joystick_Down_Push;\x00")
        other_key_va = 0x45F30100
        m.write(other_key_va, b"K_Menu_Push;\x00")

        # 1. InteractiveLutMenu screen gating (screen 5) + ret(0) suppression
        nav = menu.InteractiveLutMenu(m, lut_size=5)
        nav.install()
        m.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([0]))  # LiveView, NOT Menu_Main
        rc, _ = m.call(menu.SYS_KEY_EVENT, key_va)
        self.assertEqual(rc, 99)
        self.assertEqual(nav.cursor, 0)

        m.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_MAIN]))
        rc_ok, _ = m.call(menu.SYS_KEY_EVENT, key_va)
        self.assertEqual(rc_ok, 0)
        self.assertEqual(nav.cursor, 1)
        self.assertIn(b"gui_show_screen;Menu_Main\n", bytes(uarts.rx[0]))

        # Non-navigation key is not consumed even on Menu_Main
        rc_other, _ = m.call(menu.SYS_KEY_EVENT, other_key_va)
        self.assertEqual(rc_other, 99)

        # 2. ImagePropertiesLutMenu on its own machine: 0x4F1 protection, screen 35 gating, contrast
        m2 = Machine(cores=1)
        m2.map_ram(0x41000000, 0x05000000, "ddr")
        disp2 = m2.add_device(soc.Disp(m2))
        uarts2 = m2.add_device(soc.UsioUarts())
        m2.models = {"disp": disp2, "pmc_uart": uarts2}
        m2.write(menu.SYS_KEY_EVENT, struct.pack("<2I", 0xE3A00063, 0xE12FFF1E))
        m2.write_u32(menu.GUI_SET_TEXT, 0xE12FFF1E)
        m2.write_u32(menu.IMG_PROP_UPDATE_HANDLER, 0xE12FFF1E)
        m2.write(key_va, b"K_Joystick_Down_Push;\x00")

        ip_menu = menu.ImagePropertiesLutMenu(m2, lut_size=5)
        ip_menu.install()

        # Verify GUI_SET_TEXT(0x4F1, L"") redirects r1 back to synced "FILM STYLE" VA
        empty_va = 0x45F30200
        m2.write(empty_va, menu.encode_utf32le(""))
        observed_r1: list[int] = []
        m2.on(menu.GUI_SET_TEXT, lambda mach: observed_r1.append(mach.reg("r1")))
        m2.call(menu.GUI_SET_TEXT, menu.IMG_PROP_HEADLINE_WID, empty_va)
        m2.call(menu.GUI_SET_TEXT, menu.IMG_PROP_ROW_WIDS[0][0], empty_va)
        self.assertEqual(observed_r1[0], ip_menu._widget_text_vas[menu.IMG_PROP_HEADLINE_WID])
        self.assertEqual(observed_r1[1], ip_menu._widget_text_vas[menu.IMG_PROP_ROW_WIDS[0][0]])
        self.assertTrue(m2.read(observed_r1[0], 44).startswith(menu.encode_utf32le("FILM STYLE")))

        # Trigger IMG_PROP_UPDATE_HANDLER and verify ping-pong refresh keeps headline intact
        prev_head_va = ip_menu._widget_text_vas[menu.IMG_PROP_HEADLINE_WID]
        m2.call(menu.IMG_PROP_UPDATE_HANDLER)
        self.assertNotEqual(ip_menu._widget_text_vas[menu.IMG_PROP_HEADLINE_WID], prev_head_va)

        # Key ignored on screen 5, consumed + suppressed on screen 35
        m2.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_MAIN]))
        rc_wrong, _ = m2.call(menu.SYS_KEY_EVENT, key_va)
        self.assertEqual(rc_wrong, 99)
        self.assertEqual(ip_menu.focused_row, 0)

        m2.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_IMAGE_PROPERTIES]))
        rc_down, _ = m2.call(menu.SYS_KEY_EVENT, key_va)
        self.assertEqual(rc_down, 0)
        self.assertEqual(ip_menu.focused_row, 1)

        right_va = 0x45F30300
        m2.write(right_va, b"K_Joystick_Right_Push;\x00")
        rc_right, _ = m2.call(menu.SYS_KEY_EVENT, right_va)
        self.assertEqual(rc_right, 0)
        self.assertEqual(ip_menu.contrast, 1)
        self.assertEqual(ip_menu.active_profile.contrast, 1.0)
        self.assertIn(b"gui_show_screen;Menu_Image_Properties\n", bytes(uarts2.rx[0]))

    def test_down_moves_down_the_film_style_screen(self):
        # The firmware numbers these bars from the bottom of the display up.
        labels = [label for label, _value in menu.IMG_PROP_ROW_WIDS]
        self.assertEqual(labels, sorted(labels, reverse=True))

    def test_image_properties_initial_contrast_show_redraw_gating_and_install_idempotency(self):
        from unittest import mock

        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x05000000, "ddr")
        disp = m.add_device(soc.Disp(m))
        uarts = m.add_device(soc.UsioUarts())
        m.models = {"disp": disp, "pmc_uart": uarts}
        m.write(menu.SYS_KEY_EVENT, struct.pack("<2I", 0xE3A00063, 0xE12FFF1E))
        m.write_u32(menu.GUI_SET_TEXT, 0xE12FFF1E)
        m.write_u32(menu.IMG_PROP_UPDATE_HANDLER, 0xE12FFF1E)

        # 1. ImagePropertiesLutMenu preserves and clamps initial FilmProfile.contrast
        profiles = [
            menu.FilmProfile("High Contrast", "muted_slide", contrast=1.6),
            menu.FilmProfile("Ultra Flat", "flat_cinema", contrast=-5.0),
        ]
        ip = menu.ImagePropertiesLutMenu(m, profiles=profiles, lut_size=5)
        self.assertEqual(ip.contrast, 2)
        self.assertEqual(ip.active_profile.contrast, 2.0)

        # 2. sync_to_guest() must NOT set GUI_REDRAW_FLAG_VA when another screen is active
        m.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_MAIN]))
        m.write(menu.GUI_REDRAW_FLAG_VA, b"\x00")
        ip.install()
        self.assertEqual(m.read(menu.GUI_REDRAW_FLAG_VA, 1), b"\x00")

        # show() only sends gui_show_screen;Menu_Image_Properties without double-flipping _pool_bank
        bank_before_show = ip._pool_bank
        uarts.rx[0].clear()
        ip.show()
        self.assertEqual(ip._pool_bank, bank_before_show)
        self.assertEqual(m.read(menu.GUI_REDRAW_FLAG_VA, 1), b"\x00")
        self.assertEqual(bytes(uarts.rx[0]), b"gui_show_screen;Menu_Image_Properties\n")

        # When Menu_Image_Properties (#35) is active, sync_to_guest() flips bank once & sets redraw=1
        m.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_IMAGE_PROPERTIES]))
        ip.sync_to_guest()
        self.assertEqual(ip._pool_bank, bank_before_show ^ 1)
        self.assertEqual(m.read(menu.GUI_REDRAW_FLAG_VA, 1), b"\x01")

        # Switching profile reloads the new profile's clamped contrast (-5.0 -> -2)
        self.assertTrue(ip.handle_key("K_Joystick_Right_Push"))
        self.assertEqual(ip.contrast, -2)
        self.assertEqual(ip.active_profile.contrast, -2.0)

        # Synthetic test case: if GUI_ACTIVE_SCREEN_VA is unmapped, sync_to_guest() still sets redraw=1
        m.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_MAIN]))
        m.write(menu.GUI_REDRAW_FLAG_VA, b"\x00")
        real_is_mapped = m.is_mapped
        with mock.patch.object(
            m,
            "is_mapped",
            side_effect=lambda addr: False if addr == menu.GUI_ACTIVE_SCREEN_VA else real_is_mapped(addr),
        ):
            ip.sync_to_guest()
        self.assertEqual(m.read(menu.GUI_REDRAW_FLAG_VA, 1), b"\x01")

        # 3. InteractiveLutMenu.install() is idempotent (no duplicate SYS_KEY_EVENT hooks)
        m_nav = Machine(cores=1)
        m_nav.map_ram(0x41000000, 0x05000000, "ddr")
        disp_nav = m_nav.add_device(soc.Disp(m_nav))
        uarts_nav = m_nav.add_device(soc.UsioUarts())
        m_nav.models = {"disp": disp_nav, "pmc_uart": uarts_nav}
        m_nav.write(menu.SYS_KEY_EVENT, struct.pack("<2I", 0xE3A00063, 0xE12FFF1E))
        m_nav.write_u32(menu.GUI_SET_TEXT, 0xE12FFF1E)
        m_nav.write_u32(menu.GUI_SET_TEXT_PRINTF, 0xE12FFF1E)
        m_nav.write_u32(menu.MENU_ROW_STATE_DISPATCH, 0xE12FFF1E)
        m_nav.write_u32(menu.GUI_FLUSH_FB, 0xE12FFF1E)
        key_va = 0x45F30000
        m_nav.write(key_va, b"K_Joystick_Down_Push;\x00")
        m_nav.write(menu.GUI_ACTIVE_SCREEN_VA, bytes([menu.SCREEN_MENU_MAIN]))

        nav = menu.InteractiveLutMenu(m_nav, lut_size=5)
        self.assertFalse(nav._installed)
        nav.install()
        self.assertTrue(nav._installed)
        nav.install()
        uarts_nav.rx[0].clear()
        rc, _ = m_nav.call(menu.SYS_KEY_EVENT, key_va)
        self.assertEqual(rc, 0)
        self.assertEqual(nav.cursor, 1)
        self.assertEqual(bytes(uarts_nav.rx[0]), b"gui_show_screen;Menu_Main\n")

    def test_patch_ui_strings_start_minus_4_nul_boundary_and_table_start(self):
        self.assertEqual(menu.UI_STRING_TABLE_START, 0x416D800C)

        # Synthetic buffer where start - 4 is unmapped -> idx == 0 is allowed
        m = Machine(cores=1)
        m.map_ram(0x416D8000, 0x2000)
        m.write(0x416D8000, menu.encode_utf32le("Film"))
        self.assertEqual(
            menu.patch_ui_strings(m, {"Film": "Clip"}, start=0x416D8000, end=0x416D9000),
            {"Film": 1},
        )
        self.assertEqual(m.read(0x416D8000, 20), menu.encode_utf32le("Clip"))

        # Mapped buffer where start points mid-string ("Style" inside "Film Style")
        m.write(0x416D8020, menu.encode_utf32le("Film Style"))
        # "Style" begins at 0x416D8020 + 5*4 = 0x416D8034; word at start - 4 is ' ' (non-NUL)
        self.assertEqual(
            menu.patch_ui_strings(m, {"Style": "Looks"}, start=0x416D8034, end=0x416D9000),
            {"Style": 0},
        )
        self.assertEqual(m.read(0x416D8020, 44), menu.encode_utf32le("Film Style"))

        # Mapped buffer where start - 4 IS NUL -> idx == 0 is allowed
        m.write(0x416D801C, b"\x00\x00\x00\x00")
        self.assertEqual(
            menu.patch_ui_strings(m, {"Film Style": "Leica LUTs"}, start=0x416D8020, end=0x416D9000),
            {"Film Style": 1},
        )
        self.assertEqual(m.read(0x416D8020, 44), menu.encode_utf32le("Leica LUTs"))


if __name__ == "__main__":
    unittest.main()
