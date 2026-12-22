# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for pure-Python JFIF->NV12 decoder, JpegCodec DMA decode, and TouchComm touch."""
import struct
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from m11lab import jpeg, soc
from m11lab.machine import Machine


def _minimal_8x8_grey_jpeg() -> bytes:
    """Build a minimal valid 8x8 baseline SOF0 grayscale JPEG (single DC=0 block -> Y=128)."""
    # SOI
    out = bytearray(b"\xFF\xD8")
    # DQT table 0 (all 1s)
    out += b"\xFF\xDB" + struct.pack(">HB", 67, 0) + bytes([1] * 64)
    # SOF0: 8x8, 1 component (id=1, 1x1, qt=0)
    out += b"\xFF\xC0" + struct.pack(">HBHHBBBB", 11, 8, 8, 8, 1, 1, 0x11, 0)
    # DHT DC table 0: 1 symbol of length 1 -> code 0 => symbol 0 (DC diff=0)
    out += b"\xFF\xC4" + struct.pack(">HB", 20, 0x00) + bytes([1] + [0] * 15) + bytes([0])
    # DHT AC table 0: 1 symbol of length 1 -> code 0 => symbol 0x00 (EOB)
    out += b"\xFF\xC4" + struct.pack(">HB", 20, 0x10) + bytes([1] + [0] * 15) + bytes([0])
    # SOS: 1 component (id=1, dc=0, ac=0), Ss=0, Se=63, AhAl=0
    out += b"\xFF\xDA" + struct.pack(">HBBBBBB", 8, 1, 1, 0x00, 0, 63, 0)
    # Entropy bits: '0' (DC=0), '0' (AC=EOB), padded with 1s -> 0x3F
    out += b"\x3F"
    # EOI
    out += b"\xFF\xD9"
    return bytes(out)


def _bare_camera(**options):
    """A ``VirtualM11`` on a machine with the devices it needs but no firmware."""
    from m11lab import menu
    from m11lab.camera import VirtualM11
    from m11lab.storage import VirtualSdCard

    m = Machine(cores=1, name="main")
    m.map_ram(0x41000000, 0x05000000, "ddr")
    m.map_ram(0x95400000, 0x00800000, "scene")
    m.models = {
        "disp": m.add_device(soc.Disp(m)), "jpeg": m.add_device(soc.JpegCodec(None, machine=m)),
        "touch": soc.TouchComm(), "pro_sen": m.add_device(soc.ProSen(m, None)),
        "pmc_uart": m.add_device(soc.UsioUarts()), "sd1": VirtualSdCard(size_mb=4096),
    }
    m.write_u32(menu.GUI_FLUSH_FB, 0xE12FFF1E)              # bx lr

    class Rig:
        def __getitem__(self, name):
            return m

        def get(self, name, default=None):
            return m

        def run(self, **_):
            return m, SimpleNamespace(reason="all waiting", instructions=0)

    return VirtualM11(SimpleNamespace(rig=lambda **_: Rig(), m=m), **options)


class CameraFileTests(unittest.TestCase):
    def test_a_new_session_keeps_the_photos_already_on_the_card(self):
        with tempfile.TemporaryDirectory() as card:
            paths = []
            for size in (64, 96):
                cam = _bare_camera()
                cam.set_scene_chart(size, 64)
                paths.append(cam.shutter_release(card, save_dng=True))
            names = sorted(p.name.split("_")[0] for p in paths[0].parent.iterdir())
        self.assertEqual(names, ["L1000001", "L1000001.DNG", "L1000002", "L1000002.DNG"])

    def test_unreadable_looks_and_recipes_are_skipped_with_a_warning(self):
        from m11lab import lut

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lut.preset_lut("fine_mono", size=5).save(folder / "GOOD.CUBE")
            (folder / "bad.cube").write_text("hello\n")
            (folder / "._GOOD.CUBE").write_bytes(b"\0\x05\x16\x07")
            (folder / "good.json").write_text('{"name": "Mine", "base_sim": "fine_mono"}')
            (folder / "broken.json").write_text("{oops")
            (folder / "unknown.json").write_text('{"name": "X", "base_sim": "no_such_look"}')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cam = _bare_camera(lut_dir=folder, recipe_dir=folder)
        text = "\n".join(str(w.message) for w in caught)
        for name in ("bad.cube", "broken.json", "unknown.json"):
            self.assertIn(name, text)
        self.assertEqual(len(caught), 3)
        self.assertIn("sd:GOOD", cam.custom_luts)
        self.assertIn("Mine", [p.label for p in cam.menu.profiles])

    def test_a_large_scene_fits_the_lcd_and_is_saved_at_full_size(self):
        cam = _bare_camera()
        w, h = 1920, 1280
        y = b"".join(bytes([r % 200]) * w for r in range(h))
        cam.set_scene_nv12(y, bytes([90, 160]) * (w * h // 4), w, h)
        gw, gh = cam.disp.registers[0x4240], (cam.disp.registers[0x4208] >> 16) + 2
        self.assertEqual((gw, gh), (960, 640))
        self.assertEqual(cam.main.read(cam.Y_ADDR, gw * gh), b"".join(bytes([r % 200]) * gw for r in range(0, h, 2)))
        self.assertEqual(cam.main.read(cam.UV_ADDR, gw * gh // 2), bytes([90, 160]) * (gw * gh // 4))
        with tempfile.TemporaryDirectory() as card:
            header = cam.shutter_release(card).read_bytes()[16:24]
        self.assertEqual(struct.unpack(">2I", header), (w, h))

    def test_screen_capture_reads_the_finished_overlay(self):
        cam = _bare_camera()
        cam.set_scene_chart(64, 64)
        cam.main.write_u32(0x4331B490, 0x45600000)           # still being drawn
        cam.disp.registers[0x7440] = 0x45500050              # on the display
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cam.disp, "save_composite_png") as save:
            cam.capture_screen(Path(tmp) / "x.png")
        self.assertEqual(save.call_args.kwargs["osd_address"], 0x45500050)


class JpegAndTouchTests(unittest.TestCase):
    def test_pure_python_jpeg_decode_to_nv12(self):
        blob = _minimal_8x8_grey_jpeg()
        w, h, y, uv = jpeg.decode_jpeg_to_nv12(blob)
        self.assertEqual((w, h), (8, 8))
        self.assertEqual(len(y), 64)
        self.assertEqual(y, bytes([128] * 64))
        self.assertEqual(uv, bytes([128] * 32))

    def test_jpeg_codec_decodes_guest_ram_on_start(self):
        m = Machine(cores=1)
        m.map_ram(0x95400000, 0x10000)
        m.map_ram(0xE5C00000, 0x10000)
        gic = m.add_device(soc.Gic(m))
        codec = m.add_device(soc.JpegCodec(gic, machine=m, decode_enabled=True))
        blob = _minimal_8x8_grey_jpeg()
        m.write(0xE5C00000, blob)
        codec.write(0x430, 4, 0x95400000)   # Y dst
        codec.write(0x434, 4, 0x95404000)   # C dst
        codec.write(0x440, 4, 0xE5C00000)   # JPEG src
        codec.write(0x454, 4, len(blob))
        codec.write(0x484, 4, 0x1000)       # JPINTA
        codec.write(0x004, 4, 1)            # JPCMD start
        self.assertEqual(codec.decoded_frames, 1)
        self.assertEqual(codec.last_decode, (0xE5C00000, 0x95400000, 0x95404000, 8, 8))
        self.assertEqual(m.read(0x95400000, 64), bytes([128] * 64))
        self.assertIn(codec.IRQ, gic.level)

    def test_touchcomm_inject_touch_12bit_packing(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        tc = soc.TouchComm(gic)
        # Drain power-on REPORT_IDENTIFY (header + continued read)
        tc.start(True)
        for _ in range(4):
            tc.read_byte()
        tc.start(True)
        for _ in range(27):
            tc.read_byte()
        self.assertNotIn(tc.IRQ, gic.level)

        # Inject touch down at (x=540, y=260) -> REPORT_TOUCH (0x11)
        tc.inject_touch(540, 260, pressed=True)
        self.assertIn(tc.IRQ, gic.level)
        tc.start(True)
        hdr = bytes(tc.read_byte() for _ in range(4))
        self.assertEqual(hdr[:2], b"\xA5\x11")
        plen = struct.unpack_from("<H", hdr, 2)[0]
        self.assertEqual(plen, 5)
        tc.start(True)
        body = bytes(tc.read_byte() for _ in range(plen + 3))
        self.assertEqual(body[:2], b"\xA5\x03")
        self.assertEqual(body[-1], 0x5A)
        p = body[2:-1]
        self.assertEqual(p[1] & 0xF, 0)  # finger down
        x = ((p[3] & 0x0F) << 8) | p[2]
        y = (p[4] << 4) | ((p[3] >> 4) & 0x0F)
        self.assertEqual((x, y), (540, 260))
        self.assertNotIn(tc.IRQ, gic.level)


class TestFat32SdAndImagePropsMenu(unittest.TestCase):
    def test_virtual_sd_card_add_file_extent_and_shadow_write(self):
        from m11lab.storage import SECTOR_SIZE, VirtualSdCard

        sd = VirtualSdCard(size_mb=4096)
        payload = bytes(range(256)) * 300  # 76,800 B (> 2 FAT32 clusters)
        sd.add_file("LEICA_M11_TEST.FW", payload)
        sd.add_file("LUTS/golden_hour.cube", b"TITLE \"Golden Hour\"\n")
        self.assertEqual(len(sd.extents), 2)

        # Locate the .FW extent and read it across multiple sectors
        fw_ext = next(e for e in sd.extents if len(e[2]) == len(payload))
        start, sec_count, _ = fw_ext
        readback = sd.read_sectors(start, sec_count)
        self.assertEqual(readback[: len(payload)], payload)

        # Overwriting one sector inside the extent shadows only that sector
        patched = b"\xAA" * SECTOR_SIZE
        sd.write_sectors(start + 1, patched)
        self.assertEqual(sd.read_sectors(start, 1), payload[:SECTOR_SIZE])
        self.assertEqual(sd.read_sectors(start + 1, 1), patched)
        self.assertEqual(sd.read_sectors(start + 2, 1), payload[2 * SECTOR_SIZE : 3 * SECTOR_SIZE])

    def test_image_properties_lut_menu_controls_and_widgets(self):
        from m11lab.machine import Machine
        from m11lab.menu import (
            DEFAULT_IMG_PROP_POOL,
            IMG_PROP_FOOTER_WID,
            IMG_PROP_HEADLINE_WID,
            IMG_PROP_ROW_WIDS,
            WIDGET_STRIDE,
            WIDGET_TABLE_BASE,
            WIDGET_TEXT_PTR_OFF,
            ImagePropertiesLutMenu,
        )

        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x05000000, "ddr")
        menu = ImagePropertiesLutMenu(m, pool_base=DEFAULT_IMG_PROP_POOL)
        menu.sync_to_guest()

        def read_wid_str(wid: int) -> str:
            ptr = m.read_u32(WIDGET_TABLE_BASE + wid * WIDGET_STRIDE + WIDGET_TEXT_PTR_OFF)
            raw = m.read(ptr, 80)
            chars = []
            for i in range(0, len(raw), 4):
                cp = int.from_bytes(raw[i : i + 4], "little")
                if cp == 0:
                    break
                chars.append(chr(cp))
            return "".join(chars)

        self.assertEqual(read_wid_str(IMG_PROP_HEADLINE_WID), "FILM STYLE")
        self.assertEqual(read_wid_str(IMG_PROP_ROW_WIDS[0][0]), "Muted Slide")
        self.assertEqual(read_wid_str(IMG_PROP_FOOTER_WID), "LUT")

        # Cycle profile right -> Street Print, then move down to Contrast and increment
        self.assertTrue(menu.handle_key("K_Joystick_Right_Push"))
        self.assertEqual(menu.active_profile.label, "Street Print")
        self.assertEqual(read_wid_str(IMG_PROP_ROW_WIDS[0][0]), "Street Print")

        self.assertTrue(menu.handle_key("K_Joystick_Down_Push"))
        self.assertTrue(menu.handle_key("K_Joystick_Right_Push"))
        self.assertEqual(menu.contrast, 1)
        self.assertEqual(read_wid_str(IMG_PROP_ROW_WIDS[1][1]), "+1")

    def test_bayer14_dng_encoding_and_tags(self):
        import json
        import struct
        import tempfile
        from pathlib import Path
        from m11lab import dng

        # 4x4 RGBA test frame:
        # - Row 0..1: pure red at (0,0), pure green at (1,0), pure blue at (1,1), black at (2,0)
        # - Row 2..3 (x=0..1): neutral grey (128,128,128) 2x2 block
        rgba = bytearray(4 * 4 * 4)
        rgba[0:4] = bytes((255, 0, 0, 255))         # (0,0) -> R pixel in RGGB
        rgba[4:8] = bytes((0, 255, 0, 255))         # (1,0) -> G pixel in RGGB
        rgba[(1 * 4 + 1) * 4 : (1 * 4 + 2) * 4] = bytes((0, 0, 255, 255))  # (1,1) -> B pixel
        for gy in (2, 3):
            for gx in (0, 1):
                o = (gy * 4 + gx) * 4
                rgba[o : o + 4] = bytes((128, 128, 128, 255))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "L1000001.DNG"
            dng.save_rgba_as_dng(p, rgba, 4, 4, recipe_meta={"profile": "Warm Street"})
            raw = p.read_bytes()
        tags = dng.read_dng_tags(raw)
        self.assertIn("emulated", str(tags[dng.TAG_SOFTWARE]))
        self.assertEqual(tags[dng.TAG_MAKE], "Leica Camera AG")
        self.assertEqual(tags[dng.TAG_MODEL], "LEICA M11")
        self.assertEqual(tags[dng.TAG_UNIQUE_CAMERA_MODEL], "Leica M11")
        self.assertEqual(tags[dng.TAG_IMAGE_WIDTH], 4)
        self.assertEqual(tags[dng.TAG_IMAGE_LENGTH], 4)
        self.assertEqual(tags[dng.TAG_PHOTOMETRIC], 32803)
        self.assertEqual(tags[dng.TAG_CFA_PATTERN], (0, 1, 1, 2))
        self.assertEqual(tags[dng.TAG_DNG_VERSION], (1, 4, 0, 0))
        self.assertEqual(tags[dng.TAG_WHITE_LEVEL], dng.WHITE_LEVEL)
        self.assertEqual(tags[dng.TAG_AS_SHOT_NEUTRAL], dng.M11_AS_SHOT_NEUTRAL_D65)
        self.assertEqual(json.loads(tags[dng.TAG_IMAGE_DESCRIPTION])["profile"], "Warm Street")

        # Verify CameraRaw-transformed pixel values at strip offset
        off = tags[dng.TAG_STRIP_OFFSETS]
        px = struct.unpack_from("<16H", raw, off)
        span = dng.WHITE_LEVEL - dng.BLACK_LEVEL
        mat = dng._srgb_to_camera_matrix()
        exp_r = dng.BLACK_LEVEL + int(round(max(0.0, min(1.0, mat[0][0])) * span))
        exp_g = dng.BLACK_LEVEL + int(round(max(0.0, min(1.0, mat[1][1])) * span))
        exp_b = dng.BLACK_LEVEL + int(round(max(0.0, min(1.0, mat[2][2])) * span))
        self.assertEqual(px[0], exp_r)            # (0,0) pure sRGB red -> CameraRaw R
        self.assertEqual(px[1], exp_g)            # (1,0) pure sRGB green -> CameraRaw G
        self.assertEqual(px[2], dng.BLACK_LEVEL)  # (2,0) black -> 512
        self.assertEqual(px[5], exp_b)            # (1,1) pure sRGB blue -> CameraRaw B

        # Neutral grey 2x2 block at rows 2..3 obeys M11_AS_SHOT_NEUTRAL_D65 ratios
        grey_r = (px[2 * 4 + 0] - dng.BLACK_LEVEL) / span
        grey_g = (px[2 * 4 + 1] - dng.BLACK_LEVEL) / span
        grey_b = (px[3 * 4 + 1] - dng.BLACK_LEVEL) / span
        asn_r = dng.M11_AS_SHOT_NEUTRAL_D65[0][0] / dng.M11_AS_SHOT_NEUTRAL_D65[0][1]
        asn_b = dng.M11_AS_SHOT_NEUTRAL_D65[2][0] / dng.M11_AS_SHOT_NEUTRAL_D65[2][1]
        self.assertAlmostEqual(grey_r / grey_g, asn_r, delta=5e-4)
        self.assertAlmostEqual(grey_b / grey_g, asn_b, delta=5e-4)

    def test_cli_recipe_list_create_and_export(self):
        import io
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout
        from pathlib import Path
        from m11lab import cli
        from m11lab.guestlog import LogCapture
        from m11lab.lut import CubeLut, FilmRecipe

        self.assertEqual(cli.main(["recipe", "list"]), 0)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rcp_path = td_path / "tokyo_night.json"
            cube_path = td_path / "nested" / "tokyo_night.cube"
            export_path = td_path / "warm_street.cube"
            mono_path = td_path / "out_dir" / "mono.cube"
            rc = cli.main([
                "recipe", "create", str(rcp_path),
                "--name", "Tokyo Night", "--base", "flat_cinema",
                "--hl", "-1", "--sh", "2", "--wb-r", "-2", "--wb-b", "4",
                "--cc", "0.5", "--ccb", "0.4", "--grain", "0.35", "--grain-size", "large",
                "--cube", str(cube_path), "--size", "5",
            ])
            self.assertEqual(rc, 0)
            loaded = FilmRecipe.load(rcp_path)
            self.assertEqual(loaded.name, "Tokyo Night")
            self.assertEqual(loaded.grain_size, "large")
            lut_obj = CubeLut.load(cube_path)
            self.assertEqual(lut_obj.size, 5)
            self.assertEqual(cli.main(["recipe", "export", "warm_street", str(export_path), "--size", "5"]), 0)
            self.assertEqual(CubeLut.load(export_path).title, "Warm Street")

            # Hyphen/space slug normalization (Pushed Mono -> pushed-mono / pushed_mono)
            self.assertEqual(cli.main(["recipe", "export", "pushed-mono", str(mono_path), "--size", "5"]), 0)
            self.assertEqual(CubeLut.load(mono_path).title, "Pushed Mono")
            self.assertEqual(cli.main(["recipe", "export", "Pushed Mono", str(mono_path), "--size", "5"]), 0)

            # Validation failures before file writes: no orphan JSON left behind
            orphan_json = td_path / "orphan.json"
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_bad_size = cli.main(["recipe", "create", str(orphan_json), "--name", "Bad", "--size", "1"])
                rc_bad_base = cli.main(["recipe", "create", str(td_path / "orphan2.json"), "--name", "Bad", "--base", "no_such_sim"])
            self.assertEqual(rc_bad_size, 2)
            self.assertEqual(rc_bad_base, 2)
            self.assertFalse(orphan_json.exists())
            self.assertFalse((td_path / "orphan2.json").exists())

            # Malformed recipe JSON / wrong field types exit cleanly with code 2
            bad_type_json = td_path / "bad_type.json"
            bad_type_json.write_text('{"name": "Oops", "highlight_tone": "bad"}', encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["recipe", "export", str(bad_type_json), str(export_path)]), 2)
                self.assertEqual(cli.main(["boot", "nonexistent.fw", "--cores", "0"]), 2)

            # _load_script validation
            no_setup = td_path / "no_setup.py"
            no_setup.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cli._load_script(str(no_setup))
            with self.assertRaises(ValueError):
                cli._load_script(str(td_path / "not_python.txt"))

            # cmd_info returns 1 when table_md5_ok() is False even if component verify() has no bad entries
            from types import SimpleNamespace
            from unittest import mock
            fake_fw = SimpleNamespace(
                path=Path("fake.FW"),
                sha256="0" * 64,
                profile=None,
                header=SimpleNamespace(label="TEST", bundle_version_text="1.0.0", bundle_type=1, device_id=0x11),
                image=SimpleNamespace(verify=lambda: [], table_md5_ok=lambda: False, entries=[]),
            )
            fake_fw.path = SimpleNamespace(name="fake.FW", stat=lambda: SimpleNamespace(st_size=1234))
            with mock.patch.object(cli, "Firmware", return_value=fake_fw):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.cmd_info(SimpleNamespace(firmware="fake.FW", all=False)), 1)

            # m11lab sensors CLI subcommand (text and JSON)
            import json as _json
            sens_txt = io.StringIO()
            with redirect_stdout(sens_txt):
                self.assertEqual(cli.main(["sensors"]), 0)
            self.assertIn("M11_60MP_LDNG", sens_txt.getvalue())
            self.assertIn("Q2M_47MP_MONO", sens_txt.getvalue())

            sens_json = io.StringIO()
            with redirect_stdout(sens_json):
                self.assertEqual(cli.main(["sensors", "--camera", "M11", "--json"]), 0)
            parsed_modes = _json.loads(sens_json.getvalue())
            self.assertTrue(len(parsed_modes) >= 5)
            self.assertTrue(all(item["camera"] == "M11" for item in parsed_modes))

            # _report respects --console 0 and --log-lines 0
            m = Machine(cores=1)
            m.map_ram(0x41000000, 0x1000)
            uarts = m.add_device(soc.UsioUarts())
            uarts.write(4, 1, ord("X"))
            m.log = LogCapture(m, 0x41000100)
            m.log.lines.append((100, 0, 2, "SECRET_LOG_LINE"))
            out_buf = io.StringIO()
            args_zero = type("A", (), {
                "top": 5, "follow": False, "log_lines": 0, "console": 0, "log": 0,
            })()
            with redirect_stdout(out_buf):
                cli._report(m, None, args_zero)
            report_txt = out_buf.getvalue()
            self.assertNotIn("SECRET_LOG_LINE", report_txt)
            self.assertNotIn("output on", report_txt)

    def test_virtual_m11_helpers_lut_order_sanitization_and_atomic_dng(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock
        from m11lab import dng, lut, menu
        from m11lab.camera import VirtualM11
        from m11lab.storage import VirtualSdCard

        def make_fake_fw():
            m = Machine(cores=1, name="main")
            m.map_ram(0x41000000, 0x05000000, "ddr")
            m.map_ram(0x95400000, 0x00400000, "scene")
            disp = m.add_device(soc.Disp(m))
            jpeg_dev = m.add_device(soc.JpegCodec(None, machine=m))
            touch_dev = soc.TouchComm()
            pro_sen = m.add_device(soc.ProSen(m, None))
            uarts = m.add_device(soc.UsioUarts())
            sd1 = VirtualSdCard(size_mb=4096)
            m.models = {
                "disp": disp,
                "jpeg": jpeg_dev,
                "touch": touch_dev,
                "pro_sen": pro_sen,
                "pmc_uart": uarts,
                "sd1": sd1,
            }
            m.write_u32(menu.GUI_FLUSH_FB, 0xE12FFF1E)

            class FakeRig:
                def __init__(self, main_m):
                    self._m = main_m

                def __getitem__(self, name):
                    return self._m if name == "main" else None

                def run(self, max_instructions=200_000):
                    return self._m, SimpleNamespace(reason="budget", instructions=100)

            rig = FakeRig(m)
            return SimpleNamespace(rig=lambda **_kw: rig)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lut_dir = td_path / "luts"
            rcp_dir = td_path / "recipes"
            lut_dir.mkdir()
            rcp_dir.mkdir()

            # Create custom .cube LUT and recipes referencing base_sim="sd:warm_base" + duplicate names
            lut.preset_lut("warm_classic", size=5).save(lut_dir / "warm_base.cube")
            lut.FilmRecipe(name="Dupe Look", base_sim="sd:warm_base", color=1.0).save(rcp_dir / "01.json")
            lut.FilmRecipe(name="Dupe Look", base_sim="flat_cinema", grain=0.2).save(rcp_dir / "02.json")
            # macOS leaves these beside files copied to a memory card
            (lut_dir / "._warm_base.cube").write_bytes(b"\x00\x05\x16\x07\xa9")
            (rcp_dir / "._01.json").write_bytes(b"\x00\x05\x16\x07\xa9")

            cam = VirtualM11(
                make_fake_fw(),
                lut_dir=lut_dir,
                recipe_dir=rcp_dir,
                menu_mode="image_properties",
            )
            # sd:warm_base resolved before recipes, and duplicate recipe disambiguated
            self.assertIn("sd:warm_base", cam.custom_luts)
            self.assertIn("recipe:dupe_look", cam.recipes)
            self.assertIn("recipe:dupe_look_2", cam.recipes)

            # NV12 validation
            with self.assertRaises(ValueError):
                cam.set_scene_nv12(b"\x80" * 4, b"\x80" * 2, width=2, height=2)
            with self.assertRaises(ValueError):
                cam.set_scene_nv12(b"\x80" * 20, b"\x80" * 10, width=5, height=4)
            with self.assertRaises(ValueError):
                cam.set_scene_nv12(b"\x80" * 10, b"\x80" * 12, width=6, height=4)

            from m11lab.sensor import LensOptics
            frame = cam.set_scene_simulated(64, 48, optics=LensOptics(focus_distance_m=1.2))
            self.assertEqual(frame.optics.focus_distance_m, 1.2)
            cam.set_scene_chart(width=16, height=16)

            # OSD flush tracking
            self.assertEqual(cam.osd_flushes, 0)
            cam.open_menu()
            self.assertTrue(cam._osd_dirty)
            cam.main.call(menu.GUI_FLUSH_FB)
            self.assertEqual(cam.osd_flushes, 1)
            self.assertFalse(cam._osd_dirty)

            # Contrast affects both capture_screen and shutter_release
            cam.menu.contrast = 0
            lcd_neutral = td_path / "lcd_0.png"
            cam.capture_screen(lcd_neutral, width=16, height=16)
            cam.menu.contrast = 2
            self.assertEqual(cam.menu.active_profile.contrast, 2.0)
            lcd_high = td_path / "lcd_2.png"
            cam.capture_screen(lcd_high, width=16, height=16)
            self.assertNotEqual(lcd_neutral.read_bytes(), lcd_high.read_bytes())

            # capture_screen with dimensions > OSD (16x16) clamps OSD capture safely
            cam.main.write_u32(0x4331B490, 0x45500050)
            cam.main.write_u32(0x4331B49C, 16)
            cam.main.write_u32(0x4331B4A0, 16)
            big_lcd = td_path / "lcd_big.png"
            cam.capture_screen(big_lcd, width=32, height=32)
            self.assertTrue(big_lcd.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            # shutter_release falls back to self.menu._get_lut when disp.lut is None
            cam.disp.lut = None
            shot1 = cam.shutter_release(td_path / "sd_out", save_dng=True)
            self.assertTrue(shot1.exists())
            self.assertEqual(cam.shot_counter, 1000001)
            self.assertTrue((td_path / "sd_out" / "DCIM" / "100LEICA" / "L1000001.DNG").exists())

            # Filename sanitization prevents path traversal
            cam.menu.profiles[0] = menu.FilmProfile("Evil", "../../Some Film / 400")
            cam.disp.lut = lut.preset_lut("identity", size=5)
            shot2 = cam.shutter_release(td_path / "sd_out2")
            self.assertEqual(shot2.parent, td_path / "sd_out2" / "DCIM" / "100LEICA")
            self.assertEqual(shot2.name, "L1000002_Some_Film_400.png")

            # Atomic failure on DNG encoding leaves shot_counter, shots_saved, and disk untouched
            before_count = cam.shot_counter
            before_saved = list(cam.shots_saved)
            with mock.patch.object(dng, "encode_dng", side_effect=ValueError("simulated dng error")):
                with self.assertRaises(ValueError):
                    cam.shutter_release(td_path / "sd_atomic", save_dng=True)
            self.assertEqual(cam.shot_counter, before_count)
            self.assertEqual(cam.shots_saved, before_saved)
            self.assertFalse((td_path / "sd_atomic").exists())

            # shutter_release() injects K_Release_1/2 without leaving _osd_dirty = True
            pmc_uart = cam.main.models["pmc_uart"]
            pmc_uart.rx[0].clear()
            self.assertFalse(cam._osd_dirty)
            shot3 = cam.shutter_release(td_path / "sd_clean")
            self.assertTrue(shot3.exists())
            self.assertFalse(cam._osd_dirty)
            self.assertIn(b"sys_key_event;K_Release_1\n", bytes(pmc_uart.rx[0]))
            self.assertIn(b"sys_key_event;K_Release_2\n", bytes(pmc_uart.rx[0]))
            with mock.patch.object(cam, "wait_for_osd_flush") as mock_wait:
                cam.capture_screen(td_path / "after_shutter.png", width=16, height=16, wait_osd=True)
            mock_wait.assert_not_called()

            # wait_for_osd_flush validates step_instructions >= 1
            for bad_step in (0, -100, False):
                with self.assertRaises(ValueError):
                    cam.wait_for_osd_flush(1, step_instructions=bad_step)

            # Sensor mode switching + focus assist HUD integration on VirtualM11
            from m11lab import focus as _focus
            from m11lab.sensor import vd_period_cycles
            m_loupe = cam.set_sensor_mode("M11_LV_FOCUS_LOUPE")
            self.assertEqual(m_loupe.key, "M11_LV_FOCUS_LOUPE")
            self.assertEqual(cam.pro_sen.vd_period, vd_period_cycles(m_loupe))
            cam.set_focus_assist(True, peaking_color="yellow")
            self.assertTrue(cam.focus_assist_enabled)
            self.assertEqual(cam.peaking_color, "yellow")
            cam.set_scene_simulated(240, 160, focus_distance_m=2.0, include_pdaf=True)
            hud_path = td_path / "focus_hud.png"
            hud_rgba, assess = cam.render_liveview_with_focus_hud(hud_path)
            self.assertEqual(len(hud_rgba), 240 * 160 * 4)
            self.assertEqual(assess.state, _focus.FocusState.IN_FOCUS)
            self.assertTrue(hud_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            # wait_for_osd_flush breaks early on "waiting on hardware" and "hot loop"
            for stop_reason in ("waiting on hardware", "hot loop"):
                run_calls = [0]

                def fake_run(max_instructions=200_000, _reason=stop_reason, _calls=run_calls):
                    _calls[0] += 1
                    return cam.main, SimpleNamespace(reason=_reason, instructions=100)

                with mock.patch.object(cam.rig, "run", side_effect=fake_run):
                    self.assertFalse(cam.wait_for_osd_flush(1, max_instructions=1_000_000))
                self.assertEqual(run_calls[0], 1)


if __name__ == "__main__":
    unittest.main()
