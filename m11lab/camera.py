# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""High-level VirtualM11 camera controller uniting boot, LUTs, menu, touch, and shutter.

Brings together:
- Full CM0 NOVA + 4-core CA7 bootloader + 3-core NEBULA RTOS rig
- Real JDSJPG baseline JPEG->NV12 decoding (``JpegCodec.decode_enabled``)
- Live scene NV12 injection refreshed on ``ProSen`` VD VSync pulses (IRQ 211)
- Custom ``.cube`` LUT loading from a folder (simulating ``SD1:/LUTS/*.cube``)
- Interactive joystick-driven ``FILM SIMULATION`` menu (``InteractiveLutMenu``)
- BOE TD4320 touchscreen tap injection (``TouchComm.inject_touch``, IRQ 95)
- Shutter release (``K_Release_1`` + ``K_Release_2``) saving clean full-res
  LUT-graded photos to ``DCIM/100LEICA/L1000001_<preset_key>.png`` (no OSD overlay)
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

from .focus import (
    FocusAssessment,
    FocusAssistant,
    render_focus_hud,
)
from .jpeg import decode_jpeg_to_nv12
from .lut import (
    BUILTIN_RECIPES,
    CubeLut,
    FilmRecipe,
    apply_film_effects,
    blend_osd_over_rgba,
    generate_test_chart_nv12,
    nv12_to_rgba,
    preset_lut,
)
from .menu import (
    DEFAULT_FILM_PROFILES,
    GUI_FLUSH_FB,
    FilmProfile,
    ImagePropertiesLutMenu,
    InteractiveLutMenu,
    MenuTheme,
)
from .sensor import (
    SensorMode,
    SensorSimulator,
    SimulatedFrame,
    get_sensor_mode,
    vd_period_cycles,
)
from .soc import encode_png


def _sanitize_filename_token(token: str, default: str = "profile") -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", token)
    safe = re.sub(r"\.{2,}", ".", safe).strip("._")
    return safe or default


def _files_with_suffix(folder: Path, suffix: str) -> list[Path]:
    """Files by extension in any case, without the hidden ``._`` companions macOS leaves on cards."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() == suffix and not p.name.startswith("."))


def _shrink_nv12(width: int, height: int, y: bytes, uv: bytes, *,
                 max_luma: int) -> tuple[int, int, bytes, bytes]:
    """Keep every n-th pixel, with the smallest n that brings the brightness plane under ``max_luma``."""
    step = 1
    while (width // step & ~1) * (height // step & ~1) > max_luma:
        step += 1
    if step == 1:
        return width, height, y, uv
    w, h = width // step & ~1, height // step & ~1
    pairs = memoryview(uv).cast("H")
    half = width // 2
    small_y = b"".join(y[r * step * width:(r * step + 1) * width:step][:w] for r in range(h))
    small_uv = b"".join(pairs[r * step * half:(r * step + 1) * half:step][:w // 2].tobytes() for r in range(h // 2))
    return w, h, small_y, small_uv


class VirtualM11:
    """Scriptable virtual Leica M11 camera backed by a live ``Firmware`` rig."""

    Y_ADDR = 0x95400000
    UV_ADDR = 0x95580000

    def __init__(self, fw, *, profiles: list[FilmProfile] | None = None,
                 lut_dir: str | Path | None = None,
                 recipe_dir: str | Path | None = None,
                 include_builtin_recipes: bool = False,
                 decode_jpeg: bool = False,
                 r2y_patch=None,
                 headline: str | None = None,
                 theme: MenuTheme | None = None,
                 menu_mode: str = "main",
                 sensor_mode: str | SensorMode = "M11_LV_60FPS",
                 focus_assist: bool = False,
                 peaking_color: str | None = "red"):
        self.fw = fw
        self.rig = fw.rig(cores=4, bootloader=True)
        self.main = self.rig["main"]
        self.controller = self.rig["controller"]
        self.disp = self.main.models["disp"]
        self.jpeg = self.main.models["jpeg"]
        self.touch_dev = self.main.models["touch"]
        self.pro_sen = self.main.models["pro_sen"]
        self.emmc = self.main.models.get("emmc")
        self.sd1 = self.main.models.get("sd1")
        self.jpeg.decode_enabled = decode_jpeg
        self.menu_mode = menu_mode

        self.custom_luts: dict[str, CubeLut] = {}
        self.recipes: dict[str, FilmRecipe] = {}
        loaded_profiles = list(profiles) if profiles is not None else list(DEFAULT_FILM_PROFILES)
        # Load external .cube LUTs first so recipes with base_sim="sd:<stem>" resolve cleanly.
        if lut_dir is not None:
            loaded_profiles = self._load_sd_luts(Path(lut_dir), loaded_profiles)
        if include_builtin_recipes:
            loaded_profiles = self._register_recipes(list(BUILTIN_RECIPES), "RCP", loaded_profiles)
        if recipe_dir is not None:
            loaded_profiles = self._load_sd_recipes(Path(recipe_dir), loaded_profiles)

        if menu_mode == "image_properties":
            self.menu = ImagePropertiesLutMenu(
                self.main,
                profiles=loaded_profiles,
                headline=headline or "FILM STYLE",
            )
        elif menu_mode == "main":
            self.menu = InteractiveLutMenu(
                self.main,
                profiles=loaded_profiles[:6],
                headline=headline or "FILM SIMULATION",
                theme=theme,
            )
        else:
            raise ValueError(f"unknown menu_mode {menu_mode!r} (expected 'main' or 'image_properties')")
        # Pre-register any external .cube LUTs & compiled recipes in the menu cache
        for key, cube in self.custom_luts.items():
            self.menu._lut_cache[key] = cube
        self.menu.install()

        # Mirror any loaded SD1:/LUTS/*.cube and SD1:/RECIPES/*.json into virtual FAT32 SD1
        if self.sd1 is not None:
            staged = False
            if lut_dir is not None and Path(lut_dir).is_dir():
                for path in sorted(Path(lut_dir).glob("[!.]*.cube")):
                    self.sd1.add_file(f"LUTS/{path.name}", path.read_bytes(), rebuild=False)
                    staged = True
            if recipe_dir is not None and Path(recipe_dir).is_dir():
                for path in sorted(Path(recipe_dir).glob("[!.]*.json")):
                    self.sd1.add_file(f"RECIPES/{path.name}", path.read_bytes(), rebuild=False)
                    staged = True
            if staged:
                self.sd1.rebuild()

        # Patch eMMC GPP3 ISP tables (R2Y_CC0_CM.bin / r2y.bin) once at boot time for
        # the initial active profile; live profile switching updates disp.lut + effects.
        active_recipe = self.recipes.get(self.menu.active_profile.preset_key)
        effective_r2y_patch = r2y_patch or (active_recipe.apply_to_r2y if active_recipe else None)
        if self.emmc is not None:
            init_lut = self.menu._get_lut(self.menu.active_profile.preset_key)
            self.emmc.populate_from_firmware(fw, lut=init_lut, r2y_patch=effective_r2y_patch)

        self._scene: tuple[int, int, bytes, bytes] | None = None
        self._guest_scene: tuple[int, int, bytes, bytes] | None = None
        self._scene_gen: int = 0
        self._written_scene_gen: int = -1
        self._written_y_head: bytes = b""
        self._written_uv_head: bytes = b""
        self._simulated_frame: SimulatedFrame | None = None
        self.shot_counter = 1000000
        self.shots_saved: list[Path] = []
        self.osd_flushes = 0
        self._osd_dirty = False
        self.sensor_mode: SensorMode = get_sensor_mode(sensor_mode)
        self.pro_sen.vd_period = vd_period_cycles(self.sensor_mode)
        self.focus_assist_enabled: bool = bool(focus_assist)
        self.peaking_color: str | None = peaking_color
        self.focus_assistant = FocusAssistant()
        self.last_focus_assessment: FocusAssessment | None = None

        self.main.on(GUI_FLUSH_FB, self._on_gui_flush, "virtual_m11_osd_flush")
        # Keep liveview scene refreshed in guest NV12 buffers on every ProSen VD
        self.pro_sen.on_vd = self._on_vd

    def _on_gui_flush(self, _mach) -> None:
        self.osd_flushes += 1
        self._osd_dirty = False

    def _unique_key(self, prefix: str, slug: str) -> str:
        base_key = f"{prefix}:{slug}"
        key = base_key
        suffix = 2
        while key in self.custom_luts or key in self.recipes:
            key = f"{base_key}_{suffix}"
            suffix += 1
        return key

    def _register_recipes(self, recipes: list[FilmRecipe], badge: str,
                          fallback: list[FilmProfile]) -> list[FilmProfile]:
        out: list[FilmProfile] = []
        for rcp in recipes:
            raw_slug = rcp.name.lower().replace("-", "_").replace(" ", "_")
            slug = re.sub(r"[^a-z0-9_]+", "_", raw_slug).strip("_") or "recipe"
            key = self._unique_key("recipe", slug)
            base_lut = self.custom_luts.get(rcp.base_sim)
            self.custom_luts[key] = rcp.compile_lut(base_lut=base_lut, size=17)
            self.recipes[key] = rcp
            out.append(FilmProfile(
                label=rcp.name[:18],
                preset_key=key,
                badge=badge,
                color_chrome=rcp.color_chrome,
                color_chrome_blue=rcp.color_chrome_blue,
                grain=rcp.grain,
                grain_size=rcp.grain_size,
            ))
        return out + fallback

    def _load_sd_recipes(self, recipe_dir: Path, fallback: list[FilmProfile]) -> list[FilmProfile]:
        """Scan ``recipe_dir`` for ``*.json`` film recipes and prepend them.

        Names starting with a dot are skipped: macOS leaves ``._name`` files on memory cards.
        """
        if not recipe_dir.is_dir():
            return fallback
        loaded = []
        for path in _files_with_suffix(recipe_dir, ".json"):
            try:
                recipe = FilmRecipe.load(path)
                if recipe.base_sim not in self.custom_luts:
                    preset_lut(recipe.base_sim, size=2)  # raises if the look does not exist
                loaded.append(recipe)
            except (OSError, TypeError, ValueError) as error:
                warnings.warn(f"skipping recipe {path}: {error}")
        return self._register_recipes(loaded, "SD1", fallback)

    def _load_sd_luts(self, lut_dir: Path, fallback: list[FilmProfile]) -> list[FilmProfile]:
        """Scan ``lut_dir`` for ``*.cube`` files and prepend them to the menu."""
        if not lut_dir.is_dir():
            return fallback
        sd_profiles: list[FilmProfile] = []
        for path in _files_with_suffix(lut_dir, ".cube"):
            try:
                cube = CubeLut.load(path)
            except (OSError, ValueError) as error:
                warnings.warn(f"skipping LUT {path}: {error}")
                continue
            key = self._unique_key("sd", path.stem)
            self.custom_luts[key] = cube
            label = (cube.title or path.stem)[:18]
            sd_profiles.append(FilmProfile(label, key, "SD1", color_chrome=0.25, grain=0.10))
        return sd_profiles + fallback

    def set_scene_nv12(self, y_plane: bytes, uv_plane: bytes,
                       width: int = 1536, height: int = 1024) -> None:
        """Install an NV12 frame as the live camera sensor/DISP video scene."""
        if width < 4 or height < 4 or (width & 1) or (height & 1):
            raise ValueError(f"NV12 dimensions must be even integers >= 4, got {width}x{height}")
        expected_y = width * height
        expected_uv = width * (height // 2)
        if len(y_plane) != expected_y:
            raise ValueError(f"y_plane length {len(y_plane)} != expected {expected_y} ({width}x{height})")
        if len(uv_plane) != expected_uv:
            raise ValueError(f"uv_plane length {len(uv_plane)} != expected {expected_uv} ({width}x{height // 2})")
        self._scene = (width, height, bytes(y_plane), bytes(uv_plane))
        # Saved photos use the scene as given; the LCD gets a copy that fits its buffer.
        self._guest_scene = _shrink_nv12(*self._scene, max_luma=self.UV_ADDR - self.Y_ADDR)
        self._scene_gen += 1
        self._simulated_frame = None
        self._write_scene_to_guest(force=True)

    def set_scene_chart(self, width: int = 1536, height: int = 1024) -> None:
        """Install the synthetic ColorChecker + gradient chart as the live scene."""
        y, uv = generate_test_chart_nv12(width, height)
        self.set_scene_nv12(y, uv, width, height)

    def set_scene_jpeg(self, jpeg_bytes: bytes) -> tuple[int, int]:
        """Decode a baseline JFIF/JPEG into NV12 and install it as the live scene."""
        w, h, y, uv = decode_jpeg_to_nv12(jpeg_bytes)
        self.set_scene_nv12(y, uv, w, h)
        return w, h

    def _write_scene_to_guest(self, *, force: bool = False) -> None:
        if self._guest_scene is None:
            return
        w, h, y, uv = self._guest_scene
        if not force and self._written_scene_gen == self._scene_gen:
            regs = self.disp.registers
            if (
                regs.get(0x4210) == self.Y_ADDR
                and regs.get(0x4220) == self.UV_ADDR
                and regs.get(0x4240) == w
                and regs.get(0x4250) == w
                and regs.get(0x4208) == (((h - 2) << 16) | (w - 2))
                and self.main.read(self.Y_ADDR, len(self._written_y_head)) == self._written_y_head
                and self.main.read(self.UV_ADDR, len(self._written_uv_head)) == self._written_uv_head
            ):
                return
        # Video framebuffers at 0x95400000+ are pure pixel data (never executable code).
        self.main.write(self.Y_ADDR, y, invalidate=False)
        self.main.write(self.UV_ADDR, uv, invalidate=False)
        self.disp.registers[0x4210] = self.Y_ADDR
        self.disp.registers[0x4220] = self.UV_ADDR
        self.disp.registers[0x4240] = w
        self.disp.registers[0x4250] = w
        self.disp.registers[0x4208] = ((h - 2) << 16) | (w - 2)
        self._written_scene_gen = self._scene_gen
        self._written_y_head = y[:16]
        self._written_uv_head = uv[:16]

    def _on_vd(self, _pro_sen) -> None:
        # Refresh the live NV12 frame if img_manager cleared it during liveview start
        if self._scene is not None:
            self._write_scene_to_guest()

    def set_sensor_mode(self, mode: str | SensorMode) -> SensorMode:
        """Select a Leica M11 / Q2M sensor readout mode and sync ``ProSen.vd_period``."""
        self.sensor_mode = get_sensor_mode(mode)
        self.pro_sen.vd_period = vd_period_cycles(self.sensor_mode)
        return self.sensor_mode

    def set_focus_assist(self, enabled: bool = True, *,
                         peaking_color: str | None = None) -> None:
        """Enable/disable Live View focus assistance and optionally set peaking color."""
        self.focus_assist_enabled = bool(enabled)
        if peaking_color is not None:
            self.peaking_color = peaking_color

    def set_scene_simulated(self, width: int = 1080, height: int = 720, *,
                            focus_distance_m: float | None = None,
                            optics=None,
                            include_pdaf: bool = False,
                            **kwargs) -> SimulatedFrame:
        """Render an optically simulated scene in the active sensor mode into Live View."""
        if focus_distance_m is None:
            focus_distance_m = optics.focus_distance_m if optics is not None else 2.0
        sim = SensorSimulator(mode=self.sensor_mode, optics=optics)
        frame = sim.render_scene_nv12(
            width=width,
            height=height,
            focus_distance_m=focus_distance_m,
            include_pdaf=include_pdaf,
            **kwargs,
        )
        assert frame.y_plane is not None and frame.uv_plane is not None
        self.set_scene_nv12(bytes(frame.y_plane), bytes(frame.uv_plane), width, height)
        self._simulated_frame = frame
        return frame

    def analyze_focus(self, *, focus_position: float | None = None,
                      pdaf_left: bytes | bytearray | None = None,
                      pdaf_right: bytes | bytearray | None = None,
                      use_pdaf: bool = True,
                      use_dfd: bool = False,
                      **kwargs) -> FocusAssessment:
        """Run subject detection and front/back/in-focus analysis on the current live scene."""
        if self._simulated_frame is not None:
            frame = self._simulated_frame
            assessment = self.focus_assistant.analyze_simulated_frame(
                frame,
                use_pdaf=use_pdaf,
                use_dfd=use_dfd,
                focus_position=focus_position,
                pdaf_left=pdaf_left if pdaf_left is not None else (frame.pdaf_left if use_pdaf else None),
                pdaf_right=pdaf_right if pdaf_right is not None else (frame.pdaf_right if use_pdaf else None),
                **kwargs,
            )
        else:
            if self._scene is None:
                self.set_scene_chart()
            assert self._scene is not None
            w, h, y_plane, uv_plane = self._scene
            assessment = self.focus_assistant.analyze_nv12(
                y_plane, uv_plane, w, h,
                focus_position=focus_position,
                pdaf_left=pdaf_left,
                pdaf_right=pdaf_right,
                use_pdaf=use_pdaf,
                use_dfd=use_dfd,
                **kwargs,
            )
        self.last_focus_assessment = assessment
        return assessment

    def render_liveview_with_focus_hud(
        self,
        path: str | Path | None = None,
        *,
        peaking_color: str | None = None,
        peaking_threshold: int = 52,
        show_loupe: bool = True,
        loupe_zoom: int = 2,
        apply_lut: bool = False,
        assessment: FocusAssessment | None = None,
        **analyze_kwargs,
    ) -> tuple[bytearray, FocusAssessment]:
        """Render the current live scene with subject box, peaking, focus bar, and loupe."""
        if assessment is None:
            assessment = self.analyze_focus(**analyze_kwargs)
        if self._simulated_frame is not None:
            w, h = self._simulated_frame.width, self._simulated_frame.height
            rgba: bytes | bytearray = self._simulated_frame.rgba
        else:
            if self._scene is None:
                self.set_scene_chart()
            assert self._scene is not None
            w, h, y_plane, uv_plane = self._scene
            rgba = nv12_to_rgba(y_plane, uv_plane, w, h)
        if apply_lut:
            prof = self.menu.active_profile
            active_lut = self.disp.lut or self.menu._get_lut(prof.preset_key)
            rgba = active_lut.apply_rgba(rgba)
        badge = f"{self.sensor_mode.camera} {self.sensor_mode.key}"
        color = self.peaking_color if peaking_color is None else peaking_color
        hud = render_focus_hud(
            rgba, w, h, assessment,
            peaking_color=color,
            peaking_threshold=peaking_threshold,
            sensor_mode_label=badge,
            loupe_zoom=loupe_zoom,
            show_loupe=show_loupe,
        )
        if path is not None:
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(encode_png(w, h, bytes(hud)))
        return hud, assessment

    # ---- Camera Controls ----------------------------------------------------

    def open_menu(self) -> None:
        self._osd_dirty = True
        self.menu.show()

    def wait_for_osd_flush(self, min_flushes: int = 1, *,
                           max_instructions: int = 20_000_000,
                           step_instructions: int = 200_000) -> bool:
        """Run the rig until at least ``min_flushes`` new ``GUI_FLUSH_FB`` calls complete."""
        if isinstance(step_instructions, bool) or step_instructions < 1:
            raise ValueError(f"step_instructions must be >= 1, got {step_instructions}")
        if min_flushes <= 0:
            return True
        target = self.osd_flushes + min_flushes
        spent = 0
        while self.osd_flushes < target and spent < max_instructions:
            budget = min(step_instructions, max_instructions - spent)
            before_time = self.main.time
            _, res = self.rig.run(max_instructions=budget)
            progressed = res.instructions or max(0, self.main.time - before_time)
            spent += progressed if progressed > 0 else budget
            if res.reason in ("fault", "stopped", "all waiting", "waiting on hardware", "hot loop"):
                break
        return self.osd_flushes >= target

    def stage_sd_file(self, path: str, data: bytes, *,
                      rebuild: bool = True, force_rebuild: bool = False) -> None:
        """Place a file onto the virtual FAT32 SD1 card before guest writes.

        After the RTOS writes to SD1, ``rebuild=True`` raises ``RuntimeError``
        unless ``force_rebuild=True`` is explicitly passed.
        """
        if self.sd1 is None:
            raise RuntimeError("no virtual SD1 card attached")
        self.sd1.add_file(path, data, rebuild=rebuild, force_rebuild=force_rebuild)

    def send_hsk(self, cmd: str) -> None:
        """Send an HSK debug console command over the PMC UART."""
        pmc_uart = self.main.models.get("pmc_uart")
        if pmc_uart is not None:
            pmc_uart.feed(cmd.rstrip("\r\n") + "\n")

    def open_firmware_menu(self) -> None:
        self._osd_dirty = True
        self.send_hsk("gui_show_screen;Menu_Firmware")

    def check_sd_firmware(self) -> None:
        self.send_hsk("hsk_fw_update;check_sd_for_fw")

    def start_sd_firmware_update(self, filename: str) -> None:
        self.send_hsk(f"hsk_fw_update;update_from_sd;{filename}")

    def press_key(self, key_name: str) -> None:
        self._osd_dirty = True
        self.menu.send_key(key_name)

    def touch(self, x: int, y: int, *, pressed: bool = True) -> None:
        """Inject a BOE TD4320 touchscreen event at ``(x, y)`` over I2C2 + IRQ 95."""
        self.touch_dev.inject_touch(x, y, pressed=pressed)

    def capture_screen(self, path: str | Path, width: int = 1080, height: int = 720,
                       *, wait_osd: bool = False) -> Path:
        """Save the live LCD view (scene + active LUT + film effects + real M11 OSD)."""
        if width <= 0 or height <= 0:
            raise ValueError(f"capture dimensions must be positive, got {width}x{height}")
        if wait_osd and self._osd_dirty:
            self.wait_for_osd_flush(1)
        self._write_scene_to_guest()
        if self.main.is_mapped(0x4331B490):
            # The firmware draws into 0x4331B490 and copies it, finished, to the displayed buffer.
            back = self.disp.registers.get(0x7440, 0) or self.main.read_u32(0x4331B490) or 0x45500050
            raw_w = self.main.read_u32(0x4331B49C)
            raw_h = self.main.read_u32(0x4331B4A0)
            osd_w = min(raw_w, 1280) if raw_w else 1280
            osd_h = min(raw_h, 960) if raw_h else 960
        else:
            back = self.disp.registers.get(0x7440, 0)
            osd_w, osd_h = 1280, 960
        if back and not self.main.is_mapped(back):
            back = 0
        stride = osd_w * 2
        prof = self.menu.active_profile
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not back or (width <= osd_w and height <= osd_h):
            self.disp.save_composite_png(
                out, width=width, height=height,
                osd_address=back, osd_stride=stride, osd_fmt="rgba4444",
                color_chrome=prof.color_chrome,
                color_chrome_blue=prof.color_chrome_blue,
                grain=prof.grain,
                grain_size=prof.grain_size,
                contrast=prof.contrast,
            )
            return out

        bg = bytearray(self.disp.capture_composite_rgba(
            width=width, height=height, osd_address=0,
            color_chrome=prof.color_chrome,
            color_chrome_blue=prof.color_chrome_blue,
            grain=prof.grain,
            grain_size=prof.grain_size,
            contrast=prof.contrast,
        ))
        cw = min(width, osd_w)
        ch = min(height, osd_h)
        osd = self.disp.capture_rgba(back, cw, ch, stride=stride, fmt="rgba4444", lut=False)
        for y in range(ch):
            bg_off = y * width * 4
            osd_off = y * cw * 4
            blended_row = blend_osd_over_rgba(
                bytes(bg[bg_off : bg_off + cw * 4]),
                osd[osd_off : osd_off + cw * 4],
                cw, 1,
            )
            bg[bg_off : bg_off + cw * 4] = blended_row
        out.write_bytes(encode_png(width, height, bytes(bg)))
        return out

    def shutter_release(self, sd_root: str | Path = "work/sd1", *,
                        save_dng: bool = False) -> Path:
        """Trigger real M11 ``K_Release_1``/``K_Release_2`` and save a full-res graded photo.

        When ``save_dng=True``, also writes a 14-bit uncompressed Leica M11 RGGB
        Bayer RAW file (``L1000001.DNG``) alongside the graded PNG with the active
        film recipe metadata embedded in ``ImageDescription``.
        """
        self.menu.send_key("K_Release_1")
        self.menu.send_key("K_Release_2")
        if self._scene is None:
            self.set_scene_chart()
        self._write_scene_to_guest()
        assert self._scene is not None
        w, h, y, uv = self._scene
        raw_rgba = nv12_to_rgba(y, uv, w, h)
        prof = self.menu.active_profile
        active_lut = self.disp.lut or self.menu._get_lut(prof.preset_key)
        rgba = active_lut.apply_rgba(raw_rgba)
        if (
            prof.color_chrome > 0.0
            or prof.color_chrome_blue > 0.0
            or prof.grain > 0.0
            or prof.contrast != 0.0
        ):
            rgba = apply_film_effects(
                rgba, w, h,
                color_chrome=prof.color_chrome,
                color_chrome_blue=prof.color_chrome_blue,
                grain=prof.grain,
                grain_size=prof.grain_size,
                contrast=prof.contrast,
            )

        png_bytes = encode_png(w, h, rgba, compress_level=1)
        dng_bytes: bytes | None = None
        if save_dng:
            from .dng import encode_dng, rgba_to_bayer14_rggb
            recipe = self.recipes.get(prof.preset_key)
            meta = {
                "profile": prof.label,
                "preset_key": prof.preset_key,
                "color_chrome": prof.color_chrome,
                "color_chrome_blue": prof.color_chrome_blue,
                "grain": prof.grain,
                "grain_size": prof.grain_size,
                "contrast": prof.contrast,
            }
            if recipe is not None:
                meta.update({
                    "base_sim": recipe.base_sim,
                    "highlight_tone": recipe.highlight_tone,
                    "shadow_tone": recipe.shadow_tone,
                    "color": recipe.color,
                    "wb_shift_r": recipe.wb_shift_r,
                    "wb_shift_b": recipe.wb_shift_b,
                })
            bayer = rgba_to_bayer14_rggb(raw_rgba, w, h)
            dng_bytes = encode_dng(
                bayer, w, h,
                description=json.dumps(meta, separators=(",", ":")),
            )

        safe_key = _sanitize_filename_token(prof.preset_key)
        dcim = Path(sd_root) / "DCIM" / "100LEICA"
        saved = [int(m[1]) for p in dcim.glob("L*") if (m := re.match(r"L(\d{7,})[_.]", p.name))]
        next_shot = max([self.shot_counter, *saved]) + 1
        dcim.mkdir(parents=True, exist_ok=True)
        out = dcim / f"L{next_shot}_{safe_key}.png"
        dng_path = dcim / f"L{next_shot}.DNG"
        out.write_bytes(png_bytes)
        if dng_bytes is not None:
            try:
                dng_path.write_bytes(dng_bytes)
            except BaseException:
                out.unlink(missing_ok=True)
                raise
        self.shot_counter = next_shot
        self.shots_saved.append(out)
        if dng_bytes is not None:
            self.shots_saved.append(dng_path)
        return out
