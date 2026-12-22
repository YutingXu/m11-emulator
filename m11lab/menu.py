# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Live Leica M11 GUI menu customization and debug-screen helpers.

The M11's NEBULA RTOS renders menus with a pure ARM/NEON RGBA4444 software
rasterizer using UTF-32LE (``wchar_t``) strings via ``0x4110059c``
(``gui_WidgetSetTextPrintf``) and an RGBA4444 theme palette at ``0x42168040``.

This module provides:
- ``unlock_debug_commands(machine)``: enables Leica's built-in HSK debug
  commands (``gui_show_screen``, ``sys_key_event``, ``per_keys``, etc.).
- ``MenuEntry`` / ``MenuTheme`` / ``MenuCustomizer``: customize the live
  ``Menu_Main`` screen headline, up to 6 entries (label, value, state),
  selected row, and RGBA4444 accent/text colors directly in guest memory.
- ``patch_ui_strings(machine, mapping)``: safely patch UTF-32LE UI localization
  strings inside the RTOS text table in guest RAM.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# M11 2.6.4 addresses verified against LEICA_M11_2.6.4.FW
HSK_CMD_ENABLED_CHECK = 0x4111F338
GUI_SET_TEXT_PRINTF = 0x4110059C
GUI_SET_TEXT = 0x411007FC
MENU_ROW_STATE_DISPATCH = 0x410B8DE8
SYS_KEY_EVENT = 0x410B84EC
GUI_SHOW_SCREEN = 0x4109F328
GUI_FLUSH_FB = 0x41102FB0
GUI_FB_DESC = 0x4331B490
GUI_ACTIVE_SCREEN_VA = 0x4331B454   # uint8 active screen ID (0x41101f00)
IMG_PROP_UPDATE_HANDLER = 0x410AB864

SCREEN_MENU_MAIN = 5
SCREEN_MENU_FIRMWARE = 25
SCREEN_MENU_IMAGE_PROPERTIES = 35

STR_HEADLINE_VA = 0x42169740        # L"HEADLINE"
STR_ENTRY_FMT_VA = 0x421696B4       # L"Entry %d"
STR_VALUE_FMT_VA = 0x421696D8       # L"%d"

PALETTE_ACCENT_VA = 0x4216806C      # Active row underline (default Leica Red 0xF00F)
PALETTE_SELECTED_VA = 0x42168050    # Selected row text (default White 0xFFFF)
PALETTE_NORMAL_VA = 0x42168048      # Normal row text (default Grey 0x888F)
PALETTE_DISABLED_VA = 0x4216804C    # Disabled row text (default Dark Grey 0x444F)
PALETTE_DIVIDER_VA = 0x42168068     # Inactive row divider (default 0x222F)

# Live GUI widget descriptor table verified in LEICA_M11_2.6.4.FW (0x411007FC)
WIDGET_TABLE_BASE = 0x430B4E7C
WIDGET_STRIDE = 0xBC
WIDGET_COUNT = 0x8E3
WIDGET_DIRTY_OFF = 0x68             # 1 = needs redraw (0x410fefe0)
WIDGET_TYPE_OFF = 0x69              # 4 = text widget
WIDGET_TEXT_PTR_OFF = 0x84          # pointer to UTF-32LE wchar_t string
WIDGET_MAX_LEN_OFF = 0x8C           # max character capacity for formatted text
WIDGET_COLOR_OFF = 0x90             # 16-bit RGBA4444 foreground color
GUI_REDRAW_FLAG_VA = 0x4331B450     # 1 = compositor redraw needed (0x410ff08c)

MAX_MENU_LABEL_LEN = 30
MAX_MENU_VALUE_LEN = 20

# Native screen #5 (Menu_Main) text widget IDs
MENU_MAIN_HEADLINE_WID = 0x4DB
MENU_MAIN_ROW_WIDS = tuple((0x3CC + i * 0x0C, 0x3CE + i * 0x0C) for i in range(6))

# Native screen #35 (Menu_Image_Properties, root widget 0x4ec) text widget IDs.
# The firmware numbers these widgets from the bottom of the 1080x720 display up; rows here run from
# the top down, so that Down moves the highlight down.
IMG_PROP_HEADLINE_WID = 0x4F1       # top-left headline (x=44..1079, y=0..90)
IMG_PROP_ROW_WIDS = (
    (0x57C, 0x5B9),                 # Row 0 (y=252..354, top): Film Style / LUT preset + right box
    (0x565, 0x5A6),                 # Row 1 (y=369..471):      Contrast label + right box
    (0x54E, 0x593),                 # Row 2 (y=486..588):      Color Chrome label + right box
    (0x513, 0x52A),                 # Row 3 (y=603..705):      Film Grain label + right box
)
IMG_PROP_FOOTER_WID = 0x5CC         # upper-right badge above Row 0 (x=720..885, y=135..237)
IMG_PROP_OWNED_WIDS = (
    IMG_PROP_HEADLINE_WID,
    *(wid for pair in IMG_PROP_ROW_WIDS for wid in pair),
    IMG_PROP_FOOTER_WID,
)

# Native screen #41 (FWUpdate, root widget 0x15a) text widget IDs
FW_UPDATE_TITLE_WID = 0x15C
FW_UPDATE_DETAIL_WID = 0x15E

# Safe scratch pool in upper SDRAM above GUI framebuffers (0x45500050 / 0x457580b0)
DEFAULT_STRING_POOL = 0x45F00000
DEFAULT_IMG_PROP_POOL = 0x45F10000

UI_STRING_TABLE_START = 0x416D800C
UI_STRING_TABLE_END = 0x41734DC4      # stops before "GUI DRAW:" / ASCII screen name table at 0x41734E00


def rgba4444(r: int, g: int, b: int, a: int = 255) -> int:
    """Pack 8-bit RGBA components into Leica M11's 16-bit RGBA4444 pixel word."""
    return (((r >> 4) & 0xF) << 12) | (((g >> 4) & 0xF) << 8) | (((b >> 4) & 0xF) << 4) | ((a >> 4) & 0xF)


def encode_utf32le(text: str) -> bytes:
    """Encode a Python string as null-terminated UTF-32LE (guest ``wchar_t``)."""
    return text.encode("utf-32-le") + b"\x00\x00\x00\x00"


@dataclass
class MenuEntry:
    """One row on a customized M11 menu screen."""

    label: str
    value: str = ""
    state: str = "normal"  # "selected", "normal", or "disabled"


@dataclass
class MenuTheme:
    """RGBA4444 color theme for the M11 menu screen."""

    accent: int = 0xF00F      # Leica Red underline
    selected: int = 0xFFFF    # Bright white active text
    normal: int = 0x999F      # Light grey inactive text
    disabled: int = 0x444F    # Dim grey disabled text
    divider: int = 0x222F     # Subtle row divider


def unlock_debug_commands(machine) -> None:
    """Allow Leica's built-in HSK debug commands (e.g. ``gui_show_screen``) to run."""
    def _allow(mach):
        if mach.reg("r3") != 1:
            mach.set_reg("r3", 1)

    machine.on(HSK_CMD_ENABLED_CHECK, _allow, "unlock_hsk_debug_cmds")


def patch_ui_strings(machine, replacements: dict[str, str],
                     start: int = UI_STRING_TABLE_START,
                     end: int = UI_STRING_TABLE_END) -> dict[str, int]:
    """Patch null-terminated UTF-32LE strings in guest RAM safely in-place.

    Each ``old_text`` must be non-empty, each replacement must be no longer
    (in code points) than the original string, and matches must start on a
    4-byte NUL boundary (or ``start`` when ``start - 4`` is unmapped) without
    transitive chaining across entries. Returns ``{old: count}``.
    """
    if end <= start:
        raise ValueError(f"invalid table range {start:#x}..{end:#x}")
    if start % 4 != 0:
        raise ValueError(f"start address must be 4-byte aligned, got {start:#x}")
    for old_text, new_text in replacements.items():
        if not old_text or "\x00" in old_text:
            raise ValueError("old_text in patch_ui_strings must be a non-empty string without NUL")
        if len(new_text) > len(old_text):
            raise ValueError(
                f"replacement {new_text!r} ({len(new_text)} chars) exceeds "
                f"slot for {old_text!r} ({len(old_text)} chars)"
            )

    start_has_nul = (
        not (start >= 4 and machine.is_mapped(start - 4) and machine.is_mapped(start - 1))
        or machine.read(start - 4, 4) == b"\x00\x00\x00\x00"
    )
    orig = machine.read(start, end - start)
    out = bytearray(orig)
    counts: dict[str, int] = {}
    for old_text, new_text in replacements.items():
        needle = encode_utf32le(old_text)
        padded = new_text.encode("utf-32-le") + b"\x00\x00\x00\x00" * (len(old_text) - len(new_text) + 1)
        pos = 0
        hits = 0
        while True:
            idx = orig.find(needle, pos)
            if idx < 0:
                break
            if idx % 4 == 0 and (
                (idx == 0 and start_has_nul)
                or (idx > 0 and orig[idx - 4 : idx] == b"\x00\x00\x00\x00")
            ):
                out[idx : idx + len(needle)] = padded
                hits += 1
            pos = idx + 4
        counts[old_text] = hits
    if any(counts.values()):
        machine.write(start, bytes(out))
    return counts


class MenuCustomizer:
    """Customize the M11's live ``Menu_Main`` screen headline, rows, and colors.

    Usage::

        custom = MenuCustomizer(
            machine,
            headline="FILM LOOKS (LUT)",
            entries=[
                MenuEntry("Warm Classic", "3D 17x17", "normal"),
                MenuEntry("Cool Cinema", "ACTIVE", "selected"),
                MenuEntry("Silver Mono", "3D 17x17", "normal"),
                MenuEntry("Vivid", "3D 17x17", "normal"),
                MenuEntry("Teal Cinema", "3D 17x17", "normal"),
                MenuEntry("Import .CUBE", "SD1", "normal"),
            ],
        )
        custom.install()
    """

    _POOL_BANK_SIZE = 0x2000

    def __init__(self, machine, headline: str = "CUSTOM MENU",
                 entries: list[MenuEntry] | None = None,
                 theme: MenuTheme | None = None,
                 pool_base: int = DEFAULT_STRING_POOL,
                 require_active_screen: bool = True):
        self.machine = machine
        self.headline = headline
        self.entries: list[MenuEntry] = list(entries or [])
        self.theme = theme or MenuTheme()
        self.pool_base = pool_base
        self.require_active_screen = require_active_screen
        self._pool_bank = 0
        self._headline_va = 0
        self._label_vas: list[int] = []
        self._value_vas: list[int] = []
        self._installed = False
        self.flushes = 0

    def _is_menu_main_active(self, mach) -> bool:
        if not self.require_active_screen:
            return True
        if not mach.is_mapped(GUI_ACTIVE_SCREEN_VA):
            return True
        return mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] == SCREEN_MENU_MAIN

    def _escape_fmt(self, text: str) -> str:
        return text.replace("%", "%%")

    def _widget_cap(self, wid: int, default_max: int) -> int:
        w_addr = WIDGET_TABLE_BASE + wid * WIDGET_STRIDE
        if self.machine.is_mapped(w_addr + WIDGET_MAX_LEN_OFF + 3):
            cap = self.machine.read_u32(w_addr + WIDGET_MAX_LEN_OFF)
            if 0 < cap < default_max:
                return cap
        return default_max

    def sync_to_guest(self) -> None:
        """Write UTF-32LE strings and RGBA4444 theme colors into guest RAM."""
        bank_base = self.pool_base + self._pool_bank * self._POOL_BANK_SIZE
        self._pool_bank ^= 1
        cursor = bank_base

        def alloc_str(s: str, *, escape_fmt: bool) -> int:
            nonlocal cursor
            payload = self._escape_fmt(s) if escape_fmt else s
            raw = encode_utf32le(payload)
            if cursor + len(raw) > bank_base + self._POOL_BANK_SIZE:
                raise ValueError(f"MenuCustomizer string pool overflow at {cursor:#x}")
            va = cursor
            self.machine.write(va, raw)
            cursor += (len(raw) + 15) & ~15
            return va

        self._headline_va = alloc_str(self.headline, escape_fmt=False)
        self._label_vas = []
        self._value_vas = []
        for idx in range(6):
            lbl_wid, val_wid = MENU_MAIN_ROW_WIDS[idx]
            if idx < len(self.entries):
                entry = self.entries[idx]
                lbl = entry.label[: self._widget_cap(lbl_wid, MAX_MENU_LABEL_LEN)]
                val = entry.value[: self._widget_cap(val_wid, MAX_MENU_VALUE_LEN)]
            else:
                lbl, val = "", ""
            self._label_vas.append(alloc_str(lbl, escape_fmt=True))
            self._value_vas.append(alloc_str(val, escape_fmt=True))

        # Patch RGBA4444 theme palette in guest RAM
        t = self.theme
        self.machine.write(PALETTE_ACCENT_VA, t.accent.to_bytes(2, "little"))
        self.machine.write(PALETTE_SELECTED_VA, t.selected.to_bytes(2, "little"))
        self.machine.write(PALETTE_NORMAL_VA, t.normal.to_bytes(2, "little"))
        self.machine.write(PALETTE_DISABLED_VA, t.disabled.to_bytes(2, "little"))
        self.machine.write(PALETTE_DIVIDER_VA, t.divider.to_bytes(2, "little"))

        # Explicitly mark headline (0x4DB) and row widgets (0x3CC..0x40A) dirty
        wids = (MENU_MAIN_HEADLINE_WID,) + tuple(wid for pair in MENU_MAIN_ROW_WIDS for wid in pair)
        last_dirty = WIDGET_TABLE_BASE + max(wids) * WIDGET_STRIDE + WIDGET_DIRTY_OFF
        if self.machine.is_mapped(WIDGET_TABLE_BASE) and self.machine.is_mapped(last_dirty):
            for wid in wids:
                self.machine.write(WIDGET_TABLE_BASE + wid * WIDGET_STRIDE + WIDGET_DIRTY_OFF, b"\x01")
        if self.machine.is_mapped(GUI_REDRAW_FLAG_VA):
            self.machine.write(GUI_REDRAW_FLAG_VA, b"\x01")

    def update(self, *, headline: str | None = None,
               entries: list[MenuEntry] | None = None,
               theme: MenuTheme | None = None) -> None:
        """Update headline, entries, or theme live and sync to guest RAM."""
        if headline is not None:
            self.headline = headline
        if entries is not None:
            self.entries = list(entries)
        if theme is not None:
            self.theme = theme
        self.sync_to_guest()

    def install(self, *, unlock_debug: bool = True) -> None:
        """Install hooks on the M11 GUI engine to render the custom menu."""
        if self._installed:
            self.sync_to_guest()
            return
        self._installed = True
        self.sync_to_guest()
        if unlock_debug:
            unlock_debug_commands(self.machine)

        def on_set_text(mach):
            if not self._is_menu_main_active(mach):
                return
            fmt = mach.reg("r1")
            if fmt == STR_HEADLINE_VA and self._headline_va:
                mach.set_reg("r1", self._headline_va)
            elif fmt == STR_ENTRY_FMT_VA:
                idx = mach.reg("r2") - 1
                if 0 <= idx < len(self._label_vas):
                    mach.set_reg("r1", self._label_vas[idx])
            elif fmt == STR_VALUE_FMT_VA:
                idx = mach.reg("r2") - 1
                if 0 <= idx < len(self._value_vas):
                    mach.set_reg("r1", self._value_vas[idx])

        def on_row_state(mach):
            if not self._is_menu_main_active(mach):
                return
            # At 0x410b8de8: r3 = row index (0..5); firmware switches on r3:
            # 1 -> selected (white + accent underline), 2 -> disabled, 0 -> normal,
            # other -> default (normal + red divider).
            idx = mach.reg("r3")
            if 0 <= idx < len(self.entries):
                st = self.entries[idx].state
                if st == "selected":
                    mach.set_reg("r3", 1)
                elif st == "disabled":
                    mach.set_reg("r3", 2)
                else:
                    mach.set_reg("r3", 0)
            elif len(self.entries) <= idx < 6:
                mach.set_reg("r3", 0)

        def on_flush(_mach):
            self.flushes += 1

        self.machine.on(GUI_SET_TEXT_PRINTF, on_set_text, "menu_custom_text")
        self.machine.on(GUI_SET_TEXT, on_set_text, "menu_custom_headline")
        self.machine.on(MENU_ROW_STATE_DISPATCH, on_row_state, "menu_custom_row_state")
        self.machine.on(GUI_FLUSH_FB, on_flush, "menu_custom_flush")

    def show(self, screen: str = "Menu_Main") -> None:
        """Feed ``gui_show_screen;<screen>`` over the PMC UART debug console."""
        pmc_uart = self.machine.models.get("pmc_uart")
        if pmc_uart is not None:
            pmc_uart.feed(f"gui_show_screen;{screen}\n")


def lut_menu_entries(active_name: str = "Cool Cinema") -> list[MenuEntry]:
    """Build a 6-row film looks / 3D LUT selector menu with ``active_name`` highlighted."""
    items = [
        ("Warm Classic", "3D 17x17"),
        ("Cool Cinema", "3D 17x17"),
        ("Silver Mono", "3D 17x17"),
        ("Vivid", "3D 17x17"),
        ("Teal Cinema", "3D 17x17"),
        ("Custom .CUBE LUT", "SD1"),
    ]
    out: list[MenuEntry] = []
    for label, badge in items:
        if label.lower() == active_name.lower():
            out.append(MenuEntry(label, "ACTIVE", "selected"))
        else:
            out.append(MenuEntry(label, badge, "normal"))
    return out


@dataclass
class FilmProfile:
    """A selectable film look or recipe LUT + spatial effect profile."""

    label: str
    preset_key: str
    badge: str = "3D LUT"
    color_chrome: float = 0.0
    color_chrome_blue: float = 0.0
    grain: float = 0.0
    grain_size: str = "small"
    contrast: float = 0.0


DEFAULT_FILM_PROFILES: tuple[FilmProfile, ...] = (
    FilmProfile("Muted Slide", "muted_slide", "CC+G", color_chrome=0.45, grain=0.15),
    FilmProfile("Street Print", "street_print", "CC+G", color_chrome=0.55, grain=0.25),
    FilmProfile("Vivid Slide", "vivid_slide", "VIVID", color_chrome=0.60, grain=0.05),
    FilmProfile("Flat Cinema", "flat_cinema", "CINE", color_chrome=0.20, grain=0.20),
    FilmProfile("Fine Mono", "fine_mono", "B&W+G", color_chrome=0.0, grain=0.55),
    FilmProfile("Standard Slide", "standard_slide", "STD", color_chrome=0.15, grain=0.0),
)


class _LutMenuBase:
    """Shared LUT lookup, display binding, and UART key-event helpers for live menus."""

    machine: object
    profiles: list[FilmProfile]
    active: int
    lut_size: int
    require_active_screen: bool
    _lut_cache: dict[str, object]

    def _get_lut(self, preset_key: str):
        if preset_key not in self._lut_cache:
            from .lut import preset_lut
            self._lut_cache[preset_key] = preset_lut(preset_key, size=self.lut_size)
        return self._lut_cache[preset_key]

    def _apply_active_lut(self) -> None:
        disp = self.machine.models.get("disp")
        if disp is not None:
            disp.lut = self._get_lut(self.profiles[self.active].preset_key)

    def _is_target_screen_active(self, mach, expected_screen: int) -> bool:
        if not self.require_active_screen:
            return True
        if not mach.is_mapped(GUI_ACTIVE_SCREEN_VA):
            return True
        return mach.read(GUI_ACTIVE_SCREEN_VA, 1)[0] == expected_screen

    @staticmethod
    def _read_key_event(mach) -> str:
        arg_ptr = mach.reg("r0")
        if not arg_ptr or not mach.is_mapped(arg_ptr):
            return ""
        return mach.read_cstring(arg_ptr, 40).rstrip(";\r\n")

    def send_key(self, key_name: str) -> None:
        """Inject a Leica ``sys_key_event;<key_name>`` over the PMC UART debug console."""
        pmc_uart = self.machine.models.get("pmc_uart")
        if pmc_uart is not None:
            pmc_uart.feed(f"sys_key_event;{key_name}\n")


class InteractiveLutMenu(_LutMenuBase):
    """Interactive joystick-driven Film Simulation LUT menu on the live M11 GUI.

    Hooks ``sys_key_event`` (``0x410B84EC``) so ``K_Joystick_Up_Push``,
    ``K_Joystick_Down_Push``, and ``K_Joystick_Center_Push`` move the red
    selection bar, activate the chosen ``FilmProfile`` on ``machine.models['disp'].lut``,
    and trigger a fresh M11 GUI redraw when ``Menu_Main`` (screen #5) is active.
    """

    def __init__(self, machine, profiles: list[FilmProfile] | tuple[FilmProfile, ...] = DEFAULT_FILM_PROFILES,
                 headline: str = "FILM SIMULATION",
                 theme: MenuTheme | None = None,
                 lut_size: int = 17,
                 require_active_screen: bool = True):
        self.machine = machine
        self.profiles = list(profiles)[:6]
        if not self.profiles:
            raise ValueError("profiles must be non-empty")
        self.lut_size = lut_size
        self.require_active_screen = require_active_screen
        self.cursor = 0
        self.active = 0
        self._lut_cache: dict[str, object] = {}
        self.on_change = None
        self._installed = False
        self.customizer = MenuCustomizer(
            machine,
            headline=headline,
            entries=self._build_entries(),
            theme=theme or MenuTheme(),
            require_active_screen=require_active_screen,
        )

    @property
    def active_profile(self) -> FilmProfile:
        return self.profiles[self.active]

    def _build_entries(self) -> list[MenuEntry]:
        out: list[MenuEntry] = []
        for idx, prof in enumerate(self.profiles):
            val = "ACTIVE" if idx == self.active else prof.badge
            state = "selected" if idx == self.cursor else "normal"
            out.append(MenuEntry(prof.label, val, state))
        return out

    def handle_key(self, key_name: str) -> bool:
        """Process a Leica key event name and update cursor / active LUT."""
        if key_name in ("K_Joystick_Down_Push", "K_Joystick_Down_Clicked"):
            self.cursor = (self.cursor + 1) % len(self.profiles)
        elif key_name in ("K_Joystick_Up_Push", "K_Joystick_Up_Clicked"):
            self.cursor = (self.cursor - 1) % len(self.profiles)
        elif key_name in ("K_Joystick_Center_Push", "K_Joystick_Center_LongPush"):
            self.active = self.cursor
            self._apply_active_lut()
        else:
            return False
        self.customizer.update(entries=self._build_entries())
        if self.on_change is not None:
            self.on_change(self, key_name)
        return True

    def install(self) -> None:
        """Install menu customizer and joystick key-event hooks on ``machine``."""
        if self._installed:
            self.customizer.install(unlock_debug=True)
            self._apply_active_lut()
            return
        self._installed = True
        self.customizer.install(unlock_debug=True)
        self._apply_active_lut()

        def on_key_event(mach):
            if not self._is_target_screen_active(mach, SCREEN_MENU_MAIN):
                return
            key = self._read_key_event(mach)
            if key and self.handle_key(key):
                self.customizer.show("Menu_Main")
                mach.ret(0)

        self.machine.on(SYS_KEY_EVENT, on_key_event, "interactive_lut_menu_keys")

    def show(self) -> None:
        self.customizer.show("Menu_Main")


def set_widget_text(machine, widget_id: int, text_va: int,
                    color: int | None = None,
                    *, redraw: bool = True) -> None:
    """Update a live M11 GUI text widget descriptor and mark it dirty in guest RAM."""
    if not (0 <= widget_id < WIDGET_COUNT):
        raise ValueError(f"widget_id {widget_id:#x} out of range (0..{WIDGET_COUNT - 1:#x})")
    w_addr = WIDGET_TABLE_BASE + widget_id * WIDGET_STRIDE
    machine.write_u32(w_addr + WIDGET_TEXT_PTR_OFF, text_va)
    if color is not None:
        machine.write(w_addr + WIDGET_COLOR_OFF, (color & 0xFFFF).to_bytes(2, "little"))
    machine.write(w_addr + WIDGET_DIRTY_OFF, b"\x01")
    if redraw and machine.is_mapped(GUI_REDRAW_FLAG_VA):
        machine.write(GUI_REDRAW_FLAG_VA, b"\x01")


class ImagePropertiesLutMenu(_LutMenuBase):
    """Native ``Menu_Image_Properties`` (screen #35) Film Style + SD ``.cube`` LUT menu.

    Populates the real M11 ``Menu_Image_Properties`` text widgets (root ``0x4ec``)
    directly in the firmware's widget table (``0x430B4E7C``) while leaving
    ``Menu_Main`` completely stock:
    - Row 0 (``0x57C`` / ``0x5B9``): Film Style / SD1 ``.cube`` LUT selector
    - Row 1 (``0x565`` / ``0x5A6``): Contrast (``-2`` .. ``+2``)
    - Row 2 (``0x54E`` / ``0x593``): Color Chrome (``0%`` .. ``100%``)
    - Row 3 (``0x513`` / ``0x52A``): Film Grain (``0%`` .. ``100%``)
    - Badge (``0x5CC``): Mode tag (``LUT``)
    """

    _POOL_BANK_SIZE = 0x2000

    def __init__(self, machine,
                 profiles: list[FilmProfile] | tuple[FilmProfile, ...] = DEFAULT_FILM_PROFILES,
                 headline: str = "FILM STYLE",
                 lut_size: int = 17,
                 pool_base: int = DEFAULT_IMG_PROP_POOL,
                 require_active_screen: bool = True):
        self.machine = machine
        self.profiles = list(profiles)
        if not self.profiles:
            raise ValueError("profiles must be non-empty")
        self.headline = headline
        self.lut_size = lut_size
        self.pool_base = pool_base
        self.require_active_screen = require_active_screen
        self.active = 0
        self.focused_row = 0            # 0=Film Style, 1=Contrast, 2=Color Chrome, 3=Film Grain
        self.contrast = 0               # -2 .. +2
        self._lut_cache: dict[str, object] = {}
        self._pool_bank = 0
        self._widget_text_vas: dict[int, int] = {}
        self.on_change = None
        self._installed = False
        self._sync_profile_effects()

    def _sync_profile_effects(self) -> None:
        prof = self.profiles[self.active]
        self.color_chrome = prof.color_chrome
        self.color_chrome_blue = prof.color_chrome_blue
        self.grain = prof.grain
        self.grain_size = prof.grain_size
        self.contrast = max(-2, min(2, int(round(prof.contrast))))

    @property
    def active_profile(self) -> FilmProfile:
        prof = self.profiles[self.active]
        return FilmProfile(
            label=prof.label,
            preset_key=prof.preset_key,
            badge=prof.badge,
            color_chrome=self.color_chrome,
            color_chrome_blue=self.color_chrome_blue,
            grain=self.grain,
            grain_size=self.grain_size,
            contrast=float(self.contrast),
        )

    def select(self, profile: FilmProfile) -> None:
        """Show ``profile`` with its effect values, adding it to the list if its look is not there."""
        keys = [p.preset_key for p in self.profiles]
        if profile.preset_key not in keys:
            self._get_lut(profile.preset_key)          # raises if the look does not exist
            self.profiles.append(profile)
            keys.append(profile.preset_key)
        self.active = keys.index(profile.preset_key)
        self.color_chrome = profile.color_chrome
        self.color_chrome_blue = profile.color_chrome_blue
        self.grain = profile.grain
        self.grain_size = profile.grain_size
        self.contrast = max(-2, min(2, int(round(profile.contrast))))
        self._apply_active_lut()
        self.sync_to_guest()

    def sync_to_guest(self) -> None:
        """Write UTF-32LE strings into SDRAM and bind native ``Menu_Image_Properties`` widgets."""
        bank_base = self.pool_base + self._pool_bank * self._POOL_BANK_SIZE
        self._pool_bank ^= 1
        cursor = bank_base

        def alloc(s: str) -> int:
            nonlocal cursor
            raw = encode_utf32le(s)
            if cursor + len(raw) > bank_base + self._POOL_BANK_SIZE:
                raise ValueError(f"ImagePropertiesLutMenu string pool overflow at {cursor:#x}")
            va = cursor
            self.machine.write(va, raw)
            cursor += (len(raw) + 15) & ~15
            return va

        prof = self.profiles[self.active]
        src_badge = "SD1" if prof.preset_key.startswith("sd:") else prof.badge[:5]
        # Each row has a wide left bar (~18 chars) and a compact right box (~5 chars).
        rows = (
            (prof.label[:18], src_badge),
            ("Contrast", f"{self.contrast:+d}" if self.contrast else "0"),
            ("Color Chrome", f"{int(round(self.color_chrome * 100))}%"),
            ("Film Grain", f"{int(round(self.grain * 100))}%"),
        )
        wid_table_mapped = (
            self.machine.is_mapped(WIDGET_TABLE_BASE)
            and self.machine.is_mapped(
                WIDGET_TABLE_BASE + max(IMG_PROP_OWNED_WIDS) * WIDGET_STRIDE + WIDGET_COLOR_OFF + 1
            )
        )

        def bind(wid: int, text: str, color: int) -> None:
            va = alloc(text)
            self._widget_text_vas[wid] = va
            if wid_table_mapped:
                set_widget_text(self.machine, wid, va, color, redraw=False)

        bind(IMG_PROP_HEADLINE_WID, self.headline, rgba4444(255, 255, 255))
        for idx, ((label, val), (lbl_wid, val_wid)) in enumerate(zip(rows, IMG_PROP_ROW_WIDS)):
            col = rgba4444(255, 255, 255) if idx == self.focused_row else rgba4444(170, 170, 170)
            val_col = rgba4444(255, 48, 48) if idx == self.focused_row else rgba4444(255, 255, 255)
            bind(lbl_wid, label, col)
            bind(val_wid, val, val_col)
        bind(IMG_PROP_FOOTER_WID, "LUT", rgba4444(255, 255, 255))
        if self.machine.is_mapped(GUI_REDRAW_FLAG_VA) and (
            not self.machine.is_mapped(GUI_ACTIVE_SCREEN_VA)
            or self.machine.read(GUI_ACTIVE_SCREEN_VA, 1)[0] == SCREEN_MENU_IMAGE_PROPERTIES
        ):
            self.machine.write(GUI_REDRAW_FLAG_VA, b"\x01")

    def handle_key(self, key_name: str) -> bool:
        """Handle joystick navigation on ``Menu_Image_Properties``."""
        if key_name in ("K_Joystick_Down_Push", "K_Joystick_Down_Clicked"):
            self.focused_row = (self.focused_row + 1) % 4
        elif key_name in ("K_Joystick_Up_Push", "K_Joystick_Up_Clicked"):
            self.focused_row = (self.focused_row - 1) % 4
        elif key_name in ("K_Joystick_Right_Push", "K_Joystick_Right_Clicked",
                          "K_Joystick_Center_Push", "K_Joystick_Center_Clicked"):
            if self.focused_row == 0:
                self.active = (self.active + 1) % len(self.profiles)
                self._sync_profile_effects()
                self._apply_active_lut()
            elif self.focused_row == 1:
                self.contrast = min(2, self.contrast + 1)
            elif self.focused_row == 2:
                self.color_chrome = min(1.0, round(self.color_chrome + 0.15, 2))
            elif self.focused_row == 3:
                self.grain = min(1.0, round(self.grain + 0.15, 2))
        elif key_name in ("K_Joystick_Left_Push", "K_Joystick_Left_Clicked"):
            if self.focused_row == 0:
                self.active = (self.active - 1) % len(self.profiles)
                self._sync_profile_effects()
                self._apply_active_lut()
            elif self.focused_row == 1:
                self.contrast = max(-2, self.contrast - 1)
            elif self.focused_row == 2:
                self.color_chrome = max(0.0, round(self.color_chrome - 0.15, 2))
            elif self.focused_row == 3:
                self.grain = max(0.0, round(self.grain - 0.15, 2))
        else:
            return False
        self.sync_to_guest()
        if self.on_change is not None:
            self.on_change(self, key_name)
        return True

    def install(self) -> None:
        if self._installed:
            self.sync_to_guest()
            return
        self._installed = True
        unlock_debug_commands(self.machine)
        self.sync_to_guest()
        self._apply_active_lut()

        def on_set_text(mach):
            wid = mach.reg("r0")
            va = self._widget_text_vas.get(wid)
            if va:
                mach.set_reg("r1", va)

        def on_img_prop_update(_mach):
            self.sync_to_guest()

        def on_key_event(mach):
            if not self._is_target_screen_active(mach, SCREEN_MENU_IMAGE_PROPERTIES):
                return
            key = self._read_key_event(mach)
            if key and self.handle_key(key):
                self.show()
                mach.ret(0)

        self.machine.on(GUI_SET_TEXT, on_set_text, "image_properties_lut_text")
        self.machine.on(IMG_PROP_UPDATE_HANDLER, on_img_prop_update, "image_properties_lut_sync")
        self.machine.on(SYS_KEY_EVENT, on_key_event, "image_properties_lut_keys")

    def show(self) -> None:
        """Request a GUI redraw of native ``Menu_Image_Properties``."""
        pmc_uart = self.machine.models.get("pmc_uart")
        if pmc_uart is not None:
            pmc_uart.feed("gui_show_screen;Menu_Image_Properties\n")
