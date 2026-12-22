# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Firmware-verified sensor modes (Leica M11 & Q2M) and optical defocus simulator.

Firmware reverse-engineering provenance (strictly read-only inspection):

1. **Leica M11 (``firmware/LEICA_M11_2.6.4.FW`` — Sony IMX455)**:
   - Sensor identity: ``D_HW_IMAGE_SENSOR__NAME "SONY_IMX455"`` (RTOS ``0x4100d1ca``),
     driver ``"SONY_IMX_455"`` (``0x421b0144``), full-frame 36x24 mm BSI CMOS,
     3.76 um pitch, ``RGGB`` Bayer CFA.
   - 17 hardware IMX455 modes populated by ``0x41268270`` into ``0x4343a4e8+0x20``,
     paired with 26 SEN macro modes from ``img_macro_if_sen_init_sen_modes``
     (``0x411ed44c`` -> ``0x433743f0``) and ``img/data/default_sdm.bin`` (``SDMS``
     "Ludwig Sensor Data Map"):
     - All-pixel full-frame readout (``9600x6440`` total, ``9568x6368`` active):
       ``0-a`` (``0x00010000``, 16-bit, 4 fps, 251.338 ms),
       ``0-b`` (``0x00020000``, 14-bit, 9 fps, 106.892 ms),
       ``0-c`` (``0x00030000``/``01``/``02``, 12-bit, 9/15/30 fps),
       ``1-a``/``1-b``/``1-c`` (``0x00110000``/``12``/``13``, 2-Parallel ADC,
       16/14/12-bit at 2/5/9 fps).
     - Triple-Resolution DNG via SC2000A SRO VRB/HRB 5-stripe hardware resampling
       (strings ``0x4219b008..0x4219b0a4``, ``.data`` ``0x42d07230``/``7530``/``7830``):
       all three read full ``9568x6368`` 14-bit from IMX455 ->
       60MP L-DNG (``9/9``, SRO ``9536x6336``, DNG ``9528x6328``, JPG ``9504x6320``),
       36MP M-DNG (``7/9``, SRO ``7424x4936``, DNG ``7416x4928``, JPG ``7392x4898``),
       18MP S-DNG (``5/9``, SRO ``5280x3506``, DNG ``5272x3498``, JPG ``5248x3474``).
     - Live View & 1:1 Focus Loupe:
       ``9A-c`` (``0x00910000``, 3x3 weighted binning, ``3168x2124`` / PiP ``1536x1056``,
       12-bit, 60 fps, 16.664 ms),
       ``15-c`` (``0x01510000``, 3/5 V-sub + 3H binning, ``1536x1274``, 12-bit, 60 fps),
       ``0-c`` Zoom 2 (``0x00030001``, 12-bit 15 fps, 1:1 crop ``1536x1056`` @ ``(3000,3000)``),
       ``27-d`` Optical Liveview (``0x02710000..06``, 3/27 V-sub + 3H binning,
       ``1536x234``, 12-bit, 15/30/60/120/240/480/558 fps; 240 fps selected at power-on
       ``0x4126f3e0``).
     - Focus & PDAF: Focus Peaking (4 profiles @ ``0x42169f2c``), Focus Aid / 1:1 LV
       magnification (``START_FOCUS_AID`` @ ``0x42210b38``), mechanical rangefinder.
       Shared Maestro III symbols (``af_task_pdaf`` ``0x41181000``, ``af_task_contrast_af``
       ``0x411811e8``) exist in RTOS, but M11 IMX455 leaves ``set_pdaf_exposure_time``
       unsupported (``0x421af410``) and gates SRO PDAF off (``0x4219ab58``); all real
       M11 hardware modes have ``has_pdaf=False``.

2. **Leica Q2 Monochrom (``firmware/Q2M__510.lfu``)**:
   - Directly verified container metadata: Panasonic/Leica ``UPD`` XOR-``0xFF``
     header (``118,262,784`` bytes), model ``DC1802M``, version ``5.10``, ``"leica"``
     signature block at ``0x200``, 46 flash partitions (``program``, ``ipu_code``/
     ``ipu_data``, ``rc_code``/``rc_data``, ``nr_code``/``nr_data``, ``koutei_kao``
     face-detect table, ``hm_d_nw`` 10 MB NN weights, ``zimage``/``dtb``/``rootfs1..2``).
   - All non-blank payload partitions are encrypted (entropy ~7.95-7.96 bits/byte),
     so Q2M modes below are tagged ``firmware_verified=False`` and reflect published
     Leica Q2 Monochrom hardware specifications (47.3 MP Monochrome CMOS, ``cfa="MONO"``,
     Contrast-AF + DFD, ``has_pdaf=False``).
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from itertools import accumulate

# Default virtual reference clock matching Socionext SC2000A ProSen (4_000_000 ticks @ 60 fps)
PROSEN_REF_CLOCK_HZ = 240_000_000


def _get_simd():
    """Return ``m11lab._simd`` if built and enabled, else ``None``."""
    disable = os.environ.get("M11LAB_DISABLE_SIMD", "").strip().lower()
    if disable in ("1", "true", "yes", "on"):
        return None
    try:
        from . import _simd
        if getattr(_simd, "available", lambda: False)():
            return _simd
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class SensorMode:
    """Hardware readout and ISP output descriptor for a Leica camera sensor mode."""

    key: str
    camera: str
    sensor_name: str
    description: str
    width: int
    height: int
    sensor_readout_width: int
    sensor_readout_height: int
    fps: float
    bit_depth: int
    cfa: str
    pixel_pitch_um: float
    sensor_width_mm: float = 36.0
    sensor_height_mm: float = 24.0
    binning: str = "1x1"
    readout_ms: float = 0.0
    shutter_modes: tuple[str, ...] = ("mechanical", "electronic")
    has_pdaf: bool = False
    focus_methods: tuple[str, ...] = ("peaking", "magnify_1x1", "rangefinder")
    firmware_mode_id: int | None = None
    firmware_mode_name: str = ""
    firmware_sen_enum: int | None = None
    firmware_verified: bool = True

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"invalid output dimensions {self.width}x{self.height}")
        if self.sensor_readout_width <= 0 or self.sensor_readout_height <= 0:
            raise ValueError(
                f"invalid sensor readout dimensions {self.sensor_readout_width}x{self.sensor_readout_height}"
            )
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"fps must be finite and > 0, got {self.fps!r}")
        if self.bit_depth not in (8, 10, 12, 14, 16):
            raise ValueError(f"unsupported bit_depth {self.bit_depth!r}")
        if self.cfa not in ("RGGB", "BGGR", "GRBG", "GBRG", "MONO"):
            raise ValueError(f"unsupported CFA pattern {self.cfa!r}")
        if not math.isfinite(self.pixel_pitch_um) or self.pixel_pitch_um <= 0.0:
            raise ValueError(f"pixel_pitch_um must be > 0, got {self.pixel_pitch_um!r}")

    @property
    def megapixels(self) -> float:
        return (self.width * self.height) / 1_000_000.0

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def frame_interval_ms(self) -> float:
        return 1000.0 / self.fps

    @property
    def effective_pixel_pitch_um(self) -> float:
        """Effective pixel pitch on the full-frame sensor width for output resolution."""
        return (self.sensor_width_mm * 1000.0) / self.width

    @property
    def is_monochrome(self) -> bool:
        return self.cfa == "MONO"


_M11_FOCUS = ("peaking", "magnify_1x1", "rangefinder")
_Q2M_FOCUS = ("cdaf", "dfd", "peaking", "magnify_1x1")

SENSOR_MODES: dict[str, SensorMode] = {
    m.key: m
    for m in (
        # ---- Leica M11 (LEICA_M11_2.6.4.FW, Sony IMX455 — firmware verified) ----
        SensorMode(
            key="M11_60MP_LDNG",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 60MP L-DNG Full-Frame 14-bit (SRO VRB/HRB disabled 9/9)",
            width=9528,
            height=6328,
            sensor_readout_width=9568,
            sensor_readout_height=6368,
            fps=9.0,
            bit_depth=14,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="1x1 (SRO 9/9)",
            readout_ms=106.892,
            shutter_modes=("mechanical", "electronic"),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00020000,
            firmware_mode_name="Still 14 Bit (Sensor Mode 0-b)",
            firmware_sen_enum=0x0010,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_60MP_16BIT",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 60MP Full-Frame 16-bit Still Readout",
            width=9528,
            height=6328,
            sensor_readout_width=9568,
            sensor_readout_height=6368,
            fps=4.0,
            bit_depth=16,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="1x1",
            readout_ms=251.338,
            shutter_modes=("mechanical", "electronic"),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00010000,
            firmware_mode_name="Still 16 Bit (Sensor Mode 0-a)",
            firmware_sen_enum=0x0000,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_60MP_DUAL_ADC_14BIT",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 60MP 2-Parallel ADC 14-bit High-DR Readout",
            width=9528,
            height=6328,
            sensor_readout_width=9568,
            sensor_readout_height=6368,
            fps=5.0,
            bit_depth=14,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="1x1 (2-Parallel ADC)",
            readout_ms=200.293,
            shutter_modes=("mechanical", "electronic"),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00120000,
            firmware_mode_name="Still 2 Parallel ADC 14 Bit (Sensor Mode 1-b)",
            firmware_sen_enum=0x6010,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_36MP_MDNG",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 36MP M-DNG Triple-Resolution 14-bit (SRO VRB/HRB 7/9)",
            width=7416,
            height=4928,
            sensor_readout_width=9568,
            sensor_readout_height=6368,
            fps=9.0,
            bit_depth=14,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="7/9 SRO VRB/HRB",
            readout_ms=106.892,
            shutter_modes=("mechanical", "electronic"),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00020000,
            firmware_mode_name="Still 14 Bit (Sensor Mode 0-b) + SRO 7/9",
            firmware_sen_enum=0x0010,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_18MP_SDNG",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 18MP S-DNG Triple-Resolution 14-bit (SRO VRB/HRB 5/9)",
            width=5272,
            height=3498,
            sensor_readout_width=9568,
            sensor_readout_height=6368,
            fps=9.0,
            bit_depth=14,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="5/9 SRO VRB/HRB",
            readout_ms=106.892,
            shutter_modes=("mechanical", "electronic"),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00020000,
            firmware_mode_name="Still 14 Bit (Sensor Mode 0-b) + SRO 5/9",
            firmware_sen_enum=0x0010,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_LV_60FPS",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 Live View 60fps 12-bit (3x3 Weighted Binning, Zoom 1)",
            width=3168,
            height=2124,
            sensor_readout_width=3168,
            sensor_readout_height=2124,
            fps=60.0,
            bit_depth=12,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="3x3 weighted",
            readout_ms=16.664,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00910000,
            firmware_mode_name="Liveview Zoom 1 12 Bit 60 FPS (Sensor Mode 9A-c)",
            firmware_sen_enum=0x2000,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_LV_60FPS_SKIP",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 Live View 60fps 12-bit (3/5 V-Sub, Hor Skipped by 2)",
            width=1536,
            height=1274,
            sensor_readout_width=1536,
            sensor_readout_height=1274,
            fps=60.0,
            bit_depth=12,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="3/5 V-sub, 3H weighted",
            readout_ms=16.666,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x01510000,
            firmware_mode_name="Liveview hor skipped by 2 12 Bit 60 FPS (Sensor Mode 15-c)",
            firmware_sen_enum=0x1000,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_LV_30FPS",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 Live View 30fps 12-bit Full-Frame Readout",
            width=1536,
            height=1024,
            sensor_readout_width=9568,
            sensor_readout_height=6368,
            fps=30.0,
            bit_depth=12,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="1x1 (12-bit 30fps)",
            readout_ms=33.333,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00030002,
            firmware_mode_name="Still 12 Bit 30 FPS (Sensor Mode 0-c)",
            firmware_sen_enum=0x0020,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_LV_FOCUS_LOUPE",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 1:1 Focus Loupe Magnification Crop 12-bit 15fps",
            width=1536,
            height=1056,
            sensor_readout_width=9568,
            sensor_readout_height=6368,
            fps=15.0,
            bit_depth=12,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="1:1 crop @(3000,3000)",
            readout_ms=66.664,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=_M11_FOCUS,
            firmware_mode_id=0x00030001,
            firmware_mode_name="Liveview Zoom 2 12 Bit (Sensor Mode 0-c)",
            firmware_sen_enum=0x2010,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_OPTICAL_LV_240FPS",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 High-Speed Optical Rangefinder Metering LV 12-bit 240fps",
            width=1536,
            height=234,
            sensor_readout_width=1536,
            sensor_readout_height=234,
            fps=240.0,
            bit_depth=12,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="3/27 V-sub, 3H weighted",
            readout_ms=4.154,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=("rangefinder",),
            firmware_mode_id=0x02710004,
            firmware_mode_name="Optical Liveview 12 Bit 240 FPS (Sensor Mode 27-d)",
            firmware_sen_enum=0x3014,
            firmware_verified=True,
        ),
        SensorMode(
            key="M11_OPTICAL_LV_558FPS",
            camera="M11",
            sensor_name="SONY_IMX455",
            description="Leica M11 Max-Speed Optical Rangefinder Metering LV 12-bit 558fps",
            width=1536,
            height=234,
            sensor_readout_width=1536,
            sensor_readout_height=234,
            fps=558.0,
            bit_depth=12,
            cfa="RGGB",
            pixel_pitch_um=3.76,
            binning="3/27 V-sub, 3H weighted",
            readout_ms=1.790,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=("rangefinder",),
            firmware_mode_id=0x02710006,
            firmware_mode_name="Optical Liveview 12 Bit 558 FPS (Sensor Mode 27-d)",
            firmware_sen_enum=0x3016,
            firmware_verified=True,
        ),
        # ---- Leica Q2 Monochrom (Q2M__510.lfu DC1802M v5.10 encrypted; published specs) ----
        SensorMode(
            key="Q2M_47MP_MONO",
            camera="Q2M",
            sensor_name="Q2M_47MP_MONO_CMOS",
            description="Leica Q2 Monochrom 47.3MP Full-Frame Monochrome 14-bit DNG",
            width=8368,
            height=5584,
            sensor_readout_width=8368,
            sensor_readout_height=5584,
            fps=10.0,
            bit_depth=14,
            cfa="MONO",
            pixel_pitch_um=4.30,
            binning="1x1 mono (no CFA)",
            readout_ms=50.0,
            shutter_modes=("leaf", "electronic"),
            has_pdaf=False,
            focus_methods=_Q2M_FOCUS,
            firmware_mode_id=None,
            firmware_mode_name="DC1802M v5.10 (encrypted payload; hardware spec)",
            firmware_sen_enum=None,
            firmware_verified=False,
        ),
        SensorMode(
            key="Q2M_LV_60FPS",
            camera="Q2M",
            sensor_name="Q2M_47MP_MONO_CMOS",
            description="Leica Q2 Monochrom Live View 60fps Monochrome (CDAF + DFD)",
            width=1920,
            height=1080,
            sensor_readout_width=8368,
            sensor_readout_height=5584,
            fps=60.0,
            bit_depth=12,
            cfa="MONO",
            pixel_pitch_um=4.30,
            binning="mono_binned",
            readout_ms=16.667,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=_Q2M_FOCUS,
            firmware_mode_id=None,
            firmware_mode_name="DC1802M v5.10 (encrypted payload; hardware spec)",
            firmware_sen_enum=None,
            firmware_verified=False,
        ),
        SensorMode(
            key="Q2M_LV_DFD_240FPS",
            camera="Q2M",
            sensor_name="Q2M_47MP_MONO_CMOS",
            description="Leica Q2 Monochrom 240Hz Contrast-AF / DFD Readout Mode",
            width=1920,
            height=1080,
            sensor_readout_width=8368,
            sensor_readout_height=5584,
            fps=240.0,
            bit_depth=12,
            cfa="MONO",
            pixel_pitch_um=4.30,
            binning="dfd_high_speed_mono",
            readout_ms=4.167,
            shutter_modes=("electronic",),
            has_pdaf=False,
            focus_methods=_Q2M_FOCUS,
            firmware_mode_id=None,
            firmware_mode_name="DC1802M v5.10 (encrypted payload; hardware spec)",
            firmware_sen_enum=None,
            firmware_verified=False,
        ),
    )
}

# Convenience short aliases
_MODE_ALIASES: dict[str, str] = {
    "60MP": "M11_60MP_LDNG",
    "L-DNG": "M11_60MP_LDNG",
    "LDNG": "M11_60MP_LDNG",
    "36MP": "M11_36MP_MDNG",
    "M-DNG": "M11_36MP_MDNG",
    "MDNG": "M11_36MP_MDNG",
    "18MP": "M11_18MP_SDNG",
    "S-DNG": "M11_18MP_SDNG",
    "SDNG": "M11_18MP_SDNG",
    "LV": "M11_LV_60FPS",
    "LV60": "M11_LV_60FPS",
    "LV30": "M11_LV_30FPS",
    "LOUPE": "M11_LV_FOCUS_LOUPE",
    "FOCUS_LOUPE": "M11_LV_FOCUS_LOUPE",
    "Q2M": "Q2M_47MP_MONO",
    "Q2M_MONO": "Q2M_47MP_MONO",
}


def get_sensor_mode(key: str | SensorMode) -> SensorMode:
    """Resolve a ``SensorMode`` by canonical key (case-insensitive) or short alias."""
    if isinstance(key, SensorMode):
        return key
    if not isinstance(key, str) or not key.strip():
        raise KeyError(f"invalid sensor mode key: {key!r}")
    norm = key.strip().upper().replace("-", "_")
    if norm in SENSOR_MODES:
        return SENSOR_MODES[norm]
    raw_up = key.strip().upper()
    if raw_up in _MODE_ALIASES:
        return SENSOR_MODES[_MODE_ALIASES[raw_up]]
    if norm in _MODE_ALIASES:
        return SENSOR_MODES[_MODE_ALIASES[norm]]
    raise KeyError(f"unknown sensor mode {key!r}; available: {', '.join(SENSOR_MODES)}")


def list_sensor_modes(camera: str | None = None) -> list[SensorMode]:
    """Return registered sensor modes, optionally filtered by camera (e.g. ``'M11'``, ``'Q2M'``)."""
    modes = list(SENSOR_MODES.values())
    if camera is None:
        return modes
    cam = camera.strip().upper()
    return [m for m in modes if m.camera.upper() == cam]


def vd_period_cycles(mode: SensorMode | str, *, ref_clock_hz: int = PROSEN_REF_CLOCK_HZ) -> int:
    """Compute ``ProSen`` VD VSync period in emulator ticks for ``mode``.

    At the default 240 MHz reference clock, 60 fps yields ``4_000_000`` cycles,
    matching ``m11lab.soc.ProSen.vd_period``.
    """
    if ref_clock_hz <= 0:
        raise ValueError(f"ref_clock_hz must be > 0, got {ref_clock_hz}")
    m = get_sensor_mode(mode)
    return max(1, int(round(ref_clock_hz / m.fps)))


def frame_interval_ms(mode: SensorMode | str) -> float:
    """Return nominal frame interval in milliseconds (``1000.0 / fps``)."""
    return get_sensor_mode(mode).frame_interval_ms


# ---------------------------------------------------------------------------
# Physically Grounded Thin-Lens Optics & Longitudinal Chromatic Aberration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LensOptics:
    """Thin-lens optical model with signed Circle-of-Confusion, LoCA, and PDAF disparity.

    Sign convention (shared with ``m11lab.focus`` and ``m11lab._simd``):
      - ``signed_coc_px < 0``: **FRONT_FOCUSED** (``focus_distance_m < object_distance_m``;
        focal plane is closer than the object, so the object lies behind the focal plane).
      - ``signed_coc_px > 0``: **BACK_FOCUSED** (``focus_distance_m > object_distance_m``;
        focal plane is farther than the object, so the object lies in front of the focal plane).
      - ``signed_coc_px == 0``: **IN_FOCUS** (``focus_distance_m == object_distance_m``).
    """

    focal_mm: float = 50.0
    f_number: float = 1.4
    focus_distance_m: float = 2.0
    sensor_width_mm: float = 36.0
    loca_strength: float = 0.6
    coc_limit_mm: float = 0.030
    pdaf_disparity_scale: float = 0.75

    def __post_init__(self) -> None:
        if not math.isfinite(self.focal_mm) or self.focal_mm <= 0.0:
            raise ValueError(f"focal_mm must be finite and > 0, got {self.focal_mm!r}")
        if not math.isfinite(self.f_number) or self.f_number <= 0.0:
            raise ValueError(f"f_number must be finite and > 0, got {self.f_number!r}")
        if math.isnan(self.focus_distance_m) or self.focus_distance_m <= (self.focal_mm / 1000.0):
            raise ValueError(
                f"focus_distance_m ({self.focus_distance_m!r}) must be > focal length ({self.focal_mm / 1000.0:.4f} m)"
            )
        if not math.isfinite(self.sensor_width_mm) or self.sensor_width_mm <= 0.0:
            raise ValueError(f"sensor_width_mm must be finite and > 0, got {self.sensor_width_mm!r}")
        if not math.isfinite(self.loca_strength) or self.loca_strength < 0.0:
            raise ValueError(f"loca_strength must be finite and >= 0, got {self.loca_strength!r}")
        if not math.isfinite(self.coc_limit_mm) or self.coc_limit_mm <= 0.0:
            raise ValueError(f"coc_limit_mm must be finite and > 0, got {self.coc_limit_mm!r}")
        if not math.isfinite(self.pdaf_disparity_scale) or self.pdaf_disparity_scale <= 0.0:
            raise ValueError(
                f"pdaf_disparity_scale must be finite and > 0, got {self.pdaf_disparity_scale!r}"
            )

    def with_focus(self, focus_distance_m: float) -> "LensOptics":
        """Return a copy of this lens focused at ``focus_distance_m``."""
        return LensOptics(
            focal_mm=self.focal_mm,
            f_number=self.f_number,
            focus_distance_m=focus_distance_m,
            sensor_width_mm=self.sensor_width_mm,
            loca_strength=self.loca_strength,
            coc_limit_mm=self.coc_limit_mm,
            pdaf_disparity_scale=self.pdaf_disparity_scale,
        )

    def hyperfocal_distance_m(self) -> float:
        """Hyperfocal distance ``H = f^2 / (N * c) + f`` in meters."""
        h_mm = (self.focal_mm * self.focal_mm) / (self.f_number * self.coc_limit_mm) + self.focal_mm
        return h_mm / 1000.0

    def depth_of_field_m(self) -> tuple[float, float]:
        """Return ``(near_limit_m, far_limit_m)`` depth-of-field bounds."""
        f_m = self.focal_mm / 1000.0
        h_m = self.hyperfocal_distance_m()
        s = self.focus_distance_m
        if math.isinf(s):
            return (h_m, math.inf)
        near = (s * (h_m - f_m)) / (h_m + s - 2.0 * f_m)
        if s >= h_m:
            far = math.inf
        else:
            far = (s * (h_m - f_m)) / (h_m - s)
        return (near, far)

    def signed_coc_mm(self, object_distance_m: float) -> float:
        """Thin-lens signed Circle-of-Confusion diameter on the sensor in millimeters.

        Formula: ``c_mm = (f^2 / N) * (S1 - S2) / (S2 * (S1 - f))``
        where ``S1 = focus_distance_m``, ``S2 = object_distance_m``.
        """
        if math.isnan(object_distance_m) or object_distance_m <= 0.0:
            raise ValueError(f"object_distance_m must be > 0, got {object_distance_m!r}")
        f = self.focal_mm
        n = self.f_number
        s1 = self.focus_distance_m * 1000.0
        s2 = object_distance_m * 1000.0
        if math.isinf(s1) and math.isinf(s2):
            return 0.0
        if math.isinf(s1):
            return (f * f) / (n * s2)
        if math.isinf(s2):
            return -(f * f) / (n * (s1 - f))
        if s1 == s2:
            return 0.0
        return ((f * f) / n) * ((s1 - s2) / (s2 * (s1 - f)))

    def signed_coc_px(self, object_distance_m: float, frame_width_px: int) -> float:
        """Signed Circle-of-Confusion diameter in pixels on a ``frame_width_px`` image."""
        if frame_width_px <= 0:
            raise ValueError(f"frame_width_px must be > 0, got {frame_width_px!r}")
        px_per_mm = frame_width_px / self.sensor_width_mm
        return self.signed_coc_mm(object_distance_m) * px_per_mm

    def channel_blur_radii(
        self,
        object_distance_m: float,
        frame_width_px: int,
        *,
        max_radius: int = 32,
        monochrome: bool = False,
    ) -> tuple[int, int, int]:
        """Compute per-channel ``(radius_r, radius_g, radius_b)`` blur radii in pixels.

        Models authentic M-mount Longitudinal Chromatic Aberration (LoCA):
          - ``signed_coc_px > 0`` (BACK_FOCUSED / foreground out-of-focus):
            warm/magenta fringe (``radius_r > radius_g``, ``radius_b >= radius_g``).
          - ``signed_coc_px < 0`` (FRONT_FOCUSED / background out-of-focus):
            cool/green-cyan fringe (``radius_g > radius_r``, ``radius_b > radius_r``).
          - ``signed_coc_px == 0`` (IN_FOCUS): ``(0, 0, 0)``.
          - ``monochrome=True`` or ``loca_strength == 0``: achromatic ``(r, r, r)``.
        """
        if max_radius < 0:
            raise ValueError(f"max_radius must be >= 0, got {max_radius!r}")
        coc = self.signed_coc_px(object_distance_m, frame_width_px)
        base_r = abs(coc) * 0.5
        if base_r < 0.25 or max_radius == 0:
            return (0, 0, 0)

        if monochrome or self.loca_strength == 0.0:
            r = min(max_radius, max(1, int(round(base_r))))
            return (r, r, r)

        loca_frac = min(0.65, 0.45 * self.loca_strength)
        delta = max(1.0 if base_r >= 0.75 else 0.0, base_r * loca_frac)
        if coc > 0.0:
            # BACK_FOCUSED (object in front of focal plane -> foreground bokeh):
            # warm/magenta fringe: R and B blur wider than G (G is sharper than R).
            rad_r = int(round(base_r + delta))
            rad_g = int(round(max(0.0, base_r - delta * 0.85)))
            rad_b = int(round(base_r + delta * 0.6))
            if base_r >= 0.75 and rad_r <= rad_g:
                rad_r = rad_g + 1
        else:
            # FRONT_FOCUSED (object behind focal plane -> background bokeh):
            # cool/green-cyan fringe: G and B blur wider than R (R is sharper than G).
            rad_r = int(round(max(0.0, base_r - delta * 0.85)))
            rad_g = int(round(base_r + delta))
            rad_b = int(round(base_r + delta * 0.5))
            if base_r >= 0.75 and rad_g <= rad_r:
                rad_g = rad_r + 1

        return (
            min(max_radius, max(0, rad_r)),
            min(max_radius, max(0, rad_g)),
            min(max_radius, max(0, rad_b)),
        )

    def pdaf_disparity_px(
        self,
        object_distance_m: float,
        frame_width_px: int,
        *,
        max_disparity: float = 16.0,
    ) -> float:
        """Signed PDAF left-vs-right half-aperture horizontal disparity in pixels.

        Matches ``signed_coc_px`` sign: ``< 0`` FRONT_FOCUSED, ``> 0`` BACK_FOCUSED, ``0`` IN_FOCUS.
        """
        if not math.isfinite(max_disparity) or max_disparity <= 0.0:
            raise ValueError(f"max_disparity must be finite and > 0, got {max_disparity!r}")
        d = self.signed_coc_px(object_distance_m, frame_width_px) * self.pdaf_disparity_scale
        return max(-max_disparity, min(max_disparity, d))


# ---------------------------------------------------------------------------
# Fast Separable Box Blur & Color Conversions (SIMD hook + Pure-Python fallback)
# ---------------------------------------------------------------------------


def _box_blur_plane_py(plane: bytes | bytearray, w: int, h: int, radius: int) -> bytearray:
    """O(W*H) clamp-to-edge separable 1D+1D box blur on a single uint8 channel."""
    if radius <= 0 or w <= 0 or h <= 0:
        return bytearray(plane)
    r = radius
    k = 2 * r + 1
    half = k // 2

    # Horizontal pass using C-accelerated itertools.accumulate
    tmp = [0] * (w * h)
    for y in range(h):
        row_off = y * w
        row = list(plane[row_off : row_off + w])
        padded = [row[0]] * r + row + [row[-1]] * r
        ps = list(accumulate(padded, initial=0))
        tmp[row_off : row_off + w] = [(ps[x + k] - ps[x] + half) // k for x in range(w)]

    # Vertical pass via sliding column-sum array
    out = bytearray(w * h)
    col_sum = [0] * w
    # Initialize window for y = 0: rows [-r .. +r] clamped to [0, h-1]
    for dy in range(-r, r + 1):
        sy = 0 if dy < 0 else (h - 1 if dy >= h else dy)
        s_off = sy * w
        for x in range(w):
            col_sum[x] += tmp[s_off + x]

    for y in range(h):
        d_off = y * w
        out[d_off : d_off + w] = bytes((col_sum[x] + half) // k for x in range(w))
        if y + 1 < h:
            sub_y = 0 if (y - r) < 0 else (y - r)
            add_y = (h - 1) if (y + r + 1) >= h else (y + r + 1)
            if sub_y != add_y:
                sub_off = sub_y * w
                add_off = add_y * w
                for x in range(w):
                    col_sum[x] += tmp[add_off + x] - tmp[sub_off + x]
    return out


def box_blur_separable_rgba(
    rgba: bytes | bytearray,
    width: int,
    height: int,
    radius_r: int,
    radius_g: int,
    radius_b: int,
) -> bytearray:
    """Single-pass per-channel separable box blur on RGBA8888 (alpha preserved)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid dimensions {width}x{height}")
    expected = width * height * 4
    if len(rgba) != expected:
        raise ValueError(f"rgba length {len(rgba)} != expected {expected}")
    if radius_r <= 0 and radius_g <= 0 and radius_b <= 0:
        return bytearray(rgba)

    simd = _get_simd()
    if simd is not None and hasattr(simd, "box_blur_separable_rgba"):
        return simd.box_blur_separable_rgba(rgba, width, height, int(radius_r), int(radius_g), int(radius_b))

    out = bytearray(rgba)
    if radius_r > 0:
        out[0::4] = _box_blur_plane_py(bytes(rgba[0::4]), width, height, int(radius_r))
    if radius_g > 0:
        out[1::4] = _box_blur_plane_py(bytes(rgba[1::4]), width, height, int(radius_g))
    if radius_b > 0:
        out[2::4] = _box_blur_plane_py(bytes(rgba[2::4]), width, height, int(radius_b))
    return out


def defocus_rgba(
    rgba: bytes | bytearray,
    width: int,
    height: int,
    radius_r: int,
    radius_g: int,
    radius_b: int,
    *,
    passes: int = 2,
) -> bytearray:
    """Multi-pass separable box blur approximating smooth Gaussian/bokeh defocus + LoCA."""
    if passes < 1:
        raise ValueError(f"passes must be >= 1, got {passes!r}")
    if radius_r <= 0 and radius_g <= 0 and radius_b <= 0:
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid dimensions {width}x{height}")
        if len(rgba) != width * height * 4:
            raise ValueError(f"rgba length {len(rgba)} != expected {width * height * 4}")
        return bytearray(rgba)

    cur = bytearray(rgba)
    for _ in range(passes):
        cur = box_blur_separable_rgba(cur, width, height, radius_r, radius_g, radius_b)
    return cur


def rgba_to_luma(rgba: bytes | bytearray, width: int, height: int) -> bytearray:
    """Convert RGBA8888 to BT.601 full-range 8-bit luma ``(77*R + 150*G + 29*B) >> 8``."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid dimensions {width}x{height}")
    expected = width * height * 4
    if len(rgba) != expected:
        raise ValueError(f"rgba length {len(rgba)} != expected {expected}")
    simd = _get_simd()
    if simd is not None and hasattr(simd, "rgba_to_luma_simd"):
        return simd.rgba_to_luma_simd(rgba, width, height)
    rs = rgba[0::4]
    gs = rgba[1::4]
    bs = rgba[2::4]
    return bytearray(((77 * r + 150 * g + 29 * b) >> 8) for r, g, b in zip(rs, gs, bs))


def rgba_to_nv12(rgba: bytes | bytearray, width: int, height: int) -> tuple[bytearray, bytearray]:
    """Convert RGBA8888 to NV12 ``(y_plane, uv_plane)`` using BT.601 coefficients."""
    if width < 2 or height < 2 or (width & 1) or (height & 1):
        raise ValueError(f"NV12 dimensions must be even integers >= 2, got {width}x{height}")
    expected = width * height * 4
    if len(rgba) != expected:
        raise ValueError(f"rgba length {len(rgba)} != expected {expected}")

    simd = _get_simd()
    if simd is not None and hasattr(simd, "rgba_to_nv12_simd"):
        return simd.rgba_to_nv12_simd(rgba, width, height)

    rs = rgba[0::4]
    gs = rgba[1::4]
    bs = rgba[2::4]
    # Full-range BT.601 Q8 matrix matching Leica M11 r2y.bin pid=24 & _simd.rgba_to_nv12_simd
    y_plane = bytearray(
        max(0, min(255, (77 * r + 150 * g + 29 * b + 128) >> 8))
        for r, g, b in zip(rs, gs, bs)
    )
    uv_plane = bytearray(width * (height // 2))
    for py in range(0, height, 2):
        r0 = py * width
        r1 = r0 + width
        uv_row = (py // 2) * width
        for px in range(0, width, 2):
            i00 = r0 + px
            i01 = i00 + 1
            i10 = r1 + px
            i11 = i10 + 1
            r = (rs[i00] + rs[i01] + rs[i10] + rs[i11] + 2) >> 2
            g = (gs[i00] + gs[i01] + gs[i10] + gs[i11] + 2) >> 2
            b = (bs[i00] + bs[i01] + bs[i10] + bs[i11] + 2) >> 2
            u = max(0, min(255, 128 + ((-43 * r - 85 * g + 128 * b + 128) >> 8)))
            v = max(0, min(255, 128 + ((128 * r - 107 * g - 21 * b + 128) >> 8)))
            uv_plane[uv_row + px] = u
            uv_plane[uv_row + px + 1] = v
    return y_plane, uv_plane


def _shift_luma_x(luma: bytes | bytearray, width: int, height: int, shift_px: float) -> bytearray:
    """Shift a luma plane horizontally by ``shift_px`` (positive shifts features right).

    Output pixel ``out[y, x] = luma[y, x - shift_px]`` with linear interpolation
    and clamp-to-edge boundary handling, so ``out[y, x + shift_px] == luma[y, x]``.
    """
    if not math.isfinite(shift_px):
        raise ValueError(f"shift_px must be finite, got {shift_px!r}")
    if abs(shift_px) < 1e-6:
        return bytearray(luma)
    simd = _get_simd()
    fast = simd.shift_luma_x_native(luma, width, height, shift_px) if simd is not None else None
    if fast is not None:
        return fast
    out = bytearray(width * height)
    max_x = width - 1
    # Precompute source indices and interpolation weights for every column x
    x_map: list[tuple[int, int, float]] = []
    for x in range(width):
        sx = x - shift_px
        if sx <= 0.0:
            x_map.append((0, 0, 0.0))
        elif sx >= max_x:
            x_map.append((max_x, max_x, 0.0))
        else:
            x0 = int(math.floor(sx))
            frac = sx - x0
            x_map.append((x0, min(max_x, x0 + 1), frac))

    for y in range(height):
        row = y * width
        for x, (x0, x1, frac) in enumerate(x_map):
            if frac == 0.0:
                out[row + x] = luma[row + x0]
            else:
                v = luma[row + x0] * (1.0 - frac) + luma[row + x1] * frac
                out[row + x] = max(0, min(255, int(round(v))))
    return out


# ---------------------------------------------------------------------------
# Multi-Depth Synthetic Portrait / Subject Scene Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneObject:
    """Ground-truth depth & geometry of one layer/subject in a simulated frame."""

    name: str
    kind: str
    distance_m: float
    bbox: tuple[int, int, int, int]
    eye_points: tuple[tuple[int, int], ...] = ()


@dataclass
class SimulatedFrame:
    """Output of ``SensorSimulator.render_scene_rgba`` / ``render_scene_nv12``."""

    width: int
    height: int
    rgba: bytearray
    mode: SensorMode
    optics: LensOptics
    objects: list[SceneObject]
    subject_coc_px: float
    y_plane: bytearray | None = None
    uv_plane: bytearray | None = None
    pdaf_left: bytearray | None = None
    pdaf_right: bytearray | None = None
    pdaf_disparity_px: float = 0.0

    @property
    def luma(self) -> bytearray:
        if self.y_plane is not None:
            return self.y_plane
        return rgba_to_luma(self.rgba, self.width, self.height)


# ---- Fast Pure-Python Drawing Primitives (slice-accelerated) --------------


def _fill_rect(
    buf: bytearray,
    mask: bytearray | None,
    w: int,
    h: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int, int],
) -> None:
    cx0 = max(0, min(w, x0))
    cx1 = max(0, min(w, x1))
    cy0 = max(0, min(h, y0))
    cy1 = max(0, min(h, y1))
    if cx0 >= cx1 or cy0 >= cy1:
        return
    span = cx1 - cx0
    px = bytes(color) * span
    mpx = b"\xff" * span if mask is not None else None
    for y in range(cy0, cy1):
        off = (y * w + cx0) * 4
        buf[off : off + span * 4] = px
        if mask is not None and mpx is not None:
            moff = y * w + cx0
            mask[moff : moff + span] = mpx


def _fill_ellipse(
    buf: bytearray,
    mask: bytearray | None,
    w: int,
    h: int,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int, int],
    *,
    shade: tuple[int, int, int] = (0, 0, 0),
) -> None:
    if rx <= 0.0 or ry <= 0.0:
        return
    y0 = max(0, int(math.floor(cy - ry)))
    y1 = min(h - 1, int(math.ceil(cy + ry)))
    r0, g0, b0, a0 = color
    has_shade = shade != (0, 0, 0)
    for y in range(y0, y1 + 1):
        ny = (y - cy) / ry
        rem = 1.0 - ny * ny
        if rem <= 0.0:
            continue
        dx = rx * math.sqrt(rem)
        x0 = max(0, int(math.ceil(cx - dx)))
        x1 = min(w, int(math.floor(cx + dx)) + 1)
        if x0 >= x1:
            continue
        span = x1 - x0
        if has_shade:
            # Subtle vertical/radial shading for realistic portrait dimensionality
            t = max(0.0, min(1.0, math.sqrt(rem)))
            rc = max(0, min(255, int(r0 + shade[0] * (t - 0.5))))
            gc = max(0, min(255, int(g0 + shade[1] * (t - 0.5))))
            bc = max(0, min(255, int(b0 + shade[2] * (t - 0.5))))
            px = bytes((rc, gc, bc, a0)) * span
        else:
            px = bytes(color) * span
        off = (y * w + x0) * 4
        buf[off : off + span * 4] = px
        if mask is not None:
            moff = y * w + x0
            mask[moff : moff + span] = b"\xff" * span


def _blur_mask_plane(mask: bytes | bytearray, width: int, height: int, radius: int, passes: int = 2) -> bytearray:
    """Blur a single-channel alpha mask using SIMD box blur if available, else pure Python."""
    if radius <= 0 or width <= 0 or height <= 0:
        return bytearray(mask)
    simd = _get_simd()
    if simd is not None and hasattr(simd, "box_blur_separable_rgba"):
        tmp = bytearray(width * height * 4)
        tmp[0::4] = mask
        for _ in range(passes):
            tmp = simd.box_blur_separable_rgba(tmp, width, height, int(radius), 0, 0)
        return bytearray(tmp[0::4])
    cur = bytearray(mask)
    for _ in range(passes):
        cur = _box_blur_plane_py(cur, width, height, int(radius))
    return cur


def _composite_masked_rgba(
    dst: bytearray,
    src: bytearray,
    alpha_mask: bytes | bytearray,
    width: int,
    height: int,
) -> bytearray:
    """Alpha-blend ``src`` over ``dst`` using per-pixel ``alpha_mask`` (0..255)."""
    simd = _get_simd()
    if simd is not None and hasattr(simd, "composite_masked_rgba_simd"):
        return simd.composite_masked_rgba_simd(dst, src, alpha_mask, width, height)
    if simd is not None and hasattr(simd, "blend_osd_over_rgba_simd"):
        src_with_a = bytearray(src)
        src_with_a[3::4] = alpha_mask
        return simd.blend_osd_over_rgba_simd(dst, src_with_a, width, height)
    out = bytearray(dst)
    n = width * height
    for i in range(n):
        a = alpha_mask[i]
        if a == 0:
            continue
        o = i * 4
        if a == 255:
            out[o : o + 4] = src[o : o + 4]
        else:
            inv = 255 - a
            out[o] = (src[o] * a + dst[o] * inv + 127) // 255
            out[o + 1] = (src[o + 1] * a + dst[o + 1] * inv + 127) // 255
            out[o + 2] = (src[o + 2] * a + dst[o + 2] * inv + 127) // 255
            out[o + 3] = 255
    return out


def _composite_masked_luma(
    dst: bytearray,
    src: bytes | bytearray,
    alpha_mask: bytes | bytearray,
) -> bytearray:
    simd = _get_simd()
    fast = simd.composite_masked_luma_native(dst, src, alpha_mask) if simd is not None else None
    if fast is not None:
        return fast
    out = bytearray(dst)
    for i, a in enumerate(alpha_mask):
        if a == 0:
            continue
        if a == 255:
            out[i] = src[i]
        else:
            out[i] = (src[i] * a + dst[i] * (255 - a) + 127) // 255
    return out


class SensorSimulator:
    """Optical sensor & multi-depth scene simulator grounded in M11 / Q2M modes."""

    def __init__(
        self,
        mode: SensorMode | str = "M11_LV_60FPS",
        optics: LensOptics | None = None,
    ):
        self.mode: SensorMode = get_sensor_mode(mode)
        self.optics: LensOptics = optics or LensOptics(sensor_width_mm=self.mode.sensor_width_mm)

    def _draw_background(self, w: int, h: int) -> bytearray:
        """Render an architectural studio/outdoor background with crisp vertical detail."""
        buf = bytearray(w * h * 4)
        horizon = int(h * 0.62)
        for y in range(h):
            if y < horizon:
                t = y / max(1, horizon)
                r = int(52 + 44 * t)
                g = int(68 + 52 * t)
                b = int(96 + 44 * t)
            else:
                t = (y - horizon) / max(1, h - horizon)
                r = int(76 - 24 * t)
                g = int(74 - 22 * t)
                b = int(72 - 18 * t)
            row_px = bytes((r, g, b, 255)) * w
            off = y * w * 4
            buf[off : off + w * 4] = row_px

        # Crisp architectural window mullions / vertical columns in upper/side background
        pillar_w = max(2, w // 28)
        for frac in (0.08, 0.17, 0.26, 0.74, 0.83, 0.92):
            px = int(w * frac)
            _fill_rect(buf, None, w, h, px, 0, px + pillar_w, horizon, (226, 224, 214, 255))
            _fill_rect(buf, None, w, h, px + pillar_w, 0, px + pillar_w + max(1, pillar_w // 2), horizon, (28, 34, 44, 255))

        # Horizontal cornice line & sunlit specular bokeh discs in upper background
        bar_h = max(2, h // 48)
        _fill_rect(buf, None, w, h, 0, max(0, horizon - bar_h), w, horizon + bar_h, (205, 198, 184, 255))
        _fill_rect(buf, None, w, h, 0, max(0, int(h * 0.22)), w, max(1, int(h * 0.22) + bar_h), (38, 46, 58, 255))

        disc_r = max(2.0, min(w, h) * 0.032)
        for bx, by, col in (
            (0.13, 0.16, (252, 236, 194, 255)),
            (0.22, 0.34, (238, 246, 255, 255)),
            (0.79, 0.18, (255, 226, 182, 255)),
            (0.88, 0.38, (218, 240, 255, 255)),
        ):
            _fill_ellipse(buf, None, w, h, w * bx, h * by, disc_r, disc_r, col)
        return buf

    def _draw_subject_layer(
        self,
        base_bg: bytearray,
        w: int,
        h: int,
        subject_center: tuple[float, float],
        subject_scale: float,
    ) -> tuple[bytearray, bytearray, tuple[int, int, int, int], tuple[tuple[int, int], ...]]:
        """Draw a detailed portrait subject + high-contrast focus target onto a copy of ``base_bg``."""
        layer = bytearray(base_bg)
        mask = bytearray(w * h)

        cx = w * subject_center[0]
        cy = h * subject_center[1]
        unit = min(w, h) * 0.19 * subject_scale
        head_rx = max(3.0, unit * 0.78)
        head_ry = max(4.0, unit * 1.00)

        # Shoulders / dark tailored jacket
        sh_cy = cy + head_ry * 1.68
        sh_rx = head_rx * 2.15
        sh_ry = head_ry * 1.05
        _fill_ellipse(layer, mask, w, h, cx, sh_cy, sh_rx, sh_ry, (34, 38, 46, 255), shade=(18, 18, 22))

        # Crisp white collar V-insert + vertical micro-contrast bars (great for 1D PDAF & LoCA!)
        col_w = max(2, int(round(head_rx * 0.75)))
        col_y0 = int(round(cy + head_ry * 0.92))
        col_y1 = min(h, int(round(cy + head_ry * 2.10)))
        _fill_rect(layer, mask, w, h, int(cx) - col_w, col_y0, int(cx) + col_w, col_y1, (242, 242, 240, 255))
        # High-contrast vertical pinstripe bars on shirt/lapel (crisp neutral black/white edges)
        stripe_w = max(1, int(round(head_rx * 0.14)))
        for k in (-3, -1, 1, 3):
            sx = int(round(cx + k * stripe_w * 1.4))
            _fill_rect(
                layer, mask, w, h,
                sx, col_y0 + max(1, int(head_ry * 0.25)),
                sx + stripe_w, col_y1,
                (22, 24, 28, 255),
            )

        # Neck
        neck_w = max(2, int(round(head_rx * 0.36)))
        _fill_rect(
            layer, mask, w, h,
            int(cx) - neck_w, int(round(cy + head_ry * 0.70)),
            int(cx) + neck_w, int(round(cy + head_ry * 1.15)),
            (198, 154, 124, 255),
        )

        # Hair silhouette behind & crowning head
        _fill_ellipse(layer, mask, w, h, cx, cy - head_ry * 0.14, head_rx * 1.08, head_ry * 1.06, (38, 28, 24, 255))

        # Face oval in natural warm skin tone with soft 3D shading
        _fill_ellipse(layer, mask, w, h, cx, cy, head_rx, head_ry, (216, 174, 144, 255), shade=(26, 20, 16))

        # Hair fringe across forehead
        _fill_ellipse(layer, mask, w, h, cx, cy - head_ry * 0.78, head_rx * 0.96, head_ry * 0.42, (34, 25, 21, 255))

        # Eyes + eyebrows (crisp high-contrast Haar-like eye/brow features + specular catchlights)
        eye_dx = head_rx * 0.36
        eye_y = cy - head_ry * 0.08
        eye_rx = max(1.5, head_rx * 0.20)
        eye_ry = max(1.2, head_ry * 0.11)
        brow_y = int(round(eye_y - eye_ry * 2.2))
        brow_h = max(1, int(round(head_ry * 0.08)))
        brow_hw = max(2, int(round(eye_rx * 1.15)))

        eye_points: list[tuple[int, int]] = []
        for sign in (-1.0, 1.0):
            ex = cx + sign * eye_dx
            ix = max(0, min(w - 1, int(round(ex))))
            iy = max(0, min(h - 1, int(round(eye_y))))
            eye_points.append((ix, iy))
            # Eyebrow
            _fill_rect(
                layer, mask, w, h,
                int(round(ex)) - brow_hw, brow_y,
                int(round(ex)) + brow_hw, brow_y + brow_h,
                (34, 24, 20, 255),
            )
            # Eyelid dark crease
            _fill_ellipse(layer, mask, w, h, ex, eye_y, eye_rx * 1.12, eye_ry * 1.25, (42, 32, 28, 255))
            # Bright white sclera
            _fill_ellipse(layer, mask, w, h, ex, eye_y, eye_rx, eye_ry, (244, 242, 238, 255))
            # Iris
            iris_r = max(1.0, eye_ry * 0.88)
            _fill_ellipse(layer, mask, w, h, ex, eye_y, iris_r, iris_r, (64, 86, 68, 255))
            # Pupil
            pupil_r = max(0.8, iris_r * 0.55)
            _fill_ellipse(layer, mask, w, h, ex, eye_y, pupil_r, pupil_r, (14, 14, 18, 255))
            # Specular catchlight dot
            cl_x = max(0, min(w - 1, int(round(ex - iris_r * 0.3))))
            cl_y = max(0, min(h - 1, int(round(eye_y - iris_r * 0.3))))
            cl_sz = max(1, int(round(iris_r * 0.38)))
            _fill_rect(layer, mask, w, h, cl_x, cl_y, cl_x + cl_sz, cl_y + cl_sz, (255, 255, 255, 255))

        # Nose shadow & mouth
        nose_w = max(1, int(round(head_rx * 0.10)))
        _fill_rect(
            layer, mask, w, h,
            int(round(cx)) - nose_w, int(round(cy + head_ry * 0.04)),
            int(round(cx)) + nose_w, int(round(cy + head_ry * 0.30)),
            (184, 138, 110, 255),
        )
        mouth_rx = max(2.0, head_rx * 0.30)
        mouth_ry = max(1.0, head_ry * 0.08)
        _fill_ellipse(layer, mask, w, h, cx, cy + head_ry * 0.50, mouth_rx, mouth_ry, (166, 94, 88, 255))
        _fill_rect(
            layer, mask, w, h,
            int(round(cx - mouth_rx * 0.8)), int(round(cy + head_ry * 0.50)),
            int(round(cx + mouth_rx * 0.8)), int(round(cy + head_ry * 0.50)) + max(1, int(mouth_ry * 0.45)),
            (92, 46, 44, 255),
        )

        # Face bounding box (tight around head/face so detector IoU aligns cleanly)
        bx0 = max(0, int(round(cx - head_rx * 1.08)))
        by0 = max(0, int(round(cy - head_ry * 1.15)))
        bx1 = min(w, int(round(cx + head_rx * 1.08)))
        by1 = min(h, int(round(cy + head_ry * 1.05)))
        bbox = (bx0, by0, max(1, bx1 - bx0), max(1, by1 - by0))
        return layer, mask, bbox, tuple(eye_points)

    def _draw_foreground_layer(
        self,
        base_img: bytearray,
        w: int,
        h: int,
    ) -> tuple[bytearray, bytearray, tuple[int, int, int, int]]:
        """Draw crisp foreground vertical posts / foliage markers at lower corners (away from face)."""
        layer = bytearray(base_img)
        mask = bytearray(w * h)

        fg_y0 = int(h * 0.68)
        post_w = max(2, w // 32)
        # Left foreground high-contrast striped railing post
        lx = max(1, int(w * 0.06))
        _fill_rect(layer, mask, w, h, lx, fg_y0, lx + post_w * 2, h, (236, 234, 228, 255))
        _fill_rect(layer, mask, w, h, lx + post_w // 2, fg_y0, lx + post_w, h, (24, 28, 34, 255))
        _fill_rect(layer, mask, w, h, lx + (post_w * 3) // 2, fg_y0, lx + post_w * 2, h, (24, 28, 34, 255))

        # Right foreground crisp marker post
        rx = min(w - post_w * 2 - 1, int(w * 0.88))
        if rx > lx + post_w * 3:
            _fill_rect(layer, mask, w, h, rx, fg_y0, rx + post_w * 2, h, (236, 234, 228, 255))
            _fill_rect(layer, mask, w, h, rx, fg_y0, rx + post_w // 2, h, (24, 28, 34, 255))
            _fill_rect(layer, mask, w, h, rx + post_w, fg_y0, rx + (post_w * 3) // 2, h, (24, 28, 34, 255))

        # Foreground horizontal railing cap across bottom edge
        cap_y = int(h * 0.90)
        _fill_rect(layer, mask, w, h, 0, cap_y, w, h, (38, 42, 48, 255))
        _fill_rect(layer, mask, w, h, 0, cap_y, w, min(h, cap_y + max(2, h // 64)), (222, 218, 210, 255))

        bbox = (0, fg_y0, w, max(1, h - fg_y0))
        return layer, mask, bbox

    def _to_monochrome_rgba(self, rgba: bytearray) -> None:
        """Convert RGBA buffer in-place to pure monochrome ``R = G = B = Y``."""
        simd = _get_simd()
        if simd is not None and hasattr(simd, "rgba_to_monochrome_simd") and len(rgba) >= 4:
            rgba[:] = simd.rgba_to_monochrome_simd(rgba, len(rgba) // 4, 1)
            return
        for i in range(0, len(rgba), 4):
            y = (77 * rgba[i] + 150 * rgba[i + 1] + 29 * rgba[i + 2]) >> 8
            rgba[i] = y
            rgba[i + 1] = y
            rgba[i + 2] = y

    def _add_noise_rgba(self, rgba: bytearray, sigma: float, *, monochrome: bool, seed: int) -> None:
        if sigma <= 0.0:
            return
        rng = random.Random(seed)
        gauss = rng.gauss
        if monochrome:
            for i in range(0, len(rgba), 4):
                n = int(round(gauss(0.0, sigma)))
                v = max(0, min(255, rgba[i] + n))
                rgba[i] = v
                rgba[i + 1] = v
                rgba[i + 2] = v
        else:
            for i in range(0, len(rgba), 4):
                rgba[i] = max(0, min(255, rgba[i] + int(round(gauss(0.0, sigma)))))
                rgba[i + 1] = max(0, min(255, rgba[i + 1] + int(round(gauss(0.0, sigma)))))
                rgba[i + 2] = max(0, min(255, rgba[i + 2] + int(round(gauss(0.0, sigma)))))

    def simulate_pdaf_pair(
        self,
        frame_or_rgba: SimulatedFrame | bytes | bytearray,
        width: int | None = None,
        height: int | None = None,
        *,
        signed_coc_px: float | None = None,
        object_distance_m: float | None = None,
        focus_distance_m: float | None = None,
        max_disparity: float = 16.0,
    ) -> tuple[bytearray, bytearray, float]:
        """Generate Dual-Pixel / split-aperture ``(pdaf_left, pdaf_right, disparity_px)`` luma planes.

        ``left`` is shifted by ``-d/2`` and ``right`` by ``+d/2`` so ``right[x + d] == left[x]``.
        Matches ``m11lab._simd.ncc_disparity_1d`` sign:
          - ``< 0`` for FRONT_FOCUSED
          - ``> 0`` for BACK_FOCUSED
          - ``0.0`` for IN_FOCUS
        """
        if isinstance(frame_or_rgba, SimulatedFrame):
            w, h = frame_or_rgba.width, frame_or_rgba.height
            luma = frame_or_rgba.luma
            if signed_coc_px is None and object_distance_m is None:
                signed_coc_px = frame_or_rgba.subject_coc_px
        else:
            if width is None or height is None:
                raise ValueError("width and height are required when passing raw RGBA/luma bytes")
            w, h = int(width), int(height)
            if w <= 0 or h <= 0:
                raise ValueError(f"invalid dimensions {w}x{h}")
            if len(frame_or_rgba) == w * h * 4:
                luma = rgba_to_luma(frame_or_rgba, w, h)
            elif len(frame_or_rgba) == w * h:
                luma = bytearray(frame_or_rgba)
            else:
                raise ValueError(
                    f"buffer length {len(frame_or_rgba)} matches neither RGBA ({w*h*4}) nor luma ({w*h})"
                )

        if not math.isfinite(max_disparity) or max_disparity <= 0.0:
            raise ValueError(f"max_disparity must be finite and > 0, got {max_disparity!r}")

        optics = self.optics.with_focus(focus_distance_m) if focus_distance_m is not None else self.optics
        if signed_coc_px is not None:
            coc_val = float(signed_coc_px)
            if not math.isfinite(coc_val):
                raise ValueError(f"signed_coc_px must be finite, got {signed_coc_px!r}")
            disparity = max(-max_disparity, min(max_disparity, coc_val * optics.pdaf_disparity_scale))
        elif object_distance_m is not None:
            disparity = optics.pdaf_disparity_px(object_distance_m, w, max_disparity=max_disparity)
        else:
            disparity = 0.0

        left = _shift_luma_x(luma, w, h, -0.5 * disparity)
        right = _shift_luma_x(luma, w, h, +0.5 * disparity)
        return left, right, disparity

    def render_scene_rgba(
        self,
        width: int = 480,
        height: int = 320,
        *,
        focus_distance_m: float | None = None,
        subject_distance_m: float = 2.0,
        foreground_distance_m: float = 1.0,
        background_distance_m: float = 6.0,
        subject_center: tuple[float, float] = (0.5, 0.46),
        subject_scale: float = 1.0,
        include_foreground: bool = True,
        include_pdaf: bool = False,
        blur_passes: int = 2,
        noise_sigma: float = 0.0,
        seed: int = 42,
    ) -> SimulatedFrame:
        """Render a physically grounded multi-depth portrait scene in RGBA8888."""
        if width < 4 or height < 4:
            raise ValueError(f"frame dimensions must be >= 4x4, got {width}x{height}")
        if subject_scale <= 0.0 or not math.isfinite(subject_scale):
            raise ValueError(f"subject_scale must be finite and > 0, got {subject_scale!r}")
        if not math.isfinite(noise_sigma) or noise_sigma < 0.0:
            raise ValueError(f"noise_sigma must be finite and >= 0, got {noise_sigma!r}")
        if len(subject_center) != 2 or not all(math.isfinite(v) for v in subject_center):
            raise ValueError(f"subject_center must be a finite (cx, cy) pair, got {subject_center!r}")

        optics = self.optics.with_focus(focus_distance_m) if focus_distance_m is not None else self.optics
        mono = self.mode.is_monochrome
        max_rad = max(1, min(32, min(width, height) // 8))

        # 1. Background layer (drawn crisp, then optically blurred for background_distance_m)
        bg_raw = self._draw_background(width, height)
        bg_r, bg_g, bg_b = optics.channel_blur_radii(
            background_distance_m, width, max_radius=max_rad, monochrome=mono
        )
        bg_blur = defocus_rgba(bg_raw, width, height, bg_r, bg_g, bg_b, passes=blur_passes)

        # 2. Subject layer (portrait + crisp eyes + collar pinstripes at subject_distance_m)
        subj_raw, subj_mask, subj_bbox, eye_pts = self._draw_subject_layer(
            bg_blur, width, height, subject_center, subject_scale
        )
        sr, sg, sb = optics.channel_blur_radii(
            subject_distance_m, width, max_radius=max_rad, monochrome=mono
        )
        subj_blur = defocus_rgba(subj_raw, width, height, sr, sg, sb, passes=blur_passes)
        mask_r = max(sr, sg, sb)
        subj_alpha = _blur_mask_plane(subj_mask, width, height, mask_r, passes=blur_passes) if mask_r > 0 else subj_mask
        comp = _composite_masked_rgba(bg_blur, subj_blur, subj_alpha, width, height)

        objects: list[SceneObject] = [
            SceneObject(
                name="background",
                kind="background",
                distance_m=background_distance_m,
                bbox=(0, 0, width, height),
            ),
            SceneObject(
                name="subject",
                kind="portrait",
                distance_m=subject_distance_m,
                bbox=subj_bbox,
                eye_points=eye_pts,
            ),
        ]

        # 3. Foreground layer (lower-corner striped railing posts at foreground_distance_m)
        fg_blur = None
        fg_alpha = None
        if include_foreground:
            fg_raw, fg_mask, fg_bbox = self._draw_foreground_layer(comp, width, height)
            fr, fg_g, fb = optics.channel_blur_radii(
                foreground_distance_m, width, max_radius=max_rad, monochrome=mono
            )
            fg_blur = defocus_rgba(fg_raw, width, height, fr, fg_g, fb, passes=blur_passes)
            fmask_r = max(fr, fg_g, fb)
            fg_alpha = _blur_mask_plane(fg_mask, width, height, fmask_r, passes=blur_passes) if fmask_r > 0 else fg_mask
            comp = _composite_masked_rgba(comp, fg_blur, fg_alpha, width, height)
            objects.append(
                SceneObject(
                    name="foreground",
                    kind="foreground",
                    distance_m=foreground_distance_m,
                    bbox=fg_bbox,
                )
            )

        if mono:
            self._to_monochrome_rgba(comp)
        if noise_sigma > 0.0:
            self._add_noise_rgba(comp, noise_sigma, monochrome=mono, seed=seed)

        subj_coc = optics.signed_coc_px(subject_distance_m, width)
        pdaf_left = None
        pdaf_right = None
        subj_disp = optics.pdaf_disparity_px(subject_distance_m, width)

        if include_pdaf:
            # Physically authentic per-layer split-aperture PDAF shift!
            bg_d = optics.pdaf_disparity_px(background_distance_m, width)
            bg_y = rgba_to_luma(bg_blur, width, height)
            l_comp = _shift_luma_x(bg_y, width, height, -0.5 * bg_d)
            r_comp = _shift_luma_x(bg_y, width, height, +0.5 * bg_d)

            subj_y = rgba_to_luma(subj_blur, width, height)
            l_subj = _shift_luma_x(subj_y, width, height, -0.5 * subj_disp)
            r_subj = _shift_luma_x(subj_y, width, height, +0.5 * subj_disp)
            l_smask = _shift_luma_x(subj_alpha, width, height, -0.5 * subj_disp)
            r_smask = _shift_luma_x(subj_alpha, width, height, +0.5 * subj_disp)
            l_comp = _composite_masked_luma(l_comp, l_subj, l_smask)
            r_comp = _composite_masked_luma(r_comp, r_subj, r_smask)

            if include_foreground and fg_blur is not None and fg_alpha is not None:
                fg_d = optics.pdaf_disparity_px(foreground_distance_m, width)
                fg_y = rgba_to_luma(fg_blur, width, height)
                l_fg = _shift_luma_x(fg_y, width, height, -0.5 * fg_d)
                r_fg = _shift_luma_x(fg_y, width, height, +0.5 * fg_d)
                l_fmask = _shift_luma_x(fg_alpha, width, height, -0.5 * fg_d)
                r_fmask = _shift_luma_x(fg_alpha, width, height, +0.5 * fg_d)
                l_comp = _composite_masked_luma(l_comp, l_fg, l_fmask)
                r_comp = _composite_masked_luma(r_comp, r_fg, r_fmask)

            pdaf_left = l_comp
            pdaf_right = r_comp

        return SimulatedFrame(
            width=width,
            height=height,
            rgba=comp,
            mode=self.mode,
            optics=optics,
            objects=objects,
            subject_coc_px=subj_coc,
            pdaf_left=pdaf_left,
            pdaf_right=pdaf_right,
            pdaf_disparity_px=subj_disp,
        )

    def render_scene_nv12(
        self,
        width: int = 480,
        height: int = 320,
        **kwargs,
    ) -> SimulatedFrame:
        """Render the multi-depth scene and also populate NV12 ``y_plane`` and ``uv_plane``."""
        if width < 4 or height < 4 or (width & 1) or (height & 1):
            raise ValueError(f"NV12 dimensions must be even integers >= 4, got {width}x{height}")
        frame = self.render_scene_rgba(width=width, height=height, **kwargs)
        y_plane, uv_plane = rgba_to_nv12(frame.rgba, width, height)
        if self.mode.is_monochrome:
            uv_plane = bytearray([128] * len(uv_plane))
        frame.y_plane = y_plane
        frame.uv_plane = uv_plane
        return frame
