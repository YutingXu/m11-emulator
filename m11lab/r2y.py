# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Decoder and patcher for Leica M11's native ``img/data/r2y.bin`` (``R2YS``) ISP map.

Container layout (verified against LEICA_M11_2.6.4.FW, 53,008 bytes, 315 records):
  0x00..0x04  magic ``b"R2YS"``
  0x04..0x08  total file size (uint32 LE)
  0x08..0x40  null-padded ASCII path (``img/data/r2y.bin``)
  0x40..0x50  4x uint32 header: ``(reserved=0, version=1, group=8, record_count=315)``
  0x50..idx   ``record_count`` variable-length index entries:
                ``<5I``: ``(rec_type, rec_len, data_len, data_off, param_id)``
                followed by ``(rec_len - 20) // 4`` signed int32 condition values
  idx..end    packed parameter payload blocks (some records share identical payloads)

Decoded SC2000A R2Y hardware tables:
- ``pid=24`` (18 B): 3x3 Q8 RGB->YCbCr matrix (``[77, 150, 29; -43, -85, 128; 128, -107, -21]``)
- ``pid=20`` (512 B): 256-entry uint16 sRGB gamma LUT
- ``type=1026, pid=6`` (2048 B each, conds ``-3..+3``): 1024-entry uint16 Tone Control LUTs
- ``type=518, pid=42`` (44 B each, conds ``(0, 200000, sat)`` for ``sat in -3..+3`` and ``10=B&W``):
  saturation / monochrome chroma gain tables
- ``type=6, pid=13`` (32 B each): ISO-ranged chroma suppression tables
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from . import _simd


@dataclass
class R2yRecord:
    """One variable-length record inside an ``R2YS`` parameter map."""

    index: int
    rec_type: int
    param_id: int
    conditions: tuple[int, ...]
    data_off: int
    data_len: int


class R2yFile:
    """Lossless reader and in-place patcher for Leica M11 ``img/data/r2y.bin``."""

    MAGIC = b"R2YS"

    def __init__(self, raw: bytearray, path_name: str, header_words: tuple[int, int, int, int],
                 records: list[R2yRecord], data_start: int):
        self._raw = raw
        self.path_name = path_name
        self.header_words = header_words
        self.records = records
        self.data_start = data_start

    @classmethod
    def parse(cls, data: bytes) -> "R2yFile":
        if len(data) < 0x50 or data[:4] != cls.MAGIC:
            raise ValueError("not a valid R2YS parameter map")
        total_sz = struct.unpack_from("<I", data, 4)[0]
        if total_sz != len(data):
            raise ValueError(f"R2YS size mismatch: header {total_sz} != actual {len(data)}")
        path_name = data[8:0x40].split(b"\x00", 1)[0].decode("ascii", "replace")
        hdr = struct.unpack_from("<4I", data, 0x40)
        n_rec = hdr[3]
        pos = 0x50
        records: list[R2yRecord] = []
        for idx in range(n_rec):
            if pos + 20 > len(data):
                raise ValueError(f"truncated R2YS index at record {idx}")
            rec_type, rec_len, data_len, data_off, param_id = struct.unpack_from("<5I", data, pos)
            if rec_len < 20 or (rec_len - 20) % 4 != 0 or pos + rec_len > len(data):
                raise ValueError(f"invalid R2YS record {idx} length {rec_len}")
            n_cond = (rec_len - 20) // 4
            conds = struct.unpack_from(f"<{n_cond}i", data, pos + 20) if n_cond else ()
            if data_off + data_len > len(data):
                raise ValueError(f"R2YS record {idx} payload out of bounds")
            records.append(R2yRecord(idx, rec_type, param_id, conds, data_off, data_len))
            pos += rec_len
        data_start = pos
        for rec in records:
            if rec.data_off < data_start:
                raise ValueError(
                    f"R2YS record {rec.index} payload offset {rec.data_off:#x} precedes data section {data_start:#x}"
                )
        return cls(bytearray(data), path_name, hdr, records, data_start)

    def to_bytes(self) -> bytes:
        return bytes(self._raw)

    def payload(self, rec: R2yRecord) -> bytes:
        return bytes(self._raw[rec.data_off : rec.data_off + rec.data_len])

    def set_payload(self, rec: R2yRecord, data: bytes, *, allow_shared: bool = False) -> None:
        if len(data) != rec.data_len:
            raise ValueError(f"record #{rec.index} requires {rec.data_len} bytes, got {len(data)}")
        if not allow_shared:
            rec_end = rec.data_off + rec.data_len
            overlaps = [
                r.index for r in self.records
                if r.index != rec.index
                and r.data_off < rec_end
                and rec.data_off < r.data_off + r.data_len
            ]
            if overlaps:
                raise ValueError(
                    f"record #{rec.index} payload [{rec.data_off:#x}, {rec_end:#x}) overlaps with "
                    f"records {overlaps}; pass allow_shared=True to overwrite all aliases"
                )
        self._raw[rec.data_off : rec.data_off + rec.data_len] = data

    # ---- High-level named ISP tables ----------------------------------------

    def find_records(self, *, rec_type: int | None = None,
                     param_id: int | None = None) -> list[R2yRecord]:
        return [
            r for r in self.records
            if (rec_type is None or r.rec_type == rec_type)
            and (param_id is None or r.param_id == param_id)
        ]

    def yc_matrix(self) -> list[list[int]]:
        """Return the 3x3 Q8 RGB->YCbCr matrix (``pid=24``, 18 bytes)."""
        recs = self.find_records(rec_type=2, param_id=24)
        if not recs:
            raise KeyError("YC matrix record (type=2, pid=24) not found")
        if recs[0].data_len != 18:
            raise ValueError(f"YC matrix record #{recs[0].index} has invalid data_len={recs[0].data_len} (expected 18)")
        vals = struct.unpack("<9h", self.payload(recs[0]))
        return [list(vals[0:3]), list(vals[3:6]), list(vals[6:9])]

    def gamma_lut(self) -> list[int]:
        """Return the 256-entry uint16 sRGB gamma LUT (``pid=20``, 512 bytes)."""
        recs = self.find_records(rec_type=2, param_id=20)
        if not recs:
            raise KeyError("gamma LUT record (type=2, pid=20) not found")
        if recs[0].data_len != 512:
            raise ValueError(f"gamma LUT record #{recs[0].index} has invalid data_len={recs[0].data_len} (expected 512)")
        return list(struct.unpack("<256H", self.payload(recs[0])))

    def tone_tables(self) -> dict[int, list[int]]:
        """Return Leica's 1024-entry Tone Control LUTs keyed by contrast level (-3..+3)."""
        out: dict[int, list[int]] = {}
        for rec in self.find_records(rec_type=1026, param_id=6):
            if rec.conditions and rec.data_len == 2048:
                out[rec.conditions[0]] = list(struct.unpack("<1024H", self.payload(rec)))
        return out

    def set_tone_table(self, contrast: int, values: list[int]) -> None:
        """Replace the 1024-entry Tone Control LUT for ``contrast`` (-3..+3)."""
        if len(values) != 1024:
            raise ValueError(f"tone table must have 1024 entries, got {len(values)}")
        for rec in self.find_records(rec_type=1026, param_id=6):
            if rec.conditions and rec.conditions[0] == contrast:
                clamped = [max(0, min(65535, int(v))) for v in values]
                self.set_payload(rec, struct.pack("<1024H", *clamped))
                return
        raise KeyError(f"no tone table for contrast={contrast}")

    def saturation_tables(self) -> dict[int, list[int]]:
        """Return signed saturation/chroma tables keyed by level (-3..+3, and 10=Monochrome)."""
        out: dict[int, list[int]] = {}
        for rec in self.find_records(rec_type=518, param_id=42):
            if len(rec.conditions) >= 3 and rec.data_len == 44:
                out[rec.conditions[2]] = list(struct.unpack("<22h", self.payload(rec)))
        return out

    def set_saturation_scale(self, sat_level: int, scale: float) -> None:
        """Scale the signed chroma gain entries (words 3..10) of a saturation level table."""
        for rec in self.find_records(rec_type=518, param_id=42):
            if len(rec.conditions) >= 3 and rec.conditions[2] == sat_level:
                if rec.data_len != 44:
                    raise ValueError(
                        f"saturation table record #{rec.index} has invalid data_len={rec.data_len} (expected 44)"
                    )
                words = list(struct.unpack("<22h", self.payload(rec)))
                # Words 3..10 are signed chroma gain coefficients; words 11..13 are
                # calibrated threshold/knee parameters preserved even in monochrome (sat=10).
                for i in range(3, 11):
                    words[i] = max(-32768, min(32767, int(round(words[i] * scale))))
                self.set_payload(rec, struct.pack("<22h", *words))
                return
        raise KeyError(f"no saturation table for level={sat_level}")

    def apply_to_rgba_nv12(
        self,
        rgba: bytes | bytearray,
        width: int,
        height: int,
        *,
        contrast: int = 0,
        sat_level: int = 0,
    ) -> tuple[bytes, bytes]:
        """Run this ``r2y.bin`` file's gamma + tone + YC matrix + saturation tables on RGBA -> NV12."""
        gamma = self.gamma_lut()
        tones = self.tone_tables()
        if contrast not in tones:
            raise KeyError(f"no tone table for contrast={contrast}")
        yc = self.yc_matrix()
        flat_yc = [v for row in yc for v in row]
        sats = self.saturation_tables()
        sat_scale = 1.0
        if sat_level in sats:
            words = sats[sat_level]
            num = sum(abs(w) for w in words[3:11])
            if num == 0:
                sat_scale = 0.0
            elif 0 in sats:
                den = sum(abs(w) for w in sats[0][3:11])
                if den > 0:
                    sat_scale = num / den
        y_out, uv_out = _simd.r2y_process_rgba_to_nv12_simd(
            rgba, width, height, gamma, tones[contrast], flat_yc, sat_scale=sat_scale
        )
        return bytes(y_out), bytes(uv_out)

    def summary(self) -> dict[str, object]:
        tones = self.tone_tables()
        sats = self.saturation_tables()
        return {
            "path": self.path_name,
            "size": len(self._raw),
            "records": len(self.records),
            "tone_contrasts": sorted(tones.keys()),
            "saturation_levels": sorted(sats.keys()),
            "gamma_entries": len(self.gamma_lut()) if self.find_records(rec_type=2, param_id=20) else 0,
            "has_yc_matrix": bool(self.find_records(rec_type=2, param_id=24)),
        }
