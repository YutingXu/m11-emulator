# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Capture the firmware's own log messages.

The main program logs through one printf-style function,
``log(level, format, ...)``. Hooking its entry and formatting the message here
gives a readable boot log without modelling a serial port.
"""
from __future__ import annotations

import math
import re
import struct

_SPEC = re.compile(r"%([-+ #0]*)(\*|\d+)?(?:\.(\*|\d*))?(hh|h|ll|l|z)?([diuoxXbcsfFeEgGp%])")
_MAX_WIDTH = 4096


def _to_i32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value >> 31 else value


def format_message(machine, fmt: str, next_arg, *, arg_index: int = 2) -> str:
    """Expand a C format string; ``next_arg()`` returns the next 32-bit argument."""
    slot = [arg_index]

    def pull() -> int:
        slot[0] += 1
        return next_arg()

    def pull_u64() -> int:
        if slot[0] & 1:
            pull()
        lo = pull() & 0xFFFFFFFF
        hi = pull() & 0xFFFFFFFF
        return lo | (hi << 32)

    def expand(match):
        flags, width, precision, length, kind = match.groups()
        if kind == "%":
            return "%"
        if width == "*":
            w_val = _to_i32(pull())
            if w_val < 0:
                flags += "-"
                w_val = -w_val
            w: int | None = min(w_val, _MAX_WIDTH)
        elif width is not None:
            w = min(int(width), _MAX_WIDTH)
        else:
            w = None
        if precision == "*":
            p_val = _to_i32(pull())
            p: int | None = None if p_val < 0 else min(p_val, _MAX_WIDTH)
        elif precision is not None:
            p = 0 if precision == "" else min(int(precision), _MAX_WIDTH)
        else:
            p = None

        fval = 0.0
        if kind in "fFeEgG":
            fval = struct.unpack("<d", pull_u64().to_bytes(8, "little"))[0]
            prec = 6 if p is None else p
            alt = "#" if "#" in flags else ""
            text = format(fval, f"{alt}.{prec}{kind}")
            if not text.startswith("-") and not math.isnan(fval):
                if "+" in flags:
                    text = "+" + text
                elif " " in flags:
                    text = " " + text
        else:
            if length == "ll":                              # 64-bit: AAPCS even-slot aligned
                value = pull_u64()
                bits = 64
            else:
                value = pull() & 0xFFFFFFFF
                bits = 8 if length == "hh" else (16 if length == "h" else 32)
            masked = value & ((1 << bits) - 1)
            if kind == "s":
                text = machine.read_cstring(value, 256) if machine.is_mapped(value) else f"<{value:#x}>"
                if p is not None:
                    text = text[:p]
            elif kind == "c":
                text = chr(value & 0xFF)
            elif kind in "di":
                signed = masked - (1 << bits) if masked >> (bits - 1) else masked
                sign = "-" if signed < 0 else ("+" if "+" in flags else (" " if " " in flags else ""))
                digits = str(abs(signed))
                if p is not None:
                    digits = "" if (p == 0 and signed == 0) else digits.rjust(p, "0")
                text = sign + digits
            elif kind == "u":
                digits = str(masked)
                if p is not None:
                    digits = "" if (p == 0 and masked == 0) else digits.rjust(p, "0")
                text = digits
            elif kind == "p":
                text = f"{value:#x}"
            else:
                digits = format(masked, kind)
                if p is not None:
                    digits = "" if (p == 0 and masked == 0) else digits.rjust(p, "0")
                if kind == "o":
                    if "#" in flags and not digits.startswith("0"):
                        digits = "0" + digits
                    prefix = ""
                elif kind == "b":
                    prefix = "0b" if ("#" in flags and masked != 0) else ""
                else:
                    prefix = ("0x" if kind == "x" else "0X") if ("#" in flags and masked != 0) else ""
                text = prefix + digits

        if w is not None:
            zero_pad = (
                "0" in flags
                and "-" not in flags
                and kind in "diuoxXbfFeEgG"
                and not (kind in "diuoxXb" and p is not None)
                and not (kind in "fFeEgG" and not math.isfinite(fval))
            )
            if zero_pad:
                prefix = ""
                body = text
                if body.startswith(("-", "+", " ")):
                    prefix, body = body[0], body[1:]
                elif body.startswith(("0x", "0X", "0b")):
                    prefix, body = body[:2], body[2:]
                text = prefix + body.rjust(max(0, w - len(prefix)), "0")
            elif "-" in flags:
                text = text.ljust(w)
            else:
                text = text.rjust(w)
        return text
    return _SPEC.sub(expand, fmt)


class LogCapture:
    """Collects messages from a ``log(level, format, ...)`` function."""

    def __init__(self, machine, address: int, *, echo: bool = False):
        self.machine, self.echo = machine, echo
        self.lines: list[tuple[int, int, int, str]] = []     # (time, core, level, text)
        machine.on(address, self._on_call, "log")

    def _on_call(self, machine) -> None:
        level, fmt_address = machine.arg(0), machine.arg(1)
        if not machine.is_mapped(fmt_address):
            return
        position = [2]

        def next_arg() -> int:
            position[0] += 1
            return machine.arg(position[0] - 1)

        fmt = ""
        try:
            fmt = machine.read_cstring(fmt_address, 400)
            text = format_message(machine, fmt, next_arg)
        except Exception as error:                            # a bad pointer must not end the run
            text = f"{fmt or f'<{fmt_address:#x}>'}  <could not format: {error}>"
        text = text.rstrip("\r\n")
        self.lines.append((machine.time, machine.current.index, level, text))
        if self.echo:
            print(f"[{machine.time:>12,} core {machine.current.index} L{level}] {text}", flush=True)

    @property
    def text(self) -> str:
        return "\n".join(f"[{t:>12,} core {c} L{level}] {text}" for t, c, level, text in self.lines)
