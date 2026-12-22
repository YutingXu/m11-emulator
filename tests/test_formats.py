# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Format readers, exercised on synthetic data only (no Leica firmware needed)."""
import contextlib
import hashlib
import io
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from m11lab import devicetree
from m11lab.cli import main
from m11lab.container import (
    ContainerError, _decompress_stream_python, decompress, decompress_stream, parse_header,
)
from m11lab.firmware import Firmware
from m11lab.image import Image, ImageError


def varint(value):
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def make_fw(stream: bytes, size: int, escape: int = 0xA1) -> bytes:
    payload = bytes([escape]) + stream
    header = bytearray(0x48)
    struct.pack_into("<6I", header, 0, 0x2E2CAF3E, 0x48, 0x10, size, 1, len(payload))
    header[0x18:0x28] = hashlib.md5(payload).digest()
    header[0x28:0x2C] = b"TSUC"
    struct.pack_into("<4I", header, 0x2C, 0x1004, 0x011A2424, 0, 0)
    header[0x3C:0x42] = b"9.9.9\0"
    struct.pack_into("<I", header, 0x44, 0xD1D350C1)
    return bytes(header) + payload


class ContainerTests(unittest.TestCase):
    def test_literals_escape_and_copies(self):
        e = 0xA1
        stream = (b"abcd" + bytes([e]) + varint(4) + varint(4)        # copy "abcd"
                  + bytes([e, 0])                                    # literal escape byte
                  + b"x" + bytes([e]) + varint(5) + varint(1)        # overlapping run of "x"
                  + bytes([e]) + varint(200) + varint(300 - 100))    # long copy, multi-byte varints
        prefix = b"abcdabcd" + bytes([e]) + b"x" + b"xxxxx"
        # Make the long copy valid: it needs at least 200 bytes of history.
        filler = bytes(range(32, 127)) * 3
        stream = filler + stream
        history = filler + prefix
        expected = history + history[len(history) - 200:len(history) - 200 + 200]
        fw = make_fw(stream, len(expected))
        self.assertEqual(decompress(fw), expected)

    def test_header_fields(self):
        header = parse_header(make_fw(b"hi", 2))
        self.assertEqual(header.bundle_type, "CUST")
        self.assertEqual(header.bundle_version_text, "01.26.36.36")
        self.assertEqual(header.label, "9.9.9")

    def test_corrupt_payload_is_refused(self):
        fw = bytearray(make_fw(b"hello", 5))
        fw[-1] ^= 1
        with self.assertRaises(ContainerError):
            decompress(bytes(fw))

    def test_wrong_size_is_refused(self):
        with self.assertRaises(ContainerError):
            decompress(make_fw(b"hello", 6))

    def test_short_header_len_is_refused_and_extended_label_parses(self):
        fw = bytearray(make_fw(b"hi", 2))
        struct.pack_into("<I", fw, 0x04, 0x44)
        struct.pack_into("<I", fw, 0x40, 0xD1D350C1)
        with self.assertRaises(ContainerError):
            parse_header(bytes(fw))

        payload = bytes([0xA1]) + b"hi"
        ext = bytearray(0x50)
        struct.pack_into("<6I", ext, 0, 0x2E2CAF3E, 0x50, 0x10, 2, 1, len(payload))
        ext[0x18:0x28] = hashlib.md5(payload).digest()
        ext[0x28:0x2C] = b"TSUC"
        struct.pack_into("<4I", ext, 0x2C, 0x1004, 0x011A2424, 0, 0)
        ext[0x3C:0x48] = b"1.2.3-rc1\0\0\0"
        struct.pack_into("<I", ext, 0x4C, 0xD1D350C1)
        header = parse_header(bytes(ext) + payload)
        self.assertEqual(header.label, "1.2.3-rc1")

    def test_truncated_varints_and_output_limit_raise_container_error(self):
        for bad_stream in (
            bytes([0xA1, 0xA1]),                   # trailing escape byte
            bytes([0xA1, 0xA1, 0x81]),             # truncated multi-byte length varint
            bytes([0xA1, 0xA1, 0x04]),             # length without distance
            bytes([0xA1, 0xA1, 0x04, 0x81]),       # truncated multi-byte distance varint
        ):
            with self.assertRaises(ContainerError):
                decompress_stream(bad_stream)
        huge_stream = bytes([0xA1]) + b"a" + bytes([0xA1]) + varint(1000) + varint(1)
        with self.assertRaises(ContainerError):
            decompress_stream(huge_stream, max_output=64)
        with self.assertRaises(ContainerError):
            decompress(make_fw(huge_stream[1:], 1001), max_output=64)

        # 5-byte varint whose terminating byte overflows 32 bits must raise ContainerError.
        overflow_stream = bytes([0xA1, 0xA1, 0x90, 0x80, 0x80, 0x80, 0x00, 0x01])
        with self.assertRaises(ContainerError):
            decompress_stream(overflow_stream)


    def test_c_and_python_unpackers_agree_on_good_and_damaged_streams(self):
        def run(unpack, stream, limit):
            try:
                return unpack(stream, limit)
            except ContainerError as error:
                return str(error)

        def in_c(stream, limit):
            return decompress_stream(stream, max_output=limit)

        rng = random.Random(1)
        for _ in range(400):
            stream, size = bytearray([0xA1]), 0
            for _ in range(rng.randrange(1, 30)):
                kind = rng.randrange(3)
                if kind == 0 or not size:
                    run_length = rng.randrange(1, 9)
                    stream += bytes(rng.randrange(0xA0) for _ in range(run_length))
                    size += run_length
                elif kind == 1:
                    stream += bytes([0xA1, 0])
                    size += 1
                else:                                        # the copy may overlap itself
                    length = rng.choice((1, 5, 127, 128, 20000))
                    stream += bytes([0xA1]) + varint(length) + varint(rng.randrange(1, size + 1))
                    size += length
            stream = bytes(stream)
            expected = _decompress_stream_python(stream, None)
            self.assertEqual(len(expected), size)
            for limit in (None, size, size - 1):
                self.assertEqual(run(in_c, stream, limit), run(_decompress_stream_python, stream, limit))
            damaged = bytearray(stream[:rng.randrange(1, len(stream) + 1)])
            damaged[rng.randrange(len(damaged))] = rng.randrange(256)
            damaged = bytes(damaged)
            self.assertEqual(run(in_c, damaged, 100_000), run(_decompress_stream_python, damaged, 100_000))


class MalformedInputTests(unittest.TestCase):
    """Damaged or hostile files must fail with a clear error, quickly and without using much memory."""

    def test_declared_size_bounds_the_output(self):
        # The stream expands to 1000 bytes but the header admits to 10.
        bomb = b"a" + bytes([0xA1]) + varint(999) + varint(1)
        with self.assertRaisesRegex(ContainerError, "exceeds limit"):
            decompress(make_fw(bomb, 10))
        # A header that declares more than the cap is refused before any work.
        with self.assertRaisesRegex(ContainerError, "exceeds limit"):
            decompress(make_fw(b"a", 0xFFFFFFFF))

    def test_overlapping_entries_and_control_characters_in_names(self):
        big = bytearray(make_image([(1, b"x" * 4000, ""), (2, b"y" * 8, ""), (3, b"z" * 8, "")]))
        for index in (1, 2):                                  # point every entry at the same large block
            struct.pack_into("<2I", big, 0x28 + 0x38 * index + 0x18, 0, 4000)
        with self.assertRaisesRegex(ImageError, "overlap"):
            Image(bytes(big))
        named = Image(make_image([(1, b"abc", "a\x1b[2Jb")]))
        self.assertEqual(named.entries[0].name, "a?[2Jb")

    def test_device_tree_depth_limit(self):
        def nested(depth):
            tree = (struct.pack(">I", 1) + b"\0" * 4) * depth + struct.pack(">I", 2) * depth + struct.pack(">I", 9)
            header = struct.pack(">10I", devicetree.FDT_MAGIC, 40 + len(tree), 40, 40 + len(tree),
                                 40, 17, 16, 0, 0, len(tree))
            return header + tree
        devicetree.parse(nested(devicetree.MAX_DEPTH))
        with self.assertRaisesRegex(devicetree.DeviceTreeError, "nested"):
            devicetree.parse(nested(devicetree.MAX_DEPTH + 1))

    def test_checksum_errors_and_cli_exit_codes(self):
        image = make_image([(0x01010001, b"\x42" * 64, "")])
        damaged = bytearray(image)
        damaged[0x28 + 0x38] ^= 0xFF
        with tempfile.TemporaryDirectory() as tmp:
            good, bad, junk = (Path(tmp) / n for n in ("good.fw", "bad.fw", "junk.fw"))
            good.write_bytes(make_fw(image, len(image)))
            bad.write_bytes(make_fw(bytes(damaged), len(damaged)))      # outer MD5 is right, inner one is not
            junk.write_bytes(b"not firmware" * 20)
            Firmware(good)
            Firmware(bad, verify=False)
            with self.assertRaises(ImageError):
                Firmware(bad)

            def run(*argv):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = main([str(a) for a in argv])
                return code, out.getvalue(), err.getvalue()
            self.assertEqual(run("info", good)[0], 0)
            code, out, _ = run("info", bad)                              # still lists what it can
            self.assertEqual(code, 1)
            self.assertIn("0/1 component MD5s ok", out)
            for path in (junk, Path(tmp) / "missing.fw"):
                code, _, err = run("info", path)
                self.assertEqual(code, 2)
                self.assertTrue(err.startswith("error: "), err)


class CommandLineTests(unittest.TestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()

    @unittest.skipIf(os.name == "nt", "POSIX pipes and signals")
    def test_a_closed_pipe_ends_quietly(self):
        # Closing before the command writes makes this deterministic.
        read_end, write_end = os.pipe()
        os.close(read_end)
        done = subprocess.run([sys.executable, "-m", "m11lab", "sensors"], stdout=write_end,
                              stderr=subprocess.PIPE, cwd=Path(__file__).parent.parent, timeout=60)
        os.close(write_end)
        self.assertEqual((done.returncode, done.stderr), (141, b""))

    def test_interrupt_has_no_traceback(self):
        with mock.patch("m11lab.cli.Firmware", side_effect=KeyboardInterrupt):
            code, _, err = self.run_main("info", "x.fw")
        self.assertEqual((code, err), (130, "\ninterrupted\n"))

    def test_failed_unpack_leaves_nothing_behind(self):
        image = make_image([(1, b"a" * 64, "one"), (2, b"b" * 64, "two")])
        with tempfile.TemporaryDirectory() as tmp:
            fw, out = Path(tmp) / "x.fw", Path(tmp) / "out"
            unused = next(b for b in range(256) if b not in image)
            fw.write_bytes(make_fw(image, len(image), escape=unused))
            write, calls = Path.write_bytes, []

            def full_disk(path, data):
                calls.append(path)
                if len(calls) == 2:
                    raise OSError(28, "No space left on device")
                return write(path, data)

            with mock.patch.object(Path, "write_bytes", full_disk):
                self.assertEqual(self.run_main("unpack", fw, out)[0], 2)
            self.assertFalse(out.exists())
            self.assertEqual(self.run_main("unpack", fw, out)[0], 0)
            self.assertEqual(len(list(out.iterdir())), 2)

    def test_scripts_load_dataclasses_and_report_where_they_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "hook.py"
            script.write_text("from __future__ import annotations\nfrom dataclasses import dataclass\n"
                              "@dataclass\nclass A:\n    x: int = 0\n"
                              "def setup(machine, firmware):\n    {}['missing']\n")
            fake = mock.MagicMock()
            with mock.patch("m11lab.cli.Firmware", return_value=fake):
                code, _, err = self.run_main("boot", "x.fw", "--script", script)
            self.assertEqual(code, 1)
            self.assertIn("line 7, in setup", err)

    def test_debug_commands_must_be_ascii(self):
        code, _, err = self.run_main("boot", "x.fw", "--debug-cmd", "h\u00e9lp")
        self.assertEqual(code, 2)
        self.assertIn("plain ASCII", err)


def make_image(files):
    """files: list of (type, data, name)."""
    table_len = 0x38 * len(files)
    body, entries = bytearray(), []
    for ctype, data, name in files:
        off = len(body)
        body += data + b"\0" * (-len(data) % 8)
        name_off = len(body)
        raw_name = name.encode() + b"\0" if name else b""
        body += raw_name + b"\0" * (-len(raw_name) % 8)
        entry = bytearray(0x38)
        struct.pack_into("<4I", entry, 0, 0x38, ctype, 0, 7)
        struct.pack_into("<2I", entry, 0x18, off, len(data))
        entry[0x20:0x30] = hashlib.md5(data).digest()
        struct.pack_into("<2I", entry, 0x30, len(raw_name), name_off if name else 0)
        entries.append(bytes(entry))
    table = b"".join(entries)
    header = bytearray(0x28)
    struct.pack_into("<5I", header, 0, 0x70C4EAD3, 0x10, 0x28, len(files), table_len)
    header[0x14:0x24] = hashlib.md5(table).digest()
    return bytes(header) + table + bytes(body)


class ImageTests(unittest.TestCase):
    def test_entries_names_and_checksums(self):
        image = Image(make_image([(0x02020001, b"colour table", "img/data/r2y.bin"),
                                  (0x01010001, b"\x42" * 100, "")]))
        self.assertTrue(image.table_md5_ok())
        self.assertEqual(image.verify(), [])
        self.assertEqual(image.entries[0].name, "img/data/r2y.bin")
        self.assertEqual(image.read(0), b"colour table")
        self.assertEqual(image.entries[1].label, "main RTOS")
        self.assertEqual(image.find(type=0x01010001).index, 1)

    def test_modified_file_is_detected(self):
        data = bytearray(make_image([(0x02020001, b"colour table", "a.bin")]))
        data[0x28 + 0x38] ^= 0xFF          # first byte of the first file
        self.assertEqual(Image(bytes(data)).verify(), [0])

    def test_malformed_image_tables_and_names_raise_image_error(self):
        bad_off = bytearray(make_image([(0x02020001, b"abc", "a.bin")]))
        struct.pack_into("<I", bad_off, 0x08, 0x20)          # table_off < 0x28
        with self.assertRaises(ImageError):
            Image(bytes(bad_off))

        bad_count = bytearray(make_image([(0x02020001, b"abc", "a.bin")]))
        struct.pack_into("<I", bad_count, 0x0C, 5)           # count exceeds table_len
        with self.assertRaises(ImageError):
            Image(bytes(bad_count))

        bad_name = bytearray(make_image([(0x02020001, b"abc", "a.bin")]))
        struct.pack_into("<2I", bad_name, 0x28 + 0x30, 64, len(bad_name))
        with self.assertRaises(ImageError):
            Image(bytes(bad_name))


def make_fdt():
    strings = b"compatible\0reg\0#address-cells\0#size-cells\0ranges\0status\0"
    def off(name): return strings.index(name.encode() + b"\0")
    def prop(name, value):
        return struct.pack(">3I", 3, len(value), off(name)) + value + b"\0" * (-len(value) % 4)
    def node(name, *body):
        raw = name.encode() + b"\0"
        return struct.pack(">I", 1) + raw + b"\0" * (-len(raw) % 4) + b"".join(body) + struct.pack(">I", 2)
    cells = lambda *v: struct.pack(f">{len(v)}I", *v)
    tree = node("",
                prop("#address-cells", cells(1)), prop("#size-cells", cells(1)),
                node("uart@1e700010", prop("compatible", b"vendor,uart\0"),
                     prop("reg", cells(0x1E700010, 0x10)), prop("status", b"okay\0")),
                node("bus@20000000", prop("#address-cells", cells(1)), prop("#size-cells", cells(1)),
                     prop("ranges", cells(0, 0x20000000, 0x10000)),
                     node("timer@100", prop("compatible", b"vendor,timer\0"),
                          prop("reg", cells(0x100, 0x20)))),
                node("i2c@1e003000", prop("#address-cells", cells(1)), prop("#size-cells", cells(0)),
                     prop("reg", cells(0x1E003000, 0x400)),
                     node("sensor@1a", prop("reg", cells(0x1A))))) + struct.pack(">I", 9)
    off_struct = 40
    off_strings = off_struct + len(tree)
    total = off_strings + len(strings)
    header = struct.pack(">10I", 0xD00DFEED, total, off_struct, off_strings, 40, 17, 16, 0,
                         len(strings), len(tree))
    return header + tree + strings


class DeviceTreeTests(unittest.TestCase):
    def test_regions_follow_ranges_and_skip_non_memory_buses(self):
        blob = b"junk" * 5 + make_fdt() + b"tail"
        (offset, size), = devicetree.find_blobs(blob)
        root = devicetree.parse(blob[offset:offset + size])
        found = {(r.path, r.base, r.size) for r in devicetree.regions(root)}
        self.assertEqual(found, {("/uart@1e700010", 0x1E700010, 0x10),
                                 ("/bus@20000000/timer@100", 0x20000100, 0x20),
                                 ("/i2c@1e003000", 0x1E003000, 0x400)})

    def test_malformed_devicetree_and_zero_step_raise_devicetree_error(self):
        # String table entry without NUL before total, even with trailing NUL after total.
        strings = b"reg"
        tree = (struct.pack(">I", 1) + b"\0\0\0\0"
                + struct.pack(">3I", 3, 4, 0) + struct.pack(">I", 0)
                + struct.pack(">I", 2) + struct.pack(">I", 9))
        off_struct = 40
        off_strings = off_struct + len(tree)
        total = off_strings + len(strings)
        hdr = struct.pack(">10I", devicetree.FDT_MAGIC, total, off_struct, off_strings,
                          40, 17, 16, 0, len(strings), len(tree))
        with self.assertRaises(devicetree.DeviceTreeError):
            devicetree.parse(hdr + tree + strings + b"\0")

        # Property header truncated at total boundary.
        trunc_tree = struct.pack(">I", 1) + b"\0\0\0\0" + struct.pack(">I", 3)
        hdr2 = struct.pack(">10I", devicetree.FDT_MAGIC, 40 + len(trunc_tree), 40,
                           40 + len(trunc_tree), 40, 17, 16, 0, 0, len(trunc_tree))
        with self.assertRaises(devicetree.DeviceTreeError):
            devicetree.parse(hdr2 + trunc_tree + b"\0" * 16)

        # Property payload running past total.
        over_tree = (struct.pack(">I", 1) + b"\0\0\0\0"
                     + struct.pack(">3I", 3, 64, 0) + struct.pack(">I", 2))
        hdr3 = struct.pack(">10I", devicetree.FDT_MAGIC, 40 + len(over_tree) + 4, 40,
                           40 + len(over_tree), 40, 17, 16, 0, 4, len(over_tree))
        with self.assertRaises(devicetree.DeviceTreeError):
            devicetree.parse(hdr3 + over_tree + b"reg\0" + b"\0" * 80)

        # _translate step == 0 raises DeviceTreeError instead of ValueError.
        root = devicetree.Node("", props={"#address-cells": struct.pack(">I", 0)})
        bus = devicetree.Node("bus", parent=root, props={
            "#address-cells": struct.pack(">I", 0),
            "#size-cells": struct.pack(">I", 0),
            "ranges": struct.pack(">I", 0),
        })
        root.children.append(bus)
        with self.assertRaises(devicetree.DeviceTreeError):
            devicetree._translate(bus, 0)

        # Missing _END marker raises DeviceTreeError.
        no_end_tree = struct.pack(">I", 1) + b"\0\0\0\0" + struct.pack(">I", 2)
        hdr_no_end = struct.pack(">10I", devicetree.FDT_MAGIC, 40 + len(no_end_tree), 40,
                                 40 + len(no_end_tree), 40, 17, 16, 0, 0, len(no_end_tree))
        with self.assertRaises(devicetree.DeviceTreeError):
            devicetree.parse(hdr_no_end + no_end_tree)

        # Unclosed _BEGIN before _END raises DeviceTreeError.
        unclosed_tree = struct.pack(">I", 1) + b"\0\0\0\0" + struct.pack(">I", 9)
        hdr_unclosed = struct.pack(">10I", devicetree.FDT_MAGIC, 40 + len(unclosed_tree), 40,
                                   40 + len(unclosed_tree), 40, 17, 16, 0, 0, len(unclosed_tree))
        with self.assertRaises(devicetree.DeviceTreeError):
            devicetree.parse(hdr_unclosed + unclosed_tree)

        # Multiple top-level root nodes raise DeviceTreeError.
        two_roots = (
            struct.pack(">I", 1) + b"\0\0\0\0" + struct.pack(">I", 2)
            + struct.pack(">I", 1) + b"\0\0\0\0" + struct.pack(">I", 2)
            + struct.pack(">I", 9)
        )
        hdr_two = struct.pack(">10I", devicetree.FDT_MAGIC, 40 + len(two_roots), 40,
                              40 + len(two_roots), 40, 17, 16, 0, 0, len(two_roots))
        with self.assertRaises(devicetree.DeviceTreeError):
            devicetree.parse(hdr_two + two_roots)

        # find_blobs requires 40 <= off_struct < total and 40 <= off_strings < total.
        bad_off_struct = struct.pack(">10I", devicetree.FDT_MAGIC, 48, 36, 44, 40, 17, 16, 0, 4, 4) + b"\0" * 8
        bad_off_strings = struct.pack(">10I", devicetree.FDT_MAGIC, 48, 40, 48, 40, 17, 16, 0, 0, 8) + b"\0" * 8
        self.assertEqual(devicetree.find_blobs(bad_off_struct), [])
        self.assertEqual(devicetree.find_blobs(bad_off_strings), [])


class FirmwareDecodingTests(unittest.TestCase):
    def test_neon_vshl64_sites_rejects_q1_odd_register_data_words(self):
        # Valid Q=0 (0xf37104a0), valid Q=1 even regs (0xf3720440, 0xf37424e6 D=N=M=1),
        # invalid Q=1 odd Vd (0xf23ff44f, 0xf33ff44f, 0xf2701440), Vn<0> (0xf2310440), Vm<0> (0xf2300441)
        words = [0xF37104A0, 0xF3720440, 0xF37424E6, 0xF23FF44F, 0xF33FF44F, 0xF2701440, 0xF2310440, 0xF2300441]
        raw = struct.pack(f"<{len(words)}I", *words)
        fw_cls = type("StubFW", (), {"rtos": raw, "neon_vshl64_sites": Firmware.neon_vshl64_sites})
        sites = fw_cls().neon_vshl64_sites(0x41000000)
        self.assertEqual(sites, [0x41000000, 0x41000004, 0x41000008])

    def test_machine_bootloader_switches_vector_base_on_rtos_entry(self):
        from m11lab.firmware import Profile
        # Synthetic 4-core bootloader at 0x40000000 that jumps directly to RTOS at 0x41000000:
        # ldr pc, [pc, #-4]; .word 0x41000000
        bl = struct.pack("<2I", 0xE51FF004, 0x41000000)
        rtos = struct.pack("<I", 0xEAFFFFFE)
        profile = Profile(name="synthetic", sha256="0" * 64,
                          ram=((0x40000000, 0x10000, "bl"), (0x41000000, 0x10000, "rtos")))
        fw = object.__new__(Firmware)
        fw.sha256 = profile.sha256
        fw.profile = profile
        fw_cls = type("BootFW", (Firmware,), {
            "rtos": property(lambda self: rtos),
            "bootloader": property(lambda self: bl),
        })
        fw.__class__ = fw_cls
        m = fw.machine(label_hardware=False, models=False, bootloader=True)
        self.assertEqual(m.vector_base, 0x40000000)
        m.run_all(m.entry, max_instructions=5_000, slice_size=100, waiting_rounds=3)
        self.assertEqual(m.vector_base, 0x41000000)

    def test_firmware_machine_cores_validation_and_rig_without_reset_and_park_vector_base(self):
        from m11lab.firmware import Profile
        # cores < 1 raises ValueError
        profile = Profile(name="synthetic", sha256="0" * 64,
                          ram=((0x40000000, 0x10000, "bl"), (0x41000000, 0x10000, "rtos")),
                          controller_base=0x3FFE0300,
                          controller_ram=(0x3FFE0000, 0x10000),
                          controller_core_reset=0,
                          bootloader_linux_jump=0x40000248)
        bl = bytearray(0x300)
        struct.pack_into("<I", bl, 0, 0xEAFFFFFE)
        struct.pack_into("<I", bl, 0x248, 0xEAFFFFFE)
        rtos = struct.pack("<I", 0xEAFFFFFE)
        cm0 = struct.pack("<2I", 0x3FFE8000, 0x3FFE0301) + struct.pack("<H", 0xE7FE)
        fw_cls = type("SyntheticFW", (Firmware,), {
            "rtos": property(lambda self: rtos),
            "bootloader": property(lambda self: bytes(bl)),
        })
        fw = object.__new__(fw_cls)
        fw.sha256 = profile.sha256
        fw.profile = profile
        fw.image = type("Img", (), {
            "find": staticmethod(lambda **kw: type("E", (), {"index": 0})()),
            "read": staticmethod(lambda idx: cm0),
        })()
        fw.device_tree = lambda: devicetree.Node("")
        with self.assertRaises(ValueError):
            fw.machine(cores=0, label_hardware=False, models=False)
        with self.assertRaises(ValueError):
            fw.machine(cores=-1, label_hardware=False, models=False)

        # park_linux_core on core 3 must NOT prematurely switch vector_base before RTOS entry
        m = fw.machine(cores=4, label_hardware=False, models=False, bootloader=True)
        m.current = m.cores[3]
        for h in m._hooks[profile.bootloader_linux_jump]:
            h(m)
        self.assertTrue(m.cores[3].halted)
        self.assertEqual(m.vector_base, 0x40000000)

        # Firmware.rig() succeeds when controller_core_reset == 0 (no ResetRelease attached)
        rig = fw.rig(cores=3, bootloader=False)
        self.assertNotIn("core-reset", [d.name for d in rig["controller"].bus.devices])


if __name__ == "__main__":
    unittest.main()
