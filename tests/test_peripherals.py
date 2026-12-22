# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit tests for the SC2000A peripheral models and virtual eMMC storage.

All tests are synthetic and need no Leica firmware file.
"""
from __future__ import annotations

import struct
import unittest
import zlib

from m11lab import soc, storage
from m11lab.machine import Machine


class I2cAndTca9555Tests(unittest.TestCase):
    def test_tca9555_config_and_key_read_over_sni_i2c(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        i2c = m.add_device(soc.SniI2c(gic))
        tca = soc.Tca9555(initial_inputs=0xFFFF)
        i2c.attach(2, 0x26, tca)

        ch2 = 2 * 0x400
        # 1. Master write: config ports (cmd=0x06, cfg0=0x3F, cfg1=0x1F)
        i2c.write(ch2 + 0x0C, 4, 0x01)               # START
        self.assertEqual(i2c.read(ch2 + 0x04, 4), soc.SniI2c.ST_START)
        self.assertEqual(i2c.read(ch2 + 0x0C, 4) & 1, 0)
        i2c.write(ch2 + 0x0C, 4, 0x04)               # INTEN -> IRQ 135 raised
        self.assertIn(135, gic.level)

        i2c.write(ch2 + 0x00, 4, (0x26 << 1) | 0)    # SLA+W
        i2c.write(ch2 + 0x0C, 4, 0x84)               # CLRST + INTEN
        self.assertEqual(i2c.read(ch2 + 0x04, 4), soc.SniI2c.ST_TX_ADDR_ACK)

        for b in (0x06, 0x3F, 0x1F):
            i2c.write(ch2 + 0x00, 4, b)
            i2c.write(ch2 + 0x0C, 4, 0x84)
            self.assertEqual(i2c.read(ch2 + 0x04, 4), soc.SniI2c.ST_TX_DATA_ACK)

        # STOP
        i2c.write(ch2 + 0x0C, 4, 0x02)               # STOP
        i2c.write(ch2 + 0x0C, 4, 0x80)               # CLRST (INTEN=0)
        self.assertEqual(i2c.read(ch2 + 0x08, 4) & 1, 0)
        self.assertNotIn(135, gic.level)
        self.assertEqual((tca.regs[6], tca.regs[7]), (0x3F, 0x1F))

        # 2. Press pin 3 (active low) and read Input Port 0 & 1 via repeated START
        tca.set_pin(3, False)
        i2c.write(ch2 + 0x0C, 4, 0x01)               # START
        i2c.write(ch2 + 0x00, 4, (0x26 << 1) | 0)
        i2c.write(ch2 + 0x0C, 4, 0x84)
        i2c.write(ch2 + 0x00, 4, 0x00)               # Input Port 0 command
        i2c.write(ch2 + 0x0C, 4, 0x84)
        # Repeated START
        i2c.write(ch2 + 0x0C, 4, 0x01)
        i2c.write(ch2 + 0x0C, 4, 0x84)
        self.assertEqual(i2c.read(ch2 + 0x04, 4), soc.SniI2c.ST_RESTART)
        i2c.write(ch2 + 0x00, 4, (0x26 << 1) | 1)    # SLA+R
        i2c.write(ch2 + 0x0C, 4, 0x84)
        self.assertEqual(i2c.read(ch2 + 0x04, 4), soc.SniI2c.ST_RX_ACK)
        # Read byte 0 (ACK) and byte 1 (NACK)
        i2c.write(ch2 + 0x0C, 4, 0x84)
        port0 = i2c.read(ch2 + 0x00, 4)
        i2c.write(ch2 + 0x0C, 4, 0x94)               # CLRST + ACK(NACK) + INTEN
        self.assertEqual(i2c.read(ch2 + 0x04, 4), soc.SniI2c.ST_RX_NACK)
        port1 = i2c.read(ch2 + 0x00, 4)
        self.assertEqual(port0, 0xF7)                # pin 3 pulled low
        self.assertEqual(port1, 0xFF)

    def test_sni_i2c_start_clrst_from_idle_and_tca9555_pin_validation(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        i2c = m.add_device(soc.SniI2c(gic))
        tca = soc.Tca9555(initial_inputs=0xFFFF)
        i2c.attach(1, 0x26, tca)

        with self.assertRaises(ValueError):
            tca.get_output_pin(-1)
        with self.assertRaises(ValueError):
            tca.get_output_pin(16)
        self.assertTrue(tca.get_output_pin(0))

        ch1 = 1 * 0x400
        # Write STOP while idle, then START | CLRST from idle in one clean step
        i2c.write(ch1 + 0x0C, 4, 0x02)
        self.assertEqual(i2c.read(ch1 + 0x04, 4), 0)
        i2c.write(ch1 + 0x00, 4, (0x26 << 1) | 0)
        i2c.write(ch1 + 0x0C, 4, 0x85)               # START | INTEN | CLRST
        self.assertEqual(i2c.read(ch1 + 0x04, 4), soc.SniI2c.ST_TX_ADDR_ACK)
        self.assertIn(134, gic.level)
        # STOP | CLRST clears phase back to idle and clears pending_start/pending_stop
        i2c.write(ch1 + 0x0C, 4, 0x82)
        self.assertEqual(i2c.read(ch1 + 0x08, 4) & 1, 0)
        self.assertFalse(i2c._ch[1]["pending_start"])
        self.assertFalse(i2c._ch[1]["pending_stop"])

    def test_tca9555_extended_registers_do_not_alias_standard_ports(self):
        tca = soc.Tca9555(initial_inputs=0xFFFF)
        # PCAL9555A extended interrupt mask registers 0x4A/0x4B must not alias 0x4A & 7 == 2 (Output Port 0/1)
        tca.start(False)
        tca.write_byte(0x4A)
        tca.write_byte(0x12)
        tca.write_byte(0x34)
        tca.stop()
        self.assertEqual((tca.regs[2], tca.regs[3]), (0xFF, 0xFF))
        self.assertTrue(tca.get_output_pin(0))
        self.assertTrue(tca.get_output_pin(9))
        self.assertEqual(tca.ext_regs, {0x4A: 0x12, 0x4B: 0x34})

        # Read back 0x4A/0x4B via repeated START with paired-byte toggle, and untouched ext reg reads 0
        tca.start(False)
        tca.write_byte(0x4A)
        tca.start(True)
        self.assertEqual(tca.read_byte(), 0x12)
        self.assertEqual(tca.read_byte(), 0x34)
        self.assertEqual(tca.read_byte(), 0x12)
        tca.stop()

        tca.start(False)
        tca.write_byte(0x48)
        tca.start(True)
        self.assertEqual(tca.read_byte(), 0)
        tca.stop()


class XchAndDispTests(unittest.TestCase):
    def test_xch_2d_fill_and_copy_and_irq(self):
        m = Machine(cores=1)
        m.map_ram(0x40000000, 0x10000)
        gic = m.add_device(soc.Gic(m))
        xch = m.add_device(soc.Xch(m, gic))

        self.assertEqual(xch.read(0x0C, 4), 2)       # ch0 idle
        self.assertEqual(xch.read(0x50, 4), 2)       # ch1 idle

        # Fill a 4x3 rectangle at 0x40001000 (stride 8) with 0x5A on ch 0
        xch.write(0x04, 4, 0x01)                     # INTE ch0
        xch.write(0x0C + 0x0C, 4, soc.Xch.MODE_FILL) # mode = 7
        xch.write(0x0C + 0x10, 4, 0x5A)              # fill value
        xch.write(0x0C + 0x24, 4, 8)                 # dst stride
        xch.write(0x0C + 0x28, 4, 3)                 # height
        xch.write(0x0C + 0x2C, 4, 4)                 # width
        xch.write(0x0C + 0x34, 4, 0x40001000)        # dst addr
        xch.write(0x0C, 4, 1)                        # trigger

        self.assertIn(250, gic.level)
        self.assertEqual(xch.read(0x08, 4), 1)
        self.assertEqual(m.read(0x40001000, 24), (b"\x5A" * 4 + b"\x00" * 4) * 3)
        xch.write(0x08, 4, 1)                        # W1C clears IRQ
        self.assertNotIn(250, gic.level)

        # Copy 4x3 rectangle to 0x40002000 (stride 4) on ch 1
        xch.write(0x04, 4, 0x10)                     # INTE ch1
        xch.write(0x50 + 0x0C, 4, 0)                 # mode = copy
        xch.write(0x50 + 0x20, 4, 8)                 # src stride
        xch.write(0x50 + 0x24, 4, 4)                 # dst stride
        xch.write(0x50 + 0x28, 4, 3)                 # height
        xch.write(0x50 + 0x2C, 4, 4)                 # width
        xch.write(0x50 + 0x30, 4, 0x40001000)        # src addr
        xch.write(0x50 + 0x34, 4, 0x40002000)        # dst addr
        xch.write(0x50, 4, 1)                        # trigger

        self.assertIn(250, gic.level)
        self.assertEqual(m.read(0x40002000, 12), b"\x5A" * 12)

    def test_xch_overlapping_copy_and_partial_unmapped_or_huge_fill(self):
        m = Machine(cores=1)
        m.map_ram(0x40000000, 0x1000)
        gic = m.add_device(soc.Gic(m))
        xch = m.add_device(soc.Xch(m, gic))

        # Ascending overlapping 2D copy (dst = src + 1 row) must not corrupt subsequent source rows
        m.write(0x40000100, b"AAAABBBBCCCC")
        xch.write(0x0C + 0x0C, 4, 0)                 # copy
        xch.write(0x0C + 0x20, 4, 4)                 # src stride
        xch.write(0x0C + 0x24, 4, 4)                 # dst stride
        xch.write(0x0C + 0x28, 4, 3)                 # height
        xch.write(0x0C + 0x2C, 4, 4)                 # width
        xch.write(0x0C + 0x30, 4, 0x40000100)        # src
        xch.write(0x0C + 0x34, 4, 0x40000104)        # dst (overlaps +1 row)
        xch.write(0x0C, 4, 1)
        self.assertEqual(m.read(0x40000104, 12), b"AAAABBBBCCCC")

        # Same-row horizontal overlapping copy
        m.write(0x40000200, b"123456\x00\x00")
        xch.write(0x0C + 0x20, 4, 6)
        xch.write(0x0C + 0x24, 4, 6)
        xch.write(0x0C + 0x28, 4, 1)
        xch.write(0x0C + 0x2C, 4, 6)
        xch.write(0x0C + 0x30, 4, 0x40000200)
        xch.write(0x0C + 0x34, 4, 0x40000202)
        xch.write(0x0C, 4, 1)
        self.assertEqual(m.read(0x40000202, 6), b"123456")

        # Partial-unmapped MODE_FILL with dst_stride == width fills mapped rows consistently
        xch.write(0x50 + 0x0C, 4, soc.Xch.MODE_FILL)
        xch.write(0x50 + 0x10, 4, 0x77)
        xch.write(0x50 + 0x24, 4, 0x800)
        xch.write(0x50 + 0x28, 4, 3)                 # rows 0,1 mapped (0x40000000..0x40001000), row 2 unmapped
        xch.write(0x50 + 0x2C, 4, 0x800)
        xch.write(0x50 + 0x34, 4, 0x40000000)
        xch.write(0x50, 4, 1)
        self.assertEqual(m.read(0x40000000, 0x1000), b"\x77" * 0x1000)

        # Huge width * height MODE_FILL (~536 MB) must not allocate one giant buffer
        xch.write(0x50 + 0x24, 4, 0x7FFF)
        xch.write(0x50 + 0x28, 4, 0x3FFF)
        xch.write(0x50 + 0x2C, 4, 0x7FFF)
        xch.write(0x50 + 0x34, 4, 0x50000000)        # unmapped
        xch.write(0x50, 4, 1)
        self.assertEqual(xch.read(0x08, 4) & 0x10, 0x10)

    def test_disp_capture_and_png_encoding(self):
        m = Machine(cores=1)
        m.map_ram(0x40000000, 0x10000)
        disp = m.add_device(soc.Disp(m))
        # 2x2 RGB565: pure red (0xF800), green (0x07E0), blue (0x001F), white (0xFFFF)
        m.write(0x40003000, struct.pack("<4H", 0xF800, 0x07E0, 0x001F, 0xFFFF))
        rgba = disp.capture_rgba(0x40003000, 2, 2, fmt="rgb565")
        self.assertEqual(rgba[:4], bytes((255, 0, 0, 255)))
        self.assertEqual(rgba[4:8], bytes((0, 255, 0, 255)))
        self.assertEqual(rgba[8:12], bytes((0, 0, 255, 255)))
        self.assertEqual(rgba[12:16], bytes((255, 255, 255, 255)))
        png = soc.encode_png(2, 2, rgba)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(png[12:16], b"IHDR")
        self.assertEqual(struct.unpack(">II", png[16:24]), (2, 2))
        self.assertIn(b"IEND", png)


class UsioUartRxTests(unittest.TestCase):
    def test_feed_triggers_rx_irq_when_rie_enabled(self):
        uart = soc.UsioUarts(base=0x1DE00000, channels=1, name="pmc-uart")
        irq_state = []
        uart.connect_rx(0, lambda high: irq_state.append(high))
        uart.feed("hi\n")
        # RIE not enabled yet -> IRQ stays low, but SSR RDRF bit 2 is set
        self.assertFalse(irq_state[-1])
        self.assertEqual(uart.read(3, 1), 0x07)
        # Enable RIE (SCR bit 4) -> IRQ goes high
        uart.write(1, 1, 0x13)
        self.assertTrue(irq_state[-1])
        got = bytes(uart.read(4, 1) for _ in range(3))
        self.assertEqual(got, b"hi\n")
        # Buffer drained -> IRQ drops low and RDRF clears
        self.assertFalse(irq_state[-1])
        self.assertEqual(uart.read(3, 1), 0x03)


class VirtualEmmcStorageTests(unittest.TestCase):
    def test_fat16_and_fat32_and_virtual_emmc(self):
        vol = storage.Fat16Volume(total_sectors=0x40000, label="TESTVOL")
        payload = b"Leica M11 test asset!" * 100
        vol.add_file("img/data/R2Y_CC0_CM.bin", payload)
        vol.add_file("lens/LensMaster.llf", b"LENS" * 64)
        sectors = vol.build_sectors()
        self.assertEqual(sectors[0][510:512], b"\x55\xAA")
        self.assertEqual(sectors[0][54:62], b"FAT16   ")

        fat32 = storage.Fat32Volume(total_sectors=0x620000, label="LEICA M11")
        f32_sec = fat32.build_sectors()
        self.assertEqual(f32_sec[0][82:90], b"FAT32   ")
        self.assertEqual(struct.unpack_from("<I", f32_sec[1], 0)[0], 0x41615252)

        emmc = storage.VirtualEmmc()
        emmc.mount_volume(emmc.GPP3, 0x20, vol)
        # Leica headers present
        self.assertEqual(struct.unpack_from("<III", emmc.read_sectors(0xD0000, 1, emmc.UDA), 0),
                         (0x55444131, 0x55444132, 2))
        self.assertEqual(struct.unpack_from("<I", emmc.read_sectors(0, 1, emmc.GPP3), 0)[0],
                         0x47505033)
        # Round-trip sector write/read
        emmc.write_sectors(0x100, b"\xAB" * 512, emmc.UDA)
        self.assertEqual(emmc.read_sectors(0x100, 1, emmc.UDA), b"\xAB" * 512)

    def test_virtual_sd_card(self):
        sd = storage.VirtualSdCard(size_mb=4096, label="LEICA SD")
        mbr = sd.read_sectors(0, 1)
        self.assertEqual(mbr[510:512], b"\x55\xAA")
        self.assertEqual(mbr[0x1BE + 4], 0x0C)  # FAT32 LBA
        part_start, part_len = struct.unpack_from("<II", mbr, 0x1BE + 8)
        self.assertEqual(part_start, sd.part_start)
        self.assertEqual(part_len, sd.part_sectors)
        bpb = sd.read_sectors(part_start, 1)
        self.assertEqual(bpb[82:90], b"FAT32   ")
        sd.write_sectors(0x50, b"\x5A" * 512)
        self.assertEqual(sd.read_sectors(0x50, 1), b"\x5A" * 512)

    def test_mpidr_nop_patch(self):
        m = Machine(cores=2)
        m.map_ram(0x1000, 0x1000)
        m.write_u32(0x1000, 0xE3A03099)  # mov r3, #0x99
        m.write_u32(0x1004, 0xEE103FB0)  # mrc p15, 0, r3, c0, c0, 5
        m.write_u32(0x1008, 0xE1A04003)  # mov r4, r3
        m.write_u32(0x100C, 0xE1A00000)  # nop
        m.answer_core_id_reads([0x1004])
        self.assertNotEqual(m.read_u32(0x1004), 0xEE103FB0)
        self.assertEqual(m.read_u32(0x1004), 0xE7F0A1F0)
        m.current = m.cores[1]
        m.run(0x1000, until=0x100C)
        self.assertEqual(m.cores[1].reg("r4") & 3, 1)

    def test_xdmac_ram_copy(self):
        m = Machine(cores=1)
        m.map_ram(0x40000000, 0x10000)
        gic = m.add_device(soc.Gic(m))
        xdmac = m.add_device(soc.Xdmac(m, base=0x1C250000, gic=gic, irqs=(49, 50, 51, 52)))
        payload = bytes(range(256)) * 4
        m.write(0x40001000, payload)
        # Channel 1: base 0x10 + 1*0x30 = 0x40
        xdmac.write(0x40, 4, len(payload) - 1)   # XDTBC
        xdmac.write(0x44, 4, 0x40001000)         # XDSSA
        xdmac.write(0x48, 4, 0x40004000)         # XDDSA
        xdmac.write(0x58, 4, 0x10000001)         # XDDES (CE=1, TI=1)
        self.assertEqual(m.read(0x40004000, len(payload)), payload)
        self.assertEqual(xdmac.transfers, [(1, 0x40001000, 0x40004000, len(payload))])
        self.assertEqual(xdmac.read(0x60, 4) & 0xF, 4)
        self.assertTrue(50 in gic.level)
        xdmac.write(0x60, 4, 0)                  # ISR clears stop status -> lowers IRQ
        self.assertFalse(50 in gic.level)

    def test_imx455_spi_register_loopback(self):
        spi = soc.SniSpi()
        sensor = soc.Imx455Sensor()
        spi.handler = sensor
        # Prior TX-only writes (without RX reads) must not clog RX FIFO across EN=0 resets
        for i in range(80):
            spi.write(0x00, 4, (i << 24) | ((i & 0xFF) << 16) | 0x81)
        spi.write(0x3C, 4, 0)  # disable/flush channel 0
        # Write 0x5A to register 0x013A: [0x81, 0x01, 0x3A, 0x5A]
        spi.write(0x00, 4, 0x5A3A0181)
        spi.write(0x3C, 4, 0)  # flush before read transaction
        # Read register 0x013A: [0x82, 0x01, 0x3A, 0x00] -> reply 0x5A << 24
        spi.write(0x00, 4, 0x003A0182)
        rx = spi.read(0x04, 4)
        self.assertEqual((rx >> 24) & 0xFF, 0x5A)
        self.assertEqual(sensor.regs[0x013A], 0x5A)

    def test_jpeg_codec_start_and_irq_clear(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        jpeg = m.add_device(soc.JpegCodec(gic))
        jpeg.write(0x484, 4, 0x00C4D000)  # JPINTA enable bit 12
        jpeg.write(0x004, 4, 1)           # JPCMD start
        self.assertEqual(jpeg.starts, 1)
        self.assertEqual(jpeg.read(0x480, 4) & 0x1000, 0x1000)
        self.assertIn(jpeg.IRQ, gic.level)
        jpeg.write(0x480, 4, 0x1000)      # W1C clears IRQ
        self.assertNotIn(jpeg.IRQ, gic.level)

    def test_disp_mipi_dsi_status_reads(self):
        m = Machine(cores=1)
        disp = m.add_device(soc.Disp(m))
        self.assertEqual(disp.read(0x1000, 4), 1)
        self.assertEqual(disp.read(0x5000, 4), 1)
        self.assertEqual(disp.read(0x6100, 4), 2)
        disp.write(0x6100, 4, 1)
        self.assertEqual(disp.read(0x6100, 4), 3)
        disp.write(0x6100, 4, 0)
        self.assertEqual(disp.read(0x6100, 4), 2)
        self.assertEqual(disp.read(0xC074, 4), 0x15)
        self.assertEqual(disp.read(0xC0B0, 4), 0x0A95)

    def test_touchcomm_identify_protocol(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        tc = soc.TouchComm(gic)
        # Power-on unsolicited REPORT_IDENTIFY (0x10) header + continued read (26B payload)
        self.assertIn(tc.IRQ, gic.level)
        tc.start(True)
        hdr = bytes(tc.read_byte() for _ in range(4))
        self.assertEqual(hdr[:2], b"\xA5\x10")
        plen = struct.unpack_from("<H", hdr, 2)[0]
        self.assertEqual(plen, 26)
        self.assertIn(tc.IRQ, gic.level)
        tc.start(True)
        body = bytes(tc.read_byte() for _ in range(plen + 3))
        self.assertNotIn(tc.IRQ, gic.level)
        self.assertEqual(body[:2], b"\xA5\x03")
        self.assertEqual(body[-1], 0x5A)
        self.assertTrue(body[4:10] == b"TD4320")
        # Sending CMD_IDENTIFY (0x02) queues STATUS_OK (0x01) + 26B IDENTIFY payload
        tc.start(False)
        for b in (0x02, 0x00, 0x00):
            tc.write_byte(b)
        tc.stop()
        tc.start(True)
        hdr2 = bytes(tc.read_byte() for _ in range(4))
        self.assertEqual(hdr2[:2], b"\xA5\x01")
        self.assertEqual(struct.unpack_from("<H", hdr2, 2)[0], 26)
        tc.start(True)
        _ = bytes(tc.read_byte() for _ in range(26 + 3))

        # CMD_GET_APP_INFO (0x20) returns AppInfoPacketVersion=1 and full 48-byte payload
        tc.start(False)
        for b in (0x20, 0x00, 0x00):
            tc.write_byte(b)
        tc.stop()
        tc.start(True)
        app_hdr = bytes(tc.read_byte() for _ in range(4))
        self.assertEqual(app_hdr[:2], b"\xA5\x01")
        app_len = struct.unpack_from("<H", app_hdr, 2)[0]
        self.assertEqual(app_len, 48)
        tc.start(True)
        app_body = bytes(tc.read_byte() for _ in range(app_len + 3))
        self.assertEqual(app_body[:2], b"\xA5\x03")
        self.assertEqual(app_body[-1], 0x5A)
        app_payload = app_body[2:-1]
        ver, _st = struct.unpack_from("<HH", app_payload, 0)
        max_x, max_y, max_objs, _btns, rows, cols = struct.unpack_from("<6H", app_payload, 0x20)
        self.assertEqual(ver, 1)
        self.assertEqual((max_x, max_y, max_objs), (1280, 960, 10))
        self.assertGreater(rows, 0)
        self.assertGreater(cols, 0)

    def test_clkstop_write_enable_pairs(self):
        clk = soc.ClkStop()
        # Write-enable bit 13 + stop bit 12 = 1 -> stops clock (reads 0x1000)
        clk.write(0x08, 4, 0x3000)
        self.assertEqual(clk.read(0x08, 4), 0x1000)
        # Write-enable bit 13 + stop bit 12 = 0 -> starts clock (reads 0x0000)
        clk.write(0x08, 4, 0x2000)
        self.assertEqual(clk.read(0x08, 4), 0x0000)
        # Writing without write-enable bit leaves state unchanged
        clk.write(0x08, 4, 0x1000)
        self.assertEqual(clk.read(0x08, 4), 0x0000)
        # 8-bit and 16-bit byte-lane accesses preserve write-enable pairing
        clk.write(0x09, 1, 0x30)                     # byte 1: bit 13 WE + bit 12 = 1
        self.assertEqual(clk.read(0x09, 1), 0x10)
        self.assertEqual(clk.read(0x08, 4), 0x1000)
        clk.write(0x08, 2, 0x2003)                   # halfword: clear bit 12, set bit 0
        self.assertEqual(clk.read(0x08, 2), 0x0001)
        self.assertEqual(clk.read(0x08, 4), 0x0001)

    def test_mwem_switch_partition_jedec_mapping(self):
        from m11lab.storage import VirtualEmmc, attach_mwem

        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x01000000, "code")
        m.map_ram(0x43000000, 0x01000000, "data")
        emmc = VirtualEmmc()
        hooks = {
            "state": 0x4344B500,
            "info": 0x4344BB80,
            "cur_part": 0x4344BB6C,
            "drv_init": 0x41400100,
            "init_global": 0x41400200,
            "get_ext_csd_hw": 0x41400748,
            "switch_hw": 0x41400DE0,
            "set_ext_csd": 0x41400F80,
            "read_inner": 0x414053B8,
            "write_inner": 0x4140582C,
        }
        attach_mwem(m, emmc, hooks)
        expected_jedec = {0: 0, 1: 1, 2: 2, 3: 4, 4: 5, 5: 6, 6: 7}
        for mwem_part, jedec_val in expected_jedec.items():
            rc, res = m.call(hooks["switch_hw"], hooks["state"], mwem_part)
            self.assertEqual(res.reason, "returned")
            self.assertEqual(rc, 0)
            self.assertEqual(emmc.current_partition, mwem_part)
            self.assertEqual(emmc.ext_csd[179] & 7, jedec_val)
        # Partition 7 (RPMB) is rejected by MWEM_SwitchPartition_hw (0x41400f00)
        rc_bad, _ = m.call(hooks["switch_hw"], hooks["state"], 7)
        self.assertEqual(rc_bad, 1)


class GicAndTimerAuditTests(unittest.TestCase):
    def test_gic_hppir_targets_pending_ctlr_and_distinct_sgi_sources(self):
        m = Machine(cores=3)
        gic = m.add_device(soc.Gic(m))

        # GICD_ITARGETSR ignores writes for banked IRQs (< 32)
        m.current = m.cores[1]
        gic.write(0x1800 + 4, 4, 0xFFFFFFFF)
        self.assertEqual(gic.read(0x1800 + 4, 4), 0x02020202)
        gic.write(0x1800 + 100, 1, 1 << 2)           # SPI 100 -> CPU 2
        self.assertEqual(gic.read(0x1800 + 100, 1), 1 << 2)

        # GICD_ISPENDR filters self.level by _target_cpus, and set_level(False) does not wipe pulse()
        gic.set_level(100, True)
        m.current = m.cores[0]
        self.assertEqual(gic.read(0x1200 + (100 // 32) * 4, 4) >> (100 % 32) & 1, 0)
        m.current = m.cores[2]
        self.assertEqual(gic.read(0x1200 + (100 // 32) * 4, 4) >> (100 % 32) & 1, 1)
        gic.pulse(100)
        gic.set_level(100, False)
        self.assertEqual(gic.read(0x1200 + (100 // 32) * 4, 4) >> (100 % 32) & 1, 1)
        gic.write(0x1280 + (100 // 32) * 4, 4, 1 << (100 % 32))

        # Distinct SGI sources preserved + GICC_HPPIR encodes source + mode==3 ignored
        m.current = m.cores[1]
        gic.write(0x1100, 4, 1 << 5)                 # enable SGI 5 on CPU 1
        m.current = m.cores[0]
        gic.write(0x1F00, 4, (0b11 << 24) | 5)       # reserved mode 3 -> ignored
        self.assertFalse(gic.has_pending(1))
        gic.write(0x1F00, 4, (1 << 17) | 5)          # CPU 0 -> CPU 1 SGI 5
        m.current = m.cores[2]
        gic.write(0x1F00, 4, (1 << 17) | 5)          # CPU 2 -> CPU 1 SGI 5

        m.current = m.cores[1]
        self.assertEqual(gic.read(0x2018, 4), 5 | (0 << 10))  # GICC_HPPIR includes SGI source
        # GICD_CTLR / GICC_CTLR gating
        gic.write(0x1000, 4, 0)
        self.assertFalse(gic.has_pending(1))
        self.assertEqual(gic.read(0x200C, 4), 1023)
        gic.write(0x1000, 4, 1)
        gic.write(0x2000, 4, 0)
        self.assertFalse(gic.has_pending(1))
        gic.write(0x2000, 4, 1)

        iar0 = gic.read(0x200C, 4)
        self.assertEqual(iar0, 5 | (0 << 10))
        gic.write(0x2010, 4, iar0)
        self.assertEqual(gic.read(0x2018, 4), 5 | (2 << 10))
        iar2 = gic.read(0x200C, 4)
        self.assertEqual(iar2, 5 | (2 << 10))
        gic.write(0x2010, 4, iar2)
        self.assertEqual(gic.read(0x200C, 4), 1023)

    def test_reload_timers_oneshot_sync_subword_and_multi_wrap(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        timers = m.add_device(soc.ReloadTimers(m, gic, instructions_per_count=1.0))

        # Channel 0: one-shot (RELD=0), prescaler byte write at +0x01, +0x0C TMRLR1
        timers.write(0x08, 4, 9)                     # reload0 = 9 (period = 10)
        timers.write(0x0C, 4, 0x1234)                # TMRLR1 = 0x1234
        self.assertEqual(timers.read(0x0C, 4), 0x1234)
        timers.write(0x00, 4, timers.CNTE | timers.INTE | timers.TRG)
        timers.write(0x01, 1, 0x0C)                  # prescaler bits in byte +1
        self.assertEqual(timers.read(0x01, 1), 0x0C)
        self.assertEqual(timers.read(0x00, 1), timers.CNTE | timers.INTE)

        # Intra-slice live TMR read
        m.time = 4
        self.assertEqual(timers.read(0x04, 4), 5)

        # One-shot underflow sets UF, keeps CNTE set, halts at 0, raises IRQ, next_event=None
        m.time = 20
        timers.tick(m)
        self.assertEqual(timers.underflows[0], 1)
        self.assertEqual(timers.read(0x00, 4) & 6, 6)  # (TMCSR & 6) == 6 for RTOS ISR!
        self.assertEqual(timers.read(0x04, 4), 0)
        self.assertIn(timers.first_irq, gic.level)
        self.assertIsNone(timers.next_event())
        m.time = 50
        timers.tick(m)
        self.assertEqual(timers.underflows[0], 1)    # halted at 0, did not re-underflow

        # Clearing UF via W0C lowers IRQ
        timers.write(0x00, 4, timers.CNTE | timers.INTE)
        self.assertNotIn(timers.first_irq, gic.level)
        timers.write(0x00, 4, 0)

        # Mid-slice enable on ch1 does not subtract pre-enable elapsed time (t=50)
        m.time = 100
        timers.write(0x18, 4, 9)                     # reload = 9 (period = 10)
        timers.write(0x10, 4, timers.CNTE | timers.RELD | timers.TRG)
        self.assertEqual(timers.read(0x14, 4), 9)
        m.time = 135                                 # 35 counts elapsed -> 3 wraps (9 -> -26 -> 3 wraps, cnt=4)
        timers.tick(m)
        self.assertEqual(timers.underflows[1], 3)
        self.assertEqual(timers.read(0x14, 4), 4)

    def test_gic_shared_spi_active_and_default_targets(self):
        m = Machine(cores=3)
        gic = m.add_device(soc.Gic(m))

        # L6: Untouched SPIs read back 1 (CPU 0) matching _target_cpus default, while banked < 32 return 1 << cpu
        m.current = m.cores[1]
        self.assertEqual(gic.read(0x1800 + 32, 1), 1)
        self.assertEqual(gic.read(0x1800 + 32, 4), 0x01010101)
        self.assertEqual(gic.read(0x1800 + 4, 4), 0x02020202)

        # M4: Level-triggered or pulsed SPI active on one CPU is globally active and blocked on all other CPUs
        gic.write(0x1800 + 100, 1, 0b11)             # SPI 100 targets CPU 0 and CPU 1
        gic.write(0x1100 + (100 // 32) * 4, 4, 1 << (100 % 32))
        gic.set_level(100, True)
        self.assertTrue(gic.has_pending(0))
        self.assertTrue(gic.has_pending(1))

        m.current = m.cores[0]
        self.assertEqual(gic.read(0x200C, 4), 100)   # CPU 0 takes SPI 100
        m.current = m.cores[1]
        self.assertFalse(gic.has_pending(1))         # blocked globally while active on CPU 0
        self.assertEqual(gic.read(0x200C, 4), 1023)
        # GICD_ISACTIVER reports globally active SPI on any CPU
        self.assertEqual(gic.read(0x1300 + (100 // 32) * 4, 4) >> (100 % 32) & 1, 1)

        # CPU 0's active SPI 100 does not block another lower-priority SPI 101 on CPU 1
        gic.write(0x1400 + 100, 1, 0x00)
        gic.write(0x1400 + 101, 1, 0x80)
        gic.write(0x1800 + 101, 1, 1 << 1)
        gic.write(0x1100 + (101 // 32) * 4, 4, 1 << (101 % 32))
        gic.pulse(101)
        self.assertTrue(gic.has_pending(1))
        self.assertEqual(gic.read(0x200C, 4), 101)
        gic.write(0x2010, 4, 101)

        # Pulsing SPI 100 while still active on CPU 0 stays blocked on CPU 1 until CPU 0 EOIs
        gic.set_level(100, False)
        gic.pulse(100)
        self.assertFalse(gic.has_pending(1))
        m.current = m.cores[0]
        gic.write(0x2010, 4, 100)
        self.assertTrue(gic.has_pending(1))
        m.current = m.cores[1]
        self.assertEqual(gic.read(0x200C, 4), 100)

    def test_reload_timers_exact_boundary_fp_cap_and_zero_count_next_event(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        timers = m.add_device(soc.ReloadTimers(m, gic, instructions_per_count=1.0))

        # M2: exact-boundary multi-wrap (count=9, period=10, elapsed=19 -> overflow=10.0, rem==0 -> 1 wrap, count=0)
        timers.write(0x08, 4, 9)
        timers.write(0x00, 4, timers.CNTE | timers.RELD | timers.TRG)
        m.time = 19
        timers.tick(m)
        self.assertEqual(timers.underflows[0], 1)
        self.assertEqual(timers.count[0], 0.0)
        self.assertEqual(timers.read(0x04, 4), 0)
        m.time = 20
        timers.tick(m)
        self.assertEqual(timers.underflows[0], 2)
        self.assertEqual(timers.read(0x04, 4), 9)

        # M2: FP rounding overflow cap (period - rem == float(period)) keeps count < period
        m_fp = Machine(cores=1)
        gic_fp = m_fp.add_device(soc.Gic(m_fp))
        t_fp = m_fp.add_device(soc.ReloadTimers(m_fp, gic_fp, instructions_per_count=1e17))
        t_fp.write(0x08, 4, 9)
        t_fp.write(0x00, 4, t_fp.CNTE | t_fp.RELD | t_fp.TRG)
        t_fp.write(0x04, 4, 0)
        m_fp.time = 1
        t_fp.tick(m_fp)
        self.assertLess(t_fp.count[0], 10.0)
        self.assertLessEqual(t_fp.read(0x04, 4), 9)

        # M3: count == 0.0 waits 1 full count (instructions_per_count) in next_event()
        m3 = Machine(cores=1)
        gic3 = m3.add_device(soc.Gic(m3))
        t3 = m3.add_device(soc.ReloadTimers(m3, gic3, instructions_per_count=100.0))
        t3.write(0x08, 4, 9)
        t3.write(0x00, 4, t3.CNTE | t3.RELD | t3.TRG)
        t3.write(0x04, 4, 0)
        self.assertEqual(t3.next_event(), 100.0)


class DispJpegXdmacAndProSenAuditTests(unittest.TestCase):
    def test_disp_ltrg_subword_odd_height_black_frame_and_validation(self):
        from m11lab.lut import CubeLut

        m = Machine(cores=1)
        m.map_ram(0x40000000, 0x10000)
        disp = m.add_device(soc.Disp(m))

        # Main-layer LTRG registers (+0x0100, +0x4100) POR=2, 1->3, 0->2, plus sub-word accesses
        self.assertEqual(disp.read(0x0100, 4), 2)
        self.assertEqual(disp.read(0x4100, 4), 2)
        disp.write(0x0100, 1, 1)
        self.assertEqual(disp.read(0x0100, 4), 3)
        disp.write(0x4100, 2, 1)
        self.assertEqual(disp.read(0x4100, 1), 3)
        disp.write(0x4100, 4, 0)
        self.assertEqual(disp.read(0x4100, 4), 2)
        self.assertEqual(disp.read(0xC0B1, 1), 0x0A)

        # capture_rgba validation
        with self.assertRaises(ValueError):
            disp.capture_rgba(0x40000000, -1, 2)
        with self.assertRaises(ValueError):
            disp.capture_rgba(0x40000000, 4, 2, stride=8, fmt="rgba")
        with self.assertRaises(ValueError):
            disp.capture_rgba(0x40000000, 4, 2, fmt="bogus")

        # capture_composite_rgba with odd src_h=3 and pure-black Y=0, UV=128 through lifting LUT
        src_w, src_h = 4, 3
        m.write(0x40001000, b"\x00" * (src_w * src_h))          # Y = 0
        m.write(0x40002000, b"\x80" * (src_w * 2))              # UV = 128 for 2 chroma rows
        disp.registers[0x4210] = 0x40001000
        disp.registers[0x4220] = 0x40002000
        disp.registers[0x4240] = src_w
        disp.registers[0x4250] = src_w
        disp.registers[0x4208] = ((src_h - 2) << 16) | (src_w - 2)
        lift_lut = CubeLut.from_text("LUT_1D_SIZE 2\n0.5 0.5 0.5\n1.0 1.0 1.0\n")
        out = disp.capture_composite_rgba(width=4, height=3, lut=lift_lut, contrast=0.0)
        self.assertEqual(len(out), 4 * 3 * 4)
        self.assertIn(out[0], (127, 128))                       # pure-black Y=0,UV=128 ran through LUT!

        # Stride validation in capture_composite_rgba
        disp.registers[0x4240] = 2                              # < src_w=4
        with self.assertRaises(ValueError):
            disp.capture_composite_rgba(4, 3)

    def test_jpeg_codec_jpinta_gating_quant_ram_and_exif_thumbnail(self):
        from tests.test_jpeg_and_camera import _minimal_8x8_grey_jpeg

        m = Machine(cores=1)
        m.map_ram(0x95400000, 0x10000)
        m.map_ram(0xE5C00000, 0x10000)
        gic = m.add_device(soc.Gic(m))
        jpeg = m.add_device(soc.JpegCodec(gic, machine=m, decode_enabled=True))
        self.assertEqual(jpeg.size, 0x2000)
        jpeg.write(0x1800, 4, 0xDEADBEEF)
        self.assertEqual(jpeg.read(0x1800, 4), 0xDEADBEEF)

        # Start with JPINTA masked (0) -> JPINTF bit 12 set, IRQ NOT raised until JPINTA enables it
        jpeg.write(0x484, 4, 0)
        jpeg.write(0x004, 4, 1)
        self.assertEqual(jpeg.read(0x480, 4) & 0x1000, 0x1000)
        self.assertNotIn(jpeg.IRQ, gic.level)
        jpeg.write(0x484, 4, 0x1000)
        self.assertIn(jpeg.IRQ, gic.level)
        jpeg.write(0x484, 4, 0)
        self.assertNotIn(jpeg.IRQ, gic.level)
        jpeg.write(0x480, 4, 0x1000)

        # EXIF JPEG containing an embedded thumbnail (FF D8 ... FF D9) before main image
        thumb = b"\xFF\xD8\xFF\xD9"
        app1 = b"\xFF\xE1" + struct.pack(">H", 2 + 6 + len(thumb)) + b"Exif\x00\x00" + thumb
        main_jpg = _minimal_8x8_grey_jpeg()
        exif_jpg = main_jpg[:2] + app1 + main_jpg[2:]
        m.write(0xE5C00000, exif_jpg)
        jpeg.write(0x430, 4, 0x95400000)
        jpeg.write(0x434, 4, 0x95404000)
        jpeg.write(0x440, 4, 0xE5C00000)
        jpeg.write(0x454, 4, len(exif_jpg))
        jpeg.write(0x484, 4, 0x1000)
        jpeg.write(0x004, 4, 1)
        self.assertEqual(jpeg.decoded_frames, 1)
        self.assertEqual(m.read(0x95400000, 64), bytes([128] * 64))

    def test_xdmac_unmapped_safety_xddss_ro_and_xdacs_gate(self):
        m = Machine(cores=1)
        m.map_ram(0x40000000, 0x1000)
        gic = m.add_device(soc.Gic(m))
        xdmac = m.add_device(soc.Xdmac(m, base=0x1C250000, gic=gic, irqs=(49, 50, 51, 52)))

        # Unmapped source/dest must not raise UcError; sets error status (1)
        xdmac.write(0x10, 4, 15)                     # XDTBC = 16 bytes
        xdmac.write(0x14, 4, 0xDEAD0000)             # unmapped src
        xdmac.write(0x18, 4, 0x40000100)
        xdmac.write(0x28, 4, 0x10000001)             # XDDES trigger
        self.assertEqual(xdmac.read(0x30, 4) & 0xF, 1)
        self.assertEqual(xdmac.transfers, [])
        self.assertIn(49, gic.level)

        # Writing non-zero to XDDSS (+0x30) does not overwrite RO/status bits; writing 0 clears SS & IRQ
        xdmac.registers[0x30] |= 0x100
        xdmac.write(0x30, 4, 0x4)
        self.assertEqual(xdmac.read(0x30, 4), 0x101)
        xdmac.write(0x30, 4, 0x0)
        self.assertEqual(xdmac.read(0x30, 4), 0x100)
        self.assertNotIn(49, gic.level)

        # XDACS (+0x00) = 0 disables DMA execution
        m.write(0x40000000, b"\xAA" * 16)
        xdmac.write(0x00, 4, 0)
        xdmac.write(0x14, 4, 0x40000000)
        xdmac.write(0x18, 4, 0x40000200)
        xdmac.write(0x28, 4, 0x10000001)
        self.assertEqual(xdmac.transfers, [])
        self.assertEqual(m.read(0x40000200, 16), b"\x00" * 16)

    def test_pro_sen_next_event_wfe_skip_and_integer_phase(self):
        # ARM loop: wfe; b .
        m = Machine(cores=1)
        m.map_ram(0x41000000, 0x1000)
        m.write(0x41000000, struct.pack("<2I", 0xE320F002, 0xEAFFFFFD))
        gic = m.add_device(soc.Gic(m))
        sen = m.add_device(soc.ProSen(m, gic, vd_period=1_000))
        sen.write(0xCC, 4, 1)                        # enable SGVD bit 0 -> _next_vd = 250
        self.assertEqual(sen._next_vd, 250)
        res = m.run_all(0x41000000, max_instructions=500, slice_size=100, until_time=1_500, waiting_rounds=0)
        self.assertEqual(res.reason, "time")
        self.assertGreater(m.skipped_time, 500)
        self.assertGreaterEqual(sen.vd_count, 1)
        self.assertEqual(sen.read(0xD0, 4), 1)
        self.assertIn(sen.IRQ, gic.level)
        # _next_vd advances by exact integer multiples of vd_period (250 + k * 1000)
        self.assertEqual((sen._next_vd - 250) % 1_000, 0)

    def test_pro_sen_next_event_is_side_effect_free(self):
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        sen = m.add_device(soc.ProSen(m, gic, vd_period=1_000))
        vd_callbacks = []
        sen.on_vd = lambda s: vd_callbacks.append(s.vd_count)

        # Disabled -> None
        self.assertIsNone(sen.next_event())

        # Enable VD via register dict directly to verify _next_vd==0 lazy init without firing pulse_vd
        sen.registers[0x40] = 1
        self.assertEqual(sen.next_event(), 250.0)
        self.assertEqual(sen._next_vd, 0)       # asking must not change anything
        self.assertEqual(sen.vd_count, 0)
        sen._tick(m)
        self.assertEqual(sen._next_vd, 250)

        # Even when machine.time is past _next_vd, next_event() must NOT call _sync() or pulse_vd()
        m.time = 600
        self.assertEqual(sen.next_event(), 0.0)
        self.assertEqual(sen.vd_count, 0)
        self.assertEqual(sen.vd_flg, 0)
        self.assertEqual(sen._next_vd, 250)
        self.assertEqual(vd_callbacks, [])
        self.assertNotIn(sen.IRQ, gic.level)

        # Only _tick() / _sync() advances _next_vd and fires pulse_vd()
        sen._tick(m)
        self.assertEqual(sen.vd_count, 1)
        self.assertEqual(sen.vd_flg, 1)
        self.assertEqual(sen._next_vd, 1250)
        self.assertEqual(vd_callbacks, [1])
        self.assertIn(sen.IRQ, gic.level)

    def test_xdmac_por_xdacs_bit28_gate_and_xddes_ce_autoclear(self):
        m = Machine(cores=1)
        m.map_ram(0x40000000, 0x1000)
        gic = m.add_device(soc.Gic(m))
        xdmac = m.add_device(soc.Xdmac(m, base=0x1C250000, gic=gic, irqs=(49, 50, 51, 52)))

        # H2.3: XDACS (+0x00) POR has XE (bit 28) = 1
        self.assertEqual(xdmac.read(0x00, 4), 0x10000000)

        # Writing LP=1, XE=0 (0x01000000) gates DMA execution despite non-zero XDACS
        m.write(0x40000000, b"\x55" * 16)
        xdmac.write(0x00, 4, 0x01000000)
        xdmac.write(0x10, 4, 15)
        xdmac.write(0x14, 4, 0x40000000)
        xdmac.write(0x18, 4, 0x40000100)
        xdmac.write(0x28, 4, 0x10000001)              # CE=1, TI=1
        self.assertEqual(xdmac.transfers, [])
        self.assertEqual(m.read(0x40000100, 16), b"\x00" * 16)
        self.assertNotIn(49, gic.level)
        # H2.4: XDDES CE bit 28 is never latched
        self.assertEqual(xdmac.read(0x28, 4), 0x00000001)

        # Enable XE (bit 28) -> DMA executes, XDDES CE bit 28 auto-clears, RMW does not re-trigger
        xdmac.write(0x00, 4, 0x10000000)
        xdmac.write(0x28, 4, 0x10000001)
        self.assertEqual(len(xdmac.transfers), 1)
        self.assertEqual(m.read(0x40000100, 16), b"\x55" * 16)
        self.assertEqual(xdmac.read(0x28, 4), 0x00000001)
        xdmac.write(0x30, 4, 0)                      # clear status + IRQ
        xdmac.write(0x28, 4, xdmac.read(0x28, 4) | 0x2)
        self.assertEqual(len(xdmac.transfers), 1)
        self.assertNotIn(49, gic.level)

    def test_jpeg_codec_jpcmd_self_clearing_and_small_ram_zero_len_decode(self):
        from tests.test_jpeg_and_camera import _minimal_8x8_grey_jpeg

        m = Machine(cores=1)
        m.map_ram(0x95400000, 0x10000)
        m.map_ram(0xE5C00000, 0x10000)               # 64 KB (< 256 KB) mapping
        gic = m.add_device(soc.Gic(m))
        jpeg = m.add_device(soc.JpegCodec(gic, machine=m, decode_enabled=True))

        # M5: reg_len == 0 across < 256 KB mapping reads page-by-page without UcError
        blob = _minimal_8x8_grey_jpeg()
        m.write(0xE5C0F000, blob)                    # last page before unmapped 0xE5C10000
        jpeg.write(0x430, 4, 0x95400000)
        jpeg.write(0x434, 4, 0x95404000)
        jpeg.write(0x440, 4, 0xE5C0F000)
        jpeg.write(0x484, 4, 0x1000)
        jpeg.write(0x004, 4, 0x101)                  # JPCMD start + config bit 8
        self.assertEqual(jpeg.starts, 1)
        self.assertEqual(jpeg.decoded_frames, 1)
        self.assertEqual(m.read(0x95400000, 64), bytes([128] * 64))

        # H2.5: self-clearing JPCMD bits (0, 1, 31) are not latched; RMW JRESET / JSTOP never re-triggers
        self.assertEqual(jpeg.read(0x004, 4), 0x100)
        jpeg.write(0x480, 4, 0x1000)
        jpeg.write(0x004, 4, jpeg.read(0x004, 4) | 0x80000000)  # RMW JRESET
        self.assertEqual(jpeg.read(0x004, 4), 0x100)
        jpeg.write(0x004, 4, jpeg.read(0x004, 4) | 0x2)         # RMW JSTOP
        self.assertEqual(jpeg.read(0x004, 4), 0x100)
        jpeg.write(0x004, 4, 0x80000001)                        # JRESET | JSTART
        jpeg.write(0x004, 4, 0x3)                               # JSTOP | JSTART
        self.assertEqual(jpeg.starts, 1)
        self.assertEqual(jpeg.decoded_frames, 1)
        self.assertEqual(jpeg.read(0x004, 4), 0)
        self.assertEqual(jpeg.read(0x480, 4) & 0x1000, 0)
        self.assertNotIn(jpeg.IRQ, gic.level)

        # Non-JPEG bytes at src_addr with reg_len == 0 exit cleanly without decoding
        m.write(0xE5C00000, b"\x00" * 16)
        jpeg.write(0x440, 4, 0xE5C00000)
        jpeg.write(0x004, 4, 1)
        self.assertEqual(jpeg.starts, 2)
        self.assertEqual(jpeg.decoded_frames, 1)

    def test_disp_and_clkstop_bounds_and_disp_trigger_upper_bits(self):
        m = Machine(cores=1)
        disp = m.add_device(soc.Disp(m))
        clk = soc.ClkStop()

        # L7: LTRG/GRTRG byte-0 writes preserve bits 31:2 consistently
        disp.write(0x0100, 4, 0xABCD0001)
        self.assertEqual(disp.read(0x0100, 4), 0xABCD0003)
        disp.write(0x0100, 1, 0x00)
        self.assertEqual(disp.read(0x0100, 4), 0xABCD0002)
        disp.write(0x0100, 1, 0x05)
        self.assertEqual(disp.read(0x0100, 4), 0xABCD0007)
        disp.write(0x2100, 4, 0x12340001)
        disp.write(0x2100, 1, 0x00)
        self.assertEqual(disp.read(0x2100, 4), 0x12340002)

        # L5: Disp and ClkStop clamp subword/straddling accesses at self.size
        disp.registers[disp.size] = 0xDEADBEEF
        disp.write(disp.size - 2, 4, 0x11223344)
        self.assertEqual(disp.registers[disp.size], 0xDEADBEEF)
        self.assertEqual(disp.read(disp.size - 2, 4), 0x00003344)

        clk.registers[clk.size] = 0xCAFEBABE
        clk.write(clk.size - 2, 4, 0x30003000)
        self.assertEqual(clk.registers[clk.size], 0xCAFEBABE)
        self.assertEqual(clk.read(clk.size - 2, 4), 0x00001000)

    def test_round3_timers_gic_disp_and_xdmac_hardening(self):
        # H & M: ReloadTimers.next_event() side-effect-free + one-shot _halted guard
        m = Machine(cores=1)
        gic = m.add_device(soc.Gic(m))
        timers = m.add_device(soc.ReloadTimers(m, gic, instructions_per_count=2.0))
        timers.write(0x08, 4, 5)                                     # reload = 5
        timers.write(0x00, 4, soc.ReloadTimers.TRG | soc.ReloadTimers.CNTE | soc.ReloadTimers.INTE)  # RELD=0
        self.assertEqual(timers.next_event(), 10.0)
        m.time = 10                                                  # rem == 0.0 -> armed for 1*ipc
        self.assertEqual(timers.next_event(), 2.0)
        m.time = 20                                                  # rem < 0 -> expired -> 0.0
        self.assertEqual(timers.next_event(), 0.0)
        # Zero mutation from next_event()
        self.assertEqual(timers._last, 0)
        self.assertEqual(timers.underflows[0], 0)
        self.assertEqual(timers.control[0] & soc.ReloadTimers.UF, 0)
        self.assertNotIn(timers.first_irq, gic.level)

        # Tick fires one-shot underflow once; W0C clearing UF while CNTE=1 must NOT re-underflow
        timers.tick(m)
        self.assertEqual(timers.underflows[0], 1)
        self.assertIn(timers.first_irq, gic.level)
        timers.write(0x00, 4, soc.ReloadTimers.CNTE | soc.ReloadTimers.INTE)  # W0C UF, RELD=0, CNTE=1
        self.assertNotIn(timers.first_irq, gic.level)
        self.assertIsNone(timers.next_event())
        m.time = 100
        timers.tick(m)
        self.assertEqual(timers.underflows[0], 1)
        self.assertNotIn(timers.first_irq, gic.level)
        # Writing TMR (+0x4) re-arms one-shot
        timers.write(0x04, 4, 3)
        self.assertEqual(timers.next_event(), 6.0)
        m.time = 108
        timers.tick(m)
        self.assertEqual(timers.underflows[0], 2)

        # M: Disp output triggers 0x1200/0x5200 POR=2, toggle 1->3/0->2, upper-byte write preserves 3
        disp = m.add_device(soc.Disp(m))
        for off in (0x1200, 0x5200):
            self.assertEqual(disp.read(off, 4), 2)
            disp.write(off, 4, 1)
            self.assertEqual(disp.read(off, 4), 3)
            disp.write(off + 2, 2, 0x1234)                           # upper halfword, 0 not in lanes
            self.assertEqual(disp.read(off, 4), 0x12340003)          # stays running (3)!
            disp.write(off, 1, 0)
            self.assertEqual(disp.read(off, 4), 0x12340002)

        # L: Gic priority/target banks clamp at 0x800 / 0xC00
        gic.write(0x17FE, 4, 0xAABBCCDD)
        self.assertEqual(gic.priority[0].get(1022), 0xDD)
        self.assertEqual(gic.priority[0].get(1023), 0xCC)
        self.assertNotIn(1024, gic.priority[0])
        self.assertEqual(gic.read(0x17FE, 4), 0x0000CCDD)
        gic.write(0x1BFE, 4, 0x11223344)
        self.assertEqual(gic.targets.get(1022), 0x44)
        self.assertEqual(gic.targets.get(1023), 0x33)
        self.assertNotIn(1024, gic.targets)
        self.assertEqual(gic.read(0x1BFE, 4), 0x00003344)

        # L: Xdmac sets status=1 on zero src/dst and gates error IRQ on value & 0x3
        xdmac = m.add_device(soc.Xdmac(m, base=0x1C250000, gic=gic, irqs=(49, 50, 51, 52)))
        xdmac.write(0x10, 4, 15)
        xdmac.write(0x14, 4, 0)                                      # invalid src == 0
        xdmac.write(0x18, 4, 0x40000100)
        xdmac.write(0x28, 4, 0x10000002)                             # CE=1, EI=1 (bit 1), TI=0
        self.assertEqual(xdmac.read(0x30, 4) & 0xF, 1)               # error status = 1
        self.assertIn(49, gic.level)                                 # EI bit 1 raised IRQ
        xdmac.write(0x30, 4, 0)
        self.assertNotIn(49, gic.level)
        xdmac.write(0x28, 4, 0x10000000)                             # CE=1, EI=0, TI=0 -> no IRQ
        self.assertEqual(xdmac.read(0x30, 4) & 0xF, 1)
        self.assertNotIn(49, gic.level)

        # L: Disp.capture_rgba and capture_composite_rgba read only up to last row's active pixels
        m_fb = Machine(cores=1)
        m_fb.map_ram(0x45000000, 0x1000)                             # ends at 0x45001000 (next page unmapped!)
        disp_fb = m_fb.add_device(soc.Disp(m_fb))
        # 2x2 RGBA with stride=0x800: active span = 1*0x800 + 8 = 0x808, whereas stride*height = 0x1000.
        # Put start at 0x450007F0 so active ends at 0x45000FF8 (< 0x45001000), stride*height would OOB!
        fb_addr = 0x450007F0
        m_fb.write(fb_addr, b"\x11\x22\x33\xFF\x44\x55\x66\xFF")
        m_fb.write(fb_addr + 0x800, b"\x77\x88\x99\xFF\xAA\xBB\xCC\xFF")
        rgba = disp_fb.capture_rgba(fb_addr, 2, 2, stride=0x800, fmt="rgba")
        self.assertEqual(rgba, b"\x11\x22\x33\xFF\x44\x55\x66\xFF\x77\x88\x99\xFF\xAA\xBB\xCC\xFF")

        # NV12 composite with padded stride whose last-row padding would cross 0x45001000
        m_nv = Machine(cores=1)
        m_nv.map_ram(0x45000000, 0x1000)
        m_nv.map_ram(0x45002000, 0x1000)
        disp_nv = m_nv.add_device(soc.Disp(m_nv))
        y_addr = 0x450007F0                                          # 2x2, y_stride=0x800 -> ends at 0x45000FF2
        c_addr = 0x45002FF0                                          # 2x1 chroma, c_stride=0x800 -> ends at 0x45002FF2
        m_nv.write(y_addr, b"\x80\x80")
        m_nv.write(y_addr + 0x800, b"\x80\x80")
        m_nv.write(c_addr, b"\x80\x80")
        disp_nv.registers[0x4210] = y_addr
        disp_nv.registers[0x4220] = c_addr
        disp_nv.registers[0x4240] = 0x800
        disp_nv.registers[0x4250] = 0x800
        disp_nv.registers[0x4208] = 0                                # 0 -> wait: set 2x2 -> (0<<16)|0 is falsy!
        # Use 4x2: (2-2)<<16 | (4-2) = 2 -> src_w=4, src_h=2
        disp_nv.registers[0x4208] = 2
        m_nv.write(y_addr, b"\x80\x80\x80\x80")
        m_nv.write(y_addr + 0x800, b"\x80\x80\x80\x80")
        m_nv.write(c_addr, b"\x80\x80\x80\x80")
        comp = disp_nv.capture_composite_rgba(width=4, height=2)
        self.assertEqual(len(comp), 4 * 2 * 4)

    def test_bus_cache_invalidation_and_encode_png_compress_level_and_rgba4444(self):
        from m11lab.devices import Bus, Stub

        bus = Bus()
        outer = bus.add(Stub("outer", 0x1D020000, 0x4000, reads={0x1054: 0x11111111, 0x1000: 0x22222222}))
        # Populate whole-page cache for 0x1D021000
        self.assertEqual(bus.lookup(0x1D021054), (outer, "outer"))
        self.assertEqual(bus.access(0x41000000, 0x1D021054, 4, False), 0x11111111)
        # Adding a smaller sub-page device must invalidate the cached page immediately
        clk = bus.add(soc.ClkStop(base=0x1D021054, size=0x38, name="clkstop"))
        self.assertEqual(bus.lookup(0x1D021054), (clk, "clkstop"))
        self.assertEqual(bus.lookup(0x1D021000), (outer, "outer"))
        bus.access(0x41000000, 0x1D021054, 4, True, 0x00000003)
        self.assertEqual(bus.access(0x41000000, 0x1D021054, 4, False), 0x00000001)
        # Adding a label over an unmodelled page invalidates cached unknown page
        self.assertEqual(bus.lookup(0x28000010)[1], "unknown@0x28000000")
        bus.label(0x28000000, 0x1000, "isp-top")
        self.assertEqual(bus.lookup(0x28000010)[1], "isp-top")

        # encode_png compress_level support and validation
        rgba = bytes((255, 128, 64, 255)) * 16
        png1 = soc.encode_png(4, 4, rgba, compress_level=1)
        png6 = soc.encode_png(4, 4, rgba, compress_level=6)
        self.assertTrue(png1.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(png6.startswith(b"\x89PNG\r\n\x1a\n"))
        for bad in (-1, 10, True, False, "1"):
            with self.assertRaises(ValueError):
                soc.encode_png(4, 4, rgba, compress_level=bad)

        # Disp.capture_rgba rgba4444 bit-exact check (SIMD + fallback)
        m = Machine(cores=1)
        m.map_ram(0x45000000, 0x1000)
        disp = m.add_device(soc.Disp(m))
        # Red=0xF00F, Green=0x0F08, Blue=0x00F4, Trans=0x1230 with padded stride=16
        row0 = struct.pack("<2H", 0xF00F, 0x0F08) + b"\x00" * 12
        row1 = struct.pack("<2H", 0x00F4, 0x1230) + b"\x00" * 12
        m.write(0x45000000, row0 + row1)
        got = disp.capture_rgba(0x45000000, 2, 2, stride=16, fmt="rgba4444")
        expected = bytes((
            255, 0, 0, 255,
            0, 255, 0, 8 * 17,
            0, 0, 255, 4 * 17,
            17, 34, 51, 0,
        ))
        self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
