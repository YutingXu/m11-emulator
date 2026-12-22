# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Stand in for the two other cores when running with ``--cores 1``.

Early in start-up core 0 wakes cores 1 and 2: it bumps a "go" word for each
and waits for that core to bump an "acknowledge" word in return. With the
default three cores this happens for real. With one core nobody answers, so
this script watches the "go" words and writes the acknowledgement itself.

Core 0 then runs alone into the kernel, where it waits for the others again;
that is as far as a single core gets.

    m11lab boot firmware/LEICA_M11_2.6.4.FW --cores 1 --script experiments/core_handshake.py
"""
GO_TO_ACK = {0x0100FFE0: 0x0100FFE8, 0x0100FFE4: 0x0100FFEC}


def setup(machine, firmware):
    def on_write(machine, address, size, value, is_write):
        ack = GO_TO_ACK.get(address)
        if ack is not None:
            machine.write_u32(ack, machine.read_u32(ack) + 1)

    machine.watch(0x0100FFE0, 8, on_write)
