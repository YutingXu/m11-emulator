# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Print every task switch: which core starts running which task.

Shows how to observe the firmware without changing it. The address is the
point in the kernel's task switch where the chosen task's control block is in
r0 (M11 2.6.4).

    m11lab boot firmware/LEICA_M11_2.6.4.FW --script experiments/watch_tasks.py
"""
TASK_CHOSEN = 0x4149827C


def setup(machine, firmware):
    seen = {}

    def on_switch(machine):
        task = machine.reg("r0")
        if task not in seen:
            seen[task] = len(seen) + 1
            print(f"[{machine.time:>12,}] core {machine.current.index} runs task "
                  f"#{seen[task]} (control block {task:#010x}) for the first time")

    machine.on(TASK_CHOSEN, on_switch, "task_chosen")
