# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Run several machines side by side.

The camera has more than one processor. Each is its own ``Machine``; memory
they share is mapped into both with ``Machine.map_shared``. The rig gives them
turns so that their clocks (``machine.time``) advance together.
"""
from __future__ import annotations

from .machine import Machine, RunResult


class Rig:
    def __init__(self):
        self.machines: list[Machine] = []
        self._entries: dict[str, int | None] = {}
        self._tuning: dict[str, tuple[int | None, int | None]] = {}   # name -> (slice_size, quantum)
        self._urgent: dict[str, set] = {}        # name -> active cross-machine interrupt keys
        self.held: set[str] = set()              # machines waiting to be switched on
        self.results: dict[str, RunResult] = {}
        self._active_cache: list[Machine] | None = None
        self._active_names_cache: frozenset[str] = frozenset()
        self._held_snapshot: frozenset[str] = frozenset()

    def _get_active(self) -> tuple[list[Machine], frozenset[str]]:
        if self._active_cache is None or len(self.held) != len(self._held_snapshot) or self._held_snapshot != self.held:
            held = self.held
            active = [m for m in self.machines if m.name not in held]
            self._active_cache = active
            self._active_names_cache = frozenset(m.name for m in active)
            self._held_snapshot = frozenset(held)
        return self._active_cache, self._active_names_cache

    def add(self, machine: Machine, entry: int, *, held: bool = False,
            slice_size: int | None = None, quantum: int | None = None) -> Machine:
        """Add a machine that starts at ``entry`` on every core. A ``held`` machine
        does not run until ``release`` is called, like a processor kept in reset.

        Optional ``slice_size`` and ``quantum`` limit how far this machine runs
        before yielding.
        """
        if any(existing.name == machine.name for existing in self.machines):
            raise ValueError(f"duplicate machine name {machine.name!r}")
        if slice_size is not None and (isinstance(slice_size, bool) or not isinstance(slice_size, int) or slice_size < 1):
            raise ValueError(f"slice_size must be >= 1, got {slice_size!r}")
        if quantum is not None and (isinstance(quantum, bool) or not isinstance(quantum, int) or quantum < 1):
            raise ValueError(f"quantum must be >= 1, got {quantum!r}")
        self.machines.append(machine)
        self._entries[machine.name] = entry
        self._tuning[machine.name] = (slice_size, quantum)
        if held:
            self.held.add(machine.name)
        self._active_cache = None
        return machine

    def set_urgent(self, name: str, key, active: bool) -> None:
        """Mark a cross-machine interrupt line (e.g. mailbox) as active for ``name``.

        While active, ``run`` prioritizes short turns for ``name`` so it can
        service and acknowledge the message before the sender runs far ahead.
        """
        keys = self._urgent.setdefault(name, set())
        if active:
            keys.add(key)
        else:
            keys.discard(key)

    def release(self, name: str) -> None:
        """Switch a held machine on. Its clock starts at the latest running clock."""
        if name in self.held:
            self.held.discard(name)
            self._active_cache = None
            running = [m.time for m in self.machines if m.name not in self.held and m.name != name]
            self[name].time = max(running, default=0)

    def __getitem__(self, name: str) -> Machine:
        for machine in self.machines:
            if machine.name == name:
                return machine
        raise KeyError(name)

    def run(self, max_instructions: int = 20_000_000, quantum: int = 200_000,
            waiting_rounds: int = 200) -> tuple[Machine, RunResult]:
        """Run until the budget (instructions executed, all machines together) is
        used up or one machine stops. Returns that machine and why.

        ``quantum`` is how far, in machine time, one machine may run ahead of
        the others before they get their turn.
        """
        if not self.machines:
            raise ValueError("no machines in rig")
        if isinstance(quantum, bool) or not isinstance(quantum, int) or quantum < 1:
            raise ValueError(f"quantum must be >= 1, got {quantum!r}")
        spent = 0
        urgent_streak = 0
        idle_machines: set[str] = set()
        zero_exec_skipped = 0
        zero_exec_turns = 0
        machine = self.machines[0]
        result = RunResult("budget", 0, 0)
        urgent_map = self._urgent
        tuning_map = self._tuning
        entries_map = self._entries
        results_map = self.results
        while spent < max_instructions:
            active, active_names = self._get_active()
            if not active:
                return self.machines[0], RunResult(
                    "all waiting", self.machines[0].cores[0].pc, spent, "all machines held")
            remaining = max_instructions - spent
            urgent_machine: Machine | None = None
            if urgent_streak < 25 and urgent_map:
                for m in active:
                    if urgent_map.get(m.name):
                        if urgent_machine is None or m.time < urgent_machine.time:
                            urgent_machine = m
            if urgent_machine is not None:
                machine = urgent_machine
                custom_slice, custom_quantum = tuning_map[machine.name]
                base_quantum = custom_quantum if (custom_quantum is not None and custom_quantum < quantum) else quantum
                base_slice = custom_slice if custom_slice is not None else 20_000
                turn_quantum = 4_000 if 4_000 < base_quantum else base_quantum
                turn_slice = 1_000
                if base_slice < turn_slice:
                    turn_slice = base_slice
                if turn_quantum < turn_slice:
                    turn_slice = turn_quantum
                if remaining < turn_slice:
                    turn_slice = remaining
                urgent_streak += 1
                ran_urgent = True
            else:
                urgent_streak = 0
                machine = active[0]
                if len(active) > 1:
                    best_time = machine.time
                    for m in active[1:]:
                        if m.time < best_time:
                            machine = m
                            best_time = m.time
                custom_slice, custom_quantum = tuning_map[machine.name]
                turn_quantum = custom_quantum if (custom_quantum is not None and custom_quantum < quantum) else quantum
                turn_slice = custom_slice if custom_slice is not None else 20_000
                if turn_quantum < turn_slice:
                    turn_slice = turn_quantum
                if remaining < turn_slice:
                    turn_slice = remaining
                ran_urgent = False
            cores = machine.cores
            before = 0
            for c in cores:
                before += c.executed
            before_skipped = machine.skipped_time
            entry = entries_map.pop(machine.name, None) if entries_map else None
            result = machine.run_all(entry, max_instructions=remaining,
                                     slice_size=turn_slice, waiting_rounds=0,
                                     until_time=machine.time + turn_quantum)
            after = 0
            for c in cores:
                after += c.executed
            delta_exec = after - before
            delta_skipped = machine.skipped_time - before_skipped
            spent += delta_exec
            results_map[machine.name] = result
            if result.reason == "budget" and result.detail == "virtual time budget exhausted":
                return machine, RunResult("budget", result.pc, spent, result.detail)
            if result.reason not in ("time", "budget"):
                return machine, result
            if delta_exec == 0:
                is_idle = True
            elif machine.last_busy:
                is_idle = False
            else:
                is_idle = True
                idle_ranges = machine.idle_ranges
                for c in cores:
                    if not (c.halted or c.sleeping or c.waiting or c.resume is None):
                        rpc = c.resume & ~1
                        in_idle = False
                        for lo, hi in idle_ranges:
                            if lo <= rpc < hi:
                                in_idle = True
                                break
                        if not in_idle:
                            is_idle = False
                            break
            if delta_exec > 0:
                zero_exec_skipped = 0
                zero_exec_turns = 0
            else:
                zero_exec_skipped += delta_skipped
                zero_exec_turns += 1
            if is_idle:
                idle_machines.add(machine.name)
                if ran_urgent:
                    urgent_streak = 25
            elif idle_machines:
                idle_machines.clear()
            all_idle = len(idle_machines) >= len(active_names) and active_names <= idle_machines
            if (all_idle and spent + zero_exec_skipped >= max_instructions) or zero_exec_turns >= 10_000:
                return machine, RunResult("budget", result.pc, spent, "virtual time budget exhausted")
            if all_idle:
                all_sleeping = True
                for m in active:
                    for c in m.cores:
                        if not (c.sleeping or c.halted or c.resume is None):
                            all_sleeping = False
                            break
                    if not all_sleeping:
                        break
                if all_sleeping:
                    ready_idle = True
                elif waiting_rounds > 0:
                    ready_idle = True
                    for m in active:
                        if m._idle_slices < waiting_rounds:
                            for c in m.cores:
                                if not (c.sleeping or c.halted or c.resume is None):
                                    ready_idle = False
                                    break
                        if not ready_idle:
                            break
                else:
                    ready_idle = False
                if ready_idle:
                    can_wake = False
                    for m in active:
                        for event in m.next_events:
                            if event() is not None:
                                can_wake = True
                                break
                        if can_wake:
                            break
                        if m.interrupt_source is not None and m.vector_base is not None:
                            src = m.interrupt_source
                            for c in m.cores:
                                if not c.halted and c.resume is not None and src(c.index):
                                    can_wake = True
                                    break
                        if can_wake:
                            break
                    if not can_wake or (all_sleeping and delta_exec == 0 and delta_skipped == 0):
                        return machine, RunResult(
                            "all waiting", result.pc, spent, "all active machines waiting or sleeping")
        return machine, RunResult("budget", result.pc, spent)
