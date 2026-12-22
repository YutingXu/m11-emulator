# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Model of A/B slot selection and rollback, for emulation only.

This cannot recover or protect a real camera. It models the decision about which
slot to boot. It does not load either slot: ``ABBootSupervisor`` starts the same
firmware image for both, and slots differ only by the ``slot_patches`` callback.

Built on the M11's real eMMC A/B boot layout verified from CM0 NOVA
(``EMMC_GetActiveBootPartition`` at ``0x3ffe3424``):
- ``BOOT2`` sector 0 bytes ``[0:4]`` hold the active firmware slot magic:
  - ``0x41505031`` (``APP1``) -> Slot A (``GPP1``, eMMC partition 3)
  - ``0x41505032`` (``APP2``) -> Slot B (``GPP2``, eMMC partition 4)
  - any other value defaults to Slot A (``GPP1``, partition 3)
- ``BOOT1`` sector 0 bytes ``[0x0C:0x1C]`` hold ``(CM0-Size, CM0-Offset,
  CM0-SizeCopy, CM0-OffsetCopy)`` (``0x00000800`` for Slot A, ``0x00040800``
  for Slot B).

IMPORTANT MODELING NOTE:
- The ``M11R`` trial-boot record at ``BOOT2[0x10:0x20]`` (16 bytes total:
  12-byte body ``<4sBBBBI`` + 4-byte CRC32 at ``+12 = 0x1C``) and the
  ``Play``/``Menu``/``Recovery`` key-hold bypass are **host-supervisor /
  proposed custom-CM0 models**. Stock Leica M11 ``CM0 NOVA`` only reads
  ``BOOT2[0:4]`` and does NOT implement ``M11R`` trial counters or key-hold
  rollback on real hardware without a custom CM0 image or host supervisor.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

from .machine import _EXCEPTION_NAMES
from .storage import SECTOR_SIZE, VirtualEmmc


SLOT_A = VirtualEmmc.GPP1       # partition 3 (stock known-good)
SLOT_B = VirtualEmmc.GPP2       # partition 4 (experimental trial slot)

SLOT_A_MAGIC = 0x41505031       # CM0: 0x41505031 + 0xBEAFAFCF == 0 -> partition 3
SLOT_B_MAGIC = 0x41505032       # CM0: 0x41505032 + 0xBEAFAFCF == 1 -> partition 4

TRIAL_OFFSET = 0x10
TRIAL_MAGIC = b"M11R"
TRIAL_FMT = "<4sBBBBII"        # 16 bytes total: 12-byte body + 4-byte CRC32 at +12 (0x1C)

ERR_NONE = 0
ERR_FAULT = 1
ERR_STUCK = 2
ERR_BOOT_TIMEOUT = 3
ERR_KEY_BYPASS = 4

_RECOVERY_KEY_TOKENS = frozenset({"play", "menu", "recovery"})


def _has_recovery_key(held_keys: tuple[str, ...] | list[str] | set[str]) -> bool:
    """Validate and normalize ``held_keys`` (reject bare ``str``/``bytes``)."""
    if isinstance(held_keys, (str, bytes, bytearray)):
        raise TypeError("held_keys must be a sequence/iterable of key names, not a bare str/bytes")
    keys = list(held_keys)
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"held_keys entries must be str, got {type(key).__name__}")
    for key in keys:
        kl = key.strip().lower()
        if kl in _RECOVERY_KEY_TOKENS:
            return True
        if kl.startswith("k_") and any(tok in _RECOVERY_KEY_TOKENS for tok in kl.split("_")):
            return True
    return False


def slot_to_magic(slot: int) -> int:
    if slot == SLOT_A:
        return SLOT_A_MAGIC
    if slot == SLOT_B:
        return SLOT_B_MAGIC
    raise ValueError(f"invalid firmware slot {slot} (expected {SLOT_A}=GPP1 or {SLOT_B}=GPP2)")


def magic_to_slot(magic: int) -> int:
    """Match CM0 NOVA's exact ``0x3ffe343c`` slot selection math."""
    delta = (magic + 0xBEAFAFCF) & 0xFFFFFFFF
    if delta == 0:
        return SLOT_A
    if delta == 1:
        return SLOT_B
    return SLOT_A


@dataclass
class Boot2Config:
    """Parsed view of eMMC ``BOOT2`` sector 0 (active slot + host-supervisor trial record).

    A corrupt record loses the chosen fallback, so it always falls back to Slot A,
    even if Slot A was the slot on trial.
    """

    active_slot: int = SLOT_A
    trial_pending: bool = False
    attempts_left: int = 0
    fallback_slot: int = SLOT_A
    rollback_count: int = 0
    last_error: int = ERR_NONE
    corrupt: bool = False

    def to_sector(self, base_sector: bytes | bytearray | None = None) -> bytearray:
        sec = bytearray(SECTOR_SIZE)
        if base_sector is not None:
            copy_len = min(len(base_sector), SECTOR_SIZE)
            sec[:copy_len] = base_sector[:copy_len]
        struct.pack_into("<I", sec, 0, slot_to_magic(self.active_slot))
        body = struct.pack(
            "<4sBBBBI",
            TRIAL_MAGIC,
            1 if self.trial_pending else 0,
            self.attempts_left & 0xFF,
            self.fallback_slot & 0xFF,
            min(255, max(0, self.rollback_count)),
            self.last_error & 0xFFFFFFFF,
        )
        crc = zlib.crc32(body) & 0xFFFFFFFF
        sec[TRIAL_OFFSET : TRIAL_OFFSET + len(body)] = body
        struct.pack_into("<I", sec, TRIAL_OFFSET + len(body), crc)
        return sec

    @classmethod
    def from_sector(cls, sector: bytes | bytearray) -> "Boot2Config":
        if len(sector) < 4:
            return cls(corrupt=bool(sector))
        magic = struct.unpack_from("<I", sector, 0)[0]
        active = magic_to_slot(magic)
        if len(sector) < TRIAL_OFFSET + 16:
            has_partial = len(sector) > TRIAL_OFFSET and any(sector[TRIAL_OFFSET:])
            return cls(active_slot=active, corrupt=has_partial)
        raw_rec = bytes(sector[TRIAL_OFFSET : TRIAL_OFFSET + 16])
        body = raw_rec[:12]
        stored_crc = struct.unpack_from("<I", raw_rec, 12)[0]
        if body[:4] == TRIAL_MAGIC:
            if (zlib.crc32(body) & 0xFFFFFFFF) != stored_crc:
                return cls(active_slot=active, corrupt=True)
            _, pending, attempts, fallback, rollbacks, last_err = struct.unpack("<4sBBBBI", body)
            if fallback not in (SLOT_A, SLOT_B):
                return cls(active_slot=active, corrupt=True)
            return cls(
                active_slot=active,
                trial_pending=bool(pending),
                attempts_left=attempts,
                fallback_slot=fallback,
                rollback_count=rollbacks,
                last_error=last_err,
                corrupt=False,
            )
        if any(raw_rec):
            return cls(active_slot=active, corrupt=True)
        return cls(active_slot=active, corrupt=False)

    @classmethod
    def read_from(cls, emmc: VirtualEmmc) -> "Boot2Config":
        return cls.from_sector(emmc.read_sectors(0, 1, VirtualEmmc.BOOT2))

    def write_to(self, emmc: VirtualEmmc) -> None:
        write_boot2_config(emmc, self)


def sync_boot1_slot(emmc: VirtualEmmc, active_slot: int) -> None:
    """Keep ``BOOT1`` ``CM0-Size``/``CM0-Offset`` aligned with ``BOOT2`` active slot."""
    if active_slot not in (SLOT_A, SLOT_B):
        raise ValueError(f"invalid firmware slot {active_slot}")
    boot1 = bytearray(emmc.read_sectors(0, 1, VirtualEmmc.BOOT1))
    sz_cur, off_cur, sz_copy, off_copy = struct.unpack_from("<IIII", boot1, 0x0C)
    target_off = 0x00040800 if active_slot == SLOT_B else 0x00000800
    other_off = 0x00000800 if active_slot == SLOT_B else 0x00040800
    if off_cur == target_off and off_copy == other_off:
        return
    if off_copy == target_off:
        struct.pack_into("<IIII", boot1, 0x0C, sz_copy, target_off, sz_cur, other_off)
    else:
        struct.pack_into("<IIII", boot1, 0x0C, sz_cur, target_off, sz_copy or sz_cur, other_off)
    emmc.write_sectors(0, bytes(boot1), VirtualEmmc.BOOT1)


def write_boot2_config(emmc: VirtualEmmc, cfg: Boot2Config, *, sync_boot1: bool = True) -> None:
    """Write ``cfg`` to ``BOOT2`` sector 0 (preserving unrelated bytes) and sync ``BOOT1``."""
    existing = emmc.read_sectors(0, 1, VirtualEmmc.BOOT2)
    emmc.write_sectors(0, bytes(cfg.to_sector(base_sector=existing)), VirtualEmmc.BOOT2)
    if sync_boot1:
        sync_boot1_slot(emmc, cfg.active_slot)


def stage_trial_boot(emmc: VirtualEmmc, target_slot: int = SLOT_B,
                     fallback_slot: int = SLOT_A, max_attempts: int = 1) -> Boot2Config:
    """Arm a trial boot in eMMC ``BOOT2`` sector 0 and sync ``BOOT1``.

    ``BOOT2`` and ``BOOT1`` are written one after the other, so an interruption
    between the two leaves them disagreeing.
    """
    if target_slot not in (SLOT_A, SLOT_B):
        raise ValueError(f"target_slot must be SLOT_A ({SLOT_A}) or SLOT_B ({SLOT_B}), got {target_slot}")
    if fallback_slot not in (SLOT_A, SLOT_B):
        raise ValueError(f"fallback_slot must be SLOT_A ({SLOT_A}) or SLOT_B ({SLOT_B}), got {fallback_slot}")
    if target_slot == fallback_slot:
        raise ValueError(f"target_slot ({target_slot}) and fallback_slot ({fallback_slot}) must differ")
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or not (1 <= max_attempts <= 255):
        raise ValueError(f"max_attempts must be an integer in 1..255, got {max_attempts!r}")

    prev = Boot2Config.read_from(emmc)
    cfg = Boot2Config(
        active_slot=target_slot,
        trial_pending=True,
        attempts_left=max_attempts,
        fallback_slot=fallback_slot,
        rollback_count=min(255, prev.rollback_count),
        last_error=ERR_NONE,
        corrupt=False,
    )
    write_boot2_config(emmc, cfg)
    return cfg


def select_boot_slot(emmc: VirtualEmmc, *, held_keys: tuple[str, ...] = ()) -> tuple[int, str, Boot2Config]:
    """Run host-supervisor pre-boot A/B decision logic on ``emmc`` ``BOOT2`` sector 0.

    Returns ``(chosen_slot, action, updated_config)`` where ``action`` is one of:
    - ``"key_bypass_rollback"``: emergency key held -> rolled back from trial/non-fallback slot
    - ``"already_on_fallback"``: emergency key held while already confirmed on fallback slot
    - ``"corrupt_rollback"``: corrupt ``M11R`` record detected -> failed safe to fallback slot
    - ``"auto_rollback"``: previous trial boot exhausted attempts -> flip to fallback
    - ``"trial_boot"``: decremented ``attempts_left`` and booting trial slot
    - ``"normal_boot"``: confirmed slot boot
    """
    key_held = _has_recovery_key(held_keys)
    cfg = Boot2Config.read_from(emmc)

    if key_held:
        if cfg.corrupt or cfg.active_slot != cfg.fallback_slot or cfg.trial_pending:
            cfg.active_slot = cfg.fallback_slot
            cfg.trial_pending = False
            cfg.attempts_left = 0
            cfg.corrupt = False
            cfg.rollback_count = min(255, cfg.rollback_count + 1)
            cfg.last_error = ERR_KEY_BYPASS
            write_boot2_config(emmc, cfg)
            return cfg.active_slot, "key_bypass_rollback", cfg
        return cfg.fallback_slot, "already_on_fallback", cfg

    if cfg.corrupt:
        rolled_back = cfg.active_slot != cfg.fallback_slot
        cfg.active_slot = cfg.fallback_slot
        cfg.trial_pending = False
        cfg.attempts_left = 0
        cfg.corrupt = False
        if rolled_back:
            cfg.rollback_count = min(255, cfg.rollback_count + 1)
        cfg.last_error = ERR_FAULT
        write_boot2_config(emmc, cfg)
        return cfg.active_slot, "corrupt_rollback", cfg

    if cfg.trial_pending:
        if cfg.attempts_left <= 0:
            cfg.active_slot = cfg.fallback_slot
            cfg.trial_pending = False
            cfg.rollback_count = min(255, cfg.rollback_count + 1)
            if cfg.last_error == ERR_NONE:
                cfg.last_error = ERR_BOOT_TIMEOUT
            write_boot2_config(emmc, cfg)
            return cfg.active_slot, "auto_rollback", cfg
        # Decrement BEFORE booting the trial slot so even a hard power loss triggers rollback
        cfg.attempts_left -= 1
        write_boot2_config(emmc, cfg)
        return cfg.active_slot, "trial_boot", cfg

    return cfg.active_slot, "normal_boot", cfg


def confirm_boot_ok(emmc: VirtualEmmc) -> Boot2Config:
    """Confirm the active trial slot healthy after reaching RTOS ``RUN``."""
    cfg = Boot2Config.read_from(emmc)
    was_trial = cfg.trial_pending
    cfg.trial_pending = False
    cfg.attempts_left = 0
    cfg.corrupt = False
    if was_trial:
        cfg.last_error = ERR_NONE
    write_boot2_config(emmc, cfg)
    return cfg


def record_boot_failure(emmc: VirtualEmmc, error_code: int) -> Boot2Config:
    """Record why a trial boot failed (fault/stuck/timeout) into ``BOOT2``."""
    cfg = Boot2Config.read_from(emmc)
    cfg.last_error = error_code
    write_boot2_config(emmc, cfg)
    return cfg


@dataclass
class BootAttemptResult:
    """Outcome of one simulated power-cycle under ``ABBootSupervisor``."""

    cycle: int
    slot: int
    action: str
    healthy: bool
    reason: str
    instructions: int
    machine_time: int
    detail: str = ""


class ABBootSupervisor:
    """Runs the slot decision over several boots of one M11 ``Firmware`` image.

    Both slots start the same preloaded image. Nothing is read from GPP1 or GPP2.

    ``slot_patches`` maps a slot (``SLOT_A`` or ``SLOT_B``) to an optional
    ``patch(rig)`` callback applied right before that slot runs (for example,
    injecting a deliberately broken RTOS entry or hang into ``SLOT_B`` while
    keeping ``SLOT_A`` 100% stock).
    """

    def __init__(self, fw, emmc: VirtualEmmc | None = None,
                 slot_patches: dict[int, object] | None = None,
                 *, health_marker: str = "Go to RUN received"):
        self.fw = fw
        self.emmc = emmc if emmc is not None else VirtualEmmc()
        self.slot_patches = dict(slot_patches or {})
        self.health_marker = health_marker
        self.history: list[BootAttemptResult] = []
        # Ensure BOOT2 starts initialized to stock Slot A if blank
        if not self.emmc.partitions[VirtualEmmc.BOOT2].get(0):
            Boot2Config(active_slot=SLOT_A).write_to(self.emmc)

    def boot_cycle(self, *, max_instructions: int = 40_000_000,
                   held_keys: tuple[str, ...] = ()) -> BootAttemptResult:
        """Execute one complete power-on cycle (CM0 -> 4-core bootloader -> RTOS)."""
        if max_instructions <= 0:
            raise ValueError(f"max_instructions must be >= 1, got {max_instructions}")
        cycle = len(self.history) + 1
        slot, action, _ = select_boot_slot(self.emmc, held_keys=held_keys)

        rig = self.fw.rig(cores=4, bootloader=True)
        main = rig["main"]
        # Sync our persistent BOOT1 and BOOT2 sectors into this rig's VirtualEmmc
        rig_emmc = main.models.get("emmc")
        if rig_emmc is not None:
            rig_emmc.partitions[VirtualEmmc.BOOT2][0] = bytearray(
                self.emmc.read_sectors(0, 1, VirtualEmmc.BOOT2)
            )
            if self.emmc.partitions[VirtualEmmc.BOOT1].get(0):
                rig_emmc.partitions[VirtualEmmc.BOOT1][0] = bytearray(
                    self.emmc.read_sectors(0, 1, VirtualEmmc.BOOT1)
                )

        patch = self.slot_patches.get(slot)
        if patch is not None:
            patch(rig)

        healthy = [False]
        seen = [0]
        def _watch_health(mach):
            if healthy[0] or not mach.log:
                return
            new = mach.log.lines[seen[0]:]
            seen[0] += len(new)
            if any(self.health_marker in line[3] for line in new):
                healthy[0] = True
                if action == "trial_boot":
                    confirm_boot_ok(self.emmc)
                    if rig_emmc is not None:
                        confirm_boot_ok(rig_emmc)
                # Stop early once healthy RUN is confirmed so multi-cycle tests stay fast
                mach.stop("confirmed_run")
        main.add_ticker(_watch_health)

        stopped, res = rig.run(max_instructions=max_instructions)
        executed = sum(c.executed for c in main.cores)

        if healthy[0]:
            outcome = BootAttemptResult(
                cycle=cycle, slot=slot, action=action, healthy=True,
                reason="confirmed_run", instructions=executed,
                machine_time=main.time,
                detail=f"Slot {'A (GPP1)' if slot == SLOT_A else 'B (GPP2)'} reached {self.health_marker!r}",
            )
        else:
            # A CPU exception with no handler ends the run as "stopped", for example "breakpoint at 0x...".
            if res.reason == "fault" or res.detail.startswith(tuple(_EXCEPTION_NAMES.values())):
                err = ERR_FAULT
            elif res.reason in ("waiting on hardware", "all waiting", "stopped"):
                err = ERR_STUCK
            else:
                err = ERR_BOOT_TIMEOUT
            record_boot_failure(self.emmc, err)
            outcome = BootAttemptResult(
                cycle=cycle, slot=slot, action=action, healthy=False,
                reason=res.reason, instructions=executed,
                machine_time=main.time, detail=f"{stopped.name}: {res.detail}",
            )
        self.history.append(outcome)
        return outcome

    def boot_with_auto_recovery(self, *, max_instructions: int = 40_000_000,
                                max_cycles: int = 2,
                                held_keys: tuple[str, ...] = ()) -> list[BootAttemptResult]:
        """Boot and automatically power-cycle into fallback Slot A if a trial slot fails."""
        if max_cycles <= 0:
            raise ValueError(f"max_cycles must be >= 1, got {max_cycles}")
        results: list[BootAttemptResult] = []
        for idx in range(max_cycles):
            r = self.boot_cycle(
                max_instructions=max_instructions,
                held_keys=held_keys if idx == 0 else (),
            )
            results.append(r)
            if r.healthy:
                break
        return results
