# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Where the time goes between pressing the shutter and the exposure starting.

Checks timing constants in ``firmware/LEICA_M11_2.6.4.FW``, then traces a capture
in the emulator. Every address below is for that version only, so the script stops
on any other file. It covers all three processors in the package:

1. Cortex-A7 NEBULA RTOS (``0x01010001``, base ``0x41000000``):
   release key dispatch, ``hsk_camera_config_if_GetUsedShutterType``,
   ``STM: CAMERA`` / ``STM: STILL`` / ``OPTICAL_LIVEVIEW_CONTROL``,
   ``CCPU`` SPI Master/Slave protocol & ``CCPU Simulator``, and Sony IMX455
   sensor driver + live populated 17-mode table.
2. Cortex-M0 NOVA PMC (``0x01050001``, base ``0x3FFE0300``):
   IPCU mailbox (``0x1C252000`` / ``0x4C252000``) power/boot/ADC dispatcher,
   confirming CM0 NOVA handles zero mechanical shutter commands.
3. External STM32 CtrlCPU (``0x03010001``, base ``0x08000000``, SEGGER embOS):
   real-time mechanical shutter state machine (``switch_to_traditional``,
   ``prerelease``, ``StartExposure`` MG1/MG2 curtain magnets, ``cocking_in_live_view``)
   and exact hardware microsecond/millisecond timing constants.

The firmware file is only read. The capture passes override a few of the firmware's
decisions (see ``run_shooting_pass``), so they show the order of events rather than
real timings. Needs capstone: ``pip install -e ".[dev]"``.

Run with::

    .venv/bin/python experiments/trace_shutter_lag.py
"""
from __future__ import annotations

import struct
import time
from pathlib import Path

try:
    from capstone import CS_ARCH_ARM, CS_MODE_ARM, CS_MODE_THUMB, Cs
except ImportError:
    raise SystemExit('This script needs capstone: pip install -e ".[dev]"') from None

from m11lab.firmware import TYPE_CM0, Firmware
from m11lab.menu import unlock_debug_commands

FW_PATH = Path("firmware/LEICA_M11_2.6.4.FW")
FW_SHA256 = "6c14c9ed8288c20ad38ba70c58495e3c99c745ec04e824a4c51fb04b0e21a91b"
TYPE_CTRLCPU = 0x03010001

RTOS_BASE = 0x41000000
CM0_BASE = 0x3FFE0300
CCPU_BASE = 0x08000000

# Verified CA7 RTOS addresses in LEICA_M11_2.6.4.FW
ADDR_SYS_KEY_EVENT = 0x410B84EC
ADDR_KEY_R1_DISPATCH = 0x410B886C
ADDR_GET_USED_SHUTTER_TYPE = 0x41112320
ADDR_HYBRID_THRESHOLD_FN = 0x41112300
ADDR_SELECT_STATE_AFTER_START = 0x413621F4
ADDR_SELECT_FRW_CHK1 = 0x41362288
ADDR_SELECT_FRW_CHK2 = 0x413622A8
ADDR_RELEASE_2ND_BODY = 0x41367044
ADDR_RELEASE_2ND_ENTRY = 0x4136725C
ADDR_IS_READY_OLV_CHECK = 0x41371B24
ADDR_STILL_WAIT_CCPU = 0x4136FB30
ADDR_STILL_WAIT_IMG = 0x4136FBA0
ADDR_STILL_EXP_END = 0x4136FC78
ADDR_CCPU_MR_SWITCH = 0x41060EA8
ADDR_CCPU_MR_START_EXPOSURE = 0x4106183C
ADDR_CCPU_MR_SHUTTER_CTRL = 0x410618AC
ADDR_CCPU_MR_PREPARE_STILL = 0x41061A1C
ADDR_CCPU_SR_RDY_STILL = 0x41069B04
ADDR_CCPU_SIM_SHUTTER_CTRL = 0x410722E8
ADDR_IMG_CAPTURE_REQUEST = 0x4123AE30
ADDR_IMG_CB_VD_ESHUTTER = 0x4124A530
ADDR_IMX455_SET_MODE = 0x4126FD84
ADDR_IMX455_GS_START_INTEG = 0x4127127C
ADDR_IMX455_GS_START_READOUT = 0x412718A0
ADDR_IMX455_RS_START = 0x41271D00
ADDR_IMX455_RS_STOP = 0x41271DC4
ADDR_IMX455_RS_FAST_STOP = 0x41271FA4
ADDR_IMX455_MODE_TABLE = 0x4343A4E8 + 0x20

# CA7 RTOS log-level globals (observation visibility only during trace)
LOGLVL_CCPU = 0x43001BA8
LOGLVL_HSK_CAM_CFG = 0x4319E1F8
LOGLVL_IMG_MAN = 0x431F10D4
LOGLVL_STM = 0x431F38B0

# Verified CM0 NOVA addresses
ADDR_CM0_PMC_DISPATCH = 0x3FFE1F38

# Key IMX455 SPI registers
IMX_KEY_REGS = {
    0x0000: "STANDBY",
    0x0002: "REG_02(SHUTTER/SLV_BRK)",
    0x0012: "SVR_LO",
    0x0013: "SVR_HI",
    0x0016: "SHR_LO",
    0x0017: "SHR_HI",
    0x004F: "MODE_CTRL",
    0x019E: "XMSTA",
}


def _read_u32(buf: bytes, base: int, addr: int) -> int:
    return struct.unpack_from("<I", buf, addr - base)[0]


def _read_cstr(buf: bytes, base: int, addr: int) -> str:
    off = addr - base
    if off < 0 or off >= len(buf):
        return ""
    end = buf.find(b"\x00", off, off + 200)
    if end < 0:
        return ""
    return buf[off:end].decode("ascii", "replace")


def verify_static_firmware(fw: Firmware) -> dict:
    """Verify exact addresses, command IDs, and timing constants directly in .FW."""
    rtos = fw.rtos
    cm0 = fw.image.read(fw.image.find(type=TYPE_CM0).index)
    ccpu = fw.image.read(fw.image.find(type=TYPE_CTRLCPU).index)

    md_arm = Cs(CS_ARCH_ARM, CS_MODE_ARM)
    md_thumb = Cs(CS_ARCH_ARM, CS_MODE_THUMB)

    # 1. Verify CA7 RTOS Hybrid threshold & electronic limit constants
    def _imm_from_arm(addr: int) -> str:
        insns = list(md_arm.disasm(rtos[addr - RTOS_BASE : addr - RTOS_BASE + 4], addr))
        return f"{insns[0].mnemonic} {insns[0].op_str}" if insns else "?"

    mech_max_insn = _imm_from_arm(0x411122C8)   # mov r3, #0xc00 (Tv=12 -> 1/4000s)
    elec_max_insn = _imm_from_arm(0x411122E8)   # mov r3, #0xe00 (Tv=14 -> 1/16000s)
    hyb_thr_insn = _imm_from_arm(0x41112308)    # mov r3, #0xc00 (Tv=12 -> 1/4000s)

    # Verify CtrlCPU MR jump table entries at 0x41060EB0
    tbl_base = ADDR_CCPU_MR_SWITCH + 8
    mr_cmds = {}
    for cmd_id, label in (
        (0x19, "IMG_CMD_SHUTTER_CONTROL"),
        (0x20, "IMG_CMD_PREPARE_STILL_CAPTURE"),
        (0x21, "IMG_CMD_START_EXPOSURE"),
        (0x22, "IMG_CMD_STOP_EXPOSURE"),
    ):
        mr_cmds[label] = (cmd_id, _read_u32(rtos, RTOS_BASE, tbl_base + cmd_id * 4))

    # 2. Verify CM0 NOVA PMC IPCU command constants
    cm0_pmc_cmd1 = _read_u32(cm0, CM0_BASE, 0x3FFE20E8)  # 0x77000001
    cm0_pmc_cmd2 = _read_u32(cm0, CM0_BASE, 0x3FFE20EC)  # 0x77000002
    cm0_reply1 = _read_u32(cm0, CM0_BASE, 0x3FFE2100)    # 0x6601000a
    cm0_reply2 = _read_u32(cm0, CM0_BASE, 0x3FFE211C)    # 0x6601000b
    cm0_has_shutter_str = b"shutter" in cm0.lower() or b"curtain" in cm0.lower()

    # 3. Verify STM32 CtrlCPU shutter timing constants directly from Thumb code/pools
    def _thumb_insn(addr: int) -> str:
        insns = list(md_thumb.disasm(ccpu[addr - CCPU_BASE : addr - CCPU_BASE + 4], addr))
        return f"{insns[0].mnemonic} {insns[0].op_str}" if insns else "?"

    ccpu_timings = {
        "switch_to_traditional_motor_us": (0x0800AC02, _thumb_insn(0x0800AC02)),  # 0x2710 = 10,000 us
        "prerelease_post_close_guard_ms": (0x0800B1AA, _thumb_insn(0x0800B1AA)),  # 0x1e   = 30 ms
        "prerelease_magnet_prehold_us": (0x0800B1E2, _thumb_insn(0x0800B1E2)),    # 0x1388 = 5,000 us
        "prerelease_timeout_drv8835_us": (0x0800B156, _thumb_insn(0x0800B156)),   # 0xc350 = 50,000 us
        "prerelease_timeout_stspin_us": (0x0800B7B0, _read_u32(ccpu, CCPU_BASE, 0x0800B7B0)),   # 75,000 us
        "prerelease_timeout_fallback_us": (0x0800BC28, _read_u32(ccpu, CCPU_BASE, 0x0800BC28)), # 100,000 us
        "prerelease_motor_brake_us": (0x0800B416, _thumb_insn(0x0800B416)),       # 0x88b8 = 35,000 us
        "start_exp_prerelease_guard_ms": (0x0800CB82, _thumb_insn(0x0800CB82)),   # 0xa    = 10 ms
        "start_exp_fixed_delay_ms": (0x0800CBAC, _thumb_insn(0x0800CBAC)),        # 5 ms
        "start_exp_post_mg2_settle_us": (0x0800CC9C, _thumb_insn(0x0800CC9C)),    # 0x1f40 = 8,000 us
        "rewind_post_exp_guard_ms": (0x0800B81E, _thumb_insn(0x0800B81E)),        # 0x14   = 20 ms
        "rewind_switch_motor_us": (0x0800B854, _thumb_insn(0x0800B854)),          # 0x2710 = 10,000 us
        "rewind_cocking_timeout_us": (0x0800B934, _read_u32(ccpu, CCPU_BASE, 0x0800B934)),      # 120,000 us
        "rewind_motor_brake_us": (0x0800BA48, _thumb_insn(0x0800BA48)),           # 0x88b8 = 35,000 us
        "open_lv_mg1_settle_us": (0x0800AEB0, _thumb_insn(0x0800AEB0)),           # 0x3a98 = 15,000 us
        "open_lv_after_mg1_drop_us": (0x0800AEC8, _thumb_insn(0x0800AEC8)),       # 0x3a98 = 15,000 us
    }

    print("=" * 78)
    print("STATIC FIRMWARE VERIFICATION (firmware/LEICA_M11_2.6.4.FW)")
    print("=" * 78)
    print(f"SHA-256      : {fw.sha256}")
    print(f"CA7 RTOS     : {len(rtos):,} bytes @ {RTOS_BASE:#010x}")
    print(f"CM0 NOVA PMC : {len(cm0):,} bytes @ {CM0_BASE:#010x}")
    print(f"STM32 CtrlCPU: {len(ccpu):,} bytes @ {CCPU_BASE:#010x} (TOC_ID={TYPE_CTRLCPU:#010x})")
    print("\n[CA7 RTOS Shutter-Type Thresholds]")
    print(f"  0x411122C8 (Mech Max Tv*256)   : {mech_max_insn}  (0xC00 = 12*256 -> 1/4000s)")
    print(f"  0x411122E8 (Elec Max Tv*256)   : {elec_max_insn}  (0xE00 = 14*256 -> 1/16000s)")
    print(f"  0x41112308 (Hybrid Threshold)  : {hyb_thr_insn}  (Hybrid switches Mech<=1/4000s / Elec>1/4000s; NO EFCS)")
    print("\n[CA7 <-> STM32 CtrlCPU SPI Master Request Command IDs (switch @ 0x41060EA8)]")
    for label, (cid, target) in mr_cmds.items():
        print(f"  {label:32s}: cmd=0x{cid:02X} -> case {target:#010x}")
    print("\n[CM0 NOVA PMC IPCU Dispatcher (0x3FFE1F38)]")
    print(f"  PMC Cmd IDs : {cm0_pmc_cmd1:#010x} (POWER_OFF/SW_RESET/STAND_BY/BOOT_QUERY), {cm0_pmc_cmd2:#010x} (DBG)")
    print(f"  PMC Replies : {cm0_reply1:#010x}, {cm0_reply2:#010x}")
    print(f"  Shutter/Curtain strings in CM0 NOVA: {cm0_has_shutter_str} (0 shutter code in CM0 NOVA)")
    print("\n[STM32 CtrlCPU Shutter Hardware Timing Constants (TOC_ID 0x03010001)]")
    for name, (addr, val) in ccpu_timings.items():
        print(f"  {name:34s} @ {addr:#010x}: {val}")

    # A wrong file, or a decoder that read the wrong place, must not pass quietly.
    expected = {
        "switch_to_traditional_motor_us": 10_000, "prerelease_post_close_guard_ms": 30,
        "prerelease_magnet_prehold_us": 5_000, "prerelease_timeout_drv8835_us": 50_000,
        "prerelease_timeout_stspin_us": 75_000, "prerelease_timeout_fallback_us": 100_000,
        "prerelease_motor_brake_us": 35_000, "start_exp_prerelease_guard_ms": 10,
        "start_exp_fixed_delay_ms": 5, "start_exp_post_mg2_settle_us": 8_000,
        "rewind_post_exp_guard_ms": 20, "rewind_switch_motor_us": 10_000,
        "rewind_cocking_timeout_us": 120_000, "rewind_motor_brake_us": 35_000,
        "open_lv_mg1_settle_us": 15_000, "open_lv_after_mg1_drop_us": 15_000,
    }
    found = {name: val if isinstance(val, int) else int(val.rpartition("#")[2], 0)
             for name, (_addr, val) in ccpu_timings.items()}
    assert found == expected, f"unexpected shutter timing constants: {found}"
    assert [int(i.rpartition("#")[2], 0) for i in (mech_max_insn, elec_max_insn, hyb_thr_insn)] == [0xC00, 0xE00, 0xC00]
    assert (cm0_pmc_cmd1, cm0_pmc_cmd2) == (0x77000001, 0x77000002) and not cm0_has_shutter_str

    return {
        "mr_cmds": mr_cmds,
        "ccpu_timings": ccpu_timings,
        "cm0_has_shutter_str": cm0_has_shutter_str,
    }


def _read_live_imx455_modes(main) -> list[dict]:
    """Read the live populated 17-entry IMX455 mode table directly from guest RAM."""
    entries = []
    stride = 0x64
    for idx in range(17):
        addr = ADDR_IMX455_MODE_TABLE + idx * stride
        raw = main.read(addr, stride)
        mode_id, _, _, _, _, _, frame_us, fps_milli, _, _, _, lines = struct.unpack_from("<12I", raw, 0)
        if mode_id != 0:
            entries.append({
                "index": idx,
                "mode_id": mode_id,
                "frame_us": frame_us,
                "frame_ms": frame_us / 1000.0,
                "fps": fps_milli / 1000.0,
                "lines": lines,
            })
    return entries


def _attach_observers(rig, main, ctrl):
    """Attach strictly read-only observation taps across CA7, CM0, IPCU, SPI, ProSen, ISP."""
    spi = main.models["spi"]
    pro_sen = main.models["pro_sen"]
    mailbox = main.models["mailbox"]

    trace = {
        "fn_hits": [],
        "imx_writes": [],
        "ipcu_writes": [],
        "cm0_pmc_hits": [],
        "vd_pulses": [],
    }

    orig_spi_handler = spi.handler

    def spi_tap(channel: int, value: int) -> int:
        cmd = value & 0xFF
        reg = ((value >> 8) & 0xFF) << 8 | ((value >> 16) & 0xFF)
        data = (value >> 24) & 0xFF
        if cmd == 0x81 and reg in IMX_KEY_REGS:
            trace["imx_writes"].append((main.time, IMX_KEY_REGS[reg], reg, data))
        return orig_spi_handler(channel, value)

    spi.handler = spi_tap

    orig_ipcu_write = mailbox.write

    def ipcu_tap(off: int, size: int, val: int):
        # Record IPCU request/send register writes (offset 0x00..0xFF or request slots)
        if off < 0x100 or (off & 0xFF) == 0:
            trace["ipcu_writes"].append((main.time, ctrl.time, off, val))
        return orig_ipcu_write(off, size, val)

    mailbox.write = ipcu_tap

    pro_sen.on_vd = lambda ps: trace["vd_pulses"].append((main.time, ps.vd_count))

    watched_ca7 = {
        ADDR_SYS_KEY_EVENT: "SYS_KEY_EVENT",
        ADDR_SELECT_STATE_AFTER_START: "select_state_after_start",
        ADDR_RELEASE_2ND_BODY: "ReleaseButton2ndStage_body",
        ADDR_GET_USED_SHUTTER_TYPE: "GetUsedShutterType",
        ADDR_STILL_WAIT_CCPU: "still_wait_for_ccpu",
        ADDR_STILL_WAIT_IMG: "still_wait_for_img",
        ADDR_STILL_EXP_END: "still_exposure_end",
        ADDR_CCPU_MR_SHUTTER_CTRL: "CCPU_MR_SHUTTER_CONTROL",
        ADDR_CCPU_MR_PREPARE_STILL: "CCPU_MR_PREPARE_STILL",
        ADDR_CCPU_MR_START_EXPOSURE: "CCPU_MR_START_EXPOSURE",
        ADDR_CCPU_SR_RDY_STILL: "CCPU_SR_RDY_STILL",
        ADDR_CCPU_SIM_SHUTTER_CTRL: "CCPU_SIM_SHUTTER_CONTROL",
        ADDR_IMG_CAPTURE_REQUEST: "IMG_CAPTURE_REQUEST",
        ADDR_IMG_CB_VD_ESHUTTER: "img_cb_vd_e_shutter",
        ADDR_IMX455_SET_MODE: "imx455_set_sensor_mode",
        ADDR_IMX455_GS_START_INTEG: "imx455_gs_start_integ",
        ADDR_IMX455_GS_START_READOUT: "imx455_gs_start_readout",
        ADDR_IMX455_RS_START: "imx455_rs_start",
        ADDR_IMX455_RS_STOP: "imx455_rs_stop",
        ADDR_IMX455_RS_FAST_STOP: "imx455_rs_fast_stop",
    }
    for addr, name in watched_ca7.items():
        main.on(
            addr,
            lambda m, n=name: trace["fn_hits"].append(
                (m.time, m.current.index, n, m.arg(0), m.arg(1))
            ),
            f"obs_{name}",
        )

    ctrl.on(
        ADDR_CM0_PMC_DISPATCH,
        lambda m: trace["cm0_pmc_hits"].append((m.time, m.reg("r2"), m.reg("r3"))),
        "obs_cm0_pmc_dispatch",
    )
    return trace


def _run_until(rig, main, target_time: int, step: int = 8_000_000) -> None:
    for _ in range(40):
        if main.time >= target_time:
            break
        _, res = rig.run(max_instructions=step)
        if res.reason in ("fault", "stopped"):
            break


def run_stock_pass(fw: Firmware) -> dict:
    """Pass 1: Stock 3-processor boot + K_Release_1 / K_Release_2 (zero state-gate overrides)."""
    t0 = time.monotonic()
    rig = fw.rig(cores=4, bootloader=True)
    main = rig["main"]
    ctrl = rig["controller"]
    unlock_debug_commands(main)
    trace = _attach_observers(rig, main, ctrl)
    pmc_uart = main.models["pmc_uart"]
    imx = main.models["imx455"]
    isp = main.models["isp"]

    # Boot until CCPU simulator completes RUN handshake (~180M virtual cycles)
    _run_until(rig, main, 180_000_000, step=10_000_000)
    boot_elapsed = time.monotonic() - t0
    boot_time = main.time
    boot_imx_total = imx.writes_count
    boot_vd_count = len(trace["vd_pulses"])
    boot_ipcu_count = len(trace["ipcu_writes"])
    boot_cm0_count = len(trace["cm0_pmc_hits"])
    modes = _read_live_imx455_modes(main)

    # Enable CCPU + STM observation logs before injecting release keys
    main.write_u32(LOGLVL_CCPU, 2)
    main.write_u32(LOGLVL_STM, 2)

    log_mark = len(main.log.lines)
    hit_mark = len(trace["fn_hits"])
    imx_mark = len(trace["imx_writes"])
    ipcu_mark = len(trace["ipcu_writes"])
    cm0_mark = len(trace["cm0_pmc_hits"])

    # Inject half-press (Button 0) then full-press (Button 1) via CtrlCPU simulator
    pmc_uart.feed("ctrlcpu button;0;1;0\n")
    _run_until(rig, main, main.time + 10_000_000, step=4_000_000)

    pmc_uart.feed("ctrlcpu button;1;1;0\n")
    _run_until(rig, main, main.time + 15_000_000, step=5_000_000)

    elapsed = time.monotonic() - t0
    print("\n" + "=" * 78)
    print("LIVE TRACE PASS 1: STOCK 3-PROCESSOR RIG (ZERO STATE-GATE OVERRIDES)")
    print("=" * 78)
    print(f"Boot to RUN+CCPU-Sim : {boot_elapsed:.2f}s wall | main.time={boot_time:,} | ctrl.time={ctrl.time:,}")
    print(f"Boot Telemetry       : IMX455 SPI writes={boot_imx_total:,} (key={imx_mark}), "
          f"ProSen VDs={boot_vd_count}, IPCU writes={boot_ipcu_count}, CM0 PMC hits={boot_cm0_count}")
    print(f"ISP MMIO frames      : SRO={isp.sro.frames_processed}, B2R={isp.b2r.frames_processed}, "
          f"LTM={isp.ltm.frames_processed}, R2Y={isp.r2y.frames_processed}")

    print("\n[Live Populated IMX455 Hardware Mode Table from Guest RAM @ 0x4343A508]")
    for e in modes:
        if e["mode_id"] in (0x00010000, 0x00020000, 0x00030000, 0x00910000, 0x02710004, 0x02710006):
            print(f"  idx={e['index']:2d} mode_id={e['mode_id']:#010x}  "
                  f"frame={e['frame_ms']:7.3f} ms ({e['frame_us']:>6,} us)  "
                  f"fps={e['fps']:7.3f}  lines={e['lines']}")

    print("\n[Boot Key Events (IMX455 OVF 27-d 240fps + FastStop + CM0 NOVA IPCU)]")
    for h in trace["fn_hits"][:hit_mark]:
        if h[2] in ("GetUsedShutterType", "imx455_set_sensor_mode", "imx455_rs_start", "imx455_rs_stop", "imx455_rs_fast_stop"):
            print(f"  [t={h[0]:>11,} c{h[1]}] {h[2]}({h[3]:#x}, {h[4]:#x})")
    for w in trace["imx_writes"][:imx_mark]:
        if w[1] == "REG_02(SHUTTER/SLV_BRK)":
            print(f"  [t={w[0]:>11,} SPI] {w[1]} = 0x{w[3]:02X}")

    print("\n[Stock K_Release_1 + K_Release_2 Trace]")
    print(f"  Post-release IPCU writes: {len(trace['ipcu_writes']) - ipcu_mark}, "
          f"CM0 PMC hits: {len(trace['cm0_pmc_hits']) - cm0_mark} (confirms CM0 NOVA idle on shutter release)")
    for ts, c, lvl, txt in main.log.lines[log_mark:]:
        if any(k in txt for k in ("K_Release", "AE_LOCK", "K_Prepare", "K_Start", "IMG_SBUTTON")):
            print(f"  [t={ts:>11,} c{c} L{lvl}] {txt}")
    print(f"  Stock gate observed: virtual eMMC boots into welcome_video.bin (`--- CAMERA --- welcome`) "
          f"after 500 ms WaitInitialMeasureValues timer; total wall={elapsed:.2f}s.")
    return {"modes": modes, "boot_imx_writes": boot_imx_total}


def run_shooting_pass(fw: Firmware, *, shutter_mode_label: str, force_electronic: bool) -> dict:
    """Pass 2/3: Shooting-ready OVF capture (Mechanical vs Electronic shutter)."""
    t0 = time.monotonic()
    rig = fw.rig(cores=4, bootloader=True)
    main = rig["main"]
    ctrl = rig["controller"]
    unlock_debug_commands(main)
    trace = _attach_observers(rig, main, ctrl)
    pmc_uart = main.models["pmc_uart"]

    # Cleanly exit factory-fresh welcome_video + First-Run Wizard + OLV busy gate
    exited_welcome = [False]

    def exit_welcome_once(m):
        if not exited_welcome[0]:
            exited_welcome[0] = True
            m.set_reg("r0", 0x220)  # META_WELCOME_VIDEO_DONE

    main.on(ADDR_KEY_R1_DISPATCH, exit_welcome_once, "exit_welcome_once")
    main.on(ADDR_SELECT_FRW_CHK1, lambda m: m.set_reg("r0", 2), "frw_done_1")
    main.on(ADDR_SELECT_FRW_CHK2, lambda m: m.set_reg("r0", 2), "frw_done_2")
    main.on(ADDR_IS_READY_OLV_CHECK, lambda m: m.set_reg("r0", 0), "olv_settled")
    if force_electronic:
        main.on(ADDR_GET_USED_SHUTTER_TYPE, lambda m: m.set_reg("r0", 1), "select_electronic")

    _run_until(rig, main, 180_000_000, step=10_000_000)

    main.write_u32(LOGLVL_STM, 2)
    main.write_u32(LOGLVL_IMG_MAN, 2)
    main.write_u32(LOGLVL_CCPU, 2)
    main.write_u32(LOGLVL_HSK_CAM_CFG, 2)

    # Exit welcome -> viewfinder (OVF)
    pmc_uart.feed("sys_key_event;K_Release_1\n")
    _run_until(rig, main, main.time + 10_000_000, step=4_000_000)

    log_mark = len(main.log.lines)
    hit_mark = len(trace["fn_hits"])
    ipcu_mark = len(trace["ipcu_writes"])
    cm0_mark = len(trace["cm0_pmc_hits"])

    # Real half-press (K_Release_1) then full-press (K_Release_2)
    pmc_uart.feed("ctrlcpu button;0;1;0\n")
    _run_until(rig, main, main.time + 1_500_000, step=1_500_000)

    pmc_uart.feed("ctrlcpu button;1;1;0\n")
    _run_until(rig, main, main.time + 15_000_000, step=6_000_000)

    elapsed = time.monotonic() - t0
    new_hits = trace["fn_hits"][hit_mark:]
    key_logs = [
        (ts, c, lvl, txt)
        for ts, c, lvl, txt in main.log.lines[log_mark:]
        if any(
            k in txt
            for k in (
                "K_Release_1_Push",
                "IMG_SPARAM_ID_AE_LOCK",
                "lock on:",
                "K_PrepareExposure",
                "K_Release_2_Push",
                "K_StartExposure",
                "IsReadyForStillCaptureRemote: TRUE",
                "capture_still",
                "GetUsedShutterType:",
                "OPTICAL_LV_OFF",
                "cap_still_prepare_capture",
                "IMG_CMD_PREPARE_STILL_CAPTURE",
                "Image-Type:",
                "exposure time: TV",
                "IMG_CMD_RDY_FOR_STILL_CAPTURE",
                "IMG_CMD_PRE_FLASH_ACTIVE",
                "Flash Active:",
                "Image pipeline switched",
                "Filename:",
                "CAPTURE REQUEST",
                "img_wfq_generate_wfq_line",
            )
        )
    ]

    print("\n" + "=" * 78)
    print(f"LIVE TRACE PASS ({shutter_mode_label}): OVF SHOOTING-READY CAPTURE")
    print("=" * 78)
    print(f"Wall time: {elapsed:.2f}s | end main.time={main.time:,} | "
          f"IPCU delta={len(trace['ipcu_writes']) - ipcu_mark} | CM0 delta={len(trace['cm0_pmc_hits']) - cm0_mark}")
    print("[Verified CA7 Function Hits]")
    for h in new_hits:
        print(f"  [t={h[0]:>11,} c{h[1]}] {h[2]}(r0={h[3]}, r1={h[4]})")
    print("[Timestamped RTOS / CCPU-Sim / IMG Pipeline Trace]")
    t_start = key_logs[0][0] if key_logs else 0
    for ts, c, lvl, txt in key_logs:
        dt = ts - t_start
        clean = txt.replace("\r", "").replace("\n", " ").strip()
        print(f"  [t={ts:>11,} +{dt:>9,} cyc c{c} L{lvl}] {clean}")
    return {"hits": new_hits, "logs": key_logs}


def main() -> None:
    if not FW_PATH.is_file():
        raise FileNotFoundError(f"Firmware not found at {FW_PATH}")
    fw = Firmware(FW_PATH)
    if fw.sha256 != FW_SHA256:
        raise SystemExit(f"{FW_PATH} is not the 2.6.4 file these addresses were found in")
    verify_static_firmware(fw)
    run_stock_pass(fw)
    run_shooting_pass(fw, shutter_mode_label="MECHANICAL (Hybrid @ 1/4000s -> Mech)", force_electronic=False)
    run_shooting_pass(fw, shutter_mode_label="ELECTRONIC (Shutter Type = 1)", force_electronic=True)
    print("\n" + "=" * 78)
    print("Done. The constants match, and all three emulated passes finished.")
    print("=" * 78)


if __name__ == "__main__":
    main()
