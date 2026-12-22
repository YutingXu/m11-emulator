# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Command line: ``m11lab info|unpack|hwmap|recipe|sensors|boot|ui [FIRMWARE.FW]``."""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import traceback
from pathlib import Path

from . import __version__, devicetree
from .firmware import Firmware
from .menu import unlock_debug_commands


def _recipe_slug(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


def cmd_info(args) -> int:
    fw = Firmware(args.firmware, verify=False)
    h = fw.header
    print(f"file      {fw.path.name}  ({fw.path.stat().st_size:,} bytes)")
    print(f"sha256    {fw.sha256}")
    print(f"profile   {fw.profile.name if fw.profile else 'unknown (not in PROFILES)'}")
    print(f"label     {h.label}   bundle {h.bundle_version_text}   type {h.bundle_type}   device {h.device_id:#x}")
    bad = fw.image.verify()
    table_ok = fw.image.table_md5_ok()
    print(f"checks    payload MD5 ok, table MD5 {'ok' if table_ok else 'BAD'}, "
          f"{len(fw.image.entries) - len(bad)}/{len(fw.image.entries)} component MD5s ok")
    print()
    print(f"{'#':>3} {'type':>10} {'size':>10}  name")
    for e in fw.image.entries:
        if args.all or e.type != 0x02033001:
            print(f"{e.index:>3} {e.type:#010x} {e.size:>10,}  {e.label}")
    hidden = sum(e.type == 0x02033001 for e in fw.image.entries)
    if hidden and not args.all:
        print(f"    ({hidden} lens shading tables hidden; use --all)")
    return 1 if (bad or not table_ok) else 0


def cmd_unpack(args) -> int:
    """Unpack every component into ``args.output`` (prefer a gitignored path such as ``work/``)."""
    fw = Firmware(args.firmware)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    try:
        for e in fw.image.entries:
            name = e.name or e.role.split(" (")[0].replace(" ", "_").replace("/", "_") or f"type_{e.type:08x}"
            target = out / f"{e.index:02d}_{name.replace('/', '__')[:120]}"
            target.write_bytes(fw.image.read(e))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)  # a cut-off component would look complete
        raise
    print(f"wrote {len(fw.image.entries)} components to {out}")
    return 0


def cmd_hwmap(args) -> int:
    fw = Firmware(args.firmware)
    root = fw.device_tree()

    def clean(text: str) -> str:
        return "".join(ch if ch.isprintable() else "?" for ch in text)

    print("model     ", clean(", ".join(root.text("model"))))
    print("compatible", clean(", ".join(root.text("compatible"))))
    print()
    for r in devicetree.regions(root):
        if args.all or r.status in ("okay", "ok", "enabled"):
            print(clean(f"{r.base:#011x} +{r.size:#9x}  {r.status:8}  {r.path:44} {r.compatible}"))
    return 0


def _load_script(path: str):
    spec = importlib.util.spec_from_file_location("m11lab_user_script", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Python script from {path!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    if not callable(getattr(module, "setup", None)):
        raise ValueError(f"script {path!r} must define a callable setup(machine, firmware)")
    return module


def cmd_boot(args) -> int:
    if args.cores is not None and not (1 <= args.cores <= 4):
        raise ValueError(f"--cores must be between 1 and 4, got {args.cores}")
    if args.instructions < 0:
        raise ValueError(f"--instructions must be >= 0, got {args.instructions}")
    for flag, val in (
        ("--top", args.top),
        ("--console", args.console),
        ("--log-lines", args.log_lines),
        ("--trace", args.trace),
        ("--log", args.log),
    ):
        if val < 0:
            raise ValueError(f"{flag} must be >= 0, got {val}")

    for cmd in args.debug_cmd or []:
        if not cmd.isascii():
            raise ValueError(f"--debug-cmd must be plain ASCII, got {cmd!r}")

    script = _load_script(args.script) if args.script else None
    fw = Firmware(args.firmware)
    if fw.profile is None:
        print("warning: m11lab does not know this firmware version, so its load addresses are guesses "
              "and scripts written for 2.6.4 will not work", file=sys.stderr)
    if args.controller:
        rig = fw.rig(cores=args.cores, bootloader=args.bootloader)
        machines = rig.machines
        machine = rig["main"]
    else:
        rig = None
        machine = fw.machine(cores=args.cores, bootloader=args.bootloader)
        machines = [machine]
    for m in machines:
        if args.trace:
            m.trace(args.trace)
        m.auto_answer = args.auto_answer
    if script is not None:
        script.setup(machine, fw)
        if rig and hasattr(script, "setup_controller"):
            script.setup_controller(rig["controller"], fw)
    if machine.log:
        machine.log.echo = args.follow
    pending_cmds: list[str] = list(args.debug_cmd or [])
    pmc_uart = None
    if args.debug_cmd or args.uart_console:
        pmc_uart = machine.models.get("pmc_uart")
        if pmc_uart:
            enable_addr = fw.profile.uart_printer_enable if fw.profile else 0
            if pending_cmds and fw.profile:
                unlock_debug_commands(machine)
            next_cmd_time = [0]
            seen = [0, False]                 # log lines already searched, and whether RUN was in them

            def running() -> bool:
                if not seen[1] and machine.log:
                    new = machine.log.lines[seen[0]:]
                    seen[0] += len(new)
                    seen[1] = any("Go to RUN received" in line[3] for line in new)
                return seen[1]

            def _console_ticker(m):
                if args.uart_console and enable_addr and m.read(enable_addr + 1, 1) == b"\x01":
                    if m.read(enable_addr, 1) == b"\x00":
                        m.write(enable_addr, b"\x01")
                # The firmware registers most of its commands late in boot, and loses the first byte of
                # anything sent before then, so wait until it is running. Then space the commands out.
                if pending_cmds and running() and not pmc_uart.rx[0]:
                    if m.time >= next_cmd_time[0]:
                        cmd = pending_cmds.pop(0)
                        pmc_uart.feed(cmd.rstrip("\r\n") + "\n")
                        next_cmd_time[0] = m.time + 2_000_000
            machine.add_ticker(_console_ticker)
        elif pending_cmds:
            print(
                f"warning: no PMC UART model attached; {len(pending_cmds)} --debug-cmd command(s) ignored",
                file=sys.stderr,
            )
            pending_cmds.clear()
    if rig:
        if args.follow:
            uarts = rig["controller"].models.get("uarts")
            if uarts:
                uarts.on_line = lambda line: line.strip() and print(f"[controller serial] {line}", flush=True)
        stopped, result = rig.run(max_instructions=args.instructions)
        print(f"stopped:  {stopped.name}: {result.reason}  {result.detail}")
        mailbox = machine.models.get("mailbox")
        if mailbox:
            print(f"mailbox messages: {len(mailbox.sent)}")
            for box, source, dest, data in mailbox.sent[:args.top]:
                words = " ".join(f"{word:#x}" for word in data)
                print(f"   mailbox {box}  from interface bits {source:#06x} to {dest:#06x}:  {words}")
        for m in machines:
            print(f"=== {m.name} ===")
            if m.name in rig.held:
                print("never started: the controller did not release it")
                continue
            _report(m, rig.results.get(m.name), args)
    else:
        result = machine.run_all(machine.entry, max_instructions=args.instructions)
        print(f"stopped:  {result.reason}  {result.detail}")
        _report(machine, result, args)
    if pending_cmds:
        print(
            f"warning: {len(pending_cmds)} --debug-cmd command(s) not sent before boot ended "
            f"(they wait for the firmware to finish booting; try --controller --bootloader "
            f"--instructions 60000000): {pending_cmds!r}",
            file=sys.stderr,
        )
    elif args.debug_cmd and pmc_uart and pmc_uart.rx[0]:
        print("warning: the firmware had not read the last --debug-cmd when the run ended; "
              "try more --instructions", file=sys.stderr)
    return 1 if result.reason == "fault" else 0


def _report(machine, result, args) -> None:
    if result and result.reason in ("fault", "stopped"):
        core = machine.cores[result.core]
        print(f"core {core.index} registers:")
        print(machine.describe(core))
        if core.history:
            print("   last code blocks: " + " ".join(f"{a:#x}" for a in core.history))
    executed = sum(core.executed for core in machine.cores)
    if result and result.reason == "fault":
        print("note: the time slice that faulted is not included in the counts below")
    print(f"executed: {executed:,} instructions across {len(machine.cores)} core(s); "
          f"machine time {machine.time:,} ({machine.skipped_time:,} of it idle time skipped)")
    for core in machine.cores:
        top = ", ".join(f"{pc:#010x} x{n}" for pc, n in core.samples.most_common(3))
        state = f"handler depth {core.handler_depth}" if core.micro else f"mode {core.reg('cpsr') & 0x1f:#04x}"
        print(f"   core {core.index}: pc {core.pc:#010x}  {state}  "
              f"interrupts {core.interrupts_taken}  sampled {top}")
    gic, timers, scs = (machine.models.get(name) for name in ("gic", "timers", "scs"))
    if scs and scs.raised:
        print("exceptions taken: " + ", ".join(
            f"{'tick' if n == 15 else f'interrupt {n - 16}' if n >= 16 else f'#{n}'} x{count}"
            for n, count in sorted(scs.raised.items())))
    if gic and gic.raised:
        print("interrupts taken: " + ", ".join(f"#{irq} x{n}" for irq, n in sorted(gic.raised.items())))
    if timers and any(timers.underflows):
        print("timer periods elapsed: " + ", ".join(f"channel {i} x{n}" for i, n in enumerate(timers.underflows) if n))
    report = machine.io_report()
    print(f"hardware touched: {len(report)} regions")
    for name, count, first_pc in report[:args.top]:
        print(f"   {count:>9,}  {name:36} first from pc {first_pc:#010x}")
    if machine.supervisor_calls:
        total = sum(machine.supervisor_calls.values())
        print(f"supervisor calls handed to the firmware: {total:,} ({len(machine.supervisor_calls)} distinct)")
        for (number, code), n in machine.supervisor_calls.most_common(8):
            print(f"   svc #{number}  r12={code:#010x}  x{n}")
    if machine.skipped_sysreg:
        print("system-register accesses the emulated CPU refused (skipped):")
        for (pc, name), n in machine.skipped_sysreg.most_common(12):
            print(f"   pc {pc:#010x}  {name}  x{n}")
    if machine.assumptions:
        print(f"made-up answers for unmodelled registers ({len(machine.assumptions)}), in order:")
        for (address, block), value in machine.assumptions.items():
            print(f"   {address:#010x} reads {value:#010x} from code near {block << 8:#010x}   "
                  f"{machine.bus.lookup(address)[1]}")
    if machine.log and machine.log.lines and not args.follow and args.log_lines > 0:
        lines = machine.log.text.splitlines()
        print(f"--- firmware log: {len(lines)} lines, last {min(len(lines), args.log_lines)} ---")
        print("\n".join(lines[-args.log_lines:]))
    if args.console > 0:
        for device in machine.bus.devices:
            text = getattr(device, "text", "")
            if text:
                print(f"--- output on {device.name} ---")
                print(text[-args.console:])
    if args.log > 0:
        print(f"first {args.log} accesses:")
        for a in machine.bus.log[:args.log]:
            print(f"   pc {a.pc:#010x}  {'W' if a.write else 'R'}{a.size}  {a.address:#010x} "
                  f"{'<-' if a.write else '->'} {a.value:#x}  {a.device}")


def cmd_recipe(args) -> int:
    from .lut import BUILTIN_RECIPES, FilmRecipe, preset_lut

    if args.action == "list":
        print("Built-in film recipes:")
        for r in BUILTIN_RECIPES:
            slug = _recipe_slug(r.name)
            print(f"  {slug:22s}  base={r.base_sim:15s}  HL={r.highlight_tone:+.1f}  "
                  f"SH={r.shadow_tone:+.1f}  WB=({r.wb_shift_r:+d}R,{r.wb_shift_b:+d}B)  "
                  f"CC={r.color_chrome:.2f}  CCB={r.color_chrome_blue:.2f}  "
                  f"Grain={r.grain:.2f}/{r.grain_size}")
        print("\nBuilt-in film simulations (base_sim):")
        sims = (
            "identity", "warm_classic", "cool_cinema", "silver_mono",
            "vivid", "teal_cinema", "muted_slide", "street_print",
            "amber_print", "true_color", "vivid_slide", "soft_slide", "flat_cinema",
            "bleach_bypass", "fine_mono", "fine_mono_r", "fine_mono_ye", "fine_mono_g", "standard_slide",
        )
        print("  " + ", ".join(sims))
        return 0

    if args.action == "create":
        if not (2 <= args.size <= 65):
            raise ValueError(f"--size must be between 2 and 65, got {args.size}")
        try:
            rcp = FilmRecipe(
                name=args.name,
                base_sim=args.base,
                highlight_tone=args.hl,
                shadow_tone=args.sh,
                color=args.color,
                wb_shift_r=args.wb_r,
                wb_shift_b=args.wb_b,
                color_chrome=args.cc,
                color_chrome_blue=args.ccb,
                grain=args.grain,
                grain_size=args.grain_size,
            )
            cube = rcp.compile_lut(size=args.size) if args.cube else None
            if cube is None:
                preset_lut(rcp.base_sim, size=2)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        out = Path(args.output)
        rcp.save(out)
        print(f"Wrote film recipe {rcp.name!r} -> {out}")
        if cube is not None:
            cube_out = Path(args.cube)
            cube_out.parent.mkdir(parents=True, exist_ok=True)
            cube.save(cube_out)
            print(f"Exported {args.size}^3 .cube LUT -> {cube_out}")
        return 0

    if args.action == "export":
        if not (2 <= args.size <= 65):
            raise ValueError(f"--size must be between 2 and 65, got {args.size}")
        src = args.source
        try:
            if Path(src).is_file():
                rcp = FilmRecipe.load(src)
                cube = rcp.compile_lut(size=args.size)
            else:
                key = _recipe_slug(src)
                by_slug = {_recipe_slug(r.name): r for r in BUILTIN_RECIPES}
                if key in by_slug:
                    cube = by_slug[key].compile_lut(size=args.size)
                else:
                    cube = preset_lut(key, size=args.size)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cube.save(out_path)
        print(f"Exported {cube.title!r} ({args.size}^3 3D LUT) -> {out_path}")
        return 0

    raise ValueError(f"unknown recipe action: {args.action}")


def cmd_sensors(args) -> int:
    import json
    from .sensor import list_sensor_modes

    modes = list_sensor_modes(camera=args.camera)
    if args.json:
        payload = [
            {
                "key": m.key,
                "camera": m.camera,
                "sensor_name": m.sensor_name,
                "width": m.width,
                "height": m.height,
                "megapixels": round(m.megapixels, 2),
                "fps": m.fps,
                "bit_depth": m.bit_depth,
                "cfa": m.cfa,
                "readout_ms": m.readout_ms,
                "has_pdaf": m.has_pdaf,
                "focus_methods": list(m.focus_methods),
                "firmware_mode_id": m.firmware_mode_id,
                "firmware_mode_name": m.firmware_mode_name,
                "firmware_verified": m.firmware_verified,
                "description": m.description,
            }
            for m in modes
        ]
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"{'mode':24s} {'cam':4s} {'output':11s} {'fps':>6s} {'bits':>4s} "
        f"{'cfa':4s} {'readout':>9s} {'pdaf':4s} {'fw':3s}  description"
    )
    for m in modes:
        dims = f"{m.width}x{m.height}"
        fw_tag = "yes" if m.firmware_verified else "ref"
        pdaf_tag = "yes" if m.has_pdaf else "no"
        print(
            f"{m.key:24s} {m.camera:4s} {dims:11s} {m.fps:6.1f} {m.bit_depth:4d} "
            f"{m.cfa:4s} {m.readout_ms:7.2f}ms {pdaf_tag:4s} {fw_tag:3s}  {m.description}"
        )
    return 0


def cmd_ui(args) -> int:
    import threading
    import webbrowser
    from .webui import M11WebServer

    host = args.host.strip()
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"warning: binding non-localhost interface {host!r}; "
            f"m11lab ui has no authentication and is intended for local use only",
            file=sys.stderr,
        )

    server = M11WebServer(
        host=host,
        port=args.port,
        firmware_path=args.firmware,
        sensor_mode=args.sensor_mode,
        out_dir=args.out_dir,
    )
    mode_label = f"live firmware ({Path(args.firmware).name})" if args.firmware else "instant synthetic"
    print(f"m11-emulator web UI ({mode_label}) -> {server.url}", flush=True)
    print(f"Captures output: {Path(args.out_dir).resolve()}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    open_timer = None
    if not args.no_open:
        open_timer = threading.Timer(0.25, lambda: webbrowser.open(server.url))
        open_timer.daemon = True
        open_timer.start()

    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nStopping m11-emulator web UI...", flush=True)
    finally:
        if open_timer is not None:
            open_timer.cancel()
        server.stop()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="m11lab", description=__doc__)
    ap.add_argument("--version", action="version", version=f"m11lab {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("info", help="verify a .FW file and list its components")
    p.add_argument("firmware"); p.add_argument("--all", action="store_true"); p.set_defaults(fn=cmd_info)
    p = sub.add_parser("unpack", help="write every component to a new directory (prefer a gitignored path such as work/)")
    p.add_argument("firmware"); p.add_argument("output"); p.set_defaults(fn=cmd_unpack)
    p = sub.add_parser("hwmap", help="hardware map from the firmware's device tree")
    p.add_argument("firmware"); p.add_argument("--all", action="store_true"); p.set_defaults(fn=cmd_hwmap)
    p = sub.add_parser("recipe", help="list, create, or export film recipes & .cube LUTs")
    rsub = p.add_subparsers(dest="action", required=True)
    rp = rsub.add_parser("list", help="list built-in film recipes and film simulations")
    rp.set_defaults(fn=cmd_recipe)
    rp = rsub.add_parser("create", help="create a JSON film recipe (and optional .cube LUT)")
    rp.add_argument("output", help="destination .json recipe path")
    rp.add_argument("--name", required=True, help="display name shown in Menu_Image_Properties")
    rp.add_argument("--base", default="muted_slide", help="base film simulation preset")
    rp.add_argument("--hl", type=float, default=0.0, help="Highlight Tone (-2..+4)")
    rp.add_argument("--sh", type=float, default=0.0, help="Shadow Tone (-2..+4)")
    rp.add_argument("--color", type=float, default=0.0, help="Color/Saturation offset (-4..+4)")
    rp.add_argument("--wb-r", type=int, default=0, help="White Balance Red shift (-9..+9)")
    rp.add_argument("--wb-b", type=int, default=0, help="White Balance Blue shift (-9..+9)")
    rp.add_argument("--cc", type=float, default=0.0, help="Color Chrome strength (0..1)")
    rp.add_argument("--ccb", type=float, default=0.0, help="Color Chrome FX Blue strength (0..1)")
    rp.add_argument("--grain", type=float, default=0.0, help="Film Grain strength (0..1)")
    rp.add_argument("--grain-size", choices=("small", "large"), default="small")
    rp.add_argument("--cube", help="optional path to also export compiled .cube LUT")
    rp.add_argument("--size", type=int, default=17, help="3D LUT grid size (default 17)")
    rp.set_defaults(fn=cmd_recipe)
    rp = rsub.add_parser("export", help="compile a recipe JSON, built-in recipe, or film sim to .cube")
    rp.add_argument("source", help="recipe .json path, built-in recipe slug, or film sim preset")
    rp.add_argument("output", help="destination .cube LUT path")
    rp.add_argument("--size", type=int, default=17, help="3D LUT grid size (default 17)")
    rp.set_defaults(fn=cmd_recipe)
    p = sub.add_parser("sensors", help="list verified Leica M11 and Q2M sensor readout modes")
    p.add_argument("--camera", choices=("M11", "Q2M"), default=None,
                   help="filter sensor modes by camera model")
    p.add_argument("--json", action="store_true", help="output sensor modes as JSON")
    p.set_defaults(fn=cmd_sensors)
    p = sub.add_parser("boot", help="run the main RTOS from reset and report what it touches")
    p.add_argument("firmware")
    p.add_argument("--instructions", type=int, default=20_000_000)
    p.add_argument("--cores", type=int, default=None,
                   help="number of main cores (1..4; default 3, or 4 with --bootloader; "
                        "2.6.4 does not finish starting with fewer than 3)")
    p.add_argument("--controller", action="store_true",
                   help="also run the boot/power controller program; it starts the main cores")
    p.add_argument("--bootloader", action="store_true",
                   help="start the main cores at the bootloader (0x40000000) instead of jumping straight to the RTOS")
    p.add_argument("--console", type=int, default=4000, help="characters of device output to show")
    p.add_argument("--debug-cmd", action="append", default=[],
                   help="debug command to send once the firmware has booted, e.g. help; repeatable "
                        "(needs --controller --bootloader --instructions 60000000)")
    p.add_argument("--uart-console", action="store_true",
                   help="enable the RTOS SimpleUart log printer on PMC UART (0x1de00000)")
    p.add_argument("--script", help="Python file with setup(machine, firmware) to add devices and hooks")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--follow", action="store_true", help="print firmware log lines as they happen")
    p.add_argument("--log-lines", type=int, default=60, help="firmware log lines to show at the end")
    p.add_argument("--auto-answer", action="store_true",
                   help="when a core is stuck polling one unmodelled register, try values until it moves on")
    p.add_argument("--trace", type=int, default=0, help="remember the last N code blocks per core (slower)")
    p.add_argument("--log", type=int, default=0, help="also print the first N hardware accesses")
    p.set_defaults(fn=cmd_boot)
    p = sub.add_parser("ui", help="launch the interactive Leica M11 Local Web UI")
    p.add_argument("firmware", nargs="?", default=None,
                   help="optional .FW firmware path for Live Firmware Mode (omit for Instant Synthetic Mode)")
    p.add_argument("--host", default="127.0.0.1",
                   help="bind address (default: 127.0.0.1 localhost-only)")
    p.add_argument("--port", type=int, default=8711,
                   help="TCP port to listen on (default: 8711; 0 for ephemeral)")
    p.add_argument("--sensor-mode", default="M11_LV_60FPS",
                   help="initial Leica M11 / Q2M sensor readout mode (default: M11_LV_60FPS)")
    p.add_argument("--out-dir", default="work/ui_captures",
                   help="directory for captured PNG and DNG files (default: work/ui_captures)")
    p.add_argument("--no-open", action="store_true",
                   help="do not automatically open the Web UI in the default browser")
    p.set_defaults(fn=cmd_ui)
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")  # firmware text may not fit the terminal's encoding
    try:
        code = args.fn(args)
        sys.stdout.flush()  # notice a closed pipe here, not while Python exits
        return code
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 141
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (ValueError, TypeError, OSError, KeyError) as error:
        script = getattr(args, "script", None)
        if script and any(frame.filename == script for frame in traceback.extract_tb(error.__traceback__)):
            traceback.print_exc()  # a mistake in the user's script: show where it is
            return 1
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"error: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
