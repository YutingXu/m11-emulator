# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Live View Subject Detection + Front/Back-Focus Help HUD demo.

Run with::

    .venv/bin/python experiments/focus_assist_demo.py

Demonstrates all three complementary optical focus estimators on physically
simulated Leica M11 Live View frames (50mm f/1.4 Summilux-M, subject at 2.0m,
foreground at 1.0m, background at 6.0m):
1. Single-frame Manual-Focus M11 cues (LoCA chromatic fringe + foreground vs
   subject vs background depth-plane balance).
2. Single-frame Dual-Pixel / Split-Aperture PDAF 1D ZNCC disparity.
3. Multi-frame Focus-Ring DFD sweep (1.2m -> 1.6m -> 2.0m -> 2.8m -> 2.0m).

Writes three visual Leica-style Live View HUD PNGs to ``work/``:
- ``work/focus_assist_front.png``    (FRONT_FOCUSED — turn ring FAR)
- ``work/focus_assist_in_focus.png`` (IN_FOCUS — green lock + red peaking + 2x loupe)
- ``work/focus_assist_back.png``     (BACK_FOCUSED — turn ring NEAR)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from m11lab.focus import FocusAssistant, FocusState, render_focus_hud
from m11lab.sensor import LensOptics, SensorSimulator
from m11lab.soc import encode_png


def run_demo(out_dir: Path, *, width: int = 900, height: int = 600) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    optics = LensOptics(focal_mm=50.0, f_number=1.4, focus_distance_m=2.0, loca_strength=0.65)
    sim = SensorSimulator(mode="M11_LV_60FPS", optics=optics)

    scenarios = [
        ("front", 1.30, FocusState.FRONT_FOCUSED, "focus_assist_front.png"),
        ("in_focus", 2.00, FocusState.IN_FOCUS, "focus_assist_in_focus.png"),
        ("back", 4.50, FocusState.BACK_FOCUSED, "focus_assist_back.png"),
    ]

    outputs: dict[str, Path] = {}
    print("=== Leica M11 50mm f/1.4 Focus Assist Demo (Subject @ 2.0m) ===", flush=True)
    for tag, dist_m, expected_state, filename in scenarios:
        frame = sim.render_scene_rgba(
            width=width,
            height=height,
            focus_distance_m=dist_m,
            subject_distance_m=2.0,
            foreground_distance_m=1.0,
            background_distance_m=6.0,
            include_pdaf=True,
        )

        # 1) Standard manual-focus M11 single-frame analysis (LoCA + depth-plane)
        mf_assist = FocusAssistant()
        mf_res = mf_assist.analyze(frame.rgba, frame.width, frame.height)

        # 2) PDAF + LoCA + depth-plane fused analysis
        fused_assist = FocusAssistant()
        fused_res = fused_assist.analyze_simulated_frame(frame, use_pdaf=True)

        assert mf_res.state == expected_state, f"{tag} MF expected {expected_state}, got {mf_res.state}"
        assert fused_res.state == expected_state, f"{tag} fused expected {expected_state}, got {fused_res.state}"

        badge = f"M11 60MP LV  F/1.4  {dist_m:.1f}M"
        hud_rgba = render_focus_hud(
            frame.rgba,
            frame.width,
            frame.height,
            mf_res,
            peaking_color="red",
            peaking_threshold=46,
            sensor_mode_label=badge,
            loupe_zoom=2,
            loupe_size=176,
            show_loupe=True,
        )
        out_path = out_dir / filename
        out_path.write_bytes(encode_png(frame.width, frame.height, bytes(hud_rgba)))
        outputs[tag] = out_path

        subj_desc = (
            f"{mf_res.subject.kind}@{mf_res.subject.target_point}"
            if mf_res.subject is not None
            else "center-roi"
        )
        print(
            f"  [{tag:8s}] focus={dist_m:.2f}m  CoC={frame.subject_coc_px:+5.1f}px  "
            f"MF={mf_res.state.value:13s} ({mf_res.defocus_score:+.2f}, {mf_res.method})  "
            f"FUSED={fused_res.state.value:13s} ({fused_res.defocus_score:+.2f})  "
            f"subj={subj_desc}  -> {out_path}",
            flush=True,
        )

    # 3) Multi-frame Focus-Ring DFD sweep demonstration (Q2M Monochrome — no LoCA, no PDAF!)
    print("\n=== Q2M Monochrome Focus-Ring DFD Sweep (1.2m -> 1.6m -> 2.0m -> 2.8m -> 2.0m) ===", flush=True)
    q2m_sim = SensorSimulator(mode="Q2M_LV_60FPS", optics=optics)
    dfd_assist = FocusAssistant()
    for step_d in (1.2, 1.6, 2.0, 2.8, 2.0):
        qfr = q2m_sim.render_scene_rgba(320, 220, focus_distance_m=step_d, include_pdaf=False)
        res = dfd_assist.analyze(
            qfr.rgba, qfr.width, qfr.height,
            focus_position=step_d,
            use_pdaf=False, use_dfd=True, use_loca=False, use_depth_plane=False,
        )
        print(
            f"  ring={step_d:.1f}m  sharp={res.sharpness:6.1f}  "
            f"state={res.state.value:13s}  score={res.defocus_score:+.2f}  ({res.guidance})",
            flush=True,
        )

    return outputs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="work", help="output directory for HUD PNGs (default: work)")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--height", type=int, default=600)
    args = ap.parse_args(argv)
    run_demo(Path(args.out_dir), width=args.width, height=args.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
