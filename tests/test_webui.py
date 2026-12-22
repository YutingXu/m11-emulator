# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Unit and integration tests for the Leica M11 Local Web UI (m11lab.webui)."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import math
import os
import random
import socket
import struct
import tempfile
import time
import unittest
import zlib
from unittest import mock
from pathlib import Path

from m11lab import _simd
from m11lab.dng import (
    TAG_DNG_VERSION,
    TAG_IMAGE_DESCRIPTION,
    TAG_MAKE,
    TAG_MODEL,
    read_dng_tags,
)
from m11lab.soc import encode_png
from m11lab.webui import (
    DEFAULT_HOST,
    FILM_SIMULATIONS,
    MAX_JSON_BODY_BYTES,
    RECIPE_CATALOG,
    M11CameraSession,
    M11WebServer,
    decode_png_to_rgba,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
FW_PATH = Path("firmware/LEICA_M11_2.6.4.FW")


class _HttpTestMixin:
    server: M11WebServer

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        host, port = self.server.server_address[:2]
        conn = http.client.HTTPConnection(host, port, timeout=60.0)
        try:
            req_headers = dict(headers or {})
            if body is not None and "Content-Length" not in req_headers:
                req_headers["Content-Length"] = str(len(body))
            conn.request(method, path, body=body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, data
        finally:
            conn.close()

    def _post_json(self, path: str, payload: object) -> tuple[int, dict[str, str], dict]:
        raw = json.dumps(payload).encode("utf-8")
        status, headers, body = self._request(
            "POST",
            path,
            body=raw,
            headers={"Content-Type": "application/json"},
        )
        return status, headers, json.loads(body.decode("utf-8"))


class TestM11WebUiSynthetic(_HttpTestMixin, unittest.TestCase):
    """End-to-end tests of M11WebServer in Instant Synthetic Mode (zero firmware needed)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="m11_webui_test_")
        self.out_dir = Path(self._tmp.name) / "captures"
        self.server = M11WebServer(
            host=DEFAULT_HOST,
            port=0,
            out_dir=self.out_dir,
        )
        self.server.start_background()

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    def test_index_html_security_and_structure(self) -> None:
        status, headers, body = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("content-type", ""))
        self.assertEqual(headers.get("x-frame-options"), "DENY")
        self.assertEqual(headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(headers.get("cross-origin-resource-policy"), "same-origin")
        self.assertEqual(headers.get("referrer-policy"), "no-referrer")

        csp = headers.get("content-security-policy", "")
        self.assertIn("script-src 'nonce-", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertIn("object-src 'none'", csp)

        # Fresh CSP nonce on every request
        _, headers2, _ = self._request("GET", "/")
        self.assertNotEqual(csp, headers2.get("content-security-policy", ""))

        html = body.decode("utf-8")
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn('<meta name="color-scheme" content="light dark">', html)
        self.assertIn('id="viewfinderCanvas"', html)
        self.assertIn("/api/frame.raw", html)
        self.assertIn("putImageData", html)
        self.assertIn('id="fw-screen-bar"', html)
        self.assertIn('id="photo-upload"', html)
        self.assertEqual(html.count("<h1"), 1)
        # Zero unsafe DOM sinks or inline event handlers
        for forbidden in ("innerHTML", "outerHTML", "document.write", "eval(", "onclick=", "onchange="):
            self.assertNotIn(forbidden, html)
        self.assertNotIn("__APP_", html)
        self.assertNotIn("__CSP_NONCE__", html)

    def test_initial_state_and_frame_endpoints(self) -> None:
        status, headers, body = self._request("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers.get("content-type", ""))
        state = json.loads(body.decode("utf-8"))

        self.assertEqual(state["mode"], "synthetic")
        self.assertFalse(state["firmware"]["loaded"])
        self.assertEqual(state["sensor_mode"]["key"], "M11_LV_60FPS")
        self.assertGreaterEqual(len(state["sensor_modes"]), 14)
        self.assertEqual(len(state["film"]["simulations"]), len(FILM_SIMULATIONS))
        self.assertEqual(len(state["film"]["recipes"]), len(RECIPE_CATALOG))
        self.assertIn("simd", state["telemetry"])
        self.assertIn("isp", state["telemetry"])

        # Lazy PNG check: _ensure_rendered() must NOT eagerly encode PNGs
        self.assertIsNone(self.server.session._cached_hud_png)
        self.assertIsNone(self.server.session._cached_clean_png)

        # Zero-compression raw RGBA Canvas endpoint (/api/frame.raw)
        st_r, hdr_r, raw_hud = self._request("GET", "/api/frame.raw")
        self.assertEqual(st_r, 200)
        self.assertEqual(hdr_r.get("content-type"), "application/octet-stream")
        magic, rw, rh, rseq = struct.unpack("<4sIII", raw_hud[:16])
        self.assertEqual(magic, b"M11R")
        self.assertEqual(rw, state["viewfinder"]["width"])
        self.assertEqual(rh, state["viewfinder"]["height"])
        self.assertEqual(rseq, state["frame_seq"])
        self.assertEqual(len(raw_hud), 16 + rw * rh * 4)
        self.assertEqual(hdr_r.get("x-frame-width"), str(rw))
        self.assertEqual(hdr_r.get("x-frame-height"), str(rh))
        etag_raw = hdr_r.get("etag", "")
        self.assertEqual(etag_raw, f'"{state["instance"]}-seq-{rseq}"')
        # PNG cache must STILL be empty after serving /api/frame.raw
        self.assertIsNone(self.server.session._cached_hud_png)

        # Clean raw frame differs from HUD raw frame
        st_rc, hdr_rc, raw_clean = self._request("GET", "/api/frame.raw?clean=1")
        self.assertEqual(st_rc, 200)
        self.assertEqual(len(raw_clean), 16 + rw * rh * 4)
        self.assertNotEqual(raw_hud[16:], raw_clean[16:])
        self.assertEqual(hdr_rc.get("etag"), f'"{state["instance"]}-clean-seq-{rseq}"')

        # Conditional 304 Not Modified via If-None-Match and if_seq on /api/frame.raw
        st_304, hdr_304, body_304 = self._request("GET", "/api/frame.raw", headers={"If-None-Match": etag_raw})
        self.assertEqual(st_304, 304)
        self.assertEqual(body_304, b"")
        self.assertEqual(hdr_304.get("etag"), etag_raw)

        st_304q, _, body_304q = self._request("GET", f"/api/frame.raw?if_seq={rseq}")
        self.assertEqual(st_304q, 304)
        self.assertEqual(body_304q, b"")

        # Conditional 304 on /api/frame skips lazy PNG encoding altogether
        st_304p, _, body_304p = self._request("GET", "/api/frame", headers={"If-None-Match": etag_raw})
        self.assertEqual(st_304p, 304)
        self.assertEqual(body_304p, b"")
        self.assertIsNone(self.server.session._cached_hud_png)

        # PNG fallback endpoint encodes lazily on demand
        st_f, hdr_f, png_hud = self._request("GET", "/api/frame")
        self.assertEqual(st_f, 200)
        self.assertEqual(hdr_f.get("content-type"), "image/png")
        self.assertTrue(png_hud.startswith(PNG_MAGIC))
        self.assertGreater(int(hdr_f.get("x-frame-seq", "0")), 0)
        self.assertEqual(hdr_f.get("etag"), etag_raw)
        self.assertIsNotNone(self.server.session._cached_hud_png)

        st_c, _, png_clean = self._request("GET", "/api/frame?clean=1")
        self.assertEqual(st_c, 200)
        self.assertTrue(png_clean.startswith(PNG_MAGIC))
        self.assertNotEqual(png_hud, png_clean)

        # Mutating state invalidates ETag and returns 200 with a higher frame_seq
        self._post_json("/api/control", {"film_sim": "vivid_slide"})
        self.assertIsNone(self.server.session._cached_hud_png)
        st_new, hdr_new, raw_new = self._request("GET", "/api/frame.raw", headers={"If-None-Match": etag_raw})
        self.assertEqual(st_new, 200)
        _, _, _, new_seq = struct.unpack("<4sIII", raw_new[:16])
        self.assertGreater(new_seq, rseq)
        self.assertNotEqual(hdr_new.get("etag"), etag_raw)

    def test_focus_ring_front_in_back_and_infinity(self) -> None:
        # Front-focused (focus closer than 2.0m subject)
        st, _, res_front = self._post_json("/api/control", {"focus_distance_m": 1.15, "f_number": 1.4})
        self.assertEqual(st, 200)
        self.assertTrue(res_front["ok"])
        self.assertEqual(res_front["state"]["focus"]["state"], "FRONT_FOCUSED")
        self.assertLess(res_front["state"]["focus"]["defocus_score"], 0.0)

        # In-focus (focus matches 2.0m subject)
        st, _, res_in = self._post_json("/api/control", {"focus_distance_m": 2.0})
        self.assertEqual(st, 200)
        self.assertEqual(res_in["state"]["focus"]["state"], "IN_FOCUS")

        # Back-focused (focus farther than 2.0m subject)
        st, _, res_back = self._post_json("/api/control", {"focus_distance_m": 4.8})
        self.assertEqual(st, 200)
        self.assertEqual(res_back["state"]["focus"]["state"], "BACK_FOCUSED")
        self.assertGreater(res_back["state"]["focus"]["defocus_score"], 0.0)

        # Infinity focus
        st, _, res_inf = self._post_json("/api/control", {"focus_infinity": True})
        self.assertEqual(st, 200)
        self.assertTrue(res_inf["state"]["optics"]["focus_infinity"])
        self.assertIsNone(res_inf["state"]["optics"]["focus_distance_m"])
        self.assertEqual(res_inf["state"]["focus"]["state"], "BACK_FOCUSED")

        # Relative delta and reset
        st, _, res_delta = self._post_json("/api/control", {"focus_delta_m": -1.0})
        self.assertEqual(st, 200)
        self.assertFalse(res_delta["state"]["optics"]["focus_infinity"])
        self.assertAlmostEqual(res_delta["state"]["optics"]["focus_distance_m"], 9.0, places=2)

        st, _, res_rst = self._post_json("/api/control", {"action": "reset"})
        self.assertEqual(st, 200)
        self.assertAlmostEqual(res_rst["state"]["optics"]["focus_distance_m"], 2.0, places=2)
        self.assertEqual(res_rst["state"]["focus"]["state"], "IN_FOCUS")

        # Also verify Synthetic Optical Chart scene mode front/in/back sweep
        st, _, res_syn = self._post_json("/api/control", {"scene_source": "synthetic", "focus_distance_m": 1.15})
        self.assertEqual(st, 200)
        self.assertEqual(res_syn["state"]["scene"]["source"], "synthetic")
        self.assertEqual(res_syn["state"]["focus"]["state"], "FRONT_FOCUSED")
        st, _, res_syn_in = self._post_json("/api/control", {"focus_distance_m": 2.0})
        self.assertEqual(st, 200)
        self.assertEqual(res_syn_in["state"]["focus"]["state"], "IN_FOCUS")

    def test_sensor_mode_q2m_mono_and_film_simulations(self) -> None:
        st, _, res_q2m = self._post_json("/api/control", {"sensor_mode": "Q2M_47MP_MONO"})
        self.assertEqual(st, 200)
        self.assertEqual(res_q2m["state"]["sensor_mode"]["key"], "Q2M_47MP_MONO")
        self.assertTrue(res_q2m["state"]["sensor_mode"]["is_monochrome"])
        self.assertEqual(res_q2m["state"]["sensor_mode"]["cfa"], "MONO")

        # Switch back to M11 60MP L-DNG and pick a film recipe + custom effects
        st, _, res_rcp = self._post_json(
            "/api/control",
            {
                "sensor_mode": "M11_60MP_LDNG",
                "film_sim": "recipe:soft_portrait",
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(res_rcp["state"]["sensor_mode"]["key"], "M11_60MP_LDNG")
        self.assertEqual(res_rcp["state"]["film"]["active_key"], "recipe:soft_portrait")
        self.assertTrue(res_rcp["state"]["film"]["is_recipe"])

        st, _, res_fx = self._post_json(
            "/api/control",
            {
                "film_sim": "silver_mono",
                "color_chrome": 0.6,
                "color_chrome_blue": 0.4,
                "grain": 0.35,
                "grain_size": "large",
                "contrast": 0.75,
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(res_fx["state"]["film"]["active_key"], "silver_mono")
        self.assertAlmostEqual(res_fx["state"]["film"]["color_chrome"], 0.6, places=2)
        self.assertAlmostEqual(res_fx["state"]["film"]["grain"], 0.35, places=2)
        self.assertEqual(res_fx["state"]["film"]["grain_size"], "large")

    def test_focus_assist_controls_buttons_and_touch(self) -> None:
        st, _, res = self._post_json(
            "/api/control",
            {
                "peaking_color": "yellow",
                "show_loupe": True,
                "loupe_zoom": 4,
                "use_dfd": True,
                "aperture": 2.8,
                "subject_distance_m": 2.5,
            },
        )
        self.assertEqual(st, 200)
        fa = res["state"]["focus_assist"]
        self.assertEqual(fa["peaking_color"], "yellow")
        self.assertEqual(fa["loupe_zoom"], 4)
        self.assertTrue(fa["use_dfd"])
        self.assertAlmostEqual(res["state"]["optics"]["f_number"], 2.8, places=2)
        self.assertAlmostEqual(res["state"]["optics"]["subject_distance_m"], 2.5, places=2)

        # Hardware buttons
        for btn in ("FN", "RIGHT", "LEFT", "UP", "DOWN", "CENTER", "PLAY", "MENU", "HALF_SHUTTER"):
            st, _, bres = self._post_json("/api/control", {"button": btn})
            self.assertEqual(st, 200)
            self.assertEqual(bres["state"]["last_button"]["name"], btn)

        # Touch tap outside portrait sets custom ROI; clear_touch_roi restores auto subject
        st, _, tres = self._post_json("/api/control", {"touch": {"x": 0.12, "y": 0.85, "normalized": True}})
        self.assertEqual(st, 200)
        self.assertEqual(tres["state"]["last_touch"]["count"], 1)
        self.assertIsNotNone(tres["state"]["focus_assist"]["custom_roi"])

        st, _, cres = self._post_json("/api/control", {"clear_touch_roi": True})
        self.assertEqual(st, 200)
        self.assertIsNone(cres["state"]["focus_assist"]["custom_roi"])

    def test_shutter_capture_png_and_dng_and_download(self) -> None:
        st, _, res = self._post_json(
            "/api/control",
            {
                "save_dng": True,
                "film_sim": "street_print",
                "action": "capture",
            },
        )
        self.assertEqual(st, 200)
        cap = res["capture"]
        self.assertTrue(cap["png_name"].endswith(".png"))
        self.assertIsNotNone(cap["dng_name"])
        self.assertTrue(cap["dng_name"].endswith(".DNG"))

        # Download PNG
        st_p, hdr_p, png_bytes = self._request("GET", cap["png_url"])
        self.assertEqual(st_p, 200)
        self.assertEqual(hdr_p.get("content-type"), "image/png")
        self.assertTrue(png_bytes.startswith(PNG_MAGIC))
        self.assertIn("attachment", hdr_p.get("content-disposition", ""))

        # Download DNG and verify valid Leica M11 CameraRaw DNG 1.4 tags
        st_d, hdr_d, dng_bytes = self._request("GET", cap["dng_url"])
        self.assertEqual(st_d, 200)
        self.assertEqual(dng_bytes[:4], b"II\x2a\x00")
        tags = read_dng_tags(dng_bytes)
        self.assertEqual(tags[TAG_MAKE], "Leica Camera AG")
        self.assertEqual(tags[TAG_MODEL], "LEICA M11")
        self.assertEqual(tags[TAG_DNG_VERSION], (1, 4, 0, 0))
        desc = json.loads(str(tags[TAG_IMAGE_DESCRIPTION]))
        self.assertEqual(desc["film_sim"], "street_print")

        # Also test SHUTTER button with save_dng=False
        st2, _, res2 = self._post_json("/api/control", {"save_dng": False, "button": "SHUTTER"})
        self.assertEqual(st2, 200)
        self.assertIsNone(res2["capture"]["dng_name"])
        self.assertEqual(res2["state"]["capture"]["count"], 2)

        # PLAY toggles on-LCD playback view and LEFT/RIGHT browse captured photos
        st_pb, _, res_pb = self._post_json("/api/control", {"button": "PLAY"})
        self.assertEqual(st_pb, 200)
        self.assertTrue(res_pb["state"]["playback_open"])
        self.assertEqual(res_pb["state"]["playback_index"], 0)
        st_next, _, res_next = self._post_json("/api/control", {"button": "RIGHT"})
        self.assertEqual(st_next, 200)
        self.assertEqual(res_next["state"]["playback_index"], 1)
        st_exit, _, res_exit = self._post_json("/api/control", {"button": "PLAY"})
        self.assertEqual(st_exit, 200)
        self.assertFalse(res_exit["state"]["playback_open"])

    def test_scene_upload_png_and_validation(self) -> None:

        # Upload a valid 64x48 PNG photo via POST /api/scene
        rgba = bytes((180, 120, 80, 255)) * (64 * 48)
        png = encode_png(64, 48, rgba)
        st, _, body = self._request(
            "POST",
            "/api/scene",
            body=png,
            headers={"Content-Type": "image/png", "X-Filename": "my_street_shot.png"},
        )
        self.assertEqual(st, 200)
        res = json.loads(body.decode("utf-8"))
        self.assertTrue(res["ok"])
        self.assertEqual(res["state"]["scene"]["source"], "uploaded")
        self.assertTrue(res["state"]["scene"]["has_uploaded_photo"])
        self.assertEqual(res["state"]["scene"]["uploaded_name"], "my_street_shot.png")

        # Reject invalid non-image upload cleanly with HTTP 400
        st_bad, _, body_bad = self._request(
            "POST",
            "/api/scene",
            body=b"not an image at all",
            headers={"Content-Type": "application/octet-stream"},
        )
        self.assertEqual(st_bad, 400)
        self.assertFalse(json.loads(body_bad.decode("utf-8"))["ok"])

    def test_path_traversal_and_symlink_rejection(self) -> None:
        # Place a sensitive file outside out_dir and a symlink inside out_dir pointing to it
        secret = Path(self._tmp.name) / "secret.png"
        secret.write_bytes(b"TOP_SECRET")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        link = self.out_dir / "escape.png"
        os.symlink(secret, link)

        for bad_path in (
            "/api/captures/../secret.png",
            "/api/captures/..%2fsecret.png",
            "/api/captures/%2e%2e%2fsecret.png",
            "/api/captures/..%5csecret.png",
            "/api/captures/sub/file.png",
            "/api/captures/.hidden.png",
            "/api/captures/not_allowed.txt",
            "/api/captures/L1000001_look.png%0a",
            "/api/captures/L1000001_look.png%0d",
        ):
            st, _, _ = self._request("GET", bad_path)
            self.assertIn(st, (400, 404), f"expected 400/404 for {bad_path}, got {st}")

        from m11lab.webui import _SAFE_CAPTURE_NAME_RE
        self.assertIsNone(_SAFE_CAPTURE_NAME_RE.match("L1000001_look.png\n"))
        self.assertIsNone(self.server.session.resolve_capture_path("L1000001_look.png\n"))

        # Symlink inside out_dir must NOT be served
        st_sym, _, _ = self._request("GET", "/api/captures/escape.png")
        self.assertEqual(st_sym, 404)

    def test_requests_from_other_sites_are_refused(self) -> None:
        port = self.server.server_address[1]
        body = b'{"action": "capture"}'
        js = {"Content-Type": "application/json"}
        refused = [
            {"Host": f"attacker.example:{port}"},  # DNS rebinding
            {"Origin": "http://attacker.example"},
            {"Origin": "null"},
            {"Origin": f"http://127.0.0.1:{port + 1}"},
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "same-site"},
        ]
        for headers in refused:
            with self.subTest(headers):
                st, _, _ = self._request("POST", "/api/control", body=body, headers={**js, **headers})
                self.assertEqual(st, 403)
        st, _, _ = self._request("GET", "/", headers={"Host": "attacker.example"})
        self.assertEqual(st, 403)
        st, _, _ = self._request("POST", "/api/control", body=body, headers={"Content-Type": "text/plain"})
        self.assertEqual(st, 415)
        self.assertFalse(self.out_dir.exists())

        for headers in ({"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"},
                        {"Host": f"localhost:{port}", "Origin": f"http://localhost:{port}"}):
            st, _, _ = self._request("POST", "/api/control", body=b"{}", headers={**js, **headers})
            self.assertEqual(st, 200)
        # Following a link from another site to the page itself is fine.
        st, _, _ = self._request("GET", "/", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st, 200)

    def test_restart_never_overwrites_earlier_shots(self) -> None:
        self.out_dir.mkdir(parents=True)
        (self.out_dir / "L1000007_vivid_slide.png").write_bytes(b"earlier")
        session = M11CameraSession(out_dir=self.out_dir, viewfinder_size=(160, 120))
        self.addCleanup(session.close)
        self.assertEqual(session.shot_counter, 1000007)
        # A file or link that appears later is skipped, not replaced or followed.
        victim = Path(self._tmp.name) / "victim"
        victim.write_bytes(b"precious")
        os.symlink(victim, self.out_dir / "L1000008_look.png")
        (self.out_dir / "L1000009.DNG").write_bytes(b"other")
        shot, png, dng = session._save_shot("look", b"png", b"dng")
        self.assertEqual((shot, png, dng), (1000010, "L1000010_look.png", "L1000010.DNG"))
        self.assertEqual(victim.read_bytes(), b"precious")
        self.assertEqual((self.out_dir / "L1000009.DNG").read_bytes(), b"other")
        self.assertFalse((self.out_dir / "L1000009_look.png").exists())

    def test_oversized_images_are_refused_cheaply(self) -> None:
        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        def png(width: int, height: int, pixels: bytes) -> bytes:
            return (PNG_MAGIC + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(pixels, 9)) + chunk(b"IEND", b""))

        with self.assertRaisesRegex(ValueError, "too large"):
            decode_png_to_rgba(png(60000, 60000, b""))
        with self.assertRaises(ValueError):
            decode_png_to_rgba(png(4, 4, b"")[:-20] + b"\0" * 20)
        # 4x4 pixels declared, 50 MB of data supplied: only the declared part is unpacked.
        self.assertEqual(decode_png_to_rgba(png(4, 4, bytes(50_000_000)))[:2], (4, 4))

    def test_focus_verdict_does_not_depend_on_viewfinder_size(self) -> None:
        verdicts = []
        # Pure Python never uses the large size, and would take most of a minute here.
        for size in ((480, 320), (960, 640) if _simd.available() else (240, 160)):
            session = M11CameraSession(out_dir=self.out_dir, viewfinder_size=size)
            self.addCleanup(session.close)
            found = []
            for metres in (1.15, 2.0, 4.8):
                state, _ = session.apply_control({"focus_distance_m": metres})
                found.append(state["focus"]["state"])
            verdicts.append(found)
        self.assertEqual(verdicts[0], ["FRONT_FOCUSED", "IN_FOCUS", "BACK_FOCUSED"])
        self.assertEqual(verdicts[0], verdicts[1])

    def test_menu_can_be_operated(self) -> None:
        def button(name: str) -> dict:
            return self._post_json("/api/control", {"button": name})[2]["state"]

        self.assertTrue(button("MENU")["synthetic_menu_open"])
        before = button("DOWN")
        after = button("RIGHT")  # second row is the aperture
        self.assertEqual((before["optics"]["f_number"], after["optics"]["f_number"]), (1.4, 2.0))
        self.assertEqual(after["film"]["active_key"], before["film"]["active_key"])
        self.assertEqual(button("LEFT")["optics"]["f_number"], 1.4)
        self.assertFalse(button("MENU")["synthetic_menu_open"])

    def test_look_previews_and_unexpected_requests(self) -> None:
        _, _, plain = self._request("GET", "/api/look?key=identity")
        st, headers, mono = self._request("GET", "/api/look?key=fine_mono")
        self.assertEqual((st, headers["content-type"]), (200, "image/png"))
        self.assertTrue(mono.startswith(PNG_MAGIC))
        self.assertNotEqual(plain, mono)
        self.assertEqual(self._request("GET", "/api/look?key=nope")[0], 404)
        with socket.create_connection(self.server.server_address[:2], timeout=30) as raw:
            raw.sendall(b"GET http://[/ HTTP/1.0\r\nHost: localhost\r\n\r\n")
            self.assertIn(b" 400 ", raw.makefile("rb").readline())
        js = {"Content-Type": "application/json"}
        nested = b'{"touch": ' + b"[" * 30000 + b"]" * 30000 + b"}"
        self.assertEqual(self._request("POST", "/api/control", body=nested, headers=js)[0], 400)
        huge = b'{"f_number": 1' + b"0" * 400 + b"}"
        self.assertEqual(self._request("POST", "/api/control", body=huge, headers=js)[0], 400)

    def test_malformed_and_adversarial_inputs_rejected_cleanly(self) -> None:
        # Malformed JSON
        st, _, _ = self._request("POST", "/api/control", body=b"{not json", headers={"Content-Type": "application/json"})
        self.assertEqual(st, 400)

        # Non-finite JSON constants (NaN / Infinity)
        for bad_raw in (b'{"focus_distance_m": NaN}', b'{"focus_distance_m": Infinity}', b'{"f_number": -Infinity}'):
            st, _, _ = self._request("POST", "/api/control", body=bad_raw, headers={"Content-Type": "application/json"})
            self.assertEqual(st, 400)

        # Non-object JSON
        st, _, _ = self._post_json("/api/control", [1, 2, 3])
        self.assertEqual(st, 400)

        # Oversized body (> 64 KiB)
        huge = b"{" + b" " * (MAX_JSON_BODY_BYTES + 16) + b"}"
        st, _, _ = self._request("POST", "/api/control", body=huge, headers={"Content-Type": "application/json"})
        self.assertEqual(st, 413)

        # Invalid field types / ranges / enums
        bad_payloads = [
            {"focus_distance_m": True},
            {"focus_distance_m": 1e99},
            {"focus_distance_m": -1.0},
            {"f_number": 0.0},
            {"sensor_mode": "NON_EXISTENT_SENSOR"},
            {"film_sim": "no_such_film_sim"},
            {"peaking_color": "ultraviolet"},
            {"loupe_zoom": 8},
            {"button": "SELF_DESTRUCT"},
            {"action": "format_emmc"},
            {"touch": {"x": 999999, "y": -5, "normalized": True}},
            {"touch": {"x": 0.5, "y": 0.5, "normalized": "false"}},
        ]
        for payload in bad_payloads:
            st, _, data = self._post_json("/api/control", payload)
            self.assertEqual(st, 400, f"expected 400 for {payload!r}, got {st}")
            self.assertFalse(data["ok"])

        # Atomic rollback check: valid field paired with invalid field must NOT partially mutate state
        _, _, before_body = self._request("GET", "/api/state")
        before = json.loads(before_body.decode("utf-8"))
        st_part, _, err_part = self._post_json(
            "/api/control",
            {"focus_distance_m": 1.1, "film_sim": "vivid_slide", "f_number": 0.0},
        )
        self.assertEqual(st_part, 400)
        self.assertFalse(err_part["ok"])
        _, _, after_body = self._request("GET", "/api/state")
        after = json.loads(after_body.decode("utf-8"))
        self.assertEqual(after["optics"]["focus_distance_m"], before["optics"]["focus_distance_m"])
        self.assertEqual(after["film"]["active_key"], before["film"]["active_key"])
        self.assertEqual(after["focus"]["state"], before["focus"]["state"])
        self.assertEqual(after["frame_seq"], before["frame_seq"])

        # Server must still be completely healthy after adversarial inputs
        st_ok, _, _ = self._request("GET", "/api/state")
        self.assertEqual(st_ok, 200)


class SubjectMaskTests(unittest.TestCase):
    def test_upload_mask_is_a_soft_ellipse(self):
        from m11lab.webui import _build_center_subject_mask
        for width, height in ((1, 1), (2, 3), (7, 5), (64, 48), (101, 97)):
            expected = bytearray()
            for y in range(height):
                for x in range(width):
                    d = math.hypot((x - 0.5 * width) / (0.32 * width), (y - 0.48 * height) / (0.38 * height))
                    t = min(1.0, max(0.0, (1.25 - d) / 0.53))
                    expected.append(round(255.0 * t * t * (3.0 - 2.0 * t)))
            mask = _build_center_subject_mask(width, height)
            self.assertEqual(len(mask), len(expected))
            self.assertLessEqual(max(abs(a - b) for a, b in zip(mask, expected)), 1, (width, height))


class FocusAdviceTests(unittest.TestCase):
    BACKGROUND = {"touch": {"x": 0.15, "y": 0.2, "normalized": True}}

    @staticmethod
    def photo() -> bytes:
        """A PNG with detail everywhere: grey blocks of random brightness."""
        rng = random.Random(3)
        rows = [b"".join(bytes([rng.randrange(30, 226)] * 3 + [255]) * 6 for _ in range(60)) * 6 for _ in range(40)]
        return encode_png(360, 240, b"".join(rows))

    def verdict(self, *steps: dict[str, object], photo: bool = False) -> str:
        with tempfile.TemporaryDirectory() as td:
            session = M11CameraSession(out_dir=td, viewfinder_size=(160, 120))
            if photo:
                session.set_uploaded_photo(self.photo())
            for step in steps:
                session.apply_control(step)
            return session.get_state()["focus"]["state"]

    def test_a_close_subject_is_not_taken_for_the_foreground(self) -> None:
        close = {"subject_distance_m": 0.8, "f_number": 1.4, "focus_distance_m": 1.1}
        self.assertEqual(self.verdict(close), "BACK_FOCUSED")
        self.assertNotIn(self.verdict(close, photo=True), ("FRONT_FOCUSED", "IN_FOCUS"))

    def test_planes_stay_on_their_own_sides_of_the_subject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            session = M11CameraSession(out_dir=td, viewfinder_size=(160, 120))
            for metres in (0.8, 2.0, 6.0):
                session.apply_control({"subject_distance_m": metres})
                optics = session.get_state()["optics"]
                self.assertLess(optics["foreground_distance_m"], metres)
                self.assertGreater(optics["background_distance_m"], metres)

    def test_sweeping_onto_the_subject_ends_in_focus(self) -> None:
        for start in (1.2, "inf"):
            self.assertEqual(self.verdict(
                {"use_dfd": True, "focus_distance_m": start}, {"focus_distance_m": 2.0}), "IN_FOCUS", start)

    def test_a_tap_elsewhere_forgets_the_sweep(self) -> None:
        sweep = [{"focus_distance_m": d} for d in (1.2, 1.5, 1.8, 2.0, 2.3, 2.7, 2.0)]
        self.assertNotEqual(self.verdict(
            {"use_dfd": True, "f_number": 1.4}, *sweep, self.BACKGROUND), "IN_FOCUS")

    def test_phase_detection_measures_the_tapped_plane(self) -> None:
        for photo in (False, True):
            for metres, expected in ((2.0, "FRONT_FOCUSED"), (6.0, "IN_FOCUS")):
                self.assertEqual(self.verdict(
                    {"use_pdaf": True, "f_number": 1.4}, self.BACKGROUND, {"focus_distance_m": metres}, photo=photo),
                    expected, (photo, metres))


class CoveredScreenTests(unittest.TestCase):
    def test_taps_on_a_menu_or_picture_do_not_move_the_focus_point(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            session = M11CameraSession(out_dir=td, viewfinder_size=(160, 120))
            tap = {"touch": {"x": 0.05, "y": 0.9, "normalized": True}}
            for button in ("MENU", "PLAY"):
                session.apply_control({"button": button})
                session.apply_control(tap)
                self.assertIsNone(session.custom_roi, button)
                session.apply_control({"button": button})
            session.apply_control(tap)
            self.assertIsNotNone(session.custom_roi)


class FirmwareButtonTests(unittest.TestCase):
    def test_camera_buttons_leave_the_firmware_in_live_view(self) -> None:
        """The firmware answers these keys by opening an empty playback screen."""
        with tempfile.TemporaryDirectory() as td:
            session = M11CameraSession(out_dir=td, viewfinder_size=(160, 120))
            sent: list[tuple[str, object]] = []
            with mock.patch.object(M11CameraSession, "is_firmware_mode", True), \
                    mock.patch.object(session, "_fw_send", side_effect=lambda *event: sent.append(event)):
                for button in ("UP", "DOWN", "LEFT", "RIGHT", "HALF_SHUTTER", "SHUTTER"):
                    session._handle_button(button)
                session.capture_shutter()
                self.assertEqual(sent, [])
                with mock.patch.object(session, "_is_firmware_menu_active", return_value=True):
                    session._handle_button("SHUTTER")
                self.assertEqual(sent, [("show_screen", "LV_Photo_info")])


class TestM11WebUiCli(unittest.TestCase):
    """CLI argument parsing and validation checks for `m11lab ui`."""

    def test_cli_ui_invalid_port_and_sensor_mode_return_exit_2(self) -> None:
        from m11lab import cli

        rc_port = cli.main(["ui", "--port", "99999", "--no-open"])
        self.assertEqual(rc_port, 2)

        rc_mode = cli.main(["ui", "--sensor-mode", "INVALID_MODE", "--no-open"])
        self.assertEqual(rc_mode, 2)

        rc_missing_fw = cli.main(["ui", "/nonexistent/M11.FW", "--port", "0", "--no-open"])
        self.assertEqual(rc_missing_fw, 2)

    def test_startup_problems_return_exit_2(self) -> None:
        from m11lab import cli

        with tempfile.TemporaryDirectory() as tmp, socket.socket() as busy:
            not_firmware = Path(tmp) / "bad.FW"
            not_firmware.write_bytes(b"not firmware" * 100)
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            for argv in (
                ["ui", str(not_firmware), "--port", "0"],
                ["ui", "--port", "0", "--out-dir", str(not_firmware)],
                ["ui", "--port", str(busy.getsockname()[1])],
            ):
                with self.subTest(argv), contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(cli.main([*argv, "--no-open"]), 2)
                    self.assertTrue(err.getvalue().startswith("error: "))
        self.assertIn("already in use", err.getvalue())

    def test_ipv6_loopback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                server = M11WebServer(host="::1", port=0, out_dir=tmp)
            except OSError:
                self.skipTest("no IPv6 loopback here")
            self.addCleanup(server.stop)
            self.assertTrue(server.url.startswith("http://[::1]:"))
            self.assertTrue(server.accepts_host(f"[::1]:{server.server_address[1]}"))


@unittest.skipUnless(FW_PATH.is_file(), "firmware/LEICA_M11_2.6.4.FW not present")
class TestM11WebUiLiveFirmware(_HttpTestMixin, unittest.TestCase):
    """Smoke test of Live Firmware Mode background worker startup, control, and clean shutdown."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="m11_webui_fw_")
        self.server = M11WebServer(
            host=DEFAULT_HOST,
            port=0,
            firmware_path=FW_PATH,
            out_dir=Path(self._tmp.name) / "captures",
        )
        self.server.start_background()

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    def test_live_firmware_boot_telemetry_and_controls(self) -> None:
        deadline = time.monotonic() + 15.0
        state = None
        while time.monotonic() < deadline:
            st, _, body = self._request("GET", "/api/state")
            self.assertEqual(st, 200)
            state = json.loads(body.decode("utf-8"))
            if state["firmware"]["boot_stage"] == "running" and state["telemetry"]["firmware_hw"].get("executed_instructions", 0) > 0:
                break
            time.sleep(0.15)
        assert state is not None
        self.assertEqual(state["mode"], "firmware")
        self.assertEqual(state["firmware"]["name"], FW_PATH.name)
        self.assertEqual(state["firmware"]["boot_stage"], "running")
        self.assertEqual(state["viewfinder"]["width"], 1080)
        self.assertEqual(state["viewfinder"]["height"], 720)
        self.assertGreater(state["telemetry"]["firmware_hw"]["executed_instructions"], 0)
        self.assertIn("emulation_mips", state["telemetry"]["firmware_hw"])
        isp = state["telemetry"]["isp"]
        self.assertTrue(isp["attached"])
        self.assertEqual(isp["source"], "isp_mmio")
        for block_key in ("sro", "b2r", "ltm", "r2y", "imx455"):
            self.assertIn(block_key, isp["blocks"])

        # Send Leica screen switch + touch tap + MENU button into live firmware worker
        st, _, res = self._post_json(
            "/api/control",
            {"screen": "Menu_Main", "touch": {"x": 0.5, "y": 0.5, "normalized": True}},
        )
        self.assertEqual(st, 200)
        self.assertTrue(res["ok"])

        st_btn, _, res_btn = self._post_json("/api/control", {"button": "MENU"})
        self.assertEqual(st_btn, 200)
        self.assertTrue(res_btn["ok"])

        # Verify native 1080x720 raw RGBA Canvas frame endpoint & 304 ETag
        st_r, hdr_r, raw_fw = self._request("GET", "/api/frame.raw")
        self.assertEqual(st_r, 200)
        self.assertEqual(hdr_r.get("content-type"), "application/octet-stream")
        magic, rw, rh, rseq = struct.unpack("<4sIII", raw_fw[:16])
        self.assertEqual(magic, b"M11R")
        self.assertEqual((rw, rh), (1080, 720))
        self.assertEqual(len(raw_fw), 16 + 1080 * 720 * 4)
        self.assertGreater(rseq, 0)

        st_f, _, png = self._request("GET", "/api/frame")
        self.assertEqual(st_f, 200)
        self.assertTrue(png.startswith(PNG_MAGIC))
        # Verify native 1080x720 PNG IHDR dimensions
        ihdr_w, ihdr_h = struct.unpack(">II", png[16:24])
        self.assertEqual((ihdr_w, ihdr_h), (1080, 720))

    def test_the_film_style_menu_follows_the_page_and_back(self) -> None:
        session = self.server.session

        def wait(what: str, check: object) -> None:
            deadline = time.monotonic() + 60.0
            while not check():
                self.assertLess(time.monotonic(), deadline, f"gave up waiting: {what}")
                session.get_state()                          # an unwatched emulator pauses
                time.sleep(0.05)

        wait("live view", lambda: session._fw_active_screen_id == 43)
        session.apply_control({"film_sim": "true_color", "contrast": 0.5, "grain": 0.4})
        session.apply_control({"screen": "Menu_Image_Properties"})
        wait("Film style menu", lambda: session._fw_active_screen_id == 35)
        session.apply_control({"button": "DOWN"})            # to Contrast, which the menu shows as 0
        session.apply_control({"button": "RIGHT"})
        wait("contrast to go up", lambda: session.contrast == 1.0)
        self.assertEqual((session.film_sim_key, session.grain), ("true_color", 0.4))
        session.apply_control({"button": "UP"})
        session.apply_control({"button": "RIGHT"})
        wait("the next look", lambda: session.film_sim_key != "true_color")


if __name__ == "__main__":
    unittest.main()
