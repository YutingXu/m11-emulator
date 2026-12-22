# Web interface

```sh
m11lab ui [firmware] [options]
```

| Option | Effect |
|---|---|
| `--host ADDRESS` | Where to listen (default `127.0.0.1`, this computer only) |
| `--port N` | Port to listen on (default `8711`; `0` picks a free one) |
| `--sensor-mode MODE` | Starting sensor mode; `m11lab sensors` lists them |
| `--out-dir FOLDER` | Where pictures are saved (default `work/ui_captures`) |
| `--no-open` | Don't open the browser |

## Network safety

The server has no login. Anyone who can reach it can use it, so keep the default
address on networks you don't trust. It refuses requests that come from other
websites. A photo you drop on the page is shrunk in the browser and sent only to
this server.

## With firmware

The emulator pauses after three seconds without a request, so it uses no processor
time while the page is closed or its tab is hidden. It carries on when you come
back.

## HTTP API

| Request | Purpose |
|---|---|
| `GET /api/state` | All settings and readings, as JSON |
| `GET /api/frame` | The current frame as PNG (`?clean=1` hides the overlays) |
| `GET /api/frame.raw` | The current frame as raw RGBA after a 16-byte header |
| `GET /api/look?key=vivid_slide` | The scene in one film look, as a small PNG |
| `GET /api/captures/<file>` | A saved PNG or DNG |
| `POST /api/control` | Change settings, as JSON |
| `POST /api/scene` | Use a JPEG or PNG as the scene |

The raw header is little-endian: the four characters `M11R`, then the width,
height and frame number as 32-bit integers.

For example, choose a look, focus at 1.5 m and take a picture:

```sh
curl -X POST http://127.0.0.1:8711/api/control -H 'Content-Type: application/json' \
  -d '{"film_sim": "amber_print", "focus_distance_m": 1.5, "action": "capture"}'
```

## Speed

The pixel work is in C, compiled the first time you use it. If there is no
compiler, or you set `M11LAB_DISABLE_SIMD=1`, the same work runs in Python. For
a 640 × 480 frame on an Apple Silicon Mac, median times were:

| Step | Python | C (NEON) |
|---|---:|---:|
| Convert NV12 to RGBA | 104 ms | 0.21 ms |
| Apply a 3D colour table | 76 ms | 0.72 ms |
| Convert to 14-bit raw | 78 ms | 0.20 ms |

On x86-64 it uses AVX2 when the processor has it.
