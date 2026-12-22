# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""Native C99 SIMD acceleration loader (ARM64 NEON / x86_64 AVX2 / scalar) with pure-Python fallback.

Compiles ``m11lab/_native/m11_simd.c`` on first use into a shared library named
after the SHA-256 of its source, using an atomic rename guarded by a module lock.
The library is cached in ``m11lab/_native/build/``. If the package directory is
read-only it goes to a cache directory that only the current user can write to,
and failing that to a private temporary directory that is removed at exit. A
library is never loaded from a location another user could have written to.

AVX2 code is only compiled in, and only loaded, when this CPU reports AVX2.
If the library cannot be built, one ``RuntimeWarning`` says so and every function
falls back to pure Python, which gives the same results far more slowly.

Set ``M11LAB_DISABLE_SIMD=1`` in the environment to force pure-Python fallback
(used for differential testing and benchmarking).
"""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import math
import os
import platform
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import uuid
import warnings
from pathlib import Path
from typing import Sequence

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"
_SRC_PATH = _NATIVE_DIR / "m11_simd.c"
_BUILD_DIR = _NATIVE_DIR / "build"

_LIB_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB: ctypes.CDLL | None = None
_LIB_PATH: str | None = None
_LIB_ARCH: str = "python"


def _simd_disabled_by_env() -> bool:
    val = os.environ.get("M11LAB_DISABLE_SIMD", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _shared_lib_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if os.name == "nt":
        return ".dll"
    return ".so"


def _find_compiler() -> str | None:
    env_cc = os.environ.get("CC")
    if env_cc:
        found = shutil.which(env_cc)
        if found:
            return found
    for cand in ("clang", "cc", "gcc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _user_cache_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "m11lab"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "m11lab"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base and os.path.isabs(base) else Path.home() / ".cache") / "m11lab"


def _only_we_can_write(path: Path, *, directory: bool) -> bool:
    """True if ``path`` is a real file or directory that no other user can replace or edit."""
    try:
        st = path.lstat()
    except OSError:
        return False
    if not (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)):
        return False
    if os.name == "nt":
        return True  # %LOCALAPPDATA% is private to the user by its ACL.
    return st.st_uid == os.geteuid() and not st.st_mode & 0o022


def _is_writable(path: Path) -> bool:
    probe = path / f".probe_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    try:
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


def _select_build_dir() -> Path:
    # The package directory is as trustworthy as the Python code we are running from it.
    try:
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        if _is_writable(_BUILD_DIR):
            return _BUILD_DIR
    except OSError:
        pass
    try:
        cache = _user_cache_dir()
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        if _only_we_can_write(cache, directory=True) and _is_writable(cache):
            return cache
    except (OSError, RuntimeError):  # RuntimeError: no home directory
        pass
    private = Path(tempfile.mkdtemp(prefix="m11lab_simd_"))  # created 0700
    atexit.register(shutil.rmtree, private, ignore_errors=True)
    return private


def _cpu_has_avx2() -> bool:
    """Whether this process can run AVX2 instructions (always False off x86-64)."""
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "hw.optional.avx2_0"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False, timeout=5,
            ).stdout
            return out.strip() == b"1"
        if os.name == "nt":
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.startswith("flags"):
                return "avx2" in line.split()
    except (OSError, AttributeError, subprocess.SubprocessError):
        pass
    return False


def _compile_library(target: Path, *, avx2: bool) -> str | None:
    """Build the library at ``target``. Return ``None`` on success, else the reason it failed."""
    cc = _find_compiler()
    if cc is None:
        return "no C compiler (clang, cc or gcc) was found"
    tmp = target.with_name(f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}{target.suffix}")
    cmd = [cc, "-O3", "-shared", "-std=c99"]
    if avx2:
        cmd.append("-mavx2")
    if os.name != "nt":
        cmd.append("-fPIC")
    cmd += [str(_SRC_PATH), "-o", str(tmp)]
    if os.name != "nt":
        cmd.append("-lm")
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False, timeout=300,
        )
        if proc.returncode != 0:
            lines = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            detail = next((ln for ln in lines if "error" in ln.lower()), lines[-1] if lines else "")
            return f"{cc} exited with status {proc.returncode}: {detail[:200]}"
        if os.name != "nt":
            os.chmod(str(tmp), 0o755)  # with umask 002 the loader would refuse a group-writable file
        os.replace(str(tmp), str(target))
        return None
    except (OSError, subprocess.SubprocessError) as error:
        return f"{cc} could not be run: {error}"
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


class _CheckedInt(ctypes.c_int):
    """A C ``int`` argument that rejects values ctypes would silently truncate to 32 bits."""

    @classmethod
    def from_param(cls, value):
        value = int(value)
        if not -(1 << 31) <= value < (1 << 31):
            raise ValueError(f"{value} does not fit in a 32-bit integer")
        return ctypes.c_int(value)


def _configure_prototypes(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_int = ctypes.c_int
    c_i = _CheckedInt
    c_sz = ctypes.c_size_t
    c_u8 = ctypes.c_uint8
    c_u32 = ctypes.c_uint32
    c_f = ctypes.c_float
    c_d = ctypes.c_double
    c_pd = ctypes.POINTER(ctypes.c_double)
    c_pi = ctypes.POINTER(ctypes.c_int)
    c_psz = ctypes.POINTER(ctypes.c_size_t)
    c_pu64 = ctypes.POINTER(ctypes.c_uint64)
    c_pvp = ctypes.POINTER(ctypes.c_void_p)

    lib.m11_simd_arch.argtypes = []
    lib.m11_simd_arch.restype = ctypes.c_char_p

    lib.m11_simd_init.argtypes = []
    lib.m11_simd_init.restype = None

    lib.m11_free.argtypes = [c_vp]
    lib.m11_free.restype = None

    lib.m11_nv12_to_rgba.argtypes = [c_vp, c_sz, c_vp, c_sz, c_i, c_i, c_i, c_i, c_vp]
    lib.m11_nv12_to_rgba.restype = c_int

    lib.m11_rgba_to_nv12.argtypes = [c_vp, c_i, c_i, c_vp, c_vp]
    lib.m11_rgba_to_nv12.restype = c_int

    lib.m11_blend_osd_over_rgba.argtypes = [c_vp, c_vp, c_i, c_i, c_vp]
    lib.m11_blend_osd_over_rgba.restype = c_int

    lib.m11_apply_lut1d_rgba.argtypes = [c_vp, c_sz, c_vp, c_vp, c_vp, c_vp]
    lib.m11_apply_lut1d_rgba.restype = c_int

    lib.m11_apply_cube_lut_3d_rgba.argtypes = [
        c_vp, c_sz, c_vp, c_i, c_d, c_d, c_d, c_d, c_d, c_d, c_vp,
    ]
    lib.m11_apply_cube_lut_3d_rgba.restype = c_int

    lib.m11_apply_film_effects_rgba.argtypes = [
        c_vp, c_i, c_i, c_d, c_d, c_d, c_i, c_d, c_u32, c_vp,
    ]
    lib.m11_apply_film_effects_rgba.restype = c_int

    lib.m11_decode_jpeg_to_nv12.argtypes = [
        c_vp, c_sz, c_sz, c_pi, c_pi, c_pvp, c_psz, c_pvp, c_psz, ctypes.c_char_p, c_sz,
    ]
    lib.m11_decode_jpeg_to_nv12.restype = c_int

    lib.m11_rgba_to_bayer14_rggb.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_vp, c_vp]
    lib.m11_rgba_to_bayer14_rggb.restype = c_int

    lib.m11_bayer14_to_rgba_preview.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_vp, c_vp]
    lib.m11_bayer14_to_rgba_preview.restype = c_int

    lib.m11_r2y_process_rgba_to_nv12.argtypes = [
        c_vp, c_i, c_i, c_vp, c_vp, c_vp, c_d, c_vp, c_vp,
    ]
    lib.m11_r2y_process_rgba_to_nv12.restype = c_int

    lib.m11_sobel_focus_peaking_rgba.argtypes = [
        c_vp, c_i, c_i, c_i, c_u8, c_u8, c_u8, c_u8, c_vp,
    ]
    lib.m11_sobel_focus_peaking_rgba.restype = c_int

    lib.m11_sharpness_metrics_roi.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_pd, c_pd]
    lib.m11_sharpness_metrics_roi.restype = c_int

    lib.m11_integral_image_u32.argtypes = [c_vp, c_i, c_i, c_vp]
    lib.m11_integral_image_u32.restype = c_int

    lib.m11_ncc_disparity_1d.argtypes = [
        c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_pd, c_pd,
    ]
    lib.m11_ncc_disparity_1d.restype = c_int

    lib.m11_loca_fringe_metrics.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_pd, c_pd]
    lib.m11_loca_fringe_metrics.restype = c_int

    lib.m11_box_blur_separable_rgba.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.m11_box_blur_separable_rgba.restype = c_int

    lib.m11_rgba_to_luma.argtypes = [c_vp, c_i, c_i, c_vp]
    lib.m11_rgba_to_luma.restype = c_int

    lib.m11_rgba_to_monochrome.argtypes = [c_vp, c_i, c_i, c_vp]
    lib.m11_rgba_to_monochrome.restype = c_int

    lib.m11_rgba4444_to_rgba8888.argtypes = [c_vp, c_sz, c_i, c_i, c_i, c_vp, c_pu64]
    lib.m11_rgba4444_to_rgba8888.restype = c_int

    lib.m11_upscale_2x_rgba.argtypes = [c_vp, c_i, c_i, c_i, c_vp]
    lib.m11_upscale_2x_rgba.restype = c_int

    lib.m11_composite_masked_rgba.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_vp]
    lib.m11_composite_masked_rgba.restype = c_int

    lib.m11_composite_masked_luma.argtypes = [c_vp, c_vp, c_vp, ctypes.c_size_t, c_vp]
    lib.m11_composite_masked_luma.restype = c_int

    lib.m11_shift_luma_x.argtypes = [c_vp, c_i, c_i, c_d, c_vp]
    lib.m11_shift_luma_x.restype = c_int

    lib.m11_blend_3plane_depth_rgba.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_vp]
    lib.m11_blend_3plane_depth_rgba.restype = c_int

    lib.m11_downsample_rgba.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
    lib.m11_downsample_rgba.restype = c_int

    lib.m11_downsample_luma_skin.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i, c_vp, c_vp, c_pi]
    lib.m11_downsample_luma_skin.restype = c_int

    lib.m11_luma_variance_roi.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_pd]
    lib.m11_luma_variance_roi.restype = c_int

    lib.m11_frame_structure_metrics.argtypes = [c_vp, c_i, c_i, c_pd, c_pd]
    lib.m11_frame_structure_metrics.restype = c_int

    lib.m11_detect_face_candidates.argtypes = [
        c_vp, c_vp, c_vp, c_i, c_i, c_i, c_vp, c_vp, c_i, c_pi,
    ]
    lib.m11_detect_face_candidates.restype = c_int

    lib.m11_fill_rect_rgba.argtypes = [
        c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_u8, c_u8, c_u8, c_u8,
    ]
    lib.m11_fill_rect_rgba.restype = c_int

    lib.m11_draw_loupe_rgba.argtypes = [
        c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i,
    ]
    lib.m11_draw_loupe_rgba.restype = c_int

    lib.m11_lz_decompress.argtypes = [c_vp, c_sz, c_vp, c_sz]
    lib.m11_lz_decompress.restype = ctypes.c_int64

    lib.m11_code_hook.argtypes = [c_vp, ctypes.c_uint64, ctypes.c_uint32, c_vp]
    lib.m11_code_hook.restype = None


def _open_library() -> tuple[ctypes.CDLL, Path]:
    """Load the cached library, building it if it is missing or will not load."""
    digest = hashlib.sha256(_SRC_PATH.read_bytes()).hexdigest()[:16]
    avx2 = _cpu_has_avx2()
    tag = f"{sys.platform}_{platform.machine().lower()}{'_avx2' if avx2 else ''}"
    target = _select_build_dir() / f"libm11_simd_{tag}_{digest}{_shared_lib_ext()}"
    trusted = target.parent == _BUILD_DIR or _only_we_can_write(target, directory=False)
    if trusted and target.is_file():
        try:
            return ctypes.CDLL(str(target)), target
        except OSError:
            pass  # truncated or built for something else: replace it
    reason = _compile_library(target, avx2=avx2)
    if reason is not None:
        raise OSError(reason)
    return ctypes.CDLL(str(target)), target


def _load_library() -> ctypes.CDLL | None:
    global _LIB_LOADED, _LIB, _LIB_PATH, _LIB_ARCH
    if _LIB_LOADED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_LOADED:
            return _LIB
        try:
            lib, path = _open_library()
            _configure_prototypes(lib)
            lib.m11_simd_init()
            _LIB_ARCH = (lib.m11_simd_arch() or b"native").decode("ascii", "replace")
            _LIB_PATH = str(path)
            _LIB = lib
        except (OSError, AttributeError) as error:
            warnings.warn(
                f"m11lab is using its slow pure-Python code because the native library "
                f"is unavailable: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
        _LIB_LOADED = True
        return _LIB


def _get_lib() -> ctypes.CDLL | None:
    if _simd_disabled_by_env():
        return None
    return _load_library()


def available() -> bool:
    """Return True if the compiled native SIMD library is active and enabled."""
    return _get_lib() is not None


def backend_info() -> dict[str, object]:
    """Return status dict describing the active SIMD backend."""
    lib = _get_lib()
    if lib is None:
        return {"available": False, "arch": "python", "lib_path": None}
    return {"available": True, "arch": _LIB_ARCH, "lib_path": _LIB_PATH}


# ---- Zero-copy buffer helpers -----------------------------------------------

def _ro_ptr(buf: bytes | bytearray | memoryview) -> tuple[ctypes.c_void_p, object]:
    """Return ``(void_p, keepalive_owner)`` without copying ``bytes`` or ``bytearray``.

    ``ctypes.cast`` on an array makes a reference cycle, which would keep whole images alive
    until the garbage collector runs, so arrays use ``addressof``.
    """
    if isinstance(buf, bytes):
        if len(buf) == 0:
            return ctypes.c_void_p(0), buf
        # ctypes.c_char_p(bytes_obj) aliases PyBytes_AS_STRING without copying or NUL-truncating.
        cp = ctypes.c_char_p(buf)
        return ctypes.cast(cp, ctypes.c_void_p), (buf, cp)
    if isinstance(buf, bytearray):
        if len(buf) == 0:
            return ctypes.c_void_p(0), buf
        arr = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        return ctypes.c_void_p(ctypes.addressof(arr)), arr
    if isinstance(buf, memoryview):
        if buf.nbytes == 0:
            return ctypes.c_void_p(0), buf
        if buf.c_contiguous:
            mv = buf.cast("B")
            if not mv.readonly:
                arr = (ctypes.c_uint8 * len(mv)).from_buffer(mv)
                return ctypes.c_void_p(ctypes.addressof(arr)), arr
        raw = buf.tobytes()
        cp = ctypes.c_char_p(raw)
        return ctypes.cast(cp, ctypes.c_void_p), (raw, cp)
    raw = bytes(buf)
    cp = ctypes.c_char_p(raw)
    return ctypes.cast(cp, ctypes.c_void_p), (raw, cp)


def _rw_ptr(buf: bytearray) -> tuple[ctypes.c_void_p, object]:
    if len(buf) == 0:
        return ctypes.c_void_p(0), buf
    arr = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
    return ctypes.c_void_p(ctypes.addressof(arr)), arr


def _clamp_u8(v: int) -> int:
    return 0 if v < 0 else (255 if v > 255 else v)


# ---- 1. NV12 <-> RGBA8888 ---------------------------------------------------

def nv12_to_rgba_simd(
    y: bytes | bytearray,
    uv: bytes | bytearray,
    w: int,
    h: int,
    y_stride: int | None = None,
    uv_stride: int | None = None,
) -> bytearray:
    """Convert NV12 (BT.601 full-range) to RGBA8888 ``bytearray``."""
    if w < 0 or h < 0:
        raise ValueError(f"NV12 dimensions must be non-negative, got {w}x{h}")
    min_uv_stride = (w + 1) & ~1
    if y_stride is None:
        y_stride = w
    if uv_stride is None:
        uv_stride = min_uv_stride
    if y_stride < w:
        raise ValueError(f"y_stride ({y_stride}) must be >= width ({w})")
    if uv_stride < min_uv_stride:
        raise ValueError(f"uv_stride ({uv_stride}) must be >= {min_uv_stride}")
    if w == 0 or h == 0:
        return bytearray()
    min_y_size = (h - 1) * y_stride + w
    if len(y) < min_y_size:
        raise ValueError(f"y_plane too short: need at least {min_y_size} bytes, got {len(y)}")
    uv_h = (h + 1) // 2
    min_uv_size = (uv_h - 1) * uv_stride + min_uv_stride
    if len(uv) < min_uv_size:
        raise ValueError(f"uv_plane too short: need at least {min_uv_size} bytes, got {len(uv)}")

    out = bytearray(w * h * 4)
    lib = _get_lib()
    if lib is not None:
        yp, _ky = _ro_ptr(y)
        uvp, _kuv = _ro_ptr(uv)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_nv12_to_rgba(yp, len(y), uvp, len(uv), w, h, y_stride, uv_stride, op)
        if rc == 0:
            return out
        raise ValueError("m11_nv12_to_rgba failed on invalid input")

    for py in range(h):
        y_row = py * y_stride
        uv_row = (py >> 1) * uv_stride
        dst_row = py * w * 4
        for px in range(w):
            yv = y[y_row + px]
            uo = uv_row + (px & ~1)
            cb = uv[uo] - 128
            cr = uv[uo + 1] - 128
            r = yv + ((359 * cr) >> 8)
            g = yv - ((88 * cb + 183 * cr) >> 8)
            b = yv + ((454 * cb) >> 8)
            o = dst_row + px * 4
            out[o] = _clamp_u8(r)
            out[o + 1] = _clamp_u8(g)
            out[o + 2] = _clamp_u8(b)
            out[o + 3] = 255
    return out


def rgba_to_nv12_simd(rgba: bytes | bytearray, w: int, h: int) -> tuple[bytearray, bytearray]:
    """Convert RGBA8888 to NV12 ``(y_plane, uv_plane)`` using BT.601 Q8 matrix."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if len(rgba) != w * h * 4:
        raise ValueError(f"expected {w * h * 4} RGBA bytes, got {len(rgba)}")
    if w == 0 or h == 0:
        return bytearray(), bytearray()

    uv_w = (w + 1) & ~1
    uv_h = (h + 1) // 2
    y_out = bytearray(w * h)
    uv_out = bytearray(uv_w * uv_h)

    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(rgba)
        yp, _ky = _rw_ptr(y_out)
        uvp, _kuv = _rw_ptr(uv_out)
        rc = lib.m11_rgba_to_nv12(rp, w, h, yp, uvp)
        if rc == 0:
            return y_out, uv_out
        raise ValueError("m11_rgba_to_nv12 failed on invalid input")

    for py in range(h):
        src_row = py * w * 4
        dst_row = py * w
        for px in range(w):
            o = src_row + px * 4
            y_out[dst_row + px] = _clamp_u8((77 * rgba[o] + 150 * rgba[o + 1] + 29 * rgba[o + 2] + 128) >> 8)
    for cy in range(uv_h):
        y0 = cy * 2
        y1 = y0 + 1 if y0 + 1 < h else y0
        r0 = y0 * w * 4
        r1 = y1 * w * 4
        duv = cy * uv_w
        for px in range(0, w, 2):
            x1 = px + 1 if px + 1 < w else px
            a, b, c, d = r0 + px * 4, r0 + x1 * 4, r1 + px * 4, r1 + x1 * 4
            r = (rgba[a] + rgba[b] + rgba[c] + rgba[d] + 2) >> 2
            g = (rgba[a + 1] + rgba[b + 1] + rgba[c + 1] + rgba[d + 1] + 2) >> 2
            bl = (rgba[a + 2] + rgba[b + 2] + rgba[c + 2] + rgba[d + 2] + 2) >> 2
            uv_out[duv + px] = _clamp_u8(128 + ((-43 * r - 85 * g + 128 * bl + 128) >> 8))
            uv_out[duv + px + 1] = _clamp_u8(128 + ((128 * r - 107 * g - 21 * bl + 128) >> 8))
    return y_out, uv_out


# ---- 2. OSD Alpha Blend -----------------------------------------------------

def blend_osd_over_rgba_simd(
    base_rgba: bytes | bytearray,
    osd_rgba: bytes | bytearray,
    w: int,
    h: int,
) -> bytearray:
    """Alpha-composite ``osd_rgba`` over ``base_rgba`` (bit-exact with ``lut.blend_osd_over_rgba``)."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    expected = w * h * 4
    if len(base_rgba) != expected:
        raise ValueError(f"expected {expected} bg_rgba bytes, got {len(base_rgba)}")
    if len(osd_rgba) != expected:
        raise ValueError(f"expected {expected} osd_rgba bytes, got {len(osd_rgba)}")
    if expected == 0:
        return bytearray()

    out = bytearray(expected)
    lib = _get_lib()
    if lib is not None:
        bp, _kb = _ro_ptr(base_rgba)
        op_in, _ko_in = _ro_ptr(osd_rgba)
        outp, _kout = _rw_ptr(out)
        rc = lib.m11_blend_osd_over_rgba(bp, op_in, w, h, outp)
        if rc == 0:
            return out
        raise ValueError("m11_blend_osd_over_rgba failed")

    out[:] = base_rgba
    for i in range(0, expected, 4):
        a = osd_rgba[i + 3]
        if a == 0:
            continue
        if a == 255:
            out[i] = osd_rgba[i]
            out[i + 1] = osd_rgba[i + 1]
            out[i + 2] = osd_rgba[i + 2]
            out[i + 3] = 255
        else:
            inv = 255 - a
            out[i] = (osd_rgba[i] * a + out[i] * inv + 127) // 255
            out[i + 1] = (osd_rgba[i + 1] * a + out[i + 1] * inv + 127) // 255
            out[i + 2] = (osd_rgba[i + 2] * a + out[i + 2] * inv + 127) // 255
            out[i + 3] = 255
    return out


# ---- 3. 1D & 3D .cube LUT Application ---------------------------------------

def apply_lut1d_rgba_simd(
    rgba: bytes | bytearray,
    rmap: bytes | bytearray,
    gmap: bytes | bytearray,
    bmap: bytes | bytearray,
) -> bytearray:
    """Apply 256-entry per-channel 1D LUT maps to packed RGBA8888, preserving alpha."""
    if len(rgba) % 4 != 0:
        raise ValueError(f"RGBA buffer length must be a multiple of 4, got {len(rgba)}")
    if len(rmap) != 256 or len(gmap) != 256 or len(bmap) != 256:
        raise ValueError("1D LUT maps must each be 256 bytes")
    if len(rgba) == 0:
        return bytearray()
    out = bytearray(len(rgba))
    lib = _get_lib()
    if lib is not None:
        ip, _ki = _ro_ptr(rgba)
        rp, _kr = _ro_ptr(rmap)
        gp, _kg = _ro_ptr(gmap)
        bp, _kb = _ro_ptr(bmap)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_apply_lut1d_rgba(ip, len(rgba) // 4, rp, gp, bp, op)
        if rc == 0:
            return out
        raise ValueError("m11_apply_lut1d_rgba failed")

    for i in range(0, len(rgba), 4):
        out[i] = rmap[rgba[i]]
        out[i + 1] = gmap[rgba[i + 1]]
        out[i + 2] = bmap[rgba[i + 2]]
        out[i + 3] = rgba[i + 3]
    return out


def apply_cube_lut_rgba_simd(
    rgba: bytes | bytearray,
    table_f32: bytes | bytearray,
    size: int,
    dom_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dom_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bytearray:
    """Apply a 3D LUT (flat ``size^3 * 3`` float32 LE bytes) to RGBA8888."""
    if len(rgba) % 4 != 0:
        raise ValueError(f"RGBA buffer length must be a multiple of 4, got {len(rgba)}")
    if size < 2 or size > 256:
        raise ValueError(f"LUT size must be in [2, 256], got {size}")
    expected_tbl = size * size * size * 3 * 4
    if len(table_f32) != expected_tbl:
        raise ValueError(f"table_f32 must be {expected_tbl} bytes, got {len(table_f32)}")
    for c in range(3):
        if not (math.isfinite(dom_min[c]) and math.isfinite(dom_max[c]) and dom_min[c] < dom_max[c]):
            raise ValueError("invalid LUT domain bounds")
    if len(rgba) == 0:
        return bytearray()

    out = bytearray(len(rgba))
    lib = _get_lib()
    if lib is not None:
        ip, _ki = _ro_ptr(rgba)
        tp, _kt = _ro_ptr(table_f32)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_apply_cube_lut_3d_rgba(
            ip,
            len(rgba) // 4,
            tp,
            size,
            float(dom_min[0]), float(dom_min[1]), float(dom_min[2]),
            float(dom_max[0]), float(dom_max[1]), float(dom_max[2]),
            op,
        )
        if rc == 0:
            return out
        raise ValueError("m11_apply_cube_lut_3d_rgba failed")

    # Pure-Python fallback
    floats = struct.unpack(f"<{size * size * size * 3}f", table_f32)
    s = size - 1
    n2 = size * size
    strides = (3, size * 3, n2 * 3)
    axes = []
    for c in range(3):
        span = dom_max[c] - dom_min[c]
        i0s, i1s, fs = [0] * 256, [0] * 256, [0.0] * 256
        for v in range(256):
            vn = (v / 255.0 - dom_min[c]) / span
            vn = 0.0 if vn < 0.0 else (1.0 if vn > 1.0 else vn)
            pos = vn * s
            i0 = min(int(pos), s)
            i1 = min(i0 + 1, s)
            i0s[v] = i0 * strides[c]
            i1s[v] = i1 * strides[c]
            fs[v] = pos - i0
        axes.append((i0s, i1s, fs))
    (ri0, ri1, rf), (gi0, gi1, gf), (bi0, bi1, bf) = axes
    for i in range(0, len(rgba), 4):
        r, g, b = rgba[i], rgba[i + 1], rgba[i + 2]
        r0, r1, fr = ri0[r], ri1[r], rf[r]
        g0, g1, fg = gi0[g], gi1[g], gf[g]
        b0, b1, fb = bi0[b], bi1[b], bf[b]
        o000, o100 = r0 + g0 + b0, r1 + g0 + b0
        o010, o110 = r0 + g1 + b0, r1 + g1 + b0
        o001, o101 = r0 + g0 + b1, r1 + g0 + b1
        o011, o111 = r0 + g1 + b1, r1 + g1 + b1
        for c in range(3):
            c00 = floats[o000 + c] + (floats[o100 + c] - floats[o000 + c]) * fr
            c10 = floats[o010 + c] + (floats[o110 + c] - floats[o010 + c]) * fr
            c01 = floats[o001 + c] + (floats[o101 + c] - floats[o001 + c]) * fr
            c11 = floats[o011 + c] + (floats[o111 + c] - floats[o011 + c]) * fr
            c0 = c00 + (c10 - c00) * fg
            c1 = c01 + (c11 - c01) * fg
            val = c0 + (c1 - c0) * fb
            val = 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)
            out[i + c] = _clamp_u8(int(val * 255.0 + 0.5))
        out[i + 3] = rgba[i + 3]
    return out


# ---- 4. Film Effects --------------------------------------------------------

def apply_film_effects_simd(
    rgba: bytes | bytearray,
    width: int,
    height: int,
    *,
    color_chrome: float = 0.0,
    color_chrome_blue: float = 0.0,
    grain: float = 0.0,
    grain_size: str = "small",
    contrast: float = 0.0,
    seed: int = 42,
) -> bytearray:
    """Apply contrast, Color Chrome, Color Chrome Blue, and deterministic grain in SIMD."""
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    if len(rgba) != width * height * 4:
        raise ValueError(f"expected {width * height * 4} RGBA bytes, got {len(rgba)}")
    for param_name, val in (
        ("color_chrome", color_chrome),
        ("color_chrome_blue", color_chrome_blue),
        ("grain", grain),
        ("contrast", contrast),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{param_name} must be a finite number, got {type(val).__name__}")
        if not math.isfinite(val):
            raise ValueError(f"{param_name} must be finite, got {val!r}")

    if color_chrome <= 0.0 and color_chrome_blue <= 0.0 and grain <= 0.0 and contrast == 0.0:
        return bytearray(rgba)

    out = bytearray(len(rgba))
    lib = _get_lib()
    if lib is not None:
        ip, _ki = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        large = 1 if grain_size.lower() == "large" else 0
        rc = lib.m11_apply_film_effects_rgba(
            ip,
            width,
            height,
            float(color_chrome),
            float(color_chrome_blue),
            float(grain),
            large,
            float(contrast),
            int(seed) & 0xFFFFFFFF,
            op,
        )
        if rc == 0:
            return out
        raise ValueError("m11_apply_film_effects_rgba failed")

    # Fallback directly to pure-Python implementation in lut.py (only when called directly)
    from . import lut as _lut
    return bytearray(
        _lut._apply_film_effects_python(
            rgba, width, height,
            color_chrome=color_chrome,
            color_chrome_blue=color_chrome_blue,
            grain=grain,
            grain_size=grain_size,
            contrast=contrast,
            seed=seed,
        )
    )


# ---- 5. Fast Baseline JPEG -> NV12 Decoder ----------------------------------

def decode_jpeg_to_nv12_simd(
    data: bytes | bytearray, max_pixels: int
) -> tuple[int, int, bytes, bytes]:
    """Decode baseline SOF0 JPEG into ``(width, height, y_bytes, uv_bytes)`` via C+NEON."""
    lib = _get_lib()
    if lib is None:
        raise RuntimeError("SIMD library unavailable")
    dp, _kd = _ro_ptr(data)
    w = ctypes.c_int(0)
    h = ctypes.c_int(0)
    y_ptr = ctypes.c_void_p(0)
    y_len = ctypes.c_size_t(0)
    uv_ptr = ctypes.c_void_p(0)
    uv_len = ctypes.c_size_t(0)
    err = ctypes.create_string_buffer(256)
    rc = lib.m11_decode_jpeg_to_nv12(
        dp, len(data), max(0, max_pixels),
        ctypes.byref(w), ctypes.byref(h),
        ctypes.byref(y_ptr), ctypes.byref(y_len),
        ctypes.byref(uv_ptr), ctypes.byref(uv_len),
        err, len(err),
    )
    try:
        if rc != 0:
            msg = err.value.decode("utf-8", "replace") or "invalid JPEG bitstream"
            raise ValueError(msg)
        y_bytes = ctypes.string_at(y_ptr.value, y_len.value)
        uv_bytes = ctypes.string_at(uv_ptr.value, uv_len.value)
        return int(w.value), int(h.value), y_bytes, uv_bytes
    finally:
        if y_ptr.value:
            lib.m11_free(y_ptr)
        if uv_ptr.value:
            lib.m11_free(uv_ptr)


def lz_decompress(payload: bytes | bytearray | memoryview, max_output: int | None) -> bytes | None:
    """Decompress a ``.FW`` LZ stream in C.

    Returns ``None`` if there is no native library or the stream is damaged or too big. The
    Python version in ``container.py`` then does the work or says what is wrong.
    """
    lib = _get_lib()
    if lib is None:
        return None
    limit = sys.maxsize if max_output is None else max(0, min(max_output, sys.maxsize))
    src, _ks = _ro_ptr(payload)
    # Measure first, so that a hostile stream cannot make us allocate the whole limit.
    size = lib.m11_lz_decompress(src, len(payload), None, limit)
    if size < 0:
        return None
    out = bytearray(size)
    dst, _kd = _rw_ptr(out)
    if size and lib.m11_lz_decompress(src, len(payload), dst, size) != size:
        return None
    return bytes(out)


# ---- 6. 14-bit RGGB Bayer Encode & Preview Demosaic -------------------------

def rgba_to_bayer14_rggb_simd(
    rgba: bytes | bytearray,
    width: int,
    height: int,
    black_level: int,
    white_level: int,
    srgb_to_cam_3x3: Sequence[float],
) -> bytearray:
    """Encode sRGB RGBA8888 into 16-bit LE 14-bit linear RGGB Bayer data."""
    if width <= 0 or height <= 0 or (width & 1) or (height & 1):
        raise ValueError(f"Bayer DNG dimensions must be positive even integers, got {width}x{height}")
    if not (0 <= black_level < white_level <= 65535):
        raise ValueError(f"invalid sensor levels black={black_level}, white={white_level}")
    if len(rgba) != width * height * 4:
        raise ValueError(f"expected {width * height * 4} RGBA bytes, got {len(rgba)}")
    if len(srgb_to_cam_3x3) != 9:
        raise ValueError(f"srgb_to_cam_3x3 must have 9 floats, got {len(srgb_to_cam_3x3)}")

    out = bytearray(width * height * 2)
    lib = _get_lib()
    if lib is not None:
        mat = (ctypes.c_float * 9)(*(float(v) for v in srgb_to_cam_3x3))
        ip, _ki = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_rgba_to_bayer14_rggb(ip, width, height, black_level, white_level, mat, op)
        if rc == 0:
            return out
        raise ValueError("m11_rgba_to_bayer14_rggb failed")

    # Pure-Python fallback
    srgb_to_lin = [
        (v / 255.0) / 12.92 if (v / 255.0) <= 0.04045 else (((v / 255.0) + 0.055) / 1.055) ** 2.4
        for v in range(256)
    ]
    r0, r1, r2, g0, g1, g2, b0, b1, b2 = (float(v) for v in srgb_to_cam_3x3)
    span = white_level - black_level
    pack_into = struct.pack_into
    for y in range(height):
        row_rgba = y * width * 4
        row_out = y * width * 2
        if not (y & 1):
            for x in range(0, width, 2):
                o0 = row_rgba + x * 4
                rv = r0 * srgb_to_lin[rgba[o0]] + r1 * srgb_to_lin[rgba[o0 + 1]] + r2 * srgb_to_lin[rgba[o0 + 2]]
                rv = 0.0 if rv < 0.0 else (1.0 if rv > 1.0 else rv)
                gv = g0 * srgb_to_lin[rgba[o0 + 4]] + g1 * srgb_to_lin[rgba[o0 + 5]] + g2 * srgb_to_lin[rgba[o0 + 6]]
                gv = 0.0 if gv < 0.0 else (1.0 if gv > 1.0 else gv)
                pack_into("<HH", out, row_out + x * 2, black_level + int(round(rv * span)), black_level + int(round(gv * span)))
        else:
            for x in range(0, width, 2):
                o0 = row_rgba + x * 4
                gv = g0 * srgb_to_lin[rgba[o0]] + g1 * srgb_to_lin[rgba[o0 + 1]] + g2 * srgb_to_lin[rgba[o0 + 2]]
                gv = 0.0 if gv < 0.0 else (1.0 if gv > 1.0 else gv)
                bv = b0 * srgb_to_lin[rgba[o0 + 4]] + b1 * srgb_to_lin[rgba[o0 + 5]] + b2 * srgb_to_lin[rgba[o0 + 6]]
                bv = 0.0 if bv < 0.0 else (1.0 if bv > 1.0 else bv)
                pack_into("<HH", out, row_out + x * 2, black_level + int(round(gv * span)), black_level + int(round(bv * span)))
    return out


def bayer14_to_rgba_preview_simd(
    bayer16: bytes | bytearray,
    width: int,
    height: int,
    black_level: int = 512,
    white_level: int = 16383,
    cam_to_srgb_3x3: Sequence[float] | None = None,
) -> bytearray:
    """Fast bilinear demosaic of 16-bit LE RGGB Bayer data into RGBA8888 preview."""
    if width <= 0 or height <= 0 or (width & 1) or (height & 1):
        raise ValueError(f"Bayer dimensions must be positive even integers, got {width}x{height}")
    if not (0 <= black_level < white_level <= 65535):
        raise ValueError(f"invalid sensor levels black={black_level}, white={white_level}")
    if len(bayer16) != width * height * 2:
        raise ValueError(f"expected {width * height * 2} Bayer bytes, got {len(bayer16)}")
    if cam_to_srgb_3x3 is not None and len(cam_to_srgb_3x3) != 9:
        raise ValueError(f"cam_to_srgb_3x3 must have 9 floats, got {len(cam_to_srgb_3x3)}")
    if cam_to_srgb_3x3 is not None and not all(math.isfinite(v) for v in cam_to_srgb_3x3):
        raise ValueError("cam_to_srgb_3x3 must contain only finite values")

    out = bytearray(width * height * 4)
    lib = _get_lib()
    if lib is not None:
        bp, _kb = _ro_ptr(bayer16)
        op, _ko = _rw_ptr(out)
        if cam_to_srgb_3x3 is not None:
            mat = (ctypes.c_float * 9)(*(float(v) for v in cam_to_srgb_3x3))
            mp = ctypes.cast(mat, ctypes.c_void_p)
        else:
            mat = None
            mp = ctypes.c_void_p(0)
        rc = lib.m11_bayer14_to_rgba_preview(bp, width, height, black_level, white_level, mp, op)
        if rc == 0:
            return out
        raise ValueError("m11_bayer14_to_rgba_preview failed")

    # Pure-Python fallback
    px = struct.unpack(f"<{width * height}H", bayer16)
    inv_span = 1.0 / float(white_level - black_level)
    m = tuple(float(v) for v in cam_to_srgb_3x3) if cam_to_srgb_3x3 is not None else None

    def _oetf_u8(v: float) -> int:
        v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
        s = 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055
        return _clamp_u8(int(s * 255.0 + 0.5))

    for y in range(height):
        ym = y - 1 if y > 0 else y + 1
        yp = y + 1 if y + 1 < height else y - 1
        rm, rc_off, rp = ym * width, y * width, yp * width
        dst_row = y * width * 4
        for x in range(width):
            xm = x - 1 if x > 0 else x + 1
            xp = x + 1 if x + 1 < width else x - 1
            pat = ((y & 1) << 1) | (x & 1)
            if pat == 0:
                rv = float(px[rc_off + x])
                gv = 0.25 * (px[rc_off + xm] + px[rc_off + xp] + px[rm + x] + px[rp + x])
                bv = 0.25 * (px[rm + xm] + px[rm + xp] + px[rp + xm] + px[rp + xp])
            elif pat == 1:
                rv = 0.5 * (px[rc_off + xm] + px[rc_off + xp])
                gv = float(px[rc_off + x])
                bv = 0.5 * (px[rm + x] + px[rp + x])
            elif pat == 2:
                rv = 0.5 * (px[rm + x] + px[rp + x])
                gv = float(px[rc_off + x])
                bv = 0.5 * (px[rc_off + xm] + px[rc_off + xp])
            else:
                rv = 0.25 * (px[rm + xm] + px[rm + xp] + px[rp + xm] + px[rp + xp])
                gv = 0.25 * (px[rc_off + xm] + px[rc_off + xp] + px[rm + x] + px[rp + x])
                bv = float(px[rc_off + x])
            cr = max(0.0, min(1.0, (rv - black_level) * inv_span))
            cg = max(0.0, min(1.0, (gv - black_level) * inv_span))
            cb = max(0.0, min(1.0, (bv - black_level) * inv_span))
            if m is not None:
                sr = max(0.0, min(1.0, m[0] * cr + m[1] * cg + m[2] * cb))
                sg = max(0.0, min(1.0, m[3] * cr + m[4] * cg + m[5] * cb))
                sb = max(0.0, min(1.0, m[6] * cr + m[7] * cg + m[8] * cb))
            else:
                sr, sg, sb = cr, cg, cb
            o = dst_row + x * 4
            out[o] = _oetf_u8(sr)
            out[o + 1] = _oetf_u8(sg)
            out[o + 2] = _oetf_u8(sb)
            out[o + 3] = 255
    return out


# ---- 7. SC2000A R2Y Matrix / Gamma / Tone / Chroma Processing ---------------

def r2y_process_rgba_to_nv12_simd(
    rgba: bytes | bytearray,
    width: int,
    height: int,
    gamma_lut256: Sequence[int],
    tone_lut1024: Sequence[int],
    yc_mat9: Sequence[int],
    sat_scale: float = 1.0,
) -> tuple[bytearray, bytearray]:
    """Apply Leica M11 SC2000A R2Y gamma + tone + 3x3 Q8 YC matrix + chroma saturation."""
    if width < 0 or height < 0:
        raise ValueError(f"image dimensions must be non-negative, got {width}x{height}")
    if len(rgba) != width * height * 4:
        raise ValueError(f"expected {width * height * 4} RGBA bytes, got {len(rgba)}")
    if len(gamma_lut256) != 256:
        raise ValueError(f"gamma_lut256 must have 256 entries, got {len(gamma_lut256)}")
    if len(tone_lut1024) != 1024:
        raise ValueError(f"tone_lut1024 must have 1024 entries, got {len(tone_lut1024)}")
    if len(yc_mat9) != 9:
        raise ValueError(f"yc_mat9 must have 9 entries, got {len(yc_mat9)}")
    if not math.isfinite(sat_scale):
        raise ValueError(f"sat_scale must be finite, got {sat_scale!r}")
    if width == 0 or height == 0:
        return bytearray(), bytearray()

    uv_w = (width + 1) & ~1
    uv_h = (height + 1) // 2
    y_out = bytearray(width * height)
    uv_out = bytearray(uv_w * uv_h)

    lib = _get_lib()
    if lib is not None:
        g_arr = (ctypes.c_uint16 * 256)(*(max(0, min(65535, int(v))) for v in gamma_lut256))
        t_arr = (ctypes.c_uint16 * 1024)(*(max(0, min(65535, int(v))) for v in tone_lut1024))
        m_arr = (ctypes.c_int16 * 9)(*(max(-32768, min(32767, int(v))) for v in yc_mat9))
        rp, _kr = _ro_ptr(rgba)
        yp, _ky = _rw_ptr(y_out)
        uvp, _kuv = _rw_ptr(uv_out)
        rc = lib.m11_r2y_process_rgba_to_nv12(
            rp, width, height, g_arr, t_arr, m_arr, float(sat_scale), yp, uvp
        )
        if rc == 0:
            return y_out, uv_out
        raise ValueError("m11_r2y_process_rgba_to_nv12 failed")

    # Pure-Python fallback
    gmax = max(gamma_lut256)
    gscale = 1023.0 / gmax if gmax > 0 else 0.0
    rgb_lut = bytearray(256)
    for i in range(256):
        idx = max(0, min(1023, int(gamma_lut256[i] * gscale + 0.5)))
        gain = tone_lut1024[idx] / 4096.0
        rgb_lut[i] = _clamp_u8(int((idx / 1023.0) * gain * 255.0 + 0.5))
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = (int(v) for v in yc_mat9)
    sat_q8 = int(round(max(0.0, float(sat_scale)) * 256.0))
    for y in range(height):
        srow = y * width * 4
        dy = y * width
        for x in range(width):
            o = srow + x * 4
            r, g, b = rgb_lut[rgba[o]], rgb_lut[rgba[o + 1]], rgb_lut[rgba[o + 2]]
            y_out[dy + x] = _clamp_u8((m00 * r + m01 * g + m02 * b + 128) >> 8)
    for cy in range(uv_h):
        y0 = cy * 2
        y1 = y0 + 1 if y0 + 1 < height else y0
        r0, r1 = y0 * width * 4, y1 * width * 4
        duv = cy * uv_w
        for x in range(0, width, 2):
            x1 = x + 1 if x + 1 < width else x
            a, b, c, d = r0 + x * 4, r0 + x1 * 4, r1 + x * 4, r1 + x1 * 4
            r = (rgb_lut[rgba[a]] + rgb_lut[rgba[b]] + rgb_lut[rgba[c]] + rgb_lut[rgba[d]] + 2) >> 2
            g = (rgb_lut[rgba[a + 1]] + rgb_lut[rgba[b + 1]] + rgb_lut[rgba[c + 1]] + rgb_lut[rgba[d + 1]] + 2) >> 2
            bl = (rgb_lut[rgba[a + 2]] + rgb_lut[rgba[b + 2]] + rgb_lut[rgba[c + 2]] + rgb_lut[rgba[d + 2]] + 2) >> 2
            cb_d = ((m10 * r + m11 * g + m12 * bl + 128) >> 8)
            cr_d = ((m20 * r + m21 * g + m22 * bl + 128) >> 8)
            cb_d = (cb_d * sat_q8 + 128) >> 8
            cr_d = (cr_d * sat_q8 + 128) >> 8
            uv_out[duv + x] = _clamp_u8(128 + cb_d)
            uv_out[duv + x + 1] = _clamp_u8(128 + cr_d)
    return y_out, uv_out


# ---- 8. Focus & Vision SIMD Kernels (with pure-Python fallback) -------------

def sobel_focus_peaking_rgba(
    rgba: bytes | bytearray,
    w: int,
    h: int,
    threshold: int,
    color_rgba: tuple[int, int, int, int],
) -> bytearray:
    """Highlight sharp edges ``((|gx| + |gy|) >> 2 >= threshold)`` by blending ``color_rgba``."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if len(rgba) != w * h * 4:
        raise ValueError(f"expected {w * h * 4} RGBA bytes, got {len(rgba)}")
    if len(color_rgba) != 4:
        raise ValueError("color_rgba must be a 4-tuple (r, g, b, a)")
    cr, cg, cb, ca = (_clamp_u8(int(v)) for v in color_rgba)
    if w == 0 or h == 0:
        return bytearray()
    if w < 3 or h < 3 or ca == 0:
        return bytearray(rgba)

    out = bytearray(len(rgba))
    lib = _get_lib()
    if lib is not None:
        ip, _ki = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_sobel_focus_peaking_rgba(ip, w, h, min(int(threshold), 0x7FFFFFFF), cr, cg, cb, ca, op)
        if rc == 0:
            return out
        raise ValueError("m11_sobel_focus_peaking_rgba failed")

    out[:] = rgba
    luma = bytearray(w * h)
    for i in range(w * h):
        o = i * 4
        luma[i] = (77 * rgba[o] + 150 * rgba[o + 1] + 29 * rgba[o + 2]) >> 8
    thr = max(0, int(threshold))
    inv = 255 - ca
    for y in range(1, h - 1):
        r0 = (y - 1) * w
        r1 = y * w
        r2 = (y + 1) * w
        dst_row = y * w * 4
        for x in range(1, w - 1):
            gx = (-luma[r0 + x - 1] + luma[r0 + x + 1]
                  - 2 * luma[r1 + x - 1] + 2 * luma[r1 + x + 1]
                  - luma[r2 + x - 1] + luma[r2 + x + 1])
            gy = (-luma[r0 + x - 1] - 2 * luma[r0 + x] - luma[r0 + x + 1]
                  + luma[r2 + x - 1] + 2 * luma[r2 + x] + luma[r2 + x + 1])
            mag = (abs(gx) + abs(gy)) >> 2
            if mag >= thr:
                o = dst_row + x * 4
                if ca == 255:
                    out[o] = cr
                    out[o + 1] = cg
                    out[o + 2] = cb
                    out[o + 3] = 255
                else:
                    out[o] = (cr * ca + out[o] * inv + 127) // 255
                    out[o + 1] = (cg * ca + out[o + 1] * inv + 127) // 255
                    out[o + 2] = (cb * ca + out[o + 2] * inv + 127) // 255
                    out[o + 3] = 255
    return out


def sharpness_metrics_roi(
    luma: bytes | bytearray,
    w: int,
    h: int,
    x: int,
    y: int,
    rw: int,
    rh: int,
) -> tuple[float, float]:
    """Compute ``(tenengrad_energy, laplacian_variance)`` over ROI in ``luma``."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if len(luma) != w * h:
        raise ValueError(f"expected {w * h} luma bytes, got {len(luma)}")
    if w < 3 or h < 3 or rw <= 0 or rh <= 0:
        return (0.0, 0.0)

    lib = _get_lib()
    if lib is not None:
        lp, _kl = _ro_ptr(luma)
        ten = ctypes.c_double(0.0)
        lap_v = ctypes.c_double(0.0)
        rc = lib.m11_sharpness_metrics_roi(
            lp, w, h, int(x), int(y), int(rw), int(rh), ctypes.byref(ten), ctypes.byref(lap_v)
        )
        if rc == 0:
            return (float(ten.value), float(lap_v.value))
        raise ValueError("m11_sharpness_metrics_roi failed")

    x0 = max(1, min(w - 1, int(x)))
    y0 = max(1, min(h - 1, int(y)))
    x1 = max(1, min(w - 1, int(x) + int(rw)))
    y1 = max(1, min(h - 1, int(y) + int(rh)))
    if x0 >= x1 or y0 >= y1:
        return (0.0, 0.0)

    sum_ten = 0
    sum_lap = 0
    sum_lap2 = 0
    count = (x1 - x0) * (y1 - y0)
    for py in range(y0, y1):
        r0 = (py - 1) * w
        r1 = py * w
        r2 = (py + 1) * w
        for px in range(x0, x1):
            gx = (-luma[r0 + px - 1] + luma[r0 + px + 1]
                  - 2 * luma[r1 + px - 1] + 2 * luma[r1 + px + 1]
                  - luma[r2 + px - 1] + luma[r2 + px + 1])
            gy = (-luma[r0 + px - 1] - 2 * luma[r0 + px] - luma[r0 + px + 1]
                  + luma[r2 + px - 1] + 2 * luma[r2 + px] + luma[r2 + px + 1])
            lap = luma[r0 + px] + luma[r2 + px] + luma[r1 + px - 1] + luma[r1 + px + 1] - 4 * luma[r1 + px]
            sum_ten += gx * gx + gy * gy
            sum_lap += lap
            sum_lap2 += lap * lap
    mean_lap = sum_lap / count
    var_lap = max(0.0, sum_lap2 / count - mean_lap * mean_lap)
    return (sum_ten / count, var_lap)


tenengrad_laplacian_score = sharpness_metrics_roi


def integral_image_u32(luma: bytes | bytearray, w: int, h: int) -> memoryview:
    """Compute ``(w + 1) x (h + 1)`` uint32 integral image returned as a ``memoryview`` of ``'I'``."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if len(luma) != w * h:
        raise ValueError(f"expected {w * h} luma bytes, got {len(luma)}")

    stride = w + 1
    buf = bytearray(stride * (h + 1) * 4)
    if w == 0 or h == 0:
        return memoryview(buf).cast("I")

    lib = _get_lib()
    if lib is not None:
        lp, _kl = _ro_ptr(luma)
        op, _ko = _rw_ptr(buf)
        rc = lib.m11_integral_image_u32(lp, w, h, op)
        if rc == 0:
            return memoryview(buf).cast("I")
        raise ValueError("m11_integral_image_u32 failed")

    mv = memoryview(buf).cast("I")
    for py in range(h):
        src = py * w
        prev = py * stride
        cur = (py + 1) * stride
        acc = 0
        for px in range(w):
            acc += luma[src + px]
            mv[cur + px + 1] = mv[prev + px + 1] + acc
    return mv


def ncc_disparity_1d(
    left_luma: bytes | bytearray,
    right_luma: bytes | bytearray,
    w: int,
    h: int,
    x: int,
    y: int,
    rw: int,
    rh: int,
    max_shift: int,
) -> tuple[float, float]:
    """Compute 1D sub-pixel horizontal ZNCC disparity and confidence in ``[0, 1]``."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if max_shift < 0:
        raise ValueError(f"max_shift must be >= 0, got {max_shift}")
    if len(left_luma) != w * h:
        raise ValueError(f"expected {w * h} left_luma bytes, got {len(left_luma)}")
    if len(right_luma) != w * h:
        raise ValueError(f"expected {w * h} right_luma bytes, got {len(right_luma)}")
    if w == 0 or h == 0 or rw <= 0 or rh <= 0:
        return (0.0, 0.0)
    max_shift = min(max_shift, w)  # larger shifts have no overlap to score

    lib = _get_lib()
    if lib is not None:
        lp, _kl = _ro_ptr(left_luma)
        rp, _kr = _ro_ptr(right_luma)
        disp = ctypes.c_double(0.0)
        conf = ctypes.c_double(0.0)
        rc = lib.m11_ncc_disparity_1d(
            lp, rp, w, h, int(x), int(y), int(rw), int(rh), int(max_shift),
            ctypes.byref(disp), ctypes.byref(conf),
        )
        if rc == 0:
            return (float(disp.value), float(conf.value))
        raise ValueError("m11_ncc_disparity_1d failed")

    x0 = max(0, min(w, int(x)))
    y0 = max(0, min(h, int(y)))
    x1 = max(0, min(w, int(x) + int(rw)))
    y1 = max(0, min(h, int(y) + int(rh)))
    if x0 >= x1 or y0 >= y1:
        return (0.0, 0.0)

    scores: list[float] = []
    best_idx = max_shift
    best_score = -2.0
    for idx, d in enumerate(range(-max_shift, max_shift + 1)):
        px0 = max(x0, -d)
        px1 = min(x1, w - d)
        if px0 >= px1:
            scores.append(-2.0)
            continue
        count = (px1 - px0) * (y1 - y0)
        sL = sR = sLL = sRR = sLR = 0
        for py in range(y0, y1):
            base = py * w
            for px in range(px0, px1):
                lv = left_luma[base + px]
                rv = right_luma[base + px + d]
                sL += lv
                sR += rv
                sLL += lv * lv
                sRR += rv * rv
                sLR += lv * rv
        n = float(count)
        num = sLR - (sL * sR) / n
        varL = sLL - (sL * sL) / n
        varR = sRR - (sR * sR) / n
        if varL > 1e-6 and varR > 1e-6:
            sc = max(-1.0, min(1.0, num / math.sqrt(varL * varR)))
        else:
            sc = 0.0
        scores.append(sc)
        if sc > best_score:
            best_score = sc
            best_idx = idx

    if best_score <= 0.0:
        return (0.0, 0.0)
    disp_val = float(best_idx - max_shift)
    if 0 < best_idx < len(scores) - 1:
        sm, s0, sp = scores[best_idx - 1], scores[best_idx], scores[best_idx + 1]
        if sm > -1.5 and sp > -1.5:
            denom = sm - 2.0 * s0 + sp
            if denom < -1e-12:
                delta = max(-0.5, min(0.5, 0.5 * (sm - sp) / denom))
                disp_val += delta
    return (disp_val, best_score)


def loca_fringe_metrics(
    rgba: bytes | bytearray,
    w: int,
    h: int,
    x: int,
    y: int,
    rw: int,
    rh: int,
) -> tuple[float, float]:
    """Compute signed LoCA chromatic-fringe score ``[-1, +1]`` and ``edge_strength``.

    ``loca_score > 0`` when R is blurred wider than G (warm/magenta fringe, back-focused);
    ``loca_score < 0`` when G is blurred wider than R (green/cyan fringe, front-focused);
    ``loca_score == 0`` when in focus, flat, or single-channel.
    """
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if len(rgba) != w * h * 4:
        raise ValueError(f"expected {w * h * 4} RGBA bytes, got {len(rgba)}")
    if w < 3 or h < 3 or rw <= 0 or rh <= 0:
        return (0.0, 0.0)

    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(rgba)
        sc = ctypes.c_double(0.0)
        es = ctypes.c_double(0.0)
        rc = lib.m11_loca_fringe_metrics(
            rp, w, h, int(x), int(y), int(rw), int(rh), ctypes.byref(sc), ctypes.byref(es)
        )
        if rc == 0:
            return (float(sc.value), float(es.value))
        raise ValueError("m11_loca_fringe_metrics failed")

    ix0 = max(1, min(w - 1, int(x)))
    iy0 = max(1, min(h - 1, int(y)))
    ix1 = max(1, min(w - 1, int(x) + int(rw)))
    iy1 = max(1, min(h - 1, int(y) + int(rh)))
    if ix0 >= ix1 or iy0 >= iy1:
        return (0.0, 0.0)

    count = (ix1 - ix0) * (iy1 - iy0)
    tens = [0.0, 0.0, 0.0]
    vars_c = [0.0, 0.0, 0.0]
    for ch in range(3):
        sv = sv2 = sten = 0
        for py in range(iy0, iy1):
            r0 = (py - 1) * w
            r1 = py * w
            r2 = (py + 1) * w
            for px in range(ix0, ix1):
                v = rgba[(r1 + px) * 4 + ch]
                sv += v
                sv2 += v * v
                gx = (-rgba[(r0 + px - 1) * 4 + ch] + rgba[(r0 + px + 1) * 4 + ch]
                      - 2 * rgba[(r1 + px - 1) * 4 + ch] + 2 * rgba[(r1 + px + 1) * 4 + ch]
                      - rgba[(r2 + px - 1) * 4 + ch] + rgba[(r2 + px + 1) * 4 + ch])
                gy = (-rgba[(r0 + px - 1) * 4 + ch] - 2 * rgba[(r0 + px) * 4 + ch] - rgba[(r0 + px + 1) * 4 + ch]
                      + rgba[(r2 + px - 1) * 4 + ch] + 2 * rgba[(r2 + px) * 4 + ch] + rgba[(r2 + px + 1) * 4 + ch])
                sten += gx * gx + gy * gy
        mean = sv / count
        vars_c[ch] = max(0.0, sv2 / count - mean * mean)
        tens[ch] = sten / count

    edge_strength = math.sqrt((tens[0] + tens[1] + tens[2]) / 3.0)
    if vars_c[0] < 1.0 or vars_c[1] < 1.0:
        return (0.0, edge_strength)
    sr = tens[0] / vars_c[0]
    sg = tens[1] / vars_c[1]
    return ((sg - sr) / (sg + sr + 1e-6), edge_strength)


def box_blur_separable_rgba(
    rgba: bytes | bytearray,
    w: int,
    h: int,
    radius_r: int,
    radius_g: int,
    radius_b: int,
) -> bytearray:
    """Fast O(W*H) per-channel separable box blur (clamp-to-edge), preserving alpha."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if len(rgba) != w * h * 4:
        raise ValueError(f"expected {w * h * 4} RGBA bytes, got {len(rgba)}")
    if w == 0 or h == 0:
        return bytearray()
    rr, rg, rb = int(radius_r), int(radius_g), int(radius_b)
    if rr <= 0 and rg <= 0 and rb <= 0:
        return bytearray(rgba)

    out = bytearray(len(rgba))
    lib = _get_lib()
    if lib is not None:
        ip, _ki = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_box_blur_separable_rgba(ip, w, h, rr, rg, rb, op)
        if rc == 0:
            return out
        raise ValueError("m11_box_blur_separable_rgba failed")

    # Pure-Python fallback
    out[:] = rgba
    radii = (rr, rg, rb)
    for ch in range(3):
        rad = radii[ch]
        if rad <= 0:
            continue
        win = 2 * rad + 1
        half = win >> 1
        tmp = bytearray(w * h)
        # Horizontal pass
        for y in range(h):
            row_rgba = y * w * 4 + ch
            trow = y * w
            acc = rgba[row_rgba] * (rad + 1)
            for k in range(1, rad + 1):
                ix = k if k < w else w - 1
                acc += rgba[row_rgba + ix * 4]
            for x in range(w):
                tmp[trow + x] = (acc + half) // win
                add_x = x + rad + 1 if x + rad + 1 < w else w - 1
                sub_x = x - rad if x - rad >= 0 else 0
                acc += rgba[row_rgba + add_x * 4] - rgba[row_rgba + sub_x * 4]
        # Vertical pass
        for x in range(w):
            acc = tmp[x] * (rad + 1)
            for k in range(1, rad + 1):
                iy = k if k < h else h - 1
                acc += tmp[iy * w + x]
            for y in range(h):
                out[(y * w + x) * 4 + ch] = (acc + half) // win
                add_y = y + rad + 1 if y + rad + 1 < h else h - 1
                sub_y = y - rad if y - rad >= 0 else 0
                acc += tmp[add_y * w + x] - tmp[sub_y * w + x]
    return out


# ---- 9. RGBA Luma, Monochrome, OSD Unpack, Upscale, 3-Plane Bokeh & HUD ----

def rgba_to_luma_simd(rgba: bytes | bytearray | memoryview, w: int, h: int) -> bytearray:
    """Convert tightly packed RGBA8888 to BT.601 8-bit luma ``(77*R + 150*G + 29*B) >> 8``."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    expected = w * h * 4
    if len(rgba) != expected:
        raise ValueError(f"expected {expected} RGBA bytes, got {len(rgba)}")
    if w == 0 or h == 0:
        return bytearray()

    out = bytearray(w * h)
    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_rgba_to_luma(rp, w, h, op)
        if rc == 0:
            return out
        raise ValueError("m11_rgba_to_luma failed")

    buf = bytes(rgba) if isinstance(rgba, memoryview) else rgba
    rs = buf[0::4]
    gs = buf[1::4]
    bs = buf[2::4]
    out[:] = bytes(((77 * r + 150 * g + 29 * b) >> 8) for r, g, b in zip(rs, gs, bs))
    return out


def rgba_to_monochrome_simd(rgba: bytes | bytearray | memoryview, w: int, h: int) -> bytearray:
    """Convert RGBA8888 to monochrome ``R = G = B = (77*R + 150*G + 29*B) >> 8``, preserving alpha."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    expected = w * h * 4
    if len(rgba) != expected:
        raise ValueError(f"expected {expected} RGBA bytes, got {len(rgba)}")
    if w == 0 or h == 0:
        return bytearray()

    out = bytearray(expected)
    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_rgba_to_monochrome(rp, w, h, op)
        if rc == 0:
            return out
        raise ValueError("m11_rgba_to_monochrome failed")

    buf = bytes(rgba) if isinstance(rgba, memoryview) else rgba
    for i in range(0, expected, 4):
        y = (77 * buf[i] + 150 * buf[i + 1] + 29 * buf[i + 2]) >> 8
        out[i] = y
        out[i + 1] = y
        out[i + 2] = y
        out[i + 3] = buf[i + 3]
    return out


def rgba4444_stats_and_unpack_simd(
    raw: bytes | bytearray | memoryview,
    w: int,
    h: int,
    stride_bytes: int = 0,
) -> tuple[bytearray, float]:
    """Unpack 16-bit LE Leica M11 RGBA4444 into RGBA8888 and return ``(rgba, opaque_coverage)``.

    Bit layout (verified in ``soc.py:Disp.capture_rgba`` & ``webui.py``):
    ``px = raw[2*x] | (raw[2*x+1] << 8)``,
    ``R = ((px >> 12) & 0xF) * 17``, ``G = ((px >> 8) & 0xF) * 17``,
    ``B = ((px >> 4) & 0xF) * 17``, ``A = (px & 0xF) * 17``.
    """
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if w == 0 or h == 0:
        return bytearray(), 0.0
    min_stride = w * 2
    eff_stride = min_stride if stride_bytes == 0 else int(stride_bytes)
    if eff_stride < min_stride:
        raise ValueError(f"stride_bytes ({eff_stride}) must be >= {min_stride}")
    min_raw = (h - 1) * eff_stride + min_stride
    if len(raw) < min_raw:
        raise ValueError(f"raw RGBA4444 buffer too short: need {min_raw} bytes, got {len(raw)}")

    out = bytearray(w * h * 4)
    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(raw)
        op, _ko = _rw_ptr(out)
        opaque_cnt = ctypes.c_uint64(0)
        rc = lib.m11_rgba4444_to_rgba8888(
            rp, len(raw), w, h, eff_stride, op, ctypes.byref(opaque_cnt)
        )
        if rc == 0:
            return out, float(opaque_cnt.value) / float(w * h)
        raise ValueError("m11_rgba4444_to_rgba8888 failed")

    buf = bytes(raw) if isinstance(raw, memoryview) else raw
    opaque = 0
    for y in range(h):
        srow = y * eff_stride
        drow = y * w * 4
        for x in range(w):
            b0 = buf[srow + x * 2]
            b1 = buf[srow + x * 2 + 1]
            a = (b0 & 0xF) * 17
            o = drow + x * 4
            out[o] = ((b1 >> 4) & 0xF) * 17
            out[o + 1] = (b1 & 0xF) * 17
            out[o + 2] = ((b0 >> 4) & 0xF) * 17
            out[o + 3] = a
            if a != 0:
                opaque += 1
    return out, float(opaque) / float(w * h)


def rgba4444_to_rgba8888_simd(
    raw: bytes | bytearray | memoryview,
    w: int,
    h: int,
    stride_bytes: int = 0,
) -> bytearray:
    """Unpack 16-bit LE Leica M11 RGBA4444 framebuffer into ``w * h * 4`` RGBA8888 ``bytearray``."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if w == 0 or h == 0:
        return bytearray()
    min_stride = w * 2
    eff_stride = min_stride if stride_bytes == 0 else int(stride_bytes)
    if eff_stride < min_stride:
        raise ValueError(f"stride_bytes ({eff_stride}) must be >= {min_stride}")
    min_raw = (h - 1) * eff_stride + min_stride
    if len(raw) < min_raw:
        raise ValueError(f"raw RGBA4444 buffer too short: need {min_raw} bytes, got {len(raw)}")

    out = bytearray(w * h * 4)
    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(raw)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_rgba4444_to_rgba8888(
            rp, len(raw), w, h, eff_stride, op, ctypes.POINTER(ctypes.c_uint64)()
        )
        if rc == 0:
            return out
        raise ValueError("m11_rgba4444_to_rgba8888 failed")

    rgba, _ = rgba4444_stats_and_unpack_simd(raw, w, h, eff_stride)
    return rgba


def upscale_2x_rgba_simd(
    rgba: bytes | bytearray | memoryview,
    w: int,
    h: int,
    bilinear: bool = False,
) -> bytearray:
    """Fast 2x RGBA8888 upscale (``w x h -> (2*w) x (2*h)``), nearest (default) or bilinear."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    expected = w * h * 4
    if len(rgba) != expected:
        raise ValueError(f"expected {expected} RGBA bytes, got {len(rgba)}")
    if w == 0 or h == 0:
        return bytearray()

    dst_w = w * 2
    dst_h = h * 2
    out = bytearray(dst_w * dst_h * 4)
    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_upscale_2x_rgba(rp, w, h, 1 if bilinear else 0, op)
        if rc == 0:
            return out
        raise ValueError("m11_upscale_2x_rgba failed")

    buf = bytes(rgba) if isinstance(rgba, memoryview) else rgba
    dst_row_bytes = dst_w * 4
    if not bilinear:
        for y in range(h):
            srow = y * w * 4
            d0 = (2 * y) * dst_row_bytes
            for x in range(w):
                px = buf[srow + x * 4 : srow + x * 4 + 4]
                doff = d0 + x * 8
                out[doff : doff + 4] = px
                out[doff + 4 : doff + 8] = px
            out[d0 + dst_row_bytes : d0 + 2 * dst_row_bytes] = out[d0 : d0 + dst_row_bytes]
        return out

    # Pure-Python half-pixel bilinear 2x matching m11_upscale_2x_rgba(..., bilinear=1)
    hrows = [bytearray(dst_row_bytes) for _ in range(h)]
    for y in range(h):
        srow = y * w * 4
        hr = hrows[y]
        for x in range(w):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x + 1 < w else w - 1
            oc = srow + x * 4
            ol = srow + xm * 4
            or_ = srow + xp * 4
            d0 = x * 8
            for c in range(4):
                vc = buf[oc + c]
                hr[d0 + c] = (3 * vc + buf[ol + c] + 2) >> 2
                hr[d0 + 4 + c] = (3 * vc + buf[or_ + c] + 2) >> 2
    for y in range(h):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y + 1 < h else h - 1
        rc_row = hrows[y]
        rm_row = hrows[ym]
        rp_row = hrows[yp]
        d0 = (2 * y) * dst_row_bytes
        d1 = d0 + dst_row_bytes
        for i in range(dst_row_bytes):
            vc = rc_row[i]
            out[d0 + i] = (3 * vc + rm_row[i] + 2) >> 2
            out[d1 + i] = (3 * vc + rp_row[i] + 2) >> 2
    return out


def shift_luma_x_native(luma: bytes | bytearray, w: int, h: int, shift: float) -> bytearray | None:
    """C version of ``sensor._shift_luma_x``, or ``None`` when the library is not available."""
    lib = _get_lib()
    if lib is None or w <= 0 or h <= 0 or len(luma) != w * h:
        return None
    out = bytearray(w * h)
    ip, _ki = _ro_ptr(luma)
    op, _ko = _rw_ptr(out)
    return out if lib.m11_shift_luma_x(ip, w, h, shift, op) == 0 else None


def composite_masked_luma_native(
    dst: bytes | bytearray, src: bytes | bytearray, mask: bytes | bytearray
) -> bytearray | None:
    """C version of ``sensor._composite_masked_luma``, or ``None`` when it is not available."""
    lib = _get_lib()
    n = len(dst)
    if lib is None or n == 0 or len(src) != n or len(mask) != n:
        return None
    out = bytearray(n)
    dp, _kd = _ro_ptr(dst)
    sp, _ks = _ro_ptr(src)
    mp, _km = _ro_ptr(mask)
    op, _ko = _rw_ptr(out)
    return out if lib.m11_composite_masked_luma(dp, sp, mp, n, op) == 0 else None


def composite_masked_rgba_simd(
    dst_rgba: bytes | bytearray | memoryview,
    src_rgba: bytes | bytearray | memoryview,
    alpha_mask_u8: bytes | bytearray | memoryview,
    w: int,
    h: int,
) -> bytearray:
    """Alpha-blend ``src_rgba`` over ``dst_rgba`` using separate uint8 ``alpha_mask_u8``."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    npix = w * h
    expected = npix * 4
    if len(dst_rgba) != expected:
        raise ValueError(f"expected {expected} dst_rgba bytes, got {len(dst_rgba)}")
    if len(src_rgba) != expected:
        raise ValueError(f"expected {expected} src_rgba bytes, got {len(src_rgba)}")
    if len(alpha_mask_u8) != npix:
        raise ValueError(f"expected {npix} mask bytes, got {len(alpha_mask_u8)}")
    if npix == 0:
        return bytearray()

    out = bytearray(expected)
    lib = _get_lib()
    if lib is not None:
        dp, _kd = _ro_ptr(dst_rgba)
        sp, _ks = _ro_ptr(src_rgba)
        mp, _km = _ro_ptr(alpha_mask_u8)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_composite_masked_rgba(dp, sp, mp, w, h, op)
        if rc == 0:
            return out
        raise ValueError("m11_composite_masked_rgba failed")

    dst_b = bytes(dst_rgba) if isinstance(dst_rgba, memoryview) else dst_rgba
    src_b = bytes(src_rgba) if isinstance(src_rgba, memoryview) else src_rgba
    msk_b = bytes(alpha_mask_u8) if isinstance(alpha_mask_u8, memoryview) else alpha_mask_u8
    out[:] = dst_b
    for i in range(npix):
        a = msk_b[i]
        if a == 0:
            continue
        o = i * 4
        if a == 255:
            out[o] = src_b[o]
            out[o + 1] = src_b[o + 1]
            out[o + 2] = src_b[o + 2]
            out[o + 3] = 255
        else:
            inv = 255 - a
            out[o] = (src_b[o] * a + dst_b[o] * inv + 127) // 255
            out[o + 1] = (src_b[o + 1] * a + dst_b[o + 1] * inv + 127) // 255
            out[o + 2] = (src_b[o + 2] * a + dst_b[o + 2] * inv + 127) // 255
            out[o + 3] = 255
    return out


def blend_3plane_depth_rgba_simd(
    fg_rgba: bytes | bytearray | memoryview | None,
    subj_rgba: bytes | bytearray | memoryview,
    bg_rgba: bytes | bytearray | memoryview,
    fg_mask_u8: bytes | bytearray | memoryview | None,
    subj_mask_u8: bytes | bytearray | memoryview,
    w: int,
    h: int,
) -> bytearray:
    """Fused 3-plane depth bokeh composite: ``bg`` -> lerp ``subj`` -> lerp ``fg``.

    If ``fg_rgba`` or ``fg_mask_u8`` is ``None``, performs a single-pass 2-plane
    ``bg`` + ``subj`` composite.
    """
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    npix = w * h
    expected = npix * 4
    if len(bg_rgba) != expected:
        raise ValueError(f"expected {expected} bg_rgba bytes, got {len(bg_rgba)}")
    if len(subj_rgba) != expected:
        raise ValueError(f"expected {expected} subj_rgba bytes, got {len(subj_rgba)}")
    if len(subj_mask_u8) != npix:
        raise ValueError(f"expected {npix} subj_mask_u8 bytes, got {len(subj_mask_u8)}")
    has_fg = fg_rgba is not None and fg_mask_u8 is not None
    if has_fg:
        if len(fg_rgba) != expected:
            raise ValueError(f"expected {expected} fg_rgba bytes, got {len(fg_rgba)}")
        if len(fg_mask_u8) != npix:
            raise ValueError(f"expected {npix} fg_mask_u8 bytes, got {len(fg_mask_u8)}")
    if npix == 0:
        return bytearray()

    if not has_fg:
        return composite_masked_rgba_simd(bg_rgba, subj_rgba, subj_mask_u8, w, h)

    out = bytearray(expected)
    lib = _get_lib()
    if lib is not None:
        fp, _kf = _ro_ptr(fg_rgba)
        sp, _ks = _ro_ptr(subj_rgba)
        bp, _kb = _ro_ptr(bg_rgba)
        fmp, _kfm = _ro_ptr(fg_mask_u8)
        smp, _ksm = _ro_ptr(subj_mask_u8)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_blend_3plane_depth_rgba(fp, sp, bp, fmp, smp, w, h, op)
        if rc == 0:
            return out
        raise ValueError("m11_blend_3plane_depth_rgba failed")

    fg_b = bytes(fg_rgba) if isinstance(fg_rgba, memoryview) else fg_rgba
    sj_b = bytes(subj_rgba) if isinstance(subj_rgba, memoryview) else subj_rgba
    bg_b = bytes(bg_rgba) if isinstance(bg_rgba, memoryview) else bg_rgba
    fm_b = bytes(fg_mask_u8) if isinstance(fg_mask_u8, memoryview) else fg_mask_u8
    sm_b = bytes(subj_mask_u8) if isinstance(subj_mask_u8, memoryview) else subj_mask_u8
    for i in range(npix):
        o = i * 4
        sa = sm_b[i]
        fa = fm_b[i]
        if sa == 0:
            mr, mg, mb = bg_b[o], bg_b[o + 1], bg_b[o + 2]
        elif sa == 255:
            mr, mg, mb = sj_b[o], sj_b[o + 1], sj_b[o + 2]
        else:
            inv_s = 255 - sa
            mr = (sj_b[o] * sa + bg_b[o] * inv_s + 127) // 255
            mg = (sj_b[o + 1] * sa + bg_b[o + 1] * inv_s + 127) // 255
            mb = (sj_b[o + 2] * sa + bg_b[o + 2] * inv_s + 127) // 255
        if fa == 0:
            out[o], out[o + 1], out[o + 2] = mr, mg, mb
        elif fa == 255:
            out[o], out[o + 1], out[o + 2] = fg_b[o], fg_b[o + 1], fg_b[o + 2]
        else:
            inv_f = 255 - fa
            out[o] = (fg_b[o] * fa + mr * inv_f + 127) // 255
            out[o + 1] = (fg_b[o + 1] * fa + mg * inv_f + 127) // 255
            out[o + 2] = (fg_b[o + 2] * fa + mb * inv_f + 127) // 255
        out[o + 3] = 255 if (sa != 0 or fa != 0) else bg_b[o + 3]
    return out


def downsample_rgba_simd(
    rgba: bytes | bytearray | memoryview,
    w: int,
    h: int,
    dst_w: int,
    dst_h: int,
    *,
    crop_cover: bool = False,
) -> bytearray:
    """Fast C/NEON RGBA8888 resize (optional ``crop_cover=True`` matches ``webui._resize_rgba_cover``)."""
    if w < 0 or h < 0 or dst_w < 0 or dst_h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h} -> {dst_w}x{dst_h}")
    if len(rgba) != w * h * 4:
        raise ValueError(f"expected {w * h * 4} RGBA bytes, got {len(rgba)}")
    if dst_w == 0 or dst_h == 0:
        return bytearray()
    if w == 0 or h == 0:
        raise ValueError("cannot resize from zero-sized source image to non-empty destination")
    if w == dst_w and h == dst_h:
        return bytearray(rgba)
    if dst_w == w * 2 and dst_h == h * 2:
        return upscale_2x_rgba_simd(rgba, w, h, bilinear=False)

    out = bytearray(dst_w * dst_h * 4)
    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(rgba)
        op, _ko = _rw_ptr(out)
        rc = lib.m11_downsample_rgba(rp, w, h, dst_w, dst_h, 1 if crop_cover else 0, op)
        if rc == 0:
            return out
        raise ValueError("m11_downsample_rgba failed")

    buf = bytes(rgba) if isinstance(rgba, memoryview) else rgba
    if crop_cover:
        src_aspect = w / float(h)
        dst_aspect = dst_w / float(dst_h)
        if src_aspect > dst_aspect:
            crop_h = h
            crop_w = max(1, min(w, int(round(h * dst_aspect))))
        else:
            crop_w = w
            crop_h = max(1, min(h, int(round(w / dst_aspect))))
        x0 = (w - crop_w) // 2
        y0 = (h - crop_h) // 2
    else:
        x0, y0, crop_w, crop_h = 0, 0, w, h

    x_map = [(x0 + min((dx * crop_w) // dst_w, crop_w - 1)) * 4 for dx in range(dst_w)]
    for dy in range(dst_h):
        sy = y0 + min((dy * crop_h) // dst_h, crop_h - 1)
        srow = sy * w * 4
        drow = dy * dst_w * 4
        for dx, sx4 in enumerate(x_map):
            so = srow + sx4
            do = drow + dx * 4
            out[do : do + 4] = buf[so : so + 4]
    return out


def downsample_luma_skin_simd(
    rgba: bytes | bytearray | memoryview,
    w: int,
    h: int,
    max_dim: int = 144,
) -> tuple[int, int, bytearray, bytearray, bool]:
    """Downsample RGBA to analysis grid ``(sw, sh, luma, skin, has_chroma)`` (matches ``focus._downsample_frame``)."""
    if w <= 0 or h <= 0 or max_dim <= 0:
        raise ValueError(f"invalid dimensions w={w}, h={h}, max_dim={max_dim}")
    if len(rgba) != w * h * 4:
        raise ValueError(f"expected {w * h * 4} RGBA bytes, got {len(rgba)}")

    scale = max(1, int(math.ceil(max(w, h) / float(max_dim))))
    sw = max(1, w // scale)
    sh = max(1, h // scale)
    luma = bytearray(sw * sh)
    skin = bytearray(sw * sh)

    lib = _get_lib()
    if lib is not None:
        rp, _kr = _ro_ptr(rgba)
        lp, _kl = _rw_ptr(luma)
        sp, _ks = _rw_ptr(skin)
        has_chroma = ctypes.c_int(0)
        rc = lib.m11_downsample_luma_skin(
            rp, w, h, int(max_dim), sw, sh, lp, sp, ctypes.byref(has_chroma)
        )
        if rc == 0:
            return sw, sh, luma, skin, bool(has_chroma.value)
        raise ValueError("m11_downsample_luma_skin failed")

    buf = bytes(rgba) if isinstance(rgba, memoryview) else rgba
    chroma_sum = 0
    half = scale // 2
    for sy in range(sh):
        fy = min(h - 1, sy * scale + half)
        row_off = fy * w * 4
        dst_row = sy * sw
        for sx in range(sw):
            fx = min(w - 1, sx * scale + half)
            off = row_off + fx * 4
            r = buf[off]
            g = buf[off + 1]
            b = buf[off + 2]
            y = (77 * r + 150 * g + 29 * b) >> 8
            luma[dst_row + sx] = y
            chroma_sum += abs(r - g) + abs(g - b)
            cb = 128 + ((-43 * r - 85 * g + 128 * b) >> 8)
            cr = 128 + ((128 * r - 107 * g - 21 * b) >> 8)
            if 75 <= cb <= 130 and 131 <= cr <= 178 and y >= 35:
                skin[dst_row + sx] = 1
    return sw, sh, luma, skin, (chroma_sum / max(1, sw * sh)) >= 4.0


def luma_variance_roi_simd(
    luma: bytes | bytearray | memoryview,
    w: int,
    h: int,
    x: int,
    y: int,
    rw: int,
    rh: int,
) -> float:
    """Compute luma variance over ROI ``[x, x+rw) x [y, y+rh)`` (exact match to ``focus._luma_variance_roi``)."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    if len(luma) != w * h:
        raise ValueError(f"expected {w * h} luma bytes, got {len(luma)}")
    if w == 0 or h == 0 or rw <= 0 or rh <= 0:
        return 0.0

    lib = _get_lib()
    if lib is not None:
        lp, _kl = _ro_ptr(luma)
        out_v = ctypes.c_double(0.0)
        rc = lib.m11_luma_variance_roi(lp, w, h, int(x), int(y), int(rw), int(rh), ctypes.byref(out_v))
        if rc == 0:
            return float(out_v.value)
        raise ValueError("m11_luma_variance_roi failed")

    x0 = max(0, min(w, int(x)))
    y0 = max(0, min(h, int(y)))
    x1 = max(0, min(w, int(x) + int(rw)))
    y1 = max(0, min(h, int(y) + int(rh)))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    buf = bytes(luma) if isinstance(luma, memoryview) else luma
    s = 0.0
    s2 = 0.0
    n = (x1 - x0) * (y1 - y0)
    for py in range(y0, y1):
        row = py * w
        for px in range(x0, x1):
            v = buf[row + px]
            s += v
            s2 += v * v
    mean = s / n
    return max(0.0, (s2 / n) - mean * mean)


def frame_structure_metrics_simd(
    luma: bytes | bytearray | memoryview,
    sw: int,
    sh: int,
) -> tuple[float, float]:
    """Compute ``(luma_std, coherence_ratio)`` matching ``focus._frame_structure_metrics``."""
    if sw < 0 or sh < 0:
        raise ValueError(f"image dimensions must be non-negative, got {sw}x{sh}")
    if len(luma) != sw * sh:
        raise ValueError(f"expected {sw * sh} luma bytes, got {len(luma)}")
    if sw * sh < 16:
        return (0.0, 0.0)

    lib = _get_lib()
    if lib is not None:
        lp, _kl = _ro_ptr(luma)
        s1 = ctypes.c_double(0.0)
        coh = ctypes.c_double(0.0)
        rc = lib.m11_frame_structure_metrics(lp, sw, sh, ctypes.byref(s1), ctypes.byref(coh))
        if rc == 0:
            return (float(s1.value), float(coh.value))
        raise ValueError("m11_frame_structure_metrics failed")

    buf = bytes(luma) if isinstance(luma, memoryview) else luma
    n = sw * sh
    mean = sum(buf) / n
    var1 = sum((v - mean) * (v - mean) for v in buf) / n
    std1 = math.sqrt(var1)
    if std1 < 3.0:
        return (std1, 0.0)
    bw = sw // 4
    bh = sh // 4
    if bw < 2 or bh < 2:
        return (std1, 1.0)
    bmeans = []
    for by in range(bh):
        y0 = by * 4
        for bx in range(bw):
            x0 = bx * 4
            bsum = 0
            for dy in range(4):
                row = (y0 + dy) * sw + x0
                bsum += buf[row] + buf[row + 1] + buf[row + 2] + buf[row + 3]
            bmeans.append(bsum * 0.0625)
    bmean = sum(bmeans) / len(bmeans)
    var4 = sum((v - bmean) * (v - bmean) for v in bmeans) / len(bmeans)
    return (std1, var4 / (var1 + 1e-6))


def detect_face_candidates_simd(
    luma: bytes | bytearray | memoryview,
    ii_y: memoryview,
    ii_skin: memoryview | None,
    sw: int,
    sh: int,
    has_chroma: bool,
) -> list[tuple[float, int, int, int, int]] | None:
    """Fast C99 multi-scale Haar-like face candidate scanner matching ``focus._detect_faces``.

    Returns ``None`` when native SIMD is unavailable so the caller runs the pure-Python loop.
    """
    if sw < 0 or sh < 0:
        raise ValueError(f"image dimensions must be non-negative, got {sw}x{sh}")
    expected_luma = sw * sh
    if len(luma) != expected_luma:
        raise ValueError(f"expected {expected_luma} luma bytes, got {len(luma)}")
    expected_ii_bytes = (sw + 1) * (sh + 1) * 4
    ii_y_mv = ii_y if isinstance(ii_y, memoryview) else memoryview(ii_y)
    if ii_y_mv.nbytes != expected_ii_bytes:
        raise ValueError(f"expected {expected_ii_bytes} ii_y bytes, got {ii_y_mv.nbytes}")
    if has_chroma and ii_skin is not None:
        ii_skin_mv = ii_skin if isinstance(ii_skin, memoryview) else memoryview(ii_skin)
        if ii_skin_mv.nbytes != expected_ii_bytes:
            raise ValueError(f"expected {expected_ii_bytes} ii_skin bytes, got {ii_skin_mv.nbytes}")
    else:
        ii_skin_mv = None

    lib = _get_lib()
    if lib is None:
        return None
    if min(sw, sh) < 20:
        return []
    max_cand = 4096
    scores = (ctypes.c_double * max_cand)()
    boxes = (ctypes.c_int * (max_cand * 4))()
    out_cnt = ctypes.c_int(0)
    lp, _kl = _ro_ptr(luma)
    iyp, _kiy = _ro_ptr(ii_y_mv)
    if ii_skin_mv is not None:
        isp, _kis = _ro_ptr(ii_skin_mv)
    else:
        isp, _kis = ctypes.c_void_p(0), None
    rc = lib.m11_detect_face_candidates(
        lp, iyp, isp, sw, sh, 1 if has_chroma else 0,
        scores, boxes, max_cand, ctypes.byref(out_cnt),
    )
    if rc != 0:
        return None
    n = out_cnt.value
    return [
        (float(scores[i]), int(boxes[i * 4]), int(boxes[i * 4 + 1]), int(boxes[i * 4 + 2]), int(boxes[i * 4 + 3]))
        for i in range(n)
    ]


def fill_rect_rgba_simd(
    dst_rgba: bytearray | bytes | memoryview,
    w: int,
    h: int,
    x: int,
    y: int,
    rw: int,
    rh: int,
    color_rgba: tuple[int, int, int, int],
) -> bytearray:
    """Fill/alpha-blend a rectangle into ``dst_rgba`` (in-place when ``bytearray``) and return it."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    expected = w * h * 4
    if len(dst_rgba) != expected:
        raise ValueError(f"expected {expected} RGBA bytes, got {len(dst_rgba)}")
    if len(color_rgba) != 4:
        raise ValueError("color_rgba must be a 4-tuple (r, g, b, a)")
    out = dst_rgba if isinstance(dst_rgba, bytearray) else bytearray(dst_rgba)
    cr, cg, cb, ca = (_clamp_u8(int(v)) for v in color_rgba)
    if w == 0 or h == 0 or rw <= 0 or rh <= 0 or ca == 0:
        return out

    lib = _get_lib()
    if lib is not None:
        op, _ko = _rw_ptr(out)
        rc = lib.m11_fill_rect_rgba(op, w, h, int(x), int(y), int(rw), int(rh), cr, cg, cb, ca)
        if rc == 0:
            return out
        raise ValueError("m11_fill_rect_rgba failed")

    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(w, int(x) + int(rw))
    y1 = min(h, int(y) + int(rh))
    if x1 <= x0 or y1 <= y0:
        return out
    if ca >= 255:
        row_px = bytes((cr, cg, cb, 255)) * (x1 - x0)
        for py in range(y0, y1):
            off = (py * w + x0) * 4
            out[off : off + len(row_px)] = row_px
    else:
        inv = 255 - ca
        ra, ga, ba = cr * ca + 127, cg * ca + 127, cb * ca + 127
        for py in range(y0, y1):
            row = py * w * 4
            for px in range(x0, x1):
                off = row + px * 4
                out[off] = (ra + out[off] * inv) // 255
                out[off + 1] = (ga + out[off + 1] * inv) // 255
                out[off + 2] = (ba + out[off + 2] * inv) // 255
                out[off + 3] = 255
    return out


def draw_loupe_rgba_simd(
    dst_rgba: bytearray | bytes | memoryview,
    src_rgba: bytes | bytearray | memoryview,
    w: int,
    h: int,
    cx: int,
    cy: int,
    dst_x: int,
    dst_y: int,
    box_w: int,
    box_h: int,
    zoom: int,
) -> bytearray:
    """Blit a nearest-neighbor magnified focus loupe from ``src_rgba`` into ``dst_rgba`` (in-place on ``bytearray``)."""
    if w < 0 or h < 0:
        raise ValueError(f"image dimensions must be non-negative, got {w}x{h}")
    expected = w * h * 4
    if len(dst_rgba) != expected:
        raise ValueError(f"expected {expected} dst_rgba bytes, got {len(dst_rgba)}")
    if len(src_rgba) != expected:
        raise ValueError(f"expected {expected} src_rgba bytes, got {len(src_rgba)}")
    out = dst_rgba if isinstance(dst_rgba, bytearray) else bytearray(dst_rgba)
    if w == 0 or h == 0 or box_w <= 0 or box_h <= 0:
        return out

    z = max(1, int(zoom))
    lib = _get_lib()
    if lib is not None:
        op, _ko = _rw_ptr(out)
        sp, _ks = _ro_ptr(src_rgba)
        rc = lib.m11_draw_loupe_rgba(
            op, sp, w, h, int(cx), int(cy), int(dst_x), int(dst_y), int(box_w), int(box_h), z
        )
        if rc == 0:
            return out
        raise ValueError("m11_draw_loupe_rgba failed")

    src_b = bytes(src_rgba) if (src_rgba is out or isinstance(src_rgba, memoryview)) else src_rgba
    src_span_x = min(w, max(1, int(box_w) // z))
    src_span_y = min(h, max(1, int(box_h) // z))
    src_x0 = max(0, min(w - src_span_x, int(cx) - src_span_x // 2))
    src_y0 = max(0, min(h - src_span_y, int(cy) - src_span_y // 2))

    dx0 = max(0, -int(dst_x))
    dx1 = min(int(box_w), w - int(dst_x))
    dy0 = max(0, -int(dst_y))
    dy1 = min(int(box_h), h - int(dst_y))
    if dx0 >= dx1 or dy0 >= dy1:
        return out

    for dy in range(dy0, dy1):
        sy_px = min(h - 1, src_y0 + (dy * src_span_y) // int(box_h))
        dst_row = (int(dst_y) + dy) * w * 4
        src_row = sy_px * w * 4
        for dx in range(dx0, dx1):
            sx_px = min(w - 1, src_x0 + (dx * src_span_x) // int(box_w))
            d_off = dst_row + (int(dst_x) + dx) * 4
            s_off = src_row + sx_px * 4
            out[d_off] = src_b[s_off]
            out[d_off + 1] = src_b[s_off + 1]
            out[d_off + 2] = src_b[s_off + 2]
            out[d_off + 3] = 255
    return out
