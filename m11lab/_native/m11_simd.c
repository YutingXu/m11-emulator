/* SPDX-License-Identifier: GPL-2.0-only
 * Copyright (C) 2026 m11-emulator contributors */
/*
 * m11_simd.c - Portable C99 SIMD kernels for Leica M11 imaging & vision hot paths.
 *
 * Targets:
 *   - ARM64 NEON (__ARM_NEON)
 *   - x86_64 AVX2 (__AVX2__)
 *   - Fast portable C99 scalar fallback
 *
 * _simd.py builds this on first use, adding -mavx2 only when the CPU supports it. By hand:
 *   clang -O3 -shared -fPIC -Wall -Wextra -Werror -std=c99 m11_simd.c -lm -o libm11_simd.dylib
 */

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(M11_FORCE_SCALAR)
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define M11_USE_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__)
#define M11_USE_AVX2 1
#include <immintrin.h>
#endif
#endif

#if defined(_WIN32)
#define M11_EXPORT __declspec(dllexport)
#else
#define M11_EXPORT __attribute__((visibility("default")))
#endif

static inline int32_t asr8_exact(int32_t v) {
    /* Portable exact arithmetic right shift by 8 (matches Python >> 8). */
    return (v < 0) ? -(((-v) + 255) >> 8) : (v >> 8);
}

static inline uint8_t clamp_u8_i32(int32_t v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static inline float clamp01_f32(float v) {
    /* Written so that NaN becomes 0: converting NaN to an integer is undefined. */
    return v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f;
}

static inline uint8_t clamp_u8_f32(float x) {
    float v = floorf(x * 255.0f + 0.5f);
    return (uint8_t)(v > 0.0f ? (v < 255.0f ? v : 255.0f) : 0.0f);
}

static inline int32_t round_half_even_f64(double x) {
    /* IEEE round-to-nearest ties-to-even (matches Python round()). */
    return (int32_t)lrint(x);
}

static inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* =========================================================================
 * Architecture info & allocator helper
 * ========================================================================= */

M11_EXPORT const char *m11_simd_arch(void) {
#if defined(M11_USE_NEON)
    return "arm64_neon";
#elif defined(M11_USE_AVX2)
    return "x86_64_avx2";
#else
    return "scalar";
#endif
}

static void jpeg_init_cos(void);
static void init_srgb_luts(void);

M11_EXPORT void m11_simd_init(void) {
    jpeg_init_cos();
    init_srgb_luts();
}

M11_EXPORT void m11_free(void *ptr) {
    free(ptr);
}

/* =========================================================================
 * 1. NV12 -> RGBA8888 (BT.601 exact integer math matching m11lab/lut.py)
 * ========================================================================= */

M11_EXPORT int m11_nv12_to_rgba(
    const uint8_t *y_plane, size_t y_len,
    const uint8_t *uv_plane, size_t uv_len,
    int w, int h, int y_stride, int uv_stride,
    uint8_t *out_rgba
) {
    if (w < 0 || h < 0) return -1;
    int min_uv_stride = (w + 1) & ~1;
    if (y_stride < w || uv_stride < min_uv_stride) return -1;
    if (w == 0 || h == 0) return 0;
    if (!y_plane || !uv_plane || !out_rgba) return -1;

    size_t min_y = (size_t)(h - 1) * (size_t)y_stride + (size_t)w;
    int uv_h = (h + 1) / 2;
    size_t min_uv = (size_t)(uv_h - 1) * (size_t)uv_stride + (size_t)min_uv_stride;
    if (y_len < min_y || uv_len < min_uv) return -1;

#if defined(M11_USE_NEON)
    const int32x4_t v_c128 = vdupq_n_s32(128);
    const uint8x16_t v_a255 = vdupq_n_u8(255);
#endif

    for (int y = 0; y < h; y++) {
        const uint8_t *y_row = y_plane + (size_t)y * (size_t)y_stride;
        const uint8_t *uv_row = uv_plane + (size_t)(y >> 1) * (size_t)uv_stride;
        uint8_t *dst = out_rgba + (size_t)y * (size_t)w * 4u;
        int x = 0;

#if defined(M11_USE_NEON)
        for (; x + 16 <= w; x += 16) {
            uint8x16_t vy8 = vld1q_u8(y_row + x);
            /* Load 8 Cb,Cr pairs = 16 bytes */
            uint8x8x2_t vuv = vld2_u8(uv_row + x);
            /* Duplicate each Cb and Cr to cover pairs of horizontal luma pixels */
            uint8x8_t vcb_lo8 = vzip1_u8(vuv.val[0], vuv.val[0]);
            uint8x8_t vcb_hi8 = vzip2_u8(vuv.val[0], vuv.val[0]);
            uint8x8_t vcr_lo8 = vzip1_u8(vuv.val[1], vuv.val[1]);
            uint8x8_t vcr_hi8 = vzip2_u8(vuv.val[1], vuv.val[1]);

            uint16x8_t vy_lo16 = vmovl_u8(vget_low_u8(vy8));
            uint16x8_t vy_hi16 = vmovl_u8(vget_high_u8(vy8));
            uint16x8_t vcb_lo16 = vmovl_u8(vcb_lo8);
            uint16x8_t vcb_hi16 = vmovl_u8(vcb_hi8);
            uint16x8_t vcr_lo16 = vmovl_u8(vcr_lo8);
            uint16x8_t vcr_hi16 = vmovl_u8(vcr_hi8);

            uint16x4_t r_u16[4], g_u16[4], b_u16[4];
            uint16x4_t y_parts[4] = {
                vget_low_u16(vy_lo16), vget_high_u16(vy_lo16),
                vget_low_u16(vy_hi16), vget_high_u16(vy_hi16)
            };
            uint16x4_t cb_parts[4] = {
                vget_low_u16(vcb_lo16), vget_high_u16(vcb_lo16),
                vget_low_u16(vcb_hi16), vget_high_u16(vcb_hi16)
            };
            uint16x4_t cr_parts[4] = {
                vget_low_u16(vcr_lo16), vget_high_u16(vcr_lo16),
                vget_low_u16(vcr_hi16), vget_high_u16(vcr_hi16)
            };

            for (int k = 0; k < 4; k++) {
                int32x4_t yv = vreinterpretq_s32_u32(vmovl_u16(y_parts[k]));
                int32x4_t cb = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(cb_parts[k])), v_c128);
                int32x4_t cr = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(cr_parts[k])), v_c128);

                int32x4_t r32 = vaddq_s32(yv, vshrq_n_s32(vmulq_n_s32(cr, 359), 8));
                int32x4_t g_term = vaddq_s32(vmulq_n_s32(cb, 88), vmulq_n_s32(cr, 183));
                int32x4_t g32 = vsubq_s32(yv, vshrq_n_s32(g_term, 8));
                int32x4_t b32 = vaddq_s32(yv, vshrq_n_s32(vmulq_n_s32(cb, 454), 8));

                r_u16[k] = vqmovun_s32(r32);
                g_u16[k] = vqmovun_s32(g32);
                b_u16[k] = vqmovun_s32(b32);
            }

            uint8x16x4_t rgba_out;
            rgba_out.val[0] = vcombine_u8(
                vqmovn_u16(vcombine_u16(r_u16[0], r_u16[1])),
                vqmovn_u16(vcombine_u16(r_u16[2], r_u16[3]))
            );
            rgba_out.val[1] = vcombine_u8(
                vqmovn_u16(vcombine_u16(g_u16[0], g_u16[1])),
                vqmovn_u16(vcombine_u16(g_u16[2], g_u16[3]))
            );
            rgba_out.val[2] = vcombine_u8(
                vqmovn_u16(vcombine_u16(b_u16[0], b_u16[1])),
                vqmovn_u16(vcombine_u16(b_u16[2], b_u16[3]))
            );
            rgba_out.val[3] = v_a255;
            vst4q_u8(dst + (size_t)x * 4u, rgba_out);
        }
#elif defined(M11_USE_AVX2)
        for (; x + 8 <= w; x += 8) {
            int32_t y_arr[8], cb_arr[8], cr_arr[8];
            for (int k = 0; k < 8; k++) {
                y_arr[k] = (int32_t)y_row[x + k];
                int uo = (x + k) & ~1;
                cb_arr[k] = (int32_t)uv_row[uo] - 128;
                cr_arr[k] = (int32_t)uv_row[uo + 1] - 128;
            }
            __m256i yv = _mm256_loadu_si256((const __m256i *)y_arr);
            __m256i cb = _mm256_loadu_si256((const __m256i *)cb_arr);
            __m256i cr = _mm256_loadu_si256((const __m256i *)cr_arr);
            __m256i r32 = _mm256_add_epi32(yv, _mm256_srai_epi32(_mm256_mullo_epi32(cr, _mm256_set1_epi32(359)), 8));
            __m256i gt = _mm256_add_epi32(_mm256_mullo_epi32(cb, _mm256_set1_epi32(88)),
                                          _mm256_mullo_epi32(cr, _mm256_set1_epi32(183)));
            __m256i g32 = _mm256_sub_epi32(yv, _mm256_srai_epi32(gt, 8));
            __m256i b32 = _mm256_add_epi32(yv, _mm256_srai_epi32(_mm256_mullo_epi32(cb, _mm256_set1_epi32(454)), 8));
            int32_t ro[8], go[8], bo[8];
            _mm256_storeu_si256((__m256i *)ro, r32);
            _mm256_storeu_si256((__m256i *)go, g32);
            _mm256_storeu_si256((__m256i *)bo, b32);
            for (int k = 0; k < 8; k++) {
                uint8_t *p = dst + (size_t)(x + k) * 4u;
                p[0] = clamp_u8_i32(ro[k]);
                p[1] = clamp_u8_i32(go[k]);
                p[2] = clamp_u8_i32(bo[k]);
                p[3] = 255;
            }
        }
#endif
        for (; x < w; x++) {
            int32_t yv = (int32_t)y_row[x];
            int u_off = x & ~1;
            int32_t cb = (int32_t)uv_row[u_off] - 128;
            int32_t cr = (int32_t)uv_row[u_off + 1] - 128;
            int32_t r = yv + asr8_exact(359 * cr);
            int32_t g = yv - asr8_exact(88 * cb + 183 * cr);
            int32_t b = yv + asr8_exact(454 * cb);
            uint8_t *p = dst + (size_t)x * 4u;
            p[0] = clamp_u8_i32(r);
            p[1] = clamp_u8_i32(g);
            p[2] = clamp_u8_i32(b);
            p[3] = 255;
        }
    }
    return 0;
}

/* =========================================================================
 * 2. RGBA8888 -> NV12 (BT.601 Q8 matrix matching Leica M11 r2y.bin)
 * ========================================================================= */

M11_EXPORT int m11_rgba_to_nv12(
    const uint8_t *rgba, int w, int h,
    uint8_t *y_out, uint8_t *uv_out
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!rgba || !y_out || !uv_out) return -1;

    int uv_w = (w + 1) & ~1;
    int uv_h = (h + 1) / 2;

#if defined(M11_USE_NEON)
    const uint8x8_t v_77 = vdup_n_u8(77);
    const uint8x8_t v_150 = vdup_n_u8(150);
    const uint8x8_t v_29 = vdup_n_u8(29);
#endif

    /* Luma plane */
    for (int y = 0; y < h; y++) {
        const uint8_t *src = rgba + (size_t)y * (size_t)w * 4u;
        uint8_t *dst_y = y_out + (size_t)y * (size_t)w;
        int x = 0;
#if defined(M11_USE_NEON)
        for (; x + 16 <= w; x += 16) {
            uint8x16x4_t px = vld4q_u8(src + (size_t)x * 4u);
            uint16x8_t lo = vmull_u8(vget_low_u8(px.val[0]), v_77);
            lo = vmlal_u8(lo, vget_low_u8(px.val[1]), v_150);
            lo = vmlal_u8(lo, vget_low_u8(px.val[2]), v_29);
            uint16x8_t hi = vmull_u8(vget_high_u8(px.val[0]), v_77);
            hi = vmlal_u8(hi, vget_high_u8(px.val[1]), v_150);
            hi = vmlal_u8(hi, vget_high_u8(px.val[2]), v_29);
            uint8x16_t yv = vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8));
            vst1q_u8(dst_y + x, yv);
        }
#endif
        for (; x < w; x++) {
            const uint8_t *p = src + (size_t)x * 4u;
            int32_t yv = (77 * p[0] + 150 * p[1] + 29 * p[2] + 128) >> 8;
            dst_y[x] = clamp_u8_i32(yv);
        }
    }

    /* Chroma plane (2x2 box average -> interleaved Cb, Cr) */
    for (int cy = 0; cy < uv_h; cy++) {
        int y0 = cy * 2;
        int y1 = (y0 + 1 < h) ? (y0 + 1) : y0;
        const uint8_t *row0 = rgba + (size_t)y0 * (size_t)w * 4u;
        const uint8_t *row1 = rgba + (size_t)y1 * (size_t)w * 4u;
        uint8_t *dst_uv = uv_out + (size_t)cy * (size_t)uv_w;
        int x = 0;

#if defined(M11_USE_NEON)
        for (; x + 16 <= w; x += 16) {
            uint8x16x4_t p0 = vld4q_u8(row0 + (size_t)x * 4u);
            uint8x16x4_t p1 = vld4q_u8(row1 + (size_t)x * 4u);
            uint16x8_t rsum = vaddq_u16(vpaddlq_u8(p0.val[0]), vpaddlq_u8(p1.val[0]));
            uint16x8_t gsum = vaddq_u16(vpaddlq_u8(p0.val[1]), vpaddlq_u8(p1.val[1]));
            uint16x8_t bsum = vaddq_u16(vpaddlq_u8(p0.val[2]), vpaddlq_u8(p1.val[2]));
            /* Rounded average of 4 pixels: (sum + 2) >> 2 */
            int16x8_t ravg = vreinterpretq_s16_u16(vrshrq_n_u16(rsum, 2));
            int16x8_t gavg = vreinterpretq_s16_u16(vrshrq_n_u16(gsum, 2));
            int16x8_t bavg = vreinterpretq_s16_u16(vrshrq_n_u16(bsum, 2));

            /* Cb = 128 + ((-43*R - 85*G + 128*B + 128) >> 8) */
            /* Note: -43*255 - 85*255 = -32640, +128*255 = +32640 -> use int32 to avoid int16 overflow */
            int32x4_t rlo = vmovl_s16(vget_low_s16(ravg));
            int32x4_t rhi = vmovl_s16(vget_high_s16(ravg));
            int32x4_t glo = vmovl_s16(vget_low_s16(gavg));
            int32x4_t ghi = vmovl_s16(vget_high_s16(gavg));
            int32x4_t blo = vmovl_s16(vget_low_s16(bavg));
            int32x4_t bhi = vmovl_s16(vget_high_s16(bavg));

            int32x4_t c128 = vdupq_n_s32(128);
            int32x4_t cb_lo = vaddq_s32(c128, vshrq_n_s32(
                vaddq_s32(vaddq_s32(vmulq_n_s32(rlo, -43), vmulq_n_s32(glo, -85)),
                          vaddq_s32(vshlq_n_s32(blo, 7), c128)), 8));
            int32x4_t cb_hi = vaddq_s32(c128, vshrq_n_s32(
                vaddq_s32(vaddq_s32(vmulq_n_s32(rhi, -43), vmulq_n_s32(ghi, -85)),
                          vaddq_s32(vshlq_n_s32(bhi, 7), c128)), 8));

            int32x4_t cr_lo = vaddq_s32(c128, vshrq_n_s32(
                vaddq_s32(vaddq_s32(vshlq_n_s32(rlo, 7), vmulq_n_s32(glo, -107)),
                          vaddq_s32(vmulq_n_s32(blo, -21), c128)), 8));
            int32x4_t cr_hi = vaddq_s32(c128, vshrq_n_s32(
                vaddq_s32(vaddq_s32(vshlq_n_s32(rhi, 7), vmulq_n_s32(ghi, -107)),
                          vaddq_s32(vmulq_n_s32(bhi, -21), c128)), 8));

            uint8x8x2_t uv_pair;
            uv_pair.val[0] = vqmovn_u16(vcombine_u16(vqmovun_s32(cb_lo), vqmovun_s32(cb_hi)));
            uv_pair.val[1] = vqmovn_u16(vcombine_u16(vqmovun_s32(cr_lo), vqmovun_s32(cr_hi)));
            vst2_u8(dst_uv + x, uv_pair);
        }
#endif
        for (; x < w; x += 2) {
            int x1 = (x + 1 < w) ? (x + 1) : x;
            const uint8_t *a = row0 + (size_t)x * 4u;
            const uint8_t *b = row0 + (size_t)x1 * 4u;
            const uint8_t *c = row1 + (size_t)x * 4u;
            const uint8_t *d = row1 + (size_t)x1 * 4u;
            int32_t r = (a[0] + b[0] + c[0] + d[0] + 2) >> 2;
            int32_t g = (a[1] + b[1] + c[1] + d[1] + 2) >> 2;
            int32_t bl = (a[2] + b[2] + c[2] + d[2] + 2) >> 2;
            int32_t cb = 128 + asr8_exact(-43 * r - 85 * g + 128 * bl + 128);
            int32_t cr = 128 + asr8_exact(128 * r - 107 * g - 21 * bl + 128);
            dst_uv[x] = clamp_u8_i32(cb);
            dst_uv[x + 1] = clamp_u8_i32(cr);
        }
    }
    return 0;
}

/* =========================================================================
 * 3. OSD Alpha Blending (bit-exact with m11lab/lut.py blend_osd_over_rgba)
 * ========================================================================= */

M11_EXPORT int m11_blend_osd_over_rgba(
    const uint8_t *bg, const uint8_t *osd, int w, int h, uint8_t *out
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!bg || !osd || !out) return -1;

    size_t npixels = (size_t)w * (size_t)h;
    size_t i = 0;

#if defined(M11_USE_NEON)
    const uint8x16_t v_255 = vdupq_n_u8(255);
    const uint16x8_t v_128 = vdupq_n_u16(128);
    for (; i + 16 <= npixels; i += 16) {
        size_t off = i * 4u;
        uint8x16x4_t b = vld4q_u8(bg + off);
        uint8x16x4_t o = vld4q_u8(osd + off);
        uint8x16_t a = o.val[3];
        uint8x16_t inv = vsubq_u8(v_255, a);

        uint8x8_t a_lo = vget_low_u8(a);
        uint8x8_t a_hi = vget_high_u8(a);
        uint8x8_t inv_lo = vget_low_u8(inv);
        uint8x8_t inv_hi = vget_high_u8(inv);

        uint8x16x4_t res;
        for (int c = 0; c < 3; c++) {
            uint16x8_t t_lo = vmlal_u8(vmull_u8(vget_low_u8(o.val[c]), a_lo),
                                       vget_low_u8(b.val[c]), inv_lo);
            uint16x8_t t_hi = vmlal_u8(vmull_u8(vget_high_u8(o.val[c]), a_hi),
                                       vget_high_u8(b.val[c]), inv_hi);
            uint16x8_t u_lo = vaddq_u16(t_lo, v_128);
            uint16x8_t u_hi = vaddq_u16(t_hi, v_128);
            uint8x8_t r_lo = vshrn_n_u16(vsraq_n_u16(u_lo, u_lo, 8), 8);
            uint8x8_t r_hi = vshrn_n_u16(vsraq_n_u16(u_hi, u_hi, 8), 8);
            res.val[c] = vcombine_u8(r_lo, r_hi);
        }
        /* Keep bg alpha when osd alpha == 0, else 255 */
        res.val[3] = vorrq_u8(b.val[3], vtstq_u8(a, a));
        vst4q_u8(out + off, res);
    }
#endif
    for (; i < npixels; i++) {
        size_t off = i * 4u;
        uint32_t a = osd[off + 3];
        if (a == 0) {
            out[off] = bg[off];
            out[off + 1] = bg[off + 1];
            out[off + 2] = bg[off + 2];
            out[off + 3] = bg[off + 3];
        } else if (a == 255) {
            out[off] = osd[off];
            out[off + 1] = osd[off + 1];
            out[off + 2] = osd[off + 2];
            out[off + 3] = 255;
        } else {
            uint32_t inv = 255u - a;
            out[off]     = (uint8_t)((osd[off] * a + bg[off] * inv + 127u) / 255u);
            out[off + 1] = (uint8_t)((osd[off + 1] * a + bg[off + 1] * inv + 127u) / 255u);
            out[off + 2] = (uint8_t)((osd[off + 2] * a + bg[off + 2] * inv + 127u) / 255u);
            out[off + 3] = 255;
        }
    }
    return 0;
}

/* =========================================================================
 * 4. 1D & 3D .cube LUT Application on RGBA8888
 * ========================================================================= */

M11_EXPORT int m11_apply_lut1d_rgba(
    const uint8_t *rgba, size_t npixels,
    const uint8_t *rmap, const uint8_t *gmap, const uint8_t *bmap,
    uint8_t *out
) {
    if (npixels == 0) return 0;
    if (!rgba || !rmap || !gmap || !bmap || !out) return -1;
    for (size_t i = 0; i < npixels; i++) {
        size_t off = i * 4u;
        out[off]     = rmap[rgba[off]];
        out[off + 1] = gmap[rgba[off + 1]];
        out[off + 2] = bmap[rgba[off + 2]];
        out[off + 3] = rgba[off + 3];
    }
    return 0;
}

M11_EXPORT int m11_apply_cube_lut_3d_rgba(
    const uint8_t *rgba, size_t npixels,
    const float *table_rgb, int size,
    double dmin_r, double dmin_g, double dmin_b,
    double dmax_r, double dmax_g, double dmax_b,
    uint8_t *out
) {
    if (size < 2 || size > 256) return -1;
    if (!(dmin_r < dmax_r) || !(dmin_g < dmax_g) || !(dmin_b < dmax_b)) return -1;
    if (npixels == 0) return 0;
    if (!rgba || !table_rgb || !out) return -1;

    int s = size - 1;
    int n2 = size * size;
    size_t n3 = (size_t)size * (size_t)size * (size_t)size;

    /* Precompute 256-entry axis lookup tables */
    int r_i0[256], r_i1[256], g_i0[256], g_i1[256], b_i0[256], b_i1[256];
    float r_f[256], g_f[256], b_f[256];
    double dmin[3] = {dmin_r, dmin_g, dmin_b};
    double dmax[3] = {dmax_r, dmax_g, dmax_b};

#if defined(M11_USE_NEON)
    /* Pack RGB table into 4-float aligned entries for single-vector trilinear FMA */
    float *tbl4 = (float *)malloc(n3 * 4u * sizeof(float));
    if (tbl4) {
        for (size_t k = 0; k < n3; k++) {
            tbl4[k * 4u + 0] = table_rgb[k * 3u + 0];
            tbl4[k * 4u + 1] = table_rgb[k * 3u + 1];
            tbl4[k * 4u + 2] = table_rgb[k * 3u + 2];
            tbl4[k * 4u + 3] = 0.0f;
        }
        int stride_c[3] = {4, size * 4, n2 * 4};
        int *i0_arr[3] = {r_i0, g_i0, b_i0};
        int *i1_arr[3] = {r_i1, g_i1, b_i1};
        float *f_arr[3] = {r_f, g_f, b_f};
        for (int c = 0; c < 3; c++) {
            double span = dmax[c] - dmin[c];
            for (int v = 0; v < 256; v++) {
                double vn = ((double)v / 255.0 - dmin[c]) / span;
                if (vn < 0.0) vn = 0.0;
                if (vn > 1.0) vn = 1.0;
                double pos = vn * (double)s;
                int i0 = (int)pos;
                if (i0 > s) i0 = s;
                int i1 = i0 + 1;
                if (i1 > s) i1 = s;
                i0_arr[c][v] = i0 * stride_c[c];
                i1_arr[c][v] = i1 * stride_c[c];
                f_arr[c][v] = (float)(pos - (double)i0);
            }
        }

        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_255 = vdupq_n_f32(255.0f);
        const float32x4_t v_half = vdupq_n_f32(0.5f);

        for (size_t i = 0; i < npixels; i++) {
            size_t off = i * 4u;
            uint8_t rv = rgba[off];
            uint8_t gv = rgba[off + 1];
            uint8_t bv = rgba[off + 2];

            int r0 = r_i0[rv], r1 = r_i1[rv];
            int g0 = g_i0[gv], g1 = g_i1[gv];
            int b0 = b_i0[bv], b1 = b_i1[bv];
            float fr = r_f[rv], fg = g_f[gv], fb = b_f[bv];

            float32x4_t c000 = vld1q_f32(tbl4 + r0 + g0 + b0);
            float32x4_t c100 = vld1q_f32(tbl4 + r1 + g0 + b0);
            float32x4_t c010 = vld1q_f32(tbl4 + r0 + g1 + b0);
            float32x4_t c110 = vld1q_f32(tbl4 + r1 + g1 + b0);
            float32x4_t c001 = vld1q_f32(tbl4 + r0 + g0 + b1);
            float32x4_t c101 = vld1q_f32(tbl4 + r1 + g0 + b1);
            float32x4_t c011 = vld1q_f32(tbl4 + r0 + g1 + b1);
            float32x4_t c111 = vld1q_f32(tbl4 + r1 + g1 + b1);

            float32x4_t c00 = vfmaq_n_f32(c000, vsubq_f32(c100, c000), fr);
            float32x4_t c10 = vfmaq_n_f32(c010, vsubq_f32(c110, c010), fr);
            float32x4_t c01 = vfmaq_n_f32(c001, vsubq_f32(c101, c001), fr);
            float32x4_t c11 = vfmaq_n_f32(c011, vsubq_f32(c111, c011), fr);

            float32x4_t c0 = vfmaq_n_f32(c00, vsubq_f32(c10, c00), fg);
            float32x4_t c1 = vfmaq_n_f32(c01, vsubq_f32(c11, c01), fg);

            float32x4_t res = vfmaq_n_f32(c0, vsubq_f32(c1, c0), fb);
            res = vminq_f32(vmaxq_f32(res, v_zero), v_one);
            res = vfmaq_f32(v_half, res, v_255);
            uint32x4_t u32 = vcvtq_u32_f32(res);

            out[off]     = (uint8_t)vgetq_lane_u32(u32, 0);
            out[off + 1] = (uint8_t)vgetq_lane_u32(u32, 1);
            out[off + 2] = (uint8_t)vgetq_lane_u32(u32, 2);
            out[off + 3] = rgba[off + 3];
        }
        free(tbl4);
        return 0;
    }
#endif

    /* Scalar fallback */
    (void)n3;
    int stride_c[3] = {3, size * 3, n2 * 3};
    int *i0_arr[3] = {r_i0, g_i0, b_i0};
    int *i1_arr[3] = {r_i1, g_i1, b_i1};
    float *f_arr[3] = {r_f, g_f, b_f};
    for (int c = 0; c < 3; c++) {
        double span = dmax[c] - dmin[c];
        for (int v = 0; v < 256; v++) {
            double vn = ((double)v / 255.0 - dmin[c]) / span;
            if (vn < 0.0) vn = 0.0;
            if (vn > 1.0) vn = 1.0;
            double pos = vn * (double)s;
            int i0 = (int)pos;
            if (i0 > s) i0 = s;
            int i1 = i0 + 1;
            if (i1 > s) i1 = s;
            i0_arr[c][v] = i0 * stride_c[c];
            i1_arr[c][v] = i1 * stride_c[c];
            f_arr[c][v] = (float)(pos - (double)i0);
        }
    }

    for (size_t i = 0; i < npixels; i++) {
        size_t off = i * 4u;
        uint8_t rv = rgba[off];
        uint8_t gv = rgba[off + 1];
        uint8_t bv = rgba[off + 2];
        int r0 = r_i0[rv], r1 = r_i1[rv];
        int g0 = g_i0[gv], g1 = g_i1[gv];
        int b0 = b_i0[bv], b1 = b_i1[bv];
        float fr = r_f[rv], fg = g_f[gv], fb = b_f[bv];

        const float *p000 = table_rgb + r0 + g0 + b0;
        const float *p100 = table_rgb + r1 + g0 + b0;
        const float *p010 = table_rgb + r0 + g1 + b0;
        const float *p110 = table_rgb + r1 + g1 + b0;
        const float *p001 = table_rgb + r0 + g0 + b1;
        const float *p101 = table_rgb + r1 + g0 + b1;
        const float *p011 = table_rgb + r0 + g1 + b1;
        const float *p111 = table_rgb + r1 + g1 + b1;

        for (int c = 0; c < 3; c++) {
            float c00 = p000[c] + (p100[c] - p000[c]) * fr;
            float c10 = p010[c] + (p110[c] - p010[c]) * fr;
            float c01 = p001[c] + (p101[c] - p001[c]) * fr;
            float c11 = p011[c] + (p111[c] - p011[c]) * fr;
            float c0 = c00 + (c10 - c00) * fg;
            float c1 = c01 + (c11 - c01) * fg;
            out[off + (size_t)c] = clamp_u8_f32(clamp01_f32(c0 + (c1 - c0) * fb));
        }
        out[off + 3] = rgba[off + 3];
    }
    return 0;
}

/* =========================================================================
 * 5. Film Effects (Contrast, Color Chrome, Color Chrome Blue, Film Grain)
 * ========================================================================= */

M11_EXPORT int m11_apply_film_effects_rgba(
    const uint8_t *rgba, int w, int h,
    double color_chrome, double color_chrome_blue,
    double grain, int grain_large,
    double contrast, uint32_t seed,
    uint8_t *out
) {
    if (w <= 0 || h <= 0 || !rgba || !out) return -1;
    size_t nbytes = (size_t)w * (size_t)h * 4u;

    if (color_chrome <= 0.0 && color_chrome_blue <= 0.0 && grain <= 0.0 && contrast == 0.0) {
        if (out != rgba) memcpy(out, rgba, nbytes);
        return 0;
    }

    uint8_t contrast_lut[256];
    int use_contrast = (contrast != 0.0);
    if (use_contrast) {
        double c_amt = contrast < -2.0 ? -2.0 : (contrast > 2.0 ? 2.0 : contrast);
        double strength = c_amt * 0.30;
        for (int i = 0; i < 256; i++) {
            double x = (double)i / 255.0;
            double smooth = x * x * (3.0 - 2.0 * x);
            double y = x * (1.0 - strength) + smooth * strength;
            if (y < 0.0) y = 0.0;
            if (y > 1.0) y = 1.0;
            int iv = (int)(y * 255.0 + 0.5);
            contrast_lut[i] = clamp_u8_i32(iv);
        }
    }

    double cc = (color_chrome < 0.0 ? 0.0 : (color_chrome > 1.0 ? 1.0 : color_chrome)) * 0.32;
    double ccb = (color_chrome_blue < 0.0 ? 0.0 : (color_chrome_blue > 1.0 ? 1.0 : color_chrome_blue)) * 0.36;
    double gr = (grain < 0.0 ? 0.0 : (grain > 1.0 ? 1.0 : grain)) * 28.0;

    uint32_t rng = (seed ^ 0x9E3779B9u);
    if (rng == 0u) rng = 1u;

    float *noise_row = NULL;
    if (gr > 0.0) {
        int nlen = grain_large ? ((w + 1) / 2) : w;
        noise_row = (float *)malloc((size_t)nlen * sizeof(float));
        if (!noise_row) return -2;
    }

    const float inv255 = 1.0f / 255.0f;
#if defined(M11_USE_NEON)
    const float cc_f = (float)cc;
    const float ccb_f = (float)ccb;
    const float gr_f = (float)gr;
    const float inv65280 = 1.0f / 65280.0f;
#endif

    for (int y = 0; y < h; y++) {
        const uint8_t *src = rgba + (size_t)y * (size_t)w * 4u;
        uint8_t *dst = out + (size_t)y * (size_t)w * 4u;

        if (gr > 0.0) {
            if (grain_large) {
                if ((y & 1) == 0) {
                    int tile_w = (w + 1) / 2;
                    for (int tx = 0; tx < tile_w; tx++) {
                        rng ^= (rng << 13);
                        rng ^= (rng >> 17);
                        rng ^= (rng << 5);
                        int diff = (int)(rng & 0xFFu) - (int)((rng >> 8) & 0xFFu);
                        noise_row[tx] = (float)diff * inv255;
                    }
                }
            } else {
                for (int x = 0; x < w; x++) {
                    rng ^= (rng << 13);
                    rng ^= (rng >> 17);
                    rng ^= (rng << 5);
                    int diff = (int)(rng & 0xFFu) - (int)((rng >> 8) & 0xFFu);
                    noise_row[x] = (float)diff * inv255;
                }
            }
        }

        int x = 0;
#if defined(M11_USE_NEON)
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_half = vdupq_n_f32(0.5f);
        const float32x4_t v_inv255 = vdupq_n_f32(inv255);
        const float32x4_t v_inv65280 = vdupq_n_f32(inv65280);
        const float32x4_t v_cc = vdupq_n_f32(cc_f);
        const float32x4_t v_ccb = vdupq_n_f32(ccb_f);
        const float32x4_t v_gr4 = vdupq_n_f32(gr_f * 4.0f);
        const float32x4_t v_77 = vdupq_n_f32(77.0f);
        const float32x4_t v_150 = vdupq_n_f32(150.0f);
        const float32x4_t v_29 = vdupq_n_f32(29.0f);
        const int32x4_t v_i0 = vdupq_n_s32(0);
        const int32x4_t v_i255 = vdupq_n_s32(255);

        for (; x + 4 <= w; x += 4) {
            uint8_t rb[4], gb[4], bb[4], ab[4];
            for (int k = 0; k < 4; k++) {
                const uint8_t *p = src + (size_t)(x + k) * 4u;
                rb[k] = use_contrast ? contrast_lut[p[0]] : p[0];
                gb[k] = use_contrast ? contrast_lut[p[1]] : p[1];
                bb[k] = use_contrast ? contrast_lut[p[2]] : p[2];
                ab[k] = p[3];
            }
            float32x4_t rf = {(float)rb[0], (float)rb[1], (float)rb[2], (float)rb[3]};
            float32x4_t gf = {(float)gb[0], (float)gb[1], (float)gb[2], (float)gb[3]};
            float32x4_t bf = {(float)bb[0], (float)bb[1], (float)bb[2], (float)bb[3]};

            if (cc > 0.0 || ccb > 0.0) {
                float32x4_t mx = vmaxq_f32(rf, vmaxq_f32(gf, bf));
                float32x4_t mn = vminq_f32(rf, vminq_f32(gf, bf));
                uint32x4_t m_pos = vcgtq_f32(mx, v_zero);
                float32x4_t factor = v_one;
                if (cc > 0.0) {
                    float32x4_t sat = vmulq_f32(vsubq_f32(mx, mn), v_inv255);
                    factor = vmulq_f32(factor, vmlsq_f32(v_one, v_cc, vmulq_f32(sat, sat)));
                }
                if (ccb > 0.0) {
                    float32x4_t d1 = vsubq_f32(bf, rf);
                    float32x4_t d2 = vsubq_f32(vaddq_f32(bf, bf), vaddq_f32(rf, gf));
                    uint32x4_t bmask = vandq_u32(vcgtq_f32(d1, v_zero), vcgtq_f32(d2, v_zero));
                    float32x4_t bdom = vmulq_f32(vminq_f32(d1, d2), v_inv255);
                    float32x4_t f_ccb = vmlsq_f32(v_one, v_ccb, vmulq_f32(bdom, bdom));
                    factor = vbslq_f32(bmask, vmulq_f32(factor, f_ccb), factor);
                }
                factor = vbslq_f32(m_pos, factor, v_one);
                rf = vcvtq_f32_s32(vcvtq_s32_f32(vfmaq_f32(v_half, rf, factor)));
                gf = vcvtq_f32_s32(vcvtq_s32_f32(vfmaq_f32(v_half, gf, factor)));
                bf = vcvtq_f32_s32(vcvtq_s32_f32(vfmaq_f32(v_half, bf, factor)));
            }

            int32x4_t ri = vcvtq_s32_f32(rf);
            int32x4_t gi = vcvtq_s32_f32(gf);
            int32x4_t bi = vcvtq_s32_f32(bf);

            if (gr > 0.0) {
                float nf_arr[4];
                if (grain_large) {
                    nf_arr[0] = noise_row[x >> 1];
                    nf_arr[1] = noise_row[(x + 1) >> 1];
                    nf_arr[2] = noise_row[(x + 2) >> 1];
                    nf_arr[3] = noise_row[(x + 3) >> 1];
                } else {
                    nf_arr[0] = noise_row[x];
                    nf_arr[1] = noise_row[x + 1];
                    nf_arr[2] = noise_row[x + 2];
                    nf_arr[3] = noise_row[x + 3];
                }
                float32x4_t nf = vld1q_f32(nf_arr);
                float32x4_t luma = vmulq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(rf, v_77), gf, v_150), bf, v_29),
                    v_inv65280
                );
                float32x4_t w_gr = vmulq_f32(vmulq_f32(luma, vsubq_f32(v_one, luma)), v_gr4);
                int32x4_t delta = vcvtnq_s32_f32(vmulq_f32(nf, w_gr));
                ri = vminq_s32(vmaxq_s32(vaddq_s32(ri, delta), v_i0), v_i255);
                gi = vminq_s32(vmaxq_s32(vaddq_s32(gi, delta), v_i0), v_i255);
                bi = vminq_s32(vmaxq_s32(vaddq_s32(bi, delta), v_i0), v_i255);
            }

            int32_t ro[4], go[4], bo[4];
            vst1q_s32(ro, ri);
            vst1q_s32(go, gi);
            vst1q_s32(bo, bi);
            for (int k = 0; k < 4; k++) {
                uint8_t *q = dst + (size_t)(x + k) * 4u;
                q[0] = (uint8_t)ro[k];
                q[1] = (uint8_t)go[k];
                q[2] = (uint8_t)bo[k];
                q[3] = ab[k];
            }
        }
#endif
        for (; x < w; x++) {
            const uint8_t *p = src + (size_t)x * 4u;
            int32_t r = use_contrast ? contrast_lut[p[0]] : p[0];
            int32_t g = use_contrast ? contrast_lut[p[1]] : p[1];
            int32_t b = use_contrast ? contrast_lut[p[2]] : p[2];

            if (cc > 0.0 || ccb > 0.0) {
                int32_t mx = r >= g ? (r >= b ? r : b) : (g >= b ? g : b);
                int32_t mn = r <= g ? (r <= b ? r : b) : (g <= b ? g : b);
                if (mx > 0) {
                    double factor = 1.0;
                    if (cc > 0.0) {
                        double sat = (double)(mx - mn) / 255.0;
                        factor *= 1.0 - cc * sat * sat;
                    }
                    if (ccb > 0.0 && b > r && (2 * b > r + g)) {
                        int32_t d1 = b - r;
                        int32_t d2 = 2 * b - r - g;
                        double bdom = (double)(d1 < d2 ? d1 : d2) / 255.0;
                        factor *= 1.0 - ccb * bdom * bdom;
                    }
                    if (factor != 1.0) {
                        r = (int32_t)((double)r * factor + 0.5);
                        g = (int32_t)((double)g * factor + 0.5);
                        b = (int32_t)((double)b * factor + 0.5);
                    }
                }
            }
            if (gr > 0.0) {
                double noise = (double)(grain_large ? noise_row[x >> 1] : noise_row[x]);
                double luma = (double)(r * 77 + g * 150 + b * 29) / 65280.0;
                double weight = 4.0 * luma * (1.0 - luma);
                int32_t delta = round_half_even_f64(noise * gr * weight);
                r = clamp_u8_i32(r + delta);
                g = clamp_u8_i32(g + delta);
                b = clamp_u8_i32(b + delta);
            }
            uint8_t *q = dst + (size_t)x * 4u;
            q[0] = (uint8_t)r;
            q[1] = (uint8_t)g;
            q[2] = (uint8_t)b;
            q[3] = p[3];
        }
    }

    free(noise_row);
    return 0;
}

/* =========================================================================
 * 6. Fast Baseline JPEG (SOF0) -> NV12 Decoder with NEON 8x8 IDCT
 * ========================================================================= */

static const uint8_t JPEG_ZIGZAG[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

static int g_jpeg_cos_init = 0;
static float g_jpeg_cos[8][8];

static void jpeg_init_cos(void) {
    if (g_jpeg_cos_init) return;
    const double pi = 3.14159265358979323846;
    const double inv_sqrt2 = 0.70710678118654752440;
    for (int u = 0; u < 8; u++) {
        double alpha = (u == 0) ? (0.5 * inv_sqrt2) : 0.5;
        for (int x = 0; x < 8; x++) {
            g_jpeg_cos[u][x] = (float)(alpha * cos((2 * x + 1) * u * pi / 16.0));
        }
    }
    g_jpeg_cos_init = 1;
}

static void jpeg_idct_8x8(const int32_t block[64], int last_nz, uint8_t out[64]) {
    if (last_nz == 0) {
        int32_t v = (int32_t)floorf((float)block[0] * 0.125f + 128.5f);
        uint8_t uv = clamp_u8_i32(v);
        memset(out, uv, 64);
        return;
    }

#if defined(M11_USE_NEON)
    float32x4_t c_lo[8], c_hi[8];
    for (int u = 0; u < 8; u++) {
        c_lo[u] = vld1q_f32(&g_jpeg_cos[u][0]);
        c_hi[u] = vld1q_f32(&g_jpeg_cos[u][4]);
    }
    float tmp[64];
    for (int r = 0; r < 8; r++) {
        const int32_t *br = block + r * 8;
        int32_t or_all = br[0] | br[1] | br[2] | br[3] | br[4] | br[5] | br[6] | br[7];
        if (or_all == 0) {
            vst1q_f32(tmp + r * 8, vdupq_n_f32(0.0f));
            vst1q_f32(tmp + r * 8 + 4, vdupq_n_f32(0.0f));
            continue;
        }
        int32_t or_ac = br[1] | br[2] | br[3] | br[4] | br[5] | br[6] | br[7];
        if (or_ac == 0) {
            float32x4_t dc = vdupq_n_f32((float)br[0] * g_jpeg_cos[0][0]);
            vst1q_f32(tmp + r * 8, dc);
            vst1q_f32(tmp + r * 8 + 4, dc);
            continue;
        }
        float32x4_t slo = vmulq_n_f32(c_lo[0], (float)br[0]);
        float32x4_t shi = vmulq_n_f32(c_hi[0], (float)br[0]);
        for (int u = 1; u < 8; u++) {
            if (br[u]) {
                float bu = (float)br[u];
                slo = vfmaq_n_f32(slo, c_lo[u], bu);
                shi = vfmaq_n_f32(shi, c_hi[u], bu);
            }
        }
        vst1q_f32(tmp + r * 8, slo);
        vst1q_f32(tmp + r * 8 + 4, shi);
    }

    /* Column 1D IDCT: process 4 columns at a time (0..3 and 4..7) */
    const float32x4_t v_128_5 = vdupq_n_f32(128.5f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_255 = vdupq_n_f32(255.0f);
    for (int col_blk = 0; col_blk < 8; col_blk += 4) {
        float32x4_t t[8];
        for (int u = 0; u < 8; u++) {
            t[u] = vld1q_f32(tmp + u * 8 + col_blk);
        }
        for (int y = 0; y < 8; y++) {
            float32x4_t acc = vmulq_n_f32(t[0], g_jpeg_cos[0][y]);
            acc = vfmaq_n_f32(acc, t[1], g_jpeg_cos[1][y]);
            acc = vfmaq_n_f32(acc, t[2], g_jpeg_cos[2][y]);
            acc = vfmaq_n_f32(acc, t[3], g_jpeg_cos[3][y]);
            acc = vfmaq_n_f32(acc, t[4], g_jpeg_cos[4][y]);
            acc = vfmaq_n_f32(acc, t[5], g_jpeg_cos[5][y]);
            acc = vfmaq_n_f32(acc, t[6], g_jpeg_cos[6][y]);
            acc = vfmaq_n_f32(acc, t[7], g_jpeg_cos[7][y]);
            acc = vminq_f32(vmaxq_f32(vaddq_f32(acc, v_128_5), v_zero), v_255);
            uint32x4_t u32 = vcvtq_u32_f32(acc);
            uint8_t *dst = out + y * 8 + col_blk;
            dst[0] = (uint8_t)vgetq_lane_u32(u32, 0);
            dst[1] = (uint8_t)vgetq_lane_u32(u32, 1);
            dst[2] = (uint8_t)vgetq_lane_u32(u32, 2);
            dst[3] = (uint8_t)vgetq_lane_u32(u32, 3);
        }
    }
#else
    float tmp[64];
    for (int r = 0; r < 8; r++) {
        const int32_t *br = block + r * 8;
        int32_t or_all = br[0] | br[1] | br[2] | br[3] | br[4] | br[5] | br[6] | br[7];
        if (or_all == 0) {
            for (int x = 0; x < 8; x++) tmp[r * 8 + x] = 0.0f;
            continue;
        }
        int32_t or_ac = br[1] | br[2] | br[3] | br[4] | br[5] | br[6] | br[7];
        if (or_ac == 0) {
            float dc = (float)br[0] * g_jpeg_cos[0][0];
            for (int x = 0; x < 8; x++) tmp[r * 8 + x] = dc;
            continue;
        }
        for (int x = 0; x < 8; x++) {
            tmp[r * 8 + x] =
                (float)br[0] * g_jpeg_cos[0][x] + (float)br[1] * g_jpeg_cos[1][x] +
                (float)br[2] * g_jpeg_cos[2][x] + (float)br[3] * g_jpeg_cos[3][x] +
                (float)br[4] * g_jpeg_cos[4][x] + (float)br[5] * g_jpeg_cos[5][x] +
                (float)br[6] * g_jpeg_cos[6][x] + (float)br[7] * g_jpeg_cos[7][x];
        }
    }
    for (int col = 0; col < 8; col++) {
        float t0 = tmp[col],      t1 = tmp[col + 8],  t2 = tmp[col + 16], t3 = tmp[col + 24];
        float t4 = tmp[col + 32], t5 = tmp[col + 40], t6 = tmp[col + 48], t7 = tmp[col + 56];
        for (int y = 0; y < 8; y++) {
            float val =
                t0 * g_jpeg_cos[0][y] + t1 * g_jpeg_cos[1][y] +
                t2 * g_jpeg_cos[2][y] + t3 * g_jpeg_cos[3][y] +
                t4 * g_jpeg_cos[4][y] + t5 * g_jpeg_cos[5][y] +
                t6 * g_jpeg_cos[6][y] + t7 * g_jpeg_cos[7][y];
            int32_t iv = (int32_t)floorf(val + 128.5f);
            out[y * 8 + col] = clamp_u8_i32(iv);
        }
    }
#endif
}

typedef struct {
    int valid;
    int16_t fast_sym[256];
    uint8_t fast_len[256];
    int32_t mincode[17];
    int32_t maxcode[17];
    int32_t valptr[17];
    uint8_t symbols[256];
} JpegHuff;

static int jpeg_build_huff(JpegHuff *h, const uint8_t counts[16], const uint8_t *syms, int total) {
    if (total > 256) return -1;
    memset(h, 0, sizeof(*h));
    for (int i = 0; i < 256; i++) h->fast_sym[i] = -1;
    if (total > 0) memcpy(h->symbols, syms, (size_t)total);

    int32_t code = 0;
    int idx = 0;
    for (int bl = 1; bl <= 16; bl++) {
        int cnt = counts[bl - 1];
        int32_t limit = 1 << bl;
        if (cnt > 0) {
            h->mincode[bl] = code;
            h->valptr[bl] = idx;
            for (int k = 0; k < cnt; k++) {
                if (code >= limit) return -1;
                uint8_t sym = syms[idx++];
                if (bl <= 8) {
                    int pad = 8 - bl;
                    int base = code << pad;
                    int fill_n = 1 << pad;
                    for (int f = 0; f < fill_n; f++) {
                        h->fast_sym[base | f] = (int16_t)sym;
                        h->fast_len[base | f] = (uint8_t)bl;
                    }
                }
                code++;
            }
            h->maxcode[bl] = code - 1;
        } else {
            h->maxcode[bl] = -1;
        }
        code <<= 1;
    }
    h->valid = 1;
    return 0;
}

typedef struct {
    const uint8_t *data;
    size_t pos;
    size_t end;
    uint64_t buf;
    int bits;
    int pad_bits;
} JpegBitReader;

static inline void jbr_fill(JpegBitReader *br, int need) {
    while (br->bits < need) {
        uint8_t b = 0;
        if (br->pos >= br->end) {
            br->buf = (br->buf << 8);
            br->bits += 8;
            br->pad_bits += 8;
            continue;
        }
        b = br->data[br->pos++];
        if (b == 0xFF) {
            if (br->pos < br->end) {
                uint8_t nxt = br->data[br->pos];
                if (nxt == 0x00) {
                    br->pos++;
                } else {
                    br->pos--;
                    b = 0;
                    br->pad_bits += 8;
                }
            } else {
                br->pos--;
                b = 0;
                br->pad_bits += 8;
            }
        }
        br->buf = (br->buf << 8) | (uint64_t)b;
        br->bits += 8;
    }
}

static inline int jbr_get_bits(JpegBitReader *br, int n, int32_t *out) {
    if (n == 0) {
        *out = 0;
        return 0;
    }
    if (br->bits < n) jbr_fill(br, n);
    if (br->bits - br->pad_bits < n) return -1;
    br->bits -= n;
    uint64_t mask = (1ULL << n) - 1ULL;
    *out = (int32_t)((br->buf >> br->bits) & mask);
    br->buf &= (br->bits == 64) ? ~0ULL : ((1ULL << br->bits) - 1ULL);
    return 0;
}

static inline int jbr_decode_huff(JpegBitReader *br, const JpegHuff *h, int *out_sym) {
    if (br->bits < 16) jbr_fill(br, 16);
    int real_bits = br->bits - br->pad_bits;
    if (real_bits <= 0) return -1;
    uint32_t top8 = (uint32_t)((br->buf >> (br->bits - 8)) & 0xFFu);
    int16_t sym = h->fast_sym[top8];
    if (sym >= 0) {
        int len = h->fast_len[top8];
        if (len > real_bits) return -1;
        br->bits -= len;
        br->buf &= (1ULL << br->bits) - 1ULL;
        *out_sym = (int)sym;
        return 0;
    }
    for (int len = 9; len <= 16; len++) {
        if (len > real_bits) return -1;
        int32_t code = (int32_t)((br->buf >> (br->bits - len)) & ((1ULL << len) - 1ULL));
        if (h->maxcode[len] >= 0 && code >= h->mincode[len] && code <= h->maxcode[len]) {
            int idx = h->valptr[len] + (code - h->mincode[len]);
            br->bits -= len;
            br->buf &= (1ULL << br->bits) - 1ULL;
            *out_sym = (int)h->symbols[idx];
            return 0;
        }
    }
    return -2;
}

static int jbr_align_restart(JpegBitReader *br, int expected_rst) {
    br->buf = 0;
    br->bits = 0;
    br->pad_bits = 0;
    while (br->pos + 1 < br->end) {
        if (br->data[br->pos] == 0xFF) {
            uint8_t nxt = br->data[br->pos + 1];
            if (nxt == 0xFF) {
                br->pos++;
                continue;
            }
            if (nxt == 0x00) {
                br->pos += 2;
                continue;
            }
            if (nxt >= 0xD0 && nxt <= 0xD7) {
                if (expected_rst >= 0 && (int)nxt != expected_rst) return -2;
                br->pos += 2;
                return 0;
            }
            return -1;
        }
        br->pos++;
    }
    return -1;
}

static size_t jbr_finish_scan_pos(const JpegBitReader *br) {
    size_t p = br->pos;
    while (p < br->end) {
        if (br->data[p] == 0xFF) {
            if (p + 1 < br->end && br->data[p + 1] == 0x00) {
                p += 2;
                continue;
            }
            return p;
        }
        p++;
    }
    return br->end;
}

static inline int32_t jpeg_extend(int32_t bits, int size) {
    if (size == 0) return 0;
    if (bits < (1 << (size - 1))) return bits - ((1 << size) - 1);
    return bits;
}

/* Real dequantized coefficients stay within about +/-2^15. Crafted tables can exceed
 * int32, so clamp to a range the IDCT can sum safely (jpeg.py uses the same limit). */
#define JPEG_COEFF_LIMIT (1 << 20)

static inline int32_t jpeg_dequant(int64_t v, uint16_t q) {
    v *= (int64_t)q;
    if (v > JPEG_COEFF_LIMIT) return JPEG_COEFF_LIMIT;
    if (v < -JPEG_COEFF_LIMIT) return -JPEG_COEFF_LIMIT;
    return (int32_t)v;
}

static int jpeg_decode_block(
    JpegBitReader *br, const JpegHuff *dc_tbl, const JpegHuff *ac_tbl,
    const uint16_t qt[64], int64_t *prev_dc, uint8_t px_out[64]
) {
    int32_t block[64];
    memset(block, 0, sizeof(block));

    int s = 0;
    int rc = jbr_decode_huff(br, dc_tbl, &s);
    if (rc != 0) return rc;
    if (s > 15) return -3;
    int32_t bits = 0;
    if (jbr_get_bits(br, s, &bits) != 0) return -1;
    int64_t dc = *prev_dc + jpeg_extend(bits, s);
    *prev_dc = dc;
    block[0] = jpeg_dequant(dc, qt[0]);

    int last_nz = 0;
    int k = 1;
    while (k < 64) {
        int rs = 0;
        rc = jbr_decode_huff(br, ac_tbl, &rs);
        if (rc != 0) return rc;
        if (rs == 0) break;
        int run = rs >> 4;
        int size = rs & 0x0F;
        if (size == 0) {
            if (run == 15) {
                k += 16;
                continue;
            }
            break;
        }
        k += run;
        if (k >= 64) break;
        if (jbr_get_bits(br, size, &bits) != 0) return -1;
        int32_t val = jpeg_extend(bits, size);
        block[JPEG_ZIGZAG[k]] = jpeg_dequant(val, qt[k]);
        last_nz = k;
        k++;
    }
    jpeg_idct_8x8(block, last_nz, px_out);
    return 0;
}

static void jpeg_place_block(
    const uint8_t px[64], int comp_idx, int bx_comp, int by_comp,
    int max_h, int max_v, int hs, int vs,
    int width, int height, int uv_w, int uv_h,
    uint8_t *y_plane, uint8_t *uv_plane
) {
    int div_x = (max_h % hs == 0);
    int div_y = (max_v % vs == 0);
    if (comp_idx == 0) {
        if (hs == max_h && vs == max_v) {
            int max_row = height - by_comp;
            if (max_row > 8) max_row = 8;
            int max_col = width - bx_comp;
            if (max_col > 8) max_col = 8;
            if (max_col > 0 && max_row > 0) {
                for (int ry = 0; ry < max_row; ry++) {
                    memcpy(y_plane + (size_t)(by_comp + ry) * (size_t)width + (size_t)bx_comp,
                           px + ry * 8, (size_t)max_col);
                }
            }
            return;
        }
        int scale_x = max_h / hs;
        int scale_y = max_v / vs;
        for (int ry = 0; ry < 8; ry++) {
            int y0 = div_y ? (by_comp + ry) * scale_y : ((by_comp + ry) * max_v) / vs;
            if (y0 >= height) break;
            int y1 = div_y ? y0 + scale_y : ((by_comp + ry + 1) * max_v) / vs;
            if (y1 > height) y1 = height;
            for (int rx = 0; rx < 8; rx++) {
                int x0 = div_x ? (bx_comp + rx) * scale_x : ((bx_comp + rx) * max_h) / hs;
                if (x0 >= width) break;
                int x1 = div_x ? x0 + scale_x : ((bx_comp + rx + 1) * max_h) / hs;
                if (x1 > width) x1 = width;
                if (x0 >= x1) continue;
                uint8_t val = px[ry * 8 + rx];
                for (int yy = y0; yy < y1; yy++) {
                    memset(y_plane + (size_t)yy * (size_t)width + (size_t)x0, val, (size_t)(x1 - x0));
                }
            }
        }
    } else if (comp_idx == 1 || comp_idx == 2) {
        int ch_off = (comp_idx == 1) ? 0 : 1;
        if (max_h == 2 * hs && max_v == 2 * vs) {
            int max_row = uv_h - by_comp;
            if (max_row > 8) max_row = 8;
            int max_col = (uv_w >> 1) - bx_comp;
            if (max_col > 8) max_col = 8;
            if (max_row > 0 && max_col > 0) {
                for (int ry = 0; ry < max_row; ry++) {
                    uint8_t *drow = uv_plane + (size_t)(by_comp + ry) * (size_t)uv_w + (size_t)bx_comp * 2u + (size_t)ch_off;
                    const uint8_t *srow = px + ry * 8;
                    for (int rx = 0; rx < max_col; rx++) {
                        drow[rx * 2] = srow[rx];
                    }
                }
            }
            return;
        }
        int scale_x = max_h / hs;
        int scale_y = max_v / vs;
        int max_cx = uv_w >> 1;
        for (int ry = 0; ry < 8; ry++) {
            int y0 = div_y ? (by_comp + ry) * scale_y : ((by_comp + ry) * max_v) / vs;
            if (y0 >= height) break;
            int y1 = div_y ? y0 + scale_y : ((by_comp + ry + 1) * max_v) / vs;
            int cy0 = (y0 + 1) >> 1;
            int cy1 = (y1 + 1) >> 1;
            if (cy1 > uv_h) cy1 = uv_h;
            if (cy0 >= cy1) continue;
            for (int rx = 0; rx < 8; rx++) {
                int x0 = div_x ? (bx_comp + rx) * scale_x : ((bx_comp + rx) * max_h) / hs;
                if (x0 >= width) break;
                int x1 = div_x ? x0 + scale_x : ((bx_comp + rx + 1) * max_h) / hs;
                int cx0 = (x0 + 1) >> 1;
                int cx1 = (x1 + 1) >> 1;
                if (cx1 > max_cx) cx1 = max_cx;
                if (cx0 >= cx1) continue;
                uint8_t val = px[ry * 8 + rx];
                for (int cy = cy0; cy < cy1; cy++) {
                    uint8_t *drow = uv_plane + (size_t)cy * (size_t)uv_w + (size_t)ch_off;
                    for (int cx = cx0; cx < cx1; cx++) {
                        drow[cx * 2] = val;
                    }
                }
            }
        }
    }
}

typedef struct {
    int cid;
    int hs;
    int vs;
    int qt_id;
} JpegComp;

static void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg);
    }
}

M11_EXPORT int m11_decode_jpeg_to_nv12(
    const uint8_t *data, size_t data_len, size_t max_pixels,
    int *out_w, int *out_h,
    uint8_t **out_y, size_t *out_y_len,
    uint8_t **out_uv, size_t *out_uv_len,
    char *err_buf, size_t err_buf_len
) {
    if (!data || !out_w || !out_h || !out_y || !out_y_len || !out_uv || !out_uv_len) {
        set_err(err_buf, err_buf_len, "invalid null argument");
        return -1;
    }
    *out_w = 0;
    *out_h = 0;
    *out_y = NULL;
    *out_y_len = 0;
    *out_uv = NULL;
    *out_uv_len = 0;

    if (data_len < 4 || data[0] != 0xFF || data[1] != 0xD8) {
        set_err(err_buf, err_buf_len, "not a JPEG bitstream (missing SOI)");
        return -1;
    }

    jpeg_init_cos();

    uint16_t q_tables[16][64];
    int q_valid[16];
    memset(q_valid, 0, sizeof(q_valid));
    JpegHuff *dc_tables = (JpegHuff *)calloc(16, sizeof(JpegHuff));
    JpegHuff *ac_tables = (JpegHuff *)calloc(16, sizeof(JpegHuff));
    if (!dc_tables || !ac_tables) {
        free(dc_tables);
        free(ac_tables);
        set_err(err_buf, err_buf_len, "out of memory");
        return -2;
    }

    int width = 0, height = 0, ncomp = 0;
    JpegComp comps[256];
    int restart_interval = 0;
    int has_jfif = 0, adobe_rgb = 0;
    int max_h = 1, max_v = 1;
    int uv_w = 0, uv_h = 0;
    uint8_t *y_plane = NULL;
    uint8_t *uv_plane = NULL;
    size_t y_size = 0, uv_size = 0;
    int scans_decoded = 0;
    uint8_t decoded_comps[256];
    memset(decoded_comps, 0, sizeof(decoded_comps));

    size_t pos = 2;
    int status = 0;

    while (pos < data_len) {
        if (data[pos] != 0xFF) {
            pos++;
            continue;
        }
        while (pos < data_len && data[pos] == 0xFF) pos++;
        if (pos >= data_len) {
            set_err(err_buf, err_buf_len, "truncated JPEG marker at EOF");
            status = -1;
            goto cleanup;
        }
        uint8_t marker = data[pos++];
        if (marker == 0xD9) break;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) continue;
        if (pos + 2 > data_len) {
            set_err(err_buf, err_buf_len, "truncated JPEG marker length");
            status = -1;
            goto cleanup;
        }
        size_t seg_len = ((size_t)data[pos] << 8) | (size_t)data[pos + 1];
        if (seg_len < 2 || pos + seg_len > data_len) {
            set_err(err_buf, err_buf_len, "invalid or truncated JPEG marker segment length");
            status = -1;
            goto cleanup;
        }
        size_t seg_end = pos + seg_len;
        size_t p = pos + 2;

        if (marker == 0xDB) { /* DQT */
            while (p < seg_end) {
                uint8_t pq_tq = data[p++];
                int prec = pq_tq >> 4;
                int tq = pq_tq & 0x0F;
                if (prec == 0) {
                    if (p + 64 > seg_end) {
                        set_err(err_buf, err_buf_len, "truncated JPEG DQT segment");
                        status = -1;
                        goto cleanup;
                    }
                    for (int i = 0; i < 64; i++) q_tables[tq][i] = data[p + (size_t)i];
                    q_valid[tq] = 1;
                    p += 64;
                } else if (prec == 1) {
                    if (p + 128 > seg_end) {
                        set_err(err_buf, err_buf_len, "truncated JPEG 16-bit DQT segment");
                        status = -1;
                        goto cleanup;
                    }
                    for (int i = 0; i < 64; i++) {
                        q_tables[tq][i] = (uint16_t)(((uint16_t)data[p + (size_t)i * 2u] << 8) |
                                                     (uint16_t)data[p + (size_t)i * 2u + 1u]);
                    }
                    q_valid[tq] = 1;
                    p += 128;
                } else {
                    set_err(err_buf, err_buf_len, "invalid JPEG DQT precision");
                    status = -1;
                    goto cleanup;
                }
            }
        } else if (marker == 0xC0) { /* SOF0 */
            if (scans_decoded > 0) {
                set_err(err_buf, err_buf_len, "duplicate JPEG SOF0 marker after scan");
                status = -1;
                goto cleanup;
            }
            if (p + 6 > seg_end) {
                set_err(err_buf, err_buf_len, "truncated JPEG SOF0 header");
                status = -1;
                goto cleanup;
            }
            int prec = data[p];
            height = ((int)data[p + 1] << 8) | (int)data[p + 2];
            width  = ((int)data[p + 3] << 8) | (int)data[p + 4];
            ncomp  = data[p + 5];
            p += 6;
            if (prec != 8) {
                set_err(err_buf, err_buf_len, "unsupported JPEG precision");
                status = -1;
                goto cleanup;
            }
            if (width == 0 || height == 0 || ncomp == 0) {
                set_err(err_buf, err_buf_len, "invalid JPEG dimensions/components");
                status = -1;
                goto cleanup;
            }
            if (ncomp != 1 && ncomp != 3) {
                set_err(err_buf, err_buf_len, "unsupported JPEG colour format (expected grayscale or YCbCr)");
                status = -1;
                goto cleanup;
            }
            if ((size_t)width * (size_t)height > max_pixels) {
                set_err(err_buf, err_buf_len, "JPEG dimensions too large");
                status = -1;
                goto cleanup;
            }
            if (p + (size_t)ncomp * 3u > seg_end) {
                set_err(err_buf, err_buf_len, "truncated JPEG SOF0 component table");
                status = -1;
                goto cleanup;
            }
            uint8_t seen_cid[256];
            memset(seen_cid, 0, sizeof(seen_cid));
            for (int i = 0; i < ncomp; i++) {
                uint8_t cid = data[p];
                uint8_t hv = data[p + 1];
                uint8_t tq = data[p + 2];
                p += 3;
                if (seen_cid[cid]) {
                    set_err(err_buf, err_buf_len, "duplicate JPEG component id in SOF0");
                    status = -1;
                    goto cleanup;
                }
                seen_cid[cid] = 1;
                int hs = hv >> 4;
                int vs = hv & 0x0F;
                if (hs < 1 || hs > 4 || vs < 1 || vs > 4) {
                    set_err(err_buf, err_buf_len, "invalid JPEG sampling factor");
                    status = -1;
                    goto cleanup;
                }
                comps[i].cid = cid;
                comps[i].hs = hs;
                comps[i].vs = vs;
                comps[i].qt_id = tq;
            }
        } else if ((marker >= 0xC1 && marker <= 0xC3) || (marker >= 0xC5 && marker <= 0xC7) ||
                   (marker >= 0xC9 && marker <= 0xCB) || (marker >= 0xCD && marker <= 0xCF)) {
            set_err(err_buf, err_buf_len, "progressive or other non-baseline JPEG; save it again as a baseline JPEG");
            status = -1;
            goto cleanup;
        } else if (marker == 0xE0 && p + 5 <= seg_end && memcmp(data + p, "JFIF", 5) == 0) {
            has_jfif = 1;
        } else if (marker == 0xEE && p + 12 <= seg_end && memcmp(data + p, "Adobe", 5) == 0) {
            adobe_rgb = data[p + 11] == 0;
        } else if (marker == 0xC4) { /* DHT */
            while (p < seg_end) {
                if (p + 17 > seg_end) {
                    set_err(err_buf, err_buf_len, "truncated JPEG DHT segment");
                    status = -1;
                    goto cleanup;
                }
                uint8_t tc_th = data[p++];
                int tc = tc_th >> 4;
                int th = tc_th & 0x0F;
                if (tc != 0 && tc != 1) {
                    set_err(err_buf, err_buf_len, "invalid JPEG DHT table class");
                    status = -1;
                    goto cleanup;
                }
                const uint8_t *counts = data + p;
                p += 16;
                int total = 0;
                for (int i = 0; i < 16; i++) total += counts[i];
                if (p + (size_t)total > seg_end) {
                    set_err(err_buf, err_buf_len, "truncated JPEG DHT symbol table");
                    status = -1;
                    goto cleanup;
                }
                JpegHuff *target = (tc == 0) ? &dc_tables[th] : &ac_tables[th];
                if (jpeg_build_huff(target, counts, data + p, total) != 0) {
                    set_err(err_buf, err_buf_len, "invalid over-committed JPEG Huffman table");
                    status = -1;
                    goto cleanup;
                }
                p += (size_t)total;
            }
        } else if (marker == 0xDD) { /* DRI */
            if (p + 2 > seg_end) {
                set_err(err_buf, err_buf_len, "truncated JPEG DRI segment");
                status = -1;
                goto cleanup;
            }
            restart_interval = ((int)data[p] << 8) | (int)data[p + 1];
        } else if (marker == 0xDA) { /* SOS */
            if (!width || !height || ncomp == 0) {
                set_err(err_buf, err_buf_len, "JPEG SOS encountered before SOF0");
                status = -1;
                goto cleanup;
            }
            if (ncomp == 3 && adobe_rgb && !has_jfif) {
                set_err(err_buf, err_buf_len, "JPEG stored as RGB; save it again as a normal (YCbCr) JPEG");
                status = -1;
                goto cleanup;
            }
            if (p + 1 > seg_end) {
                set_err(err_buf, err_buf_len, "truncated JPEG SOS header");
                status = -1;
                goto cleanup;
            }
            int ns = data[p++];
            if (ns == 0 || p + (size_t)ns * 2u + 3u > seg_end) {
                set_err(err_buf, err_buf_len, "invalid JPEG SOS component count");
                status = -1;
                goto cleanup;
            }

            int scan_cidx[256], scan_dc[256], scan_ac[256];
            uint8_t seen_scan_cid[256];
            memset(seen_scan_cid, 0, sizeof(seen_scan_cid));
            for (int i = 0; i < ns; i++) {
                uint8_t cs = data[p];
                uint8_t td_ta = data[p + 1];
                p += 2;
                int found = -1;
                for (int c = 0; c < ncomp; c++) {
                    if (comps[c].cid == (int)cs) { found = c; break; }
                }
                if (found < 0) {
                    set_err(err_buf, err_buf_len, "unknown JPEG component id in SOS");
                    status = -1;
                    goto cleanup;
                }
                if (seen_scan_cid[cs]) {
                    set_err(err_buf, err_buf_len, "duplicate JPEG component id in SOS");
                    status = -1;
                    goto cleanup;
                }
                seen_scan_cid[cs] = 1;
                int dc_id = td_ta >> 4;
                int ac_id = td_ta & 0x0F;
                if (!dc_tables[dc_id].valid) {
                    set_err(err_buf, err_buf_len, "missing JPEG DC Huffman table");
                    status = -1;
                    goto cleanup;
                }
                if (!ac_tables[ac_id].valid) {
                    set_err(err_buf, err_buf_len, "missing JPEG AC Huffman table");
                    status = -1;
                    goto cleanup;
                }
                int qt_id = comps[found].qt_id;
                if (qt_id < 0 || qt_id >= 16 || !q_valid[qt_id]) {
                    set_err(err_buf, err_buf_len, "missing JPEG quantization table");
                    status = -1;
                    goto cleanup;
                }
                scan_cidx[i] = found;
                scan_dc[i] = dc_id;
                scan_ac[i] = ac_id;
            }

            if (!y_plane) {
                max_h = 1;
                max_v = 1;
                for (int c = 0; c < ncomp; c++) {
                    if (comps[c].hs > max_h) max_h = comps[c].hs;
                    if (comps[c].vs > max_v) max_v = comps[c].vs;
                }
                y_size = (size_t)width * (size_t)height;
                uv_w = (width + 1) & ~1;
                uv_h = (height + 1) / 2;
                uv_size = (size_t)uv_w * (size_t)uv_h;
                y_plane = (uint8_t *)calloc(y_size, 1);
                uv_plane = (uint8_t *)malloc(uv_size);
                if (!y_plane || !uv_plane) {
                    set_err(err_buf, err_buf_len, "out of memory allocating NV12 planes");
                    status = -2;
                    goto cleanup;
                }
                memset(uv_plane, 128, uv_size);
            }

            JpegBitReader br;
            br.data = data;
            br.pos = seg_end;
            br.end = data_len;
            br.buf = 0;
            br.bits = 0;
            br.pad_bits = 0;

            int64_t prev_dc[256];
            memset(prev_dc, 0, sizeof(prev_dc));
            int mcu_count = 0;
            int rst_idx = 0;
            uint8_t px_blk[64];

            if (ns == 1) {
                int ci = scan_cidx[0];
                int hs = comps[ci].hs, vs = comps[ci].vs;
                const JpegHuff *dc_t = &dc_tables[scan_dc[0]];
                const JpegHuff *ac_t = &ac_tables[scan_ac[0]];
                const uint16_t *qt = q_tables[comps[ci].qt_id];
                int comp_w = (width * hs + max_h - 1) / max_h;
                int comp_h = (height * vs + max_v - 1) / max_v;
                int blocks_x = (comp_w + 7) / 8;
                int blocks_y = (comp_h + 7) / 8;
                for (int by = 0; by < blocks_y; by++) {
                    int by_comp = by * 8;
                    for (int bx = 0; bx < blocks_x; bx++) {
                        if (restart_interval && mcu_count && (mcu_count % restart_interval == 0)) {
                            if (jbr_align_restart(&br, 0xD0 + (rst_idx & 7)) != 0) {
                                set_err(err_buf, err_buf_len, "missing or unexpected JPEG restart marker");
                                status = -1;
                                goto cleanup;
                            }
                            rst_idx++;
                            prev_dc[ci] = 0;
                        }
                        mcu_count++;
                        if (jpeg_decode_block(&br, dc_t, ac_t, qt, &prev_dc[ci], px_blk) != 0) {
                            set_err(err_buf, err_buf_len, "truncated or corrupt JPEG entropy bitstream");
                            status = -1;
                            goto cleanup;
                        }
                        jpeg_place_block(px_blk, ci, bx * 8, by_comp, max_h, max_v, hs, vs,
                                         width, height, uv_w, uv_h, y_plane, uv_plane);
                    }
                }
            } else {
                int mcu_w = max_h * 8;
                int mcu_h = max_v * 8;
                int mcus_x = (width + mcu_w - 1) / mcu_w;
                int mcus_y = (height + mcu_h - 1) / mcu_h;
                for (int my = 0; my < mcus_y; my++) {
                    for (int mx = 0; mx < mcus_x; mx++) {
                        if (restart_interval && mcu_count && (mcu_count % restart_interval == 0)) {
                            if (jbr_align_restart(&br, 0xD0 + (rst_idx & 7)) != 0) {
                                set_err(err_buf, err_buf_len, "missing or unexpected JPEG restart marker");
                                status = -1;
                                goto cleanup;
                            }
                            rst_idx++;
                            memset(prev_dc, 0, sizeof(prev_dc));
                        }
                        mcu_count++;
                        for (int si = 0; si < ns; si++) {
                            int ci = scan_cidx[si];
                            int hs = comps[ci].hs, vs = comps[ci].vs;
                            const JpegHuff *dc_t = &dc_tables[scan_dc[si]];
                            const JpegHuff *ac_t = &ac_tables[scan_ac[si]];
                            const uint16_t *qt = q_tables[comps[ci].qt_id];
                            for (int vy = 0; vy < vs; vy++) {
                                int by_comp = (my * vs + vy) * 8;
                                for (int hx = 0; hx < hs; hx++) {
                                    int bx_comp = (mx * hs + hx) * 8;
                                    if (jpeg_decode_block(&br, dc_t, ac_t, qt, &prev_dc[ci], px_blk) != 0) {
                                        set_err(err_buf, err_buf_len, "truncated or corrupt JPEG entropy bitstream");
                                        status = -1;
                                        goto cleanup;
                                    }
                                    jpeg_place_block(px_blk, ci, bx_comp, by_comp, max_h, max_v, hs, vs,
                                                     width, height, uv_w, uv_h, y_plane, uv_plane);
                                }
                            }
                        }
                    }
                }
            }
            for (int si = 0; si < ns; si++) decoded_comps[scan_cidx[si]] = 1;
            scans_decoded++;
            pos = jbr_finish_scan_pos(&br);
            continue;
        }
        pos = seg_end;
    }

    if (!width || !height || scans_decoded == 0 || !y_plane || !uv_plane) {
        set_err(err_buf, err_buf_len, "incomplete JPEG headers (missing SOF0 or SOS)");
        status = -1;
        goto cleanup;
    }
    int decoded_cnt = 0;
    for (int c = 0; c < ncomp; c++) decoded_cnt += decoded_comps[c];
    if (decoded_cnt != ncomp) {
        set_err(err_buf, err_buf_len, "incomplete JPEG scans: missing components");
        status = -1;
        goto cleanup;
    }

    *out_w = width;
    *out_h = height;
    *out_y = y_plane;
    *out_y_len = y_size;
    *out_uv = uv_plane;
    *out_uv_len = uv_size;
    y_plane = NULL;
    uv_plane = NULL;

cleanup:
    free(y_plane);
    free(uv_plane);
    free(dc_tables);
    free(ac_tables);
    return status;
}

/* =========================================================================
 * 7. Leica M11 14-bit RGGB Bayer Encoding & Preview Demosaicing
 * ========================================================================= */

static int g_srgb_lut_init = 0;
static float g_srgb_to_lin[256];
static uint8_t g_lin_to_srgb[4097];

static void init_srgb_luts(void) {
    if (g_srgb_lut_init) return;
    for (int i = 0; i < 256; i++) {
        double v = (double)i / 255.0;
        double lin = (v <= 0.04045) ? (v / 12.92) : pow((v + 0.055) / 1.055, 2.4);
        g_srgb_to_lin[i] = (float)lin;
    }
    for (int i = 0; i <= 4096; i++) {
        double v = (double)i / 4096.0;
        double s = (v <= 0.0031308) ? (12.92 * v) : (1.055 * pow(v, 1.0 / 2.4) - 0.055);
        int iv = (int)(s * 255.0 + 0.5);
        g_lin_to_srgb[i] = clamp_u8_i32(iv);
    }
    g_srgb_lut_init = 1;
}

M11_EXPORT int m11_rgba_to_bayer14_rggb(
    const uint8_t *rgba, int w, int h,
    int black_level, int white_level,
    const float *mat3x3,
    uint16_t *out_bayer
) {
    if (w <= 0 || h <= 0 || (w & 1) || (h & 1)) return -1;
    if (black_level < 0 || black_level >= white_level || white_level > 65535) return -1;
    if (!rgba || !mat3x3 || !out_bayer) return -1;

    init_srgb_luts();
    const float r0 = mat3x3[0], r1 = mat3x3[1], r2 = mat3x3[2];
    const float g0 = mat3x3[3], g1 = mat3x3[4], g2 = mat3x3[5];
    const float b0 = mat3x3[6], b1 = mat3x3[7], b2 = mat3x3[8];
    const float span = (float)(white_level - black_level);

#if defined(M11_USE_NEON)
    const float blk = (float)black_level;
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_span = vdupq_n_f32(span);
    const float32x4_t v_blk = vdupq_n_f32(blk);
#endif

    for (int y = 0; y < h; y++) {
        const uint8_t *row_rgba = rgba + (size_t)y * (size_t)w * 4u;
        uint16_t *row_out = out_bayer + (size_t)y * (size_t)w;
        int y_odd = y & 1;
        const float c00 = y_odd ? g0 : r0, c01 = y_odd ? g1 : r1, c02 = y_odd ? g2 : r2;
        const float c10 = y_odd ? b0 : g0, c11 = y_odd ? b1 : g1, c12 = y_odd ? b2 : g2;
        int x = 0;

#if defined(M11_USE_NEON)
        for (; x + 8 <= w; x += 8) {
            float lr0[4], lg0[4], lb0[4];
            float lr1[4], lg1[4], lb1[4];
            for (int k = 0; k < 4; k++) {
                const uint8_t *p0 = row_rgba + (size_t)(x + k * 2) * 4u;
                const uint8_t *p1 = p0 + 4;
                lr0[k] = g_srgb_to_lin[p0[0]];
                lg0[k] = g_srgb_to_lin[p0[1]];
                lb0[k] = g_srgb_to_lin[p0[2]];
                lr1[k] = g_srgb_to_lin[p1[0]];
                lg1[k] = g_srgb_to_lin[p1[1]];
                lb1[k] = g_srgb_to_lin[p1[2]];
            }
            float32x4_t v0 = vmulq_n_f32(vld1q_f32(lr0), c00);
            v0 = vfmaq_n_f32(v0, vld1q_f32(lg0), c01);
            v0 = vfmaq_n_f32(v0, vld1q_f32(lb0), c02);
            v0 = vminq_f32(vmaxq_f32(v0, v_zero), v_one);
            v0 = vaddq_f32(v_blk, vrndnq_f32(vmulq_f32(v0, v_span)));

            float32x4_t v1 = vmulq_n_f32(vld1q_f32(lr1), c10);
            v1 = vfmaq_n_f32(v1, vld1q_f32(lg1), c11);
            v1 = vfmaq_n_f32(v1, vld1q_f32(lb1), c12);
            v1 = vminq_f32(vmaxq_f32(v1, v_zero), v_one);
            v1 = vaddq_f32(v_blk, vrndnq_f32(vmulq_f32(v1, v_span)));

            uint16x4x2_t pair;
            pair.val[0] = vmovn_u32(vcvtq_u32_f32(v0));
            pair.val[1] = vmovn_u32(vcvtq_u32_f32(v1));
            vst2_u16(row_out + x, pair);
        }
#endif
        for (; x < w; x += 2) {
            const uint8_t *p0 = row_rgba + (size_t)x * 4u;
            const uint8_t *p1 = p0 + 4;
            float v0 = clamp01_f32(c00 * g_srgb_to_lin[p0[0]] + c01 * g_srgb_to_lin[p0[1]] + c02 * g_srgb_to_lin[p0[2]]);
            float v1 = clamp01_f32(c10 * g_srgb_to_lin[p1[0]] + c11 * g_srgb_to_lin[p1[1]] + c12 * g_srgb_to_lin[p1[2]]);
            row_out[x]     = (uint16_t)(black_level + round_half_even_f64((double)v0 * (double)span));
            row_out[x + 1] = (uint16_t)(black_level + round_half_even_f64((double)v1 * (double)span));
        }
    }
    return 0;
}

M11_EXPORT int m11_bayer14_to_rgba_preview(
    const uint16_t *bayer, int w, int h,
    int black_level, int white_level,
    const float *cam_to_srgb_3x3,
    uint8_t *out_rgba
) {
    if (w <= 0 || h <= 0 || (w & 1) || (h & 1)) return -1;
    if (black_level < 0 || black_level >= white_level || white_level > 65535) return -1;
    if (!bayer || !out_rgba) return -1;

    init_srgb_luts();
    const float inv_span = 1.0f / (float)(white_level - black_level);
    const int use_mat = (cam_to_srgb_3x3 != NULL);
    const float m0 = use_mat ? cam_to_srgb_3x3[0] : 1.0f;
    const float m1 = use_mat ? cam_to_srgb_3x3[1] : 0.0f;
    const float m2 = use_mat ? cam_to_srgb_3x3[2] : 0.0f;
    const float m3 = use_mat ? cam_to_srgb_3x3[3] : 0.0f;
    const float m4 = use_mat ? cam_to_srgb_3x3[4] : 1.0f;
    const float m5 = use_mat ? cam_to_srgb_3x3[5] : 0.0f;
    const float m6 = use_mat ? cam_to_srgb_3x3[6] : 0.0f;
    const float m7 = use_mat ? cam_to_srgb_3x3[7] : 0.0f;
    const float m8 = use_mat ? cam_to_srgb_3x3[8] : 1.0f;

    /* Bilinear RGGB demosaic */
    for (int y = 0; y < h; y++) {
        int ym = (y > 0) ? (y - 1) : (y + 1);
        int yp = (y + 1 < h) ? (y + 1) : (y - 1);
        const uint16_t *rm = bayer + (size_t)ym * (size_t)w;
        const uint16_t *rc = bayer + (size_t)y * (size_t)w;
        const uint16_t *rp = bayer + (size_t)yp * (size_t)w;
        uint8_t *dst = out_rgba + (size_t)y * (size_t)w * 4u;

        for (int x = 0; x < w; x++) {
            int xm = (x > 0) ? (x - 1) : (x + 1);
            int xp = (x + 1 < w) ? (x + 1) : (x - 1);
            float rv, gv, bv;
            int pat = ((y & 1) << 1) | (x & 1);
            if (pat == 0) { /* R */
                rv = (float)rc[x];
                gv = 0.25f * ((float)rc[xm] + (float)rc[xp] + (float)rm[x] + (float)rp[x]);
                bv = 0.25f * ((float)rm[xm] + (float)rm[xp] + (float)rp[xm] + (float)rp[xp]);
            } else if (pat == 1) { /* Gr */
                rv = 0.5f * ((float)rc[xm] + (float)rc[xp]);
                gv = (float)rc[x];
                bv = 0.5f * ((float)rm[x] + (float)rp[x]);
            } else if (pat == 2) { /* Gb */
                rv = 0.5f * ((float)rm[x] + (float)rp[x]);
                gv = (float)rc[x];
                bv = 0.5f * ((float)rc[xm] + (float)rc[xp]);
            } else { /* B */
                rv = 0.25f * ((float)rm[xm] + (float)rm[xp] + (float)rp[xm] + (float)rp[xp]);
                gv = 0.25f * ((float)rc[xm] + (float)rc[xp] + (float)rm[x] + (float)rp[x]);
                bv = (float)rc[x];
            }
            float cr = clamp01_f32((rv - (float)black_level) * inv_span);
            float cg = clamp01_f32((gv - (float)black_level) * inv_span);
            float cb = clamp01_f32((bv - (float)black_level) * inv_span);
            float sr = use_mat ? clamp01_f32(m0 * cr + m1 * cg + m2 * cb) : cr;
            float sg = use_mat ? clamp01_f32(m3 * cr + m4 * cg + m5 * cb) : cg;
            float sb = use_mat ? clamp01_f32(m6 * cr + m7 * cg + m8 * cb) : cb;

            uint8_t *q = dst + (size_t)x * 4u;
            q[0] = g_lin_to_srgb[(int)(sr * 4096.0f + 0.5f)];
            q[1] = g_lin_to_srgb[(int)(sg * 4096.0f + 0.5f)];
            q[2] = g_lin_to_srgb[(int)(sb * 4096.0f + 0.5f)];
            q[3] = 255;
        }
    }
    return 0;
}

/* =========================================================================
 * 8. SC2000A R2Y Matrix / Gamma / Tone / Chroma Processing Kernel
 * ========================================================================= */

M11_EXPORT int m11_r2y_process_rgba_to_nv12(
    const uint8_t *rgba, int w, int h,
    const uint16_t *gamma_lut256,
    const uint16_t *tone_lut1024,
    const int16_t *yc_mat9,
    double sat_scale,
    uint8_t *y_out, uint8_t *uv_out
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!rgba || !gamma_lut256 || !tone_lut1024 || !yc_mat9 || !y_out || !uv_out) return -1;

    /* Precompute combined 8-bit -> 8-bit gamma + tone curve LUT (1024-entry Q12 gain).
     * gamma_lut256 maps 0..255 -> 0..1023 (10-bit Leica M11 r2y.bin gamma table),
     * tone_lut1024[idx] is Q12 multiplicative gain (4096 == 1.0x). */
    uint8_t rgb_lut[256];
    uint16_t gmax = 0;
    for (int i = 0; i < 256; i++) {
        if (gamma_lut256[i] > gmax) gmax = gamma_lut256[i];
    }
    double gscale = (gmax > 0) ? (1023.0 / (double)gmax) : 0.0;
    for (int i = 0; i < 256; i++) {
        int idx = (int)((double)gamma_lut256[i] * gscale + 0.5);
        idx = clamp_i(idx, 0, 1023);
        double gain = (double)tone_lut1024[idx] / 4096.0;
        double out_v = ((double)idx / 1023.0) * gain * 255.0;
        rgb_lut[i] = clamp_u8_i32((int32_t)(out_v + 0.5));
    }

    int32_t m00 = yc_mat9[0], m01 = yc_mat9[1], m02 = yc_mat9[2];
    int32_t m10 = yc_mat9[3], m11 = yc_mat9[4], m12 = yc_mat9[5];
    int32_t m20 = yc_mat9[6], m21 = yc_mat9[7], m22 = yc_mat9[8];
    int32_t sat_q8 = (int32_t)lrint((sat_scale < 0.0 ? 0.0 : sat_scale) * 256.0);

    int uv_w = (w + 1) & ~1;
    int uv_h = (h + 1) / 2;

    /* Pass 1: Y plane */
    for (int y = 0; y < h; y++) {
        const uint8_t *src = rgba + (size_t)y * (size_t)w * 4u;
        uint8_t *dy = y_out + (size_t)y * (size_t)w;
        int x = 0;
#if defined(M11_USE_NEON)
        const int32x4_t v_m00 = vdupq_n_s32(m00);
        const int32x4_t v_m01 = vdupq_n_s32(m01);
        const int32x4_t v_m02 = vdupq_n_s32(m02);
        const int32x4_t v_128 = vdupq_n_s32(128);
        for (; x + 4 <= w; x += 4) {
            int32_t rv[4], gv[4], bv[4];
            for (int k = 0; k < 4; k++) {
                const uint8_t *p = src + (size_t)(x + k) * 4u;
                rv[k] = rgb_lut[p[0]];
                gv[k] = rgb_lut[p[1]];
                bv[k] = rgb_lut[p[2]];
            }
            int32x4_t acc = vaddq_s32(v_128, vmulq_s32(vld1q_s32(rv), v_m00));
            acc = vmlaq_s32(acc, vld1q_s32(gv), v_m01);
            acc = vmlaq_s32(acc, vld1q_s32(bv), v_m02);
            uint16x4_t u16 = vqmovun_s32(vshrq_n_s32(acc, 8));
            uint8x8_t u8 = vqmovn_u16(vcombine_u16(u16, u16));
            dy[x]     = vget_lane_u8(u8, 0);
            dy[x + 1] = vget_lane_u8(u8, 1);
            dy[x + 2] = vget_lane_u8(u8, 2);
            dy[x + 3] = vget_lane_u8(u8, 3);
        }
#endif
        for (; x < w; x++) {
            const uint8_t *p = src + (size_t)x * 4u;
            int32_t r = rgb_lut[p[0]], g = rgb_lut[p[1]], b = rgb_lut[p[2]];
            int32_t yv = asr8_exact(m00 * r + m01 * g + m02 * b + 128);
            dy[x] = clamp_u8_i32(yv);
        }
    }

    /* Pass 2: UV plane (2x2 average + Q8 matrix + saturation scale) */
    for (int cy = 0; cy < uv_h; cy++) {
        int y0 = cy * 2;
        int y1 = (y0 + 1 < h) ? (y0 + 1) : y0;
        const uint8_t *r0 = rgba + (size_t)y0 * (size_t)w * 4u;
        const uint8_t *r1 = rgba + (size_t)y1 * (size_t)w * 4u;
        uint8_t *duv = uv_out + (size_t)cy * (size_t)uv_w;
        for (int x = 0; x < w; x += 2) {
            int x1 = (x + 1 < w) ? (x + 1) : x;
            const uint8_t *a = r0 + (size_t)x * 4u;
            const uint8_t *b = r0 + (size_t)x1 * 4u;
            const uint8_t *c = r1 + (size_t)x * 4u;
            const uint8_t *d = r1 + (size_t)x1 * 4u;
            int32_t r = (rgb_lut[a[0]] + rgb_lut[b[0]] + rgb_lut[c[0]] + rgb_lut[d[0]] + 2) >> 2;
            int32_t g = (rgb_lut[a[1]] + rgb_lut[b[1]] + rgb_lut[c[1]] + rgb_lut[d[1]] + 2) >> 2;
            int32_t bl = (rgb_lut[a[2]] + rgb_lut[b[2]] + rgb_lut[c[2]] + rgb_lut[d[2]] + 2) >> 2;
            int32_t cb_d = asr8_exact(m10 * r + m11 * g + m12 * bl + 128);
            int32_t cr_d = asr8_exact(m20 * r + m21 * g + m22 * bl + 128);
            cb_d = asr8_exact(cb_d * sat_q8 + 128);
            cr_d = asr8_exact(cr_d * sat_q8 + 128);
            duv[x]     = clamp_u8_i32(128 + cb_d);
            duv[x + 1] = clamp_u8_i32(128 + cr_d);
        }
    }
    return 0;
}

/* =========================================================================
 * 9. Focus & Vision Kernels (Peaking, Sharpness, Integral, NCC, LoCA, Blur)
 * ========================================================================= */

static void compute_luma_u8(const uint8_t *rgba, int w, int h, uint8_t *luma) {
    size_t npix = (size_t)w * (size_t)h;
    size_t i = 0;
#if defined(M11_USE_NEON)
    const uint8x8_t v_77 = vdup_n_u8(77);
    const uint8x8_t v_150 = vdup_n_u8(150);
    const uint8x8_t v_29 = vdup_n_u8(29);
    for (; i + 16 <= npix; i += 16) {
        uint8x16x4_t px = vld4q_u8(rgba + i * 4u);
        uint16x8_t lo = vmlal_u8(vmlal_u8(vmull_u8(vget_low_u8(px.val[0]), v_77),
                                          vget_low_u8(px.val[1]), v_150),
                                 vget_low_u8(px.val[2]), v_29);
        uint16x8_t hi = vmlal_u8(vmlal_u8(vmull_u8(vget_high_u8(px.val[0]), v_77),
                                          vget_high_u8(px.val[1]), v_150),
                                 vget_high_u8(px.val[2]), v_29);
        vst1q_u8(luma + i, vcombine_u8(vshrn_n_u16(lo, 8), vshrn_n_u16(hi, 8)));
    }
#elif defined(M11_USE_AVX2)
    const __m256i v_mask_rb = _mm256_set1_epi32(0x00FF00FF);
    const __m256i v_w_rb = _mm256_set1_epi32((29 << 16) | 77);
    const __m256i v_w_ga = _mm256_set1_epi32(150);
    const __m256i v_zero = _mm256_setzero_si256();
    for (; i + 8 <= npix; i += 8) {
        __m256i px = _mm256_loadu_si256((const __m256i *)(const void *)(rgba + i * 4u));
        __m256i rb16 = _mm256_and_si256(px, v_mask_rb);
        __m256i ga16 = _mm256_and_si256(_mm256_srli_epi16(px, 8), v_mask_rb);
        __m256i sum_rb = _mm256_madd_epi16(rb16, v_w_rb);
        __m256i sum_g = _mm256_madd_epi16(ga16, v_w_ga);
        __m256i y32 = _mm256_srli_epi32(_mm256_add_epi32(sum_rb, sum_g), 8);
        __m256i y16 = _mm256_packus_epi32(y32, v_zero);
        y16 = _mm256_permute4x64_epi64(y16, 0xD8);
        __m256i y8 = _mm256_packus_epi16(y16, v_zero);
        _mm_storel_epi64((__m128i *)(void *)(luma + i), _mm256_castsi256_si128(y8));
    }
#endif
    for (; i < npix; i++) {
        const uint8_t *p = rgba + i * 4u;
        luma[i] = (uint8_t)((77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8);
    }
}

M11_EXPORT int m11_sobel_focus_peaking_rgba(
    const uint8_t *rgba, int w, int h,
    int threshold,
    uint8_t cr, uint8_t cg, uint8_t cb, uint8_t ca,
    uint8_t *out_rgba
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!rgba || !out_rgba) return -1;

    size_t nbytes = (size_t)w * (size_t)h * 4u;
    if (out_rgba != rgba) memcpy(out_rgba, rgba, nbytes);
    if (w < 3 || h < 3 || ca == 0) return 0;

    uint8_t *luma = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (!luma) return -2;
    compute_luma_u8(rgba, w, h, luma);

    uint32_t a = (uint32_t)ca;
    uint32_t inv = 255u - a;
    int thr = threshold < 0 ? 0 : threshold;

    for (int y = 1; y < h - 1; y++) {
        const uint8_t *r0 = luma + (size_t)(y - 1) * (size_t)w;
        const uint8_t *r1 = luma + (size_t)y * (size_t)w;
        const uint8_t *r2 = luma + (size_t)(y + 1) * (size_t)w;
        uint8_t *dst_row = out_rgba + (size_t)y * (size_t)w * 4u;
        int x = 1;

#if defined(M11_USE_NEON)
        const uint16x8_t v_thr = vdupq_n_u16((uint16_t)(thr > 65535 ? 65535 : thr));
        for (; x + 8 <= w - 1; x += 8) {
            int16x8_t p00 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x - 1)));
            int16x8_t p01 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x)));
            int16x8_t p02 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x + 1)));
            int16x8_t p10 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + x - 1)));
            int16x8_t p12 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + x + 1)));
            int16x8_t p20 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + x - 1)));
            int16x8_t p21 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + x)));
            int16x8_t p22 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + x + 1)));

            int16x8_t gx = vaddq_s16(vsubq_s16(p02, p00), vsubq_s16(p22, p20));
            gx = vaddq_s16(gx, vshlq_n_s16(vsubq_s16(p12, p10), 1));
            int16x8_t gy = vaddq_s16(vsubq_s16(p20, p00), vsubq_s16(p22, p02));
            gy = vaddq_s16(gy, vshlq_n_s16(vsubq_s16(p21, p01), 1));

            uint16x8_t mag = vshrq_n_u16(
                vreinterpretq_u16_s16(vaddq_s16(vabsq_s16(gx), vabsq_s16(gy))), 2);
            uint16x8_t mask = vcgeq_u16(mag, v_thr);
            if (vmaxvq_u16(mask) != 0) {
                uint16_t m_arr[8];
                vst1q_u16(m_arr, mask);
                for (int k = 0; k < 8; k++) {
                    if (m_arr[k]) {
                        uint8_t *q = dst_row + (size_t)(x + k) * 4u;
                        if (ca == 255) {
                            q[0] = cr; q[1] = cg; q[2] = cb; q[3] = 255;
                        } else {
                            q[0] = (uint8_t)((cr * a + q[0] * inv + 127u) / 255u);
                            q[1] = (uint8_t)((cg * a + q[1] * inv + 127u) / 255u);
                            q[2] = (uint8_t)((cb * a + q[2] * inv + 127u) / 255u);
                            q[3] = 255;
                        }
                    }
                }
            }
        }
#endif
        for (; x < w - 1; x++) {
            int gx = -(int)r0[x - 1] + (int)r0[x + 1]
                     - 2 * (int)r1[x - 1] + 2 * (int)r1[x + 1]
                     - (int)r2[x - 1] + (int)r2[x + 1];
            int gy = -(int)r0[x - 1] - 2 * (int)r0[x] - (int)r0[x + 1]
                     + (int)r2[x - 1] + 2 * (int)r2[x] + (int)r2[x + 1];
            int agx = gx < 0 ? -gx : gx;
            int agy = gy < 0 ? -gy : gy;
            int mag = (agx + agy) >> 2;
            if (mag >= thr) {
                uint8_t *q = dst_row + (size_t)x * 4u;
                if (ca == 255) {
                    q[0] = cr; q[1] = cg; q[2] = cb; q[3] = 255;
                } else {
                    q[0] = (uint8_t)((cr * a + q[0] * inv + 127u) / 255u);
                    q[1] = (uint8_t)((cg * a + q[1] * inv + 127u) / 255u);
                    q[2] = (uint8_t)((cb * a + q[2] * inv + 127u) / 255u);
                    q[3] = 255;
                }
            }
        }
    }

    free(luma);
    return 0;
}

M11_EXPORT int m11_sharpness_metrics_roi(
    const uint8_t *luma, int w, int h,
    int x, int y, int rw, int rh,
    double *out_tenengrad, double *out_lap_var
) {
    if (w < 0 || h < 0 || !out_tenengrad || !out_lap_var) return -1;
    *out_tenengrad = 0.0;
    *out_lap_var = 0.0;
    if (w < 3 || h < 3 || rw <= 0 || rh <= 0) return 0;
    if (!luma) return -1;

    int x0 = clamp_i(x, 1, w - 1);
    int y0 = clamp_i(y, 1, h - 1);
    int64_t x1_64 = (int64_t)x + (int64_t)rw;
    int64_t y1_64 = (int64_t)y + (int64_t)rh;
    int x1 = (x1_64 > w - 1) ? (w - 1) : (x1_64 < 1 ? 1 : (int)x1_64);
    int y1 = (y1_64 > h - 1) ? (h - 1) : (y1_64 < 1 ? 1 : (int)y1_64);
    if (x0 >= x1 || y0 >= y1) return 0;

    double sum_ten = 0.0;
    double sum_lap = 0.0;
    double sum_lap2 = 0.0;
    size_t count = (size_t)(x1 - x0) * (size_t)(y1 - y0);

    for (int py = y0; py < y1; py++) {
        const uint8_t *r0 = luma + (size_t)(py - 1) * (size_t)w;
        const uint8_t *r1 = luma + (size_t)py * (size_t)w;
        const uint8_t *r2 = luma + (size_t)(py + 1) * (size_t)w;
        int64_t row_ten = 0;
        int64_t row_lap = 0;
        int64_t row_lap2 = 0;
        int px = x0;

#if defined(M11_USE_NEON)
        int64x2_t v_ten64 = vdupq_n_s64(0);
        int64x2_t v_lap64 = vdupq_n_s64(0);
        int64x2_t v_lap2_64 = vdupq_n_s64(0);
        for (; px + 8 <= x1; px += 8) {
            int16x8_t p00 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + px - 1)));
            int16x8_t p01 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + px)));
            int16x8_t p02 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + px + 1)));
            int16x8_t p10 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + px - 1)));
            int16x8_t p11 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + px)));
            int16x8_t p12 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + px + 1)));
            int16x8_t p20 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + px - 1)));
            int16x8_t p21 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + px)));
            int16x8_t p22 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + px + 1)));

            int16x8_t gx = vaddq_s16(vaddq_s16(vsubq_s16(p02, p00), vsubq_s16(p22, p20)),
                                     vshlq_n_s16(vsubq_s16(p12, p10), 1));
            int16x8_t gy = vaddq_s16(vaddq_s16(vsubq_s16(p20, p00), vsubq_s16(p22, p02)),
                                     vshlq_n_s16(vsubq_s16(p21, p01), 1));
            int16x8_t lap = vsubq_s16(vaddq_s16(vaddq_s16(p01, p21), vaddq_s16(p10, p12)),
                                      vshlq_n_s16(p11, 2));

            int32x4_t gx2_lo = vmull_s16(vget_low_s16(gx), vget_low_s16(gx));
            int32x4_t gx2_hi = vmull_s16(vget_high_s16(gx), vget_high_s16(gx));
            int32x4_t gy2_lo = vmlal_s16(gx2_lo, vget_low_s16(gy), vget_low_s16(gy));
            int32x4_t gy2_hi = vmlal_s16(gx2_hi, vget_high_s16(gy), vget_high_s16(gy));
            v_ten64 = vpadalq_s32(v_ten64, gy2_lo);
            v_ten64 = vpadalq_s32(v_ten64, gy2_hi);

            int32x4_t l_lo = vmovl_s16(vget_low_s16(lap));
            int32x4_t l_hi = vmovl_s16(vget_high_s16(lap));
            v_lap64 = vpadalq_s32(v_lap64, l_lo);
            v_lap64 = vpadalq_s32(v_lap64, l_hi);

            int32x4_t l2_lo = vmull_s16(vget_low_s16(lap), vget_low_s16(lap));
            int32x4_t l2_hi = vmull_s16(vget_high_s16(lap), vget_high_s16(lap));
            v_lap2_64 = vpadalq_s32(v_lap2_64, l2_lo);
            v_lap2_64 = vpadalq_s32(v_lap2_64, l2_hi);
        }
        row_ten += vgetq_lane_s64(v_ten64, 0) + vgetq_lane_s64(v_ten64, 1);
        row_lap += vgetq_lane_s64(v_lap64, 0) + vgetq_lane_s64(v_lap64, 1);
        row_lap2 += vgetq_lane_s64(v_lap2_64, 0) + vgetq_lane_s64(v_lap2_64, 1);
#endif
        for (; px < x1; px++) {
            int32_t gx = -(int32_t)r0[px - 1] + (int32_t)r0[px + 1]
                         - 2 * (int32_t)r1[px - 1] + 2 * (int32_t)r1[px + 1]
                         - (int32_t)r2[px - 1] + (int32_t)r2[px + 1];
            int32_t gy = -(int32_t)r0[px - 1] - 2 * (int32_t)r0[px] - (int32_t)r0[px + 1]
                         + (int32_t)r2[px - 1] + 2 * (int32_t)r2[px] + (int32_t)r2[px + 1];
            int32_t lap = (int32_t)r0[px] + (int32_t)r2[px] + (int32_t)r1[px - 1] + (int32_t)r1[px + 1]
                          - 4 * (int32_t)r1[px];
            row_ten += (int64_t)gx * gx + (int64_t)gy * gy;
            row_lap += (int64_t)lap;
            row_lap2 += (int64_t)lap * lap;
        }
        sum_ten += (double)row_ten;
        sum_lap += (double)row_lap;
        sum_lap2 += (double)row_lap2;
    }

    double inv_n = 1.0 / (double)count;
    double mean_lap = sum_lap * inv_n;
    double var_lap = sum_lap2 * inv_n - mean_lap * mean_lap;
    if (var_lap < 0.0) var_lap = 0.0;
    *out_tenengrad = sum_ten * inv_n;
    *out_lap_var = var_lap;
    return 0;
}

M11_EXPORT int m11_integral_image_u32(
    const uint8_t *luma, int w, int h, uint32_t *out_ii
) {
    if (w < 0 || h < 0 || !out_ii) return -1;
    int stride = w + 1;
    memset(out_ii, 0, (size_t)stride * sizeof(uint32_t));
    if (w == 0 || h == 0) return 0;
    if (!luma) return -1;

    uint32_t *row_prefix = (uint32_t *)malloc((size_t)stride * sizeof(uint32_t));
    if (!row_prefix) return -2;

    for (int y = 0; y < h; y++) {
        const uint8_t *src = luma + (size_t)y * (size_t)w;
        const uint32_t *prev = out_ii + (size_t)y * (size_t)stride;
        uint32_t *cur = out_ii + (size_t)(y + 1) * (size_t)stride;
        uint32_t acc = 0;
        row_prefix[0] = 0;
        for (int x = 0; x < w; x++) {
            acc += (uint32_t)src[x];
            row_prefix[x + 1] = acc;
        }
        cur[0] = 0;
        int x = 1;
#if defined(M11_USE_NEON)
        for (; x + 4 <= stride; x += 4) {
            uint32x4_t v = vaddq_u32(vld1q_u32(prev + x), vld1q_u32(row_prefix + x));
            vst1q_u32(cur + x, v);
        }
#endif
        for (; x < stride; x++) {
            cur[x] = prev[x] + row_prefix[x];
        }
    }
    free(row_prefix);
    return 0;
}

M11_EXPORT int m11_ncc_disparity_1d(
    const uint8_t *left_luma, const uint8_t *right_luma,
    int w, int h, int x, int y, int rw, int rh, int max_shift,
    double *out_disp, double *out_conf
) {
    if (w < 0 || h < 0 || max_shift < 0 || !out_disp || !out_conf) return -1;
    *out_disp = 0.0;
    *out_conf = 0.0;
    if (w == 0 || h == 0 || rw <= 0 || rh <= 0) return 0;
    if (!left_luma || !right_luma) return -1;

    int x0 = clamp_i(x, 0, w);
    int y0 = clamp_i(y, 0, h);
    int64_t x1_64 = (int64_t)x + (int64_t)rw;
    int64_t y1_64 = (int64_t)y + (int64_t)rh;
    int x1 = (x1_64 > w) ? w : (x1_64 < 0 ? 0 : (int)x1_64);
    int y1 = (y1_64 > h) ? h : (y1_64 < 0 ? 0 : (int)y1_64);
    if (x0 >= x1 || y0 >= y1) return 0;

    int n_shifts = 2 * max_shift + 1;
    double *scores = (double *)malloc((size_t)n_shifts * sizeof(double));
    if (!scores) return -2;

    int best_idx = max_shift;
    double best_score = -2.0;

    for (int d = -max_shift; d <= max_shift; d++) {
        int px0 = x0;
        int px1 = x1;
        if (px0 + d < 0) px0 = -d;
        if (px1 + d > w) px1 = w - d;
        int span_x = px1 - px0;
        if (span_x <= 0) {
            scores[d + max_shift] = -2.0;
            continue;
        }
        size_t count = (size_t)span_x * (size_t)(y1 - y0);
        double sL = 0.0, sR = 0.0, sLL = 0.0, sRR = 0.0, sLR = 0.0;

        for (int py = y0; py < y1; py++) {
            const uint8_t *rowL = left_luma + (size_t)py * (size_t)w + (size_t)px0;
            const uint8_t *rowR = right_luma + (size_t)py * (size_t)w + (size_t)(px0 + d);
            uint64_t rL = 0, rR = 0, rLL = 0, rRR = 0, rLR = 0;
            int k = 0;
#if defined(M11_USE_NEON)
            uint32x4_t vL = vdupq_n_u32(0);
            uint32x4_t vR = vdupq_n_u32(0);
            uint32x4_t vLL = vdupq_n_u32(0);
            uint32x4_t vRR = vdupq_n_u32(0);
            uint32x4_t vLR = vdupq_n_u32(0);
            for (; k + 16 <= span_x; k += 16) {
                uint8x16_t a = vld1q_u8(rowL + k);
                uint8x16_t b = vld1q_u8(rowR + k);
                vL = vpadalq_u16(vL, vpaddlq_u8(a));
                vR = vpadalq_u16(vR, vpaddlq_u8(b));
                uint8x8_t al = vget_low_u8(a), ah = vget_high_u8(a);
                uint8x8_t bl = vget_low_u8(b), bh = vget_high_u8(b);
                vLL = vpadalq_u16(vpadalq_u16(vLL, vmull_u8(al, al)), vmull_u8(ah, ah));
                vRR = vpadalq_u16(vpadalq_u16(vRR, vmull_u8(bl, bl)), vmull_u8(bh, bh));
                vLR = vpadalq_u16(vpadalq_u16(vLR, vmull_u8(al, bl)), vmull_u8(ah, bh));
            }
            rL += (uint64_t)vaddvq_u32(vL);
            rR += (uint64_t)vaddvq_u32(vR);
            rLL += (uint64_t)vaddvq_u32(vLL);
            rRR += (uint64_t)vaddvq_u32(vRR);
            rLR += (uint64_t)vaddvq_u32(vLR);
#endif
            for (; k < span_x; k++) {
                uint32_t lv = rowL[k];
                uint32_t rv = rowR[k];
                rL += lv;
                rR += rv;
                rLL += lv * lv;
                rRR += rv * rv;
                rLR += lv * rv;
            }
            sL += (double)rL;
            sR += (double)rR;
            sLL += (double)rLL;
            sRR += (double)rRR;
            sLR += (double)rLR;
        }

        double n = (double)count;
        double num = sLR - (sL * sR) / n;
        double varL = sLL - (sL * sL) / n;
        double varR = sRR - (sR * sR) / n;
        double sc = 0.0;
        if (varL > 1e-6 && varR > 1e-6) {
            sc = num / sqrt(varL * varR);
            if (sc > 1.0) sc = 1.0;
            if (sc < -1.0) sc = -1.0;
        }
        int idx = d + max_shift;
        scores[idx] = sc;
        if (sc > best_score) {
            best_score = sc;
            best_idx = idx;
        }
    }

    if (best_score <= 0.0) {
        free(scores);
        *out_disp = 0.0;
        *out_conf = 0.0;
        return 0;
    }

    double disp = (double)(best_idx - max_shift);
    if (best_idx > 0 && best_idx < n_shifts - 1) {
        double sm = scores[best_idx - 1];
        double s0 = scores[best_idx];
        double sp = scores[best_idx + 1];
        if (sm > -1.5 && sp > -1.5) {
            double denom = sm - 2.0 * s0 + sp;
            if (denom < -1e-12) {
                double delta = 0.5 * (sm - sp) / denom;
                if (delta < -0.5) delta = -0.5;
                if (delta > 0.5) delta = 0.5;
                disp += delta;
            }
        }
    }

    *out_disp = disp;
    *out_conf = best_score;
    free(scores);
    return 0;
}

static void channel_tenengrad_and_var(
    const uint8_t *plane, int pw, int ph,
    double *out_ten, double *out_var
) {
    double sum_v = 0.0, sum_v2 = 0.0;
    double sum_ten = 0.0;
    size_t count = (size_t)(pw - 2) * (size_t)(ph - 2);
    for (int py = 1; py < ph - 1; py++) {
        const uint8_t *r0 = plane + (size_t)(py - 1) * (size_t)pw;
        const uint8_t *r1 = plane + (size_t)py * (size_t)pw;
        const uint8_t *r2 = plane + (size_t)(py + 1) * (size_t)pw;
        int64_t row_v = 0, row_v2 = 0, row_ten = 0;
        int px = 1;
#if defined(M11_USE_NEON)
        int64x2_t v_ten64 = vdupq_n_s64(0);
        uint32x4_t v_s = vdupq_n_u32(0);
        uint32x4_t v_s2 = vdupq_n_u32(0);
        for (; px + 8 <= pw - 1; px += 8) {
            uint8x8_t u11 = vld1_u8(r1 + px);
            v_s = vpadalq_u16(v_s, vmovl_u8(u11));
            v_s2 = vpadalq_u16(v_s2, vmull_u8(u11, u11));

            int16x8_t p00 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + px - 1)));
            int16x8_t p01 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + px)));
            int16x8_t p02 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + px + 1)));
            int16x8_t p10 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + px - 1)));
            int16x8_t p12 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + px + 1)));
            int16x8_t p20 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + px - 1)));
            int16x8_t p21 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + px)));
            int16x8_t p22 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + px + 1)));

            int16x8_t gx = vaddq_s16(vaddq_s16(vsubq_s16(p02, p00), vsubq_s16(p22, p20)),
                                     vshlq_n_s16(vsubq_s16(p12, p10), 1));
            int16x8_t gy = vaddq_s16(vaddq_s16(vsubq_s16(p20, p00), vsubq_s16(p22, p02)),
                                     vshlq_n_s16(vsubq_s16(p21, p01), 1));
            int32x4_t e_lo = vmlal_s16(vmull_s16(vget_low_s16(gx), vget_low_s16(gx)),
                                       vget_low_s16(gy), vget_low_s16(gy));
            int32x4_t e_hi = vmlal_s16(vmull_s16(vget_high_s16(gx), vget_high_s16(gx)),
                                       vget_high_s16(gy), vget_high_s16(gy));
            v_ten64 = vpadalq_s32(v_ten64, e_lo);
            v_ten64 = vpadalq_s32(v_ten64, e_hi);
        }
        row_v += (int64_t)vaddvq_u32(v_s);
        row_v2 += (int64_t)vaddvq_u32(v_s2);
        row_ten += vgetq_lane_s64(v_ten64, 0) + vgetq_lane_s64(v_ten64, 1);
#endif
        for (; px < pw - 1; px++) {
            int32_t v = r1[px];
            row_v += v;
            row_v2 += (int64_t)v * v;
            int32_t gx = -(int32_t)r0[px - 1] + (int32_t)r0[px + 1]
                         - 2 * (int32_t)r1[px - 1] + 2 * (int32_t)r1[px + 1]
                         - (int32_t)r2[px - 1] + (int32_t)r2[px + 1];
            int32_t gy = -(int32_t)r0[px - 1] - 2 * (int32_t)r0[px] - (int32_t)r0[px + 1]
                         + (int32_t)r2[px - 1] + 2 * (int32_t)r2[px] + (int32_t)r2[px + 1];
            row_ten += (int64_t)gx * gx + (int64_t)gy * gy;
        }
        sum_v += (double)row_v;
        sum_v2 += (double)row_v2;
        sum_ten += (double)row_ten;
    }
    double inv_n = 1.0 / (double)count;
    double mean = sum_v * inv_n;
    double var = sum_v2 * inv_n - mean * mean;
    if (var < 0.0) var = 0.0;
    *out_ten = sum_ten * inv_n;
    *out_var = var;
}

M11_EXPORT int m11_loca_fringe_metrics(
    const uint8_t *rgba, int w, int h,
    int x, int y, int rw, int rh,
    double *out_score, double *out_edge_strength
) {
    if (w < 0 || h < 0 || !out_score || !out_edge_strength) return -1;
    *out_score = 0.0;
    *out_edge_strength = 0.0;
    if (w < 3 || h < 3 || rw <= 0 || rh <= 0) return 0;
    if (!rgba) return -1;

    int ix0 = clamp_i(x, 1, w - 1);
    int iy0 = clamp_i(y, 1, h - 1);
    int64_t x1_64 = (int64_t)x + (int64_t)rw;
    int64_t y1_64 = (int64_t)y + (int64_t)rh;
    int ix1 = (x1_64 > w - 1) ? (w - 1) : (x1_64 < 1 ? 1 : (int)x1_64);
    int iy1 = (y1_64 > h - 1) ? (h - 1) : (y1_64 < 1 ? 1 : (int)y1_64);
    if (ix0 >= ix1 || iy0 >= iy1) return 0;

    /* Extract padded ROI [ix0-1..ix1] x [iy0-1..iy1] into planar R, G, B buffers */
    int pw = (ix1 - ix0) + 2;
    int ph = (iy1 - iy0) + 2;
    size_t psz = (size_t)pw * (size_t)ph;
    uint8_t *planes = (uint8_t *)malloc(psz * 3u);
    if (!planes) return -2;
    uint8_t *pr = planes;
    uint8_t *pg = planes + psz;
    uint8_t *pb = planes + psz * 2u;

    for (int py = 0; py < ph; py++) {
        const uint8_t *src = rgba + ((size_t)(iy0 - 1 + py) * (size_t)w + (size_t)(ix0 - 1)) * 4u;
        uint8_t *dr = pr + (size_t)py * (size_t)pw;
        uint8_t *dg = pg + (size_t)py * (size_t)pw;
        uint8_t *db = pb + (size_t)py * (size_t)pw;
        int px = 0;
#if defined(M11_USE_NEON)
        for (; px + 16 <= pw; px += 16) {
            uint8x16x4_t v = vld4q_u8(src + (size_t)px * 4u);
            vst1q_u8(dr + px, v.val[0]);
            vst1q_u8(dg + px, v.val[1]);
            vst1q_u8(db + px, v.val[2]);
        }
#endif
        for (; px < pw; px++) {
            dr[px] = src[(size_t)px * 4u];
            dg[px] = src[(size_t)px * 4u + 1u];
            db[px] = src[(size_t)px * 4u + 2u];
        }
    }

    double ten_r = 0.0, var_r = 0.0;
    double ten_g = 0.0, var_g = 0.0;
    double ten_b = 0.0, var_b = 0.0;
    channel_tenengrad_and_var(pr, pw, ph, &ten_r, &var_r);
    channel_tenengrad_and_var(pg, pw, ph, &ten_g, &var_g);
    channel_tenengrad_and_var(pb, pw, ph, &ten_b, &var_b);
    free(planes);

    double edge_strength = sqrt((ten_r + ten_g + ten_b) / 3.0);
    *out_edge_strength = edge_strength;

    if (var_r < 1.0 || var_g < 1.0) {
        *out_score = 0.0;
        return 0;
    }
    double sr = ten_r / var_r;
    double sg = ten_g / var_g;
    double denom = sg + sr + 1e-6;
    *out_score = (sg - sr) / denom;
    return 0;
}

/* dst (h wide, w high) = transpose of src (w wide, h high). */
static void transpose_u8(const uint8_t *src, uint8_t *dst, int w, int h) {
    int y = 0;
#if defined(M11_USE_NEON) || defined(M11_USE_AVX2)
    for (; y + 8 <= h; y += 8) {
        const uint8_t *s = src + (size_t)y * (size_t)w;
        int x = 0;
        for (; x + 8 <= w; x += 8) {
            uint8_t *d = dst + (size_t)x * (size_t)h + (size_t)y;
#if defined(M11_USE_NEON)
            uint8x8_t r[8];
            for (int k = 0; k < 8; k++) r[k] = vld1_u8(s + (size_t)k * (size_t)w + (size_t)x);
            uint8x16x2_t z0 = vzipq_u8(vcombine_u8(r[0], r[1]), vcombine_u8(r[4], r[5]));
            uint8x16x2_t z1 = vzipq_u8(vcombine_u8(r[2], r[3]), vcombine_u8(r[6], r[7]));
            uint8x16x2_t u0 = vzipq_u8(z0.val[0], z1.val[0]);
            uint8x16x2_t u1 = vzipq_u8(z0.val[1], z1.val[1]);
            uint8x16x2_t t0 = vzipq_u8(u0.val[0], u1.val[0]);
            uint8x16x2_t t1 = vzipq_u8(u0.val[1], u1.val[1]);
            const uint8x16_t q[4] = {t0.val[0], t0.val[1], t1.val[0], t1.val[1]};
            for (int k = 0; k < 4; k++) {
                vst1_u8(d + (size_t)(2 * k) * (size_t)h, vget_low_u8(q[k]));
                vst1_u8(d + (size_t)(2 * k + 1) * (size_t)h, vget_high_u8(q[k]));
            }
#else
            __m128i r[8];
            for (int k = 0; k < 8; k++) {
                r[k] = _mm_loadl_epi64((const __m128i *)(const void *)(s + (size_t)k * (size_t)w + (size_t)x));
            }
            __m128i a0 = _mm_unpacklo_epi8(r[0], r[4]), a1 = _mm_unpacklo_epi8(r[1], r[5]);
            __m128i a2 = _mm_unpacklo_epi8(r[2], r[6]), a3 = _mm_unpacklo_epi8(r[3], r[7]);
            __m128i b0 = _mm_unpacklo_epi8(a0, a2), b1 = _mm_unpackhi_epi8(a0, a2);
            __m128i b2 = _mm_unpacklo_epi8(a1, a3), b3 = _mm_unpackhi_epi8(a1, a3);
            const __m128i q[4] = {_mm_unpacklo_epi8(b0, b2), _mm_unpackhi_epi8(b0, b2),
                                  _mm_unpacklo_epi8(b1, b3), _mm_unpackhi_epi8(b1, b3)};
            for (int k = 0; k < 4; k++) {
                _mm_storel_epi64((__m128i *)(void *)(d + (size_t)(2 * k) * (size_t)h), q[k]);
                _mm_storel_epi64((__m128i *)(void *)(d + (size_t)(2 * k + 1) * (size_t)h),
                                 _mm_srli_si128(q[k], 8));
            }
#endif
        }
        for (; x < w; x++) {
            for (int k = 0; k < 8; k++) {
                dst[(size_t)x * (size_t)h + (size_t)(y + k)] = s[(size_t)k * (size_t)w + (size_t)x];
            }
        }
    }
#endif
    for (; y < h; y++) {
        for (int x = 0; x < w; x++) {
            dst[(size_t)x * (size_t)h + (size_t)y] = src[(size_t)y * (size_t)w + (size_t)x];
        }
    }
}

/* Vertical box blur for radius 1..64, where a window's sum fits 16 bits. The plain loops vectorise.
 * (n * mul) >> 16 >> shift equals n / win for every n <= 255 * win + win / 2 and odd win <= 129. */
static void box_blur_columns_u8(
    const uint8_t *src, uint8_t *dst, uint16_t *acc, int w, int h, int radius
) {
    const uint32_t win = 2u * (uint32_t)radius + 1u;
    int shift = 0;
    while ((2u << shift) <= win) shift++;
    const uint32_t mul = ((uint32_t)65536u << shift) / win + 1u;
    const uint16_t half = (uint16_t)(win >> 1);

    for (int x = 0; x < w; x++) acc[x] = (uint16_t)(src[x] * (radius + 1) + half);
    for (int k = 1; k <= radius; k++) {
        const uint8_t *row = src + (size_t)(k < h ? k : h - 1) * (size_t)w;
        for (int x = 0; x < w; x++) acc[x] = (uint16_t)(acc[x] + row[x]);
    }
    for (int y = 0; y < h; y++) {
        uint8_t *d = dst + (size_t)y * (size_t)w;
        const uint8_t *add = src + (size_t)(y + radius + 1 < h ? y + radius + 1 : h - 1) * (size_t)w;
        const uint8_t *sub = src + (size_t)(y > radius ? y - radius : 0) * (size_t)w;
        for (int x = 0; x < w; x++) {
            uint16_t q = (uint16_t)(((uint32_t)acc[x] * mul) >> 16);
            d[x] = (uint8_t)(q >> shift);
            acc[x] = (uint16_t)(acc[x] + add[x] - sub[x]);
        }
    }
}

static void box_blur_plane_u8(const uint8_t *src, uint8_t *tmp, uint8_t *dst, int w, int h, int radius) {
    if (radius <= 0) {
        memcpy(dst, src, (size_t)w * (size_t)h);
        return;
    }
    if (radius <= 64) {
        uint16_t *acc = (uint16_t *)malloc((size_t)(w > h ? w : h) * sizeof(uint16_t));
        if (acc) {
            transpose_u8(src, tmp, w, h);
            box_blur_columns_u8(tmp, dst, acc, h, w, radius);
            transpose_u8(dst, tmp, h, w);
            box_blur_columns_u8(tmp, dst, acc, w, h, radius);
            free(acc);
            return;
        }
    }
    if (radius > 4000000) radius = 4000000;
    int win = 2 * radius + 1;
    float inv_win = 1.0f / (float)win;

    /* Horizontal pass: src -> tmp */
    for (int y = 0; y < h; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)w;
        uint8_t *trow = tmp + (size_t)y * (size_t)w;
        int64_t acc = (int64_t)srow[0] * (int64_t)(radius + 1);
        for (int k = 1; k <= radius; k++) {
            int ix = (k < w) ? k : (w - 1);
            acc += (int64_t)srow[ix];
        }
        for (int x = 0; x < w; x++) {
            trow[x] = (uint8_t)((acc + (int64_t)(win >> 1)) / (int64_t)win);
            int add_x = x + radius + 1;
            int sub_x = x - radius;
            if (add_x >= w) add_x = w - 1;
            if (sub_x < 0) sub_x = 0;
            acc += (int64_t)srow[add_x] - (int64_t)srow[sub_x];
        }
    }

    /* Vertical pass: tmp -> dst (NEON 4 columns at a time) */
    int32_t *col_acc = (int32_t *)malloc((size_t)w * sizeof(int32_t));
    if (!col_acc) {
        /* Fallback column-by-column without extra alloc */
        for (int x = 0; x < w; x++) {
            int32_t acc = (int32_t)tmp[x] * (radius + 1);
            for (int k = 1; k <= radius; k++) {
                int iy = (k < h) ? k : (h - 1);
                acc += (int32_t)tmp[(size_t)iy * (size_t)w + (size_t)x];
            }
            for (int y = 0; y < h; y++) {
                dst[(size_t)y * (size_t)w + (size_t)x] = (uint8_t)((acc + (win >> 1)) / win);
                int add_y = y + radius + 1;
                int sub_y = y - radius;
                if (add_y >= h) add_y = h - 1;
                if (sub_y < 0) sub_y = 0;
                acc += (int32_t)tmp[(size_t)add_y * (size_t)w + (size_t)x]
                     - (int32_t)tmp[(size_t)sub_y * (size_t)w + (size_t)x];
            }
        }
        return;
    }

    for (int x = 0; x < w; x++) {
        col_acc[x] = (int32_t)tmp[x] * (radius + 1);
    }
    for (int k = 1; k <= radius; k++) {
        int iy = (k < h) ? k : (h - 1);
        const uint8_t *trow = tmp + (size_t)iy * (size_t)w;
        for (int x = 0; x < w; x++) col_acc[x] += (int32_t)trow[x];
    }

#if defined(M11_USE_NEON)
    const float32x4_t v_inv = vdupq_n_f32(inv_win);
    const float32x4_t v_half = vdupq_n_f32(0.5f);
#else
    (void)inv_win;
#endif
    for (int y = 0; y < h; y++) {
        uint8_t *drow = dst + (size_t)y * (size_t)w;
        int add_y = y + radius + 1;
        int sub_y = y - radius;
        if (add_y >= h) add_y = h - 1;
        if (sub_y < 0) sub_y = 0;
        const uint8_t *r_add = tmp + (size_t)add_y * (size_t)w;
        const uint8_t *r_sub = tmp + (size_t)sub_y * (size_t)w;
        int x = 0;
#if defined(M11_USE_NEON)
        for (; x + 8 <= w; x += 8) {
            int32x4_t a_lo = vld1q_s32(col_acc + x);
            int32x4_t a_hi = vld1q_s32(col_acc + x + 4);
            uint32x4_t q_lo = vcvtq_u32_f32(vfmaq_f32(v_half, vcvtq_f32_s32(a_lo), v_inv));
            uint32x4_t q_hi = vcvtq_u32_f32(vfmaq_f32(v_half, vcvtq_f32_s32(a_hi), v_inv));
            uint8x8_t out8 = vqmovn_u16(vcombine_u16(vqmovn_u32(q_lo), vqmovn_u32(q_hi)));
            vst1_u8(drow + x, out8);

            int16x8_t diff = vsubq_s16(
                vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r_add + x))),
                vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r_sub + x)))
            );
            vst1q_s32(col_acc + x, vaddq_s32(a_lo, vmovl_s16(vget_low_s16(diff))));
            vst1q_s32(col_acc + x + 4, vaddq_s32(a_hi, vmovl_s16(vget_high_s16(diff))));
        }
#endif
        for (; x < w; x++) {
            drow[x] = (uint8_t)((col_acc[x] + (win >> 1)) / win);
            col_acc[x] += (int32_t)r_add[x] - (int32_t)r_sub[x];
        }
    }
    free(col_acc);
}

M11_EXPORT int m11_box_blur_separable_rgba(
    const uint8_t *rgba, int w, int h,
    int radius_r, int radius_g, int radius_b,
    uint8_t *out_rgba
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!rgba || !out_rgba) return -1;

    if (radius_r <= 0 && radius_g <= 0 && radius_b <= 0) {
        if (out_rgba != rgba) memcpy(out_rgba, rgba, (size_t)w * (size_t)h * 4u);
        return 0;
    }

    size_t npix = (size_t)w * (size_t)h;
    uint8_t *buf = (uint8_t *)malloc(npix * 8u);
    if (!buf) return -2;

    uint8_t *sr = buf;
    uint8_t *sg = buf + npix;
    uint8_t *sb = buf + npix * 2u;
    uint8_t *sa = buf + npix * 3u;
    uint8_t *tmp = buf + npix * 4u;
    uint8_t *dr = buf + npix * 5u;
    uint8_t *dg = buf + npix * 6u;
    uint8_t *db = buf + npix * 7u;

    size_t i = 0;
#if defined(M11_USE_NEON)
    for (; i + 16 <= npix; i += 16) {
        uint8x16x4_t v = vld4q_u8(rgba + i * 4u);
        vst1q_u8(sr + i, v.val[0]);
        vst1q_u8(sg + i, v.val[1]);
        vst1q_u8(sb + i, v.val[2]);
        vst1q_u8(sa + i, v.val[3]);
    }
#endif
    for (; i < npix; i++) {
        sr[i] = rgba[i * 4u];
        sg[i] = rgba[i * 4u + 1u];
        sb[i] = rgba[i * 4u + 2u];
        sa[i] = rgba[i * 4u + 3u];
    }

    box_blur_plane_u8(sr, tmp, dr, w, h, radius_r);
    box_blur_plane_u8(sg, tmp, dg, w, h, radius_g);
    box_blur_plane_u8(sb, tmp, db, w, h, radius_b);

    i = 0;
#if defined(M11_USE_NEON)
    for (; i + 16 <= npix; i += 16) {
        uint8x16x4_t v;
        v.val[0] = vld1q_u8(dr + i);
        v.val[1] = vld1q_u8(dg + i);
        v.val[2] = vld1q_u8(db + i);
        v.val[3] = vld1q_u8(sa + i);
        vst4q_u8(out_rgba + i * 4u, v);
    }
#endif
    for (; i < npix; i++) {
        out_rgba[i * 4u]      = dr[i];
        out_rgba[i * 4u + 1u] = dg[i];
        out_rgba[i * 4u + 2u] = db[i];
        out_rgba[i * 4u + 3u] = sa[i];
    }

    free(buf);
    return 0;
}

/* =========================================================================
 * 10. RGBA8888 -> BT.601 Luma & Monochrome
 * ========================================================================= */

M11_EXPORT int m11_rgba_to_luma(
    const uint8_t *rgba, int w, int h, uint8_t *out_luma
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!rgba || !out_luma) return -1;
    compute_luma_u8(rgba, w, h, out_luma);
    return 0;
}

M11_EXPORT int m11_rgba_to_monochrome(
    const uint8_t *rgba, int w, int h, uint8_t *out_rgba
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!rgba || !out_rgba) return -1;

    size_t npix = (size_t)w * (size_t)h;
    size_t i = 0;
#if defined(M11_USE_NEON)
    const uint8x8_t v_77 = vdup_n_u8(77);
    const uint8x8_t v_150 = vdup_n_u8(150);
    const uint8x8_t v_29 = vdup_n_u8(29);
    for (; i + 16 <= npix; i += 16) {
        uint8x16x4_t px = vld4q_u8(rgba + i * 4u);
        uint16x8_t lo = vmlal_u8(vmlal_u8(vmull_u8(vget_low_u8(px.val[0]), v_77),
                                          vget_low_u8(px.val[1]), v_150),
                                 vget_low_u8(px.val[2]), v_29);
        uint16x8_t hi = vmlal_u8(vmlal_u8(vmull_u8(vget_high_u8(px.val[0]), v_77),
                                          vget_high_u8(px.val[1]), v_150),
                                 vget_high_u8(px.val[2]), v_29);
        uint8x16_t yv = vcombine_u8(vshrn_n_u16(lo, 8), vshrn_n_u16(hi, 8));
        uint8x16x4_t res;
        res.val[0] = yv;
        res.val[1] = yv;
        res.val[2] = yv;
        res.val[3] = px.val[3];
        vst4q_u8(out_rgba + i * 4u, res);
    }
#elif defined(M11_USE_AVX2)
    const __m256i v_mask_rb = _mm256_set1_epi32(0x00FF00FF);
    const __m256i v_w_rb = _mm256_set1_epi32((29 << 16) | 77);
    const __m256i v_w_ga = _mm256_set1_epi32(150);
    const __m256i v_alpha_mask = _mm256_set1_epi32((int)0xFF000000u);
    const __m256i v_rep_y = _mm256_set1_epi32(0x00010101);
    for (; i + 8 <= npix; i += 8) {
        __m256i px = _mm256_loadu_si256((const __m256i *)(const void *)(rgba + i * 4u));
        __m256i rb16 = _mm256_and_si256(px, v_mask_rb);
        __m256i ga16 = _mm256_and_si256(_mm256_srli_epi16(px, 8), v_mask_rb);
        __m256i sum_rb = _mm256_madd_epi16(rb16, v_w_rb);
        __m256i sum_g = _mm256_madd_epi16(ga16, v_w_ga);
        __m256i y32 = _mm256_srli_epi32(_mm256_add_epi32(sum_rb, sum_g), 8);
        __m256i rgb = _mm256_mullo_epi32(y32, v_rep_y);
        __m256i out_v = _mm256_or_si256(rgb, _mm256_and_si256(px, v_alpha_mask));
        _mm256_storeu_si256((__m256i *)(void *)(out_rgba + i * 4u), out_v);
    }
#endif
    for (; i < npix; i++) {
        const uint8_t *p = rgba + i * 4u;
        uint8_t yv = (uint8_t)((77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8);
        uint8_t *q = out_rgba + i * 4u;
        q[0] = yv;
        q[1] = yv;
        q[2] = yv;
        q[3] = p[3];
    }
    return 0;
}

/* =========================================================================
 * 11. Leica M11 16-bit LE RGBA4444 -> RGBA8888 Unpack + Opaque Pixel Count
 *     Bit layout (verified in soc.py:1551 & webui.py:224):
 *       px = byte0 | (byte1 << 8)
 *       R = ((px >> 12) & 0xF) * 17
 *       G = ((px >>  8) & 0xF) * 17
 *       B = ((px >>  4) & 0xF) * 17
 *       A = ( px        & 0xF) * 17
 * ========================================================================= */

M11_EXPORT int m11_rgba4444_to_rgba8888(
    const uint8_t *raw, size_t raw_len,
    int w, int h, int stride_bytes,
    uint8_t *out_rgba, uint64_t *out_opaque_count
) {
    if (w < 0 || h < 0) return -1;
    if (out_opaque_count) *out_opaque_count = 0;
    if (w == 0 || h == 0) return 0;
    int min_stride = w * 2;
    if (stride_bytes == 0) stride_bytes = min_stride;
    if (stride_bytes < min_stride) return -1;
    if (!raw || !out_rgba) return -1;

    size_t min_raw = (size_t)(h - 1) * (size_t)stride_bytes + (size_t)min_stride;
    if (raw_len < min_raw) return -1;

    uint64_t total_opaque = 0;

#if defined(M11_USE_NEON)
    const uint8x16_t v_f0 = vdupq_n_u8(0xF0);
    const uint8x16_t v_0f = vdupq_n_u8(0x0F);
#elif defined(M11_USE_AVX2)
    const __m256i v_0f = _mm256_set1_epi32(0x0F);
    const __m256i v_17 = _mm256_set1_epi32(17);
    const __m256i v_zero = _mm256_setzero_si256();
#endif

    for (int y = 0; y < h; y++) {
        const uint8_t *src = raw + (size_t)y * (size_t)stride_bytes;
        uint8_t *dst = out_rgba + (size_t)y * (size_t)w * 4u;
        uint64_t row_opaque = 0;
        int x = 0;

#if defined(M11_USE_NEON)
        uint32x4_t v_op = vdupq_n_u32(0);
        for (; x + 16 <= w; x += 16) {
            uint8x16x2_t pair = vld2q_u8(src + (size_t)x * 2u);
            uint8x16_t lo = pair.val[0];
            uint8x16_t hi = pair.val[1];
            uint8x16_t r_hi = vandq_u8(hi, v_f0);
            uint8x16_t g_lo = vandq_u8(hi, v_0f);
            uint8x16_t b_hi = vandq_u8(lo, v_f0);
            uint8x16_t a_lo = vandq_u8(lo, v_0f);

            uint8x16x4_t out_v;
            out_v.val[0] = vorrq_u8(r_hi, vshrq_n_u8(r_hi, 4));
            out_v.val[1] = vorrq_u8(g_lo, vshlq_n_u8(g_lo, 4));
            out_v.val[2] = vorrq_u8(b_hi, vshrq_n_u8(b_hi, 4));
            out_v.val[3] = vorrq_u8(a_lo, vshlq_n_u8(a_lo, 4));
            vst4q_u8(dst + (size_t)x * 4u, out_v);

            if (out_opaque_count) {
                uint8x16_t nz = vshrq_n_u8(vtstq_u8(a_lo, a_lo), 7);
                v_op = vpadalq_u16(v_op, vpaddlq_u8(nz));
            }
        }
        if (out_opaque_count) {
            row_opaque += (uint64_t)vaddvq_u32(v_op);
        }
#elif defined(M11_USE_AVX2)
        static const uint8_t popcnt8[16] = {
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
        };
        for (; x + 8 <= w; x += 8) {
            __m128i v16 = _mm_loadu_si128((const __m128i *)(const void *)(src + (size_t)x * 2u));
            __m256i px = _mm256_cvtepu16_epi32(v16);
            __m256i r = _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(px, 12), v_0f), v_17);
            __m256i g = _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(px, 8), v_0f), v_17);
            __m256i b = _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(px, 4), v_0f), v_17);
            __m256i a_nib = _mm256_and_si256(px, v_0f);
            __m256i a = _mm256_mullo_epi32(a_nib, v_17);
            __m256i packed = _mm256_or_si256(
                _mm256_or_si256(r, _mm256_slli_epi32(g, 8)),
                _mm256_or_si256(_mm256_slli_epi32(b, 16), _mm256_slli_epi32(a, 24))
            );
            _mm256_storeu_si256((__m256i *)(void *)(dst + (size_t)x * 4u), packed);
            if (out_opaque_count) {
                __m256i eq0 = _mm256_cmpeq_epi32(a_nib, v_zero);
                unsigned zmask = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(eq0));
                unsigned zeros = (unsigned)popcnt8[zmask & 0xFu] + (unsigned)popcnt8[(zmask >> 4) & 0xFu];
                row_opaque += (uint64_t)(8u - zeros);
            }
        }
#endif
        for (; x < w; x++) {
            uint8_t b0 = src[(size_t)x * 2u];
            uint8_t b1 = src[(size_t)x * 2u + 1u];
            uint8_t r = (uint8_t)((b1 & 0xF0u) | (b1 >> 4));
            uint8_t g = (uint8_t)((b1 & 0x0Fu) * 17u);
            uint8_t b = (uint8_t)((b0 & 0xF0u) | (b0 >> 4));
            uint8_t a = (uint8_t)((b0 & 0x0Fu) * 17u);
            uint8_t *q = dst + (size_t)x * 4u;
            q[0] = r;
            q[1] = g;
            q[2] = b;
            q[3] = a;
            if (a != 0) row_opaque++;
        }
        total_opaque += row_opaque;
    }

    if (out_opaque_count) *out_opaque_count = total_opaque;
    return 0;
}

/* =========================================================================
 * 12. Fast 2x RGBA Upscale (Nearest-Neighbor & Half-Pixel Bilinear)
 * ========================================================================= */

static void bilinear_blend_row_u8(
    const uint8_t *a, const uint8_t *b, uint8_t *dst, size_t nbytes
) {
    /* Exact (3*a + b + 2) >> 2 */
    size_t i = 0;
#if defined(M11_USE_NEON)
    const uint16x8_t v_two = vdupq_n_u16(2);
    for (; i + 16 <= nbytes; i += 16) {
        uint8x16_t va = vld1q_u8(a + i);
        uint8x16_t vb = vld1q_u8(b + i);
        uint16x8_t alo = vmovl_u8(vget_low_u8(va));
        uint16x8_t ahi = vmovl_u8(vget_high_u8(va));
        uint16x8_t blo = vmovl_u8(vget_low_u8(vb));
        uint16x8_t bhi = vmovl_u8(vget_high_u8(vb));
        uint16x8_t rlo = vaddq_u16(vaddq_u16(vaddq_u16(alo, vshlq_n_u16(alo, 1)), blo), v_two);
        uint16x8_t rhi = vaddq_u16(vaddq_u16(vaddq_u16(ahi, vshlq_n_u16(ahi, 1)), bhi), v_two);
        vst1q_u8(dst + i, vcombine_u8(vshrn_n_u16(rlo, 2), vshrn_n_u16(rhi, 2)));
    }
#elif defined(M11_USE_AVX2)
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_two = _mm256_set1_epi16(2);
    for (; i + 16 <= nbytes; i += 16) {
        __m128i va8 = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i vb8 = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        __m256i va = _mm256_cvtepu8_epi16(va8);
        __m256i vb = _mm256_cvtepu8_epi16(vb8);
        __m256i sum = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_add_epi16(va, _mm256_slli_epi16(va, 1)), vb),
            v_two
        );
        __m256i shifted = _mm256_srli_epi16(sum, 2);
        __m256i packed = _mm256_packus_epi16(shifted, v_zero);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm_storeu_si128((__m128i *)(void *)(dst + i), _mm256_castsi256_si128(packed));
    }
#endif
    for (; i < nbytes; i++) {
        dst[i] = (uint8_t)((3u * (uint32_t)a[i] + (uint32_t)b[i] + 2u) >> 2);
    }
}

M11_EXPORT int m11_upscale_2x_rgba(
    const uint8_t *rgba, int w, int h, int bilinear, uint8_t *out_rgba
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!rgba || !out_rgba) return -1;

    size_t dst_w = (size_t)w * 2u;
    size_t dst_row_bytes = dst_w * 4u;

    if (!bilinear) {
        for (int y = 0; y < h; y++) {
            const uint8_t *src = rgba + (size_t)y * (size_t)w * 4u;
            uint8_t *dst0 = out_rgba + (size_t)(y * 2) * dst_row_bytes;
            uint8_t *dst1 = dst0 + dst_row_bytes;
            int x = 0;
#if defined(M11_USE_NEON)
            for (; x + 4 <= w; x += 4) {
                uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(src + (size_t)x * 4u));
                uint32x4_t lo = vzip1q_u32(v, v);
                uint32x4_t hi = vzip2q_u32(v, v);
                vst1q_u8(dst0 + (size_t)x * 8u, vreinterpretq_u8_u32(lo));
                vst1q_u8(dst0 + (size_t)x * 8u + 16u, vreinterpretq_u8_u32(hi));
            }
#elif defined(M11_USE_AVX2)
            for (; x + 4 <= w; x += 4) {
                __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(src + (size_t)x * 4u));
                __m128i lo = _mm_unpacklo_epi32(v, v);
                __m128i hi = _mm_unpackhi_epi32(v, v);
                _mm_storeu_si128((__m128i *)(void *)(dst0 + (size_t)x * 8u), lo);
                _mm_storeu_si128((__m128i *)(void *)(dst0 + (size_t)x * 8u + 16u), hi);
            }
#endif
            for (; x < w; x++) {
                const uint8_t *s = src + (size_t)x * 4u;
                uint8_t *d = dst0 + (size_t)x * 8u;
                memcpy(d, s, 4u);
                memcpy(d + 4u, s, 4u);
            }
            memcpy(dst1, dst0, dst_row_bytes);
        }
        return 0;
    }

    /* Bilinear 2x: horizontally upsample rows into ring buffer, then blend vertically */
    uint8_t *hrows = (uint8_t *)malloc(dst_row_bytes * 3u);
    if (!hrows) return -2;

    for (int y = 0; y < h; y++) {
        int ym = (y > 0) ? (y - 1) : 0;
        int yp = (y + 1 < h) ? (y + 1) : (h - 1);
        int ys[3] = {ym, y, yp};
        for (int k = 0; k < 3; k++) {
            const uint8_t *src = rgba + (size_t)ys[k] * (size_t)w * 4u;
            uint8_t *hrow = hrows + (size_t)k * dst_row_bytes;
            for (int x = 0; x < w; x++) {
                int xm = (x > 0) ? (x - 1) : 0;
                int xp = (x + 1 < w) ? (x + 1) : (w - 1);
                const uint8_t *pc = src + (size_t)x * 4u;
                const uint8_t *pl = src + (size_t)xm * 4u;
                const uint8_t *pr = src + (size_t)xp * 4u;
                uint8_t *d0 = hrow + (size_t)(2 * x) * 4u;
                uint8_t *d1 = d0 + 4u;
                for (int c = 0; c < 4; c++) {
                    d0[c] = (uint8_t)((3u * (uint32_t)pc[c] + (uint32_t)pl[c] + 2u) >> 2);
                    d1[c] = (uint8_t)((3u * (uint32_t)pc[c] + (uint32_t)pr[c] + 2u) >> 2);
                }
            }
        }
        uint8_t *dst0 = out_rgba + (size_t)(y * 2) * dst_row_bytes;
        uint8_t *dst1 = dst0 + dst_row_bytes;
        bilinear_blend_row_u8(hrows + dst_row_bytes, hrows, dst0, dst_row_bytes);
        bilinear_blend_row_u8(hrows + dst_row_bytes, hrows + dst_row_bytes * 2u, dst1, dst_row_bytes);
    }

    free(hrows);
    return 0;
}

/* =========================================================================
 * 13. Masked Composite & Fused 3-Plane Depth Bokeh Blend (bit-exact /255)
 * ========================================================================= */

#if defined(M11_USE_NEON)
static inline uint8x16_t neon_lerp_u8(uint8x16_t bg, uint8x16_t fg, uint8x16_t a) {
    const uint8x16_t v255 = vdupq_n_u8(255);
    const uint16x8_t v128 = vdupq_n_u16(128);
    uint8x16_t inv = vsubq_u8(v255, a);
    uint16x8_t lo = vaddq_u16(
        vmlal_u8(vmull_u8(vget_low_u8(fg), vget_low_u8(a)),
                 vget_low_u8(bg), vget_low_u8(inv)),
        v128
    );
    uint16x8_t hi = vaddq_u16(
        vmlal_u8(vmull_u8(vget_high_u8(fg), vget_high_u8(a)),
                 vget_high_u8(bg), vget_high_u8(inv)),
        v128
    );
    return vcombine_u8(
        vshrn_n_u16(vsraq_n_u16(lo, lo, 8), 8),
        vshrn_n_u16(vsraq_n_u16(hi, hi, 8), 8)
    );
}
#endif

static inline uint8_t scalar_lerp_u8(uint8_t bg, uint8_t fg, uint32_t a) {
    if (a == 0u) return bg;
    if (a == 255u) return fg;
    return (uint8_t)(((uint32_t)fg * a + (uint32_t)bg * (255u - a) + 127u) / 255u);
}

M11_EXPORT int m11_composite_masked_luma(
    const uint8_t *dst, const uint8_t *src, const uint8_t *mask, size_t n, uint8_t *out
) {
    if (n == 0) return 0;
    if (!dst || !src || !mask || !out) return -1;
    for (size_t i = 0; i < n; i++) {
        uint32_t a = mask[i];
        out[i] = (uint8_t)((src[i] * a + dst[i] * (255u - a) + 127u) / 255u);
    }
    return 0;
}

/* Move a plane sideways by a fraction of a pixel. Matches Python's float arithmetic and
 * round-half-to-even, so the products must stay separate statements (no fused multiply-add). */
M11_EXPORT int m11_shift_luma_x(const uint8_t *in, int w, int h, double shift, uint8_t *out) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!in || !out || !isfinite(shift)) return -1;
    int max_x = w - 1;
    for (int x = 0; x < w; x++) {
        double sx = x - shift, f = 0.0;
        int x0, x1;
        if (sx <= 0.0) {
            x0 = x1 = 0;
        } else if (sx >= max_x) {
            x0 = x1 = max_x;
        } else {
            x0 = (int)floor(sx);
            x1 = x0 + 1;
            f = sx - x0;
        }
        double g = 1.0 - f;
        for (int y = 0; y < h; y++) {
            size_t row = (size_t)y * (size_t)w;
            double a = in[row + (size_t)x0] * g;
            double b = in[row + (size_t)x1] * f;
            out[row + (size_t)x] = (uint8_t)rint(a + b);
        }
    }
    return 0;
}

M11_EXPORT int m11_composite_masked_rgba(
    const uint8_t *dst_rgba, const uint8_t *src_rgba, const uint8_t *mask_u8,
    int w, int h, uint8_t *out_rgba
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!dst_rgba || !src_rgba || !mask_u8 || !out_rgba) return -1;

    size_t npix = (size_t)w * (size_t)h;
    size_t i = 0;

#if defined(M11_USE_NEON)
    for (; i + 16 <= npix; i += 16) {
        size_t off = i * 4u;
        uint8x16x4_t b = vld4q_u8(dst_rgba + off);
        uint8x16x4_t s = vld4q_u8(src_rgba + off);
        uint8x16_t a = vld1q_u8(mask_u8 + i);
        uint8x16x4_t res;
        res.val[0] = neon_lerp_u8(b.val[0], s.val[0], a);
        res.val[1] = neon_lerp_u8(b.val[1], s.val[1], a);
        res.val[2] = neon_lerp_u8(b.val[2], s.val[2], a);
        res.val[3] = vorrq_u8(b.val[3], vtstq_u8(a, a));
        vst4q_u8(out_rgba + off, res);
    }
#endif
    for (; i < npix; i++) {
        size_t off = i * 4u;
        uint32_t a = mask_u8[i];
        if (a == 0u) {
            memcpy(out_rgba + off, dst_rgba + off, 4u);
        } else if (a == 255u) {
            out_rgba[off]     = src_rgba[off];
            out_rgba[off + 1] = src_rgba[off + 1];
            out_rgba[off + 2] = src_rgba[off + 2];
            out_rgba[off + 3] = 255u;
        } else {
            out_rgba[off]     = scalar_lerp_u8(dst_rgba[off], src_rgba[off], a);
            out_rgba[off + 1] = scalar_lerp_u8(dst_rgba[off + 1], src_rgba[off + 1], a);
            out_rgba[off + 2] = scalar_lerp_u8(dst_rgba[off + 2], src_rgba[off + 2], a);
            out_rgba[off + 3] = 255u;
        }
    }
    return 0;
}

M11_EXPORT int m11_blend_3plane_depth_rgba(
    const uint8_t *fg_rgba, const uint8_t *subj_rgba, const uint8_t *bg_rgba,
    const uint8_t *fg_mask_u8, const uint8_t *subj_mask_u8,
    int w, int h, uint8_t *out_rgba
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0) return 0;
    if (!subj_rgba || !bg_rgba || !subj_mask_u8 || !out_rgba) return -1;
    if (!fg_rgba || !fg_mask_u8) {
        return m11_composite_masked_rgba(bg_rgba, subj_rgba, subj_mask_u8, w, h, out_rgba);
    }

    size_t npix = (size_t)w * (size_t)h;
    size_t i = 0;

#if defined(M11_USE_NEON)
    for (; i + 16 <= npix; i += 16) {
        size_t off = i * 4u;
        uint8x16x4_t b = vld4q_u8(bg_rgba + off);
        uint8x16x4_t s = vld4q_u8(subj_rgba + off);
        uint8x16x4_t f = vld4q_u8(fg_rgba + off);
        uint8x16_t sa = vld1q_u8(subj_mask_u8 + i);
        uint8x16_t fa = vld1q_u8(fg_mask_u8 + i);
        uint8x16x4_t res;
        for (int c = 0; c < 3; c++) {
            uint8x16_t mid = neon_lerp_u8(b.val[c], s.val[c], sa);
            res.val[c] = neon_lerp_u8(mid, f.val[c], fa);
        }
        uint8x16_t any_a = vorrq_u8(sa, fa);
        res.val[3] = vorrq_u8(b.val[3], vtstq_u8(any_a, any_a));
        vst4q_u8(out_rgba + off, res);
    }
#endif
    for (; i < npix; i++) {
        size_t off = i * 4u;
        uint32_t sa = subj_mask_u8[i];
        uint32_t fa = fg_mask_u8[i];
        uint8_t mr = scalar_lerp_u8(bg_rgba[off], subj_rgba[off], sa);
        uint8_t mg = scalar_lerp_u8(bg_rgba[off + 1], subj_rgba[off + 1], sa);
        uint8_t mb = scalar_lerp_u8(bg_rgba[off + 2], subj_rgba[off + 2], sa);
        out_rgba[off]     = scalar_lerp_u8(mr, fg_rgba[off], fa);
        out_rgba[off + 1] = scalar_lerp_u8(mg, fg_rgba[off + 1], fa);
        out_rgba[off + 2] = scalar_lerp_u8(mb, fg_rgba[off + 2], fa);
        out_rgba[off + 3] = (sa != 0u || fa != 0u) ? 255u : bg_rgba[off + 3];
    }
    return 0;
}

/* =========================================================================
 * 14. Fast RGBA Resize / Downsample (with optional aspect-cover center crop)
 * ========================================================================= */

M11_EXPORT int m11_downsample_rgba(
    const uint8_t *rgba, int w, int h,
    int dst_w, int dst_h, int crop_cover,
    uint8_t *out_rgba
) {
    if (w < 0 || h < 0 || dst_w < 0 || dst_h < 0) return -1;
    if (dst_w == 0 || dst_h == 0) return 0;
    if (w == 0 || h == 0 || !rgba || !out_rgba) return -1;

    if (w == dst_w && h == dst_h) {
        if (out_rgba != rgba) memcpy(out_rgba, rgba, (size_t)w * (size_t)h * 4u);
        return 0;
    }
    if (dst_w == w * 2 && dst_h == h * 2) {
        return m11_upscale_2x_rgba(rgba, w, h, 0, out_rgba);
    }

    int x0 = 0, y0 = 0, crop_w = w, crop_h = h;
    if (crop_cover) {
        double src_aspect = (double)w / (double)h;
        double dst_aspect = (double)dst_w / (double)dst_h;
        if (src_aspect > dst_aspect) {
            crop_h = h;
            crop_w = clamp_i(round_half_even_f64((double)h * dst_aspect), 1, w);
        } else {
            crop_w = w;
            crop_h = clamp_i(round_half_even_f64((double)w / dst_aspect), 1, h);
        }
        x0 = (w - crop_w) / 2;
        y0 = (h - crop_h) / 2;
    }

    size_t *x_map = (size_t *)malloc((size_t)dst_w * sizeof(size_t));
    if (!x_map) return -2;
    for (int dx = 0; dx < dst_w; dx++) {
        int sx = (int)(((int64_t)dx * (int64_t)crop_w) / (int64_t)dst_w);
        if (sx >= crop_w) sx = crop_w - 1;
        x_map[dx] = (size_t)(x0 + sx) * 4u;
    }

    for (int dy = 0; dy < dst_h; dy++) {
        int sy = (int)(((int64_t)dy * (int64_t)crop_h) / (int64_t)dst_h);
        if (sy >= crop_h) sy = crop_h - 1;
        const uint8_t *srow = rgba + (size_t)(y0 + sy) * (size_t)w * 4u;
        uint8_t *drow = out_rgba + (size_t)dy * (size_t)dst_w * 4u;
        for (int dx = 0; dx < dst_w; dx++) {
            memcpy(drow + (size_t)dx * 4u, srow + x_map[dx], 4u);
        }
    }

    free(x_map);
    return 0;
}

/* =========================================================================
 * 15. Focus Analysis Grid Downsample (Luma + Skin + Chroma Gate)
 * ========================================================================= */

M11_EXPORT int m11_downsample_luma_skin(
    const uint8_t *rgba, int w, int h, int max_dim,
    int sw, int sh,
    uint8_t *out_luma, uint8_t *out_skin, int *out_has_chroma
) {
    if (w <= 0 || h <= 0 || max_dim <= 0 || sw <= 0 || sh <= 0) return -1;
    if (!rgba || !out_luma || !out_skin || !out_has_chroma) return -1;

    int max_wh = (w > h) ? w : h;
    int scale = (int)ceil((double)max_wh / (double)max_dim);
    if (scale < 1) scale = 1;
    int exp_sw = w / scale;
    if (exp_sw < 1) exp_sw = 1;
    int exp_sh = h / scale;
    if (exp_sh < 1) exp_sh = 1;
    if (sw != exp_sw || sh != exp_sh) return -1;

    int half = scale / 2;
    uint64_t chroma_sum = 0;

    for (int sy = 0; sy < sh; sy++) {
        int fy = sy * scale + half;
        if (fy >= h) fy = h - 1;
        const uint8_t *srow = rgba + (size_t)fy * (size_t)w * 4u;
        uint8_t *dl = out_luma + (size_t)sy * (size_t)sw;
        uint8_t *ds = out_skin + (size_t)sy * (size_t)sw;
        for (int sx = 0; sx < sw; sx++) {
            int fx = sx * scale + half;
            if (fx >= w) fx = w - 1;
            const uint8_t *p = srow + (size_t)fx * 4u;
            int32_t r = p[0], g = p[1], b = p[2];
            int32_t yv = (77 * r + 150 * g + 29 * b) >> 8;
            dl[sx] = (uint8_t)yv;
            int32_t drg = r - g;
            if (drg < 0) drg = -drg;
            int32_t dgb = g - b;
            if (dgb < 0) dgb = -dgb;
            chroma_sum += (uint64_t)(drg + dgb);
            int32_t cb = 128 + asr8_exact(-43 * r - 85 * g + 128 * b);
            int32_t cr = 128 + asr8_exact(128 * r - 107 * g - 21 * b);
            ds[sx] = (cb >= 75 && cb <= 130 && cr >= 131 && cr <= 178 && yv >= 35) ? 1u : 0u;
        }
    }

    size_t n = (size_t)sw * (size_t)sh;
    *out_has_chroma = ((double)chroma_sum / (double)(n > 0 ? n : 1u)) >= 4.0 ? 1 : 0;
    return 0;
}

/* =========================================================================
 * 16. Luma Variance over ROI & Frame Structure Metrics
 * ========================================================================= */

M11_EXPORT int m11_luma_variance_roi(
    const uint8_t *luma, int w, int h,
    int x, int y, int rw, int rh,
    double *out_var
) {
    if (w < 0 || h < 0 || !out_var) return -1;
    *out_var = 0.0;
    if (w == 0 || h == 0 || rw <= 0 || rh <= 0) return 0;
    if (!luma) return -1;

    int x0 = clamp_i(x, 0, w);
    int y0 = clamp_i(y, 0, h);
    int64_t x1_64 = (int64_t)x + (int64_t)rw;
    int64_t y1_64 = (int64_t)y + (int64_t)rh;
    int x1 = (x1_64 > w) ? w : (x1_64 < 0 ? 0 : (int)x1_64);
    int y1 = (y1_64 > h) ? h : (y1_64 < 0 ? 0 : (int)y1_64);
    if (x0 >= x1 || y0 >= y1) return 0;

    double sum = 0.0;
    double sum2 = 0.0;
    size_t count = (size_t)(x1 - x0) * (size_t)(y1 - y0);

    for (int py = y0; py < y1; py++) {
        const uint8_t *row = luma + (size_t)py * (size_t)w;
        uint64_t rs = 0, rs2 = 0;
        int px = x0;
#if defined(M11_USE_NEON)
        uint32x4_t v_s = vdupq_n_u32(0);
        uint32x4_t v_s2 = vdupq_n_u32(0);
        for (; px + 16 <= x1; px += 16) {
            uint8x16_t a = vld1q_u8(row + px);
            v_s = vpadalq_u16(v_s, vpaddlq_u8(a));
            uint8x8_t al = vget_low_u8(a), ah = vget_high_u8(a);
            v_s2 = vpadalq_u16(vpadalq_u16(v_s2, vmull_u8(al, al)), vmull_u8(ah, ah));
        }
        rs += (uint64_t)vaddvq_u32(v_s);
        rs2 += (uint64_t)vaddvq_u32(v_s2);
#elif defined(M11_USE_AVX2)
        __m256i v_zero = _mm256_setzero_si256();
        __m256i v_sad = _mm256_setzero_si256();
        __m256i v_sq = _mm256_setzero_si256();
        for (; px + 16 <= x1; px += 16) {
            __m128i raw16 = _mm_loadu_si128((const __m128i *)(const void *)(row + px));
            __m256i v16 = _mm256_cvtepu8_epi16(raw16);
            __m256i sad = _mm256_sad_epu8(_mm256_castsi128_si256(raw16), v_zero);
            v_sad = _mm256_add_epi64(v_sad, sad);
            v_sq = _mm256_add_epi32(v_sq, _mm256_madd_epi16(v16, v16));
        }
        uint64_t sad_arr[4];
        uint32_t sq_arr[8];
        _mm256_storeu_si256((__m256i *)(void *)sad_arr, v_sad);
        _mm256_storeu_si256((__m256i *)(void *)sq_arr, v_sq);
        rs += sad_arr[0] + sad_arr[1];
        for (int k = 0; k < 8; k++) rs2 += (uint64_t)sq_arr[k];
#endif
        for (; px < x1; px++) {
            uint32_t v = row[px];
            rs += v;
            rs2 += v * v;
        }
        sum += (double)rs;
        sum2 += (double)rs2;
    }

    double dn = (double)count;
    double mean = sum / dn;
    double var = (sum2 / dn) - mean * mean;
    if (var < 0.0) var = 0.0;
    *out_var = var;
    return 0;
}

M11_EXPORT int m11_frame_structure_metrics(
    const uint8_t *luma, int sw, int sh,
    double *out_std1, double *out_coherence
) {
    if (sw < 0 || sh < 0 || !out_std1 || !out_coherence) return -1;
    *out_std1 = 0.0;
    *out_coherence = 0.0;
    size_t n = (size_t)sw * (size_t)sh;
    if (n < 16u) return 0;
    if (!luma) return -1;

    double var1 = 0.0;
    if (m11_luma_variance_roi(luma, sw, sh, 0, 0, sw, sh, &var1) != 0) return -1;
    double std1 = sqrt(var1);
    *out_std1 = std1;
    if (std1 < 3.0) {
        *out_coherence = 0.0;
        return 0;
    }

    int bw = sw / 4;
    int bh = sh / 4;
    if (bw < 2 || bh < 2) {
        *out_coherence = 1.0;
        return 0;
    }

    size_t nb = (size_t)bw * (size_t)bh;
    double bsum_all = 0.0;
    double bsum2_all = 0.0;
    for (int by = 0; by < bh; by++) {
        int y0 = by * 4;
        const uint8_t *r0 = luma + (size_t)y0 * (size_t)sw;
        const uint8_t *r1 = r0 + (size_t)sw;
        const uint8_t *r2 = r1 + (size_t)sw;
        const uint8_t *r3 = r2 + (size_t)sw;
        for (int bx = 0; bx < bw; bx++) {
            int x0 = bx * 4;
            uint32_t bs = (uint32_t)r0[x0] + r0[x0 + 1] + r0[x0 + 2] + r0[x0 + 3]
                        + (uint32_t)r1[x0] + r1[x0 + 1] + r1[x0 + 2] + r1[x0 + 3]
                        + (uint32_t)r2[x0] + r2[x0 + 1] + r2[x0 + 2] + r2[x0 + 3]
                        + (uint32_t)r3[x0] + r3[x0 + 1] + r3[x0 + 2] + r3[x0 + 3];
            double bm = (double)bs * 0.0625;
            bsum_all += bm;
            bsum2_all += bm * bm;
        }
    }
    double dnb = (double)nb;
    double bmean = bsum_all / dnb;
    double var4 = (bsum2_all / dnb) - bmean * bmean;
    if (var4 < 0.0) var4 = 0.0;
    *out_coherence = var4 / (var1 + 1e-6);
    return 0;
}

/* =========================================================================
 * 17. Multi-Scale Haar-like Face Candidate Scanner (matches focus.py:685)
 * ========================================================================= */

static inline uint32_t ii_rect_sum(
    const uint32_t *ii, int stride, int x0, int y0, int x1, int y1
) {
    if (x1 <= x0 || y1 <= y0) return 0u;
    return ii[(size_t)y1 * (size_t)stride + (size_t)x1]
         - ii[(size_t)y0 * (size_t)stride + (size_t)x1]
         - ii[(size_t)y1 * (size_t)stride + (size_t)x0]
         + ii[(size_t)y0 * (size_t)stride + (size_t)x0];
}

static inline double ii_mean_box(
    const uint32_t *ii, int stride, int x0, int y0, int x1, int y1
) {
    int area = (x1 - x0) * (y1 - y0);
    if (area <= 0) return 0.0;
    return (double)ii_rect_sum(ii, stride, x0, y0, x1, y1) / (double)area;
}

static inline double min_luma_box_c(
    const uint8_t *luma, int sw, int sh, int x0, int y0, int x1, int y1
) {
    int ax0 = clamp_i(x0, 0, sw - 1);
    int ay0 = clamp_i(y0, 0, sh - 1);
    int ax1 = clamp_i(x1, ax0 + 1, sw);
    int ay1 = clamp_i(y1, ay0 + 1, sh);
    uint8_t best = 255u;
    for (int py = ay0; py < ay1; py++) {
        const uint8_t *row = luma + (size_t)py * (size_t)sw;
        for (int px = ax0; px < ax1; px++) {
            uint8_t v = row[px];
            if (v < best) best = v;
        }
    }
    return (double)best;
}

M11_EXPORT int m11_detect_face_candidates(
    const uint8_t *luma, const uint32_t *ii_y, const uint32_t *ii_skin,
    int sw, int sh, int has_chroma,
    double *out_scores, int *out_boxes, int max_candidates, int *out_count
) {
    if (sw < 0 || sh < 0 || max_candidates < 0 || !out_count) return -1;
    *out_count = 0;
    int min_dim = (sw < sh) ? sw : sh;
    if (min_dim < 20) return 0;
    if (!luma || !ii_y || !out_scores || !out_boxes) return -1;

    int stride = sw + 1;
    int w_cur = round_half_even_f64((double)min_dim * 0.15);
    if (w_cur < 12) w_cur = 12;
    int max_w = round_half_even_f64((double)min_dim * 0.58);
    if (max_w < w_cur) max_w = w_cur;

    int count = 0;

    while (w_cur <= max_w) {
        int h_cur = round_half_even_f64((double)w_cur * 1.12);
        if (h_cur < 14) h_cur = 14;
        if (h_cur <= sh - 2 && w_cur <= sw - 2) {
            int wf = w_cur;
            int hf = h_cur;
            int step = wf / 8;
            if (step < 2) step = 2;

            int fh_y0 = (int)(0.06 * hf);
            int fh_y1 = (int)(0.22 * hf);
            if (fh_y1 < fh_y0 + 1) fh_y1 = fh_y0 + 1;
            int fh_x0 = (int)(0.20 * wf);
            int fh_x1 = (int)(0.80 * wf);
            if (fh_x1 < fh_x0 + 1) fh_x1 = fh_x0 + 1;

            int ey_y0 = (int)(0.20 * hf);
            int ey_y1 = (int)(0.48 * hf);
            if (ey_y1 < ey_y0 + 1) ey_y1 = ey_y0 + 1;
            int el_x0 = (int)(0.14 * wf);
            int el_x1 = (int)(0.43 * wf);
            if (el_x1 < el_x0 + 1) el_x1 = el_x0 + 1;
            int er_x0 = (int)(0.57 * wf);
            int er_x1 = (int)(0.86 * wf);
            if (er_x1 < er_x0 + 1) er_x1 = er_x0 + 1;
            int br_x0 = (int)(0.43 * wf);
            int br_x1 = (int)(0.57 * wf);
            if (br_x1 < br_x0 + 1) br_x1 = br_x0 + 1;

            int ck_y0 = (int)(0.50 * hf);
            int ck_y1 = (int)(0.68 * hf);
            if (ck_y1 < ck_y0 + 1) ck_y1 = ck_y0 + 1;
            int ck_x0 = (int)(0.16 * wf);
            int ck_x1 = (int)(0.84 * wf);
            if (ck_x1 < ck_x0 + 1) ck_x1 = ck_x0 + 1;

            int mo_y0 = (int)(0.66 * hf);
            int mo_y1 = (int)(0.86 * hf);
            if (mo_y1 < mo_y0 + 1) mo_y1 = mo_y0 + 1;
            int mo_x0 = (int)(0.26 * wf);
            int mo_x1 = (int)(0.74 * wf);
            if (mo_x1 < mo_x0 + 1) mo_x1 = mo_x0 + 1;

            int skin_x0_off = (int)(0.15 * wf);
            int skin_y0_off = (int)(0.12 * hf);
            int skin_x1_off = (int)(0.85 * wf);
            int skin_y1_off = (int)(0.88 * hf);
            int ck_l_x0 = (int)(0.14 * wf);
            int ck_r_x1 = (int)(0.86 * wf);
            int wf_half = wf / 2;

            double sb_denom = (double)min_dim * 0.22;
            if (sb_denom < 12.0) sb_denom = 12.0;
            double size_bonus = (double)wf / sb_denom;
            if (size_bonus > 1.0) size_bonus = 1.0;

            double inv_hsw = 1.0 / (0.5 * (double)sw > 1.0 ? 0.5 * (double)sw : 1.0);
            double inv_hsh = 1.0 / (0.5 * (double)sh > 1.0 ? 0.5 * (double)sh : 1.0);

            for (int y = 1; y < sh - hf - 1; y += step) {
                for (int x = 1; x < sw - wf - 1; x += step) {
                    double skin_frac = 0.0;
                    double skin_bg_frac = 0.0;
                    if (has_chroma && ii_skin != NULL) {
                        skin_frac = ii_mean_box(ii_skin, stride,
                                                x + skin_x0_off, y + skin_y0_off,
                                                x + skin_x1_off, y + skin_y1_off);
                        if (skin_frac < 0.42) continue;
                        double skin_l = ii_mean_box(ii_skin, stride,
                                                    x + ck_l_x0, y + ck_y0,
                                                    x + wf_half, y + ck_y1);
                        double skin_r = ii_mean_box(ii_skin, stride,
                                                    x + wf_half, y + ck_y0,
                                                    x + ck_r_x1, y + ck_y1);
                        if (skin_l < 0.40 || skin_r < 0.40) continue;
                        int ox0 = x - wf / 2; if (ox0 < 0) ox0 = 0;
                        int oy0 = y - hf / 3; if (oy0 < 0) oy0 = 0;
                        int ox1 = x + wf + wf / 2; if (ox1 > sw) ox1 = sw;
                        int oy1 = y + hf + hf / 3; if (oy1 > sh) oy1 = sh;
                        int outer_area = (ox1 - ox0) * (oy1 - oy0) - wf * hf;
                        if (outer_area > 0) {
                            uint32_t outer_skin = ii_rect_sum(ii_skin, stride, ox0, oy0, ox1, oy1)
                                                - ii_rect_sum(ii_skin, stride, x, y, x + wf, y + hf);
                            skin_bg_frac = (double)outer_skin / (double)outer_area;
                        }
                        if (skin_frac - skin_bg_frac < 0.22) continue;
                    }

                    double fh_m = ii_mean_box(ii_y, stride, x + fh_x0, y + fh_y0, x + fh_x1, y + fh_y1);
                    double el_m = ii_mean_box(ii_y, stride, x + el_x0, y + ey_y0, x + el_x1, y + ey_y1);
                    double er_m = ii_mean_box(ii_y, stride, x + er_x0, y + ey_y0, x + er_x1, y + ey_y1);
                    double br_m = ii_mean_box(ii_y, stride, x + br_x0, y + ey_y0, x + br_x1, y + ey_y1);
                    double ck_m = ii_mean_box(ii_y, stride, x + ck_x0, y + ck_y0, x + ck_x1, y + ck_y1);
                    double mo_m = ii_mean_box(ii_y, stride, x + mo_x0, y + mo_y0, x + mo_x1, y + mo_y1);

                    double eye_avg = 0.5 * (el_m + er_m);
                    double mid_fc = 0.5 * (fh_m + ck_m);
                    double surr_avg = (ck_m > mid_fc) ? ck_m : mid_fc;
                    double el_min = min_luma_box_c(luma, sw, sh, x + el_x0, y + ey_y0, x + el_x1, y + ey_y1);
                    double er_min = min_luma_box_c(luma, sw, sh, x + er_x0, y + ey_y0, x + er_x1, y + ey_y1);
                    double mo_min = min_luma_box_c(luma, sw, sh, x + mo_x0, y + mo_y0, x + mo_x1, y + mo_y1);

                    double dl1 = surr_avg - el_m, dl2 = 0.42 * (ck_m - el_min);
                    double dark_l = (dl1 > dl2) ? dl1 : dl2;
                    double dr1 = surr_avg - er_m, dr2 = 0.42 * (ck_m - er_min);
                    double dark_r = (dr1 > dr2) ? dr1 : dr2;
                    double c_eye = (dark_l < dark_r) ? dark_l : dark_r;
                    if (c_eye < 8.0) continue;

                    double min_el_er = (el_min < er_min) ? el_min : er_min;
                    if (br_m < min_el_er + 8.0) continue;

                    double eye_asym = fabs(el_m - er_m);
                    double min_asym = fabs(el_min - er_min);
                    if (eye_asym > 26.0 || min_asym > 36.0) continue;

                    double ck_l = ii_mean_box(ii_y, stride, x + ck_l_x0, y + ck_y0, x + wf_half, y + ck_y1);
                    double ck_r = ii_mean_box(ii_y, stride, x + wf_half, y + ck_y0, x + ck_r_x1, y + ck_y1);
                    if (fabs(ck_l - ck_r) > 28.0) continue;

                    double cm1 = ck_m - mo_m, cm2 = 0.40 * (ck_m - mo_min);
                    double c_mo = (cm1 > cm2) ? cm1 : cm2;

                    if (!has_chroma) {
                        if ((ck_m - mo_m) < 4.0 || (br_m - eye_avg) < 3.0) continue;
                        int ox0 = x - wf / 3; if (ox0 < 0) ox0 = 0;
                        int oy0 = y - hf / 3; if (oy0 < 0) oy0 = 0;
                        int ox1 = x + wf + wf / 3; if (ox1 > sw) ox1 = sw;
                        int oy1 = y + hf + hf / 3; if (oy1 > sh) oy1 = sh;
                        int outer_area = (ox1 - ox0) * (oy1 - oy0) - wf * hf;
                        if (outer_area > 0) {
                            double outer_y = (double)(
                                ii_rect_sum(ii_y, stride, ox0, oy0, ox1, oy1)
                                - ii_rect_sum(ii_y, stride, x, y, x + wf, y + hf)
                            ) / (double)outer_area;
                            if (fabs(ck_m - outer_y) < 14.0) continue;
                        }
                    }

                    double contrast_term = c_eye / 42.0;
                    if (contrast_term > 1.0) contrast_term = 1.0;
                    double sym_term = 1.0 - (eye_asym + 0.5 * fabs(ck_l - ck_r)) / 45.0;
                    if (sym_term < 0.0) sym_term = 0.0;
                    double mouth_term = c_mo / 26.0;
                    if (mouth_term < 0.0) mouth_term = 0.0;
                    if (mouth_term > 1.0) mouth_term = 1.0;
                    double skin_term = 0.55;
                    if (has_chroma) {
                        skin_term = (skin_frac - 0.6 * skin_bg_frac) / 0.72;
                        if (skin_term < 0.0) skin_term = 0.0;
                        if (skin_term > 1.0) skin_term = 1.0;
                    }
                    double fcx_n = ((double)x + 0.5 * (double)wf - 0.5 * (double)sw) * inv_hsw;
                    double fcy_n = ((double)y + 0.5 * (double)hf - 0.5 * (double)sh) * inv_hsh;
                    double frame_prior = exp(-0.55 * (fcx_n * fcx_n + fcy_n * fcy_n));

                    double score = 0.30 * contrast_term
                                 + 0.20 * sym_term
                                 + 0.15 * mouth_term
                                 + 0.23 * skin_term
                                 + 0.05 * size_bonus
                                 + 0.07 * frame_prior;
                    if (score >= 0.48 && count < max_candidates) {
                        out_scores[count] = score;
                        out_boxes[count * 4 + 0] = x;
                        out_boxes[count * 4 + 1] = y;
                        out_boxes[count * 4 + 2] = wf;
                        out_boxes[count * 4 + 3] = hf;
                        count++;
                    }
                }
            }
        }
        int next_w = round_half_even_f64((double)w_cur * 1.22);
        if (next_w < w_cur + 3) next_w = w_cur + 3;
        w_cur = next_w;
    }

    *out_count = count;
    return 0;
}

/* =========================================================================
 * 18. In-Place Rectangle Fill (Opaque & Alpha-Blended) & Magnified Loupe Blit
 * ========================================================================= */

M11_EXPORT int m11_fill_rect_rgba(
    uint8_t *dst_rgba, int w, int h,
    int x, int y, int rw, int rh,
    uint8_t cr, uint8_t cg, uint8_t cb, uint8_t ca
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0 || rw <= 0 || rh <= 0 || ca == 0) return 0;
    if (!dst_rgba) return -1;

    int x0 = clamp_i(x, 0, w);
    int y0 = clamp_i(y, 0, h);
    int64_t x1_64 = (int64_t)x + (int64_t)rw;
    int64_t y1_64 = (int64_t)y + (int64_t)rh;
    int x1 = (x1_64 > w) ? w : (x1_64 < 0 ? 0 : (int)x1_64);
    int y1 = (y1_64 > h) ? h : (y1_64 < 0 ? 0 : (int)y1_64);
    if (x0 >= x1 || y0 >= y1) return 0;

    if (ca == 255u) {
        uint8_t px[4] = {cr, cg, cb, 255u};
        uint32_t px32;
        memcpy(&px32, px, 4u);
#if defined(M11_USE_NEON)
        uint8x16_t v_px = vreinterpretq_u8_u32(vdupq_n_u32(px32));
#elif defined(M11_USE_AVX2)
        __m256i v_px = _mm256_set1_epi32((int)px32);
#endif
        for (int py = y0; py < y1; py++) {
            uint8_t *row = dst_rgba + (size_t)py * (size_t)w * 4u;
            int px_i = x0;
#if defined(M11_USE_NEON)
            for (; px_i + 4 <= x1; px_i += 4) {
                vst1q_u8(row + (size_t)px_i * 4u, v_px);
            }
#elif defined(M11_USE_AVX2)
            for (; px_i + 8 <= x1; px_i += 8) {
                _mm256_storeu_si256((__m256i *)(void *)(row + (size_t)px_i * 4u), v_px);
            }
#endif
            for (; px_i < x1; px_i++) {
                memcpy(row + (size_t)px_i * 4u, px, 4u);
            }
        }
        return 0;
    }

    uint32_t a = ca;
    uint32_t inv = 255u - a;
    uint32_t ra = (uint32_t)cr * a + 127u;
    uint32_t ga = (uint32_t)cg * a + 127u;
    uint32_t ba = (uint32_t)cb * a + 127u;

#if defined(M11_USE_NEON)
    const uint8x8_t v_inv8 = vdup_n_u8((uint8_t)inv);
    const uint16x8_t v_ra16 = vdupq_n_u16((uint16_t)((uint32_t)cr * a + 128u));
    const uint16x8_t v_ga16 = vdupq_n_u16((uint16_t)((uint32_t)cg * a + 128u));
    const uint16x8_t v_ba16 = vdupq_n_u16((uint16_t)((uint32_t)cb * a + 128u));
    const uint8x16_t v_a255 = vdupq_n_u8(255u);
#endif

    for (int py = y0; py < y1; py++) {
        uint8_t *row = dst_rgba + (size_t)py * (size_t)w * 4u;
        int px_i = x0;
#if defined(M11_USE_NEON)
        for (; px_i + 16 <= x1; px_i += 16) {
            uint8_t *p = row + (size_t)px_i * 4u;
            uint8x16x4_t d = vld4q_u8(p);
            uint16x8_t r_lo = vmlal_u8(v_ra16, vget_low_u8(d.val[0]), v_inv8);
            uint16x8_t r_hi = vmlal_u8(v_ra16, vget_high_u8(d.val[0]), v_inv8);
            uint16x8_t g_lo = vmlal_u8(v_ga16, vget_low_u8(d.val[1]), v_inv8);
            uint16x8_t g_hi = vmlal_u8(v_ga16, vget_high_u8(d.val[1]), v_inv8);
            uint16x8_t b_lo = vmlal_u8(v_ba16, vget_low_u8(d.val[2]), v_inv8);
            uint16x8_t b_hi = vmlal_u8(v_ba16, vget_high_u8(d.val[2]), v_inv8);

            d.val[0] = vcombine_u8(
                vshrn_n_u16(vsraq_n_u16(r_lo, r_lo, 8), 8),
                vshrn_n_u16(vsraq_n_u16(r_hi, r_hi, 8), 8)
            );
            d.val[1] = vcombine_u8(
                vshrn_n_u16(vsraq_n_u16(g_lo, g_lo, 8), 8),
                vshrn_n_u16(vsraq_n_u16(g_hi, g_hi, 8), 8)
            );
            d.val[2] = vcombine_u8(
                vshrn_n_u16(vsraq_n_u16(b_lo, b_lo, 8), 8),
                vshrn_n_u16(vsraq_n_u16(b_hi, b_hi, 8), 8)
            );
            d.val[3] = v_a255;
            vst4q_u8(p, d);
        }
#endif
        for (; px_i < x1; px_i++) {
            uint8_t *q = row + (size_t)px_i * 4u;
            q[0] = (uint8_t)((ra + (uint32_t)q[0] * inv) / 255u);
            q[1] = (uint8_t)((ga + (uint32_t)q[1] * inv) / 255u);
            q[2] = (uint8_t)((ba + (uint32_t)q[2] * inv) / 255u);
            q[3] = 255u;
        }
    }
    return 0;
}

M11_EXPORT int m11_draw_loupe_rgba(
    uint8_t *dst_rgba, const uint8_t *src_rgba,
    int w, int h,
    int cx, int cy,
    int dst_x, int dst_y, int box_w, int box_h,
    int zoom
) {
    if (w < 0 || h < 0) return -1;
    if (w == 0 || h == 0 || box_w <= 0 || box_h <= 0) return 0;
    if (!dst_rgba || !src_rgba) return -1;

    int z = zoom < 1 ? 1 : zoom;
    int src_span_x = box_w / z;
    int src_span_y = box_h / z;
    if (src_span_x < 1) src_span_x = 1;
    if (src_span_y < 1) src_span_y = 1;
    if (src_span_x > w) src_span_x = w;
    if (src_span_y > h) src_span_y = h;

    int64_t sx0_64 = (int64_t)cx - (int64_t)(src_span_x / 2);
    int64_t sy0_64 = (int64_t)cy - (int64_t)(src_span_y / 2);
    int src_x0 = (sx0_64 < 0) ? 0 : (sx0_64 > (int64_t)(w - src_span_x) ? (w - src_span_x) : (int)sx0_64);
    int src_y0 = (sy0_64 < 0) ? 0 : (sy0_64 > (int64_t)(h - src_span_y) ? (h - src_span_y) : (int)sy0_64);

    /* Guard against aliasing if caller passes dst_rgba == src_rgba */
    uint8_t *src_copy = NULL;
    const uint8_t *src_base = src_rgba;
    int src_stride_px = w;
    int base_x0 = src_x0;
    int base_y0 = src_y0;
    if (dst_rgba == src_rgba) {
        src_copy = (uint8_t *)malloc((size_t)src_span_x * (size_t)src_span_y * 4u);
        if (!src_copy) return -2;
        for (int sy = 0; sy < src_span_y; sy++) {
            memcpy(
                src_copy + (size_t)sy * (size_t)src_span_x * 4u,
                src_rgba + ((size_t)(src_y0 + sy) * (size_t)w + (size_t)src_x0) * 4u,
                (size_t)src_span_x * 4u
            );
        }
        src_base = src_copy;
        src_stride_px = src_span_x;
        base_x0 = 0;
        base_y0 = 0;
    }

    int64_t dx0_64 = (dst_x < 0) ? -(int64_t)dst_x : 0;
    int64_t dx1_64 = ((int64_t)dst_x + (int64_t)box_w > (int64_t)w)
                         ? ((int64_t)w - (int64_t)dst_x)
                         : (int64_t)box_w;
    int64_t dy0_64 = (dst_y < 0) ? -(int64_t)dst_y : 0;
    int64_t dy1_64 = ((int64_t)dst_y + (int64_t)box_h > (int64_t)h)
                         ? ((int64_t)h - (int64_t)dst_y)
                         : (int64_t)box_h;
    if (dx0_64 < 0) dx0_64 = 0;
    if (dy0_64 < 0) dy0_64 = 0;
    if (dx1_64 > (int64_t)box_w) dx1_64 = (int64_t)box_w;
    if (dy1_64 > (int64_t)box_h) dy1_64 = (int64_t)box_h;
    if (dx0_64 >= dx1_64 || dy0_64 >= dy1_64) {
        free(src_copy);
        return 0;
    }
    int dx0 = (int)dx0_64;
    int dx1 = (int)dx1_64;
    int dy0 = (int)dy0_64;
    int dy1 = (int)dy1_64;

    size_t *sx_map = (size_t *)malloc((size_t)(dx1 - dx0) * sizeof(size_t));
    if (!sx_map) {
        free(src_copy);
        return -2;
    }
    for (int dx = dx0; dx < dx1; dx++) {
        int sx_rel = (int)(((int64_t)dx * (int64_t)src_span_x) / (int64_t)box_w);
        if (sx_rel >= src_span_x) sx_rel = src_span_x - 1;
        sx_map[dx - dx0] = (size_t)(base_x0 + sx_rel) * 4u;
    }

    for (int dy = dy0; dy < dy1; dy++) {
        int sy_rel = (int)(((int64_t)dy * (int64_t)src_span_y) / (int64_t)box_h);
        if (sy_rel >= src_span_y) sy_rel = src_span_y - 1;
        const uint8_t *srow = src_base + (size_t)(base_y0 + sy_rel) * (size_t)src_stride_px * 4u;
        uint8_t *drow = dst_rgba + (size_t)(dst_y + dy) * (size_t)w * 4u;
        for (int dx = dx0; dx < dx1; dx++) {
            const uint8_t *s = srow + sx_map[dx - dx0];
            uint8_t *q = drow + (size_t)(dst_x + dx) * 4u;
            q[0] = s[0];
            q[1] = s[1];
            q[2] = s[2];
            q[3] = 255u;
        }
    }

    free(sx_map);
    free(src_copy);
    return 0;
}

/* =========================================================================
 * .FW container: LZ stream. Format from matnetik/m11-firmware-notes (MIT);
 * see container.py and THIRD_PARTY_NOTICES.md.
 * ========================================================================= */

/* Big-endian, 7 bits per byte. Returns 0 if it is cut short or needs over 32 bits. */
static int lz_varint(const uint8_t *in, size_t n, size_t *pos, uint32_t *value) {
    uint64_t v = 0;
    while (*pos < n) {
        uint8_t b = in[(*pos)++];
        v = (v << 7) | (b & 0x7Fu);
        if (v > UINT32_MAX) return 0;
        if (!(b & 0x80u)) {
            *value = (uint32_t)v;
            return 1;
        }
    }
    return 0;
}

/* Decompress in[0..n) into out, or only measure it if out is NULL. Returns the
 * decompressed size, or -1 if the stream is damaged or expands past limit. */
M11_EXPORT int64_t m11_lz_decompress(const uint8_t *in, size_t n, uint8_t *out, size_t limit) {
    if (!in || n == 0 || (uint64_t)limit > (uint64_t)INT64_MAX) return -1;
    const uint8_t escape = in[0];
    size_t pos = 1, size = 0;
    while (pos < n) {
        const uint8_t *next = (const uint8_t *)memchr(in + pos, escape, n - pos);
        const size_t run = next ? (size_t)(next - (in + pos)) : n - pos;
        if (run > limit - size) return -1;
        if (out) memcpy(out + size, in + pos, run);
        size += run;
        pos += run;
        if (!next) break;
        pos++;

        uint32_t length, distance;
        if (!lz_varint(in, n, &pos, &length)) return -1;
        if (length == 0) {
            if (size == limit) return -1;
            if (out) out[size] = escape;
            size++;
            continue;
        }
        if (!lz_varint(in, n, &pos, &distance)) return -1;
        if (distance == 0 || distance > size || length > limit - size) return -1;
        if (out) {
            uint8_t *dst = out + size;
            const uint8_t *src = dst - distance;
            if (distance >= length) {
                memcpy(dst, src, length);
            } else {  /* overlapping copy repeats the window */
                for (uint32_t k = 0; k < length; k++) dst[k] = src[k];
            }
        }
        size += length;
    }
    return (int64_t)size;
}

/* One Unicorn code hook per core: counts instructions and calls back only at
 * hooked addresses. Replaces Unicorn's own counter plus one list entry per
 * hooked address, all of which it walks for every instruction. */
typedef struct {
    uint64_t executed, budget;
    int (*stop)(void *uc);
    void (*hit)(uint64_t address, uint32_t size);
    uint8_t filter[8192];              /* bit per (address >> 1) & 0xffff */
} m11_code_gate;

M11_EXPORT void m11_code_hook(void *uc, uint64_t address, uint32_t size, void *user) {
    m11_code_gate *gate = (m11_code_gate *)user;
    uint32_t bit = (uint32_t)(address >> 1) & 0xFFFFu;
    if (++gate->executed > gate->budget) {
        gate->stop(uc);
        return;
    }
    if ((gate->filter[bit >> 3] >> (bit & 7u)) & 1u) {
        gate->hit(address, size);
    }
}
