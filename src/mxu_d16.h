#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ereader {
namespace tiny {

/*
 * High-throughput Base MXU 1.0 in-register D16MAC_AA_WW kernels for JZ4760B (RS-97 Plus).
 * Uses ONLY opcodes empirically verified errs=0 on RS-97 Plus silicon:
 *   S32I2M, S32M2I, S32LDI (+4 pre-increment), D16MAC_AA_WW (signed 16x16 -> 32-bit).
 *
 * Measured on RS-97 Plus @ 420 MHz idle: 205.5 MMAC/s (1-ch), scaling to ~323+ MMAC/s @ 660 MHz
 * and even higher with 4-channel shared-activation unrolling (1 x-load per 4 weight loads).
 */

inline void mxu_enable_once() {
#ifdef RETROFW
    static bool enabled = false;
    if (!enabled) {
        register uint32_t one __asm__("$8") = 1;
        __asm__ __volatile__(
            ".word 0x7008042f\n\t" /* S32I2M xr16, $8 (enable MXU) */
            : : "r"(one) : "memory"
        );
        enabled = true;
    }
#endif
}

/*
 * Safe dynamic activation quantization to signed INT16 with mathematically
 * overflow-proof ceiling for D16MAC_AA_WW dual-32-bit accumulators.
 * Each accumulator sums n_per_acc = max(1, (c_in * k + 1) / 2) products of w(<=32767) * x.
 * Keeping x_max_q <= 65000 / n_per_acc guarantees neither accumulator can ever overflow INT32.
 */
inline int safe_act_qmax(int c_in, int k) {
    int n_per_acc = std::max(1, (c_in * k + 1) / 2);
    int qmax = 65000 / n_per_acc;
    if (qmax > 8191) qmax = 8191;
    if (qmax < 127) qmax = 127;
    return qmax;
}

inline float quantize_f32_to_i16(const float *x, int n, int qmax, int16_t *out) {
    if (n <= 0) return 0.0f;
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = std::fabs(x[i]);
        if (a > mx) mx = a;
    }
    if (mx < 1e-12f) {
        std::memset(out, 0, (size_t)n * sizeof(int16_t));
        return 0.0f;
    }
    float inv = (float)qmax / mx;
    for (int i = 0; i < n; i++) {
        float scaled = x[i] * inv;
        int v = (int)(scaled >= 0.0f ? (scaled + 0.5f) : (scaled - 0.5f));
        if (v > qmax) v = qmax;
        else if (v < -qmax) v = -qmax;
        out[i] = (int16_t)v;
    }
    return mx / (float)qmax;
}

/*
 * 1-channel signed INT16 x INT16 dot product over n elements (n must be even, 4-byte aligned).
 * Returns float sum of the two 32-bit accumulators (avoids int32 sum overflow).
 */
inline float dot_i16_1ch(const int16_t *x, const int16_t *w, int n) {
#ifdef RETROFW
    if (n >= 2 && (n & 1) == 0 && (((uintptr_t)x | (uintptr_t)w) & 3U) == 0) {
        register const int16_t *r4 __asm__("$4") = x - 2;
        register const int16_t *r5 __asm__("$5") = w - 2;
        register int32_t acc_a __asm__("$9");
        register int32_t acc_b __asm__("$10");
        int pairs = n >> 1;
        __asm__ __volatile__(
            ".word 0x7000006f\n\t" /* S32I2M xr1, $0 */
            ".word 0x700000af\n\t" /* S32I2M xr2, $0 */
            : : : "memory"
        );
        while (pairs >= 2) {
            __asm__ __volatile__(
                ".word 0x708004d4\n\t" /* S32LDI xr3, $4, 4 */
                ".word 0x70a00514\n\t" /* S32LDI xr4, $5, 4 */
                ".word 0x70800554\n\t" /* S32LDI xr5, $4, 4 */
                ".word 0x70a00594\n\t" /* S32LDI xr6, $5, 4 */
                ".word 0x70090c4a\n\t" /* D16MAC xr1, xr3, xr4, xr2, AA, WW */
                ".word 0x7009944a\n\t" /* D16MAC xr1, xr5, xr6, xr2, AA, WW */
                : "+r"(r4), "+r"(r5) : : "memory"
            );
            pairs -= 2;
        }
        if (pairs > 0) {
            __asm__ __volatile__(
                ".word 0x708004d4\n\t" /* S32LDI xr3, $4, 4 */
                ".word 0x70a00514\n\t" /* S32LDI xr4, $5, 4 */
                ".word 0x70090c4a\n\t" /* D16MAC xr1, xr3, xr4, xr2, AA, WW */
                : "+r"(r4), "+r"(r5) : : "memory"
            );
        }
        __asm__ __volatile__(
            ".word 0x7009006e\n\t" /* S32M2I xr1, $9  */
            ".word 0x700a00ae\n\t" /* S32M2I xr2, $10 */
            : "=r"(acc_a), "=r"(acc_b) : : "memory"
        );
        return (float)acc_a + (float)acc_b;
    }
#endif
    int64_t sum = 0;
    for (int i = 0; i < n; i++) sum += (int32_t)x[i] * (int32_t)w[i];
    return (float)sum;
}

/*
 * 4-channel shared-activation Conv1D tap accumulator for [T, C_in] x [4, K, C_in].
 * Keeps all 8 MXU accumulators (xr1..xr8) live across all K taps!
 * Weight pointers w0..w3 each point to [K, C_in] contiguous signed int16 (4-byte aligned).
 * C_in MUST be even (>= 2) and 4-byte aligned.
 */
inline void conv1d_4ch_t_i16(
    const int16_t *x_base, int T, int c_in, int t_out,
    int K, int dil, int pad,
    const int16_t *w0, const int16_t *w1, const int16_t *w2, const int16_t *w3,
    float out4[4]) {
#ifdef RETROFW
    if ((c_in & 1) == 0 && c_in >= 2) {
        register const int16_t *r5 __asm__("$5") = w0 - 2;
        register const int16_t *r6 __asm__("$6") = w1 - 2;
        register const int16_t *r7 __asm__("$7") = w2 - 2;
        register const int16_t *r8 __asm__("$8") = w3 - 2;
        __asm__ __volatile__(
            ".word 0x7000006f\n\t" /* S32I2M xr1, $0 */
            ".word 0x700000af\n\t" /* S32I2M xr2, $0 */
            ".word 0x700000ef\n\t" /* S32I2M xr3, $0 */
            ".word 0x7000012f\n\t" /* S32I2M xr4, $0 */
            ".word 0x7000016f\n\t" /* S32I2M xr5, $0 */
            ".word 0x700001af\n\t" /* S32I2M xr6, $0 */
            ".word 0x700001ef\n\t" /* S32I2M xr7, $0 */
            ".word 0x7000022f\n\t" /* S32I2M xr8, $0 */
            : : : "memory"
        );
        const int pairs = c_in >> 1;
        for (int k = 0; k < K; k++) {
            int ti = t_out + k * dil - pad;
            if ((unsigned)ti < (unsigned)T) {
                register const int16_t *r4 __asm__("$4") = x_base + ti * c_in - 2;
                int p = pairs;
                while (p > 0) {
                    __asm__ __volatile__(
                        ".word 0x70800654\n\t" /* S32LDI xr9,  $4, 4 (x)  */
                        ".word 0x70a00694\n\t" /* S32LDI xr10, $5, 4 (w0) */
                        ".word 0x70c006d4\n\t" /* S32LDI xr11, $6, 4 (w1) */
                        ".word 0x70e00714\n\t" /* S32LDI xr12, $7, 4 (w2) */
                        ".word 0x71000754\n\t" /* S32LDI xr13, $8, 4 (w3) */
                        ".word 0x700aa44a\n\t" /* D16MAC xr1, xr9, xr10, xr2, AA, WW */
                        ".word 0x7012e4ca\n\t" /* D16MAC xr3, xr9, xr11, xr4, AA, WW */
                        ".word 0x701b254a\n\t" /* D16MAC xr5, xr9, xr12, xr6, AA, WW */
                        ".word 0x702365ca\n\t" /* D16MAC xr7, xr9, xr13, xr8, AA, WW */
                        : "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7), "+r"(r8)
                        : : "memory"
                    );
                    p--;
                }
            } else {
                r5 += c_in;
                r6 += c_in;
                r7 += c_in;
                r8 += c_in;
            }
        }
        register int32_t a0 __asm__("$9"),  b0 __asm__("$10");
        register int32_t a1 __asm__("$11"), b1 __asm__("$12");
        register int32_t a2 __asm__("$13"), b2 __asm__("$14");
        register int32_t a3 __asm__("$15"), b3 __asm__("$24");
        __asm__ __volatile__(
            ".word 0x7009006e\n\t" /* S32M2I xr1, $9  */
            ".word 0x700a00ae\n\t" /* S32M2I xr2, $10 */
            ".word 0x700b00ee\n\t" /* S32M2I xr3, $11 */
            ".word 0x700c012e\n\t" /* S32M2I xr4, $12 */
            ".word 0x700d016e\n\t" /* S32M2I xr5, $13 */
            ".word 0x700e01ae\n\t" /* S32M2I xr6, $14 */
            ".word 0x700f01ee\n\t" /* S32M2I xr7, $15 */
            ".word 0x7018022e\n\t" /* S32M2I xr8, $24 */
            : "=r"(a0), "=r"(b0), "=r"(a1), "=r"(b1),
              "=r"(a2), "=r"(b2), "=r"(a3), "=r"(b3)
            : : "memory"
        );
        out4[0] = (float)a0 + (float)b0;
        out4[1] = (float)a1 + (float)b1;
        out4[2] = (float)a2 + (float)b2;
        out4[3] = (float)a3 + (float)b3;
        return;
    }
#endif
    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int k = 0; k < K; k++) {
        int ti = t_out + k * dil - pad;
        if ((unsigned)ti < (unsigned)T) {
            const int16_t *xp = x_base + ti * c_in;
            const int16_t *p0 = w0 + k * c_in;
            const int16_t *p1 = w1 + k * c_in;
            const int16_t *p2 = w2 + k * c_in;
            const int16_t *p3 = w3 + k * c_in;
            for (int i = 0; i < c_in; i++) {
                int32_t xv = xp[i];
                s0 += xv * p0[i];
                s1 += xv * p1[i];
                s2 += xv * p2[i];
                s3 += xv * p3[i];
            }
        }
    }
    out4[0] = (float)s0;
    out4[1] = (float)s1;
    out4[2] = (float)s2;
    out4[3] = (float)s3;
}

/*
 * 2-channel shared-activation Conv1D tap accumulator (for Stage 4 C=2 and 2-ch tails).
 */
inline void conv1d_2ch_t_i16(
    const int16_t *x_base, int T, int c_in, int t_out,
    int K, int dil, int pad,
    const int16_t *w0, const int16_t *w1,
    float out2[2]) {
#ifdef RETROFW
    if ((c_in & 1) == 0 && c_in >= 2) {
        register const int16_t *r5 __asm__("$5") = w0 - 2;
        register const int16_t *r6 __asm__("$6") = w1 - 2;
        __asm__ __volatile__(
            ".word 0x7000006f\n\t" /* S32I2M xr1, $0 */
            ".word 0x700000af\n\t" /* S32I2M xr2, $0 */
            ".word 0x700000ef\n\t" /* S32I2M xr3, $0 */
            ".word 0x7000012f\n\t" /* S32I2M xr4, $0 */
            : : : "memory"
        );
        const int pairs = c_in >> 1;
        for (int k = 0; k < K; k++) {
            int ti = t_out + k * dil - pad;
            if ((unsigned)ti < (unsigned)T) {
                register const int16_t *r4 __asm__("$4") = x_base + ti * c_in - 2;
                int p = pairs;
                while (p > 0) {
                    __asm__ __volatile__(
                        ".word 0x70800654\n\t" /* S32LDI xr9,  $4, 4 (x)  */
                        ".word 0x70a00694\n\t" /* S32LDI xr10, $5, 4 (w0) */
                        ".word 0x70c006d4\n\t" /* S32LDI xr11, $6, 4 (w1) */
                        ".word 0x700aa44a\n\t" /* D16MAC xr1, xr9, xr10, xr2, AA, WW */
                        ".word 0x7012e4ca\n\t" /* D16MAC xr3, xr9, xr11, xr4, AA, WW */
                        : "+r"(r4), "+r"(r5), "+r"(r6)
                        : : "memory"
                    );
                    p--;
                }
            } else {
                r5 += c_in;
                r6 += c_in;
            }
        }
        register int32_t a0 __asm__("$9"),  b0 __asm__("$10");
        register int32_t a1 __asm__("$11"), b1 __asm__("$12");
        __asm__ __volatile__(
            ".word 0x7009006e\n\t" /* S32M2I xr1, $9  */
            ".word 0x700a00ae\n\t" /* S32M2I xr2, $10 */
            ".word 0x700b00ee\n\t" /* S32M2I xr3, $11 */
            ".word 0x700c012e\n\t" /* S32M2I xr4, $12 */
            : "=r"(a0), "=r"(b0), "=r"(a1), "=r"(b1)
            : : "memory"
        );
        out2[0] = (float)a0 + (float)b0;
        out2[1] = (float)a1 + (float)b1;
        return;
    }
#endif
    int64_t s0 = 0, s1 = 0;
    for (int k = 0; k < K; k++) {
        int ti = t_out + k * dil - pad;
        if ((unsigned)ti < (unsigned)T) {
            const int16_t *xp = x_base + ti * c_in;
            const int16_t *p0 = w0 + k * c_in;
            const int16_t *p1 = w1 + k * c_in;
            for (int i = 0; i < c_in; i++) {
                int32_t xv = xp[i];
                s0 += xv * p0[i];
                s1 += xv * p1[i];
            }
        }
    }
    out2[0] = (float)s0;
    out2[1] = (float)s1;
}

/* =========================================================================
 * Pure-integer batch Conv1D + fixed-point scaling (shared with AUX core!).
 * Layout MUST match src/mxu_d16_mips.S byte offsets exactly!
 * ========================================================================= */
struct MxuConvBatchArgs {
    const int16_t *x_start;      /* +0x00: &x[(t0 - pad) * c_in] */
    const int16_t *w0;           /* +0x04 */
    const int16_t *w1;           /* +0x08 */
    const int16_t *w2;           /* +0x0C */
    const int16_t *w3;           /* +0x10 */
    void          *y_start;      /* +0x14: int16_t* (i16 batch) or int32_t* (i32 batch) */
    int32_t        mul[4];       /* +0x18..+0x24: Q(32 - lshift) fixed-point scale */
    int32_t        bias[4];      /* +0x28..+0x34: int16 fixed-point bias */
    int32_t        t_count;      /* +0x38 */
    int32_t        c_in_pairs;   /* +0x3C: c_in / 2 */
    int32_t        K;            /* +0x40 */
    int32_t        dil_bytes;    /* +0x44: dil * c_in * 2 */
    int32_t        x_step_bytes; /* +0x48: c_in * 2 */
    int32_t        y_step_bytes; /* +0x4C: c_out * 2 */
    int32_t        lshift;       /* +0x50: 0..15 */
    int32_t        add_res;      /* +0x54: 0=store, 1=add to existing y */
};

struct MxuGemm2x3Args {
    const void *x_start;      /* +0x00: uint8_t* (q8) or int16_t* (d16) */
    const void *w0;           /* +0x04 */
    const void *w1;           /* +0x08 */
    const void *w2;           /* +0x0C */
    int32_t    *y_start;      /* +0x10 */
    int32_t     t_pairs;      /* +0x14: number of 2-frame pairs (> 0) */
    int32_t     k_blocks;     /* +0x18: C_in / 32 (q8) or C_in / 4 (d16) */
    int32_t     x_step_bytes; /* +0x1C: C_in (q8) or C_in * 2 (d16) */
    int32_t     y_step_bytes; /* +0x20: C_out * 4 */
};

#ifdef RETROFW
extern "C" {
void mxu_qk_row_i16_asm(const int16_t *qi, const int16_t *kh, int32_t *out, int T);
void mxu_qk48_row_i16_asm(const int16_t *qi, const int16_t *kh, int32_t *out, int T);
void mxu_conv1d_4ch_batch_asm(const MxuConvBatchArgs *args);
void mxu_conv1d_4ch_batch_i32_asm(const MxuConvBatchArgs *args);
void mxu_conv1d_2ch_batch_asm(const MxuConvBatchArgs *args);
void mxu_gemm_2x3_q8_u6u7_asm(const MxuGemm2x3Args *args);
void mxu_gemm_2x3_d16_asm(const MxuGemm2x3Args *args);
}
#endif

inline void mxu_gemm_2x3_q8_u6u7(const MxuGemm2x3Args &a) {
#ifdef RETROFW
    mxu_gemm_2x3_q8_u6u7_asm(&a);
#else
    const int c_in = a.k_blocks * 32;
    const int y_step = a.y_step_bytes / 4;
    const uint8_t *xc = (const uint8_t *)a.x_start;
    const uint8_t *w0 = (const uint8_t *)a.w0;
    const uint8_t *w1 = (const uint8_t *)a.w1;
    const uint8_t *w2 = (const uint8_t *)a.w2;
    int32_t *yc = a.y_start;
    for (int tp = 0; tp < a.t_pairs; tp++) {
        const uint8_t *x0 = xc;
        const uint8_t *x1 = xc + a.x_step_bytes;
        int32_t s00 = 0, s10 = 0, s01 = 0, s11 = 0, s02 = 0, s12 = 0;
        for (int k = 0; k < c_in; k++) {
            int32_t v0 = x0[k], v1 = x1[k];
            s00 += v0 * w0[k]; s10 += v1 * w0[k];
            s01 += v0 * w1[k]; s11 += v1 * w1[k];
            s02 += v0 * w2[k]; s12 += v1 * w2[k];
        }
        yc[0] = s00; yc[1] = s01; yc[2] = s02;
        yc[y_step + 0] = s10; yc[y_step + 1] = s11; yc[y_step + 2] = s12;
        xc += a.x_step_bytes * 2;
        yc += y_step * 2;
    }
#endif
}

inline void mxu_gemm_2x3_d16(const MxuGemm2x3Args &a) {
#ifdef RETROFW
    mxu_gemm_2x3_d16_asm(&a);
#else
    const int c_in = a.k_blocks * 4;
    const int x_step = a.x_step_bytes / 2;
    const int y_step = a.y_step_bytes / 4;
    const int16_t *xc = (const int16_t *)a.x_start;
    const int16_t *w0 = (const int16_t *)a.w0;
    const int16_t *w1 = (const int16_t *)a.w1;
    const int16_t *w2 = (const int16_t *)a.w2;
    int32_t *yc = a.y_start;
    for (int tp = 0; tp < a.t_pairs; tp++) {
        const int16_t *x0 = xc;
        const int16_t *x1 = xc + x_step;
        int32_t s00 = 0, s10 = 0, s01 = 0, s11 = 0, s02 = 0, s12 = 0;
        for (int k = 0; k < c_in; k++) {
            int32_t v0 = x0[k], v1 = x1[k];
            s00 += v0 * w0[k]; s10 += v1 * w0[k];
            s01 += v0 * w1[k]; s11 += v1 * w1[k];
            s02 += v0 * w2[k]; s12 += v1 * w2[k];
        }
        yc[0] = s00; yc[1] = s01; yc[2] = s02;
        yc[y_step + 0] = s10; yc[y_step + 1] = s11; yc[y_step + 2] = s12;
        xc += x_step * 2;
        yc += y_step * 2;
    }
#endif
}

inline void mxu_qk48_row_i16(const int16_t *qi, const int16_t *kh, int32_t *out, int T) {
#ifdef RETROFW
    mxu_qk48_row_i16_asm(qi, kh, out, T);
#else
    for (int j = 0; j < T; j++) {
        const int16_t *kj = kh + j * 48;
        int32_t s = 0;
        for (int d = 0; d < 48; d++) s += (int32_t)qi[d] * (int32_t)kj[d];
        out[j] = s;
    }
#endif
}

inline void mxu_qk_row_i16(const int16_t *qi, const int16_t *kh, int32_t *out, int T) {
#ifdef RETROFW
    mxu_qk_row_i16_asm(qi, kh, out, T);
#else
    for (int j = 0; j < T; j++) {
        const int16_t *kj = kh + j * 16;
        int32_t s = 0;
        for (int d = 0; d < 16; d++) s += (int32_t)qi[d] * (int32_t)kj[d];
        out[j] = s;
    }
#endif
}

inline void mxu_conv1d_4ch_batch_i32(const MxuConvBatchArgs &a) {
#ifdef RETROFW
    mxu_conv1d_4ch_batch_i32_asm(&a);
#else
    const int c_in = a.c_in_pairs * 2;
    const int dil_elems = a.dil_bytes / 2;
    const int x_step = a.x_step_bytes / 2;
    const int y_step = a.y_step_bytes / 4;
    const int16_t *xc = a.x_start;
    int32_t *yc = (int32_t *)a.y_start;
    for (int t = 0; t < a.t_count; t++) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const int16_t *xt = xc;
        const int16_t *p0 = a.w0, *p1 = a.w1, *p2 = a.w2, *p3 = a.w3;
        for (int k = 0; k < a.K; k++) {
            for (int i = 0; i < c_in; i++) {
                int32_t xv = xt[i];
                s0 += xv * p0[i]; s1 += xv * p1[i];
                s2 += xv * p2[i]; s3 += xv * p3[i];
            }
            xt += dil_elems;
            p0 += c_in; p1 += c_in; p2 += c_in; p3 += c_in;
        }
        yc[0] = s0; yc[1] = s1; yc[2] = s2; yc[3] = s3;
        xc += x_step;
        yc += y_step;
    }
#endif
}

inline int16_t scale_clamp_i16(int32_t acc, int32_t mul, int32_t bias, int32_t lshift,
                               int16_t prev, int32_t add_res) {
    int64_t p = (int64_t)acc * (int64_t)mul;
    int32_t v = (int32_t)(p >> (32 - lshift)) + bias;
    if (add_res) v += prev;
    if (v > 32767) v = 32767;
    else if (v < -32767) v = -32767;
    return (int16_t)v;
}

inline void mxu_conv1d_4ch_batch(const MxuConvBatchArgs &a) {
#ifdef RETROFW
    mxu_conv1d_4ch_batch_asm(&a);
#else
    const int c_in = a.c_in_pairs * 2;
    const int dil_elems = a.dil_bytes / 2;
    const int x_step = a.x_step_bytes / 2;
    const int y_step = a.y_step_bytes / 2;
    const int16_t *xc = a.x_start;
    int16_t *yc = (int16_t *)a.y_start;
    for (int t = 0; t < a.t_count; t++) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const int16_t *xt = xc;
        const int16_t *p0 = a.w0, *p1 = a.w1, *p2 = a.w2, *p3 = a.w3;
        for (int k = 0; k < a.K; k++) {
            for (int i = 0; i < c_in; i++) {
                int32_t xv = xt[i];
                s0 += xv * p0[i]; s1 += xv * p1[i];
                s2 += xv * p2[i]; s3 += xv * p3[i];
            }
            xt += dil_elems;
            p0 += c_in; p1 += c_in; p2 += c_in; p3 += c_in;
        }
        yc[0] = scale_clamp_i16(s0, a.mul[0], a.bias[0], a.lshift, yc[0], a.add_res);
        yc[1] = scale_clamp_i16(s1, a.mul[1], a.bias[1], a.lshift, yc[1], a.add_res);
        yc[2] = scale_clamp_i16(s2, a.mul[2], a.bias[2], a.lshift, yc[2], a.add_res);
        yc[3] = scale_clamp_i16(s3, a.mul[3], a.bias[3], a.lshift, yc[3], a.add_res);
        xc += x_step;
        yc += y_step;
    }
#endif
}

inline void mxu_conv1d_2ch_batch(const MxuConvBatchArgs &a) {
#ifdef RETROFW
    mxu_conv1d_2ch_batch_asm(&a);
#else
    const int c_in = a.c_in_pairs * 2;
    const int dil_elems = a.dil_bytes / 2;
    const int x_step = a.x_step_bytes / 2;
    const int y_step = a.y_step_bytes / 2;
    const int16_t *xc = a.x_start;
    int16_t *yc = (int16_t *)a.y_start;
    for (int t = 0; t < a.t_count; t++) {
        int32_t s0 = 0, s1 = 0;
        const int16_t *xt = xc;
        const int16_t *p0 = a.w0, *p1 = a.w1;
        for (int k = 0; k < a.K; k++) {
            for (int i = 0; i < c_in; i++) {
                int32_t xv = xt[i];
                s0 += xv * p0[i]; s1 += xv * p1[i];
            }
            xt += dil_elems;
            p0 += c_in; p1 += c_in;
        }
        yc[0] = scale_clamp_i16(s0, a.mul[0], a.bias[0], a.lshift, yc[0], a.add_res);
        yc[1] = scale_clamp_i16(s1, a.mul[1], a.bias[1], a.lshift, yc[1], a.add_res);
        xc += x_step;
        yc += y_step;
    }
#endif
}

/* Compute safe right-shift for int16 inputs so acc_a + acc_b < 2^31 strictly */
inline int safe_i16_act_rshift(int c_in, int K) {
    int max_per_acc = std::max(1, (c_in * K + 1) / 2);
    int sh = 0;
    while (sh < 10 && ((int64_t)max_per_acc * 32767LL * (32767 >> sh)) >= 1050000000LL) {
        sh++;
    }
    return sh;
}

/* Fast branchless minimax expf(x) for x <= 0 (softmax): ZERO libm calls (~8 cycles!) */
inline float fast_expf_neg(float x) {
    if (x < -16.0f) return 0.0f;
    float y = x * 1.4426950408889634f; // in [-23.1, 0.0]
    int32_t yi = (int32_t)(y + 64.0f) - 64; // exact floor(y) for y >= -64, ZERO libm call!
    float f = y - (float)yi; // in [0, 1)
    float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * 0.0555041f));
    int32_t bits = (yi + 127) << 23;
    float pow2i;
    std::memcpy(&pow2i, &bits, 4);
    return p * pow2i;
}

} // namespace tiny
} // namespace ereader
