#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ereader {
namespace kitten {

/*
 * Base MXU 1.0 SIMD helpers for JZ4760B (RS-97 Plus).
 * Uses ONLY opcodes empirically verified errs=0 on RS-97 Plus silicon
 * (S32I2M, S32M2I, Q8MUL — no MXU-enhance ops!).
 *
 * Exact signed INT8 x INT8 dot-product via offset-binary algebraic identity:
 *   Let wu = (uint8_t)(w ^ 0x80) = w + 128
 *       au = (uint8_t)(a ^ 0x80) = a + 128
 *   Then:
 *       sum(w_i * a_i) = sum(wu_i * au_i) - 128*sum(wu_i) - 128*sum(au_i) + 16384*K
 *   where Q8MUL computes 4 unsigned 8x8 -> 16-bit products in 1 SIMD cycle!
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

/* Quantize float[n] dynamically to symmetric INT8 + offset-binary uint8 sum */
inline float quantize_act_q8(const float *x, int n, int8_t *out_q, int32_t *out_sum_u8) {
    if (n <= 0) {
        if (out_sum_u8) *out_sum_u8 = 0;
        return 0.0f;
    }
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = std::fabs(x[i]);
        if (a > mx) mx = a;
    }
    if (mx < 1e-10f) {
        std::memset(out_q, 0, (size_t)n);
        if (out_sum_u8) *out_sum_u8 = 128 * n;
        return 0.0f;
    }
    float inv = 127.0f / mx;
    int32_t su = 0;
    for (int i = 0; i < n; i++) {
        int v = (int)std::lrintf(x[i] * inv);
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        out_q[i] = (int8_t)v;
        su += (v + 128);
    }
    if (out_sum_u8) *out_sum_u8 = su;
    return mx / 127.0f;
}

/*
 * Fast bit-exact signed INT8 x INT8 dot product.
 * On RETROFW MIPS32, accelerates 4-element chunks with silicon-verified
 * Base MXU 1.0 Q8MUL (0x7014c938) via offset-binary XOR 0x80808080!
 */
inline int32_t dot_q8_q8(const int8_t *w, const int8_t *a, int n,
                         int32_t sum_wu, int32_t sum_au) {
#ifdef RETROFW
    /* Use Base MXU 1.0 Q8MUL when both pointers are 4-byte aligned & n >= 16 */
    if (n >= 16 && (((uintptr_t)w | (uintptr_t)a) & 3U) == 0) {
        const uint32_t *wp = (const uint32_t *)w;
        const uint32_t *ap = (const uint32_t *)a;
        int n4 = n >> 2;
        uint32_t acc = 0;
        const uint32_t xmask = 0x80808080U;
        for (int i = 0; i < n4; i++) {
            register uint32_t r8  __asm__("$8")  = wp[i] ^ xmask;
            register uint32_t r9  __asm__("$9")  = ap[i] ^ xmask;
            register uint32_t r10 __asm__("$10");
            __asm__ __volatile__(
                ".word 0x700800af\n\t" /* S32I2M xr2, $8  */
                ".word 0x700900ef\n\t" /* S32I2M xr3, $9  */
                ".word 0x7014c938\n\t" /* Q8MUL  xr4, xr2, xr3, xr5 */
                ".word 0x7009012e\n\t" /* S32M2I xr4, $9  */
                ".word 0x700a016e\n\t" /* S32M2I xr5, $10 */
                : "+r"(r9), "=r"(r10)
                : "r"(r8)
            );
            acc += (r9 & 0xFFFFU) + (r9 >> 16) + (r10 & 0xFFFFU) + (r10 >> 16);
        }
        for (int i = n4 << 2; i < n; i++) {
            uint32_t wu = (uint8_t)((uint8_t)w[i] ^ 0x80U);
            uint32_t au = (uint8_t)((uint8_t)a[i] ^ 0x80U);
            acc += wu * au;
        }
        return (int32_t)acc - 128 * (sum_wu + sum_au) + 16384 * n;
    }
#else
    (void)sum_wu;
    (void)sum_au;
#endif
    int32_t sum = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        sum += (int32_t)w[i]     * (int32_t)a[i]
             + (int32_t)w[i + 1] * (int32_t)a[i + 1]
             + (int32_t)w[i + 2] * (int32_t)a[i + 2]
             + (int32_t)w[i + 3] * (int32_t)a[i + 3];
    }
    for (; i < n; i++) {
        sum += (int32_t)w[i] * (int32_t)a[i];
    }
    return sum;
}

} /* namespace kitten */
} /* namespace ereader */
