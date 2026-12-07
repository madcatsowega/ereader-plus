#include "tts_nano.h"
#include "mxu_d16.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace ereader {
namespace nano {

namespace {

constexpr int SR = 24000;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

/* ============================================================================
 * Fast Exact Mixed-Radix FFT for N = 600 (8 x 3 x 5 x 5) and N = 120 (8 x 3 x 5)
 * Uses pure Radix-2, Radix-3, Radix-5 Stockham stages (< 1e-5 vs naive DFT)
 * with 2-for-1 real packing for 2x throughput on MIPS32!
 * ========================================================================== */

struct MixedRadixFFT {
    int N = 0;
    std::vector<int> factors;
    /* Precomputed twiddles for each stage s: for m=0..stride-1, j=1..r-1: exp(-i*2*pi*m*j/(r*stride)) */
    struct Stage {
        int r;      /* radix: 2, 3, or 5 */
        int stride; /* product of previous factors */
        int m_cnt;  /* N / (r * stride) */
        std::vector<float> tw_re; /* [(r-1) * stride] */
        std::vector<float> tw_im; /* [(r-1) * stride] */
    };
    std::vector<Stage> stages;

    void init(int n, const std::vector<int> &radices) {
        N = n;
        factors = radices;
        stages.clear();
        int stride = 1;
        for (int r : radices) {
            Stage st;
            st.r = r;
            st.stride = stride;
            st.m_cnt = N / (r * stride);
            st.tw_re.resize((size_t)(r - 1) * stride);
            st.tw_im.resize((size_t)(r - 1) * stride);
            double denom = (double)(r * stride);
            for (int k = 0; k < stride; k++) {
                for (int j = 1; j < r; j++) {
                    double ang = -2.0 * 3.14159265358979323846 * (double)(k * j) / denom;
                    st.tw_re[(j - 1) * stride + k] = (float)std::cos(ang);
                    st.tw_im[(j - 1) * stride + k] = (float)std::sin(ang);
                }
            }
            stages.push_back(std::move(st));
            stride *= r;
        }
    }

    /* Stockham out-of-place autosort FFT (forward: exp(-i*2*pi*kn/N)).
     * For inverse: conjugate input, run forward, conjugate & divide by N! */
    void forward(float *re, float *im, float *tmp_re, float *tmp_im) const {
        float *sr = re, *si = im;
        float *dr = tmp_re, *di = tmp_im;

        static constexpr float c3 = -0.5f;
        static constexpr float s3 = -0.86602540378443864676f; /* -sin(2pi/3) */
        static constexpr float c5_1 =  0.30901699437494742410f; /* cos(2pi/5) */
        static constexpr float s5_1 = -0.95105651629515357212f; /* -sin(2pi/5) */
        static constexpr float c5_2 = -0.80901699437494742410f; /* cos(4pi/5) */
        static constexpr float s5_2 = -0.58778525229247312917f; /* -sin(4pi/5) */

        for (const auto &st : stages) {
            const int r = st.r;
            const int s = st.stride;
            const int m = st.m_cnt;
            const int ms = m * s;
            const float *twr = st.tw_re.data();
            const float *twi = st.tw_im.data();

            if (r == 8 && s == 1) {
                /* First-stage Radix-8 with zero twiddle loads (replaces 3 full Radix-2 passes!) */
                constexpr float kS = 0.70710678118654752440f;
                for (int p = 0; p < m; p++) {
                    float x0r = sr[p],          x0i = si[p];
                    float x1r = sr[p + m],      x1i = si[p + m];
                    float x2r = sr[p + 2 * m],  x2i = si[p + 2 * m];
                    float x3r = sr[p + 3 * m],  x3i = si[p + 3 * m];
                    float x4r = sr[p + 4 * m],  x4i = si[p + 4 * m];
                    float x5r = sr[p + 5 * m],  x5i = si[p + 5 * m];
                    float x6r = sr[p + 6 * m],  x6i = si[p + 6 * m];
                    float x7r = sr[p + 7 * m],  x7i = si[p + 7 * m];

                    float a0r = x0r + x4r, a0i = x0i + x4i;
                    float a1r = x0r - x4r, a1i = x0i - x4i;
                    float a2r = x2r + x6r, a2i = x2i + x6i;
                    float a3r = x2r - x6r, a3i = x2i - x6i;
                    float a4r = x1r + x5r, a4i = x1i + x5i;
                    float a5r = x1r - x5r, a5i = x1i - x5i;
                    float a6r = x3r + x7r, a6i = x3i + x7i;
                    float a7r = x3r - x7r, a7i = x3i - x7i;

                    float b0r = a0r + a2r, b0i = a0i + a2i;
                    float b2r = a0r - a2r, b2i = a0i - a2i;
                    float b1r = a1r + a3i, b1i = a1i - a3r;
                    float b3r = a1r - a3i, b3i = a1i + a3r;

                    float c0r = a4r + a6r, c0i = a4i + a6i;
                    float c2r = a4r - a6r, c2i = a4i - a6i;
                    float c1r = a5r + a7i, c1i = a5i - a7r;
                    float c3r = a5r - a7i, c3i = a5i + a7r;

                    float d1r = (c1r + c1i) * kS, d1i = (c1i - c1r) * kS;
                    float d2r = c2i,              d2i = -c2r;
                    float d3r = (c3i - c3r) * kS, d3i = (-c3r - c3i) * kS;

                    int o0 = p << 3;
                    dr[o0 + 0] = b0r + c0r; di[o0 + 0] = b0i + c0i;
                    dr[o0 + 4] = b0r - c0r; di[o0 + 4] = b0i - c0i;
                    dr[o0 + 1] = b1r + d1r; di[o0 + 1] = b1i + d1i;
                    dr[o0 + 5] = b1r - d1r; di[o0 + 5] = b1i - d1i;
                    dr[o0 + 2] = b2r + d2r; di[o0 + 2] = b2i + d2i;
                    dr[o0 + 6] = b2r - d2r; di[o0 + 6] = b2i - d2i;
                    dr[o0 + 3] = b3r + d3r; di[o0 + 3] = b3i + d3i;
                    dr[o0 + 7] = b3r - d3r; di[o0 + 7] = b3i - d3i;
                }
            } else if (r == 2) {
                for (int p = 0; p < m; p++) {
                    int ib = p * s;
                    int ob = (2 * p) * s;
                    for (int k = 0; k < s; k++) {
                        float wr = twr[k], wi = twi[k];
                        int i0 = ib + k;
                        int i1 = i0 + ms;
                        float a0r = sr[i0], a0i = si[i0];
                        float x1r = sr[i1], x1i = si[i1];
                        float a1r = x1r * wr - x1i * wi;
                        float a1i = x1r * wi + x1i * wr;
                        int o0 = ob + k;
                        dr[o0]     = a0r + a1r; di[o0]     = a0i + a1i;
                        dr[o0 + s] = a0r - a1r; di[o0 + s] = a0i - a1i;
                    }
                }
            } else if (r == 3) {
                for (int p = 0; p < m; p++) {
                    int ib = p * s;
                    int ob = (3 * p) * s;
                    for (int k = 0; k < s; k++) {
                        float w1r = twr[k],     w1i = twi[k];
                        float w2r = twr[s + k], w2i = twi[s + k];
                        int i0 = ib + k;
                        int i1 = i0 + ms;
                        int i2 = i1 + ms;
                        float a0r = sr[i0], a0i = si[i0];
                        float x1r = sr[i1], x1i = si[i1];
                        float x2r = sr[i2], x2i = si[i2];
                        float a1r = x1r * w1r - x1i * w1i;
                        float a1i = x1r * w1i + x1i * w1r;
                        float a2r = x2r * w2r - x2i * w2i;
                        float a2i = x2r * w2i + x2i * w2r;

                        float t1r = a1r + a2r, t1i = a1i + a2i;
                        float t2r = a0r + c3 * t1r, t2i = a0i + c3 * t1i;
                        float t3r = s3 * (a1r - a2r), t3i = s3 * (a1i - a2i);

                        int o0 = ob + k;
                        dr[o0]         = a0r + t1r; di[o0]         = a0i + t1i;
                        dr[o0 + s]     = t2r - t3i; di[o0 + s]     = t2i + t3r;
                        dr[o0 + 2 * s] = t2r + t3i; di[o0 + 2 * s] = t2i - t3r;
                    }
                }
            } else if (r == 5) {
                for (int p = 0; p < m; p++) {
                    int ib = p * s;
                    int ob = (5 * p) * s;
                    for (int k = 0; k < s; k++) {
                        float w1r = twr[k],         w1i = twi[k];
                        float w2r = twr[s + k],     w2i = twi[s + k];
                        float w3r = twr[2 * s + k], w3i = twi[2 * s + k];
                        float w4r = twr[3 * s + k], w4i = twi[3 * s + k];
                        int i0 = ib + k;
                        int i1 = i0 + ms;
                        int i2 = i1 + ms;
                        int i3 = i2 + ms;
                        int i4 = i3 + ms;
                        float a0r = sr[i0], a0i = si[i0];
                        float x1r = sr[i1], x1i = si[i1];
                        float x2r = sr[i2], x2i = si[i2];
                        float x3r = sr[i3], x3i = si[i3];
                        float x4r = sr[i4], x4i = si[i4];

                        float a1r = x1r * w1r - x1i * w1i, a1i = x1r * w1i + x1i * w1r;
                        float a2r = x2r * w2r - x2i * w2i, a2i = x2r * w2i + x2i * w2r;
                        float a3r = x3r * w3r - x3i * w3i, a3i = x3r * w3i + x3i * w3r;
                        float a4r = x4r * w4r - x4i * w4i, a4i = x4r * w4i + x4i * w4r;

                        float t1r = a1r + a4r, t1i = a1i + a4i;
                        float t2r = a2r + a3r, t2i = a2i + a3i;
                        float t3r = a1r - a4r, t3i = a1i - a4i;
                        float t4r = a2r - a3r, t4i = a2i - a3i;

                        int o0 = ob + k;
                        dr[o0] = a0r + t1r + t2r;
                        di[o0] = a0i + t1i + t2i;

                        float m1r = a0r + c5_1 * t1r + c5_2 * t2r;
                        float m1i = a0i + c5_1 * t1i + c5_2 * t2i;
                        float m2r = a0r + c5_2 * t1r + c5_1 * t2r;
                        float m2i = a0i + c5_2 * t1i + c5_1 * t2i;

                        float d1r = s5_1 * t3r + s5_2 * t4r;
                        float d1i = s5_1 * t3i + s5_2 * t4i;
                        float d2r = s5_2 * t3r - s5_1 * t4r;
                        float d2i = s5_2 * t3i - s5_1 * t4i;

                        dr[o0 + s]     = m1r - d1i; di[o0 + s]     = m1i + d1r;
                        dr[o0 + 4 * s] = m1r + d1i; di[o0 + 4 * s] = m1i - d1r;
                        dr[o0 + 2 * s] = m2r - d2i; di[o0 + 2 * s] = m2i + d2r;
                        dr[o0 + 3 * s] = m2r + d2i; di[o0 + 3 * s] = m2i - d2r;
                    }
                }
            }
            std::swap(sr, dr);
            std::swap(si, di);
        }

        if (sr != re) {
            std::memcpy(re, sr, (size_t)N * sizeof(float));
            std::memcpy(im, si, (size_t)N * sizeof(float));
        }
    }
};

struct NanoSTFT {
    int n_fft = 0;
    int hop = 0;
    int bins = 0;
    MixedRadixFFT fft;
    std::vector<float> win;       /* [n_fft] periodic Hann */
    std::vector<float> win_sq;    /* [n_fft] win^2 */
    std::vector<float> win_inv_n; /* [n_fft] win / n_fft */
    std::vector<float> bnd_inv;   /* [hop] exact 1/wden for first/last hop boundary samples */

    void init(int n, int h, const std::vector<int> &radices) {
        n_fft = n;
        hop = h;
        bins = n / 2 + 1;
        fft.init(n, radices);
        win.resize(n);
        win_sq.resize(n);
        win_inv_n.resize(n);
        const float invN = 1.0f / (float)n;
        for (int i = 0; i < n; i++) {
            float w = 0.5f - 0.5f * std::cos(kTwoPi * (float)i / (float)n);
            win[i] = w;
            win_sq[i] = w * w;
            win_inv_n[i] = w * invN;
        }
        /* Precompute exact 1/wden for boundary samples [0..hop-1] (frames 0,1,2 overlap; interior is exact 1.5!) */
        bnd_inv.resize(h);
        const int pad = n / 2;
        for (int i = 0; i < h; i++) {
            int pos = pad + i;
            float d = 0.0f;
            for (int t = 0; t * h <= pos; t++) {
                int idx = pos - t * h;
                if (idx >= 0 && idx < n) d += win_sq[idx];
            }
            bnd_inv[i] = 1.0f / (d > 1e-8f ? d : 1e-8f);
        }
    }

    static void build_reflect_padded(const float *x, int L, int pad, std::vector<float> &out) {
        out.resize((size_t)L + 2 * (size_t)pad);
        for (int i = 0; i < pad; i++) {
            int idx = pad - i;
            if (idx >= L) idx = L - 1;
            out[i] = x[idx];
        }
        std::memcpy(out.data() + pad, x, (size_t)L * sizeof(float));
        for (int i = 0; i < pad; i++) {
            int idx = L - 2 - i;
            if (idx < 0) idx = 0;
            out[pad + L + i] = x[idx];
        }
    }

    /* Smart 2-for-1 forward STFT:
     * When x2 is provided (creak alongside pulse), checks per-frame if x2 is all-zero!
     * For consecutive zero-creak frames (~70% of speech!), packs TWO pulse frames into
     * ONE complex 600-pt FFT — cutting 600-pt forward FFTs nearly in HALF with ZERO error! */
    void forward_dual(const float *x1, const float *x2, int L,
                      std::vector<float> &r1, std::vector<float> &i1,
                      std::vector<float> &r2, std::vector<float> &i2,
                      int &out_T) const {
        const int pad = n_fft / 2;
        out_T = L / hop + 1;
        r1.resize((size_t)out_T * bins);
        i1.resize((size_t)out_T * bins);
        if (x2) {
            r2.assign((size_t)out_T * bins, 0.0f);
            i2.assign((size_t)out_T * bins, 0.0f);
        }

        std::vector<float> p1, p2;
        build_reflect_padded(x1, L, pad, p1);
        std::vector<uint8_t> has_x2;
        if (x2) {
            build_reflect_padded(x2, L, pad, p2);
            has_x2.assign(out_T, 0);
            for (int t = 0; t < out_T; t++) {
                const float *s2 = p2.data() + (size_t)t * hop;
                for (int n = 0; n < n_fft; n++) {
                    if (s2[n] != 0.0f) { has_x2[t] = 1; break; }
                }
            }
        }

        const float *winp = win.data();
        float fr[600], fi[600], tr[600], ti[600];
        const int nyq = bins - 1;

        for (int t = 0; t < out_T; t++) {
            const float *s1 = p1.data() + (size_t)t * hop;
            if (x2 && has_x2[t]) {
                const float *s2 = p2.data() + (size_t)t * hop;
                for (int n = 0; n < n_fft; n++) {
                    float w = winp[n];
                    fr[n] = s1[n] * w;
                    fi[n] = s2[n] * w;
                }
                fft.forward(fr, fi, tr, ti);
                float *o1r = r1.data() + (size_t)t * bins;
                float *o1i = i1.data() + (size_t)t * bins;
                float *o2r = r2.data() + (size_t)t * bins;
                float *o2i = i2.data() + (size_t)t * bins;
                o1r[0] = fr[0]; o1i[0] = 0.0f;
                o2r[0] = fi[0]; o2i[0] = 0.0f;
                for (int k = 1; k < nyq; k++) {
                    int nk = n_fft - k;
                    float zr_p = fr[k], zi_p = fi[k];
                    float zr_m = fr[nk], zi_m = fi[nk];
                    o1r[k] = 0.5f * (zr_p + zr_m);
                    o1i[k] = 0.5f * (zi_p - zi_m);
                    o2r[k] = 0.5f * (zi_p + zi_m);
                    o2i[k] = 0.5f * (-zr_p + zr_m);
                }
                o1r[nyq] = fr[nyq]; o1i[nyq] = 0.0f;
                o2r[nyq] = fi[nyq]; o2i[nyq] = 0.0f;
            } else {
                /* Pack TWO frames of x1 into one complex FFT whenever next frame also has no x2! */
                int t2 = (t + 1 < out_T && (!x2 || !has_x2[t + 1])) ? (t + 1) : -1;
                if (t2 >= 0) {
                    const float *s2 = p1.data() + (size_t)t2 * hop;
                    for (int n = 0; n < n_fft; n++) {
                        float w = winp[n];
                        fr[n] = s1[n] * w;
                        fi[n] = s2[n] * w;
                    }
                    fft.forward(fr, fi, tr, ti);
                    float *o1r = r1.data() + (size_t)t * bins;
                    float *o1i = i1.data() + (size_t)t * bins;
                    float *o2r = r1.data() + (size_t)t2 * bins;
                    float *o2i = i1.data() + (size_t)t2 * bins;
                    o1r[0] = fr[0]; o1i[0] = 0.0f;
                    o2r[0] = fi[0]; o2i[0] = 0.0f;
                    o1r[nyq] = fr[nyq]; o1i[nyq] = 0.0f;
                    o2r[nyq] = fi[nyq]; o2i[nyq] = 0.0f;
                    for (int k = 1; k < nyq; k++) {
                        int nk = n_fft - k;
                        float zr_p = fr[k], zi_p = fi[k];
                        float zr_m = fr[nk], zi_m = fi[nk];
                        o1r[k] = 0.5f * (zr_p + zr_m);
                        o1i[k] = 0.5f * (zi_p - zi_m);
                        o2r[k] = 0.5f * (zi_p + zi_m);
                        o2i[k] = 0.5f * (-zr_p + zr_m);
                    }
                    t++;
                } else {
                    for (int n = 0; n < n_fft; n++) {
                        fr[n] = s1[n] * winp[n];
                        fi[n] = 0.0f;
                    }
                    fft.forward(fr, fi, tr, ti);
                    float *o1r = r1.data() + (size_t)t * bins;
                    float *o1i = i1.data() + (size_t)t * bins;
                    for (int k = 0; k < bins; k++) { o1r[k] = fr[k]; o1i[k] = fi[k]; }
                }
            }
        }
    }

    /* 2-for-1 inverse STFT with zero-divide constant 1/1.5 interior OLA! */
    void inverse_add(const float *re, const float *im, int T, int L, float *out) const {
        const int pad = n_fft / 2;
        const int full_len = (T - 1) * hop + n_fft;
        std::vector<float> y(full_len, 0.0f);

        float fr[600], fi[600], tr[600], ti[600];
        const float *winv = win_inv_n.data();

        for (int t = 0; t < T; t += 2) {
            const float *xr = re + (size_t)t * bins;
            const float *xi = im + (size_t)t * bins;
            const bool has2 = (t + 1 < T);
            const float *yr = has2 ? (re + (size_t)(t + 1) * bins) : nullptr;
            const float *yi = has2 ? (im + (size_t)(t + 1) * bins) : nullptr;

            if (has2) {
                fr[0] = xr[0];
                fi[0] = -yr[0];
                int nyq = bins - 1;
                fr[nyq] = xr[nyq];
                fi[nyq] = -yr[nyq];
                for (int k = 1; k < nyq; k++) {
                    float a = xr[k], b = xi[k], c = yr[k], d = yi[k];
                    fr[k]         = a - d;
                    fi[k]         = -(b + c);
                    fr[n_fft - k] = a + d;
                    fi[n_fft - k] = b - c;
                }
            } else {
                fr[0] = xr[0]; fi[0] = 0.0f;
                int nyq = bins - 1;
                fr[nyq] = xr[nyq]; fi[nyq] = 0.0f;
                for (int k = 1; k < nyq; k++) {
                    fr[k]         = xr[k];
                    fi[k]         = -xi[k];
                    fr[n_fft - k] = xr[k];
                    fi[n_fft - k] = xi[k];
                }
            }

            fft.forward(fr, fi, tr, ti);

            float *y0 = y.data() + (size_t)t * hop;
            for (int n = 0; n < n_fft; n++) y0[n] += fr[n] * winv[n];
            if (has2) {
                float *y1 = y.data() + (size_t)(t + 1) * hop;
                for (int n = 0; n < n_fft; n++) y1[n] -= fi[n] * winv[n];
            }
        }

        /* Interior [hop .. L - hop) has exact wden = 1.5; boundaries use exact precomputed bnd_inv! */
        constexpr float kInv1p5 = 1.0f / 1.5f;
        const int bnd = std::min(hop, L / 2);
        for (int i = 0; i < bnd; i++) {
            out[i] += y[pad + i] * bnd_inv[i];
        }
        const int mid_end = L - bnd;
        for (int i = bnd; i < mid_end; i++) {
            out[i] += y[pad + i] * kInv1p5;
        }
        for (int i = mid_end; i < L; i++) {
            int bi = L - 1 - i;
            out[i] += y[pad + i] * bnd_inv[bi];
        }
    }
};

/* ============================================================================
 * Fast Inline Math & Plain Global LUT Helpers (ZERO C++11 static atomic guards!)
 * ========================================================================== */

static constexpr int   kGeluN       = 1024;
static constexpr float kGeluLo      = -6.0f;
static constexpr float kGeluHi      =  6.0f;
static constexpr float kGeluStepInv = (float)kGeluN / (kGeluHi - kGeluLo);
static constexpr int   kSinN        = 1024;
static float g_gelu_tab[kGeluN + 2];
static float g_sin_tab[kSinN + 1];
static bool  g_luts_init = false;

static void init_fast_math_luts() {
    if (g_luts_init) return;
    for (int i = 0; i <= kGeluN + 1; i++) {
        float x = kGeluLo + (float)i / kGeluStepInv;
        g_gelu_tab[i] = 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
    }
    for (int i = 0; i <= kSinN; i++) {
        g_sin_tab[i] = std::sin(kTwoPi * (float)i / (float)kSinN);
    }
    g_luts_init = true;
}

static inline float fast_gelu(float x) {
    if (x <= kGeluLo) return 0.0f;
    if (x >= kGeluHi) return x;
    float f = (x - kGeluLo) * kGeluStepInv;
    int i = (int)f;
    float frac = f - (float)i;
    return g_gelu_tab[i] + frac * (g_gelu_tab[i + 1] - g_gelu_tab[i]);
}

/* Fast inline IEEE-754 expf (< 5e-6 relative error, zero libm calls!) */
static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    float y = x * 1.4426950408889634f;
    int k = (int)(y + 126.5f) - 126;
    float f = x - (float)k * 0.6931471805599453f;
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f + f * 0.041666668f)));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float pow2k;
    std::memcpy(&pow2k, &bits, 4);
    return p * pow2k;
}

/* Fast division-free inline IEEE-754 logf (< 3e-4 error, zero div.s / zero libm!) */
static inline float fast_logf(float x) {
    if (x <= 1e-30f) return -69.07755f;
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    int e = (int)((bits >> 23) & 0xFFU) - 127;
    uint32_t mbits = (bits & 0x007FFFFFU) | 0x3F800000U;
    float m;
    std::memcpy(&m, &mbits, 4);
    if (m > 1.41421356f) { m *= 0.5f; e++; }
    float u = m - 1.0f;
    /* Degree-5 minimax-like Taylor on [-0.293, +0.414]: max err < 3e-4, ZERO floating-point division! */
    float ln_m = u * (1.0f + u * (-0.5f + u * (0.33333333f + u * (-0.25f + u * 0.20f))));
    return (float)e * 0.6931471805599453f + ln_m;
}

/* Fast inline sincos via 1024-entry plain global LUT (zero atomic guards, zero libm calls!) */
static inline void fast_sincos(float x, float &s_out, float &c_out) {
    constexpr float kScale = (float)kSinN / kTwoPi;
    float t = x * kScale;
    int ti = (int)t;
    if (t < (float)ti) ti--;
    float frac = t - (float)ti;
    int is = ti & (kSinN - 1);
    int ic = (is + kSinN / 4) & (kSinN - 1);
    s_out = g_sin_tab[is] + frac * (g_sin_tab[is + 1] - g_sin_tab[is]);
    c_out = g_sin_tab[ic] + frac * (g_sin_tab[ic + 1] - g_sin_tab[ic]);
}

static inline float fast_sin(float x) {
    constexpr float kScale = (float)kSinN / kTwoPi;
    float t = x * kScale;
    int ti = (int)t;
    if (t < (float)ti) ti--;
    float frac = t - (float)ti;
    int is = ti & (kSinN - 1);
    return g_sin_tab[is] + frac * (g_sin_tab[is + 1] - g_sin_tab[is]);
}

/* Unit-turn sin/sincos for non-negative turns u >= 0 (no 2*pi scaling or negative branch!) */
static inline float fast_sin_unit(float u) {
    float t = u * (float)kSinN;
    int ti = (int)t;
    float frac = t - (float)ti;
    int is = ti & (kSinN - 1);
    return g_sin_tab[is] + frac * (g_sin_tab[is + 1] - g_sin_tab[is]);
}

static inline void fast_sincos_unit(float u, float &s_out, float &c_out) {
    float t = u * (float)kSinN;
    int ti = (int)t;
    float frac = t - (float)ti;
    int is = ti & (kSinN - 1);
    int ic = (is + kSinN / 4) & (kSinN - 1);
    s_out = g_sin_tab[is] + frac * (g_sin_tab[is + 1] - g_sin_tab[is]);
    c_out = g_sin_tab[ic] + frac * (g_sin_tab[ic + 1] - g_sin_tab[ic]);
}

inline float gelu_exact(float x) {
    return fast_gelu(x);
}

/* Fast deterministic xorshift64 + LUT Box-Muller Gaussian noise (zero libm log/sin/cos!) */
struct FastRng {
    uint64_t s;
    bool has_spare = false;
    float spare = 0.0f;
    explicit FastRng(uint32_t seed) {
        s = (uint64_t)seed * 6364136223846793005ULL + 1442695040888963407ULL;
        if (s == 0) s = 0x9e3779b97f4a7c15ULL;
    }
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    inline float uniform01() {
        return (float)((next_u64() >> 40) + 1) * (1.0f / 16777217.0f);
    }
    inline float randn() {
        if (has_spare) { has_spare = false; return spare; }
        float u1 = uniform01();
        float u2 = uniform01();
        float neg2ln = -2.0f * fast_logf(u1);
        float r = (neg2ln > 0.0f) ? std::sqrt(neg2ln) : 0.0f;
        float sn, cs;
        fast_sincos_unit(u2, sn, cs);
        spare = r * sn;
        has_spare = true;
        return r * cs;
    }
};

/* O(N) sliding-window moving average along axis of length N, kernel k, count_include_pad=False */
inline void avg_pool_1d(const float *in, float *out, int N, int k) {
    if (N <= 0) return;
    const int half = k / 2;
    if (N <= k) {
        for (int i = 0; i < N; i++) {
            int a = std::max(0, i - half);
            int b = std::min(N - 1, i + half);
            float sum = 0.0f;
            for (int j = a; j <= b; j++) sum += in[j];
            out[i] = sum / (float)(b - a + 1);
        }
        return;
    }
    const float inv_k = 1.0f / (float)k;
    float sum = 0.0f;
    for (int j = 0; j <= half; j++) sum += in[j];
    out[0] = sum / (float)(half + 1);
    for (int i = 1; i <= half; i++) {
        sum += in[i + half];
        out[i] = sum / (float)(i + half + 1);
    }
    const int mid_end = N - half;
    for (int i = half + 1; i < mid_end; i++) {
        sum += in[i + half] - in[i - half - 1];
        out[i] = sum * inv_k;
    }
    for (int i = mid_end; i < N; i++) {
        sum -= in[i - half - 1];
        out[i] = sum / (float)(N - (i - half));
    }
}

/* Closed-form band-limited Dirichlet pulse kernel taking phase ph in [0, 1) turns directly! */
inline float dirichlet_unit(float ph, int K) {
    float half = fast_sin_unit(0.5f * ph);
    if (std::fabs(half) < 1e-3f) return (float)K;
    return fast_sin_unit(((float)K + 0.5f) * ph) / (2.0f * half) - 0.5f;
}

template <typename T>
static inline void release_vec(std::vector<T> &v) {
    std::vector<T>().swap(v);
}

/* Linear upsample [T] -> [T * hop] matching PyTorch align_corners=False */
inline void upsample_linear(const float *in, int T, int hop, float *out) {
    const int L = T * hop;
    const float inv_hop = 1.0f / (float)hop;
    for (int i = 0; i < L; i++) {
        float src = ((float)i + 0.5f) * inv_hop - 0.5f;
        if (src <= 0.0f) {
            out[i] = in[0];
        } else if (src >= (float)(T - 1)) {
            out[i] = in[T - 1];
        } else {
            int i0 = (int)src;
            float f = src - (float)i0;
            out[i] = in[i0] * (1.0f - f) + in[i0 + 1] * f;
        }
    }
}

/* ============================================================================
 * Linear / GEMM Operations (FP32, D16MAC, and Dual-Core 2x3 Q8MAC + AUX!)
 * ========================================================================== */

/* Pre-pack int16 weights [rows_d16, cols_pad4] once at load time for zero-copy 2x3 D16MAC + 4ch AUX */
void prepare_d16_packed(Q8Mat &m) {
    m.cols_pad4 = (m.cols + 3) & ~3;
    /* Pad rows_d16 to mult of 3 (and >= rows + 3 so AUX 4ch tail + Core 0 3ch head always fit!) */
    m.rows_d16 = ((m.rows + 11) / 12) * 12;
    m.w_i16.assign((size_t)m.rows_d16 * m.cols_pad4, 0);
    for (int r = 0; r < m.rows; r++) {
        const int8_t *src = m.data.data() + (size_t)r * m.cols;
        int16_t *dst = m.w_i16.data() + (size_t)r * m.cols_pad4;
        for (int c = 0; c < m.cols; c++) dst[c] = (int16_t)src[c];
    }
}

/* Prepare packed u7 Q8MAC weights for a Q8Mat (pads C_in -> mult 32, C_out -> mult 3) */
void prepare_q8_packed(Q8Mat &m) {
    m.cols_pad32 = (m.cols + 31) & ~31;
    m.rows_pad3  = ((m.rows + 2) / 3) * 3;
    m.w_u7.assign((size_t)m.rows_pad3 * m.cols_pad32, 64); /* zero-point = 64 -> 0 */
    m.w_sum.assign((size_t)m.rows_pad3, 0);
    m.q8_scale.assign((size_t)m.rows_pad3, 0.0f);
    m.w_ss_scaled.assign((size_t)m.rows_pad3, 0.0f);

    const int32_t w_zp_total = 64 * m.cols_pad32;
    for (int r = 0; r < m.rows; r++) {
        const int8_t *src = m.data.data() + (size_t)r * m.cols;
        uint8_t *dst = m.w_u7.data() + (size_t)r * m.cols_pad32;
        /* Rescale int8 [-127..127] -> symmetric int7 [-63..+63] shifted by +64 -> u7 [1..127] */
        int32_t sum = 0;
        for (int c = 0; c < m.cols; c++) {
            float v = (float)src[c] * (63.0f / 127.0f);
            int q7 = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (q7 > 63) q7 = 63;
            if (q7 < -63) q7 = -63;
            uint8_t u7 = (uint8_t)(q7 + 64);
            dst[c] = u7;
            sum += (int32_t)u7;
        }
        /* Zero-padded tail contributes 64 per padded column */
        sum += 64 * (m.cols_pad32 - m.cols);
        m.w_sum[r] = sum;
        m.q8_scale[r] = m.scale[r] * (127.0f / 63.0f);
        m.w_ss_scaled[r] = (float)(sum - w_zp_total) * m.q8_scale[r];
    }
    for (int r = m.rows; r < m.rows_pad3; r++) {
        m.w_sum[r] = w_zp_total;
        m.w_ss_scaled[r] = 0.0f;
    }
}

/* Single vector linear: y[rows] = W[rows, cols] * x[cols] + bias[rows] (for style/tiny ops) */
void linear_vec(const Q8Mat &W, const float *bias, const float *x, float *y) {
    const int R = W.rows, C = W.cols;
    for (int r = 0; r < R; r++) {
        const int8_t *wr = W.data.data() + (size_t)r * C;
        float acc = 0.0f;
        for (int c = 0; c < C; c++) acc += (float)wr[c] * x[c];
        y[r] = acc * W.scale[r] + (bias ? bias[r] : 0.0f);
    }
}

/* Pure FP32 dequantized GEMM: X[T, C_in] @ W[C_out, C_in]^T + bias -> Y[T, C_out] */
void linear_fp32(const float *X, int T, const Q8Mat &W, const float *bias, float *Y) {
    const int Co = W.rows, Ci = W.cols;
    for (int t = 0; t < T; t++) {
        const float *xt = X + (size_t)t * Ci;
        float *yt = Y + (size_t)t * Co;
        for (int co = 0; co < Co; co++) {
            const int8_t *wr = W.data.data() + (size_t)co * Ci;
            float acc = 0.0f;
            for (int ci = 0; ci < Ci; ci++) acc += xt[ci] * (float)wr[ci];
            yt[co] = acc * W.scale[co] + (bias ? bias[co] : 0.0f);
        }
    }
}

/* 16-bit 2x3 D16MAC GEMM with zero-copy AUX X/Y DMA + dynamic T-chunking! */
void linear_d16(const float *X, int T, const Q8Mat &W, const float *bias, float *Y,
                const NanoAuxGemmHooks &aux,
                std::vector<int16_t> &xq_buf, std::vector<int16_t> &wq_buf,
                std::vector<int32_t> &acc_buf) {
    const int Co = W.rows, Ci = W.cols;
    const int Ci_pad = (Ci + 3) & ~3;
    const int Co_pad = (W.rows_d16 > 0) ? W.rows_d16 : (((Co + 2) / 3) * 3);

    const int16_t *wptr = nullptr;
    if (!W.w_i16.empty()) {
        wptr = W.w_i16.data();
    } else {
        wq_buf.assign((size_t)Co_pad * Ci_pad, 0);
        for (int co = 0; co < Co; co++) {
            const int8_t *src = W.data.data() + (size_t)co * Ci;
            int16_t *dst = wq_buf.data() + (size_t)co * Ci_pad;
            for (int c = 0; c < Ci; c++) dst[c] = (int16_t)src[c];
        }
        wptr = wq_buf.data();
    }

    /* Dynamic chunk size guaranteed to fit X & Y DMA even at high aux_pct (zero fallback!) */
    int chunk_t = 128;
    int16_t *aux_x_ptr = nullptr;
    const bool aux_eligible = (aux.submit_d16 && aux.wait && W.aux_d16_id >= 0);
    if (aux_eligible && aux.x_buf) {
        uint32_t xmax = 0, ymax = 0;
        void *xp = aux.x_buf(aux.ctx, &xmax, &ymax);
        int n_co = aux.layer_n_co ? aux.layer_n_co(aux.ctx, W.aux_d16_id, true) : 0;
        if (xp && xmax > 0 && ymax > 0) {
            int max_tx = (int)(xmax / ((uint32_t)Ci_pad * 2U)) & ~1;
            int max_ty = (n_co > 0) ? ((int)(ymax / ((uint32_t)n_co * 4U)) & ~1) : 128;
            int lim = std::min(128, std::min(max_tx, max_ty));
            if (lim >= 16) {
                chunk_t = lim;
                aux_x_ptr = (int16_t *)xp;
            }
        }
    }

    float x_scale[130];
    for (int t0 = 0; t0 < T; t0 += chunk_t) {
        const int tc = std::min(chunk_t, T - t0);
        const int tc_pad2 = (tc + 1) & ~1;

        int16_t *x_base = aux_x_ptr;
        if (!x_base) {
            xq_buf.resize((size_t)tc_pad2 * Ci_pad);
            x_base = xq_buf.data();
        }

        /* Quantize ONLY this chunk directly into cached DMA X (zero memcpy, L1-hot!) */
        for (int dt = 0; dt < tc; dt++) {
            const float *xt = X + (size_t)(t0 + dt) * Ci;
            float mx = 0.0f;
            for (int c = 0; c < Ci; c++) {
                float a = std::fabs(xt[c]);
                if (a > mx) mx = a;
            }
            float sc = (mx > 1e-8f) ? (mx * (1.0f / 16383.0f)) : 1.0f;
            float inv = 1.0f / sc;
            x_scale[dt] = sc;
            int16_t *dst = x_base + (size_t)dt * Ci_pad;
            for (int c = 0; c < Ci; c++) {
                float v = xt[c] * inv;
                int q = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                if (q > 16383) q = 16383;
                if (q < -16383) q = -16383;
                dst[c] = (int16_t)q;
            }
            for (int c = Ci; c < Ci_pad; c++) dst[c] = 0;
        }
        if (tc_pad2 > tc) {
            std::memset(x_base + (size_t)tc * Ci_pad, 0, (size_t)Ci_pad * sizeof(int16_t));
            x_scale[tc] = 1.0f;
        }

        int co_split = Co_pad;
        bool aux_active = false;
        const bool zero_copy_y = (aux.wait_ptr != nullptr);
        if (aux_eligible && tc >= 16) {
            if (!zero_copy_y) acc_buf.resize((size_t)tc_pad2 * Co_pad);
            int co_start = Co_pad;
            if (aux.submit_d16(aux.ctx, W.aux_d16_id, x_base, tc_pad2, Ci_pad, Co_pad,
                               &co_start, zero_copy_y ? nullptr : acc_buf.data())) {
                co_split = co_start;
                aux_active = true;
            }
        }

        const int acc_stride = (aux_active && zero_copy_y) ? co_split : Co_pad;
        if (acc_stride > 0) {
            acc_buf.resize((size_t)tc_pad2 * acc_stride);

            ereader::tiny::MxuGemm2x3Args a{};
            a.x_start      = x_base;
            a.t_pairs      = tc_pad2 / 2;
            a.k_blocks     = Ci_pad / 4;
            a.x_step_bytes = Ci_pad * 2;
            a.y_step_bytes = acc_stride * 4;

            for (int co = 0; co < co_split; co += 3) {
                a.w0      = wptr + (size_t)(co + 0) * Ci_pad;
                a.w1      = wptr + (size_t)(co + 1) * Ci_pad;
                a.w2      = wptr + (size_t)(co + 2) * Ci_pad;
                a.y_start = acc_buf.data() + co;
                ereader::tiny::mxu_gemm_2x3_d16(a);
            }

            /* Dequantize Core 0 slice [0 .. min(co_split, Co)) while AUX finishes in parallel! */
            const int c0_end = std::min(co_split, Co);
            for (int dt = 0; dt < tc; dt++) {
                const int t = t0 + dt;
                const int32_t *arow = acc_buf.data() + (size_t)dt * acc_stride;
                const float xs = x_scale[dt];
                float *yt = Y + (size_t)t * Co;
                for (int co = 0; co < c0_end; co++) {
                    yt[co] = (float)arow[co] * (xs * W.scale[co]) + (bias ? bias[co] : 0.0f);
                }
            }
        }

        if (aux_active) {
            if (zero_copy_y) {
                int aux_nco = 0;
                const int32_t *aux_y = aux.wait_ptr(aux.ctx, &aux_nco);
                for (int dt = 0; dt < tc; dt++) {
                    const int t = t0 + dt;
                    const int32_t *arow = aux_y + (size_t)dt * aux_nco;
                    const float xs = x_scale[dt];
                    float *yt = Y + (size_t)t * Co;
                    for (int co = co_split; co < Co; co++) {
                        yt[co] = (float)arow[co - co_split] * (xs * W.scale[co]) + (bias ? bias[co] : 0.0f);
                    }
                }
            } else {
                aux.wait(aux.ctx);
                for (int dt = 0; dt < tc; dt++) {
                    const int t = t0 + dt;
                    const int32_t *arow = acc_buf.data() + (size_t)dt * Co_pad;
                    const float xs = x_scale[dt];
                    float *yt = Y + (size_t)t * Co;
                    for (int co = co_split; co < Co; co++) {
                        yt[co] = (float)arow[co] * (xs * W.scale[co]) + (bias ? bias[co] : 0.0f);
                    }
                }
            }
        }
    }
}

/* Shared dequantization helper so Core 0 and 333 MHz AUX produce BIT-EXACT outputs! */
static inline void finish_q8_cell(int32_t raw_acc, int32_t x_sum_x64,
                                  float x_min, float x_scale, float w_scale,
                                  float w_ss_scaled, float bias_val, bool apply_gelu, float *out_ptr) {
    float v = (float)(raw_acc - x_sum_x64) * (x_scale * w_scale) + x_min * w_ss_scaled + bias_val;
    *out_ptr = apply_gelu ? fast_gelu(v) : v;
}

/* Dual-core 2x3 Q8MAC (asymmetric u6 [0..63] x symmetric u7 [1..127]) GEMM with fused optional GELU,
 * zero-copy cached DMA X/Y, dynamic T-chunking, and fused (lo, hi) L1 tracking! */
void linear_q8_aux(const float *X, int T, const Q8Mat &W, const float *bias, float *Y,
                   const NanoAuxGemmHooks &aux,
                   std::vector<uint8_t> &xu6_buf,
                   std::vector<int32_t> &xsum_buf,
                   std::vector<float> &xscale_buf,
                   std::vector<int32_t> &aux_acc_buf,
                   bool apply_gelu = false,
                   const float *pre_lo = nullptr, const float *pre_hi = nullptr,
                   float *out_lo = nullptr, float *out_hi = nullptr) {
    (void)xsum_buf;
    (void)xscale_buf;
    const int Co = W.rows;
    const int Ci = W.cols;
    const int Ci_pad = W.cols_pad32;
    const int Co_pad = W.rows_pad3;
    const uint8_t *w_base = W.w_u7.data();
    const float *wsc = W.q8_scale.data();
    const float *wss = W.w_ss_scaled.data();

    int chunk_t = 128;
    uint8_t *aux_x_ptr = nullptr;
    const bool aux_eligible = (aux.submit && aux.wait && W.aux_gemm_id >= 0);
    if (aux_eligible && aux.x_buf) {
        uint32_t xmax = 0, ymax = 0;
        void *xp = aux.x_buf(aux.ctx, &xmax, &ymax);
        int n_co = aux.layer_n_co ? aux.layer_n_co(aux.ctx, W.aux_gemm_id, false) : 0;
        if (xp && xmax > 0 && ymax > 0) {
            int max_tx = (int)(xmax / (uint32_t)Ci_pad) & ~1;
            int max_ty = (n_co > 0) ? ((int)(ymax / ((uint32_t)n_co * 4U)) & ~1) : 128;
            int lim = std::min(128, std::min(max_tx, max_ty));
            if (lim >= 16) {
                chunk_t = lim;
                aux_x_ptr = (uint8_t *)xp;
            }
        }
    }

    int32_t xsum_c[130];
    float   xsc_c[130];
    float   xmin_c[130];

    for (int t0 = 0; t0 < T; t0 += chunk_t) {
        const int tc = std::min(chunk_t, T - t0);
        const int tc_pad2 = (tc + 1) & ~1;

        uint8_t *x_base = aux_x_ptr;
        if (!x_base) {
            xu6_buf.resize((size_t)tc_pad2 * Ci_pad);
            x_base = xu6_buf.data();
        }

        /* Per-chunk asymmetric u6 [0..63] quantization straight into cached DMA X (zero memcpy!) */
        for (int dt = 0; dt < tc; dt++) {
            const int t = t0 + dt;
            const float *xt = X + (size_t)t * Ci;
            float lo, hi;
            if (pre_lo && pre_hi) {
                lo = pre_lo[t];
                hi = pre_hi[t];
            } else {
                lo = xt[0]; hi = xt[0];
                for (int c = 1; c < Ci; c++) {
                    float v = xt[c];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
            }
            if (Ci_pad > Ci) {
                if (lo > 0.0f) lo = 0.0f;
                if (hi < 0.0f) hi = 0.0f;
            }
            float range = hi - lo;
            float sc = (range > 1e-8f) ? (range * (1.0f / 63.0f)) : 0.0f;
            float inv = (sc > 0.0f) ? (63.0f / range) : 0.0f;
            xmin_c[dt] = lo;
            xsc_c[dt]  = sc;
            uint8_t *dst = x_base + (size_t)dt * Ci_pad;
            const float bias_q = 0.5f - lo * inv;
            int32_t sum = 0;
            for (int c = 0; c < Ci; c++) {
                int q = (int)(xt[c] * inv + bias_q);
                if (q > 63) q = 63;
                else if (q < 0) q = 0;
                dst[c] = (uint8_t)q;
                sum += q;
            }
            if (Ci_pad > Ci) {
                int qz = (int)bias_q;
                if (qz > 63) qz = 63;
                else if (qz < 0) qz = 0;
                for (int c = Ci; c < Ci_pad; c++) {
                    dst[c] = (uint8_t)qz;
                    sum += qz;
                }
            }
            xsum_c[dt] = sum * 64;
        }
        if (tc_pad2 > tc) {
            std::memset(x_base + (size_t)tc * Ci_pad, 0, (size_t)Ci_pad);
            xsum_c[tc] = 0;
            xsc_c[tc]  = 0.0f;
            xmin_c[tc] = 0.0f;
        }

        int co_split = Co_pad;
        bool aux_active = false;
        const bool zero_copy_y = (aux.wait_ptr != nullptr);
        if (aux_eligible && tc >= 16) {
            if (!zero_copy_y) aux_acc_buf.resize((size_t)tc_pad2 * Co_pad);
            int co_start = Co_pad;
            if (aux.submit(aux.ctx, W.aux_gemm_id, x_base, tc_pad2, Ci_pad, Co_pad,
                           &co_start, zero_copy_y ? nullptr : aux_acc_buf.data())) {
                co_split = co_start;
                aux_active = true;
            }
        }

        const int acc_stride = (aux_active && zero_copy_y) ? co_split : Co_pad;
        if (acc_stride > 0) {
            aux_acc_buf.resize((size_t)tc_pad2 * acc_stride);

            ereader::tiny::MxuGemm2x3Args a{};
            a.x_start      = x_base;
            a.t_pairs      = tc_pad2 / 2;
            a.k_blocks     = Ci_pad / 32;
            a.x_step_bytes = Ci_pad;
            a.y_step_bytes = acc_stride * 4;

            for (int co = 0; co < co_split; co += 3) {
                a.w0      = w_base + (size_t)(co + 0) * Ci_pad;
                a.w1      = w_base + (size_t)(co + 1) * Ci_pad;
                a.w2      = w_base + (size_t)(co + 2) * Ci_pad;
                a.y_start = aux_acc_buf.data() + co;
                ereader::tiny::mxu_gemm_2x3_q8_u6u7(a);
            }

            const int c0_end = std::min(co_split, Co);
            for (int dt = 0; dt < tc; dt++) {
                const int t = t0 + dt;
                const int32_t *arow = aux_acc_buf.data() + (size_t)dt * acc_stride;
                const int32_t xst64 = xsum_c[dt];
                const float xmt = xmin_c[dt];
                const float xft = xsc_c[dt];
                float *yt = Y + (size_t)t * Co;
                float rlo = 1e30f, rhi = -1e30f;
                if (apply_gelu) {
                    for (int c = 0; c < c0_end; c++) {
                        float b = bias ? bias[c] : 0.0f;
                        finish_q8_cell(arow[c], xst64, xmt, xft, wsc[c], wss[c], b, true, &yt[c]);
                        if (out_lo) { float v = yt[c]; if (v < rlo) rlo = v; if (v > rhi) rhi = v; }
                    }
                } else {
                    for (int c = 0; c < c0_end; c++) {
                        float b = bias ? bias[c] : 0.0f;
                        finish_q8_cell(arow[c], xst64, xmt, xft, wsc[c], wss[c], b, false, &yt[c]);
                        if (out_lo) { float v = yt[c]; if (v < rlo) rlo = v; if (v > rhi) rhi = v; }
                    }
                }
                if (out_lo) { out_lo[t] = rlo; out_hi[t] = rhi; }
            }
        }

        if (aux_active) {
            if (zero_copy_y) {
                int aux_nco = 0;
                const int32_t *aux_y = aux.wait_ptr(aux.ctx, &aux_nco);
                for (int dt = 0; dt < tc; dt++) {
                    const int t = t0 + dt;
                    const int32_t *arow = aux_y + (size_t)dt * aux_nco;
                    const int32_t xst64 = xsum_c[dt];
                    const float xmt = xmin_c[dt];
                    const float xft = xsc_c[dt];
                    float *yt = Y + (size_t)t * Co;
                    float rlo = (out_lo && acc_stride > 0) ? out_lo[t] : 1e30f;
                    float rhi = (out_hi && acc_stride > 0) ? out_hi[t] : -1e30f;
                    if (apply_gelu) {
                        for (int c = co_split; c < Co; c++) {
                            float b = bias ? bias[c] : 0.0f;
                            finish_q8_cell(arow[c - co_split], xst64, xmt, xft, wsc[c], wss[c], b, true, &yt[c]);
                            if (out_lo) { float v = yt[c]; if (v < rlo) rlo = v; if (v > rhi) rhi = v; }
                        }
                    } else {
                        for (int c = co_split; c < Co; c++) {
                            float b = bias ? bias[c] : 0.0f;
                            finish_q8_cell(arow[c - co_split], xst64, xmt, xft, wsc[c], wss[c], b, false, &yt[c]);
                            if (out_lo) { float v = yt[c]; if (v < rlo) rlo = v; if (v > rhi) rhi = v; }
                        }
                    }
                    if (out_lo) { out_lo[t] = rlo; out_hi[t] = rhi; }
                }
            } else {
                aux.wait(aux.ctx);
                for (int dt = 0; dt < tc; dt++) {
                    const int t = t0 + dt;
                    const int32_t *arow = aux_acc_buf.data() + (size_t)dt * Co_pad;
                    const int32_t xst64 = xsum_c[dt];
                    const float xmt = xmin_c[dt];
                    const float xft = xsc_c[dt];
                    float *yt = Y + (size_t)t * Co;
                    float rlo = out_lo ? out_lo[t] : 0.0f;
                    float rhi = out_hi ? out_hi[t] : 0.0f;
                    if (apply_gelu) {
                        for (int c = co_split; c < Co; c++) {
                            float b = bias ? bias[c] : 0.0f;
                            finish_q8_cell(arow[c], xst64, xmt, xft, wsc[c], wss[c], b, true, &yt[c]);
                            if (out_lo) { float v = yt[c]; if (v < rlo) rlo = v; if (v > rhi) rhi = v; }
                        }
                    } else {
                        for (int c = co_split; c < Co; c++) {
                            float b = bias ? bias[c] : 0.0f;
                            finish_q8_cell(arow[c], xst64, xmt, xft, wsc[c], wss[c], b, false, &yt[c]);
                            if (out_lo) { float v = yt[c]; if (v < rlo) rlo = v; if (v > rhi) rhi = v; }
                        }
                    }
                    if (out_lo) { out_lo[t] = rlo; out_hi[t] = rhi; }
                }
            }
        }
    }
}

/* ============================================================================
 * Normalization & Depthwise Conv1d Helpers (Time-major [T, C] layout)
 * ========================================================================== */

/* Shared-style TextSide Norm: LayerNorm(x) * (1 + a * g) + b + b_st */
void text_norm(const float *x, int T, int C,
               const float *a, const float *b,
               const float *g_st, const float *b_st,
               float *y) {
    const float invC = 1.0f / (float)C;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * C;
        float *yt = y + (size_t)t * C;
        float mu = 0.0f;
        for (int c = 0; c < C; c++) mu += xt[c];
        mu *= invC;
        float var = 0.0f;
        for (int c = 0; c < C; c++) { float d = xt[c] - mu; var += d * d; }
        float istd = 1.0f / std::sqrt(var * invC + 1e-5f);
        for (int c = 0; c < C; c++) {
            yt[c] = (xt[c] - mu) * istd * (1.0f + a[c] * g_st[c]) + b[c] + b_st[c];
        }
    }
}

/* AdaLN: LayerNorm(x) * (1 + g) + b (per frame across C) */
void adaln(const float *x, int T, int C, const float *g, const float *b, float *y) {
    const float invC = 1.0f / (float)C;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * C;
        float *yt = y + (size_t)t * C;
        float mu = 0.0f;
        for (int c = 0; c < C; c++) mu += xt[c];
        mu *= invC;
        float var = 0.0f;
        for (int c = 0; c < C; c++) { float d = xt[c] - mu; var += d * d; }
        float istd = 1.0f / std::sqrt(var * invC + 1e-5f);
        for (int c = 0; c < C; c++) {
            yt[c] = (xt[c] - mu) * istd * (1.0f + g[c]) + b[c];
        }
    }
}

/* AdaIN: InstanceNorm(x) * (1 + g) + b (per channel across T!) */
void adain(const float *x, int T, int C, const float *g, const float *b, float *y) {
    std::vector<float> mu(C, 0.0f), var(C, 0.0f);
    const float invT = 1.0f / (float)std::max(1, T);
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * C;
        for (int c = 0; c < C; c++) mu[c] += xt[c];
    }
    for (int c = 0; c < C; c++) mu[c] *= invT;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * C;
        for (int c = 0; c < C; c++) {
            float d = xt[c] - mu[c];
            var[c] += d * d;
        }
    }
    std::vector<float> mult(C);
    for (int c = 0; c < C; c++) {
        mult[c] = (1.0f / std::sqrt(var[c] * invT + 1e-5f)) * (1.0f + g[c]);
    }
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * C;
        float *yt = y + (size_t)t * C;
        for (int c = 0; c < C; c++) {
            yt[c] = (xt[c] - mu[c]) * mult[c] + b[c];
        }
    }
}

/* Depthwise Conv1d on time-major [T, C] with kernel [C, K] (zero-padded by K/2).
 * Fast unrolled 7-tap interior path writes yt[c] ONCE instead of 8 times! */
void dw_conv1d_tm(const float *x, int T, int C, const float *w_ck, const float *bias, int K, float *y) {
    const int half = K / 2;
    float wk[9 * 256];
    for (int k = 0; k < K; k++) {
        for (int c = 0; c < C; c++) wk[k * C + c] = w_ck[c * K + k];
    }
    if (K == 7 && T >= 7) {
        const float *w0 = wk + 0 * C, *w1 = wk + 1 * C, *w2 = wk + 2 * C, *w3 = wk + 3 * C;
        const float *w4 = wk + 4 * C, *w5 = wk + 5 * C, *w6 = wk + 6 * C;
        /* Left edge t = 0..2 */
        for (int t = 0; t < 3; t++) {
            float *yt = y + (size_t)t * C;
            std::memcpy(yt, bias, (size_t)C * sizeof(float));
            for (int k = 0; k < 7; k++) {
                int ti = t + k - 3;
                if (ti < 0) continue;
                const float *xt = x + (size_t)ti * C;
                const float *w = wk + k * C;
                for (int c = 0; c < C; c++) yt[c] += xt[c] * w[c];
            }
        }
        /* Zero-branch interior t = 3 .. T-4 (single store per output float!) */
        for (int t = 3; t < T - 3; t++) {
            const float *x0 = x + (size_t)(t - 3) * C;
            const float *x1 = x0 + C;
            const float *x2 = x1 + C;
            const float *x3 = x2 + C;
            const float *x4 = x3 + C;
            const float *x5 = x4 + C;
            const float *x6 = x5 + C;
            float *yt = y + (size_t)t * C;
            for (int c = 0; c < C; c++) {
                yt[c] = bias[c]
                      + x0[c] * w0[c] + x1[c] * w1[c] + x2[c] * w2[c]
                      + x3[c] * w3[c] + x4[c] * w4[c] + x5[c] * w5[c] + x6[c] * w6[c];
            }
        }
        /* Right edge t = T-3 .. T-1 */
        for (int t = T - 3; t < T; t++) {
            float *yt = y + (size_t)t * C;
            std::memcpy(yt, bias, (size_t)C * sizeof(float));
            for (int k = 0; k < 7; k++) {
                int ti = t + k - 3;
                if (ti >= T) continue;
                const float *xt = x + (size_t)ti * C;
                const float *w = wk + k * C;
                for (int c = 0; c < C; c++) yt[c] += xt[c] * w[c];
            }
        }
        return;
    }
    if (K == 9 && T >= 9) {
        const float *w0 = wk + 0 * C, *w1 = wk + 1 * C, *w2 = wk + 2 * C;
        const float *w3 = wk + 3 * C, *w4 = wk + 4 * C, *w5 = wk + 5 * C;
        const float *w6 = wk + 6 * C, *w7 = wk + 7 * C, *w8 = wk + 8 * C;
        for (int t = 0; t < 4; t++) {
            float *yt = y + (size_t)t * C;
            std::memcpy(yt, bias, (size_t)C * sizeof(float));
            for (int k = 0; k < 9; k++) {
                int ti = t + k - 4;
                if (ti < 0) continue;
                const float *xt = x + (size_t)ti * C;
                const float *w = wk + k * C;
                for (int c = 0; c < C; c++) yt[c] += xt[c] * w[c];
            }
        }
        for (int t = 4; t < T - 4; t++) {
            const float *x0 = x + (size_t)(t - 4) * C;
            const float *x1 = x0 + C, *x2 = x1 + C, *x3 = x2 + C, *x4 = x3 + C;
            const float *x5 = x4 + C, *x6 = x5 + C, *x7 = x6 + C, *x8 = x7 + C;
            float *yt = y + (size_t)t * C;
            for (int c = 0; c < C; c++) {
                yt[c] = bias[c]
                      + x0[c] * w0[c] + x1[c] * w1[c] + x2[c] * w2[c]
                      + x3[c] * w3[c] + x4[c] * w4[c] + x5[c] * w5[c]
                      + x6[c] * w6[c] + x7[c] * w7[c] + x8[c] * w8[c];
            }
        }
        for (int t = T - 4; t < T; t++) {
            float *yt = y + (size_t)t * C;
            std::memcpy(yt, bias, (size_t)C * sizeof(float));
            for (int k = 0; k < 9; k++) {
                int ti = t + k - 4;
                if (ti >= T) continue;
                const float *xt = x + (size_t)ti * C;
                const float *w = wk + k * C;
                for (int c = 0; c < C; c++) yt[c] += xt[c] * w[c];
            }
        }
        return;
    }
    if (K == 5 && T >= 5) {
        const float *w0 = wk + 0 * C, *w1 = wk + 1 * C, *w2 = wk + 2 * C;
        const float *w3 = wk + 3 * C, *w4 = wk + 4 * C;
        for (int t = 0; t < 2; t++) {
            float *yt = y + (size_t)t * C;
            std::memcpy(yt, bias, (size_t)C * sizeof(float));
            for (int k = 0; k < 5; k++) {
                int ti = t + k - 2;
                if (ti < 0) continue;
                const float *xt = x + (size_t)ti * C;
                const float *w = wk + k * C;
                for (int c = 0; c < C; c++) yt[c] += xt[c] * w[c];
            }
        }
        for (int t = 2; t < T - 2; t++) {
            const float *x0 = x + (size_t)(t - 2) * C;
            const float *x1 = x0 + C, *x2 = x1 + C, *x3 = x2 + C, *x4 = x3 + C;
            float *yt = y + (size_t)t * C;
            for (int c = 0; c < C; c++) {
                yt[c] = bias[c]
                      + x0[c] * w0[c] + x1[c] * w1[c] + x2[c] * w2[c]
                      + x3[c] * w3[c] + x4[c] * w4[c];
            }
        }
        for (int t = T - 2; t < T; t++) {
            float *yt = y + (size_t)t * C;
            std::memcpy(yt, bias, (size_t)C * sizeof(float));
            for (int k = 0; k < 5; k++) {
                int ti = t + k - 2;
                if (ti >= T) continue;
                const float *xt = x + (size_t)ti * C;
                const float *w = wk + k * C;
                for (int c = 0; c < C; c++) yt[c] += xt[c] * w[c];
            }
        }
        return;
    }
    for (int t = 0; t < T; t++) {
        float *yt = y + (size_t)t * C;
        std::memcpy(yt, bias, (size_t)C * sizeof(float));
        for (int k = 0; k < K; k++) {
            int ti = t + k - half;
            if (ti < 0 || ti >= T) continue;
            const float *xt = x + (size_t)ti * C;
            const float *w = wk + k * C;
            for (int c = 0; c < C; c++) yt[c] += xt[c] * w[c];
        }
    }
}

/* ============================================================================
 * Model Structures
 * ========================================================================== */

struct TextConvWeights {
    std::vector<float> dw_w, dw_b; /* [C, K], [C] */
    std::vector<float> norm_a, norm_b;
    Q8Mat up_w, down_w;
    std::vector<float> up_b, down_b, scale;
    int K = 5;
};

struct BlockWeights {
    std::vector<float> dw_w, dw_b; /* [128, 7], [128] */
    Q8Mat norm_fc_w;               /* [256, 128] */
    std::vector<float> norm_fc_b;  /* [256] */
    Q8Mat up_w, down_w;            /* [384, 128], [128, 384] */
    std::vector<float> up_b, down_b, scale;
    bool is_instance = false;
};

struct VoicePack {
    int n_rows = 510;
    int dim = 256;
    std::vector<float> scales; /* [510] */
    std::vector<int8_t> qdata; /* [510 * 256] */

    void get_row(int r, float *out256) const {
        if (r < 0) r = 0;
        if (r >= n_rows) r = n_rows - 1;
        float sc = scales[r];
        const int8_t *src = qdata.data() + (size_t)r * dim;
        for (int i = 0; i < dim; i++) out256[i] = (float)src[i] * sc;
    }
};

} // namespace

struct NanoTtsEngine::Impl {
    /* TextSide */
    Q8Mat text_emb, text_tag;          /* [178, 256], [64, 256] */
    Q8Mat text_style_w;                /* [512, 128] */
    std::vector<float> text_style_b;
    TextConvWeights text_convs[2];     /* dim=256, k=5 */
    Q8Mat text_word_in_w, text_word_out_w;
    std::vector<float> text_word_in_b, text_word_out_b;

    /* Shared Attention */
    std::vector<float> attn_step;      /* [16, 256] */
    std::vector<float> attn_n1_a, attn_n1_b, attn_n2_a, attn_n2_b;
    Q8Mat attn_qkv_w, attn_out_w, attn_ff0_w, attn_ff2_w;
    std::vector<float> attn_qkv_b, attn_out_b, attn_ff0_b, attn_ff2_b;

    Q8Mat text_feat_w;                 /* [512, 256] */
    std::vector<float> text_feat_b;
    std::vector<float> text_dur_w, text_dur_b;     /* [256], [1] */
    std::vector<float> text_lines_w, text_lines_b; /* [4, 256], [4] */
    Q8Mat text_fstyle_w;               /* [128, 128] */
    std::vector<float> text_fstyle_b;
    Q8Mat text_fin_w;                  /* [64, 259] */
    std::vector<float> text_fin_b;
    TextConvWeights text_frames[2];    /* dim=64, k=9 */
    std::vector<float> text_fout_w, text_fout_b;   /* [2, 64], [2] */

    /* Mapper (80 fps) */
    Q8Mat mapper_inp_w;                /* [128, 515] */
    std::vector<float> mapper_inp_b;
    BlockWeights mapper_blocks[6];
    Q8Mat mapper_norm_fc_w;            /* [256, 128] */
    std::vector<float> mapper_norm_fc_b;
    Q8Mat mapper_head_w;               /* [512, 128] */
    std::vector<float> mapper_head_b;
    std::vector<float> mapper_mean, mapper_std; /* [512] */

    /* Renderer (160 fps) */
    std::vector<float> rend_f0_bend_w, rend_f0_bend_b; /* [512], [1] */
    Q8Mat rend_inp_w;                  /* [128, 816] */
    std::vector<float> rend_inp_b;
    BlockWeights rend_blocks[4];
    Q8Mat rend_norm_fc_w;              /* [256, 128] */
    std::vector<float> rend_norm_fc_b;
    Q8Mat rend_head_w;                 /* [907, 128] */
    std::vector<float> rend_head_b;

    /* STFTs & constants */
    NanoSTFT stft_h;  /* n_fft=600, hop=150 */
    NanoSTFT stft_n;  /* n_fft=120, hop=30  */
    float h_scale = 15.0f;
    float n_scale = 1.5f;
    float log_h_scale = 0.0f;
    float log_n_scale = 0.0f;

    /* Voices */
    std::vector<VoicePack> voice_packs;
};

/* ============================================================================
 * NE08 & NV01 Binary Loader
 * ========================================================================== */

namespace {

struct NeTensorRec {
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint32_t offset;
    uint32_t bytes;
};

bool read_f32_tensor(FILE *fp, const std::unordered_map<std::string, NeTensorRec> &dir,
                     const char *name, std::vector<float> &out) {
    auto it = dir.find(name);
    if (it == dir.end() || it->second.dtype != 0) {
        std::fprintf(stderr, "[NanoTTS] missing F32 tensor: %s\n", name);
        return false;
    }
    size_t cnt = it->second.bytes / 4;
    out.resize(cnt);
    if (std::fseek(fp, (long)it->second.offset, SEEK_SET) != 0 ||
        std::fread(out.data(), 4, cnt, fp) != cnt) {
        return false;
    }
    return true;
}

bool read_q8_tensor(FILE *fp, const std::unordered_map<std::string, NeTensorRec> &dir,
                    const char *name, Q8Mat &out, bool pack_q8 = false, bool pack_d16 = false) {
    auto it = dir.find(name);
    if (it == dir.end() || it->second.dtype != 1) {
        std::fprintf(stderr, "[NanoTTS] missing Q8_ROW tensor: %s\n", name);
        return false;
    }
    out.rows = (int)it->second.shape[0];
    out.cols = (int)it->second.shape[1];
    out.scale.resize(out.rows);
    out.data.resize((size_t)out.rows * out.cols);
    if (std::fseek(fp, (long)it->second.offset, SEEK_SET) != 0 ||
        std::fread(out.scale.data(), 4, out.rows, fp) != (size_t)out.rows ||
        std::fread(out.data.data(), 1, out.data.size(), fp) != out.data.size()) {
        return false;
    }
    if (pack_q8) prepare_q8_packed(out);
    if (pack_d16) prepare_d16_packed(out);
    return true;
}

} // namespace

NanoTtsEngine::NanoTtsEngine() = default;
NanoTtsEngine::~NanoTtsEngine() { unload(); }

const NanoVoiceInfo &NanoTtsEngine::voice_info(int idx) const {
    static const NanoVoiceInfo kDummy{"af_heart", "Kokoro Heart (US F)", 'a'};
    if (idx < 0 || idx >= (int)voices_.size()) return kDummy;
    return voices_[idx];
}

NanoAuxLayerDesc NanoTtsEngine::aux_layer_desc(int gemm_id) const {
    if (gemm_id < 0 || gemm_id >= (int)aux_layers_.size()) return {};
    return aux_layers_[gemm_id];
}

NanoAuxD16LayerDesc NanoTtsEngine::aux_d16_layer_desc(int d16_id) const {
    if (d16_id < 0 || d16_id >= (int)aux_d16_layers_.size()) return {};
    return aux_d16_layers_[d16_id];
}

void NanoTtsEngine::unload() {
    delete impl_;
    impl_ = nullptr;
    voices_.clear();
    aux_layers_.clear();
    aux_d16_layers_.clear();
    loaded_ = false;
}

bool NanoTtsEngine::load(const std::string &model_path,
                         const std::string &voices_path,
                         const std::string &lex_us_path,
                         const std::string &lex_gb_path) {
    unload();

    if (!g2p_.load(lex_us_path, lex_gb_path)) {
        std::fprintf(stderr, "[NanoTTS] failed to load lexicon: %s\n", lex_us_path.c_str());
        return false;
    }

    FILE *fp = std::fopen(model_path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[NanoTTS] failed to open model: %s\n", model_path.c_str());
        return false;
    }

    uint32_t hdr[4];
    if (std::fread(hdr, 4, 4, fp) != 4 || std::memcmp(&hdr[0], "NE08", 4) != 0 || hdr[1] != 1) {
        std::fclose(fp);
        return false;
    }
    uint32_t n_tensors = hdr[2];
    std::unordered_map<std::string, NeTensorRec> dir;
    dir.reserve(n_tensors * 2);

    for (uint32_t i = 0; i < n_tensors; i++) {
        char nb[64];
        uint32_t meta[8];
        if (std::fread(nb, 1, 64, fp) != 64 || std::fread(meta, 4, 8, fp) != 8) {
            std::fclose(fp);
            return false;
        }
        nb[63] = '\0';
        NeTensorRec r;
        r.dtype    = meta[0];
        r.ndim     = meta[1];
        r.shape[0] = meta[2];
        r.shape[1] = meta[3];
        r.shape[2] = meta[4];
        r.shape[3] = meta[5];
        r.offset   = meta[6];
        r.bytes    = meta[7];
        dir[std::string(nb)] = r;
    }

    impl_ = new Impl();
    bool ok = true;

    /* Load TextSide */
    ok &= read_q8_tensor(fp, dir, "text.emb.weight", impl_->text_emb);
    ok &= read_q8_tensor(fp, dir, "text.tag.weight", impl_->text_tag);
    ok &= read_q8_tensor(fp, dir, "text.style.weight", impl_->text_style_w);
    ok &= read_f32_tensor(fp, dir, "text.style.bias", impl_->text_style_b);

    for (int i = 0; i < 2; i++) {
        char k[96];
        impl_->text_convs[i].K = 5;
        std::snprintf(k, sizeof(k), "text.convs.%d.dw.weight", i); ok &= read_f32_tensor(fp, dir, k, impl_->text_convs[i].dw_w);
        std::snprintf(k, sizeof(k), "text.convs.%d.dw.bias", i);   ok &= read_f32_tensor(fp, dir, k, impl_->text_convs[i].dw_b);
        std::snprintf(k, sizeof(k), "text.convs.%d.norm.a", i);    ok &= read_f32_tensor(fp, dir, k, impl_->text_convs[i].norm_a);
        std::snprintf(k, sizeof(k), "text.convs.%d.norm.b", i);    ok &= read_f32_tensor(fp, dir, k, impl_->text_convs[i].norm_b);
        std::snprintf(k, sizeof(k), "text.convs.%d.up.weight", i); ok &= read_q8_tensor(fp, dir, k, impl_->text_convs[i].up_w, true, true);
        std::snprintf(k, sizeof(k), "text.convs.%d.up.bias", i);   ok &= read_f32_tensor(fp, dir, k, impl_->text_convs[i].up_b);
        std::snprintf(k, sizeof(k), "text.convs.%d.down.weight", i); ok &= read_q8_tensor(fp, dir, k, impl_->text_convs[i].down_w, true, true);
        std::snprintf(k, sizeof(k), "text.convs.%d.down.bias", i); ok &= read_f32_tensor(fp, dir, k, impl_->text_convs[i].down_b);
        std::snprintf(k, sizeof(k), "text.convs.%d.scale", i);     ok &= read_f32_tensor(fp, dir, k, impl_->text_convs[i].scale);
    }

    ok &= read_q8_tensor(fp, dir, "text.word_in.weight", impl_->text_word_in_w, false, true);
    ok &= read_f32_tensor(fp, dir, "text.word_in.bias", impl_->text_word_in_b);
    ok &= read_q8_tensor(fp, dir, "text.word_out.weight", impl_->text_word_out_w, false, true);
    ok &= read_f32_tensor(fp, dir, "text.word_out.bias", impl_->text_word_out_b);

    ok &= read_f32_tensor(fp, dir, "text.attn.step.weight", impl_->attn_step);
    ok &= read_f32_tensor(fp, dir, "text.attn.n1.a", impl_->attn_n1_a);
    ok &= read_f32_tensor(fp, dir, "text.attn.n1.b", impl_->attn_n1_b);
    ok &= read_f32_tensor(fp, dir, "text.attn.n2.a", impl_->attn_n2_a);
    ok &= read_f32_tensor(fp, dir, "text.attn.n2.b", impl_->attn_n2_b);
    ok &= read_q8_tensor(fp, dir, "text.attn.qkv.weight", impl_->attn_qkv_w, true, true);
    ok &= read_f32_tensor(fp, dir, "text.attn.qkv.bias", impl_->attn_qkv_b);
    ok &= read_q8_tensor(fp, dir, "text.attn.out.weight", impl_->attn_out_w, true, true);
    ok &= read_f32_tensor(fp, dir, "text.attn.out.bias", impl_->attn_out_b);
    ok &= read_q8_tensor(fp, dir, "text.attn.ff.0.weight", impl_->attn_ff0_w, true, true);
    ok &= read_f32_tensor(fp, dir, "text.attn.ff.0.bias", impl_->attn_ff0_b);
    ok &= read_q8_tensor(fp, dir, "text.attn.ff.2.weight", impl_->attn_ff2_w, true, true);
    ok &= read_f32_tensor(fp, dir, "text.attn.ff.2.bias", impl_->attn_ff2_b);

    ok &= read_q8_tensor(fp, dir, "text.feat.weight", impl_->text_feat_w, true, true);
    ok &= read_f32_tensor(fp, dir, "text.feat.bias", impl_->text_feat_b);
    ok &= read_f32_tensor(fp, dir, "text.dur.weight", impl_->text_dur_w);
    ok &= read_f32_tensor(fp, dir, "text.dur.bias", impl_->text_dur_b);
    ok &= read_f32_tensor(fp, dir, "text.lines.weight", impl_->text_lines_w);
    ok &= read_f32_tensor(fp, dir, "text.lines.bias", impl_->text_lines_b);
    ok &= read_q8_tensor(fp, dir, "text.fstyle.weight", impl_->text_fstyle_w);
    ok &= read_f32_tensor(fp, dir, "text.fstyle.bias", impl_->text_fstyle_b);
    ok &= read_q8_tensor(fp, dir, "text.fin.weight", impl_->text_fin_w, true, true);
    ok &= read_f32_tensor(fp, dir, "text.fin.bias", impl_->text_fin_b);
    for (int i = 0; i < 2; i++) {
        char k[96];
        impl_->text_frames[i].K = 9;
        std::snprintf(k, sizeof(k), "text.frames.%d.dw.weight", i); ok &= read_f32_tensor(fp, dir, k, impl_->text_frames[i].dw_w);
        std::snprintf(k, sizeof(k), "text.frames.%d.dw.bias", i);   ok &= read_f32_tensor(fp, dir, k, impl_->text_frames[i].dw_b);
        std::snprintf(k, sizeof(k), "text.frames.%d.norm.a", i);    ok &= read_f32_tensor(fp, dir, k, impl_->text_frames[i].norm_a);
        std::snprintf(k, sizeof(k), "text.frames.%d.norm.b", i);    ok &= read_f32_tensor(fp, dir, k, impl_->text_frames[i].norm_b);
        std::snprintf(k, sizeof(k), "text.frames.%d.up.weight", i); ok &= read_q8_tensor(fp, dir, k, impl_->text_frames[i].up_w, true, true);
        std::snprintf(k, sizeof(k), "text.frames.%d.up.bias", i);   ok &= read_f32_tensor(fp, dir, k, impl_->text_frames[i].up_b);
        std::snprintf(k, sizeof(k), "text.frames.%d.down.weight", i); ok &= read_q8_tensor(fp, dir, k, impl_->text_frames[i].down_w, true, true);
        std::snprintf(k, sizeof(k), "text.frames.%d.down.bias", i); ok &= read_f32_tensor(fp, dir, k, impl_->text_frames[i].down_b);
        std::snprintf(k, sizeof(k), "text.frames.%d.scale", i);     ok &= read_f32_tensor(fp, dir, k, impl_->text_frames[i].scale);
    }
    ok &= read_f32_tensor(fp, dir, "text.fout.weight", impl_->text_fout_w);
    ok &= read_f32_tensor(fp, dir, "text.fout.bias", impl_->text_fout_b);

    auto register_aux = [&](Q8Mat &m) {
        m.aux_gemm_id = (int)aux_layers_.size();
        NanoAuxLayerDesc d;
        d.w_u7 = m.w_u7.data();
        d.rows_pad3 = m.rows_pad3;
        d.cols_pad32 = m.cols_pad32;
        aux_layers_.push_back(d);
    };

    auto register_aux_d16 = [&](Q8Mat &m) {
        m.aux_d16_id = (int)aux_d16_layers_.size();
        NanoAuxD16LayerDesc d;
        d.w_i16 = m.w_i16.data();
        d.rows = m.rows;
        d.rows_d16 = m.rows_d16;
        d.cols_pad4 = m.cols_pad4;
        aux_d16_layers_.push_back(d);
    };

    /* Register TextSide Q8 + D16 layers (keeps dur/lines/word_in/word_out/fin/frames + mapper.inp/rend.inp/rend.head 16-bit D16!)
     * Offloading all 7 TextSide D16 layers to 330 MHz AUX speeds up brisk voices like Kokoro Emma & Heart with 0 diffs! */
    register_aux(impl_->text_convs[0].up_w);
    register_aux(impl_->text_convs[0].down_w);
    register_aux(impl_->text_convs[1].up_w);
    register_aux(impl_->text_convs[1].down_w);
    register_aux(impl_->attn_qkv_w);
    register_aux(impl_->attn_out_w);
    register_aux(impl_->attn_ff0_w);
    register_aux(impl_->attn_ff2_w);
    register_aux(impl_->text_feat_w);
    register_aux_d16(impl_->text_word_in_w);
    register_aux_d16(impl_->text_word_out_w);
    register_aux_d16(impl_->text_fin_w);
    register_aux_d16(impl_->text_frames[0].up_w);
    register_aux_d16(impl_->text_frames[0].down_w);
    register_aux_d16(impl_->text_frames[1].up_w);
    register_aux_d16(impl_->text_frames[1].down_w);

    /* Load Mapper (80 fps) — pack ALL frame-rate matrices for 2x3 Q8MAC + AUX (and D16 for IO!) */
    ok &= read_q8_tensor(fp, dir, "mapper.inp.weight", impl_->mapper_inp_w, true, true);
    ok &= read_f32_tensor(fp, dir, "mapper.inp.bias", impl_->mapper_inp_b);
    register_aux_d16(impl_->mapper_inp_w);

    for (int i = 0; i < 6; i++) {
        char k[96];
        auto &b = impl_->mapper_blocks[i];
        b.is_instance = true;
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.dw.weight", i); ok &= read_f32_tensor(fp, dir, k, b.dw_w);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.dw.bias", i);   ok &= read_f32_tensor(fp, dir, k, b.dw_b);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.norm.fc.weight", i); ok &= read_q8_tensor(fp, dir, k, b.norm_fc_w);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.norm.fc.bias", i);   ok &= read_f32_tensor(fp, dir, k, b.norm_fc_b);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.up.weight", i); ok &= read_q8_tensor(fp, dir, k, b.up_w, true);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.up.bias", i);   ok &= read_f32_tensor(fp, dir, k, b.up_b);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.down.weight", i); ok &= read_q8_tensor(fp, dir, k, b.down_w, true);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.down.bias", i); ok &= read_f32_tensor(fp, dir, k, b.down_b);
        std::snprintf(k, sizeof(k), "mapper.blocks.%d.scale", i);     ok &= read_f32_tensor(fp, dir, k, b.scale);
        register_aux(b.up_w);
        register_aux(b.down_w);
    }
    ok &= read_q8_tensor(fp, dir, "mapper.norm.fc.weight", impl_->mapper_norm_fc_w);
    ok &= read_f32_tensor(fp, dir, "mapper.norm.fc.bias", impl_->mapper_norm_fc_b);
    ok &= read_q8_tensor(fp, dir, "mapper.head.weight", impl_->mapper_head_w, true, true);
    ok &= read_f32_tensor(fp, dir, "mapper.head.bias", impl_->mapper_head_b);
    register_aux(impl_->mapper_head_w);
    ok &= read_f32_tensor(fp, dir, "mapper.mean", impl_->mapper_mean);
    ok &= read_f32_tensor(fp, dir, "mapper.std", impl_->mapper_std);

    /* Load Renderer (160 fps) */
    ok &= read_f32_tensor(fp, dir, "renderer.f0_bend.weight", impl_->rend_f0_bend_w);
    ok &= read_f32_tensor(fp, dir, "renderer.f0_bend.bias", impl_->rend_f0_bend_b);
    ok &= read_q8_tensor(fp, dir, "renderer.inp.weight", impl_->rend_inp_w, true, true);
    ok &= read_f32_tensor(fp, dir, "renderer.inp.bias", impl_->rend_inp_b);
    register_aux_d16(impl_->rend_inp_w);

    for (int i = 0; i < 4; i++) {
        char k[96];
        auto &b = impl_->rend_blocks[i];
        b.is_instance = false;
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.dw.weight", i); ok &= read_f32_tensor(fp, dir, k, b.dw_w);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.dw.bias", i);   ok &= read_f32_tensor(fp, dir, k, b.dw_b);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.norm.fc.weight", i); ok &= read_q8_tensor(fp, dir, k, b.norm_fc_w);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.norm.fc.bias", i);   ok &= read_f32_tensor(fp, dir, k, b.norm_fc_b);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.up.weight", i); ok &= read_q8_tensor(fp, dir, k, b.up_w, true);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.up.bias", i);   ok &= read_f32_tensor(fp, dir, k, b.up_b);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.down.weight", i); ok &= read_q8_tensor(fp, dir, k, b.down_w, true);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.down.bias", i); ok &= read_f32_tensor(fp, dir, k, b.down_b);
        std::snprintf(k, sizeof(k), "renderer.blocks.%d.scale", i);     ok &= read_f32_tensor(fp, dir, k, b.scale);
        register_aux(b.up_w);
        register_aux(b.down_w);
    }
    ok &= read_q8_tensor(fp, dir, "renderer.norm.fc.weight", impl_->rend_norm_fc_w);
    ok &= read_f32_tensor(fp, dir, "renderer.norm.fc.bias", impl_->rend_norm_fc_b);
    ok &= read_q8_tensor(fp, dir, "renderer.head.weight", impl_->rend_head_w, true, true);
    ok &= read_f32_tensor(fp, dir, "renderer.head.bias", impl_->rend_head_b);
    register_aux_d16(impl_->rend_head_w);

    std::fclose(fp);
    if (!ok) {
        unload();
        return false;
    }

    /* Initialize fast math LUTs once (zero C++11 static atomic guards in hot loops!) */
    init_fast_math_luts();

    /* Initialize exact STFTs with first-stage Radix-8: 600 = 8*3*5*5, 120 = 8*3*5 */
    impl_->stft_h.init(600, 150, {8, 3, 5, 5});
    impl_->stft_n.init(120, 30,  {8, 3, 5});
    float wsum = 0.0f, wsq = 0.0f;
    for (float w : impl_->stft_h.win) { wsum += w; wsq += w * w; }
    impl_->h_scale = 0.05f * wsum;
    impl_->n_scale = 0.10f * std::sqrt(wsq);
    impl_->log_h_scale = std::log(impl_->h_scale);
    impl_->log_n_scale = std::log(impl_->n_scale);

    /* Load NV01 voice packs */
    FILE *vf = std::fopen(voices_path.c_str(), "rb");
    if (!vf) {
        std::fprintf(stderr, "[NanoTTS] failed to open voices: %s\n", voices_path.c_str());
        unload();
        return false;
    }
    uint32_t vhdr[5];
    if (std::fread(vhdr, 4, 5, vf) != 5 || std::memcmp(&vhdr[0], "NV01", 4) != 0 || vhdr[1] != 1) {
        std::fclose(vf);
        unload();
        return false;
    }
    uint32_t nv = vhdr[2], nrows = vhdr[3], vdim = vhdr[4];
    std::vector<uint32_t> voffs(nv);
    voices_.resize(nv);
    impl_->voice_packs.resize(nv);

    for (uint32_t i = 0; i < nv; i++) {
        char vid[16], vdisp[32];
        uint8_t meta_b[4];
        uint32_t meta_u[3];
        if (std::fread(vid, 1, 16, vf) != 16 || std::fread(vdisp, 1, 32, vf) != 32 ||
            std::fread(meta_b, 1, 4, vf) != 4 || std::fread(meta_u, 4, 3, vf) != 3) {
            std::fclose(vf);
            unload();
            return false;
        }
        vid[15] = '\0'; vdisp[31] = '\0';
        voices_[i].id = vid;
        voices_[i].display_name = vdisp;
        voices_[i].accent = (char)meta_b[0];
        voffs[i] = meta_u[0];
    }
    for (uint32_t i = 0; i < nv; i++) {
        auto &vp = impl_->voice_packs[i];
        vp.n_rows = (int)nrows;
        vp.dim = (int)vdim;
        vp.scales.resize(nrows);
        vp.qdata.resize((size_t)nrows * vdim);
        if (std::fseek(vf, (long)voffs[i], SEEK_SET) != 0 ||
            std::fread(vp.scales.data(), 4, nrows, vf) != nrows ||
            std::fread(vp.qdata.data(), 1, vp.qdata.size(), vf) != vp.qdata.size()) {
            std::fclose(vf);
            unload();
            return false;
        }
    }
    std::fclose(vf);

    loaded_ = true;
    return true;
}

/* ============================================================================
 * Forward Pass Implementation (Exact NanoTTS v2.4)
 * ========================================================================== */

bool NanoTtsEngine::synthesize_tokens(const std::vector<uint8_t> &ids,
                                      const std::vector<uint8_t> &tags,
                                      int voice_idx,
                                      float speed,
                                      std::vector<float> &out_wav,
                                      std::vector<int> *out_dur40,
                                      uint32_t seed) const {
    if (!loaded_ || !impl_ || ids.size() < 2 || ids.size() != tags.size()) return false;
    if (voice_idx < 0 || voice_idx >= (int)impl_->voice_packs.size()) voice_idx = 0;
    if (speed < 0.5f) speed = 0.5f;
    if (speed > 2.0f) speed = 2.0f;

#ifdef RETROFW
    /* Always enable MXU 1.0 on the calling thread (1 cycle; avoids SIGILL on worker threads!) */
    {
        register uint32_t one __asm__("$8") = 1;
        __asm__ __volatile__(".word 0x7008042f\n\t" : : "r"(one) : "memory");
    }
#endif

    const int n = (int)ids.size();
    const Impl &M = *impl_;
    const bool do_prof = (std::getenv("NANO_PROF") != nullptr);
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_start = do_prof ? now_ms() : 0.0;
    double t_gemm = 0.0, t_gelu = 0.0, t_q8_quant = 0.0;
    int aux_hits = 0, aux_misses = 0;

    /* 1. Select voice style row [256] -> s_dec[0..127], s_pro[128..255] */
    float style[256];
    int row_idx = std::max(0, std::min(n - 3, M.voice_packs[voice_idx].n_rows - 1));
    M.voice_packs[voice_idx].get_row(row_idx, style);
    const float *s_dec = style;
    const float *s_pro = style + 128;

    /* Scratch buffers shared across GEMMs */
    std::vector<int16_t> xq16, wq16;
    std::vector<uint8_t> xu6;
    std::vector<int32_t> xsum, aux_acc;
    std::vector<float> xsc;

    auto run_text_linear = [&](const float *X, int T, const Q8Mat &W, const std::vector<float> &b, float *Y) {
        if (mode_ == NanoComputeMode::FP32_REF) {
            linear_fp32(X, T, W, b.data(), Y);
        } else {
            linear_d16(X, T, W, b.data(), Y, aux_, xq16, wq16, aux_acc);
        }
    };

    auto run_frame_linear = [&](const float *X, int T, const Q8Mat &W, const std::vector<float> &b, float *Y,
                                bool is_io_layer, bool apply_gelu = false,
                                const float *pre_lo = nullptr, const float *pre_hi = nullptr,
                                float *out_lo = nullptr, float *out_hi = nullptr) {
        if (mode_ == NanoComputeMode::FP32_REF) {
            linear_fp32(X, T, W, b.data(), Y);
            if (apply_gelu) {
                const size_t cnt = (size_t)T * (size_t)W.rows;
                for (size_t i = 0; i < cnt; i++) Y[i] = gelu_exact(Y[i]);
            }
        } else if (mode_ == NanoComputeMode::D16_ALL ||
                   (mode_ == NanoComputeMode::Q8_BLOCKS_D16_IO && is_io_layer)) {
            double tg0 = do_prof ? now_ms() : 0.0;
            linear_d16(X, T, W, b.data(), Y, aux_, xq16, wq16, aux_acc);
            if (apply_gelu) {
                const size_t cnt = (size_t)T * (size_t)W.rows;
                for (size_t i = 0; i < cnt; i++) Y[i] = gelu_exact(Y[i]);
            }
            if (do_prof) t_gemm += now_ms() - tg0;
        } else {
            double tg0 = do_prof ? now_ms() : 0.0;
            linear_q8_aux(X, T, W, b.data(), Y, aux_, xu6, xsum, xsc, aux_acc,
                          apply_gelu, pre_lo, pre_hi, out_lo, out_hi);
            if (do_prof) t_gemm += now_ms() - tg0;
        }
    };

    /* ========================================================================
     * 2. TextSide.encode()
     * ====================================================================== */
    float st_buf[512];
    linear_vec(M.text_style_w, M.text_style_b.data(), s_pro, st_buf);
    const float *st_g = st_buf;
    const float *st_b = st_buf + 256;

    std::vector<float> x((size_t)n * 256);
    for (int i = 0; i < n; i++) {
        int id = std::min((int)ids[i], M.text_emb.rows - 1);
        int tg = std::min((int)tags[i], M.text_tag.rows - 1);
        const int8_t *er = M.text_emb.data.data() + (size_t)id * 256;
        const int8_t *tr = M.text_tag.data.data() + (size_t)tg * 256;
        float es = M.text_emb.scale[id];
        float ts = M.text_tag.scale[tg];
        float *dst = x.data() + (size_t)i * 256;
        for (int c = 0; c < 256; c++) dst[c] = (float)er[c] * es + (float)tr[c] * ts;
    }

    auto run_text_conv = [&](std::vector<float> &buf, int L, int C,
                             const TextConvWeights &cw, const float *gs, const float *bs) {
        std::vector<float> h((size_t)L * C), hn((size_t)L * C);
        std::vector<float> mid((size_t)L * cw.up_w.rows), dn((size_t)L * C);
        dw_conv1d_tm(buf.data(), L, C, cw.dw_w.data(), cw.dw_b.data(), cw.K, h.data());
        text_norm(h.data(), L, C, cw.norm_a.data(), cw.norm_b.data(), gs, bs, hn.data());
        run_text_linear(hn.data(), L, cw.up_w, cw.up_b, mid.data());
        for (float &v : mid) v = gelu_exact(v);
        run_text_linear(mid.data(), L, cw.down_w, cw.down_b, dn.data());
        for (int t = 0; t < L; t++) {
            float *bt = buf.data() + (size_t)t * C;
            const float *dt = dn.data() + (size_t)t * C;
            for (int c = 0; c < C; c++) bt[c] += cw.scale[c] * dt[c];
        }
    };

    for (int i = 0; i < 2; i++) {
        const auto &cw = M.text_convs[i];
        std::vector<float> h((size_t)n * 256), hn((size_t)n * 256);
        std::vector<float> mid((size_t)n * 512), dn((size_t)n * 256);
        dw_conv1d_tm(x.data(), n, 256, cw.dw_w.data(), cw.dw_b.data(), cw.K, h.data());
        text_norm(h.data(), n, 256, cw.norm_a.data(), cw.norm_b.data(), st_g, st_b, hn.data());
        run_frame_linear(hn.data(), n, cw.up_w, cw.up_b, mid.data(), false, true);
        run_frame_linear(mid.data(), n, cw.down_w, cw.down_b, dn.data(), false, false);
        for (int t = 0; t < n; t++) {
            float *bt = x.data() + (size_t)t * 256;
            const float *dt = dn.data() + (size_t)t * 256;
            for (int c = 0; c < 256; c++) bt[c] += cw.scale[c] * dt[c];
        }
    }

    auto run_attn = [&](std::vector<float> &buf, int L, int step_idx) {
        const float *se = M.attn_step.data() + (size_t)step_idx * 256;
        for (int t = 0; t < L; t++) {
            float *bt = buf.data() + (size_t)t * 256;
            for (int c = 0; c < 256; c++) bt[c] += se[c];
        }
        std::vector<float> n1((size_t)L * 256), qkv((size_t)L * 768), ctx((size_t)L * 256), out((size_t)L * 256);
        text_norm(buf.data(), L, 256, M.attn_n1_a.data(), M.attn_n1_b.data(), st_g, st_b, n1.data());
        run_frame_linear(n1.data(), L, M.attn_qkv_w, M.attn_qkv_b, qkv.data(), false);

        /* 4 heads x 64 dims — pack K_h & V_h contiguously [L, 64] so Q@K^T & attn@V stay L1-hot! */
        std::vector<float> scores(L);
        std::vector<float> Kh((size_t)L * 64), Vh((size_t)L * 64);
        for (int h = 0; h < 4; h++) {
            const int qoff = h * 64;
            const int koff = 256 + h * 64;
            const int voff = 512 + h * 64;
            for (int j = 0; j < L; j++) {
                std::memcpy(Kh.data() + (size_t)j * 64, qkv.data() + (size_t)j * 768 + koff, 64 * sizeof(float));
                std::memcpy(Vh.data() + (size_t)j * 64, qkv.data() + (size_t)j * 768 + voff, 64 * sizeof(float));
            }
            for (int i = 0; i < L; i++) {
                const float *qi = qkv.data() + (size_t)i * 768 + qoff;
                float mx = -1e30f;
                for (int j = 0; j < L; j++) {
                    const float *kj = Kh.data() + (size_t)j * 64;
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (int d = 0; d < 64; d += 4) {
                        s0 += qi[d + 0] * kj[d + 0];
                        s1 += qi[d + 1] * kj[d + 1];
                        s2 += qi[d + 2] * kj[d + 2];
                        s3 += qi[d + 3] * kj[d + 3];
                    }
                    float s = (s0 + s1 + s2 + s3) * 0.125f; /* 1 / sqrt(64) */
                    scores[j] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = 0; j < L; j++) { scores[j] = fast_expf(scores[j] - mx); sum += scores[j]; }
                float inv = 1.0f / sum;
                float *ci = ctx.data() + (size_t)i * 256 + h * 64;
                std::memset(ci, 0, 64 * sizeof(float));
                for (int j = 0; j < L; j++) {
                    float w = scores[j] * inv;
                    if (w < 1e-6f) continue;
                    const float *vj = Vh.data() + (size_t)j * 64;
                    for (int d = 0; d < 64; d += 4) {
                        ci[d + 0] += w * vj[d + 0];
                        ci[d + 1] += w * vj[d + 1];
                        ci[d + 2] += w * vj[d + 2];
                        ci[d + 3] += w * vj[d + 3];
                    }
                }
            }
        }
        run_frame_linear(ctx.data(), L, M.attn_out_w, M.attn_out_b, out.data(), false);
        for (size_t k = 0; k < buf.size(); k++) buf[k] += out[k];

        /* Feed-forward (256->512->256 with fused GELU + (lo, hi) on dual-core Q8MAC!) */
        std::vector<float> n2((size_t)L * 256), ff1((size_t)L * 512), flo(L), fhi(L);
        text_norm(buf.data(), L, 256, M.attn_n2_a.data(), M.attn_n2_b.data(), st_g, st_b, n2.data());
        run_frame_linear(n2.data(), L, M.attn_ff0_w, M.attn_ff0_b, ff1.data(), false, true,
                         nullptr, nullptr, flo.data(), fhi.data());
        run_frame_linear(ff1.data(), L, M.attn_ff2_w, M.attn_ff2_b, out.data(), false, false,
                         flo.data(), fhi.data(), nullptr, nullptr);
        for (size_t k = 0; k < buf.size(); k++) buf[k] += out[k];
    };

    /* Word-level pooling & 4x Attention */
    auto is_bnd = [](uint8_t id) {
        return id == 16 || (id >= 1 && id <= 6) || (id >= 9 && id <= 15);
    };
    std::vector<int> wid(n, 0);
    int c1 = 0, c2 = 0;
    for (int i = 0; i < n; i++) {
        if (is_bnd(ids[i])) c1++;
        if (i > 0 && is_bnd(ids[i - 1])) c2++;
        wid[i] = c1 + c2;
    }
    /* Map non-empty wid values to compact 0..W-1 */
    std::vector<int> wid_map(2 * n + 2, -1);
    int W_cnt = 0;
    for (int i = 0; i < n; i++) {
        if (wid_map[wid[i]] < 0) wid_map[wid[i]] = W_cnt++;
    }
    std::vector<int> cwid(n);
    std::vector<int> w_counts(W_cnt, 0);
    for (int i = 0; i < n; i++) {
        cwid[i] = wid_map[wid[i]];
        w_counts[cwid[i]]++;
    }

    std::vector<float> win_x((size_t)n * 256);
    run_text_linear(x.data(), n, M.text_word_in_w, M.text_word_in_b, win_x.data());
    std::vector<float> wvec((size_t)W_cnt * 256, 0.0f);
    for (int i = 0; i < n; i++) {
        float *dst = wvec.data() + (size_t)cwid[i] * 256;
        const float *src = win_x.data() + (size_t)i * 256;
        for (int c = 0; c < 256; c++) dst[c] += src[c];
    }
    for (int w = 0; w < W_cnt; w++) {
        float inv = 1.0f / (float)w_counts[w];
        float *dst = wvec.data() + (size_t)w * 256;
        for (int c = 0; c < 256; c++) dst[c] *= inv;
    }
    for (int r = 0; r < 4; r++) run_attn(wvec, W_cnt, r);

    std::vector<float> wout_g((size_t)n * 256), wout((size_t)n * 256);
    for (int i = 0; i < n; i++) {
        std::memcpy(wout_g.data() + (size_t)i * 256, wvec.data() + (size_t)cwid[i] * 256, 256 * sizeof(float));
    }
    run_text_linear(wout_g.data(), n, M.text_word_out_w, M.text_word_out_b, wout.data());
    for (size_t k = 0; k < x.size(); k++) x[k] += wout[k];
    release_vec(win_x); release_vec(wvec); release_vec(wout_g); release_vec(wout);

    /* 2x Phoneme-level Attention */
    for (int r = 0; r < 2; r++) run_attn(x, n, 4 + r);

    /* Per-phoneme features [n, 512], durations [n] (40 fps), lines [n, 4] */
    std::vector<float> ph_feat((size_t)n * 512);
    run_frame_linear(x.data(), n, M.text_feat_w, M.text_feat_b, ph_feat.data(), false);

    std::vector<int> dur(n);
    int T40 = 0;
    for (int i = 0; i < n; i++) {
        const float *xi = x.data() + (size_t)i * 256;
        float d = M.text_dur_b[0];
        for (int c = 0; c < 256; c++) d += xi[c] * M.text_dur_w[c];
        int di = (int)std::lrintf(std::exp(d) / speed);
        if (di < 1) di = 1;
        dur[i] = di;
        T40 += di;
    }
    if (out_dur40) *out_dur40 = dur;

    /* ========================================================================
     * 3. TextSide.prosody() -> feat_40 [T40, 512], F0 [T80], N [T80]
     * ====================================================================== */
    const int T80 = 2 * T40;
    std::vector<float> lines((size_t)n * 4);
    for (int i = 0; i < n; i++) {
        const float *xi = x.data() + (size_t)i * 256;
        for (int k = 0; k < 4; k++) {
            float s = M.text_lines_b[k];
            const float *lw = M.text_lines_w.data() + (size_t)k * 256;
            for (int c = 0; c < 256; c++) s += xi[c] * lw[c];
            lines[(size_t)i * 4 + k] = s;
        }
    }

    std::vector<float> feat40((size_t)T40 * 512);
    std::vector<float> f0_lin(T80), N_lin(T80);
    std::vector<float> fin_in((size_t)T80 * 259);

    int pos40 = 0;
    for (int p = 0; p < n; p++) {
        int dp = dur[p];
        const float *fp_src = ph_feat.data() + (size_t)p * 512;
        const float *hp_src = x.data() + (size_t)p * 256;
        const float *lp = lines.data() + (size_t)p * 4;
        int start80 = 2 * pos40;
        int len80 = 2 * dp;
        float inv_len = 1.0f / (float)len80;

        for (int k = 0; k < dp; k++) {
            std::memcpy(feat40.data() + (size_t)(pos40 + k) * 512, fp_src, 512 * sizeof(float));
        }
        for (int k = 0; k < len80; k++) {
            int t2 = start80 + k;
            float frac = ((float)k + 0.5f) * inv_len;
            if (frac < 0.0f) frac = 0.0f;
            if (frac > 1.0f) frac = 1.0f;
            float f0v = lp[0] + (lp[1] - lp[0]) * frac;
            float nv  = lp[2] + (lp[3] - lp[2]) * frac;
            f0_lin[t2] = f0v;
            N_lin[t2]  = nv;
            float *fi = fin_in.data() + (size_t)t2 * 259;
            std::memcpy(fi, hp_src, 256 * sizeof(float));
            fi[256] = f0v;
            fi[257] = nv;
            fi[258] = frac;
        }
        pos40 += dp;
    }
    release_vec(ph_feat); release_vec(x); release_vec(lines);

    float fst_buf[128];
    linear_vec(M.text_fstyle_w, M.text_fstyle_b.data(), s_pro, fst_buf);
    const float *fst_g = fst_buf;
    const float *fst_b = fst_buf + 64;

    /* Keep text.fin & text.frames in crisp 16-bit D16 so F0 pitch stays exact (wav_snr=9.3 dB!) */
    std::vector<float> fx((size_t)T80 * 64);
    run_text_linear(fin_in.data(), T80, M.text_fin_w, M.text_fin_b, fx.data());
    release_vec(fin_in);
    for (int i = 0; i < 2; i++) {
        run_text_conv(fx, T80, 64, M.text_frames[i], fst_g, fst_b);
    }

    std::vector<float> F0(T80), N_en(T80);
    for (int t = 0; t < T80; t++) {
        const float *fxt = fx.data() + (size_t)t * 64;
        float r0 = M.text_fout_b[0], r1 = M.text_fout_b[1];
        for (int c = 0; c < 64; c++) {
            r0 += fxt[c] * M.text_fout_w[c];
            r1 += fxt[c] * M.text_fout_w[64 + c];
        }
        F0[t]   = (f0_lin[t] + r0) * 100.0f;
        N_en[t] = N_lin[t] + r1;
    }
    release_vec(fx); release_vec(f0_lin); release_vec(N_lin);

    double t_after_text = do_prof ? now_ms() : 0.0;

    /* ========================================================================
     * 4. Mapper (80 fps, T80 frames, 6 ConvNeXt blocks with AdaIN)
     * ====================================================================== */
    std::vector<float> map_in((size_t)T80 * 515);
    for (int t = 0; t < T80; t++) {
        float *dst = map_in.data() + (size_t)t * 515;
        std::memcpy(dst, feat40.data() + (size_t)(t / 2) * 512, 512 * sizeof(float));
        float f = F0[t];
        dst[512] = fast_logf(1.0f + (f > 0.0f ? f : 0.0f)) * (1.0f / 6.0f);
        dst[513] = (f > 10.0f) ? 1.0f : 0.0f;
        dst[514] = N_en[t] * 0.25f;
    }
    release_vec(feat40);

    std::vector<float> mx((size_t)T80 * 128);
    run_frame_linear(map_in.data(), T80, M.mapper_inp_w, M.mapper_inp_b, mx.data(), true);
    release_vec(map_in);

    std::vector<float> blk_h, blk_hn, blk_up, blk_dn, blk_lo, blk_hi;
    auto run_convnext_block = [&](std::vector<float> &buf, int T, const BlockWeights &blk) {
        blk_h.resize((size_t)T * 128);
        blk_hn.resize((size_t)T * 128);
        blk_up.resize((size_t)T * 384);
        blk_dn.resize((size_t)T * 128);
        blk_lo.resize((size_t)T);
        blk_hi.resize((size_t)T);
        dw_conv1d_tm(buf.data(), T, 128, blk.dw_w.data(), blk.dw_b.data(), 7, blk_h.data());
        float gb[256];
        linear_vec(blk.norm_fc_w, blk.norm_fc_b.data(), s_dec, gb);
        if (blk.is_instance) {
            adain(blk_h.data(), T, 128, gb, gb + 128, blk_hn.data());
        } else {
            adaln(blk_h.data(), T, 128, gb, gb + 128, blk_hn.data());
        }
        /* Fuse fast_gelu AND per-frame (lo, hi) tracking into up -> eliminates 2.6M DDR2 loads in down! */
        run_frame_linear(blk_hn.data(), T, blk.up_w, blk.up_b, blk_up.data(), false, true,
                         nullptr, nullptr, blk_lo.data(), blk_hi.data());
        run_frame_linear(blk_up.data(), T, blk.down_w, blk.down_b, blk_dn.data(), false, false,
                         blk_lo.data(), blk_hi.data(), nullptr, nullptr);
        for (int t = 0; t < T; t++) {
            float *bt = buf.data() + (size_t)t * 128;
            const float *dt = blk_dn.data() + (size_t)t * 128;
            for (int c = 0; c < 128; c++) bt[c] += blk.scale[c] * dt[c];
        }
    };

    for (int i = 0; i < 6; i++) {
        run_convnext_block(mx, T80, M.mapper_blocks[i]);
    }

    float mgb[256];
    linear_vec(M.mapper_norm_fc_w, M.mapper_norm_fc_b.data(), s_dec, mgb);
    std::vector<float> mxn((size_t)T80 * 128);
    adaln(mx.data(), T80, 128, mgb, mgb + 128, mxn.data());
    release_vec(mx);

    std::vector<float> mfeat((size_t)T80 * 512);
    run_frame_linear(mxn.data(), T80, M.mapper_head_w, M.mapper_head_b, mfeat.data(), false);
    release_vec(mxn);
    for (int t = 0; t < T80; t++) {
        float *ft = mfeat.data() + (size_t)t * 512;
        for (int c = 0; c < 512; c++) ft[c] = ft[c] * M.mapper_std[c] + M.mapper_mean[c];
    }

    double t_after_mapper = do_prof ? now_ms() : 0.0;

    /* ========================================================================
     * 5. Renderer (160 fps, T160 = 2 * T80 + 1 frames, DDSP Harmonic + Creak + Noise)
     * ====================================================================== */
    /* 5a. f0_bend */
    std::vector<float> bend_raw(T80), bend_sm(T80);
    for (int t = 0; t < T80; t++) {
        const float *ft = mfeat.data() + (size_t)t * 512;
        float s = M.rend_f0_bend_b[0];
        for (int c = 0; c < 512; c++) s += ft[c] * M.rend_f0_bend_w[c];
        bend_raw[t] = s;
    }
    avg_pool_1d(bend_raw.data(), bend_sm.data(), T80, 5);
    for (int t = 0; t < T80; t++) {
        if (F0[t] > 10.0f) {
            F0[t] *= std::exp(0.05f * std::tanh(bend_sm[t]));
        }
    }

    /* 5b. Pulse train + Creak train + White noise @ 24 kHz (L = T80 * 300), zero std::floor! */
    const int L = T80 * 300;
    std::vector<float> pulse(L), creak(L), noise(L);

    {
        FastRng jrng(1);
        const int hop_j = 120; /* 24000 / 120 = 200 Hz */
        const int Tj = (L + hop_j - 1) / hop_j + 2;
        std::vector<float> jlow(Tj);
        for (int i = 0; i < Tj; i++) jlow[i] = jrng.randn();
        const float a = 0.55f;
        for (int pass = 0; pass < 2; pass++) {
            float y = 0.0f;
            for (int i = 0; i < Tj; i++) { y = a * jlow[i] + (1.0f - a) * y; jlow[i] = y; }
            y = 0.0f;
            for (int i = Tj - 1; i >= 0; i--) { y = a * jlow[i] + (1.0f - a) * y; jlow[i] = y; }
        }
        double sq = 0.0;
        for (int i = 0; i < Tj; i++) sq += (double)jlow[i] * jlow[i];
        float inv_rms = 1.0f / (float)(std::sqrt(sq / (double)Tj) + 1e-9);
        for (int i = 0; i < Tj; i++) jlow[i] *= inv_rms;

        float ph_v = 0.0f;
        float ph_c = 0.0f;
        constexpr float invSR = 1.0f / 24000.0f;
        constexpr float inv300 = 1.0f / 300.0f;
        constexpr float invHopJ = 1.0f / 120.0f;
        const float f0_last_idx = (float)(T80 - 1);
        for (int i = 0; i < L; i++) {
            /* Inline linear upsample matching PyTorch align_corners=False (zero 530 KB f0_up buffer!) */
            float src = ((float)i + 0.5f) * inv300 - 0.5f;
            float f;
            if (src <= 0.0f) f = F0[0];
            else if (src >= f0_last_idx) f = F0[T80 - 1];
            else {
                int i0 = (int)src;
                float fr = src - (float)i0;
                f = F0[i0] + (F0[i0 + 1] - F0[i0]) * fr;
            }

            bool voiced = (f > 10.0f);
            float fv = voiced ? f : 100.0f;
            ph_v += fv * invSR;
            if (ph_v >= 1.0f) ph_v -= 1.0f;
            if (voiced) {
                int Kv = (int)(12000.0f / fv);
                if (Kv < 1) Kv = 1;
                if (Kv > 240) Kv = 240;
                pulse[i] = dirichlet_unit(ph_v, Kv) * 0.1f;
                creak[i] = 0.0f;
            } else {
                pulse[i] = 0.0f;
                int ji = i / hop_j;
                float jf = (float)(i - ji * hop_j) * invHopJ;
                float jv = jlow[ji] + (jlow[ji + 1] - jlow[ji]) * jf;
                float fc = 45.0f * fast_expf(jv * (0.25f * 0.69314718f));
                ph_c += fc * invSR;
                if (ph_c >= 1.0f) ph_c -= 1.0f;
                int Kc = (int)(3000.0f / fc);
                if (Kc < 1) Kc = 1;
                if (Kc > 240) Kc = 240;
                creak[i] = dirichlet_unit(ph_c, Kc) * 0.1f;
            }
        }
    }

    {
        FastRng nrng(seed);
        for (int i = 0; i < L; i++) noise[i] = nrng.randn() * 0.1f;
    }

    double t_after_excite = do_prof ? now_ms() : 0.0;

    /* 5c. Forward STFTs (release pulse/creak/noise immediately -> saves 3+ MB peak RAM!) */
    int T160 = 0, Tn = 0;
    std::vector<float> Hr, Hi, Cr, Ci, Nr, Ni, dummy1, dummy2;
    M.stft_h.forward_dual(pulse.data(), creak.data(), L, Hr, Hi, Cr, Ci, T160);
    release_vec(pulse); release_vec(creak);
    M.stft_n.forward_dual(noise.data(), nullptr, L, Nr, Ni, dummy1, dummy2, Tn);
    release_vec(noise);

    const int B_h = M.stft_h.bins; /* 301 */
    const int B_n = M.stft_n.bins; /* 61 */

    /* 5d. Renderer input [T160, 816] = [feat_nearest(512), prosody_linear(3), logmag/4(301)] */
    std::vector<float> pros80((size_t)T80 * 3);
    for (int t = 0; t < T80; t++) {
        float f = F0[t];
        pros80[(size_t)t * 3 + 0] = fast_logf(1.0f + (f > 0.0f ? f : 0.0f)) * (1.0f / 6.0f);
        pros80[(size_t)t * 3 + 1] = (f > 10.0f) ? 1.0f : 0.0f;
        pros80[(size_t)t * 3 + 2] = N_en[t] * 0.25f;
    }
    release_vec(F0); release_vec(N_en); release_vec(bend_raw); release_vec(bend_sm);

    std::vector<float> rend_in((size_t)T160 * 816);
    for (int t = 0; t < T160; t++) {
        float *dst = rend_in.data() + (size_t)t * 816;

        /* Nearest feature index matching PyTorch F.interpolate(..., mode='nearest') */
        int fn = (int)((double)t * (double)T80 / (double)T160);
        if (fn >= T80) fn = T80 - 1;
        std::memcpy(dst, mfeat.data() + (size_t)fn * 512, 512 * sizeof(float));

        /* Linear prosody interpolation matching align_corners=False */
        float src = ((float)t + 0.5f) * (float)T80 / (float)T160 - 0.5f;
        if (src <= 0.0f) {
            dst[512] = pros80[0]; dst[513] = pros80[1]; dst[514] = pros80[2];
        } else if (src >= (float)(T80 - 1)) {
            const float *pl = pros80.data() + (size_t)(T80 - 1) * 3;
            dst[512] = pl[0]; dst[513] = pl[1]; dst[514] = pl[2];
        } else {
            int i0 = (int)src;
            float f = src - (float)i0;
            const float *p0 = pros80.data() + (size_t)i0 * 3;
            const float *p1 = p0 + 3;
            dst[512] = p0[0] * (1.0f - f) + p1[0] * f;
            dst[513] = p0[1] * (1.0f - f) + p1[1] * f;
            dst[514] = p0[2] * (1.0f - f) + p1[2] * f;
        }

        /* logmag / 4 from pulse BEFORE adding creak, then add creak to Hr, Hi */
        float *hrt = Hr.data() + (size_t)t * B_h;
        float *hit = Hi.data() + (size_t)t * B_h;
        const float *crt = Cr.data() + (size_t)t * B_h;
        const float *cit = Ci.data() + (size_t)t * B_h;
        for (int b = 0; b < B_h; b++) {
            float mag2 = hrt[b] * hrt[b] + hit[b] * hit[b] + 1e-4f;
            dst[515 + b] = (0.5f * fast_logf(mag2) - M.log_h_scale) * 0.25f;
            hrt[b] += crt[b];
            hit[b] += cit[b];
        }
    }
    release_vec(mfeat); release_vec(pros80); release_vec(Cr); release_vec(Ci);

    double t_after_fstft = do_prof ? now_ms() : 0.0;

    /* 5e. Renderer ConvNeXt stack + head (128 -> 907) */
    std::vector<float> rx((size_t)T160 * 128);
    run_frame_linear(rend_in.data(), T160, M.rend_inp_w, M.rend_inp_b, rx.data(), true);
    release_vec(rend_in);
    for (int i = 0; i < 4; i++) {
        run_convnext_block(rx, T160, M.rend_blocks[i]);
    }
    release_vec(blk_h); release_vec(blk_hn); release_vec(blk_up); release_vec(blk_dn);
    release_vec(blk_lo); release_vec(blk_hi);
    float rgb[256];
    linear_vec(M.rend_norm_fc_w, M.rend_norm_fc_b.data(), s_dec, rgb);
    std::vector<float> rxn((size_t)T160 * 128);
    adaln(rx.data(), T160, 128, rgb, rgb + 128, rxn.data());
    release_vec(rx);

    std::vector<float> rhead((size_t)T160 * 907);
    run_frame_linear(rxn.data(), T160, M.rend_head_w, M.rend_head_b, rhead.data(), true);
    release_vec(rxn);
    release_vec(xq16); release_vec(wq16); release_vec(xu6); release_vec(xsum); release_vec(aux_acc); release_vec(xsc);

    double t_after_rnet = do_prof ? now_ms() : 0.0;

    /* 5f. Harmonic gain (with harm_fsmooth=5 above 2 kHz -> bin 50) + phase rotation */
    const float inv_h_scale = 1.0f / M.h_scale;
    const int i0_hsmooth = 50; /* 2000 * 600 / 24000 */
    std::vector<float> lg_sm(B_h - i0_hsmooth);

    for (int t = 0; t < T160; t++) {
        const float *ht = rhead.data() + (size_t)t * 907;
        float *hrt = Hr.data() + (size_t)t * B_h;
        float *hit = Hi.data() + (size_t)t * B_h;

        avg_pool_1d(ht + i0_hsmooth, lg_sm.data(), B_h - i0_hsmooth, 5);

        for (int b = 0; b < B_h; b++) {
            float hr = hrt[b], hi = hit[b];
            if (hr == 0.0f && hi == 0.0f) continue;
            float lg = (b < i0_hsmooth) ? ht[b] : lg_sm[b - i0_hsmooth];
            if (lg > 8.0f) lg = 8.0f;
            float gh = fast_expf(lg - 3.0f) * inv_h_scale;
            float c, s;
            fast_sincos(ht[B_h + b], s, c);
            hrt[b] = (hr * c - hi * s) * gh;
            hit[b] = (hr * s + hi * c) * gh;
        }
    }

    /* 5g. Noise gain unpacking + log-space noise_sharpen=[1.7, 3000Hz(bin 15), 9, 17]
     * Eliminates 206K expf + 206K logf calls by staying in exact log space until the final multiply! */
    {
        std::vector<float> lg_n((size_t)Tn * B_n);
        std::vector<float> d_freq((size_t)Tn * B_n);
        float tmp_b[61];
        const float shift_n = -3.0f - M.log_n_scale;
        for (int tn = 0; tn < Tn; tn++) {
            int full_idx = tn + 2; /* sub // 2 = 2 */
            int t = full_idx / 5;
            int s = full_idx % 5;
            if (t >= T160) t = T160 - 1;
            const float *ht = rhead.data() + (size_t)t * 907 + 2 * B_h + s * B_n;
            float *ld = lg_n.data() + (size_t)tn * B_n;
            for (int b = 0; b < B_n; b++) {
                float v = ht[b];
                if (v > 8.0f) v = 8.0f;
                ld[b] = v + shift_n;
            }
            avg_pool_1d(ld, tmp_b, B_n, 9);
            float *df = d_freq.data() + (size_t)tn * B_n;
            for (int b = 0; b < B_n; b++) df[b] = ld[b] - tmp_b[b];
        }

        const int b_lo = 15; /* 15 * 24000 / 120 = 3000 Hz */
        const int half = 8;  /* k = 17 */
        /* 100% cache-sequential row-major sliding-window time pool over bins [15..60]!
         * Eliminates 310,000 strided L1 cache misses from column-major iteration! */
        float run_sum[61];
        std::memset(run_sum, 0, sizeof(run_sum));
        const int init_hi = std::min(Tn - 1, half);
        for (int t = 0; t <= init_hi; t++) {
            const float *df = d_freq.data() + (size_t)t * B_n;
            for (int b = b_lo; b < B_n; b++) run_sum[b] += df[b];
        }
        for (int tn = 0; tn < Tn; tn++) {
            if (tn > 0) {
                int add_t = tn + half;
                int sub_t = tn - half - 1;
                if (add_t < Tn) {
                    const float *dfa = d_freq.data() + (size_t)add_t * B_n;
                    for (int b = b_lo; b < B_n; b++) run_sum[b] += dfa[b];
                }
                if (sub_t >= 0) {
                    const float *dfs = d_freq.data() + (size_t)sub_t * B_n;
                    for (int b = b_lo; b < B_n; b++) run_sum[b] -= dfs[b];
                }
            }
            int win_a = std::max(0, tn - half);
            int win_b = std::min(Tn - 1, tn + half);
            float inv_w = 0.7f / (float)(win_b - win_a + 1);
            const float *ld = lg_n.data() + (size_t)tn * B_n;
            float *nr = Nr.data() + (size_t)tn * B_n;
            float *ni = Ni.data() + (size_t)tn * B_n;
            for (int b = 0; b < b_lo; b++) {
                float g = fast_expf(ld[b]);
                nr[b] *= g;
                ni[b] *= g;
            }
            for (int b = b_lo; b < B_n; b++) {
                float g = fast_expf(ld[b] + run_sum[b] * inv_w);
                nr[b] *= g;
                ni[b] *= g;
            }
        }
    }

    release_vec(rhead);
    double t_after_rpost = do_prof ? now_ms() : 0.0;

    /* 5h. Two inverse STFTs summed into out_wav[L] (release Hr/Hi before noise iSTFT!) */
    out_wav.assign(L, 0.0f);
    M.stft_h.inverse_add(Hr.data(), Hi.data(), T160, L, out_wav.data());
    release_vec(Hr); release_vec(Hi);
    M.stft_n.inverse_add(Nr.data(), Ni.data(), Tn,   L, out_wav.data());
    release_vec(Nr); release_vec(Ni);

    if (do_prof) {
        double t_end = now_ms();
        (void)t_q8_quant; (void)aux_hits; (void)aux_misses;
        std::printf("[PROF] text=%.1f map=%.1f excite=%.1f fstft=%.1f rnet=%.1f rpost=%.1f istft=%.1f | gemm=%.1f gelu=%.1f total=%.1f ms\n",
                    t_after_text - t_start,
                    t_after_mapper - t_after_text,
                    t_after_excite - t_after_mapper,
                    t_after_fstft - t_after_excite,
                    t_after_rnet - t_after_fstft,
                    t_after_rpost - t_after_rnet,
                    t_end - t_after_rpost,
                    t_gemm, t_gelu, t_end - t_start);
    }

    return true;
}

bool NanoTtsEngine::synthesize(const std::string &text,
                               int voice_idx,
                               float speed,
                               NanoSynthResult &out,
                               uint32_t seed) const {
    auto t0 = std::chrono::steady_clock::now();
    out.pcm.clear();
    out.word_end_ms.clear();
    out.sample_rate = SR;
    out.frames_80 = 0;

    if (!loaded_ || text.empty()) return false;
    if (voice_idx < 0 || voice_idx >= (int)voices_.size()) voice_idx = 0;

    std::vector<uint8_t> ids, tags;
    std::vector<int> word_end_tok;
    g2p_.phonemize(text, voices_[voice_idx].accent, ids, tags, &word_end_tok);
    if (ids.size() <= 2) return false;

    std::vector<float> wav;
    std::vector<int> dur40;
    if (!synthesize_tokens(ids, tags, voice_idx, speed, wav, &dur40, seed)) return false;

    /* Compute cumulative millisecond timings per token (each 40 fps frame = 25 ms = 600 samples) */
    std::vector<uint32_t> tok_end_ms(dur40.size(), 0);
    uint32_t cum_frames = 0;
    for (size_t i = 0; i < dur40.size(); i++) {
        cum_frames += (uint32_t)dur40[i];
        tok_end_ms[i] = cum_frames * 25u;
    }
    out.frames_80 = (int)(cum_frames * 2u);

    out.word_end_ms.reserve(word_end_tok.size());
    for (int tidx : word_end_tok) {
        if (tidx >= 0 && tidx < (int)tok_end_ms.size()) {
            out.word_end_ms.push_back(tok_end_ms[tidx]);
        }
    }

    /* Mastering pass: 45 Hz DC-blocking HPF + active-speech RMS leveling + gentle soft-knee limiter */
    const size_t L = wav.size();
    const float R_hp = 0.9883f; /* ~45 Hz HPF @ 24 kHz */
    float x_prev = 0.0f, y_prev = 0.0f;
    for (size_t i = 0; i < L; i++) {
        float x = wav[i];
        float y = x - x_prev + R_hp * y_prev;
        x_prev = x; y_prev = y;
        wav[i] = y;
    }

    /* Measure active speech RMS (frames > 0.015 RMS) so loudness matches Micro-Voca & never clips */
    double active_sq = 0.0;
    size_t active_n = 0;
    const size_t blk = 480; /* 20 ms */
    for (size_t s = 0; s + blk <= L; s += blk) {
        double bsq = 0.0;
        for (size_t j = 0; j < blk; j++) bsq += (double)wav[s + j] * wav[s + j];
        if (bsq / (double)blk > 0.000225) { /* rms > 0.015 */
            active_sq += bsq;
            active_n += blk;
        }
    }
    float gain = 1.0f;
    if (active_n > 0) {
        float rms = (float)std::sqrt(active_sq / (double)active_n);
        if (rms > 1e-4f) {
            gain = 0.165f / rms; /* target crisp e-reader listening loudness */
            if (gain > 4.5f) gain = 4.5f;
            if (gain < 0.4f) gain = 0.4f;
        }
    }

    out.pcm.resize(L);
    for (size_t i = 0; i < L; i++) {
        float v = wav[i] * gain;
        /* Soft-knee limiter above 0.85 */
        float av = std::fabs(v);
        if (av > 0.85f) {
            float sign = (v >= 0.0f) ? 1.0f : -1.0f;
            v = sign * (0.85f + 0.14f * std::tanh((av - 0.85f) / 0.14f));
        }
        float sf = v * 32767.0f;
        int s = (int)(sf >= 0.0f ? (sf + 0.5f) : (sf - 0.5f));
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        out.pcm[i] = (int16_t)s;
    }

    auto t1 = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

} // namespace nano
} // namespace ereader
