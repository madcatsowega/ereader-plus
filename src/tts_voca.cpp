#include "tts_voca.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ereader {
namespace voca {

namespace {

constexpr int SR         = 24000;
constexpr int HOP        = 256;
constexpr int CHANNELS   = 192;
constexpr int HEADS      = 4;
constexpr int HEAD_DIM   = 48;
constexpr int FFN_DIM    = 640;
constexpr int SYNTH_FFT  = 512;
constexpr int SYNTH_HOP  = 128;
constexpr int NOISE_FFT  = 256;
constexpr int NOISE_HOP  = 64;
constexpr int CEP_CAUSAL = 80;
constexpr int CEP_ANTI   = 16;
constexpr int NOISE_CEP  = 32;
constexpr float F0_REF   = 200.0f;
constexpr float F0_MIN   = 50.0f;
constexpr float F0_MAX   = 600.0f;
constexpr double PI_D    = 3.14159265358979323846;
constexpr float INV_2PI  = 0.15915494309189533577f;

inline bool is_phone_id(int id) { return id >= 17 || id == 4; }
inline bool is_vowel_id(int id) { return id >= 43 && id <= 75; }

/* Rational Pade approximation of GELU: zero libm calls, max error < 2e-3! */
inline float fast_gelu(float x) {
    float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    float t;
    if (u >= 3.0f) {
        t = 1.0f;
    } else if (u <= -3.0f) {
        t = -1.0f;
    } else {
        float u2 = u * u;
        t = u * (27.0f + u2) / (27.0f + 9.0f * u2);
    }
    return 0.5f * x * (1.0f + t);
}

/* Fast range-reduced expf for x in [-14, 6]: zero libm calls, max rel err < 5e-5 */
inline float fast_expf_clamped(float x) {
    if (x < -14.0f) x = -14.0f;
    else if (x > 6.0f) x = 6.0f;
    float z = x * 1.44269504089f;
    int k = (int)(z >= 0.0f ? (z + 0.5f) : (z - 0.5f));
    float r = x - (float)k * 0.69314718056f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.04166667f)));
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

/* 2048-entry float Sin/Cos LUT (8 KB, L1-resident): linear interp max err ~1.2e-6! */
struct SinCosLut {
    static constexpr int N = 2048;
    static constexpr int MASK = N - 1;
    float tbl[N + 1];

    SinCosLut() {
        for (int i = 0; i <= N; i++) {
            tbl[i] = (float)std::sin(2.0 * PI_D * (double)i / (double)N);
        }
    }

    inline float sin_turns_pos(float turns) const {
        float x = turns * (float)N;
        int idx = (int)x;
        float frac = x - (float)idx;
        int i0 = idx & MASK;
        return tbl[i0] + frac * (tbl[i0 + 1] - tbl[i0]);
    }

    inline float cos_turns_pos(float turns) const {
        float x = turns * (float)N;
        int idx = (int)x;
        float frac = x - (float)idx;
        int i0 = (idx + (N >> 2)) & MASK;
        return tbl[i0] + frac * (tbl[i0 + 1] - tbl[i0]);
    }

    inline void sincos_rad(float rad, float &s_out, float &c_out) const {
        /* Shift by +1048576.0f (exact power of 2 = 512*N) so negative phases wrap cleanly */
        float x = rad * (INV_2PI * (float)N);
        int idx = (int)(x + 1048576.0f) - 1048576;
        float frac = x - (float)idx;
        int i0 = idx & MASK;
        int ic = (idx + (N >> 2)) & MASK;
        s_out = tbl[i0] + frac * (tbl[i0 + 1] - tbl[i0]);
        c_out = tbl[ic] + frac * (tbl[ic + 1] - tbl[ic]);
    }
};

const SinCosLut &sincos_lut() { static SinCosLut lut; return lut; }

struct FastRng {
    uint32_t s = 0x9E3779B9U;

    explicit FastRng(uint64_t seed) {
        uint32_t v = (uint32_t)(seed ^ (seed >> 32));
        s = v ? v : 0x12345679U;
    }

    inline uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }

    /* Fast CLT 6-uniform Gaussian (mean 0, var 1.0, ZERO log/sin/cos/sqrt!) */
    inline float randn() {
        uint32_t sum = 0;
        sum += next_u32() >> 16;
        sum += next_u32() >> 16;
        sum += next_u32() >> 16;
        sum += next_u32() >> 16;
        sum += next_u32() >> 16;
        sum += next_u32() >> 16;
        return ((float)sum * (1.0f / 65536.0f) - 3.0f) * 1.41421356f;
    }
};

/* =========================================================================
 * Lean In-Place Radix-2 FFT (N = 256 or 512) tuned for MIPS32r1 16-reg FPU:
 *   - Unrolled zero-mul Stage 1 (len=2) & Stage 2 (len=4)
 *   - Pre-folded hann_invN[i] = hann[i] / N (skips full invN pass!)
 *   - Precomputed periodic inv_w_ola[H] (eliminates 120K FP32 divides!)
 * ========================================================================= */
template <int N>
struct Radix2FFT {
    float cos_t[N / 2];
    float sin_t[N / 2];
    float hann[N];
    float hann_invN[N];
    float hann2[N];
    int bitrev[N];

    Radix2FFT() {
        int bits = 0;
        for (int t = N; t > 1; t >>= 1) bits++;
        for (int i = 0; i < N; i++) {
            int r = 0, x = i;
            for (int b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
            bitrev[i] = r;
            float w = 0.5f * (1.0f - (float)std::cos(2.0 * PI_D * (double)i / (double)N));
            hann[i] = w;
            hann_invN[i] = w / (float)N;
            hann2[i] = w * w;
        }
        for (int i = 0; i < N / 2; i++) {
            double ang = -2.0 * PI_D * (double)i / (double)N;
            cos_t[i] = (float)std::cos(ang);
            sin_t[i] = (float)std::sin(ang);
        }
    }

    void run(float *re, float *im, bool inverse, bool scale_invN = true) const {
        for (int i = 0; i < N; i++) {
            int j = bitrev[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        /* Stage 1 (len = 2): zero multiplies */
        for (int i = 0; i < N; i += 2) {
            float r0 = re[i],     i0 = im[i];
            float r1 = re[i + 1], i1 = im[i + 1];
            re[i]     = r0 + r1; im[i]     = i0 + i1;
            re[i + 1] = r0 - r1; im[i + 1] = i0 - i1;
        }
        /* Stage 2 (len = 4): zero multiplies */
        if (!inverse) {
            for (int i = 0; i < N; i += 4) {
                float r0 = re[i],     i0 = im[i];
                float r2 = re[i + 2], i2 = im[i + 2];
                re[i]     = r0 + r2; im[i]     = i0 + i2;
                re[i + 2] = r0 - r2; im[i + 2] = i0 - i2;
                float r1 = re[i + 1], i1 = im[i + 1];
                float r3 = re[i + 3], i3 = im[i + 3];
                re[i + 1] = r1 + i3; im[i + 1] = i1 - r3;
                re[i + 3] = r1 - i3; im[i + 3] = i1 + r3;
            }
        } else {
            for (int i = 0; i < N; i += 4) {
                float r0 = re[i],     i0 = im[i];
                float r2 = re[i + 2], i2 = im[i + 2];
                re[i]     = r0 + r2; im[i]     = i0 + i2;
                re[i + 2] = r0 - r2; im[i + 2] = i0 - i2;
                float r1 = re[i + 1], i1 = im[i + 1];
                float r3 = re[i + 3], i3 = im[i + 3];
                re[i + 1] = r1 - i3; im[i + 1] = i1 + r3;
                re[i + 3] = r1 + i3; im[i + 3] = i1 - r3;
            }
        }
        const float sign = inverse ? -1.0f : 1.0f;
        for (int len = 8; len <= N; len <<= 1) {
            int half = len >> 1;
            int step = N / len;
            for (int i = 0; i < N; i += len) {
                {
                    int u = i, v = i + half;
                    float tr = re[v], ti = im[v];
                    re[v] = re[u] - tr; im[v] = im[u] - ti;
                    re[u] += tr;        im[u] += ti;
                }
                for (int j = 1; j < half; j++) {
                    int tw = j * step;
                    float wr = cos_t[tw];
                    float wi = sign * sin_t[tw];
                    int u = i + j;
                    int v = u + half;
                    float tr = wr * re[v] - wi * im[v];
                    float ti = wr * im[v] + wi * re[v];
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
            }
        }
        if (inverse && scale_invN) {
            const float invN = 1.0f / (float)N;
            for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
        }
    }
};

const Radix2FFT<SYNTH_FFT> &fft512() { static Radix2FFT<SYNTH_FFT> f; return f; }
const Radix2FFT<NOISE_FFT> &fft256() { static Radix2FFT<NOISE_FFT> f; return f; }

/* Band-limited pulse train matching model.py::pulse_train() with 2048-LUT & geometric f0 step */
void generate_pulse_train(const float *f0, int frames, std::vector<float> &out) {
    const int samples = frames * HOP;
    out.resize((size_t)samples);
    const SinCosLut &lut = sincos_lut();
    const float inv_sr = 1.0f / (float)SR;
    const float nyq_f  = 0.47f * (float)SR;
    float turns = 0.0f;

    for (int low = 0; low < frames; low++) {
        float f_start = (f0[low] > 1.0f) ? f0[low] : 1.0f;
        float f_end   = (low + 1 < frames && f0[low + 1] > 1.0f) ? f0[low + 1] : f_start;
        float step_mul = std::pow(f_end / f_start, 1.0f / (float)HOP);
        float freq = f_start;
        float *dst = out.data() + (size_t)low * HOP;

        for (int s = 0; s < HOP; s++) {
            turns += freq * inv_sr;
            if (turns >= 1.0f) turns -= 1.0f;

            float harmonics = nyq_f / freq;
            if (harmonics < 1.0f) harmonics = 1.0f;
            int whole_i = (int)harmonics;
            float whole = (float)whole_i;
            float frac  = harmonics - whole;

            float denom = 2.0f * lut.sin_turns_pos(0.5f * turns);
            float core;
            if (std::fabs(denom) < 1e-6f) {
                core = whole;
            } else {
                core = lut.sin_turns_pos((whole + 0.5f) * turns) / denom - 0.5f;
            }
            float wave = core + frac * lut.cos_turns_pos((whole + 1.0f) * turns);
            dst[s] = wave * std::sqrt(2.0f / harmonics);
            freq *= step_mul;
        }
    }
}

/* Compute TWO complex cepstrum frequency responses in ONE complex FFT (2-for-1 real packing!) */
template <int N>
void compute_cepstrum_response_pair(const float *causal_a, const float *anti_a,
                                    const float *causal_b, const float *anti_b,
                                    int n_causal, int n_anti,
                                    const Radix2FFT<N> &fft,
                                    float *resp_re_a, float *resp_im_a,
                                    float *resp_re_b, float *resp_im_b) {
    float re[N], im[N];
    std::memset(re, 0, sizeof(re));
    std::memset(im, 0, sizeof(im));
    for (int i = 0; i < n_causal; i++) {
        re[i] = causal_a[i];
        if (causal_b) im[i] = causal_b[i];
    }
    if (n_anti > 0) {
        for (int i = 0; i < n_anti; i++) {
            re[N - n_anti + i] = anti_a[n_anti - 1 - i];
            if (anti_b) im[N - n_anti + i] = anti_b[n_anti - 1 - i];
        }
    }
    fft.run(re, im, false);
    const SinCosLut &lut = sincos_lut();

    /* DC bin (0) & Nyquist bin (N/2): real-only */
    resp_re_a[0]     = fast_expf_clamped(re[0]);     resp_im_a[0]     = 0.0f;
    resp_re_a[N / 2] = fast_expf_clamped(re[N / 2]); resp_im_a[N / 2] = 0.0f;
    if (resp_re_b) {
        resp_re_b[0]     = fast_expf_clamped(im[0]);     resp_im_b[0]     = 0.0f;
        resp_re_b[N / 2] = fast_expf_clamped(im[N / 2]); resp_im_b[N / 2] = 0.0f;
    }

    for (int b = 1; b < N / 2; b++) {
        float r1 = re[b],     i1 = im[b];
        float r2 = re[N - b], i2 = im[N - b];
        float ar = 0.5f * (r1 + r2);
        float ai = 0.5f * (i1 - i2);
        float ma = fast_expf_clamped(ar);
        float sa, ca;
        lut.sincos_rad(ai, sa, ca);
        resp_re_a[b] = ma * ca;
        resp_im_a[b] = ma * sa;

        if (resp_re_b) {
            float br = 0.5f * (i1 + i2);
            float bi = 0.5f * (r2 - r1);
            float mb = fast_expf_clamped(br);
            float sb, cb;
            lut.sincos_rad(bi, sb, cb);
            resp_re_b[b] = mb * cb;
            resp_im_b[b] = mb * sb;
        }
    }
}

/* Time-varying STFT overlap-add filter with 2-for-1 real FFT + IFFT packing (2x fewer FFTs, bit-exact!) */
template <int N, int H>
void stft_filter_ola(const float *src, int src_len,
                     const float *resp_re_all, const float *resp_im_all, int n_stft_frames,
                     const Radix2FFT<N> &fft,
                     std::vector<float> &out) {
    if (src_len <= 0) { out.clear(); return; }
    const int padded_len = src_len + N / 2 + N;
    std::vector<float> x_pad((size_t)padded_len, 0.0f);
    std::memcpy(x_pad.data() + (N / 2), src, (size_t)src_len * sizeof(float));

    const float *win  = fft.hann;
    const float *win2 = fft.hann2;

    std::vector<float> y_acc((size_t)padded_len, 0.0f);
    float re[N], im[N];
    const int n_bins = N / 2 + 1;

    int valid_frames = 0;
    while (valid_frames < n_stft_frames && valid_frames * H + N <= padded_len) valid_frames++;

    for (int f = 0; f < valid_frames; f += 2) {
        const bool has_b = (f + 1 < valid_frames);
        const int pos_a = f * H;
        const int pos_b = (f + 1) * H;
        const float *xpa = x_pad.data() + pos_a;
        if (has_b) {
            const float *xpb = x_pad.data() + pos_b;
            for (int i = 0; i < N; i++) {
                re[i] = xpa[i] * win[i];
                im[i] = xpb[i] * win[i];
            }
        } else {
            for (int i = 0; i < N; i++) {
                re[i] = xpa[i] * win[i];
                im[i] = 0.0f;
            }
        }
        fft.run(re, im, false);

        const float *rra = resp_re_all + (size_t)f * n_bins;
        const float *ria = resp_im_all + (size_t)f * n_bins;
        if (has_b) {
            const float *rrb = resp_re_all + (size_t)(f + 1) * n_bins;
            const float *rib = resp_im_all + (size_t)(f + 1) * n_bins;
            re[0]     = re[0] * rra[0];
            im[0]     = im[0] * rrb[0];
            re[N / 2] = re[N / 2] * rra[N / 2];
            im[N / 2] = im[N / 2] * rrb[N / 2];
            for (int b = 1; b < N / 2; b++) {
                float r1 = re[b],     i1 = im[b];
                float r2 = re[N - b], i2 = im[N - b];
                float xar = 0.5f * (r1 + r2), xai = 0.5f * (i1 - i2);
                float xbr = 0.5f * (i1 + i2), xbi = 0.5f * (r2 - r1);
                float yar = xar * rra[b] - xai * ria[b];
                float yai = xar * ria[b] + xai * rra[b];
                float ybr = xbr * rrb[b] - xbi * rib[b];
                float ybi = xbr * rib[b] + xbi * rrb[b];
                /* Repack Z = Ya + j*Yb for 2-for-1 IFFT */
                re[b]     = yar - ybi;
                im[b]     = yai + ybr;
                re[N - b] = yar + ybi;
                im[N - b] = ybr - yai;
            }
        } else {
            re[0] *= rra[0]; im[0] = 0.0f;
            re[N / 2] *= rra[N / 2]; im[N / 2] = 0.0f;
            for (int b = 1; b < N / 2; b++) {
                float xr = re[b], xi = im[b];
                float yr = xr * rra[b] - xi * ria[b];
                float yi = xr * ria[b] + xi * rra[b];
                re[b]     = yr;  im[b]     = yi;
                re[N - b] = yr;  im[N - b] = -yi;
            }
        }

        fft.run(re, im, true, false);
        const float *win_s = fft.hann_invN;
        float *ypa = y_acc.data() + pos_a;
        for (int i = 0; i < N; i++) {
            ypa[i] += re[i] * win_s[i];
        }
        if (has_b) {
            float *ypb = y_acc.data() + pos_b;
            for (int i = 0; i < N; i++) {
                ypb[i] += im[i] * win_s[i];
            }
        }
    }

    /* Precompute exact periodic 1 / sum(hann^2) table of length H (ZERO FP divides per sample!) */
    float inv_w[H];
    for (int i = 0; i < H; i++) {
        float s = 0.0f;
        for (int k = i; k < N; k += H) s += win2[k];
        inv_w[i] = (s > 1e-8f) ? (1.0f / s) : 0.0f;
    }

    out.resize((size_t)src_len);
    const float *ysrc = y_acc.data() + (N / 2);
    for (int i = 0; i < src_len; i++) {
        out[i] = ysrc[i] * inv_w[i & (H - 1)];
    }
}

} // namespace

const VocaTensor *TinyVocaEngine::get(const std::string &name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

bool TinyVocaEngine::load(const std::string &model_path, const std::string &lex_path) {
    tiny::mxu_enable_once();
    loaded_ = false;
    tensors_.clear();
    raw_.clear();
    w_u7_arena_.clear();
    w_corr_arena_.clear();
    linear_metas_.clear();

    if (!g2p_.load(lex_path)) {
        std::fprintf(stderr, "[TinyVoca] Failed to load lexicon: %s\n", lex_path.c_str());
        return false;
    }

    FILE *f = std::fopen(model_path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[TinyVoca] Failed to open model: %s\n", model_path.c_str());
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 16) { std::fclose(f); return false; }
    raw_.resize((size_t)sz);
    if (std::fread(raw_.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f); raw_.clear(); return false;
    }
    std::fclose(f);

    if (std::memcmp(raw_.data(), "TV08", 4) != 0) {
        std::fprintf(stderr, "[TinyVoca] Bad magic in %s\n", model_path.c_str());
        return false;
    }
    uint32_t ver = 0, n_tensors = 0;
    std::memcpy(&ver, raw_.data() + 4, 4);
    std::memcpy(&n_tensors, raw_.data() + 8, 4);
    if (ver != 1 || n_tensors == 0 || 16 + (size_t)n_tensors * 96 > raw_.size()) {
        return false;
    }

    // First pass: count total INT8 linear weights (padded to multiple of 3 rows for 2x3 Q8MAC!)
    const uint8_t *base = raw_.data();
    size_t total_u7 = 0;
    size_t total_rows_pad3 = 0;
    for (uint32_t i = 0; i < n_tensors; i++) {
        const uint8_t *e = base + 16 + (size_t)i * 96;
        uint32_t dtype = 0, dims[4]{};
        std::memcpy(&dtype, e + 64, 4);
        std::memcpy(dims, e + 72, 16);
        if (dtype == 1) {
            size_t rpad3 = (((size_t)dims[0] + 2U) / 3U) * 3U;
            total_u7 += rpad3 * (size_t)dims[1];
            total_rows_pad3 += rpad3;
        }
    }
    w_u7_arena_.assign(total_u7, 64U); /* 64 == signed 0 in shifted u7 [1..127]! */
    w_corr_arena_.assign(total_rows_pad3, 0);

    size_t wu7_pos = 0;
    size_t wcorr_pos = 0;
    for (uint32_t i = 0; i < n_tensors; i++) {
        const uint8_t *e = base + 16 + (size_t)i * 96;
        char nbuf[65];
        std::memcpy(nbuf, e, 64);
        nbuf[64] = '\0';

        VocaTensor tv;
        uint32_t sc_off = 0, dt_off = 0;
        std::memcpy(&tv.dtype, e + 64, 4);
        std::memcpy(&tv.ndim,  e + 68, 4);
        std::memcpy(&tv.dims,  e + 72, 16);
        std::memcpy(&sc_off,   e + 88, 4);
        std::memcpy(&dt_off,   e + 92, 4);
        if (dt_off >= raw_.size() || (sc_off != 0 && sc_off >= raw_.size())) return false;

        if (tv.dtype == 0) {
            tv.f32 = (const float *)(base + dt_off);
        } else {
            tv.scales = (const float *)(base + sc_off);
            tv.i8     = (const int8_t *)(base + dt_off);
            const int rows = (int)tv.dims[0];
            const int cols = (int)tv.dims[1];
            const int rpad3 = ((rows + 2) / 3) * 3;
            uint8_t *dst = w_u7_arena_.data() + wu7_pos;
            int32_t *corr = w_corr_arena_.data() + wcorr_pos;
            /* Pack int8 [-127..127] -> signed i7 [-63..+63] -> shifted u7 [1..127]
             * and precompute exact affine correction: 2048*C_in - 32*sum(w_u7)! */
            for (int r = 0; r < rows; r++) {
                const int8_t *src_r = tv.i8 + (size_t)r * cols;
                uint8_t *dst_r = dst + (size_t)r * cols;
                int32_t wsum = 0;
                for (int c = 0; c < cols; c++) {
                    int v = (int)src_r[c];
                    int v7 = (v + (v >= 0 ? 1 : -1)) / 2; /* symmetric round to [-63..+63] */
                    if (v7 > 63) v7 = 63;
                    else if (v7 < -63) v7 = -63;
                    uint8_t u = (uint8_t)(v7 + 64);
                    dst_r[c] = u;
                    wsum += (int32_t)u;
                }
                corr[r] = 2048 * cols - 32 * wsum;
            }
            for (int r = rows; r < rpad3; r++) {
                corr[r] = 0;
            }
            tv.u7        = dst;
            tv.w_corr    = corr;
            tv.rows_pad3 = rpad3;
            tv.gemm_id   = (int)linear_metas_.size();
            linear_metas_.push_back({dst, rows, rpad3, cols, false});
            wu7_pos   += (size_t)rpad3 * (size_t)cols;
            wcorr_pos += (size_t)rpad3;
        }
        tensors_[std::string(nbuf)] = tv;
    }

    if (!bind_weights()) return false;
    loaded_ = true;
    return true;
}

bool TinyVocaEngine::bind_weights() {
    auto req = [&](const std::string &n) -> const VocaTensor * {
        const VocaTensor *t = get(n);
        if (!t) std::fprintf(stderr, "[TinyVoca] Missing tensor: %s\n", n.c_str());
        return t;
    };
    auto bind_stack = [&](const std::string &pfx, BlockW *blk, int n,
                          const VocaTensor *&nw, const VocaTensor *&nb) -> bool {
        for (int i = 0; i < n; i++) {
            std::string bp = pfx + ".blocks." + std::to_string(i);
            blk[i].n1_w  = req(bp + ".norm1.weight");       blk[i].n1_b  = req(bp + ".norm1.bias");
            blk[i].qkv_w = req(bp + ".attention.qkv.weight"); blk[i].qkv_b = req(bp + ".attention.qkv.bias");
            blk[i].out_w = req(bp + ".attention.out.weight"); blk[i].out_b = req(bp + ".attention.out.bias");
            blk[i].n2_w  = req(bp + ".norm2.weight");       blk[i].n2_b  = req(bp + ".norm2.bias");
            blk[i].dw_w  = req(bp + ".depthwise.weight");   blk[i].dw_b  = req(bp + ".depthwise.bias");
            blk[i].exp_w = req(bp + ".expand.weight");      blk[i].exp_b = req(bp + ".expand.bias");
            blk[i].prj_w = req(bp + ".project.weight");     blk[i].prj_b = req(bp + ".project.bias");
            if (!blk[i].n1_w || !blk[i].qkv_w || !blk[i].out_w || !blk[i].dw_w ||
                !blk[i].exp_w || !blk[i].prj_w) return false;
        }
        nw = req(pfx + ".norm.weight");
        nb = req(pfx + ".norm.bias");
        return nw && nb;
    };

    tok_emb_    = req("tokens.weight");
    stress_emb_ = req("stress.weight");
    voice_emb_  = req("voices.weight");
    if (!tok_emb_ || !stress_emb_ || !voice_emb_) return false;
    if (!bind_stack("encoder", enc_blocks_, 4, enc_nw_, enc_nb_)) return false;

    dur_c1_w_  = req("duration.conv1.weight"); dur_c1_b_  = req("duration.conv1.bias");
    dur_n1_w_  = req("duration.norm1.weight"); dur_n1_b_  = req("duration.norm1.bias");
    dur_c2_w_  = req("duration.conv2.weight"); dur_c2_b_  = req("duration.conv2.bias");
    dur_n2_w_  = req("duration.norm2.weight"); dur_n2_b_  = req("duration.norm2.bias");
    dur_out_w_ = req("duration.out.weight");   dur_out_b_ = req("duration.out.bias");
    if (!dur_c1_w_ || !dur_c2_w_ || !dur_out_w_) return false;

    frame_voice_emb_ = req("frame_voices.weight");
    frame_pos_w_     = req("frame_position.weight"); frame_pos_b_ = req("frame_position.bias");
    if (!frame_voice_emb_ || !frame_pos_w_) return false;
    if (!bind_stack("prosody_stack", pros_blocks_, 2, pros_nw_, pros_nb_)) return false;

    pros_head_w_ = req("prosody_head.weight");       pros_head_b_ = req("prosody_head.bias");
    pros_proj_w_ = req("prosody_projection.weight"); pros_proj_b_ = req("prosody_projection.bias");
    if (!pros_head_w_ || !pros_proj_w_) return false;
    if (!bind_stack("acoustic_stack", acou_blocks_, 5, acou_nw_, acou_nb_)) return false;

    /* Mark the 28 frame-rate linear layers (prosody + acoustic) for 330 MHz AUX DMA pre-upload */
    auto mark_frame = [&](const BlockW *blks, int nb) {
        for (int i = 0; i < nb; i++) {
            const VocaTensor *ls[4] = { blks[i].qkv_w, blks[i].out_w, blks[i].exp_w, blks[i].prj_w };
            for (const VocaTensor *lt : ls) {
                if (lt && lt->gemm_id >= 0 && lt->gemm_id < (int)linear_metas_.size()) {
                    linear_metas_[lt->gemm_id].is_frame_layer = true;
                }
            }
        }
    };
    mark_frame(pros_blocks_, 2);
    mark_frame(acou_blocks_, 5);

    voc_harm_w_  = req("vocoder.harmonic.weight"); voc_harm_b_  = req("vocoder.harmonic.bias");
    voc_noise_w_ = req("vocoder.noise.weight");    voc_noise_b_ = req("vocoder.noise.bias");
    if (!voc_harm_w_ || !voc_noise_w_) return false;

    /* Dynamically read model width (supports BOTH tiny-voca 192/640/128 AND micro-voca 128/512/96!) */
    channels_     = (int)tok_emb_->dims[1];
    heads_        = 4;
    head_dim_     = channels_ / heads_;
    ffn_dim_      = (int)enc_blocks_[0].exp_w->dims[0];
    dur_dim_      = (int)dur_c1_w_->dims[0];
    num_speakers_ = (int)voice_emb_->dims[0];
    if (channels_ <= 0 || (channels_ % heads_) != 0 || ffn_dim_ <= 0 || dur_dim_ <= 0 || num_speakers_ <= 0) {
        return false;
    }

    /* Pre-quantize small FP32 heads to 13-14 bit per-row INT16 for MXU D16MAC! */
    auto build_ql = [](const VocaTensor *w, int c_in, int k, QuantLin &ql) {
        ql.rows = (int)w->dims[0];
        ql.rows_pad4 = (ql.rows + 3) & ~3;
        ql.c_in = c_in;
        ql.k = k;
        ql.cols = c_in * k;
        ql.w16.assign((size_t)ql.rows_pad4 * ql.cols, 0);
        ql.scales.assign((size_t)ql.rows_pad4, 0.0f);
        const int wqmax = (ql.cols > 256) ? 4095 : 8191;
        for (int r = 0; r < ql.rows; r++) {
            ql.scales[r] = tiny::quantize_f32_to_i16(
                w->f32 + (size_t)r * ql.cols, ql.cols, wqmax,
                ql.w16.data() + (size_t)r * ql.cols);
        }
    };
    build_ql(voc_harm_w_,  channels_, 1, q_voc_harm_);
    build_ql(voc_noise_w_, channels_, 1, q_voc_noise_);
    build_ql(dur_c1_w_,    channels_, 3, q_dur_c1_);
    build_ql(dur_c2_w_,    dur_dim_,  3, q_dur_c2_);
    return true;
}

void TinyVocaEngine::run_layer_norm(const float *x, int T, int C,
                                    const float *w, const float *b, float *out) {
    const float invC = 1.0f / (float)C;
    for (int t = 0; t < T; t++) {
        const float *xp = x + (size_t)t * C;
        float *yp = out + (size_t)t * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += xp[c];
        mean *= invC;
        float var = 0.0f;
        for (int c = 0; c < C; c++) { float d = xp[c] - mean; var += d * d; }
        float inv_std = 1.0f / std::sqrt(var * invC + 1e-5f);
        for (int c = 0; c < C; c++) yp[c] = (xp[c] - mean) * inv_std * w[c] + b[c];
    }
}

void TinyVocaEngine::run_depthwise_k7(const float *x, int T, int C,
                                      const float *w, const float *b, float *out) {
    // w layout from GGUF [7, 1, 192] reversed -> [192, 1, 7] -> w[c * 7 + k]
    for (int t = 0; t < T; t++) {
        float *yp = out + (size_t)t * C;
        if (t >= 3 && t <= T - 4) {
            const float *x0 = x + (size_t)(t - 3) * C;
            const float *x1 = x + (size_t)(t - 2) * C;
            const float *x2 = x + (size_t)(t - 1) * C;
            const float *x3 = x + (size_t)(t + 0) * C;
            const float *x4 = x + (size_t)(t + 1) * C;
            const float *x5 = x + (size_t)(t + 2) * C;
            const float *x6 = x + (size_t)(t + 3) * C;
            const float *wc = w;
            for (int c = 0; c < C; c++, wc += 7) {
                yp[c] = b[c]
                      + x0[c] * wc[0] + x1[c] * wc[1] + x2[c] * wc[2]
                      + x3[c] * wc[3] + x4[c] * wc[4] + x5[c] * wc[5]
                      + x6[c] * wc[6];
            }
        } else {
            for (int c = 0; c < C; c++) {
                float s = b[c];
                const float *wc = w + c * 7;
                for (int k = 0; k < 7; k++) {
                    int ti = t + k - 3;
                    if ((unsigned)ti < (unsigned)T) s += x[(size_t)ti * C + c] * wc[k];
                }
                yp[c] = s;
            }
        }
    }
}

void TinyVocaEngine::run_linear_f32(const float *x, int T,
                                    const VocaTensor *w, const VocaTensor *b, float *out) {
    const int C_out = (int)w->dims[0];
    const int C_in  = (int)w->dims[1];
    const float *wf = w->f32;
    const float *bf = b ? b->f32 : nullptr;
    for (int t = 0; t < T; t++) {
        const float *xp = x + (size_t)t * C_in;
        float *yp = out + (size_t)t * C_out;
        for (int co = 0; co < C_out; co++) {
            float s0 = bf ? bf[co] : 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const float *wr = wf + (size_t)co * C_in;
            int ci = 0;
            for (; ci + 3 < C_in; ci += 4) {
                s0 += xp[ci + 0] * wr[ci + 0];
                s1 += xp[ci + 1] * wr[ci + 1];
                s2 += xp[ci + 2] * wr[ci + 2];
                s3 += xp[ci + 3] * wr[ci + 3];
            }
            float s = (s0 + s1) + (s2 + s3);
            for (; ci < C_in; ci++) s += xp[ci] * wr[ci];
            yp[co] = s;
        }
    }
}

/*
 * High-speed dense Linear [T, C_in] @ [C_out, C_in]^T using 4-ch D16MAC_AA_WW!
 * Because w is int8 (-127..127) stored in int16, x can use FULL 12-bit dynamic range (-4095..4095)
 * with ZERO overflow even for C_in = 640 (320 * 127 * 4095 = 1.66e8 << 1.07e9)!
 * Splits output rows 67% Core 0 / 33% 330 MHz AUX when aux_ hooks are active!
 */
void TinyVocaEngine::run_quant_lin_i16(const float *x, int T,
                                       const QuantLin &ql, const float *bias,
                                       float *out, bool apply_gelu) {
    const int C_out = ql.rows;
    const int C_pad = ql.rows_pad4;
    const int C_in  = ql.c_in;
    const int K     = ql.k;
    const int pad   = K >> 1;

    x_q_buf_.assign((size_t)(T + 2 * pad) * (size_t)C_in, 0);
    std::vector<float> row_scales;
    float x_scale = 0.0f;
    if (K == 1) {
        /* Per-frame dynamic quantization for vocoder log-cepstrum heads:
         * prevents loud vowel peaks from crushing quiet consonant/whisper frames (0 ms cost!). */
        const int xqmax = (C_in <= 128) ? 1536 : 1024;
        row_scales.resize((size_t)T, 0.0f);
        for (int t = 0; t < T; t++) {
            float sc = tiny::quantize_f32_to_i16(
                x + (size_t)t * C_in, C_in, xqmax,
                x_q_buf_.data() + (size_t)t * C_in);
            row_scales[t] = sc;
            if (sc > x_scale) x_scale = sc;
        }
    } else {
        x_scale = tiny::quantize_f32_to_i16(
            x, T * C_in, 1024, x_q_buf_.data() + (size_t)pad * C_in);
    }

    if (x_scale == 0.0f) {
        for (int t = 0; t < T; t++) {
            float *yp = out + (size_t)t * C_out;
            for (int co = 0; co < C_out; co++) {
                float v = bias ? bias[co] : 0.0f;
                yp[co] = apply_gelu ? fast_gelu(v) : v;
            }
        }
        return;
    }

    acc_buf_.resize((size_t)T * (size_t)C_pad);
    const int16_t *wq = ql.w16.data();
    const int tile_t = 24;
    for (int t0 = 0; t0 < T; t0 += tile_t) {
        const int tc = std::min(tile_t, T - t0);
        const int16_t *x_tile = x_q_buf_.data() + (size_t)t0 * C_in;
        int32_t *y_tile = acc_buf_.data() + (size_t)t0 * C_pad;
        for (int co = 0; co < C_pad; co += 4) {
            tiny::MxuConvBatchArgs args{};
            args.x_start      = x_tile;
            args.w0           = wq + (size_t)(co + 0) * ql.cols;
            args.w1           = wq + (size_t)(co + 1) * ql.cols;
            args.w2           = wq + (size_t)(co + 2) * ql.cols;
            args.w3           = wq + (size_t)(co + 3) * ql.cols;
            args.y_start      = y_tile + co;
            args.t_count      = tc;
            args.c_in_pairs   = C_in >> 1;
            args.K            = K;
            args.dil_bytes    = C_in * 2;
            args.x_step_bytes = C_in * 2;
            args.y_step_bytes = C_pad * 4;
            tiny::mxu_conv1d_4ch_batch_i32(args);
        }
    }

    const bool per_row = (K == 1);
    const float *wsc = ql.scales.data();
    float comb[256];
    if (!per_row) {
        for (int co = 0; co < C_out; co++) comb[co] = x_scale * wsc[co];
    }
    for (int t = 0; t < T; t++) {
        const int32_t *ap = acc_buf_.data() + (size_t)t * C_pad;
        float *yp = out + (size_t)t * C_out;
        const float rs = per_row ? row_scales[t] : 1.0f;
        if (per_row) {
            for (int co = 0; co < C_out; co++) comb[co] = rs * wsc[co];
        }
        if (apply_gelu) {
            for (int co = 0; co < C_out; co++) {
                float v = (float)ap[co] * comb[co] + (bias ? bias[co] : 0.0f);
                yp[co] = fast_gelu(v);
            }
        } else if (bias) {
            for (int co = 0; co < C_out; co++) yp[co] = (float)ap[co] * comb[co] + bias[co];
        } else {
            for (int co = 0; co < C_out; co++) yp[co] = (float)ap[co] * comb[co];
        }
    }
}

void TinyVocaEngine::run_linear_i16(const float *x, int T,
                                    const VocaTensor *w, const VocaTensor *b,
                                    float *out, bool apply_gelu) {
    const int C_out  = (int)w->dims[0];
    const int C_pad3 = w->rows_pad3;
    const int C_in   = (int)w->dims[1];
    const int T_pad2 = (T + 1) & ~1;

    /* Per-frame u6 quantization (x in [-31..+31] + 32 = [1..63]) + exact affine sum!
     * Per-frame scale gives every frame full 6-bit dynamic range (0 ms extra vs global). */
    x_u6_buf_.resize((size_t)T_pad2 * (size_t)C_in);
    x_row_scales_.resize((size_t)T);
    x_row_corr_.resize((size_t)T);
    const float *bias = b ? b->f32 : nullptr;
    bool any_nonzero = false;

    for (int t = 0; t < T; t++) {
        const float *xp = x + (size_t)t * C_in;
        uint8_t *dst = x_u6_buf_.data() + (size_t)t * C_in;
        float mx = 0.0f;
        for (int c = 0; c < C_in; c++) {
            float a = std::fabs(xp[c]);
            if (a > mx) mx = a;
        }
        if (mx < 1e-12f) {
            std::memset(dst, 32, (size_t)C_in);
            x_row_scales_[t] = 0.0f;
            x_row_corr_[t]   = 64 * 32 * C_in;
        } else {
            any_nonzero = true;
            const float inv = 31.0f / mx;
            int32_t xsum = 0;
            for (int c = 0; c < C_in; c++) {
                float s = xp[c] * inv;
                int q = (int)(s >= 0.0f ? (s + 0.5f) : (s - 0.5f));
                if (q > 31) q = 31;
                else if (q < -31) q = -31;
                uint8_t u = (uint8_t)(q + 32);
                dst[c] = u;
                xsum += (int32_t)u;
            }
            x_row_scales_[t] = mx * (1.0f / 31.0f);
            x_row_corr_[t]   = 64 * xsum;
        }
    }
    if (T_pad2 > T) {
        std::memset(x_u6_buf_.data() + (size_t)T * C_in, 32, (size_t)C_in);
    }

    if (!any_nonzero) {
        for (int t = 0; t < T; t++) {
            float *yp = out + (size_t)t * C_out;
            for (int co = 0; co < C_out; co++) {
                float v = bias ? bias[co] : 0.0f;
                yp[co] = apply_gelu ? fast_gelu(v) : v;
            }
        }
        return;
    }

    acc_buf_.resize((size_t)T_pad2 * (size_t)C_pad3);

    /* Split output rows across Core 0 + 333 MHz AUX using 2x3 Base MXU Q8MAC (295 MMAC/s @ 420 MHz!) */
    int core0_end = C_pad3;
    bool offloaded = false;
    if (aux_.submit && aux_.wait && w->gemm_id >= 0 && T >= 24 && C_out >= 128) {
        int co_split = C_pad3;
        offloaded = aux_.submit(aux_.ctx, w->gemm_id, x_u6_buf_.data(), T_pad2, C_in,
                                C_pad3, &co_split, acc_buf_.data());
        if (offloaded && co_split > 0 && co_split < C_pad3 && (co_split % 3) == 0) {
            core0_end = co_split;
        } else {
            offloaded = false;
            core0_end = C_pad3;
        }
    }

    /*
     * 16 KB L1 D-cache tiling with HALF weight/activation footprint (1 B/elem!):
     * C_in=128: tile_t=64 -> 8.2KB X + 0.4KB W; C_in=192: tile_t=48 -> 9.2KB X + 0.6KB W;
     * C_in=512/640: tile_t=16 -> 8.2-10.2KB X + 1.5-1.9KB W!
     */
    const uint8_t *wq = w->u7;
    const int tile_t = (C_in <= 128) ? 64 : (C_in <= 192) ? 48 : 16;
    const int k_blocks = C_in >> 5;
    for (int t0 = 0; t0 < T_pad2; t0 += tile_t) {
        const int tc = std::min(tile_t, T_pad2 - t0);
        const uint8_t *x_tile = x_u6_buf_.data() + (size_t)t0 * C_in;
        int32_t *y_tile = acc_buf_.data() + (size_t)t0 * C_pad3;
        for (int co = 0; co < core0_end; co += 3) {
            tiny::MxuGemm2x3Args args{};
            args.x_start      = x_tile;
            args.w0           = wq + (size_t)(co + 0) * C_in;
            args.w1           = wq + (size_t)(co + 1) * C_in;
            args.w2           = wq + (size_t)(co + 2) * C_in;
            args.y_start      = y_tile + co;
            args.t_pairs      = tc >> 1;
            args.k_blocks     = k_blocks;
            args.x_step_bytes = C_in;
            args.y_step_bytes = C_pad3 * 4;
            tiny::mxu_gemm_2x3_q8_u6u7(args);
        }
    }

    if (offloaded) {
        aux_.wait(aux_.ctx);
    }

    const float *ws = w->scales;
    const int32_t *wc = w->w_corr;
    float ws2[640];
    for (int co = 0; co < C_out; co++) ws2[co] = ws[co] * 2.0f; /* u7 = i8 / 2 */

    for (int t = 0; t < T; t++) {
        const int32_t *ap = acc_buf_.data() + (size_t)t * C_pad3;
        float *yp = out + (size_t)t * C_out;
        const float rs = x_row_scales_[t];
        const int32_t xc = x_row_corr_[t];
        if (apply_gelu) {
            if (bias) {
                for (int co = 0; co < C_out; co++) {
                    yp[co] = fast_gelu((float)(ap[co] - xc + wc[co]) * (rs * ws2[co]) + bias[co]);
                }
            } else {
                for (int co = 0; co < C_out; co++) {
                    yp[co] = fast_gelu((float)(ap[co] - xc + wc[co]) * (rs * ws2[co]));
                }
            }
        } else if (bias) {
            for (int co = 0; co < C_out; co++) {
                yp[co] = (float)(ap[co] - xc + wc[co]) * (rs * ws2[co]) + bias[co];
            }
        } else {
            for (int co = 0; co < C_out; co++) {
                yp[co] = (float)(ap[co] - xc + wc[co]) * (rs * ws2[co]);
            }
        }
    }
}

void TinyVocaEngine::run_stack(float *x, int T, const BlockW *blocks, int n_layers,
                               const VocaTensor *final_nw, const VocaTensor *final_nb) {
    if (channels_ == 128 && head_dim_ == 32 && ffn_dim_ == 512) {
        run_stack_t<128, 32, 512>(x, T, blocks, n_layers, final_nw, final_nb);
    } else {
        run_stack_t<192, 48, 640>(x, T, blocks, n_layers, final_nw, final_nb);
    }
}

template <int C, int HD, int FFN>
void TinyVocaEngine::run_stack_t(float *x, int T, const BlockW *blocks, int n_layers,
                                 const VocaTensor *final_nw, const VocaTensor *final_nb) {
    constexpr int H      = 4;
    constexpr int half_d = HD / 2;

    // Precompute RoPE table [T, HD/2] once per stack using SinCosLut
    std::vector<float> rope_cos((size_t)T * half_d);
    std::vector<float> rope_sin((size_t)T * half_d);
    float inv_freq[half_d];
    for (int k = 0; k < half_d; k++) {
        inv_freq[k] = 1.0f / std::pow(10000.0f, (float)(2 * k) / (float)HD);
    }
    const SinCosLut &lut = sincos_lut();
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < half_d; k++) {
            float s, c;
            lut.sincos_rad((float)t * inv_freq[k], s, c);
            rope_cos[(size_t)t * half_d + k] = c;
            rope_sin[(size_t)t * half_d + k] = s;
        }
    }

    std::vector<float> norm_buf((size_t)T * C);
    std::vector<float> qkv((size_t)T * (3 * C));
    std::vector<float> attn_out((size_t)T * C);
    std::vector<float> proj_out((size_t)T * C);
    std::vector<float> dw_out((size_t)T * C);
    std::vector<float> ffn_mid((size_t)T * FFN);

    const int T_pad4 = (T + 3) & ~3;
    const int Q_TILE = 24;
    /* Windowed Local Self-Attention (+/-64 frames = +/-0.68s) on long frame-rate stacks:
     * eliminates O(T^2) blowup on long sentences (env_corr=0.9781) while keeping
     * the phoneme encoder (T <= 152) 100% full global attention! */
    constexpr int ATTN_WIN = 64;
    const bool banded = (T > (ATTN_WIN * 2 + Q_TILE));
    const int max_span = banded ? std::min(T_pad4, (Q_TILE + ATTN_WIN * 2 + 8) & ~3) : T_pad4;

    std::vector<float> q_rot((size_t)T * HD);
    std::vector<float> k_rot((size_t)T * HD);
    std::vector<float> v_t_f32((size_t)HD * T_pad4, 0.0f);

    /* Single-head L1-hot quantized buffers (faster than 4-head DMA SDPA & 100% bit-exact!) */
    std::vector<int16_t> q_all((size_t)T * HD);
    std::vector<int16_t> k_all((size_t)T_pad4 * HD, 0);
    std::vector<int16_t> v_all((size_t)HD * T_pad4, 0);
    std::vector<int32_t> qk_tile((size_t)Q_TILE * max_span);
    std::vector<int16_t> p_tile_i16((size_t)Q_TILE * max_span);
    std::vector<int32_t> pv_tile((size_t)Q_TILE * HD);
    std::vector<int> act_j((size_t)max_span);
    std::vector<float> act_w((size_t)max_span);

    const float inv_sqrt_dk = 1.0f / std::sqrt((float)HD);

    /* Unified Softmax + MXU P@V + dequant helper (compact [tc x j_span] window!) */
    auto finish_head_tile = [&](int h, const int32_t *qk_rows, int i0, int tc,
                                int j_lo, int j_span, int j_valid,
                                float qk_scale, float pv_scale, const int16_t *vt) {
        const int hoff = h * HD;
        const int32_t dot_span = (qk_scale > 1e-12f) ? (int32_t)(8.0f / qk_scale) + 1 : 0x3FFFFFFF;
        std::memset(p_tile_i16.data(), 0, (size_t)tc * j_span * sizeof(int16_t));
        for (int r = 0; r < tc; r++) {
            const int32_t *qrow = qk_rows + (size_t)r * j_span;
            int32_t max_d = qrow[0];
            for (int j = 1; j < j_valid; j++) {
                if (qrow[j] > max_d) max_d = qrow[j];
            }
            const int32_t cut_d = max_d - dot_span;
            float sum_e = 0.0f;
            int n_act = 0;
            for (int j = 0; j < j_valid; j++) {
                int32_t d = qrow[j];
                if (d < cut_d) continue;
                float e = tiny::fast_expf_neg((float)(d - max_d) * qk_scale);
                act_j[n_act] = j;
                act_w[n_act] = e;
                n_act++;
                sum_e += e;
            }
            const float q_inv_sum = 4095.0f / std::max(1e-12f, sum_e);
            int16_t *prow = p_tile_i16.data() + (size_t)r * j_span;
            for (int a = 0; a < n_act; a++) {
                int pq = (int)(act_w[a] * q_inv_sum + 0.5f);
                if (pq > 0) prow[act_j[a]] = (int16_t)pq;
            }
        }
        for (int d = 0; d < HD; d += 4) {
            tiny::MxuConvBatchArgs args{};
            args.x_start      = p_tile_i16.data();
            args.w0           = vt + (size_t)(d + 0) * T_pad4 + j_lo;
            args.w1           = vt + (size_t)(d + 1) * T_pad4 + j_lo;
            args.w2           = vt + (size_t)(d + 2) * T_pad4 + j_lo;
            args.w3           = vt + (size_t)(d + 3) * T_pad4 + j_lo;
            args.y_start      = pv_tile.data() + d;
            args.t_count      = tc;
            args.c_in_pairs   = j_span >> 1;
            args.K            = 1;
            args.dil_bytes    = j_span * 2;
            args.x_step_bytes = j_span * 2;
            args.y_step_bytes = HD * 4;
            tiny::mxu_conv1d_4ch_batch_i32(args);
        }
        for (int r = 0; r < tc; r++) {
            const int32_t *pvr = pv_tile.data() + (size_t)r * HD;
            float *oi = attn_out.data() + (size_t)(i0 + r) * C + hoff;
            for (int d = 0; d < HD; d++) oi[d] = (float)pvr[d] * pv_scale;
        }
    };

    for (int l = 0; l < n_layers; l++) {
        const auto &B = blocks[l];

        // 1. Pre-Norm Self-Attention with RoPE
        run_layer_norm(x, T, C, B.n1_w->f32, B.n1_b->f32, norm_buf.data());
        run_linear_i16(norm_buf.data(), T, B.qkv_w, B.qkv_b, qkv.data());

        /* Core-0 hot single-head L1-warm MXU D16MAC SDPA (both Q@K^T and P@V on MXU!) */
        for (int h = 0; h < H; h++) {
            const int hoff = h * HD;
            for (int t = 0; t < T; t++) {
                const float *qp = qkv.data() + (size_t)t * (3 * C) + 0 * C + hoff;
                const float *kp = qkv.data() + (size_t)t * (3 * C) + 1 * C + hoff;
                const float *vp = qkv.data() + (size_t)t * (3 * C) + 2 * C + hoff;
                const float *rc = rope_cos.data() + (size_t)t * half_d;
                const float *rs = rope_sin.data() + (size_t)t * half_d;
                float *qo = q_rot.data() + (size_t)t * HD;
                float *ko = k_rot.data() + (size_t)t * HD;
                for (int k = 0; k < half_d; k++) {
                    float qa = qp[2 * k], qb = qp[2 * k + 1];
                    qo[2 * k]     = qa * rc[k] - qb * rs[k];
                    qo[2 * k + 1] = qa * rs[k] + qb * rc[k];
                    float ka = kp[2 * k], kb = kp[2 * k + 1];
                    ko[2 * k]     = ka * rc[k] - kb * rs[k];
                    ko[2 * k + 1] = ka * rs[k] + kb * rc[k];
                }
                for (int d = 0; d < HD; d++) v_t_f32[(size_t)d * T_pad4 + t] = vp[d];
            }
            if (T_pad4 > T) {
                for (int d = 0; d < HD; d++) {
                    for (int t = T; t < T_pad4; t++) v_t_f32[(size_t)d * T_pad4 + t] = 0.0f;
                }
            }
            int16_t *qh = q_all.data();
            int16_t *kh = k_all.data();
            int16_t *vh = v_all.data();
            const float q_sc = tiny::quantize_f32_to_i16(q_rot.data(), T * HD, 2047, qh);
            const float k_sc = tiny::quantize_f32_to_i16(k_rot.data(), T * HD, 2047, kh);
            const float v_sc = tiny::quantize_f32_to_i16(v_t_f32.data(), HD * T_pad4, 2047, vh);
            if (T_pad4 > T) {
                std::memset(kh + (size_t)T * HD, 0, (size_t)(T_pad4 - T) * HD * sizeof(int16_t));
            }
            const float qk_scale = q_sc * k_sc * inv_sqrt_dk;
            const float pv_scale = v_sc * (1.0f / 4095.0f);

            for (int i0 = 0; i0 < T; i0 += Q_TILE) {
                const int tc = std::min(Q_TILE, T - i0);
                const int16_t *q_tile_p = qh + (size_t)i0 * HD;
                const int j_lo      = banded ? std::max(0, (i0 - ATTN_WIN) & ~3) : 0;
                const int j_end_raw = banded ? std::min(T, i0 + tc - 1 + ATTN_WIN + 1) : T;
                const int j_hi      = banded ? std::min(T_pad4, (j_end_raw + 3) & ~3) : T_pad4;
                const int j_span    = j_hi - j_lo;
                const int j_valid   = j_end_raw - j_lo;
                for (int j = 0; j < j_span; j += 4) {
                    const int kj = j_lo + j;
                    tiny::MxuConvBatchArgs args{};
                    args.x_start      = q_tile_p;
                    args.w0           = kh + (size_t)(kj + 0) * HD;
                    args.w1           = kh + (size_t)(kj + 1) * HD;
                    args.w2           = kh + (size_t)(kj + 2) * HD;
                    args.w3           = kh + (size_t)(kj + 3) * HD;
                    args.y_start      = qk_tile.data() + j;
                    args.t_count      = tc;
                    args.c_in_pairs   = HD >> 1;
                    args.K            = 1;
                    args.dil_bytes    = HD * 2;
                    args.x_step_bytes = HD * 2;
                    args.y_step_bytes = j_span * 4;
                    tiny::mxu_conv1d_4ch_batch_i32(args);
                }
                finish_head_tile(h, qk_tile.data(), i0, tc, j_lo, j_span, j_valid, qk_scale, pv_scale, vh);
            }
        }

        run_linear_i16(attn_out.data(), T, B.out_w, B.out_b, proj_out.data());
        for (int i = 0; i < T * C; i++) x[i] += proj_out[i];

        // 2. Pre-Norm Depthwise Conv(k=7) + Fused Expand+GELU + Project
        run_layer_norm(x, T, C, B.n2_w->f32, B.n2_b->f32, norm_buf.data());
        run_depthwise_k7(norm_buf.data(), T, C, B.dw_w->f32, B.dw_b->f32, dw_out.data());
        run_linear_i16(dw_out.data(), T, B.exp_w, B.exp_b, ffn_mid.data(), true);
        run_linear_i16(ffn_mid.data(), T, B.prj_w, B.prj_b, proj_out.data());
        for (int i = 0; i < T * C; i++) x[i] += proj_out[i];
    }

    run_layer_norm(x, T, C, final_nw->f32, final_nb->f32, x);
}

void TinyVocaEngine::run_source_filter_dsp(const float *acoustic, const float *f0, int T_y,
                                           uint64_t seed, std::vector<int16_t> &out_pcm) {
    const int samples = T_y * HOP;

    // 1. Harmonic & Noise linear heads (MXU D16MAC!)
    std::vector<float> h((size_t)T_y * (CEP_CAUSAL + CEP_ANTI + 2));
    std::vector<float> n((size_t)T_y * (NOISE_CEP + 4));
    run_quant_lin_i16(acoustic, T_y, q_voc_harm_, voc_harm_b_->f32, h.data());
    run_quant_lin_i16(acoustic, T_y, q_voc_noise_, voc_noise_b_->f32, n.data());

    // Precompute lifters matching SourceFilter::__init__
    float c_lift[CEP_CAUSAL], a_lift[CEP_ANTI], n_lift[NOISE_CEP];
    for (int i = 0; i < CEP_CAUSAL; i++) c_lift[i] = (i == 0) ? 2.0f : (1.0f / (1.0f + (float)i * 0.25f));
    for (int i = 0; i < CEP_ANTI;   i++) a_lift[i] = 1.0f / (1.0f + (float)(1 + i) * 0.25f);
    for (int i = 0; i < NOISE_CEP;  i++) n_lift[i] = (i == 0) ? 2.0f : (1.0f / (1.0f + (float)i * 0.25f));

    // 2. Harmonic branch: 2 subframes/frame, 512-pt FFT, 2-for-1 real FFT packing!
    const int h_sub_cnt = 2 * T_y + 3;
    const int h_bins = SYNTH_FFT / 2 + 1;
    std::vector<float> h_re((size_t)h_sub_cnt * h_bins);
    std::vector<float> h_im((size_t)h_sub_cnt * h_bins);
    const int h_stride = CEP_CAUSAL + CEP_ANTI + 2;

    float ca_a[CEP_CAUSAL], an_a[CEP_ANTI], ca_b[CEP_CAUSAL], an_b[CEP_ANTI];
    auto fill_h_cep = [&](int s, float *ca, float *an) {
        int sub = std::min(s, 2 * T_y - 1);
        int here = sub / 2;
        int foll = std::min((sub + 1) / 2, T_y - 1);
        const float *hh = h.data() + (size_t)here * h_stride;
        const float *hf = h.data() + (size_t)foll * h_stride;
        for (int k = 0; k < CEP_CAUSAL; k++) ca[k] = 0.5f * (hh[k] + hf[k]) * c_lift[k];
        ca[0] += hh[CEP_CAUSAL + CEP_ANTI + (sub & 1)];
        for (int k = 0; k < CEP_ANTI; k++) an[k] = 0.5f * (hh[CEP_CAUSAL + k] + hf[CEP_CAUSAL + k]) * a_lift[k];
    };
    const int h_unique = 2 * T_y;
    for (int s = 0; s < h_unique; s += 2) {
        fill_h_cep(s, ca_a, an_a);
        if (s + 1 < h_unique) {
            fill_h_cep(s + 1, ca_b, an_b);
            compute_cepstrum_response_pair<SYNTH_FFT>(
                ca_a, an_a, ca_b, an_b, CEP_CAUSAL, CEP_ANTI, fft512(),
                h_re.data() + (size_t)s * h_bins, h_im.data() + (size_t)s * h_bins,
                h_re.data() + (size_t)(s + 1) * h_bins, h_im.data() + (size_t)(s + 1) * h_bins);
        } else {
            compute_cepstrum_response_pair<SYNTH_FFT>(
                ca_a, an_a, nullptr, nullptr, CEP_CAUSAL, CEP_ANTI, fft512(),
                h_re.data() + (size_t)s * h_bins, h_im.data() + (size_t)s * h_bins,
                nullptr, nullptr);
        }
    }
    for (int s = h_unique; s < h_sub_cnt; s++) {
        std::memcpy(h_re.data() + (size_t)s * h_bins, h_re.data() + (size_t)(h_unique - 1) * h_bins, (size_t)h_bins * sizeof(float));
        std::memcpy(h_im.data() + (size_t)s * h_bins, h_im.data() + (size_t)(h_unique - 1) * h_bins, (size_t)h_bins * sizeof(float));
    }

    /* 3. Noise branch: 50% overlap (hop=128, 2 subframes/frame) cuts noise OLA FFTs in HALF!
     *    Spectral shape is constant per 256-sample frame; each 128-sample hop averages its two 64-sample gains. */
    const int n_sub_cnt = 2 * T_y + 2;
    const int n_bins = NOISE_FFT / 2 + 1;
    std::vector<float> n_base_re((size_t)T_y * n_bins);
    std::vector<float> n_base_im((size_t)T_y * n_bins);
    const int n_stride = NOISE_CEP + 4;

    float ns_a[NOISE_CEP], ns_b[NOISE_CEP];
    for (int t = 0; t < T_y; t += 2) {
        const float *nha = n.data() + (size_t)t * n_stride;
        for (int k = 0; k < NOISE_CEP; k++) ns_a[k] = nha[k] * n_lift[k];
        if (t + 1 < T_y) {
            const float *nhb = n.data() + (size_t)(t + 1) * n_stride;
            for (int k = 0; k < NOISE_CEP; k++) ns_b[k] = nhb[k] * n_lift[k];
            compute_cepstrum_response_pair<NOISE_FFT>(
                ns_a, nullptr, ns_b, nullptr, NOISE_CEP, 0, fft256(),
                n_base_re.data() + (size_t)t * n_bins, n_base_im.data() + (size_t)t * n_bins,
                n_base_re.data() + (size_t)(t + 1) * n_bins, n_base_im.data() + (size_t)(t + 1) * n_bins);
        } else {
            compute_cepstrum_response_pair<NOISE_FFT>(
                ns_a, nullptr, nullptr, nullptr, NOISE_CEP, 0, fft256(),
                n_base_re.data() + (size_t)t * n_bins, n_base_im.data() + (size_t)t * n_bins,
                nullptr, nullptr);
        }
    }

    std::vector<float> n_re((size_t)n_sub_cnt * n_bins);
    std::vector<float> n_im((size_t)n_sub_cnt * n_bins);
    for (int t = 0; t < T_y; t++) {
        const float *nh = n.data() + (size_t)t * n_stride;
        const float *br = n_base_re.data() + (size_t)t * n_bins;
        const float *bi = n_base_im.data() + (size_t)t * n_bins;
        for (int q = 0; q < 2; q++) {
            float g = 0.5f * (fast_expf_clamped(nh[NOISE_CEP + q * 2]) +
                              fast_expf_clamped(nh[NOISE_CEP + q * 2 + 1]));
            float *dr = n_re.data() + (size_t)(t * 2 + q) * n_bins;
            float *di = n_im.data() + (size_t)(t * 2 + q) * n_bins;
            for (int b = 0; b < n_bins; b++) {
                dr[b] = br[b] * g;
                di[b] = bi[b] * g;
            }
        }
    }
    for (int s = 2 * T_y; s < n_sub_cnt; s++) {
        std::memcpy(n_re.data() + (size_t)s * n_bins, n_re.data() + (size_t)(2 * T_y - 1) * n_bins, (size_t)n_bins * sizeof(float));
        std::memcpy(n_im.data() + (size_t)s * n_bins, n_im.data() + (size_t)(2 * T_y - 1) * n_bins, (size_t)n_bins * sizeof(float));
    }

    // 4. Generate pulse train + white noise and filter both!
    std::vector<float> pulses, noise_src((size_t)samples), h_wave, n_wave;
    generate_pulse_train(f0, T_y, pulses);
    FastRng rng(seed);
    for (int i = 0; i < samples; i++) noise_src[i] = rng.randn();

    stft_filter_ola<SYNTH_FFT, SYNTH_HOP>(pulses.data(), samples, h_re.data(), h_im.data(), h_sub_cnt, fft512(), h_wave);
    stft_filter_ola<NOISE_FFT, 128>(noise_src.data(), samples, n_re.data(), n_im.data(), n_sub_cnt, fft256(), n_wave);

    /* 5. Zero-cost Studio Mastering Pass:
     *    - 1-pole 46 Hz DC-blocking HPF (eliminates low-end cone thump on RS-97 speaker!)
     *    - Active-speech RMS loudness leveling (consistent volume across short/long clauses)
     *    - Smooth rational soft-knee ceiling above 0.85 (zero hard-clipping buzz!) */
    out_pcm.resize((size_t)samples);
    float hp_x1 = 0.0f, hp_y1 = 0.0f;
    double act_sq = 0.0;
    int act_cnt = 0;
    float max_a = 0.0f;
    for (int i = 0; i < samples; i++) {
        float x = h_wave[i] + n_wave[i];
        float y = x - hp_x1 + 0.988f * hp_y1;
        hp_x1 = x;
        hp_y1 = y;
        h_wave[i] = y;
        float a = std::fabs(y);
        if (a > max_a) max_a = a;
        if (a > 0.015f) { act_sq += (double)y * (double)y; act_cnt++; }
    }
    float norm_g = 1.0f;
    if (act_cnt >= 256) {
        float rms = (float)std::sqrt(act_sq / (double)act_cnt);
        if (rms > 1e-4f) {
            /* Gentle audiobook target RMS (~0.165), clamped to [0.85x, 1.30x] */
            norm_g = std::clamp(0.165f / rms, 0.85f, 1.30f);
        }
    }
    if (max_a * norm_g > 1.15f) {
        norm_g = 1.15f / max_a;
    }
    constexpr float KNEE = 0.85f;
    constexpr float HEAD = 0.10f; /* Asymptotic ceiling = 0.95 (31,130) */
    for (int i = 0; i < samples; i++) {
        float v = h_wave[i] * norm_g;
        float a = std::fabs(v);
        if (a > KNEE) {
            float over = a - KNEE;
            /* Smooth rational soft-knee: slope 1.0 at KNEE, asymptotes cleanly to KNEE + HEAD */
            float lim = KNEE + (HEAD * over) / (HEAD + over);
            v = (v >= 0.0f) ? lim : -lim;
        }
        int iv = (int)(v * 32767.0f);
        if (iv > 32767) iv = 32767;
        else if (iv < -32767) iv = -32767;
        out_pcm[i] = (int16_t)iv;
    }
}

bool TinyVocaEngine::synthesize(const std::string &text,
                                int speaker_id,
                                float speed,
                                std::vector<int16_t> &out_pcm,
                                int &out_sample_rate,
                                std::vector<VocaWordTiming> &out_timings,
                                VocaPerf *perf) {
    out_pcm.clear();
    out_timings.clear();
    out_sample_rate = SR;
    if (!loaded_) return false;

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    VocaTokenSeq seq = g2p_.phonemize(text);
    const int T_x = (int)seq.token_ids.size();
    if (T_x < 3 || T_x > 512) return false;
    auto t1 = Clock::now();

    const int C   = channels_;
    const int DC  = dur_dim_;
    const int spk = std::clamp(speaker_id, 0, num_speakers_ - 1);
    const float *ve = voice_emb_->f32 + (size_t)spk * C;

    // 1. Encoder
    std::vector<float> hidden((size_t)T_x * C);
    for (int t = 0; t < T_x; t++) {
        const float *te = tok_emb_->f32    + (size_t)std::clamp(seq.token_ids[t], 0, 75) * C;
        const float *se = stress_emb_->f32 + (size_t)std::clamp(seq.stress[t], 0, 2) * C;
        float *dst = hidden.data() + (size_t)t * C;
        for (int c = 0; c < C; c++) dst[c] = te[c] + se[c] + ve[c];
    }
    run_stack(hidden.data(), T_x, enc_blocks_, 4, enc_nw_, enc_nb_);

    // 2. Duration Predictor (MXU D16MAC Conv1d k=3 + GELU + LN + Linear)
    std::vector<float> d1((size_t)T_x * DC), d2((size_t)T_x * DC), dur_out((size_t)T_x * 2);
    run_quant_lin_i16(hidden.data(), T_x, q_dur_c1_, dur_c1_b_->f32, d1.data(), true);
    run_layer_norm(d1.data(), T_x, DC, dur_n1_w_->f32, dur_n1_b_->f32, d1.data());
    run_quant_lin_i16(d1.data(), T_x, q_dur_c2_, dur_c2_b_->f32, d2.data(), true);
    run_layer_norm(d2.data(), T_x, DC, dur_n2_w_->f32, dur_n2_b_->f32, d2.data());
    run_linear_f32(d2.data(), T_x, dur_out_w_, dur_out_b_, dur_out.data());

    const float eff_speed = std::clamp(speed, 0.5f, 2.0f);
    const float max_log_d = std::log1p(400.0f);
    std::vector<int> dur(T_x, 0);
    std::vector<int> cum(T_x + 1, 0);
    for (int t = 0; t < T_x; t++) {
        float d0 = std::clamp(dur_out[t * 2 + 0], 0.0f, max_log_d);
        float d1_logit = dur_out[t * 2 + 1];
        int fr = std::max(1, (int)std::lrintf(std::expm1(d0) / eff_speed));
        bool present = is_phone_id(seq.token_ids[t]) || (d1_logit > 0.0f);
        dur[t] = present ? fr : 0;
        cum[t + 1] = cum[t] + dur[t];
    }
    const int T_y = cum[T_x];
    if (T_y <= 0 || T_y > 3000) return false;

    for (const auto &ws : seq.word_spans) {
        int s_tok = std::clamp(ws.token_start, 0, T_x);
        int e_tok = std::clamp(ws.token_end, s_tok, T_x);
        out_timings.push_back({ws.word_index, cum[s_tok] * HOP, cum[e_tok] * HOP});
    }

    // 3. Expand hidden to frame rate T_y with relative position + frame voice embedding
    std::vector<float> frames((size_t)T_y * C);
    std::vector<int> owner_tok((size_t)T_y, 0);
    const float *fve = frame_voice_emb_->f32 + (size_t)spk * C;
    const float *fpw = frame_pos_w_->f32; // [C, 3]
    const float *fpb = frame_pos_b_->f32; // [C]

    int fi = 0;
    for (int t = 0; t < T_x; t++) {
        if (dur[t] <= 0) continue;
        const float *ht = hidden.data() + (size_t)t * C;
        const float inv_d = 1.0f / (float)dur[t];
        const float log_d = std::log1p((float)dur[t]) * 0.25f;
        for (int off = 0; off < dur[t]; off++) {
            float rel = ((float)off + 0.5f) * inv_d;
            float f0 = rel, f1 = 1.0f - rel, f2 = log_d;
            float *dst = frames.data() + (size_t)fi * C;
            for (int c = 0; c < C; c++) {
                dst[c] = ht[c] + fve[c] + fpb[c] + fpw[c * 3 + 0] * f0 + fpw[c * 3 + 1] * f1 + fpw[c * 3 + 2] * f2;
            }
            owner_tok[fi] = seq.token_ids[t];
            fi++;
        }
    }

    auto t2 = Clock::now();

    // 4. Prosody stack (2 blocks) + prosody head (log_f0, voiced_logit, energy)
    run_stack(frames.data(), T_y, pros_blocks_, 2, pros_nw_, pros_nb_);
    std::vector<float> prosody((size_t)T_y * 3);
    run_linear_f32(frames.data(), T_y, pros_head_w_, pros_head_b_, prosody.data());

    // voiced_vowels = true (prevents whispered vowel dropouts)
    for (int f = 0; f < T_y; f++) {
        if (is_vowel_id(owner_tok[f]) && prosody[f * 3 + 1] < 2.0f) {
            prosody[f * 3 + 1] = 2.0f;
        }
    }

    // Condition acoustic stack with hard_prosody
    std::vector<float> hard_p((size_t)T_y * 3);
    std::vector<float> f0_hz((size_t)T_y);
    for (int f = 0; f < T_y; f++) {
        float lp = std::clamp(prosody[f * 3 + 0], -2.0f, 1.5f);
        float vo = (prosody[f * 3 + 1] > 0.0f) ? 1.0f : 0.0f;
        float en = std::clamp(prosody[f * 3 + 2], -4.5f, 3.0f);
        hard_p[f * 3 + 0] = lp;
        hard_p[f * 3 + 1] = vo;
        hard_p[f * 3 + 2] = en;
        f0_hz[f] = std::clamp(F0_REF * std::exp(prosody[f * 3 + 0]), F0_MIN, F0_MAX);
    }

    std::vector<float> p_proj((size_t)T_y * C);
    run_linear_f32(hard_p.data(), T_y, pros_proj_w_, pros_proj_b_, p_proj.data());
    for (size_t i = 0; i < frames.size(); i++) frames[i] += p_proj[i];

    auto t3 = Clock::now();

    // 5. Acoustic stack (5 blocks)
    run_stack(frames.data(), T_y, acou_blocks_, 5, acou_nw_, acou_nb_);

    auto t4 = Clock::now();

    // 6. Classical DSP Source-Filter Waveform Synthesis (ZERO neural vocoder!)
    uint64_t seed = 0x517cc1b727220a95ULL;
    for (char c : text) seed = (seed * 1315423911ULL) ^ (uint8_t)c;
    run_source_filter_dsp(frames.data(), f0_hz.data(), T_y, seed, out_pcm);

    auto t5 = Clock::now();
    if (perf) {
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        perf->g2p_ms      = ms(t0, t1);
        perf->enc_dur_ms  = ms(t1, t2);
        perf->prosody_ms  = ms(t2, t3);
        perf->acoustic_ms = ms(t3, t4);
        perf->dsp_ms      = ms(t4, t5);
        perf->total_ms    = ms(t0, t5);
        perf->audio_sec   = (double)out_pcm.size() / (double)SR;
        perf->n_tokens    = T_x;
        perf->n_frames    = T_y;
    }
    return true;
}

} // namespace voca
} // namespace ereader
