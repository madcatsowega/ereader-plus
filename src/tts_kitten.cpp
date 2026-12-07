#include "tts_kitten.h"
#include "kitten_mxu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace ereader {
namespace kitten {

static constexpr float PI_F = 3.14159265358979323846f;

KittenTtsBackend::KittenTtsBackend() {
    /* Precompute 20-pt periodic Hann window & DFT cos/sin tables */
    for (int n = 0; n < 20; n++) {
        hann_win_[n] = 0.5f * (1.0f - std::cos(2.0f * PI_F * (float)n / 20.0f));
    }
    for (int k = 0; k < 11; k++) {
        for (int n = 0; n < 20; n++) {
            float ang = 2.0f * PI_F * (float)(k * n) / 20.0f;
            dft_cos_[k][n] = std::cos(ang);
            dft_sin_[k][n] = std::sin(ang);
        }
    }
    /* Precompute 2048-entry sin^2(x) LUT over [0, pi] for 20x faster Snake1D! */
    for (int i = 0; i <= 2048; i++) {
        float s = std::sin(PI_F * (float)i / 2048.0f);
        sin2_lut_[i] = s * s;
    }
}

KittenTtsBackend::~KittenTtsBackend() = default;

float KittenTtsBackend::rand_uniform() {
    uint32_t x = rng_state_;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state_ = x;
    return (float)(x & 0x00FFFFFFU) / 16777216.0f;
}

float KittenTtsBackend::rand_normal() {
    float u1 = std::max(1e-7f, rand_uniform());
    float u2 = rand_uniform();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * PI_F * u2);
}

bool KittenTtsBackend::load(const std::string &k2p_path, const std::string &g2p_path) {
    loaded_ = false;
    tensors_.clear();
    voices_.clear();

    if (!g2p_.load(g2p_path)) {
        std::fprintf(stderr, "KittenTTS: failed to load G2P lexicon %s\n", g2p_path.c_str());
        return false;
    }

    std::ifstream f(k2p_path, std::ios::binary);
    if (!f.is_open()) {
        std::fprintf(stderr, "KittenTTS: failed to open model %s\n", k2p_path.c_str());
        return false;
    }

    char magic[4];
    uint32_t n_tensors = 0;
    f.read(magic, 4);
    f.read((char *)&n_tensors, 4);
    f.read((char *)&num_voices_, 4);
    f.read((char *)&voice_rows_, 4);
    f.read((char *)&voice_dim_, 4);
    if (!f || std::memcmp(magic, "K2P1", 4) != 0 || n_tensors == 0) return false;

    struct DirEntry {
        char name[96];
        uint8_t dtype;
        uint8_t ndim;
        uint16_t pad;
        uint32_t shape[3];
        uint64_t data_offset;
        uint64_t data_bytes;
    };
    static_assert(sizeof(DirEntry) == 128, "DirEntry must be 128 bytes");

    std::vector<DirEntry> dir(n_tensors);
    f.read((char *)dir.data(), (std::streamsize)(n_tensors * sizeof(DirEntry)));
    if (!f) return false;

    /* Load voice packs */
    size_t voice_floats = (size_t)num_voices_ * voice_rows_ * voice_dim_;
    voices_.resize(voice_floats);
    f.read((char *)voices_.data(), (std::streamsize)(voice_floats * sizeof(float)));
    if (!f) return false;

    /* Load tensors */
    for (const auto &de : dir) {
        K2PTensor t;
        t.dtype    = de.dtype;
        t.ndim     = de.ndim;
        t.shape[0] = de.shape[0];
        t.shape[1] = de.shape[1];
        t.shape[2] = de.shape[2];
        t.numel    = t.shape[0] * t.shape[1] * t.shape[2];

        std::string key(de.name, strnlen(de.name, sizeof(de.name)));

        f.seekg((std::streamoff)de.data_offset);
        if (t.dtype == 0) {
            t.f32.resize(t.numel);
            f.read((char *)t.f32.data(), (std::streamsize)(t.numel * sizeof(float)));
        } else {
            uint32_t rows = t.shape[0];
            uint32_t cols = t.numel / rows;
            t.scales.resize(rows);
            t.q8.resize(t.numel);
            f.read((char *)t.scales.data(), (std::streamsize)(rows * sizeof(float)));
            f.read((char *)t.q8.data(), (std::streamsize)t.numel);

            /* Repack 3D Conv1d weights [Cout, Cin, K] -> [Cout, K, Cin] for zero-im2col MXU 1.0! */
            bool is_conv_t = (key.find(".ups.") != std::string::npos ||
                              key.find(".pool.") != std::string::npos);
            if (t.ndim == 3 && !is_conv_t) {
                uint32_t Cout = t.shape[0], Cin = t.shape[1], K = t.shape[2];
                std::vector<int8_t> repacked(t.numel);
                t.row_sum_u8.resize((size_t)Cout * K);
                for (uint32_t co = 0; co < Cout; co++) {
                    for (uint32_t k = 0; k < K; k++) {
                        int8_t *dst = repacked.data() + ((size_t)co * K + k) * Cin;
                        int32_t su = 0;
                        for (uint32_t ci = 0; ci < Cin; ci++) {
                            int8_t v = t.q8[((size_t)co * Cin + ci) * K + k];
                            dst[ci] = v;
                            su += ((int32_t)v + 128);
                        }
                        t.row_sum_u8[(size_t)co * K + k] = su;
                    }
                }
                t.q8.swap(repacked);
                t.is_conv1d_repacked = true;
            } else {
                t.row_sum_u8.resize(rows);
                for (uint32_t r = 0; r < rows; r++) {
                    const int8_t *rp = t.q8.data() + (size_t)r * cols;
                    int32_t s = 0;
                    for (uint32_t c = 0; c < cols; c++) s += ((int32_t)rp[c] + 128);
                    t.row_sum_u8[r] = s;
                }
            }
        }
        if (!f) return false;
        tensors_.emplace(std::move(key), std::move(t));
    }

    mxu_enable_once();
    loaded_ = true;
    std::fprintf(stderr, "KittenTTS: loaded %u tensors, %u voices, %u G2P words\n",
                 n_tensors, num_voices_, g2p_.word_count());
    return true;
}

const K2PTensor *KittenTtsBackend::req(const std::string &name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        std::fprintf(stderr, "KittenTTS MISSING TENSOR: %s\n", name.c_str());
        return nullptr;
    }
    return &it->second;
}

/* =========================================================================
 * Core Math & MXU 1.0 INT8 Accelerated Primitives
 * ========================================================================= */

static inline float sigmoid_f(float x) {
    if (x >= 0.0f) { float z = std::exp(-x); return 1.0f / (1.0f + z); }
    float z = std::exp(x); return z / (1.0f + z);
}

static inline float gelu_new_f(float x) {
    /* Exact HuggingFace Albert gelu_new */
    const float k = 0.7978845608028654f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}

void KittenTtsBackend::linear_1d(const float *x, int in_dim,
                                 const K2PTensor &W, const K2PTensor *B, float *y) const {
    int out_dim = (int)W.shape[0];
    if (W.dtype == 1) {
        alignas(4) int8_t aq_stack[1536];
        std::vector<int8_t> aq_heap;
        int8_t *aq = aq_stack;
        if (in_dim > 1536) { aq_heap.resize(in_dim); aq = aq_heap.data(); }
        int32_t sum_au = 0;
        float asc = quantize_act_q8(x, in_dim, aq, &sum_au);

        if (asc == 0.0f) {
            for (int o = 0; o < out_dim; o++) y[o] = B ? B->f32[o] : 0.0f;
            return;
        }
        for (int o = 0; o < out_dim; o++) {
            const int8_t *wrow = W.q8.data() + (size_t)o * in_dim;
            int32_t dot = dot_q8_q8(wrow, aq, in_dim, W.row_sum_u8[o], sum_au);
            float v = (float)dot * (W.scales[o] * asc);
            y[o] = B ? (v + B->f32[o]) : v;
        }
    } else {
        for (int o = 0; o < out_dim; o++) {
            const float *wrow = W.f32.data() + (size_t)o * in_dim;
            float s = B ? B->f32[o] : 0.0f;
            for (int i = 0; i < in_dim; i++) s += wrow[i] * x[i];
            y[o] = s;
        }
    }
}

void KittenTtsBackend::linear_seq(const float *x, int T, int in_dim,
                                  const K2PTensor &W, const K2PTensor *B, float *y) const {
    int out_dim = (int)W.shape[0];
    for (int t = 0; t < T; t++) {
        linear_1d(x + (size_t)t * in_dim, in_dim, W, B, y + (size_t)t * out_dim);
    }
}

void KittenTtsBackend::layer_norm(const float *x, int dim,
                                  const float *gamma, const float *beta,
                                  float eps, float *y) const {
    float mean = 0.0f;
    for (int i = 0; i < dim; i++) mean += x[i];
    mean /= (float)dim;
    float var = 0.0f;
    for (int i = 0; i < dim; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)dim;
    float inv_std = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < dim; i++) {
        float n = (x[i] - mean) * inv_std;
        if (gamma) n *= gamma[i];
        if (beta)  n += beta[i];
        y[i] = n;
    }
}

void KittenTtsBackend::instance_norm_adain(float *x, int C, int T, const float *style,
                                           const K2PTensor &fc_w, const K2PTensor &fc_b,
                                           const K2PTensor *norm_w, const K2PTensor *norm_b) const {
    /* h = fc(style) -> [2*C]: first C = gamma, second C = beta */
    std::vector<float> h((size_t)(2 * C));
    linear_1d(style, (int)fc_w.shape[1], fc_w, &fc_b, h.data());

    for (int c = 0; c < C; c++) {
        float *row = x + (size_t)c * T;
        float mean = 0.0f;
        for (int t = 0; t < T; t++) mean += row[t];
        mean /= (float)T;
        float var = 0.0f;
        for (int t = 0; t < T; t++) {
            float d = row[t] - mean;
            var += d * d;
        }
        var /= (float)T;
        float inv_std = 1.0f / std::sqrt(var + 1e-5f);
        float nw = norm_w ? norm_w->f32[c] : 1.0f;
        float nb = norm_b ? norm_b->f32[c] : 0.0f;
        float g1 = 1.0f + h[c];
        float b1 = h[C + c];
        /* Fuse: (1 + gamma) * (nw * (x - mean)*inv_std + nb) + beta */
        float scale = g1 * nw * inv_std;
        float bias  = g1 * nb + b1;
        for (int t = 0; t < T; t++) {
            row[t] = (row[t] - mean) * scale + bias;
        }
    }
}

void KittenTtsBackend::conv1d(const float *x, int Cin, int Tin,
                              const K2PTensor &W, const K2PTensor *B,
                              int stride, int pad, int dilation,
                              std::vector<float> &out, int &Tout) const {
    int Cout = (int)W.shape[0];
    int K    = (int)W.shape[2];
    int eff_k = (K - 1) * dilation + 1;
    Tout = (Tin + 2 * pad - eff_k) / stride + 1;
    if (Tout < 1) Tout = 1;
    out.assign((size_t)Cout * Tout, 0.0f);

    if (W.dtype == 1 && W.is_conv1d_repacked) {
        /*
         * Zero-im2col Q8 Conv1D:
         *  1. Quantize x[Cin, Tin] ONCE into xq[Tin, Cin] (contiguous Cin per timestep!)
         *  2. Accumulate all K kernel taps directly into int32 using Base MXU 1.0 Q8MUL!
         */
        float mx = 0.0f;
        const size_t total_in = (size_t)Cin * Tin;
        for (size_t i = 0; i < total_in; i++) {
            float a = std::fabs(x[i]);
            if (a > mx) mx = a;
        }
        if (mx < 1e-10f) {
            if (B) {
                for (int co = 0; co < Cout; co++) {
                    float bv = B->f32[co];
                    float *orow = out.data() + (size_t)co * Tout;
                    for (int to = 0; to < Tout; to++) orow[to] = bv;
                }
            }
            return;
        }

        const float asc = mx / 127.0f;
        const float inv = 127.0f / mx;
        std::vector<int8_t> xq((size_t)Tin * Cin);
        std::vector<int32_t> x_sum_u8((size_t)Tin, 0);
        for (int t = 0; t < Tin; t++) {
            int8_t *dst = xq.data() + (size_t)t * Cin;
            int32_t su = 0;
            for (int ci = 0; ci < Cin; ci++) {
                int v = (int)std::lrintf(x[(size_t)ci * Tin + t] * inv);
                if (v > 127) v = 127;
                else if (v < -127) v = -127;
                dst[ci] = (int8_t)v;
                su += (v + 128);
            }
            x_sum_u8[t] = su;
        }

        /* L1-cache-tiled Q8 Conv1D: keep both xq[tb..tb+31] and W[co] hot in 16 KB L1 D$! */
        constexpr int TILE_T = 32;
        for (int tb = 0; tb < Tout; tb += TILE_T) {
            int te = std::min(Tout, tb + TILE_T);
            for (int co = 0; co < Cout; co++) {
                const float wsc = W.scales[co] * asc;
                const float bv  = B ? B->f32[co] : 0.0f;
                const int8_t  *w_co  = W.q8.data() + (size_t)co * K * Cin;
                const int32_t *su_co = W.row_sum_u8.data() + (size_t)co * K;
                float *orow = out.data() + (size_t)co * Tout;

                for (int to = tb; to < te; to++) {
                    int base_ti = to * stride - pad;
                    int32_t acc = 0;
                    for (int k = 0; k < K; k++) {
                        int ti = base_ti + k * dilation;
                        if ((unsigned)ti < (unsigned)Tin) {
                            acc += dot_q8_q8(w_co + (size_t)k * Cin,
                                             xq.data() + (size_t)ti * Cin,
                                             Cin, su_co[k], x_sum_u8[ti]);
                        }
                    }
                    orow[to] = bv + (float)acc * wsc;
                }
            }
        }
        return;
    }

    /* F32 path (small final layers: conv_post, F0_conv, N_conv, F0_proj, N_proj) */
    int col_len = Cin * K;
    std::vector<float> col((size_t)col_len);
    for (int to = 0; to < Tout; to++) {
        int base_ti = to * stride - pad;
        for (int ci = 0; ci < Cin; ci++) {
            const float *xrow = x + (size_t)ci * Tin;
            float *cptr = col.data() + (size_t)ci * K;
            for (int k = 0; k < K; k++) {
                int ti = base_ti + k * dilation;
                cptr[k] = (ti >= 0 && ti < Tin) ? xrow[ti] : 0.0f;
            }
        }
        for (int co = 0; co < Cout; co++) {
            const float *wrow = W.f32.data() + (size_t)co * col_len;
            float s = B ? B->f32[co] : 0.0f;
            for (int i = 0; i < col_len; i++) s += wrow[i] * col[i];
            out[(size_t)co * Tout + to] = s;
        }
    }
}

void KittenTtsBackend::conv_transpose1d(const float *x, int Cin, int Tin,
                                        const K2PTensor &W, const K2PTensor *B,
                                        int stride, int pad, int out_pad, int groups,
                                        std::vector<float> &out, int &Tout) const {
    int K = (int)W.shape[2];
    int Cout = (groups == Cin) ? Cin : (int)W.shape[1];
    Tout = (Tin - 1) * stride - 2 * pad + K + out_pad;
    out.assign((size_t)Cout * Tout, 0.0f);

    if (B) {
        for (int co = 0; co < Cout; co++) {
            float bv = B->f32[co];
            float *orow = out.data() + (size_t)co * Tout;
            for (int to = 0; to < Tout; to++) orow[to] = bv;
        }
    }

    if (groups == Cin) {
        /* Depthwise ConvTranspose1d (W shape [Cin, 1, K]) */
        for (int c = 0; c < Cin; c++) {
            const float *xrow = x + (size_t)c * Tin;
            float *orow = out.data() + (size_t)c * Tout;
            float wk[16];
            for (int k = 0; k < K; k++) {
                wk[k] = (W.dtype == 1) ? ((float)W.q8[(size_t)c * K + k] * W.scales[c])
                                       : W.f32[(size_t)c * K + k];
            }
            for (int ti = 0; ti < Tin; ti++) {
                float xv = xrow[ti];
                int base_to = ti * stride - pad;
                for (int k = 0; k < K; k++) {
                    int to = base_to + k;
                    if (to >= 0 && to < Tout) orow[to] += xv * wk[k];
                }
            }
        }
        return;
    }

    /* Full ConvTranspose1d (W shape [Cin, Cout, K]) */
    for (int ci = 0; ci < Cin; ci++) {
        const float *xrow = x + (size_t)ci * Tin;
        if (W.dtype == 1) {
            float sc = W.scales[ci];
            const int8_t *w_ci = W.q8.data() + (size_t)ci * Cout * K;
            for (int ti = 0; ti < Tin; ti++) {
                float xv = xrow[ti] * sc;
                if (xv == 0.0f) continue;
                int base_to = ti * stride - pad;
                for (int co = 0; co < Cout; co++) {
                    const int8_t *wk = w_ci + (size_t)co * K;
                    float *orow = out.data() + (size_t)co * Tout;
                    int k0 = std::max(0, -base_to);
                    int k1 = std::min(K, Tout - base_to);
                    for (int k = k0; k < k1; k++) {
                        orow[base_to + k] += xv * (float)wk[k];
                    }
                }
            }
        } else {
            const float *w_ci = W.f32.data() + (size_t)ci * Cout * K;
            for (int ti = 0; ti < Tin; ti++) {
                float xv = xrow[ti];
                if (xv == 0.0f) continue;
                int base_to = ti * stride - pad;
                for (int co = 0; co < Cout; co++) {
                    const float *wk = w_ci + (size_t)co * K;
                    float *orow = out.data() + (size_t)co * Tout;
                    int k0 = std::max(0, -base_to);
                    int k1 = std::min(K, Tout - base_to);
                    for (int k = k0; k < k1; k++) {
                        orow[base_to + k] += xv * wk[k];
                    }
                }
            }
        }
    }
}

void KittenTtsBackend::bilstm(const float *x, int T, int in_dim, int hid,
                              const std::string &prefix, std::vector<float> &out) const {
    /* Input x: [T, in_dim], Output out: [T, 2*hid] */
    out.assign((size_t)T * (2 * hid), 0.0f);

    auto run_dir = [&](bool rev) {
        std::string suf = rev ? "_reverse" : "";
        const K2PTensor *w_ih = req(prefix + ".weight_ih_l0" + suf);
        const K2PTensor *w_hh = req(prefix + ".weight_hh_l0" + suf);
        const K2PTensor *b_ih = req(prefix + ".bias_ih_l0" + suf);
        const K2PTensor *b_hh = req(prefix + ".bias_hh_l0" + suf);
        if (!w_ih || !w_hh || !b_ih || !b_hh) return;

        int gdim = 4 * hid;
        std::vector<float> h((size_t)hid, 0.0f);
        std::vector<float> c((size_t)hid, 0.0f);
        std::vector<float> g_ih((size_t)gdim);
        std::vector<float> g_hh((size_t)gdim);

        for (int step = 0; step < T; step++) {
            int t = rev ? (T - 1 - step) : step;
            linear_1d(x + (size_t)t * in_dim, in_dim, *w_ih, b_ih, g_ih.data());
            linear_1d(h.data(), hid, *w_hh, b_hh, g_hh.data());

            for (int j = 0; j < hid; j++) {
                float ig = sigmoid_f(g_ih[j]           + g_hh[j]);
                float fg = sigmoid_f(g_ih[hid + j]     + g_hh[hid + j]);
                float gg = std::tanh(g_ih[2 * hid + j] + g_hh[2 * hid + j]);
                float og = sigmoid_f(g_ih[3 * hid + j] + g_hh[3 * hid + j]);
                c[j] = fg * c[j] + ig * gg;
                h[j] = og * std::tanh(c[j]);
            }
            float *dst = out.data() + (size_t)t * (2 * hid) + (rev ? hid : 0);
            std::memcpy(dst, h.data(), (size_t)hid * sizeof(float));
        }
    };

    run_dir(false);
    run_dir(true);
}

/* =========================================================================
 * High-Level Model Blocks
 * ========================================================================= */

void KittenTtsBackend::run_text_encoder(const std::vector<int> &tok, std::vector<float> &t_en) const {
    const int T = (int)tok.size();
    const int C = 192;
    const K2PTensor *emb = req("text_encoder.embedding.weight");

    /* [C, T] */
    std::vector<float> x((size_t)C * T);
    for (int t = 0; t < T; t++) {
        int id = std::max(0, std::min((int)emb->shape[0] - 1, tok[t]));
        const float *row = emb->f32.data() + (size_t)id * C;
        for (int c = 0; c < C; c++) x[(size_t)c * T + t] = row[c];
    }

    /* 2 CNN blocks: Conv1d(192->192, k=5, p=2) -> LayerNorm(192) -> LeakyReLU(0.2) */
    for (int i = 0; i < 2; i++) {
        std::string pfx = "text_encoder.cnn." + std::to_string(i);
        const K2PTensor *cw = req(pfx + ".0.weight");
        const K2PTensor *cb = req(pfx + ".0.bias");
        const K2PTensor *lg = req(pfx + ".1.gamma");
        const K2PTensor *lb = req(pfx + ".1.beta");

        std::vector<float> y;
        int Tout = 0;
        conv1d(x.data(), C, T, *cw, cb, 1, 2, 1, y, Tout);

        /* LayerNorm over channels C at each timestep t + LeakyReLU(0.2) */
        std::vector<float> tmp((size_t)C), norm((size_t)C);
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < C; c++) tmp[c] = y[(size_t)c * T + t];
            layer_norm(tmp.data(), C, lg->f32.data(), lb->f32.data(), 1e-5f, norm.data());
            for (int c = 0; c < C; c++) {
                float v = norm[c];
                x[(size_t)c * T + t] = (v >= 0.0f) ? v : (0.2f * v);
            }
        }
    }

    /* Transpose [C, T] -> [T, C], run BiLSTM(192 -> 96*2), transpose back to [C, T] */
    std::vector<float> xt((size_t)T * C);
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++) xt[(size_t)t * C + c] = x[(size_t)c * T + t];

    std::vector<float> lstm_out;
    bilstm(xt.data(), T, C, C / 2, "text_encoder.lstm", lstm_out);

    t_en.resize((size_t)C * T);
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++) t_en[(size_t)c * T + t] = lstm_out[(size_t)t * C + c];
}

void KittenTtsBackend::run_albert(const std::vector<int> &tok, std::vector<float> &d_en) const {
    const int T = (int)tok.size();
    const int E = 128;
    const int H = 384;
    const int I = 1024;
    const int n_heads = 6;
    const int head_d  = 64;

    const K2PTensor *w_emb = req("bert.embeddings.word_embeddings.weight");
    const K2PTensor *p_emb = req("bert.embeddings.position_embeddings.weight");
    const K2PTensor *t_emb = req("bert.embeddings.token_type_embeddings.weight");
    const K2PTensor *e_ln_w = req("bert.embeddings.LayerNorm.weight");
    const K2PTensor *e_ln_b = req("bert.embeddings.LayerNorm.bias");

    std::vector<float> emb((size_t)T * E);
    std::vector<float> tmp_e((size_t)E);
    for (int t = 0; t < T; t++) {
        int id = std::max(0, std::min((int)w_emb->shape[0] - 1, tok[t]));
        int pid = std::min(t, (int)p_emb->shape[0] - 1);
        for (int e = 0; e < E; e++) {
            tmp_e[e] = w_emb->f32[(size_t)id * E + e] +
                       p_emb->f32[(size_t)pid * E + e] +
                       t_emb->f32[e]; /* token_type = 0 */
        }
        layer_norm(tmp_e.data(), E, e_ln_w->f32.data(), e_ln_b->f32.data(), 1e-12f, emb.data() + (size_t)t * E);
    }

    /* Map 128 -> 384 */
    std::vector<float> h((size_t)T * H);
    linear_seq(emb.data(), T, E, *req("bert.encoder.embedding_hidden_mapping_in.weight"),
               req("bert.encoder.embedding_hidden_mapping_in.bias"), h.data());

    /* Single shared ALBERT layer repeated 12 times */
    const std::string lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    const K2PTensor *qw = req(lp + ".attention.query.weight"), *qb = req(lp + ".attention.query.bias");
    const K2PTensor *kw = req(lp + ".attention.key.weight"),   *kb = req(lp + ".attention.key.bias");
    const K2PTensor *vw = req(lp + ".attention.value.weight"), *vb = req(lp + ".attention.value.bias");
    const K2PTensor *dw = req(lp + ".attention.dense.weight"), *db = req(lp + ".attention.dense.bias");
    const K2PTensor *alw = req(lp + ".attention.LayerNorm.weight"), *alb = req(lp + ".attention.LayerNorm.bias");
    const K2PTensor *fw1 = req(lp + ".ffn.weight"),            *fb1 = req(lp + ".ffn.bias");
    const K2PTensor *fw2 = req(lp + ".ffn_output.weight"),     *fb2 = req(lp + ".ffn_output.bias");
    const K2PTensor *flw = req(lp + ".full_layer_layer_norm.weight"), *flb = req(lp + ".full_layer_layer_norm.bias");

    std::vector<float> Q((size_t)T * H), K((size_t)T * H), V((size_t)T * H);
    std::vector<float> ctx((size_t)T * H), proj((size_t)T * H);
    std::vector<float> ffn_mid((size_t)T * I), ffn_out((size_t)T * H);
    std::vector<float> scores((size_t)T);
    const float scale = 1.0f / std::sqrt((float)head_d);

    for (int layer = 0; layer < 12; layer++) {
        linear_seq(h.data(), T, H, *qw, qb, Q.data());
        linear_seq(h.data(), T, H, *kw, kb, K.data());
        linear_seq(h.data(), T, H, *vw, vb, V.data());

        for (int hd = 0; hd < n_heads; hd++) {
            int hoff = hd * head_d;
            for (int tq = 0; tq < T; tq++) {
                const float *qvec = Q.data() + (size_t)tq * H + hoff;
                float mx = -1e30f;
                for (int tk = 0; tk < T; tk++) {
                    const float *kvec = K.data() + (size_t)tk * H + hoff;
                    float dot = 0.0f;
                    for (int d = 0; d < head_d; d++) dot += qvec[d] * kvec[d];
                    scores[tk] = dot * scale;
                    if (scores[tk] > mx) mx = scores[tk];
                }
                float sum_e = 0.0f;
                for (int tk = 0; tk < T; tk++) {
                    scores[tk] = std::exp(scores[tk] - mx);
                    sum_e += scores[tk];
                }
                float inv_s = 1.0f / (sum_e + 1e-12f);
                float *cvec = ctx.data() + (size_t)tq * H + hoff;
                std::memset(cvec, 0, (size_t)head_d * sizeof(float));
                for (int tk = 0; tk < T; tk++) {
                    float w = scores[tk] * inv_s;
                    const float *vvec = V.data() + (size_t)tk * H + hoff;
                    for (int d = 0; d < head_d; d++) cvec[d] += w * vvec[d];
                }
            }
        }

        linear_seq(ctx.data(), T, H, *dw, db, proj.data());
        for (int t = 0; t < T; t++) {
            float *ht = h.data() + (size_t)t * H;
            float *pt = proj.data() + (size_t)t * H;
            for (int d = 0; d < H; d++) pt[d] += ht[d];
            layer_norm(pt, H, alw->f32.data(), alb->f32.data(), 1e-12f, ht);
        }

        linear_seq(h.data(), T, H, *fw1, fb1, ffn_mid.data());
        for (float &v : ffn_mid) v = gelu_new_f(v);
        linear_seq(ffn_mid.data(), T, I, *fw2, fb2, ffn_out.data());
        for (int t = 0; t < T; t++) {
            float *ht = h.data() + (size_t)t * H;
            float *ft = ffn_out.data() + (size_t)t * H;
            for (int d = 0; d < H; d++) ft[d] += ht[d];
            layer_norm(ft, H, flw->f32.data(), flb->f32.data(), 1e-12f, ht);
        }
    }

    /* bert_encoder: 384 -> 192, returned as [T, 192] */
    d_en.resize((size_t)T * 192);
    linear_seq(h.data(), T, H, *req("bert_encoder.weight"), req("bert_encoder.bias"), d_en.data());
}

void KittenTtsBackend::run_adain_resblk(const std::string &prefix, const float *x_in,
                                        int Cin, int Tin, const float *style,
                                        bool upsample, bool affine_in,
                                        std::vector<float> &out, int &Cout, int &Tout) const {
    const K2PTensor *c1w = req(prefix + ".conv1.weight"), *c1b = req(prefix + ".conv1.bias");
    const K2PTensor *c2w = req(prefix + ".conv2.weight"), *c2b = req(prefix + ".conv2.bias");
    const K2PTensor *n1fw = req(prefix + ".norm1.fc.weight"), *n1fb = req(prefix + ".norm1.fc.bias");
    const K2PTensor *n2fw = req(prefix + ".norm2.fc.weight"), *n2fb = req(prefix + ".norm2.fc.bias");
    const K2PTensor *n1nw = affine_in ? req(prefix + ".norm1.norm.weight") : nullptr;
    const K2PTensor *n1nb = affine_in ? req(prefix + ".norm1.norm.bias")   : nullptr;
    const K2PTensor *n2nw = affine_in ? req(prefix + ".norm2.norm.weight") : nullptr;
    const K2PTensor *n2nb = affine_in ? req(prefix + ".norm2.norm.bias")   : nullptr;

    Cout = (int)c1w->shape[0];

    /* Residual branch */
    std::vector<float> r(x_in, x_in + (size_t)Cin * Tin);
    instance_norm_adain(r.data(), Cin, Tin, style, *n1fw, *n1fb, n1nw, n1nb);
    for (float &v : r) if (v < 0.0f) v *= 0.2f;

    int Tr = Tin;
    if (upsample) {
        std::vector<float> pooled;
        conv_transpose1d(r.data(), Cin, Tin, *req(prefix + ".pool.weight"), req(prefix + ".pool.bias"),
                         2, 1, 1, Cin, pooled, Tr);
        r.swap(pooled);
    }

    std::vector<float> h1;
    conv1d(r.data(), Cin, Tr, *c1w, c1b, 1, 1, 1, h1, Tout);
    instance_norm_adain(h1.data(), Cout, Tout, style, *n2fw, *n2fb, n2nw, n2nb);
    for (float &v : h1) if (v < 0.0f) v *= 0.2f;

    std::vector<float> h2;
    conv1d(h1.data(), Cout, Tout, *c2w, c2b, 1, 1, 1, h2, Tout);

    /* Shortcut branch */
    std::vector<float> sc;
    if (upsample) {
        sc.resize((size_t)Cin * Tout);
        for (int c = 0; c < Cin; c++) {
            const float *src = x_in + (size_t)c * Tin;
            float *dst = sc.data() + (size_t)c * Tout;
            for (int t = 0; t < Tin; t++) {
                dst[2 * t] = src[t];
                if (2 * t + 1 < Tout) dst[2 * t + 1] = src[t];
            }
        }
    } else {
        sc.assign(x_in, x_in + (size_t)Cin * Tin);
    }

    if (Cin != Cout) {
        std::vector<float> sc_proj;
        int ts = 0;
        conv1d(sc.data(), Cin, Tout, *req(prefix + ".conv1x1.weight"), nullptr, 1, 0, 1, sc_proj, ts);
        sc.swap(sc_proj);
    }

    const float inv_sqrt2 = 0.7071067811865475f;
    out.resize((size_t)Cout * Tout);
    for (size_t i = 0; i < out.size(); i++) {
        out[i] = (h2[i] + sc[i]) * inv_sqrt2;
    }
}

void KittenTtsBackend::run_gen_resblock(const std::string &prefix, const float *x_in,
                                        int C, int T, const float *style,
                                        std::vector<float> &out) const {
    static const int kDil[3] = {1, 3, 5};
    out.assign(x_in, x_in + (size_t)C * T);
    std::vector<float> xt, y;

    for (int j = 0; j < 3; j++) {
        std::string sj = std::to_string(j);
        const K2PTensor *c1w = req(prefix + ".convs1." + sj + ".weight");
        const K2PTensor *c1b = req(prefix + ".convs1." + sj + ".bias");
        const K2PTensor *c2w = req(prefix + ".convs2." + sj + ".weight");
        const K2PTensor *c2b = req(prefix + ".convs2." + sj + ".bias");
        const K2PTensor *a1  = req(prefix + ".alpha1." + sj);
        const K2PTensor *a2  = req(prefix + ".alpha2." + sj);

        int K = (int)c1w->shape[2];
        int pad1 = (K * kDil[j] - kDil[j]) / 2;
        int pad2 = (K - 1) / 2;

        xt = out;
        instance_norm_adain(xt.data(), C, T, style,
                            *req(prefix + ".adain1." + sj + ".fc.weight"),
                            *req(prefix + ".adain1." + sj + ".fc.bias"),
                            req(prefix + ".adain1." + sj + ".norm.weight"),
                            req(prefix + ".adain1." + sj + ".norm.bias"));
        /* Fast LUT Snake1D: x + (1/a) * sin(a * x)^2 (periodic in pi!) */
        const float inv_pi_2048 = 2048.0f / PI_F;
        for (int c = 0; c < C; c++) {
            float alpha = a1->f32[c];
            float inv_a = 1.0f / (alpha + 1e-9f);
            float scale_lut = alpha * inv_pi_2048;
            float *row = xt.data() + (size_t)c * T;
            for (int t = 0; t < T; t++) {
                float u = std::fabs(row[t] * scale_lut);
                int idx = ((int)u) & 2047;
                float frac = u - (float)(int)u;
                float s2 = sin2_lut_[idx] + frac * (sin2_lut_[idx + 1] - sin2_lut_[idx]);
                row[t] += inv_a * s2;
            }
        }
        int T1 = 0;
        conv1d(xt.data(), C, T, *c1w, c1b, 1, pad1, kDil[j], y, T1);

        instance_norm_adain(y.data(), C, T, style,
                            *req(prefix + ".adain2." + sj + ".fc.weight"),
                            *req(prefix + ".adain2." + sj + ".fc.bias"),
                            req(prefix + ".adain2." + sj + ".norm.weight"),
                            req(prefix + ".adain2." + sj + ".norm.bias"));
        for (int c = 0; c < C; c++) {
            float alpha = a2->f32[c];
            float inv_a = 1.0f / (alpha + 1e-9f);
            float scale_lut = alpha * inv_pi_2048;
            float *row = y.data() + (size_t)c * T;
            for (int t = 0; t < T; t++) {
                float u = std::fabs(row[t] * scale_lut);
                int idx = ((int)u) & 2047;
                float frac = u - (float)(int)u;
                float s2 = sin2_lut_[idx] + frac * (sin2_lut_[idx + 1] - sin2_lut_[idx]);
                row[t] += inv_a * s2;
            }
        }
        conv1d(y.data(), C, T, *c2w, c2b, 1, pad2, 1, xt, T1);
        for (size_t i = 0; i < out.size(); i++) out[i] += xt[i];
    }
}

void KittenTtsBackend::run_f0n(const float *en_ct, int F, const float *sp,
                               std::vector<float> &F0, std::vector<float> &N) const {
    /* en_ct is [320, F] -> transpose to [F, 320] for predictor.shared BiLSTM */
    std::vector<float> en_tc((size_t)F * 320);
    for (int f = 0; f < F; f++)
        for (int c = 0; c < 320; c++) en_tc[(size_t)f * 320 + c] = en_ct[(size_t)c * F + f];

    std::vector<float> shared_tc;
    bilstm(en_tc.data(), F, 320, 96, "predictor.shared", shared_tc);

    std::vector<float> shared_ct((size_t)192 * F);
    for (int f = 0; f < F; f++)
        for (int c = 0; c < 192; c++) shared_ct[(size_t)c * F + f] = shared_tc[(size_t)f * 192 + c];

    auto run_branch = [&](const std::string &bname, std::vector<float> &out_1d) {
        std::vector<float> a, b;
        int c1, t1, c2, t2, c3, t3, t4;
        run_adain_resblk("predictor." + bname + ".0", shared_ct.data(), 192, F, sp, false, false, a, c1, t1);
        run_adain_resblk("predictor." + bname + ".1", a.data(),         c1, t1, sp, true,  false, b, c2, t2);
        run_adain_resblk("predictor." + bname + ".2", b.data(),         c2, t2, sp, false, false, a, c3, t3);
        conv1d(a.data(), c3, t3, *req("predictor." + bname + "_proj.weight"),
               req("predictor." + bname + "_proj.bias"), 1, 0, 1, out_1d, t4);
    };

    run_branch("F0", F0);
    run_branch("N",  N);
}

/* =========================================================================
 * Exact 20-Point Periodic-Hann STFT / iSTFT (Matches PyTorch TorchSTFT!)
 * ========================================================================= */

void KittenTtsBackend::stft_20(const float *wav, int L,
                               std::vector<float> &har_out, int &n_frames) const {
    const int n_fft = 20, hop = 5, pad = 10;
    int Lp = L + 2 * pad;
    std::vector<float> wp((size_t)Lp);
    /* Reflect padding matching torch.stft(center=True) */
    for (int i = 0; i < pad; i++) {
        int idx = pad - i;
        wp[i] = (idx < L) ? wav[idx] : wav[L - 1];
    }
    std::memcpy(wp.data() + pad, wav, (size_t)L * sizeof(float));
    for (int i = 0; i < pad; i++) {
        int idx = L - 2 - i;
        wp[pad + L + i] = (idx >= 0) ? wav[idx] : wav[0];
    }

    n_frames = (Lp - n_fft) / hop + 1;
    har_out.resize((size_t)22 * n_frames);

    float win_x[20];
    for (int f = 0; f < n_frames; f++) {
        const float *seg = wp.data() + f * hop;
        for (int n = 0; n < 20; n++) win_x[n] = seg[n] * hann_win_[n];

        for (int k = 0; k < 11; k++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 20; n++) {
                re += win_x[n] * dft_cos_[k][n];
                im -= win_x[n] * dft_sin_[k][n];
            }
            har_out[(size_t)k * n_frames + f] = std::sqrt(re * re + im * im);
            har_out[(size_t)(11 + k) * n_frames + f] = std::atan2(im, re);
        }
    }
}

void KittenTtsBackend::istft_20(const float *spec, const float *phase, int n_frames,
                                std::vector<float> &wav_out) const {
    const int n_fft = 20, hop = 5, pad = 10;
    int Lp = (n_frames - 1) * hop + n_fft;
    std::vector<float> acc((size_t)Lp, 0.0f);
    std::vector<float> wsum((size_t)Lp, 0.0f);

    float re[11], im[11];
    for (int f = 0; f < n_frames; f++) {
        for (int k = 0; k < 11; k++) {
            float m = spec[(size_t)k * n_frames + f];
            float p = phase[(size_t)k * n_frames + f];
            re[k] = m * std::cos(p);
            im[k] = m * std::sin(p);
        }
        int base = f * hop;
        for (int n = 0; n < 20; n++) {
            float val = re[0] + ((n & 1) ? -re[10] : re[10]);
            for (int k = 1; k < 10; k++) {
                val += 2.0f * (re[k] * dft_cos_[k][n] - im[k] * dft_sin_[k][n]);
            }
            val *= (1.0f / 20.0f);
            float w = hann_win_[n];
            acc[base + n]  += val * w;
            wsum[base + n] += w * w;
        }
    }

    int L = std::max(0, Lp - 2 * pad);
    wav_out.resize((size_t)L);
    for (int i = 0; i < L; i++) {
        float ws = wsum[pad + i];
        wav_out[i] = (ws > 1e-8f) ? (acc[pad + i] / ws) : 0.0f;
    }
}

/* =========================================================================
 * istftnet_mini_2 Decoder + Generator + SourceModuleHnNSF
 * ========================================================================= */

void KittenTtsBackend::run_decoder(const float *asr, int F, const float *F0, const float *N,
                                   const float *sa, std::vector<float> &wav) {
    const int F2 = 2 * F;
    std::vector<float> F0_ds, N_ds;
    int t_ds = 0;
    conv1d(F0, 1, F2, *req("decoder.F0_conv.weight"), req("decoder.F0_conv.bias"), 2, 1, 1, F0_ds, t_ds);
    conv1d(N,  1, F2, *req("decoder.N_conv.weight"),  req("decoder.N_conv.bias"),  2, 1, 1, N_ds,  t_ds);

    /* cat[asr (192), F0_ds (1), N_ds (1)] -> [194, F] */
    std::vector<float> x_in((size_t)194 * F);
    std::memcpy(x_in.data(), asr, (size_t)192 * F * sizeof(float));
    std::memcpy(x_in.data() + (size_t)192 * F, F0_ds.data(), (size_t)F * sizeof(float));
    std::memcpy(x_in.data() + (size_t)193 * F, N_ds.data(),  (size_t)F * sizeof(float));

    std::vector<float> x, asr_res;
    int Cx = 0, Tx = 0, Tr = 0;
    run_adain_resblk("decoder.encode", x_in.data(), 194, F, sa, false, true, x, Cx, Tx);
    conv1d(asr, 192, F, *req("decoder.asr_res.0.weight"), req("decoder.asr_res.0.bias"), 1, 0, 1, asr_res, Tr);

    /* decode[0..3]: each takes cat[x (128), asr_res (64), F0_ds (1), N_ds (1)] = [194, F] */
    std::vector<float> cat_buf((size_t)194 * F);
    for (int bi = 0; bi < 4; bi++) {
        std::memcpy(cat_buf.data(), x.data(), (size_t)128 * F * sizeof(float));
        std::memcpy(cat_buf.data() + (size_t)128 * F, asr_res.data(), (size_t)64 * F * sizeof(float));
        std::memcpy(cat_buf.data() + (size_t)192 * F, F0_ds.data(),   (size_t)F * sizeof(float));
        std::memcpy(cat_buf.data() + (size_t)193 * F, N_ds.data(),    (size_t)F * sizeof(float));
        std::vector<float> nx;
        run_adain_resblk("decoder.decode." + std::to_string(bi), cat_buf.data(), 194, F, sa,
                         (bi == 3), true, nx, Cx, Tx);
        x.swap(nx);
    }
    /* Now x is [128, 2*F] (Tx == F2) */

    /* ---- SourceModuleHnNSF ---- */
    const int up_scale = 300; /* 10 * 6 * 5 */
    const int L_wav = F2 * up_scale;
    const int n_harm = 9;     /* harmonic_num=8 -> 9 channels */

    const K2PTensor *src_w = req("decoder.generator.m_source.l_linear.weight");
    const K2PTensor *src_b = req("decoder.generator.m_source.l_linear.bias");

    /* Compute low-rate phase cumsum at F2 (exact equivalent of SineGen linear down/up!) */
    std::vector<float> phase_low((size_t)n_harm * F2, 0.0f);
    for (int h = 0; h < n_harm; h++) {
        float acc = (h == 0) ? 0.0f : rand_uniform();
        float *prow = phase_low.data() + (size_t)h * F2;
        for (int t = 0; t < F2; t++) {
            float rad = std::fmod(F0[t] * (float)(h + 1) / 24000.0f, 1.0f);
            if (rad < 0.0f) rad += 1.0f;
            acc += rad;
            prow[t] = acc * (2.0f * PI_F * (float)up_scale);
        }
    }

    std::vector<float> har_source((size_t)L_wav);
    for (int f = 0; f < F2; f++) {
        float uv = (F0[f] > 10.0f) ? 1.0f : 0.0f;
        float n_amp = uv * 0.003f + (1.0f - uv) * (0.1f / 3.0f);
        int f_next = std::min(F2 - 1, f + 1);
        for (int s = 0; s < up_scale; s++) {
            float frac = (float)s / (float)up_scale;
            float sum = src_b->f32[0];
            for (int h = 0; h < n_harm; h++) {
                float p0 = phase_low[(size_t)h * F2 + f];
                float p1 = phase_low[(size_t)h * F2 + f_next];
                float ph = p0 + frac * (p1 - p0);
                float sv = std::sin(ph) * 0.1f * uv + n_amp * rand_normal();
                sum += src_w->f32[h] * sv;
            }
            har_source[(size_t)f * up_scale + s] = std::tanh(sum);
        }
    }

    /* Forward 20-pt STFT of har_source -> har [22, n_har_frames] */
    std::vector<float> har;
    int T_har = 0;
    stft_20(har_source.data(), L_wav, har, T_har);

    /* ---- Generator Upsample Stages (10x -> 6x) ---- */
    static const int kUpRates[2]   = {10, 6};
    static const int kUpPads[2]    = {5,  3};
    static const int kNoiseStr[2]  = {6,  1};
    static const int kNoisePad[2]  = {3,  0};

    for (int i = 0; i < 2; i++) {
        for (float &v : x) if (v < 0.0f) v *= 0.1f;

        std::string si = std::to_string(i);
        std::vector<float> x_src, x_src_res, x_up;
        int T_src = 0, T_up = 0;
        conv1d(har.data(), 22, T_har,
               *req("decoder.generator.noise_convs." + si + ".weight"),
               req("decoder.generator.noise_convs." + si + ".bias"),
               kNoiseStr[i], kNoisePad[i], 1, x_src, T_src);

        int C_cur = (int)req("decoder.generator.noise_convs." + si + ".weight")->shape[0];
        run_gen_resblock("decoder.generator.noise_res." + si, x_src.data(), C_cur, T_src, sa, x_src_res);

        conv_transpose1d(x.data(), Cx, Tx,
                         *req("decoder.generator.ups." + si + ".weight"),
                         req("decoder.generator.ups." + si + ".bias"),
                         kUpRates[i], kUpPads[i], 0, 1, x_up, T_up);

        /* Last upsample applies ReflectionPad1d((1, 0)) */
        if (i == 1) {
            int T_rp = T_up + 1;
            std::vector<float> rp((size_t)C_cur * T_rp);
            for (int c = 0; c < C_cur; c++) {
                const float *src = x_up.data() + (size_t)c * T_up;
                float *dst = rp.data() + (size_t)c * T_rp;
                dst[0] = (T_up > 1) ? src[1] : src[0];
                std::memcpy(dst + 1, src, (size_t)T_up * sizeof(float));
            }
            x_up.swap(rp);
            T_up = T_rp;
        }

        int T_min = std::min(T_up, T_src);
        x.resize((size_t)C_cur * T_min);
        for (int c = 0; c < C_cur; c++) {
            for (int t = 0; t < T_min; t++) {
                x[(size_t)c * T_min + t] = x_up[(size_t)c * T_up + t] + x_src_res[(size_t)c * T_src + t];
            }
        }
        Cx = C_cur;
        Tx = T_min;

        /* Average of 2 AdaINResBlock1 branches */
        std::vector<float> rb0, rb1;
        run_gen_resblock("decoder.generator.resblocks." + std::to_string(i * 2),     x.data(), Cx, Tx, sa, rb0);
        run_gen_resblock("decoder.generator.resblocks." + std::to_string(i * 2 + 1), x.data(), Cx, Tx, sa, rb1);
        for (size_t k = 0; k < x.size(); k++) x[k] = 0.5f * (rb0[k] + rb1[k]);
    }

    /* Final LeakyReLU(0.01) + conv_post(32->22, k=7, p=3) + exp/sin + 20-pt iSTFT */
    for (float &v : x) if (v < 0.0f) v *= 0.01f;
    std::vector<float> post;
    int T_post = 0;
    conv1d(x.data(), Cx, Tx, *req("decoder.generator.conv_post.weight"),
           req("decoder.generator.conv_post.bias"), 1, 3, 1, post, T_post);

    std::vector<float> spec((size_t)11 * T_post), phase((size_t)11 * T_post);
    for (int k = 0; k < 11; k++) {
        for (int t = 0; t < T_post; t++) {
            float m = std::max(-15.0f, std::min(15.0f, post[(size_t)k * T_post + t]));
            spec[(size_t)k * T_post + t]  = std::exp(m);
            phase[(size_t)k * T_post + t] = std::sin(post[(size_t)(11 + k) * T_post + t]);
        }
    }
    istft_20(spec.data(), phase.data(), T_post, wav);
}

/* =========================================================================
 * Full End-to-End Inference (Text -> 24 kHz PCM + Exact Word Timings!)
 * ========================================================================= */

bool KittenTtsBackend::synthesize_text(const std::string &text,
                                       int voice_idx,
                                       float speed,
                                       std::vector<int16_t> &out_pcm,
                                       std::vector<int> *out_durations,
                                       std::vector<WordTokenRange> *out_word_ranges) {
    out_pcm.clear();
    if (!loaded_ || text.empty()) return false;

    std::vector<int> tok;
    std::vector<WordTokenRange> wranges;
    g2p_.text_to_tokens(text, tok, wranges);
    if (tok.size() <= 3) return false;

    const int T = (int)tok.size();
    int vi = std::max(0, std::min((int)num_voices_ - 1, voice_idx));
    int vrow = std::min(T - 1, (int)voice_rows_ - 1);
    const float *style = voices_.data() + ((size_t)vi * voice_rows_ + vrow) * voice_dim_;
    const float *sa = style;        /* [0..127] decoder timbre */
    const float *sp = style + 128;  /* [128..255] prosody style */

    /* 1. TextEncoder -> t_en [192, T] */
    std::vector<float> t_en;
    run_text_encoder(tok, t_en);

    /* 2. ALBERT + bert_encoder -> d_en [T, 192] */
    std::vector<float> d_en;
    run_albert(tok, d_en);

    /* 3. ProsodyPredictor.DurationEncoder: 2 x (BiLSTM(320->192) + AdaLayerNorm(192) + concat sp) */
    std::vector<float> d((size_t)T * 320);
    for (int t = 0; t < T; t++) {
        std::memcpy(d.data() + (size_t)t * 320, d_en.data() + (size_t)t * 192, 192 * sizeof(float));
        std::memcpy(d.data() + (size_t)t * 320 + 192, sp, 128 * sizeof(float));
    }
    for (int layer = 0; layer < 2; layer++) {
        std::vector<float> lout;
        bilstm(d.data(), T, 320, 96,
               "predictor.text_encoder.lstms." + std::to_string(layer * 2), lout);

        std::string adp = "predictor.text_encoder.lstms." + std::to_string(layer * 2 + 1);
        std::vector<float> gb(384);
        linear_1d(sp, 128, *req(adp + ".fc.weight"), req(adp + ".fc.bias"), gb.data());

        std::vector<float> ln_out(192);
        for (int t = 0; t < T; t++) {
            layer_norm(lout.data() + (size_t)t * 192, 192, nullptr, nullptr, 1e-5f, ln_out.data());
            float *dt = d.data() + (size_t)t * 320;
            for (int c = 0; c < 192; c++) dt[c] = (1.0f + gb[c]) * ln_out[c] + gb[192 + c];
            std::memcpy(dt + 192, sp, 128 * sizeof(float));
        }
    }

    /* 4. Duration BiLSTM + Linear(192->50) -> integer frame durations pr[T] */
    std::vector<float> dur_h;
    bilstm(d.data(), T, 320, 96, "predictor.lstm", dur_h);
    std::vector<float> dur_logits((size_t)T * 50);
    linear_seq(dur_h.data(), T, 192, *req("predictor.duration_proj.linear_layer.weight"),
               req("predictor.duration_proj.linear_layer.bias"), dur_logits.data());

    float eff_speed = std::max(0.5f, std::min(2.5f, speed));
    std::vector<int> pr((size_t)T, 1);
    int total_frames = 0;
    for (int t = 0; t < T; t++) {
        float s = 0.0f;
        const float *row = dur_logits.data() + (size_t)t * 50;
        for (int k = 0; k < 50; k++) s += sigmoid_f(row[k]);
        int frames = (int)std::lrintf(s / eff_speed);
        if (frames < 1) frames = 1;
        pr[t] = frames;
        total_frames += frames;
    }

    /* 5. Expand alignment: en [320, F] and asr [192, F] */
    const int F = total_frames;
    std::vector<float> en((size_t)320 * F), asr((size_t)192 * F);
    int f_pos = 0;
    for (int t = 0; t < T; t++) {
        int rep = pr[t];
        for (int r = 0; r < rep; r++) {
            for (int c = 0; c < 320; c++) en[(size_t)c * F + f_pos]  = d[(size_t)t * 320 + c];
            for (int c = 0; c < 192; c++) asr[(size_t)c * F + f_pos] = t_en[(size_t)c * T + t];
            f_pos++;
        }
    }

    /* 6. F0 & N prosody curves -> [2*F] */
    std::vector<float> F0, N;
    run_f0n(en.data(), F, sp, F0, N);

    /* 7. istftnet_mini_2 Decoder -> 24 kHz waveform */
    std::vector<float> wav;
    run_decoder(asr.data(), F, F0.data(), N.data(), sa, wav);
    if (wav.empty()) return false;

    /* Trim leading/trailing pad-token frames matching official model.py recipe */
    int spf = std::max(1, (int)std::lrintf((float)wav.size() / (float)std::max(1, F)));
    int lead  = std::max(0, pr[0] - 1) * spf;
    int trail = std::max(0, pr[T - 1] - 1) * spf;
    int s0 = 0, s1 = (int)wav.size();
    if (lead + trail + spf < s1) {
        s0 = lead;
        s1 = s1 - trail;
    }

    int out_len = std::max(0, s1 - s0);
    out_pcm.resize((size_t)out_len);
    for (int i = 0; i < out_len; i++) {
        float v = std::max(-1.0f, std::min(1.0f, wav[s0 + i]));
        out_pcm[i] = (int16_t)std::lrintf(v * 32000.0f);
    }

    if (out_durations)   *out_durations   = std::move(pr);
    if (out_word_ranges) *out_word_ranges = std::move(wranges);
    return !out_pcm.empty();
}

bool KittenTtsBackend::synthesize(SpeechChunk &chunk,
                                  int voice_idx,
                                  float speed_mult,
                                  std::vector<int16_t> &out_pcm) {
    /* Combine user speed_mult with ProsodyParser's context length_scale */
    float eff_speed = speed_mult / std::max(0.75f, chunk.length_scale);
    std::vector<int> pr;
    std::vector<WordTokenRange> wranges;
    if (!synthesize_text(chunk.text, voice_idx, eff_speed, out_pcm, &pr, &wranges)) {
        return false;
    }

    /* Map exact neural duration frames (25 ms/frame) directly to WordSpanTimings! */
    int total_frames = 0;
    for (int f : pr) total_frames += f;
    float ms_per_frame = 25.0f;
    if (total_frames > 0) {
        ms_per_frame = (1000.0f * (float)out_pcm.size()) / ((float)sample_rate() * (float)std::max(1, total_frames - std::max(0, pr[0] - 1) - std::max(0, pr.back() - 1)));
    }
    int lead_cut = std::max(0, pr[0] - 1);

    /* Prefix sums of frame counts per token */
    std::vector<int> pref(pr.size() + 1, 0);
    for (size_t i = 0; i < pr.size(); i++) pref[i + 1] = pref[i] + pr[i];

    if (wranges.size() == chunk.words.size()) {
        for (size_t wi = 0; wi < chunk.words.size(); wi++) {
            int f0 = std::max(0, pref[std::min(wranges[wi].tok_start, (uint16_t)pr.size())] - lead_cut);
            int f1 = std::max(f0 + 1, pref[std::min(wranges[wi].tok_end, (uint16_t)pr.size())] - lead_cut);
            chunk.words[wi].start_ms = (uint32_t)(f0 * ms_per_frame);
            chunk.words[wi].end_ms   = (uint32_t)(f1 * ms_per_frame);
        }
    } else {
        uint32_t speech_ms = (uint32_t)(((uint64_t)out_pcm.size() * 1000ULL) / (uint64_t)sample_rate());
        ProsodyParser::populate_estimated_word_timings(chunk, speech_ms);
    }

    /* Apply Sean's ProsodyParser tail-trim + cosine fade + exact punctuation silence! */
    ProsodyParser::trim_vocoder_tail(out_pcm, sample_rate(), 80, 15);
    ProsodyParser::apply_cosine_edges(out_pcm, sample_rate(), 6);
    ProsodyParser::append_silence(out_pcm, sample_rate(), chunk.pause_after_ms);
    return true;
}

} /* namespace kitten */
} /* namespace ereader */
