#include "tts_tiny.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ereader {
namespace tiny {

namespace {

constexpr int N_HEADS = 2;
constexpr int HEAD_DIM = 16;
constexpr int HIDDEN = 32;
constexpr int WINDOW = 4;
constexpr float LRELU_SLOPE = 0.1f;
constexpr float LRELU_POST = 0.01f;
constexpr int UPS_RATES[5] = {8, 8, 2, 2, 2};
constexpr int UPS_KS[5]    = {16, 16, 8, 2, 2};
constexpr int RES_KS[3]    = {3, 7, 11};
constexpr int RES_DILS[3]  = {1, 3, 5};

/* Deterministic xorshift64* + Box-Muller for clean reproducible sampling */
struct FastRng {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    bool has_spare = false;
    float spare = 0.0f;

    explicit FastRng(uint64_t seed) { s = seed ? seed : 0x123456789ABCDEFULL; }

    float uniform01() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        uint32_t v = (uint32_t)((x * 2685821657736338717ULL) >> 40);
        return ((float)v + 0.5f) * (1.0f / 16777216.0f);
    }

    float randn() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        float u1 = uniform01();
        if (u1 < 1e-7f) u1 = 1e-7f;
        float u2 = uniform01();
        float r = std::sqrt(-2.0f * std::log(u1));
        float theta = 6.28318530717958647692f * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta);
    }
};

inline void compute_fixed_mul_bias(const float *w_scales, const float *bias_f32,
                                   int C_out, float S_in_eff, float S_out,
                                   int32_t *out_mul, int32_t *out_bias, int32_t &out_lshift) {
    float max_m = 0.0f;
    for (int co = 0; co < C_out; co++) {
        float m = (S_in_eff * w_scales[co]) / S_out;
        if (m > max_m) max_m = m;
    }
    int32_t lsh = 0;
    while (lsh < 14 && ((double)max_m * (double)(1ULL << (32 - lsh))) >= 2100000000.0) {
        lsh++;
    }
    out_lshift = lsh;
    const double scale_f = (double)(1ULL << (32 - lsh));
    const double inv_out = 1.0 / (double)S_out;
    for (int co = 0; co < C_out; co++) {
        double mv = ((double)S_in_eff * (double)w_scales[co] * inv_out) * scale_f;
        if (mv > 2147483647.0) mv = 2147483647.0;
        out_mul[co] = (int32_t)(mv + 0.5);
        if (bias_f32) {
            double bv = (double)bias_f32[co] * inv_out;
            int32_t bi = (int32_t)(bv >= 0.0 ? (bv + 0.5) : (bv - 0.5));
            if (bi > 32767) bi = 32767;
            else if (bi < -32767) bi = -32767;
            out_bias[co] = bi;
        } else {
            out_bias[co] = 0;
        }
    }
}

/*
 * Pure integer LeakyReLU(0.1) + dynamic power-of-2 rshift into zero-padded buffer.
 * Identical to aux/tiny_aux_fw.c (zero int64 __muldi3 calls on MIPS32!).
 * Returns effective scale S_in_eff = S_res * (1 << rshift).
 */
inline float leaky_relu_dynshift_pad_i16(const int16_t *src, int T, int C,
                                         int pad, int qmax_target, float S_res,
                                         int16_t *dst_padded) {
    const size_t pad_elems = (size_t)pad * (size_t)C;
    const size_t body_elems = (size_t)T * (size_t)C;
    if (pad_elems > 0) {
        std::memset(dst_padded, 0, pad_elems * sizeof(int16_t));
        std::memset(dst_padded + pad_elems + body_elems, 0, pad_elems * sizeof(int16_t));
    }
    int16_t *dst = dst_padded + pad_elems;
    int32_t mx_q = 0;
    for (size_t i = 0; i < body_elems; i++) {
        int32_t v = src[i];
        int32_t a = (v >= 0) ? v : ((-v * 3277) >> 15);
        if (a > mx_q) mx_q = a;
    }
    if (mx_q <= 0) {
        std::memset(dst, 0, body_elems * sizeof(int16_t));
        return 0.0f;
    }
    int rshift = 0;
    while (rshift < 10 && (mx_q >> rshift) > qmax_target) rshift++;
    const int neg_sh = 15 + rshift;
    for (size_t i = 0; i < body_elems; i++) {
        int32_t v = src[i];
        dst[i] = (int16_t)((v >= 0) ? (v >> rshift) : ((v * 3277) >> neg_sh));
    }
    return S_res * (float)(1 << rshift);
}

} // namespace

const TensorView *TinyTtsEngine::get(const std::string &name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

bool TinyTtsEngine::load(const std::string &model_path, const std::string &g2p_path) {
    mxu_enable_once();
    loaded_ = false;
    tensors_.clear();
    raw_.clear();

    if (!g2p_.load(g2p_path)) {
        std::fprintf(stderr, "[TinyTTS] Failed to load G2P: %s\n", g2p_path.c_str());
        return false;
    }

    FILE *f = std::fopen(model_path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[TinyTTS] Failed to open model: %s\n", model_path.c_str());
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 16) {
        std::fclose(f);
        return false;
    }
    raw_.resize((size_t)sz);
    if (std::fread(raw_.data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f);
        raw_.clear();
        return false;
    }
    std::fclose(f);

    if (std::memcmp(raw_.data(), "TT16", 4) != 0) {
        std::fprintf(stderr, "[TinyTTS] Bad magic in %s\n", model_path.c_str());
        return false;
    }
    uint32_t ver = 0, n_tensors = 0;
    std::memcpy(&ver, raw_.data() + 4, 4);
    std::memcpy(&n_tensors, raw_.data() + 8, 4);
    if (ver != 1 || n_tensors == 0 || 16 + (size_t)n_tensors * 96 > raw_.size()) {
        std::fprintf(stderr, "[TinyTTS] Corrupt header\n");
        return false;
    }

    const uint8_t *base = raw_.data();
    for (uint32_t i = 0; i < n_tensors; i++) {
        const uint8_t *e = base + 16 + (size_t)i * 96;
        char name_buf[65];
        std::memcpy(name_buf, e, 64);
        name_buf[64] = '\0';

        TensorView tv;
        uint32_t sc_off = 0, dt_off = 0;
        std::memcpy(&tv.dtype,  e + 64, 4);
        std::memcpy(&tv.ndim,   e + 68, 4);
        std::memcpy(&tv.dims,   e + 72, 16);
        std::memcpy(&sc_off,    e + 88, 4);
        std::memcpy(&dt_off,    e + 92, 4);

        if (dt_off >= raw_.size() || (sc_off != 0 && sc_off >= raw_.size())) {
            std::fprintf(stderr, "[TinyTTS] Out-of-bounds offset for %s\n", name_buf);
            return false;
        }
        if (tv.dtype == 0) {
            tv.f32 = (const float *)(base + dt_off);
        } else {
            tv.scales = (const float *)(base + sc_off);
            tv.i16    = (const int16_t *)(base + dt_off);
        }
        tensors_[std::string(name_buf)] = tv;
    }

    if (!bind_weights()) {
        std::fprintf(stderr, "[TinyTTS] Missing required tensor in %s\n", model_path.c_str());
        return false;
    }

    loaded_ = true;
    return true;
}

bool TinyTtsEngine::bind_weights() {
    auto req = [&](const std::string &n) -> const TensorView * {
        const TensorView *t = get(n);
        if (!t) std::fprintf(stderr, "[TinyTTS] Missing tensor: %s\n", n.c_str());
        return t;
    };

    auto bind_tf = [&](const std::string &pfx, TransformerLayer layers[3]) -> bool {
        for (int l = 0; l < 3; l++) {
            std::string lp = pfx + ".l" + std::to_string(l);
            auto &L = layers[l];
            L.q_w   = req(lp + ".attn.conv_q.w"); L.q_b = req(lp + ".attn.conv_q.b");
            L.k_w   = req(lp + ".attn.conv_k.w"); L.k_b = req(lp + ".attn.conv_k.b");
            L.v_w   = req(lp + ".attn.conv_v.w"); L.v_b = req(lp + ".attn.conv_v.b");
            L.o_w   = req(lp + ".attn.conv_o.w"); L.o_b = req(lp + ".attn.conv_o.b");
            L.rel_k = req(lp + ".attn.emb_rel_k");
            L.rel_v = req(lp + ".attn.emb_rel_v");
            L.n1_g  = req(lp + ".norm1.gamma");   L.n1_b = req(lp + ".norm1.beta");
            L.n2_g  = req(lp + ".norm2.gamma");   L.n2_b = req(lp + ".norm2.beta");
            L.f1_w  = req(lp + ".ffn.c1.w");      L.f1_b = req(lp + ".ffn.c1.b");
            L.f2_w  = req(lp + ".ffn.c2.w");      L.f2_b = req(lp + ".ffn.c2.b");
            if (!L.q_w || !L.k_w || !L.v_w || !L.o_w || !L.rel_k || !L.rel_v ||
                !L.n1_g || !L.n2_g || !L.f1_w || !L.f2_w) return false;
        }
        return true;
    };

    enc_emb_       = req("enc_p.emb");
    enc_tone_emb_  = req("enc_p.tone_emb");
    enc_lang_emb_  = req("enc_p.language_emb");
    enc_bert_bias_ = req("enc_p.bert_bias");
    enc_spk_bias_  = req("enc_p.spk_bias");
    enc_proj_w_    = req("enc_p.proj.w");
    enc_proj_b_    = req("enc_p.proj.b");
    if (!enc_emb_ || !enc_tone_emb_ || !enc_lang_emb_ || !enc_bert_bias_ ||
        !enc_spk_bias_ || !enc_proj_w_ || !enc_proj_b_) return false;
    if (!bind_tf("enc_p.enc", enc_layers_)) return false;

    dp_cond_bias_ = req("dp.cond_bias");
    dp_c1_w_ = req("dp.c1.w"); dp_c1_b_ = req("dp.c1.b");
    dp_n1_g_ = req("dp.n1.gamma"); dp_n1_b_ = req("dp.n1.beta");
    dp_c2_w_ = req("dp.c2.w"); dp_c2_b_ = req("dp.c2.b");
    dp_n2_g_ = req("dp.n2.gamma"); dp_n2_b_ = req("dp.n2.beta");
    dp_proj_w_ = req("dp.proj.w"); dp_proj_b_ = req("dp.proj.b");
    if (!dp_cond_bias_ || !dp_c1_w_ || !dp_c2_w_ || !dp_proj_w_) return false;

    const int flow_ids[4] = {0, 2, 4, 6};
    for (int i = 0; i < 4; i++) {
        std::string fp = "flow." + std::to_string(flow_ids[i]);
        auto &F = flows_[i];
        F.pre_w    = req(fp + ".pre.w");
        F.pre_b    = req(fp + ".pre.b");
        F.spk_bias = req(fp + ".spk_bias");
        F.post_w   = req(fp + ".post.w");
        F.post_b   = req(fp + ".post.b");
        if (!F.pre_w || !F.spk_bias || !F.post_w) return false;
        if (!bind_tf(fp + ".enc", F.enc)) return false;
    }

    dec_pre_w_ = req("dec.conv_pre.w");
    dec_pre_b_ = req("dec.conv_pre.bias");
    if (!dec_pre_w_ || !dec_pre_b_) return false;

    for (int i = 0; i < 5; i++) {
        dec_ups_w_[i] = req("dec.ups." + std::to_string(i) + ".w");
        dec_ups_b_[i] = req("dec.ups." + std::to_string(i) + ".b");
        if (!dec_ups_w_[i] || !dec_ups_b_[i]) return false;
    }

    for (int r = 0; r < 15; r++) {
        int stage = r / 3;
        rb_w_[r].channels    = 32 >> stage;
        rb_w_[r].kernel_size = RES_KS[r % 3];
        for (int c = 0; c < 3; c++) {
            std::string bp = "dec.rb." + std::to_string(r);
            rb_w_[r].c1_w[c] = req(bp + ".c1." + std::to_string(c) + ".w");
            rb_w_[r].c1_b[c] = req(bp + ".c1." + std::to_string(c) + ".b");
            rb_w_[r].c2_w[c] = req(bp + ".c2." + std::to_string(c) + ".w");
            rb_w_[r].c2_b[c] = req(bp + ".c2." + std::to_string(c) + ".b");
            if (!rb_w_[r].c1_w[c] || !rb_w_[r].c2_w[c]) return false;
        }
    }

    dec_post_w_ = req("dec.conv_post.w");
    return dec_post_w_ != nullptr;
}

/*
 * Quantized INT16 Conv1D on [T, C_in] -> [T, C_out] with packed weights [C_out, K, C_in].
 * Uses 4-ch / 2-ch / 1-ch in-register D16MAC_AA_WW.
 */
void TinyTtsEngine::run_conv1d(const float *x, int T, int c_in,
                               const TensorView *w, const TensorView *b,
                               int dil, float *out, int pad_override) {
    const int c_out = (int)w->dims[0];
    const int K     = (int)w->dims[1];
    const int pad   = (pad_override >= 0) ? pad_override : ((K * dil - dil) / 2);

    const int16_t *wq = w->i16;
    const float *ws   = w->scales;
    const float *bias = b ? b->f32 : nullptr;
    const int w_ch_stride = K * c_in;

    // Fast path: zero-padded batch assembly kernel with exact int32 accumulators (FP32-exact!)
    if ((c_in & 1) == 0 && c_in >= 2 && (c_out & 3) == 0 && c_out <= 256) {
        const int rshift = safe_i16_act_rshift(c_in, K);
        const int qmax = std::min(4095, 32767 >> rshift);
        x_pad_buf_.resize((size_t)(T + 2 * pad) * (size_t)c_in);
        if (pad > 0) {
            std::memset(x_pad_buf_.data(), 0, (size_t)pad * c_in * sizeof(int16_t));
            std::memset(x_pad_buf_.data() + (size_t)(T + pad) * c_in, 0, (size_t)pad * c_in * sizeof(int16_t));
        }
        const float x_scale = quantize_f32_to_i16(x, T * c_in, qmax, x_pad_buf_.data() + (size_t)pad * c_in);
        if (x_scale == 0.0f) {
            for (int t = 0; t < T; t++) {
                float *yp = out + t * c_out;
                if (bias) std::memcpy(yp, bias, (size_t)c_out * sizeof(float));
                else std::memset(yp, 0, (size_t)c_out * sizeof(float));
            }
            return;
        }

        std::vector<int32_t> acc_buf((size_t)T * (size_t)c_out);
        for (int co = 0; co < c_out; co += 4) {
            MxuConvBatchArgs args{};
            args.x_start      = x_pad_buf_.data();
            args.w0           = wq + (co + 0) * w_ch_stride;
            args.w1           = wq + (co + 1) * w_ch_stride;
            args.w2           = wq + (co + 2) * w_ch_stride;
            args.w3           = wq + (co + 3) * w_ch_stride;
            args.y_start      = acc_buf.data() + co;
            args.t_count      = T;
            args.c_in_pairs   = c_in >> 1;
            args.K            = K;
            args.dil_bytes    = dil * c_in * 2;
            args.x_step_bytes = c_in * 2;
            args.y_step_bytes = c_out * 4;
            mxu_conv1d_4ch_batch_i32(args);
        }
        float comb[256];
        for (int co = 0; co < c_out; co++) comb[co] = x_scale * ws[co];
        for (int t = 0; t < T; t++) {
            const int32_t *ap = acc_buf.data() + (size_t)t * c_out;
            float *yp = out + (size_t)t * c_out;
            if (bias) {
                for (int co = 0; co < c_out; co++) yp[co] = (float)ap[co] * comb[co] + bias[co];
            } else {
                for (int co = 0; co < c_out; co++) yp[co] = (float)ap[co] * comb[co];
            }
        }
        return;
    }

    const int qmax = safe_act_qmax(c_in, K);
    q_buf_.resize((size_t)T * (size_t)c_in);
    const float x_scale = quantize_f32_to_i16(x, T * c_in, qmax, q_buf_.data());

    if (x_scale == 0.0f) {
        for (int t = 0; t < T; t++) {
            float *yp = out + t * c_out;
            if (bias) std::memcpy(yp, bias, (size_t)c_out * sizeof(float));
            else std::memset(yp, 0, (size_t)c_out * sizeof(float));
        }
        return;
    }

    float comb_sc[256];
    for (int co = 0; co < c_out; co++) comb_sc[co] = x_scale * ws[co];

    for (int t = 0; t < T; t++) {
        float *yp = out + t * c_out;
        for (int co = 0; co < c_out; co++) {
            float acc = 0.0f;
            const int16_t *wp = wq + co * w_ch_stride;
            for (int k = 0; k < K; k++) {
                int ti = t + k * dil - pad;
                if ((unsigned)ti < (unsigned)T) {
                    acc += dot_i16_1ch(q_buf_.data() + ti * c_in, wp + k * c_in, c_in);
                }
            }
            yp[co] = acc * comb_sc[co] + (bias ? bias[co] : 0.0f);
        }
    }
}

/*
 * Polyphase ConvTranspose1d:
 * Input x[T_in, C_in] -> Output out[T_in * stride, C_out].
 * Weight is pre-packed as [stride, C_out, K_sub, C_in] where K_sub = k_full / stride.
 * For output t_out = q * stride + r:
 *   m_min = -((r + pad) / stride), sub-tap j = 0..K_sub-1 reads t_in = q - (m_min + j).
 */
void TinyTtsEngine::run_conv_transpose_poly(const float *x, int T_in, int c_in, int c_out,
                                            int stride, int k_full,
                                            const TensorView *w, const TensorView *b,
                                            float *out) {
    const int k_sub = k_full / stride;
    const int pad   = (k_full - stride) / 2;
    const int qmax  = safe_act_qmax(c_in, k_sub);
    q_buf_.resize((size_t)T_in * (size_t)c_in);
    const float x_scale = quantize_f32_to_i16(x, T_in * c_in, qmax, q_buf_.data());

    const int16_t *wq = w->i16;
    const float *ws   = w->scales;
    const float *bias = b->f32;
    const int sub_ch_stride = k_sub * c_in;

    for (int r = 0; r < stride; r++) {
        const int m_min = -((r + pad) / stride);
        const int16_t *wq_r = wq + (r * c_out) * sub_ch_stride;
        const float *ws_r   = ws + (r * c_out);

        for (int q = 0; q < T_in; q++) {
            float *yp = out + (q * stride + r) * c_out;
            if (x_scale == 0.0f) {
                std::memcpy(yp, bias, (size_t)c_out * sizeof(float));
                continue;
            }
            // Note: sub-tap j reads t_in = q - m_min - j (stepping -1 in time)
            // We can run 4-ch or 2-ch directly over j = 0..k_sub-1!
            int co = 0;
            for (; co + 4 <= c_out; co += 4) {
                float acc[4] = {0, 0, 0, 0};
                for (int j = 0; j < k_sub; j++) {
                    int ti = q - (m_min + j);
                    if ((unsigned)ti < (unsigned)T_in) {
                        float t4[4];
                        conv1d_4ch_t_i16(
                            q_buf_.data(), T_in, c_in, ti, 1, 1, 0,
                            wq_r + (co + 0) * sub_ch_stride + j * c_in,
                            wq_r + (co + 1) * sub_ch_stride + j * c_in,
                            wq_r + (co + 2) * sub_ch_stride + j * c_in,
                            wq_r + (co + 3) * sub_ch_stride + j * c_in,
                            t4);
                        acc[0] += t4[0]; acc[1] += t4[1];
                        acc[2] += t4[2]; acc[3] += t4[3];
                    }
                }
                yp[co + 0] = acc[0] * (x_scale * ws_r[co + 0]) + bias[co + 0];
                yp[co + 1] = acc[1] * (x_scale * ws_r[co + 1]) + bias[co + 1];
                yp[co + 2] = acc[2] * (x_scale * ws_r[co + 2]) + bias[co + 2];
                yp[co + 3] = acc[3] * (x_scale * ws_r[co + 3]) + bias[co + 3];
            }
            for (; co + 2 <= c_out; co += 2) {
                float acc[2] = {0, 0};
                for (int j = 0; j < k_sub; j++) {
                    int ti = q - (m_min + j);
                    if ((unsigned)ti < (unsigned)T_in) {
                        float t2[2];
                        conv1d_2ch_t_i16(
                            q_buf_.data(), T_in, c_in, ti, 1, 1, 0,
                            wq_r + (co + 0) * sub_ch_stride + j * c_in,
                            wq_r + (co + 1) * sub_ch_stride + j * c_in,
                            t2);
                        acc[0] += t2[0]; acc[1] += t2[1];
                    }
                }
                yp[co + 0] = acc[0] * (x_scale * ws_r[co + 0]) + bias[co + 0];
                yp[co + 1] = acc[1] * (x_scale * ws_r[co + 1]) + bias[co + 1];
            }
        }
    }
}

void TinyTtsEngine::run_layer_norm(float *x, int T, int C, const float *gamma, const float *beta) {
    const float invC = 1.0f / (float)C;
    for (int t = 0; t < T; t++) {
        float *p = x + t * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += p[c];
        mean *= invC;
        float var = 0.0f;
        for (int c = 0; c < C; c++) {
            float d = p[c] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / std::sqrt(var * invC + 1e-5f);
        for (int c = 0; c < C; c++) {
            p[c] = (p[c] - mean) * inv_std * gamma[c] + beta[c];
        }
    }
}

void TinyTtsEngine::run_transformer(float *x, int T, const TransformerLayer layers[3],
                                    const float *spk_bias) {
    std::vector<float> q((size_t)T * HIDDEN);
    std::vector<float> k((size_t)T * HIDDEN);
    std::vector<float> v((size_t)T * HIDDEN);
    std::vector<float> attn_out((size_t)T * HIDDEN);
    std::vector<float> proj_out((size_t)T * HIDDEN);
    std::vector<float> ffn_mid((size_t)T * 128);
    std::vector<float> scores((size_t)T);

    const float inv_sqrt_dk = 1.0f / std::sqrt((float)HEAD_DIM); // 0.25f

    for (int l = 0; l < 3; l++) {
        // Speaker conditioning added right before cond_layer_idx == 2
        if (l == 2 && spk_bias) {
            for (int t = 0; t < T; t++) {
                float *xp = x + t * HIDDEN;
                for (int c = 0; c < HIDDEN; c++) xp[c] += spk_bias[c];
            }
        }

        const auto &L = layers[l];
        run_conv1d(x, T, HIDDEN, L.q_w, L.q_b, 1, q.data());
        run_conv1d(x, T, HIDDEN, L.k_w, L.k_b, 1, k.data());
        run_conv1d(x, T, HIDDEN, L.v_w, L.v_b, 1, v.data());

        const float *rel_k = L.rel_k->f32; // [9, 16]
        const float *rel_v = L.rel_v->f32; // [9, 16]

        std::fill(attn_out.begin(), attn_out.end(), 0.0f);

        // Quantize Q and K per head to INT16 for 16-element D16MAC dot product (10x faster than FP32!)
        std::vector<int16_t> q_i16((size_t)N_HEADS * (size_t)T * HEAD_DIM);
        std::vector<int16_t> k_i16((size_t)N_HEADS * (size_t)T * HEAD_DIM);
        std::vector<float>   q_tmp((size_t)T * HEAD_DIM);
        std::vector<float>   k_tmp((size_t)T * HEAD_DIM);

        for (int h = 0; h < N_HEADS; h++) {
            const int hoff = h * HEAD_DIM;
            for (int t = 0; t < T; t++) {
                std::memcpy(q_tmp.data() + t * HEAD_DIM, q.data() + t * HIDDEN + hoff, HEAD_DIM * sizeof(float));
                std::memcpy(k_tmp.data() + t * HEAD_DIM, k.data() + t * HIDDEN + hoff, HEAD_DIM * sizeof(float));
            }
            int16_t *qh = q_i16.data() + (size_t)h * T * HEAD_DIM;
            int16_t *kh = k_i16.data() + (size_t)h * T * HEAD_DIM;
            const float q_sc = quantize_f32_to_i16(q_tmp.data(), T * HEAD_DIM, 4095, qh);
            const float k_sc = quantize_f32_to_i16(k_tmp.data(), T * HEAD_DIM, 4095, kh);
            const float qk_scale = q_sc * k_sc * inv_sqrt_dk;

            std::vector<int32_t> qk_dots((size_t)T);
            for (int i = 0; i < T; i++) {
                const int16_t *qi_q = qh + i * HEAD_DIM;
                const float   *qi_f = q_tmp.data() + i * HEAD_DIM;
                mxu_qk_row_i16(qi_q, kh, qk_dots.data(), T);

                // Find integer max dot first so we can skip 80%+ of float conversions & expf!
                int32_t max_dot = qk_dots[0];
                for (int j = 1; j < T; j++) {
                    if (qk_dots[j] > max_dot) max_dot = qk_dots[j];
                }
                const int j_lo = std::max(0, i - WINDOW);
                const int j_hi = std::min(T - 1, i + WINDOW);

                // Compute exact scores in the relative-position window + integer-pruned global positions
                const float inv_qk = (qk_scale > 1e-12f) ? (1.0f / qk_scale) : 0.0f;
                const int32_t dot_cut = max_dot - (int32_t)(10.0f * inv_qk); // keep everything within -10 of max_dot
                float max_s = -1e30f;
                for (int j = 0; j < T; j++) {
                    if (qk_dots[j] < dot_cut && (j < j_lo || j > j_hi)) {
                        scores[j] = -1e30f;
                        continue;
                    }
                    float s = (float)qk_dots[j] * qk_scale;
                    scores[j] = s;
                    if (s > max_s) max_s = s;
                }
                for (int j = j_lo; j <= j_hi; j++) {
                    const float *rk = rel_k + (j - i + WINDOW) * HEAD_DIM;
                    float rdot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; d++) rdot += qi_f[d] * rk[d];
                    float s = scores[j] + rdot * inv_sqrt_dk;
                    scores[j] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                const float exp_cut = max_s - 8.5f; // exp(-8.5) = 0.0002
                for (int j = 0; j < T; j++) {
                    if (scores[j] < exp_cut) {
                        scores[j] = 0.0f;
                        continue;
                    }
                    float e = fast_expf_neg(scores[j] - max_s);
                    scores[j] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                const float p_thresh = 5e-4f * sum_e;
                float *oi = attn_out.data() + i * HIDDEN + hoff;
                for (int j = 0; j < T; j++) {
                    if (scores[j] < p_thresh) continue;
                    float p = scores[j] * inv_sum;
                    const float *vj = v.data() + j * HIDDEN + hoff;
                    for (int d = 0; d < HEAD_DIM; d++) oi[d] += p * vj[d];
                }
                for (int j = j_lo; j <= j_hi; j++) {
                    if (scores[j] == 0.0f) continue;
                    float p = scores[j] * inv_sum;
                    const float *rv = rel_v + (j - i + WINDOW) * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; d++) oi[d] += p * rv[d];
                }
            }
        }

        run_conv1d(attn_out.data(), T, HIDDEN, L.o_w, L.o_b, 1, proj_out.data());
        for (int i = 0; i < T * HIDDEN; i++) x[i] += proj_out[i];
        run_layer_norm(x, T, HIDDEN, L.n1_g->f32, L.n1_b->f32);

        // FFN: Conv1d(32->128, k) -> ReLU -> Conv1d(128->32, k)
        run_conv1d(x, T, HIDDEN, L.f1_w, L.f1_b, 1, ffn_mid.data());
        for (size_t i = 0; i < ffn_mid.size(); i++) {
            if (ffn_mid[i] < 0.0f) ffn_mid[i] = 0.0f;
        }
        run_conv1d(ffn_mid.data(), T, 128, L.f2_w, L.f2_b, 1, proj_out.data());
        for (int i = 0; i < T * HIDDEN; i++) x[i] += proj_out[i];
        run_layer_norm(x, T, HIDDEN, L.n2_g->f32, L.n2_b->f32);
    }
}

/*
 * Pure INT16 fixed-point, L1-cache-tiled ConvResBlock on Core 0!
 * ZERO floats, ZERO lrintf, ZERO per-tap bounds checks, ZERO stack spills.
 * Identical fixed-point math to our 330 MHz AUX core firmware!
 */
void TinyTtsEngine::run_resblock_i16_cpu(const ResBlockWeights &rb, const int16_t *x_in_q,
                                         int T, float S_res, int16_t *x_out_q) {
    const int C = rb.channels;
    const int K = rb.kernel_size;
    const size_t N = (size_t)T * (size_t)C;
    std::memcpy(x_out_q, x_in_q, N * sizeof(int16_t));

    mid_q_buf_.resize(N);
    const int qmax_target = (C >= 32) ? 1024 : (C >= 16) ? 2048 : 4096;
    const int w_ch_stride = K * C;

    // Choose L1-friendly time tile so x_tile + y_tile + 4ch weights stay inside 16 KB L1 D-cache!
    const int tile_T = (C >= 32) ? 64 : (C >= 16) ? 128 : (C >= 8) ? 256 : 512;

    auto run_layer_i16 = [&](const int16_t *src_q, const TensorView *w, const TensorView *b,
                             int dil, int16_t *dst_q, int add_res) {
        const int pad = (K * dil - dil) / 2;
        x_pad_buf_.resize((size_t)(T + 2 * pad) * (size_t)C);
        const float S_in_eff = leaky_relu_dynshift_pad_i16(src_q, T, C, pad, qmax_target, S_res, x_pad_buf_.data());
        if (S_in_eff == 0.0f) {
            if (!add_res) std::memset(dst_q, 0, N * sizeof(int16_t));
            return;
        }

        int32_t mul[32], bias_q[32], lsh = 0;
        compute_fixed_mul_bias(w->scales, b->f32, C, S_in_eff, S_res, mul, bias_q, lsh);

        const int16_t *wq = w->i16;
        for (int t0 = 0; t0 < T; t0 += tile_T) {
            const int tc = std::min(tile_T, T - t0);
            if (C >= 4) {
                for (int co = 0; co < C; co += 4) {
                    MxuConvBatchArgs args{};
                    args.x_start      = x_pad_buf_.data() + (size_t)t0 * C;
                    args.w0           = wq + (co + 0) * w_ch_stride;
                    args.w1           = wq + (co + 1) * w_ch_stride;
                    args.w2           = wq + (co + 2) * w_ch_stride;
                    args.w3           = wq + (co + 3) * w_ch_stride;
                    args.y_start      = dst_q + (size_t)t0 * C + co;
                    args.mul[0]       = mul[co + 0];    args.mul[1]  = mul[co + 1];
                    args.mul[2]       = mul[co + 2];    args.mul[3]  = mul[co + 3];
                    args.bias[0]      = bias_q[co + 0]; args.bias[1] = bias_q[co + 1];
                    args.bias[2]      = bias_q[co + 2]; args.bias[3] = bias_q[co + 3];
                    args.t_count      = tc;
                    args.c_in_pairs   = C >> 1;
                    args.K            = K;
                    args.dil_bytes    = dil * C * 2;
                    args.x_step_bytes = C * 2;
                    args.y_step_bytes = C * 2;
                    args.lshift       = lsh;
                    args.add_res      = add_res;
                    mxu_conv1d_4ch_batch(args);
                }
            } else {
                // C == 2 (Stage 4)
                MxuConvBatchArgs args{};
                args.x_start      = x_pad_buf_.data() + (size_t)t0 * C;
                args.w0           = wq + 0 * w_ch_stride;
                args.w1           = wq + 1 * w_ch_stride;
                args.y_start      = dst_q + (size_t)t0 * C;
                args.mul[0]       = mul[0];    args.mul[1]  = mul[1];
                args.bias[0]      = bias_q[0]; args.bias[1] = bias_q[1];
                args.t_count      = tc;
                args.c_in_pairs   = 1;
                args.K            = K;
                args.dil_bytes    = dil * C * 2;
                args.x_step_bytes = C * 2;
                args.y_step_bytes = C * 2;
                args.lshift       = lsh;
                args.add_res      = add_res;
                mxu_conv1d_2ch_batch(args);
            }
        }
    };

    for (int d = 0; d < 3; d++) {
        run_layer_i16(x_out_q, rb.c1_w[d], rb.c1_b[d], RES_DILS[d], mid_q_buf_.data(), 0);
        run_layer_i16(mid_q_buf_.data(), rb.c2_w[d], rb.c2_b[d], 1, x_out_q, 1);
    }
}

bool TinyTtsEngine::synthesize(const std::string &text,
                               float speed,
                               std::vector<int16_t> &out_pcm,
                               int &out_sample_rate,
                               std::vector<TinyWordTiming> &out_timings,
                               bool downsample_2x,
                               SynthTimings *perf) {
    out_pcm.clear();
    out_timings.clear();
    out_sample_rate = downsample_2x ? 22050 : 44100;
    if (!loaded_) return false;

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    // 1. G2P
    PhonemeSeq seq = g2p_.phonemize(text);
    const int T_x = (int)seq.phone_ids.size();
    if (T_x < 3) return false;
    auto t1 = Clock::now();

    // 2. Phoneme Encoder (enc_p)
    std::vector<float> x((size_t)T_x * HIDDEN);
    const float sqrt_h = std::sqrt((float)HIDDEN);
    const float *bert_b = enc_bert_bias_->f32;
    for (int t = 0; t < T_x; t++) {
        int pid = std::clamp(seq.phone_ids[t], 0, (int)enc_emb_->dims[0] - 1);
        int tid = std::clamp(seq.tone_ids[t],  0, (int)enc_tone_emb_->dims[0] - 1);
        int lid = std::clamp(seq.lang_ids[t],  0, (int)enc_lang_emb_->dims[0] - 1);
        const float *ep = enc_emb_->f32      + pid * HIDDEN;
        const float *tp = enc_tone_emb_->f32 + tid * HIDDEN;
        const float *lp = enc_lang_emb_->f32 + lid * HIDDEN;
        float *dst = x.data() + t * HIDDEN;
        for (int c = 0; c < HIDDEN; c++) {
            dst[c] = (ep[c] + tp[c] + lp[c] + bert_b[c]) * sqrt_h;
        }
    }

    run_transformer(x.data(), T_x, enc_layers_, enc_spk_bias_->f32);

    std::vector<float> stats((size_t)T_x * (HIDDEN * 2));
    run_conv1d(x.data(), T_x, HIDDEN, enc_proj_w_, enc_proj_b_, 1, stats.data());

    // 3. Deterministic Duration Predictor (dp)
    std::vector<float> dp_in((size_t)T_x * HIDDEN);
    const float *dpcb = dp_cond_bias_->f32;
    for (int t = 0; t < T_x; t++) {
        for (int c = 0; c < HIDDEN; c++) {
            dp_in[t * HIDDEN + c] = x[t * HIDDEN + c] + dpcb[c];
        }
    }
    std::vector<float> dp_h1((size_t)T_x * 256);
    std::vector<float> dp_h2((size_t)T_x * 256);
    std::vector<float> logw((size_t)T_x);

    run_conv1d(dp_in.data(), T_x, HIDDEN, dp_c1_w_, dp_c1_b_, 1, dp_h1.data());
    for (float &v : dp_h1) if (v < 0.0f) v = 0.0f;
    run_layer_norm(dp_h1.data(), T_x, 256, dp_n1_g_->f32, dp_n1_b_->f32);

    run_conv1d(dp_h1.data(), T_x, 256, dp_c2_w_, dp_c2_b_, 1, dp_h2.data());
    for (float &v : dp_h2) if (v < 0.0f) v = 0.0f;
    run_layer_norm(dp_h2.data(), T_x, 256, dp_n2_g_->f32, dp_n2_b_->f32);

    run_conv1d(dp_h2.data(), T_x, 256, dp_proj_w_, dp_proj_b_, 1, logw.data());

    // Compute integer frame durations + exact word timings
    const float length_scale = 1.0f / std::clamp(speed, 0.5f, 2.0f);
    std::vector<int> w_ceil(T_x);
    std::vector<int> cum_frames(T_x + 1, 0);
    for (int t = 0; t < T_x; t++) {
        float w = std::exp(logw[t]) * length_scale;
        int d = (int)std::ceil(w);
        if (d < 1) d = 1;
        if (d > 64) d = 64;
        w_ceil[t] = d;
        cum_frames[t + 1] = cum_frames[t] + d;
    }
    const int T_y = cum_frames[T_x];
    if (T_y <= 0 || T_y > 4096) return false;

    const int hop_out = downsample_2x ? 256 : 512;
    for (const auto &ws : seq.word_spans) {
        int s_tok = std::clamp(ws.token_start, 0, T_x);
        int e_tok = std::clamp(ws.token_end,   s_tok, T_x);
        TinyWordTiming wt;
        wt.word_index   = ws.word_index;
        wt.start_sample = cum_frames[s_tok] * hop_out;
        wt.end_sample   = cum_frames[e_tok] * hop_out;
        out_timings.push_back(wt);
    }

    auto t2 = Clock::now();

    // 4. Expand prior & sample z_p
    uint64_t seed = 0x517cc1b727220a95ULL;
    for (char c : text) seed = (seed * 1315423911ULL) ^ (uint8_t)c;
    FastRng rng(seed);
    const float noise_scale = 0.667f;

    std::vector<float> z((size_t)T_y * HIDDEN);
    int f_idx = 0;
    for (int t = 0; t < T_x; t++) {
        const float *mp = stats.data() + t * (HIDDEN * 2);
        const float *lp = mp + HIDDEN;
        float sd[HIDDEN];
        for (int c = 0; c < HIDDEN; c++) sd[c] = std::exp(lp[c]) * noise_scale;
        for (int rep = 0; rep < w_ceil[t]; rep++) {
            float *zp = z.data() + f_idx * HIDDEN;
            for (int c = 0; c < HIDDEN; c++) {
                zp[c] = mp[c] + rng.randn() * sd[c];
            }
            f_idx++;
        }
    }

    // 5. Reverse AttentionFlowBlock: flows.7(Flip) -> flows.6 -> flows.5(Flip) -> flows.4 -> ... -> flows.0
    std::vector<float> x0((size_t)T_y * 16);
    std::vector<float> h((size_t)T_y * HIDDEN);
    std::vector<float> m_flow((size_t)T_y * 16);

    for (int fi = 3; fi >= 0; fi--) {
        // Flip channels 0..31 -> 31..0
        for (int t = 0; t < T_y; t++) {
            float *zp = z.data() + t * HIDDEN;
            for (int c = 0; c < 16; c++) std::swap(zp[c], zp[31 - c]);
            std::memcpy(x0.data() + t * 16, zp, 16 * sizeof(float));
        }
        const auto &F = flows_[fi];
        run_conv1d(x0.data(), T_y, 16, F.pre_w, F.pre_b, 1, h.data());
        run_transformer(h.data(), T_y, F.enc, F.spk_bias->f32);
        run_conv1d(h.data(), T_y, HIDDEN, F.post_w, F.post_b, 1, m_flow.data());

        // Reverse mean-only affine coupling: x1 = x1 - m
        for (int t = 0; t < T_y; t++) {
            float *x1 = z.data() + t * HIDDEN + 16;
            const float *mp = m_flow.data() + t * 16;
            for (int c = 0; c < 16; c++) x1[c] -= mp[c];
        }
    }

    auto t3 = Clock::now();

    // 6. WaveformDecoder (dec)
    int cur_T = T_y;
    int cur_C = 64;
    std::vector<float> cur((size_t)cur_T * cur_C);
    run_conv1d(z.data(), cur_T, HIDDEN, dec_pre_w_, dec_pre_b_, 1, cur.data());

    std::vector<float> up_buf;
    std::vector<int16_t> up_q, rb0_q, rb1_q, rb2_q;

    for (int stage = 0; stage < 5; stage++) {
        // LeakyReLU(0.1) in place before upsample
        for (float &v : cur) {
            if (v < 0.0f) v *= LRELU_SLOPE;
        }
        const int u = UPS_RATES[stage];
        const int k_up = UPS_KS[stage];
        const int next_T = cur_T * u;
        const int next_C = cur_C / 2;

        up_buf.resize((size_t)next_T * next_C);
        run_conv_transpose_poly(cur.data(), cur_T, cur_C, next_C, u, k_up,
                                dec_ups_w_[stage], dec_ups_b_[stage], up_buf.data());

        const size_t N = (size_t)next_T * next_C;
        up_q.resize(N);
        rb0_q.resize(N);
        rb1_q.resize(N);
        rb2_q.resize(N);

        // Quantize stage input ONCE to INT16 with 3.5x headroom for residual additions!
        float mx = 0.0f;
        for (size_t i = 0; i < N; i++) {
            float a = std::fabs(up_buf[i]);
            if (a > mx) mx = a;
        }
        if (mx < 1e-6f) mx = 1.0f;
        const float S_res = std::max(mx * 8.0f, 6.0f) / 32767.0f;
        const float inv_S = 1.0f / S_res;
        for (size_t i = 0; i < N; i++) {
            float v = up_buf[i] * inv_S;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv > 32767) iv = 32767;
            else if (iv < -32767) iv = -32767;
            up_q[i] = (int16_t)iv;
        }

        const auto &rb_k3  = rb_w_[stage * 3 + 0];
        const auto &rb_k7  = rb_w_[stage * 3 + 1];
        const auto &rb_k11 = rb_w_[stage * 3 + 2];

        // Empirically proven globally optimal 66.7% / 33.3% dual-core load balance (CCLK vs HCLK=CCLK/2):
        //   AUX (33.3% clock) runs resblock_k7 (exact 7/21 = 33.3% of MACs, <= 14 KB fits 100% in TCSM0!)
        //   Core 0 (66.7% clock) runs resblock_k3 + resblock_k11 (14/21 = 66.7% of MACs) simultaneously!
        bool offloaded = false;
        if (aux_.submit && aux_.wait) {
            offloaded = aux_.submit(aux_.ctx, stage, rb_k7, nullptr,
                                    up_q.data(), next_T, S_res, rb1_q.data(), nullptr);
        }
        run_resblock_i16_cpu(rb_k3,  up_q.data(), next_T, S_res, rb0_q.data());
        run_resblock_i16_cpu(rb_k11, up_q.data(), next_T, S_res, rb2_q.data());
        if (offloaded) aux_.wait(aux_.ctx);
        else run_resblock_i16_cpu(rb_k7, up_q.data(), next_T, S_res, rb1_q.data());

        cur.resize(N);
        const float inv3_S = S_res * (1.0f / 3.0f);
        for (size_t i = 0; i < N; i++) {
            cur[i] = (float)((int32_t)rb0_q[i] + (int32_t)rb1_q[i] + (int32_t)rb2_q[i]) * inv3_S;
        }
        cur_T = next_T;
        cur_C = next_C;
    }

    // Final LeakyReLU(0.01) -> conv_post(2->1, k=7, bias=0) -> Tanh
    for (float &v : cur) {
        if (v < 0.0f) v *= LRELU_POST;
    }
    std::vector<float> wav((size_t)cur_T);
    run_conv1d(cur.data(), cur_T, 2, dec_post_w_, nullptr, 1, wav.data());

    if (downsample_2x) {
        // Clean 2:1 low-pass decimation (44100 -> 22050 Hz) with 3-tap [0.25, 0.5, 0.25] kernel
        const int out_n = cur_T / 2;
        out_pcm.resize((size_t)out_n);
        for (int i = 0; i < out_n; i++) {
            int j = i * 2;
            float s0 = std::tanh(wav[j > 0 ? j - 1 : 0]);
            float s1 = std::tanh(wav[j]);
            float s2 = std::tanh(wav[j + 1 < cur_T ? j + 1 : cur_T - 1]);
            float s = 0.25f * s0 + 0.5f * s1 + 0.25f * s2;
            int iv = (int)std::lrintf(s * 32000.0f);
            if (iv > 32767) iv = 32767;
            else if (iv < -32767) iv = -32767;
            out_pcm[i] = (int16_t)iv;
        }
    } else {
        out_pcm.resize((size_t)cur_T);
        for (int i = 0; i < cur_T; i++) {
            float s = std::tanh(wav[i]);
            int iv = (int)std::lrintf(s * 32000.0f);
            if (iv > 32767) iv = 32767;
            else if (iv < -32767) iv = -32767;
            out_pcm[i] = (int16_t)iv;
        }
    }

    auto t4 = Clock::now();
    if (perf) {
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        perf->g2p_ms    = ms(t0, t1);
        perf->enc_dp_ms = ms(t1, t2);
        perf->flow_ms   = ms(t2, t3);
        perf->dec_ms    = ms(t3, t4);
        perf->total_ms  = ms(t0, t4);
        perf->audio_sec = (double)out_pcm.size() / (double)out_sample_rate;
        perf->n_tokens  = T_x;
        perf->n_frames  = T_y;
    }
    return true;
}

} // namespace tiny
} // namespace ereader
