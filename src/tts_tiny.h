#pragma once

#include "mxu_d16.h"
#include "tiny_g2p.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ereader {
namespace tiny {

struct TinyWordTiming {
    int word_index = 0;
    int start_sample = 0;
    int end_sample = 0;
};

struct TensorView {
    uint32_t dtype = 0; // 0 = f32, 1 = per-channel int16
    uint32_t ndim = 0;
    uint32_t dims[4] = {0, 0, 0, 0};
    const float *scales = nullptr; // non-null for dtype == 1
    const float *f32 = nullptr;    // non-null for dtype == 0
    const int16_t *i16 = nullptr;  // non-null for dtype == 1
};

struct ResBlockWeights {
    int channels = 0;
    int kernel_size = 0;
    const TensorView *c1_w[3] = {nullptr, nullptr, nullptr};
    const TensorView *c1_b[3] = {nullptr, nullptr, nullptr};
    const TensorView *c2_w[3] = {nullptr, nullptr, nullptr};
    const TensorView *c2_b[3] = {nullptr, nullptr, nullptr};
};

/*
 * Optional coprocessor hook for offloading resblock_k7 (33.3% of WaveformDecoder MACs)
 * to the JZ4760B 330 MHz AUX core in parallel with Core 0 running resblocks k=3 & k=11.
 * Operates in pure INT16 fixed-point (scale S_res) for zero-FPU bit-exact AUX execution!
 */
struct AuxResBlockHooks {
    void *ctx = nullptr;
    /* Launch async resblock_k7 (if rb_b==nullptr) OR dual resblock (rb_a + rb_b) on AUX! */
    bool (*submit)(void *ctx, int stage,
                   const ResBlockWeights &rb_a, const ResBlockWeights *rb_b,
                   const int16_t *x_in_q, int T, float S_res,
                   int16_t *x_out_a, int16_t *x_out_b) = nullptr;
    /* Wait for previously submitted AUX job to finish writing x_out_a (and x_out_b if non-null). */
    void (*wait)(void *ctx) = nullptr;
};

struct SynthTimings {
    double g2p_ms = 0;
    double enc_dp_ms = 0;
    double flow_ms = 0;
    double dec_ms = 0;
    double total_ms = 0;
    double audio_sec = 0;
    int n_tokens = 0;
    int n_frames = 0;
};

class TinyTtsEngine {
public:
    bool load(const std::string &model_path, const std::string &g2p_path);
    bool is_loaded() const { return loaded_; }

    void set_aux_hooks(const AuxResBlockHooks &hooks) { aux_ = hooks; }

    /*
     * Synthesize text to 16-bit mono PCM (22050 Hz if downsample_2x=true, else native 44100 Hz).
     * Populates frame-exact neural word timings!
     */
    bool synthesize(const std::string &text,
                    float speed,
                    std::vector<int16_t> &out_pcm,
                    int &out_sample_rate,
                    std::vector<TinyWordTiming> &out_timings,
                    bool downsample_2x = true,
                    SynthTimings *perf = nullptr);

    /* Expose resblock weights for standalone AUX silicon self-test */
    const ResBlockWeights &resblock_weights(int idx) const { return rb_w_[idx]; }

private:
    const TensorView *get(const std::string &name) const;
    bool bind_weights();

    void run_conv1d(const float *x, int T, int c_in,
                    const TensorView *w, const TensorView *b,
                    int dil, float *out, int T_out_pad_override = -1);

    void run_conv_transpose_poly(const float *x, int T_in, int c_in, int c_out,
                                 int stride, int k_full,
                                 const TensorView *w, const TensorView *b,
                                 float *out);

    void run_layer_norm(float *x, int T, int C, const float *gamma, const float *beta);

    struct TransformerLayer {
        const TensorView *q_w, *q_b, *k_w, *k_b, *v_w, *v_b, *o_w, *o_b;
        const TensorView *rel_k, *rel_v;
        const TensorView *n1_g, *n1_b, *n2_g, *n2_b;
        const TensorView *f1_w, *f1_b, *f2_w, *f2_b;
    };

    void run_transformer(float *x, int T, const TransformerLayer layers[3],
                         const float *spk_bias);

    void run_resblock_i16_cpu(const ResBlockWeights &rb, const int16_t *x_in_q,
                              int T, float S_res, int16_t *x_out_q);

    bool loaded_ = false;
    std::vector<uint8_t> raw_;
    std::unordered_map<std::string, TensorView> tensors_;
    TinyG2P g2p_;
    AuxResBlockHooks aux_;

    // Pre-bound pointers for zero map lookups during synthesis
    const TensorView *enc_emb_ = nullptr;
    const TensorView *enc_tone_emb_ = nullptr;
    const TensorView *enc_lang_emb_ = nullptr;
    const TensorView *enc_bert_bias_ = nullptr;
    const TensorView *enc_spk_bias_ = nullptr;
    TransformerLayer enc_layers_[3]{};
    const TensorView *enc_proj_w_ = nullptr, *enc_proj_b_ = nullptr;

    const TensorView *dp_cond_bias_ = nullptr;
    const TensorView *dp_c1_w_ = nullptr, *dp_c1_b_ = nullptr;
    const TensorView *dp_n1_g_ = nullptr, *dp_n1_b_ = nullptr;
    const TensorView *dp_c2_w_ = nullptr, *dp_c2_b_ = nullptr;
    const TensorView *dp_n2_g_ = nullptr, *dp_n2_b_ = nullptr;
    const TensorView *dp_proj_w_ = nullptr, *dp_proj_b_ = nullptr;

    struct FlowBlockW {
        const TensorView *pre_w, *pre_b;
        const TensorView *spk_bias;
        TransformerLayer enc[3];
        const TensorView *post_w, *post_b;
    };
    FlowBlockW flows_[4]{}; // index 0->flow.0, 1->flow.2, 2->flow.4, 3->flow.6

    const TensorView *dec_pre_w_ = nullptr, *dec_pre_b_ = nullptr;
    const TensorView *dec_ups_w_[5]{}, *dec_ups_b_[5]{};
    ResBlockWeights rb_w_[15]{};
    const TensorView *dec_post_w_ = nullptr;

    // Reusable scratch buffers to avoid repeated large allocations
    std::vector<int16_t> q_buf_;
    std::vector<int16_t> mid_q_buf_;
    std::vector<int16_t> x_pad_buf_;
};

} // namespace tiny
} // namespace ereader
