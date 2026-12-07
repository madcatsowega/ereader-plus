#pragma once

#include "mxu_d16.h"
#include "voca_g2p.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ereader {
namespace voca {

struct VocaWordTiming {
    int word_index = 0;
    int start_sample = 0;
    int end_sample = 0;
};

struct VocaPerf {
    double g2p_ms = 0;
    double enc_dur_ms = 0;
    double prosody_ms = 0;
    double acoustic_ms = 0;
    double dsp_ms = 0;
    double total_ms = 0;
    double audio_sec = 0;
    int n_tokens = 0;
    int n_frames = 0;
};

struct VocaTensor {
    uint32_t dtype = 0; // 0 = f32, 1 = per-row int8 (packed to u7 for Q8MAC!)
    uint32_t ndim = 0;
    uint32_t dims[4] = {0, 0, 0, 0};
    const float *f32 = nullptr;
    const float *scales = nullptr;
    const int8_t *i8 = nullptr;
    const uint8_t *u7 = nullptr;      // shifted u7 [1..127], rows padded to multiple of 3 for 2x3 Q8MAC!
    const int32_t *w_corr = nullptr;  // precomputed 2048*C_in - 32*sum(u7) per row
    int rows_pad3 = 0;
    int gemm_id = -1;                 // index into pre-uploaded AUX DMA weight table (if AUX active)
};

/*
 * Optional 333 MHz AUX GEMM coprocessor hook (OP_GEMM_Q8):
 * Splits every wide frame-rate Linear layer across Core 0 + AUX in parallel!
 */
struct VocaAuxGemmHooks {
    void *ctx = nullptr;
    /* Launch async Q8MAC GEMM on AUX for the pre-uploaded tail rows [co_start_out, C_out_pad3) of gemm_id.
     * Returns true and sets co_start_out (multiple of 3) if offloaded; Core 0 computes [0, co_start_out). */
    bool (*submit)(void *ctx, int gemm_id, const uint8_t *x_u6, int T_pad2, int C_in,
                   int C_out_pad3, int *co_start_out, int32_t *acc_out) = nullptr;
    void (*wait)(void *ctx) = nullptr;
};

class TinyVocaEngine {
public:
    bool load(const std::string &model_path, const std::string &lex_path);
    bool is_loaded() const { return loaded_; }
    int channels() const { return channels_; }
    int ffn_dim() const { return ffn_dim_; }
    int num_speakers() const { return num_speakers_; }

    void set_aux_hooks(const VocaAuxGemmHooks &hooks) { aux_ = hooks; }

    /*
     * Synthesize English speech at native 24,000 Hz mono!
     * speaker_id: 0 = F2 (Female), 1 = M2 (Male).
     */
    bool synthesize(const std::string &text,
                    int speaker_id,
                    float speed,
                    std::vector<int16_t> &out_pcm,
                    int &out_sample_rate,
                    std::vector<VocaWordTiming> &out_timings,
                    VocaPerf *perf = nullptr);

    /* Expose packed u7 linear weights for AUX pre-upload (HALF the DMA footprint of i16!) */
    struct LinearMeta {
        const uint8_t *w_u7 = nullptr;
        int rows = 0;
        int rows_pad3 = 0;
        int cols = 0;
        bool is_frame_layer = false;
    };
    const std::vector<LinearMeta> &linear_weights() const { return linear_metas_; }

private:
    const VocaTensor *get(const std::string &name) const;
    bool bind_weights();

    struct BlockW {
        const VocaTensor *n1_w, *n1_b;
        const VocaTensor *qkv_w, *qkv_b;
        const VocaTensor *out_w, *out_b;
        const VocaTensor *n2_w, *n2_b;
        const VocaTensor *dw_w, *dw_b;
        const VocaTensor *exp_w, *exp_b;
        const VocaTensor *prj_w, *prj_b;
    };

    struct QuantLin {
        std::vector<int16_t> w16;
        std::vector<float> scales;
        int rows = 0;       // actual C_out
        int rows_pad4 = 0;  // padded to multiple of 4
        int cols = 0;       // C_in * K
        int c_in = 0;
        int k = 1;
    };

    void run_linear_i16(const float *x, int T, const VocaTensor *w, const VocaTensor *b,
                        float *out, bool apply_gelu = false);
    void run_quant_lin_i16(const float *x, int T, const QuantLin &ql, const float *bias,
                           float *out, bool apply_gelu = false);
    void run_linear_f32(const float *x, int T, const VocaTensor *w, const VocaTensor *b, float *out);
    void run_layer_norm(const float *x, int T, int C, const float *w, const float *b, float *out);
    void run_depthwise_k7(const float *x, int T, int C, const float *w, const float *b, float *out);
    void run_stack(float *x, int T, const BlockW *blocks, int n_layers,
                   const VocaTensor *final_nw, const VocaTensor *final_nb);
    template <int C, int HD, int FFN>
    void run_stack_t(float *x, int T, const BlockW *blocks, int n_layers,
                     const VocaTensor *final_nw, const VocaTensor *final_nb);

    void run_source_filter_dsp(const float *acoustic, const float *f0, int T_y,
                               uint64_t seed, std::vector<int16_t> &out_pcm);

    bool loaded_ = false;
    int channels_ = 192;
    int heads_ = 4;
    int head_dim_ = 48;
    int ffn_dim_ = 640;
    int dur_dim_ = 128;
    int num_speakers_ = 2;
    std::vector<uint8_t> raw_;
    std::vector<uint8_t> w_u7_arena_;     // packed u7 [1..127] weights (rows padded to mult of 3) for 2x3 Q8MAC!
    std::vector<int32_t> w_corr_arena_;   // per-row affine correction (2048*C_in - 32*sum(w_u7))
    std::unordered_map<std::string, VocaTensor> tensors_;
    std::vector<LinearMeta> linear_metas_;
    VocaG2P g2p_;
    VocaAuxGemmHooks aux_;

    // Pre-bound weight pointers
    const VocaTensor *tok_emb_ = nullptr, *stress_emb_ = nullptr, *voice_emb_ = nullptr;
    BlockW enc_blocks_[4]{};
    const VocaTensor *enc_nw_ = nullptr, *enc_nb_ = nullptr;

    const VocaTensor *dur_c1_w_ = nullptr, *dur_c1_b_ = nullptr;
    const VocaTensor *dur_n1_w_ = nullptr, *dur_n1_b_ = nullptr;
    const VocaTensor *dur_c2_w_ = nullptr, *dur_c2_b_ = nullptr;
    const VocaTensor *dur_n2_w_ = nullptr, *dur_n2_b_ = nullptr;
    const VocaTensor *dur_out_w_ = nullptr, *dur_out_b_ = nullptr;

    const VocaTensor *frame_voice_emb_ = nullptr;
    const VocaTensor *frame_pos_w_ = nullptr, *frame_pos_b_ = nullptr;
    BlockW pros_blocks_[2]{};
    const VocaTensor *pros_nw_ = nullptr, *pros_nb_ = nullptr;
    const VocaTensor *pros_head_w_ = nullptr, *pros_head_b_ = nullptr;
    const VocaTensor *pros_proj_w_ = nullptr, *pros_proj_b_ = nullptr;

    BlockW acou_blocks_[5]{};
    const VocaTensor *acou_nw_ = nullptr, *acou_nb_ = nullptr;

    const VocaTensor *voc_harm_w_ = nullptr, *voc_harm_b_ = nullptr;
    const VocaTensor *voc_noise_w_ = nullptr, *voc_noise_b_ = nullptr;

    // Pre-quantized small FP32 heads for MXU D16MAC speedup (14-bit per-row precision)
    QuantLin q_voc_harm_, q_voc_noise_, q_dur_c1_, q_dur_c2_;

    // Scratch buffers
    std::vector<int16_t> x_q_buf_;
    std::vector<uint8_t> x_u6_buf_;
    std::vector<float>   x_row_scales_;
    std::vector<int32_t> x_row_corr_;
    std::vector<int32_t> acc_buf_;
};

} // namespace voca
} // namespace ereader
