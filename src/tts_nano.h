#pragma once

#include "nano_g2p.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ereader {
namespace nano {

struct NanoVoiceInfo {
    std::string id;
    std::string display_name;
    char accent = 'a'; /* 'a' = American, 'b' = British */
};

/* Quantized 2D matrix stored row-major: [rows, cols] */
struct Q8Mat {
    int rows = 0;
    int cols = 0;
    std::vector<float> scale;       /* [rows] */
    std::vector<int8_t> data;       /* [rows * cols] */
    /* Pre-packed u7 weights [C_out_pad3, C_in_pad32] + row sums for 2x3 Q8MAC */
    int cols_pad32 = 0;
    int rows_pad3 = 0;
    std::vector<uint8_t> w_u7;
    std::vector<int32_t> w_sum;
    std::vector<float> q8_scale;    /* [rows_pad3], scale[r] * (127/63) for u7 */
    std::vector<float> w_ss_scaled; /* [rows_pad3], (w_sum[r] - 64*cols_pad32) * q8_scale[r] */
    /* Pre-packed int16 weights [rows_pad3, cols_pad4] for zero-copy 2x3 D16MAC */
    int cols_pad4 = 0;
    int rows_d16 = 0;
    std::vector<int16_t> w_i16;
    int aux_gemm_id = -1;           /* >= 0 if eligible for 333 MHz AUX OP_GEMM_Q8 */
    int aux_d16_id  = -1;           /* >= 0 if eligible for 333 MHz AUX OP_GEMM_I32 */
};

/* Hooks for dual-core 333 MHz JZ4760B AUX OP_GEMM_Q8 + OP_GEMM_I32 offload */
struct NanoAuxGemmHooks {
    void *ctx = nullptr;
    /* Optional zero-copy cached DMA X buffer + X/Y byte caps for dynamic T-chunking */
    void *(*x_buf)(void *ctx, uint32_t *x_max_out, uint32_t *y_max_out) = nullptr;
    /* Optional query of AUX n_co for Q8 (is_d16=false) or D16 (is_d16=true) layer */
    int (*layer_n_co)(void *ctx, int id, bool is_d16) = nullptr;
    bool (*submit)(void *ctx, int gemm_id, const uint8_t *x_u6,
                   int T_pad2, int C_in, int C_out_pad3,
                   int *co_start_out, int32_t *acc_out) = nullptr;
    bool (*submit_d16)(void *ctx, int d16_id, const int16_t *x_i16,
                       int T_pad2, int C_in, int C_out_stride,
                       int *co_start_out, int32_t *acc_out) = nullptr;
    void (*wait)(void *ctx) = nullptr;
    /* Zero-copy wait: syncs Y DMA to CPU and returns direct pointer to [T_pad2, n_co] int32! */
    const int32_t *(*wait_ptr)(void *ctx, int *n_co_out) = nullptr;
};

/* Descriptor for exporting Q8MAC layers to TinyAuxCoprocessor::init_nano() */
struct NanoAuxLayerDesc {
    const uint8_t *w_u7 = nullptr;
    int rows_pad3 = 0;
    int cols_pad32 = 0;
};

/* Descriptor for exporting 16-bit D16MAC layers (TextSide + Heads) to AUX Slot 3 */
struct NanoAuxD16LayerDesc {
    const int16_t *w_i16 = nullptr;
    int rows = 0;
    int rows_d16 = 0;
    int cols_pad4 = 0;
};

enum class NanoComputeMode : int {
    Q8_HYBRID = 0,        /* 2x3 Q8MAC on all 24 frame layers (fastest) */
    Q8_BLOCKS_D16_IO = 1, /* 2x3 Q8MAC on 20 ConvNeXt + 2 inp; 16-bit D16MAC+AUX on TextSide + 2 heads */
    D16_ALL   = 2,        /* 16-bit D16MAC on all frame-rate GEMMs */
    FP32_REF  = 3         /* Pure FP32 reference (host parity verification) */
};

struct NanoSynthResult {
    std::vector<int16_t> pcm;
    std::vector<uint32_t> word_end_ms;
    int sample_rate = 24000;
    double elapsed_ms = 0.0;
    int frames_80 = 0;
};

class NanoTtsEngine {
public:
    NanoTtsEngine();
    ~NanoTtsEngine();
    NanoTtsEngine(const NanoTtsEngine &) = delete;
    NanoTtsEngine &operator=(const NanoTtsEngine &) = delete;

    bool load(const std::string &model_path,
              const std::string &voices_path,
              const std::string &lex_us_path,
              const std::string &lex_gb_path);
    void unload();

    bool is_loaded() const { return loaded_; }
    int sample_rate() const { return 24000; }
    int voice_count() const { return (int)voices_.size(); }
    const NanoVoiceInfo &voice_info(int idx) const;

    int load_pronunciation_overrides(const std::string &path) {
        return g2p_.load_pronunciation_overrides(path);
    }
    uint64_t pronunciation_hash() const { return g2p_.pronunciation_hash(); }
    bool is_in_lexicon(const std::string &word, char accent) const {
        return g2p_.is_in_lexicon(word, accent);
    }
    std::string get_custom_override(const std::string &word) const {
        return g2p_.get_custom_override(word);
    }

    void set_compute_mode(NanoComputeMode m) { mode_ = m; }
    NanoComputeMode compute_mode() const { return mode_; }

    void set_aux_hooks(const NanoAuxGemmHooks &hooks) { aux_ = hooks; }
    int aux_layer_count() const { return (int)aux_layers_.size(); }
    NanoAuxLayerDesc aux_layer_desc(int gemm_id) const;
    int aux_d16_layer_count() const { return (int)aux_d16_layers_.size(); }
    NanoAuxD16LayerDesc aux_d16_layer_desc(int d16_id) const;

    /* Synthesize text with selected voice index (0..voice_count()-1) and speed (0.5..2.0) */
    bool synthesize(const std::string &text,
                    int voice_idx,
                    float speed,
                    NanoSynthResult &out,
                    uint32_t seed = 0) const;

    /* Direct synthesis from pre-tokenized Kokoro phoneme & tag IDs (for parity testing) */
    bool synthesize_tokens(const std::vector<uint8_t> &ids,
                           const std::vector<uint8_t> &tags,
                           int voice_idx,
                           float speed,
                           std::vector<float> &out_wav,
                           std::vector<int> *out_dur40 = nullptr,
                           uint32_t seed = 0) const;

private:
    struct Impl;
    Impl *impl_ = nullptr;
    NanoG2P g2p_;
    std::vector<NanoVoiceInfo> voices_;
    std::vector<NanoAuxLayerDesc> aux_layers_;
    std::vector<NanoAuxD16LayerDesc> aux_d16_layers_;
    NanoAuxGemmHooks aux_;
    NanoComputeMode mode_ = NanoComputeMode::Q8_HYBRID;
    bool loaded_ = false;
};

} // namespace nano
} // namespace ereader
