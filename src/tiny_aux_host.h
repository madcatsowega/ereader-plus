#pragma once

#include "tts_tiny.h"
#include "tts_voca.h"
#include "tts_nano.h"

namespace ereader {
namespace tiny {

/*
 * Unified Host-side JZ4760B 333 MHz AUX Core + DMAGP1 + SCHED_IDLE Anti-Idle Guard
 * coprocessor driver for ALL THREE neural engines:
 *   - TinyTTS WaveformDecoder (OP_RESBLOCK: offloads resblock_k7 = 33.3% MACs)
 *   - TinyVoca / MicroVoca    (OP_GEMM_Q8: offloads 45% of every frame-rate Linear!)
 *   - NanoEdgeTTS (Kokoro)    (OP_GEMM_Q8: offloads 45% of all 24 ConvNeXt/IO Linears!)
 */
class TinyAuxCoprocessor {
public:
    TinyAuxCoprocessor();
    ~TinyAuxCoprocessor();

    /* Pre-reserve contiguous 1 MB DMA slots at app startup (before SDL2/FreeType/EPUB fragments DDR2) */
    static void pre_reserve_global_dma(int max_slots = 3);
    static void release_global_dma();

    bool init(const TinyTtsEngine &engine);
    bool init_voca(const voca::TinyVocaEngine &engine, int aux_pct = 38);
    bool init_nano(const nano::NanoTtsEngine &engine, int aux_pct = 65);
    void shutdown();
    bool is_ready() const { return ready_; }

    AuxResBlockHooks hooks();
    voca::VocaAuxGemmHooks voca_hooks();
    nano::NanoAuxGemmHooks nano_hooks();

    bool submit_resblock(int stage,
                         const ResBlockWeights &rb_a, const ResBlockWeights *rb_b,
                         const int16_t *x_in_q, int T, float S_res,
                         int16_t *x_out_a, int16_t *x_out_b);
    void wait_resblock();

    void *voca_x_buf(uint32_t *x_max_out, uint32_t *y_max_out) const;
    int nano_layer_n_co(int id, bool is_d16) const;
    bool submit_voca_gemm(int gemm_id, const uint8_t *x_u6, int T_pad2, int C_in,
                          int C_out_pad3, int *co_start_out, int32_t *acc_out);
    bool submit_nano_d16(int d16_id, const int16_t *x_i16, int T_pad2, int C_in,
                         int C_out_stride, int *co_start_out, int32_t *acc_out);
    void wait_voca_gemm();
    const int32_t *wait_voca_gemm_ptr(int *n_co_out);

private:
    struct Impl;
    Impl *impl_ = nullptr;
    bool ready_ = false;
    bool voca_mode_ = false;
};

} // namespace tiny
} // namespace ereader
