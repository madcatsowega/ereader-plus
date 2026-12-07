#pragma once

#include "kitten_g2p.h"
#include "tts_engine.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ereader {
namespace kitten {

struct K2PTensor {
    uint8_t  dtype = 0;         /* 0 = F32, 1 = Q8_PER_ROW */
    uint8_t  ndim  = 0;
    uint32_t shape[3] = {1, 1, 1};
    uint32_t numel = 0;

    /* For F32 */
    std::vector<float> f32;

    /* For Q8_PER_ROW:
     *  - 2D Linear/LSTM: [Cout, Cin], row_sum_u8[Cout]
     *  - 3D Conv1d (repacked on load to [Cout, K, Cin] for zero-im2col MXU 1.0!):
     *    scales[Cout], row_sum_u8[Cout * K]
     *  - 3D ConvTranspose1d (ups/pool): [Cin, Cout, K], scales[Cin]
     */
    bool is_conv1d_repacked = false;
    std::vector<float>   scales;
    std::vector<int8_t>  q8;
    std::vector<int32_t> row_sum_u8;
};

class KittenTtsBackend : public ITtsBackend {
public:
    KittenTtsBackend();
    ~KittenTtsBackend() override;

    bool load(const std::string &k2p_path, const std::string &g2p_path);

    TtsBackendKind kind() const override { return TtsBackendKind::KITTEN_PICO_NEURAL; }
    const char *name() const override { return "Kitten-TTS-2 Pico (24 kHz Neural INT8 + MXU)"; }
    int sample_rate() const override { return 24000; }
    bool is_neural_ready() const override { return loaded_; }

    /* Synthesize a SpeechChunk into 24 kHz 16-bit PCM & populate exact neural WordSpanTimings! */
    bool synthesize(SpeechChunk &chunk,
                    int voice_idx,
                    float speed_mult,
                    std::vector<int16_t> &out_pcm) override;

    /* Direct text helper (handy for standalone WAV self-tests & benchmarks) */
    bool synthesize_text(const std::string &text,
                         int voice_idx,
                         float speed,
                         std::vector<int16_t> &out_pcm,
                         std::vector<int> *out_durations = nullptr,
                         std::vector<WordTokenRange> *out_word_ranges = nullptr);

private:
    bool loaded_ = false;
    KittenG2P g2p_;
    std::unordered_map<std::string, K2PTensor> tensors_;

    /* 4 voices x 510 rows x 256 floats */
    uint32_t num_voices_ = 0;
    uint32_t voice_rows_ = 0;
    uint32_t voice_dim_  = 0;
    std::vector<float> voices_;

    /* Precomputed 20-pt periodic Hann STFT / iSTFT tables + 2048-entry Snake1D sin^2 LUT */
    float hann_win_[20]{};
    float dft_cos_[11][20]{};
    float dft_sin_[11][20]{};
    float sin2_lut_[2049]{};

    /* Fast deterministic PRNG for SourceModuleHnNSF excitation noise */
    uint32_t rng_state_ = 0x13579BDFU;
    float rand_uniform();
    float rand_normal();

    const K2PTensor *req(const std::string &name) const;

    /* Core neural primitives (Base MXU 1.0 Q8-accelerated!) */
    void linear_1d(const float *x, int in_dim, const K2PTensor &W, const K2PTensor *B, float *y) const;
    void linear_seq(const float *x, int T, int in_dim, const K2PTensor &W, const K2PTensor *B, float *y) const;
    void layer_norm(const float *x, int dim, const float *gamma, const float *beta, float eps, float *y) const;
    void instance_norm_adain(float *x, int C, int T, const float *style,
                             const K2PTensor &fc_w, const K2PTensor &fc_b,
                             const K2PTensor *norm_w, const K2PTensor *norm_b) const;
    void conv1d(const float *x, int Cin, int Tin,
                const K2PTensor &W, const K2PTensor *B,
                int stride, int pad, int dilation,
                std::vector<float> &out, int &Tout) const;
    void conv_transpose1d(const float *x, int Cin, int Tin,
                          const K2PTensor &W, const K2PTensor *B,
                          int stride, int pad, int out_pad, int groups,
                          std::vector<float> &out, int &Tout) const;
    void bilstm(const float *x, int T, int in_dim, int hid,
                const std::string &prefix, std::vector<float> &out) const;

    /* High-level Kitten-TTS-2 Pico blocks */
    void run_text_encoder(const std::vector<int> &tok, std::vector<float> &t_en) const;
    void run_albert(const std::vector<int> &tok, std::vector<float> &d_en) const;
    void run_adain_resblk(const std::string &prefix, const float *x, int Cin, int Tin,
                          const float *style, bool upsample, bool affine_in,
                          std::vector<float> &out, int &Cout, int &Tout) const;
    void run_gen_resblock(const std::string &prefix, const float *x, int C, int T,
                          const float *style, std::vector<float> &out) const;
    void run_f0n(const float *en, int F, const float *sp,
                 std::vector<float> &F0, std::vector<float> &N) const;
    void run_decoder(const float *asr, int F, const float *F0, const float *N,
                     const float *sa, std::vector<float> &wav);

    /* 20-pt Hann STFT / iSTFT */
    void stft_20(const float *wav, int L, std::vector<float> &har_out, int &n_frames) const;
    void istft_20(const float *spec, const float *phase, int n_frames, std::vector<float> &wav_out) const;
};

} /* namespace kitten */
} /* namespace ereader */
