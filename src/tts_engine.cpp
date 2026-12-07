#include "tts_engine.h"
#include "tts_tiny.h"
#include "tts_voca.h"
#include "tts_nano.h"
#include "tiny_aux_host.h"
#include "tts_kitten.h"

#include <SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

namespace ereader {

/* =========================================================================
 * Unified Quad-Engine Neural Backend (shared 333 MHz AUX Q8MAC coprocessor):
 *   voice 0 = Kokoro Heart (US)     (NanoEdgeTTS af_heart,    3.27M, 24 kHz, Flagship US F)
 *   voice 1 = Kokoro George (UK)    (NanoEdgeTTS bm_george,   3.27M, 24 kHz, Classic UK M)
 *   voice 2 = Kokoro Bella (US)     (NanoEdgeTTS af_bella,    3.27M, 24 kHz, Expressive US F)
 *   voice 3 = Kokoro Michael (US)   (NanoEdgeTTS am_michael,  3.27M, 24 kHz, Smooth US M)
 *   voice 4 = Kokoro Fenrir (US)    (NanoEdgeTTS am_fenrir,   3.27M, 24 kHz, Deep Baritone US M)
 *   voice 5 = Kokoro Emma (UK)      (NanoEdgeTTS bf_emma,     3.27M, 24 kHz, Refined UK F)
 *   voice 6 = Kokoro Isabella (UK)  (NanoEdgeTTS bf_isabella, 3.27M, 24 kHz, Warm UK F)
 *   voice 7 = Kokoro Lewis (UK)     (NanoEdgeTTS bm_lewis,    3.27M, 24 kHz, Crisp UK M)
 *   voice 8 = Micro Story F         (Micro-Voca sf1,          2.29M, 24 kHz, Classic Fast F)
 *   voice 9 = Micro Story M         (Micro-Voca sm3,          2.29M, 24 kHz, Classic Fast M)
 * ========================================================================= */

class HybridNeuralBackend : public ITtsBackend {
public:
    bool configure(const std::string &nano_model, const std::string &nano_voices,
                   const std::string &nano_lex_us, const std::string &nano_lex_gb,
                   const std::string &micro_model, const std::string &voca_model,
                   const std::string &voca_lex,
                   const std::string &tiny_model, const std::string &tiny_g2p) {
        nano_model_  = nano_model;
        nano_voices_ = nano_voices;
        nano_lex_us_ = nano_lex_us;
        nano_lex_gb_ = nano_lex_gb;
        micro_model_ = micro_model;
        voca_model_  = voca_model;
        voca_lex_    = voca_lex;
        tiny_model_  = tiny_model;
        tiny_g2p_    = tiny_g2p;

        /* Preload flagship NanoEdgeTTS (Kokoro) first; fallback Micro-Voca -> Tiny-Voca -> TinyTTS */
        if (!nano_model_.empty() && !nano_voices_.empty() && !nano_lex_us_.empty()) {
            if (ensure_nano_ready()) return true;
        }
        if (!micro_model_.empty() && !voca_lex_.empty()) {
            if (ensure_micro_ready()) return true;
        }
        if (!voca_model_.empty() && !voca_lex_.empty()) {
            if (ensure_voca_ready()) return true;
        }
        if (!tiny_model_.empty() && !tiny_g2p_.empty()) {
            if (ensure_tiny_ready()) return true;
        }
        return false;
    }

    bool is_aux_active() const { return aux_.is_ready(); }

    TtsBackendKind kind() const override { return TtsBackendKind::HYBRID_DUALCORE; }
    const char *name() const override {
        if (active_aux_owner_ == 4) {
            return aux_.is_ready() ? "Kokoro Nano Dual-Core (MXU+AUX)" : "Kokoro Nano Neural (MXU)";
        }
        if (active_aux_owner_ == 1) {
            return aux_.is_ready() ? "Micro-Voca Dual-Core (MXU+AUX)" : "Micro-Voca Neural (MXU)";
        }
        if (active_aux_owner_ == 2) {
            return aux_.is_ready() ? "Tiny-Voca Dual-Core (MXU+AUX)" : "Tiny-Voca Neural (MXU)";
        }
        return aux_.is_ready() ? "TinyTTS Dual-Core (MXU+AUX)" : "TinyTTS Neural (MXU)";
    }
    int sample_rate() const override {
        return (!nano_model_.empty() || !micro_model_.empty() || !voca_model_.empty()) ? 24000 : 22050;
    }
    int last_sample_rate() const override { return last_sr_; }
    bool is_neural_ready() const override {
        return nano_engine_.is_loaded() || micro_engine_.is_loaded() ||
               voca_engine_.is_loaded() || tiny_engine_.is_loaded();
    }

    bool synthesize(SpeechChunk &chunk,
                    int voice_idx,
                    float speed_mult,
                    std::vector<int16_t> &out_pcm) override {
        out_pcm.clear();
        if (chunk.text.empty()) return false;

        int mode = 4; /* 4 = nano-edge (Kokoro), 0 = micro-voca, 1 = tiny-voca, 2 = tinytts */
        if (voice_idx <= 7) mode = 4;
        else mode = 0;

        if (mode == 4 && (nano_model_.empty() || nano_voices_.empty() || nano_lex_us_.empty())) mode = 0;
        if (mode == 0 && (micro_model_.empty() || voca_lex_.empty())) mode = 1;
        if (mode == 1 && (voca_model_.empty()  || voca_lex_.empty())) mode = 2;
        if (mode == 2 && (tiny_model_.empty()  || tiny_g2p_.empty())) {
            mode = (!nano_model_.empty() && !nano_voices_.empty()) ? 4
                 : (!micro_model_.empty() && !voca_lex_.empty()) ? 0 : 1;
        }

        if (mode == 4) {
            if (!ensure_nano_ready()) return false;
            /* Map UI voice index 0..7 to NV01 pack index (put bm_george UK M right at slot 1!) */
            static const int kNanoVoiceMap[8] = { 0, 6, 1, 2, 3, 4, 5, 7 };
            int nv = (voice_idx >= 0 && voice_idx < 8) ? kNanoVoiceMap[voice_idx] : 0;
            float eff_speed = std::clamp(speed_mult / std::max(0.88f, chunk.length_scale / 1.05f), 0.65f, 1.85f);

            nano::NanoSynthResult res;
            if (!nano_engine_.synthesize(chunk.text, nv, eff_speed, res, 0) || res.pcm.empty()) {
                return false;
            }
            out_pcm = std::move(res.pcm);
            int sr = res.sample_rate;
            last_sr_ = sr;

            uint32_t speech_ms = (uint32_t)(((uint64_t)out_pcm.size() * 1000ULL) / (uint64_t)std::max(1, sr));
            if (!chunk.words.empty()) {
                if (res.word_end_ms.size() == chunk.words.size()) {
                    uint32_t prev_end = 0;
                    for (size_t i = 0; i < chunk.words.size(); i++) {
                        chunk.words[i].start_ms = prev_end;
                        chunk.words[i].end_ms   = res.word_end_ms[i];
                        prev_end = res.word_end_ms[i];
                    }
                } else {
                    ProsodyParser::populate_estimated_word_timings(chunk, speech_ms);
                }
            }

            uint32_t lead_keep = (chunk.boundary == BoundaryType::MID_PHRASE_WRAP) ? 10 : 22;
            uint32_t trimmed_ms = ProsodyParser::trim_leading_silence(out_pcm, sr, 60, (int)lead_keep);
            if (trimmed_ms > 0) {
                for (auto &w : chunk.words) {
                    w.start_ms = (w.start_ms > trimmed_ms) ? (w.start_ms - trimmed_ms) : 0;
                    w.end_ms   = (w.end_ms   > trimmed_ms) ? (w.end_ms   - trimmed_ms) : 0;
                }
            }
            int tail_keep = (chunk.boundary == BoundaryType::MID_PHRASE_WRAP) ? 10
                          : (chunk.boundary == BoundaryType::CLAUSE_COMMA) ? 18 : 28;
            ProsodyParser::trim_vocoder_tail(out_pcm, sr, 60, tail_keep);
            ProsodyParser::apply_cosine_edges(out_pcm, sr, 6);
            ProsodyParser::append_silence(out_pcm, sr, chunk.pause_after_ms);
            return true;
        }

        if (mode == 0 || mode == 1) {
            voca::TinyVocaEngine *eng = nullptr;
            int spk = 0;
            if (mode == 0) {
                if (!ensure_micro_ready()) return false;
                eng = &micro_engine_;
                /* micro-voca speakers: 4=sf1 (Story F), 5=sm3 (Story M) */
                spk = (voice_idx == 9) ? 5 : 4;
            } else {
                if (!ensure_voca_ready()) return false;
                eng = &voca_engine_;
                spk = (voice_idx == 9) ? 1 : 0;
            }

            float eff_speed = std::clamp(speed_mult / std::max(0.85f, chunk.length_scale / 1.08f), 0.65f, 1.85f);
            int sr = 24000;
            std::vector<voca::VocaWordTiming> v_words;
            voca::VocaPerf perf;
            if (!eng->synthesize(chunk.text, spk, eff_speed, out_pcm, sr, v_words, &perf) || out_pcm.empty()) {
                return false;
            }
            last_sr_ = sr;
            uint32_t speech_ms = (uint32_t)(((uint64_t)out_pcm.size() * 1000ULL) / (uint64_t)std::max(1, sr));
            if (!chunk.words.empty()) {
                if (v_words.size() == chunk.words.size()) {
                    for (size_t i = 0; i < chunk.words.size(); i++) {
                        chunk.words[i].start_ms = (uint32_t)(((uint64_t)v_words[i].start_sample * 1000ULL) / (uint64_t)sr);
                        chunk.words[i].end_ms   = (uint32_t)(((uint64_t)v_words[i].end_sample   * 1000ULL) / (uint64_t)sr);
                    }
                } else if (!v_words.empty()) {
                    uint32_t t0_ms = (uint32_t)(((uint64_t)v_words.front().start_sample * 1000ULL) / (uint64_t)sr);
                    uint32_t t1_ms = (uint32_t)(((uint64_t)v_words.back().end_sample    * 1000ULL) / (uint64_t)sr);
                    uint32_t span_ms = (t1_ms > t0_ms) ? (t1_ms - t0_ms) : speech_ms;
                    ProsodyParser::populate_estimated_word_timings(chunk, span_ms);
                    for (auto &w : chunk.words) { w.start_ms += t0_ms; w.end_ms += t0_ms; }
                } else {
                    ProsodyParser::populate_estimated_word_timings(chunk, speech_ms);
                }
            }
            /* Trim Micro-Voca's ~210 ms leading TOK_BOS silence so mid-sentence clauses flow seamlessly! */
            uint32_t lead_keep = (chunk.boundary == BoundaryType::MID_PHRASE_WRAP) ? 10 : 22;
            uint32_t trimmed_ms = ProsodyParser::trim_leading_silence(out_pcm, sr, 60, (int)lead_keep);
            if (trimmed_ms > 0) {
                for (auto &w : chunk.words) {
                    w.start_ms = (w.start_ms > trimmed_ms) ? (w.start_ms - trimmed_ms) : 0;
                    w.end_ms   = (w.end_ms   > trimmed_ms) ? (w.end_ms   - trimmed_ms) : 0;
                }
            }
            int tail_keep = (chunk.boundary == BoundaryType::MID_PHRASE_WRAP) ? 10
                          : (chunk.boundary == BoundaryType::CLAUSE_COMMA) ? 18 : 28;
            ProsodyParser::trim_vocoder_tail(out_pcm, sr, 60, tail_keep);
            ProsodyParser::apply_cosine_edges(out_pcm, sr, 6);
            ProsodyParser::append_silence(out_pcm, sr, chunk.pause_after_ms);
            return true;
        }

        /* TinyTTS 1.22M Dual-Core path (voice 5) */
        if (!ensure_tiny_ready()) return false;
        float eff_speed = std::clamp(speed_mult / std::max(0.85f, chunk.length_scale / 1.08f), 0.65f, 1.85f);

        int sr = 22050;
        std::vector<tiny::TinyWordTiming> t_words;
        tiny::SynthTimings perf;
        if (!tiny_engine_.synthesize(chunk.text, eff_speed, out_pcm, sr, t_words, true, &perf) || out_pcm.empty()) {
            return false;
        }
        last_sr_ = sr;

        uint32_t speech_ms = (uint32_t)(((uint64_t)out_pcm.size() * 1000ULL) / (uint64_t)std::max(1, sr));
        if (!chunk.words.empty()) {
            if (t_words.size() == chunk.words.size()) {
                for (size_t i = 0; i < chunk.words.size(); i++) {
                    chunk.words[i].start_ms = (uint32_t)(((uint64_t)t_words[i].start_sample * 1000ULL) / (uint64_t)sr);
                    chunk.words[i].end_ms   = (uint32_t)(((uint64_t)t_words[i].end_sample   * 1000ULL) / (uint64_t)sr);
                }
            } else if (!t_words.empty()) {
                uint32_t t0_ms = (uint32_t)(((uint64_t)t_words.front().start_sample * 1000ULL) / (uint64_t)sr);
                uint32_t t1_ms = (uint32_t)(((uint64_t)t_words.back().end_sample    * 1000ULL) / (uint64_t)sr);
                uint32_t span_ms = (t1_ms > t0_ms) ? (t1_ms - t0_ms) : speech_ms;
                ProsodyParser::populate_estimated_word_timings(chunk, span_ms);
                for (auto &w : chunk.words) { w.start_ms += t0_ms; w.end_ms += t0_ms; }
            } else {
                ProsodyParser::populate_estimated_word_timings(chunk, speech_ms);
            }
        }

        ProsodyParser::trim_vocoder_tail(out_pcm, sr, 70, 18);
        ProsodyParser::apply_cosine_edges(out_pcm, sr, 6);
        ProsodyParser::append_silence(out_pcm, sr, chunk.pause_after_ms);
        return true;
    }

    bool is_lexicon_ready() {
        if (!nano_engine_.is_loaded() && !nano_model_.empty() && !nano_voices_.empty() && !nano_lex_us_.empty()) {
            /* Fast G2P-only path? We can reuse full load or light NanoG2P; full load is cached once! */
            return ensure_nano_ready();
        }
        return nano_engine_.is_loaded();
    }

    const nano::NanoTtsEngine &nano_engine() const { return nano_engine_; }
    std::string nano_lex_us() const { return nano_lex_us_; }
    std::string nano_lex_gb() const { return nano_lex_gb_; }
    std::string pron_path()   const { return pron_path_; }

    void set_pronunciation_path(const std::string &path) {
        pron_path_ = path;
        if (nano_engine_.is_loaded()) {
            nano_engine_.load_pronunciation_overrides(pron_path_);
        }
    }

    int reload_pronunciations(uint64_t *hash_out = nullptr) {
        int cnt = 0;
        if (nano_engine_.is_loaded()) {
            cnt = nano_engine_.load_pronunciation_overrides(pron_path_);
            if (hash_out) *hash_out = nano_engine_.pronunciation_hash();
        } else {
            /* Compute hash even before lazy model load so cache keys stay accurate */
            nano::NanoG2P tmp;
            cnt = tmp.load_pronunciation_overrides(pron_path_);
            if (hash_out) *hash_out = tmp.pronunciation_hash();
        }
        return cnt;
    }

private:
    bool ensure_nano_ready() {
        if (!nano_engine_.is_loaded()) {
            if (!nano_engine_.load(nano_model_, nano_voices_, nano_lex_us_, nano_lex_gb_)) return false;
            if (!pron_path_.empty()) {
                nano_engine_.load_pronunciation_overrides(pron_path_);
            }
            /* Q8_BLOCKS_D16_IO: 20 ConvNeXt 128<->384 blocks on dual-core 2x3 Q8MAC + AUX,
             * 4 delicate inp/head layers on 16-bit 2x3 D16MAC (env_corr=0.99954, crisp studio phase!). */
            nano_engine_.set_compute_mode(nano::NanoComputeMode::Q8_BLOCKS_D16_IO);
        }
        if (active_aux_owner_ != 4) {
            micro_engine_.set_aux_hooks({});
            voca_engine_.set_aux_hooks({});
            tiny_engine_.set_aux_hooks({});
            if (aux_.init_nano(nano_engine_, 72)) {
                nano_engine_.set_aux_hooks(aux_.nano_hooks());
            } else {
                nano_engine_.set_aux_hooks({});
            }
            active_aux_owner_ = 4;
        }
        return true;
    }

    bool ensure_micro_ready() {
        if (!micro_engine_.is_loaded()) {
            if (!micro_engine_.load(micro_model_, voca_lex_)) return false;
        }
        if (active_aux_owner_ != 1) {
            nano_engine_.set_aux_hooks({});
            voca_engine_.set_aux_hooks({});
            tiny_engine_.set_aux_hooks({});
            if (aux_.init_voca(micro_engine_, 45)) {
                micro_engine_.set_aux_hooks(aux_.voca_hooks());
            } else {
                micro_engine_.set_aux_hooks({});
            }
            active_aux_owner_ = 1;
        }
        return true;
    }

    bool ensure_voca_ready() {
        if (!voca_engine_.is_loaded()) {
            if (!voca_engine_.load(voca_model_, voca_lex_)) return false;
        }
        if (active_aux_owner_ != 2) {
            nano_engine_.set_aux_hooks({});
            micro_engine_.set_aux_hooks({});
            tiny_engine_.set_aux_hooks({});
            if (aux_.init_voca(voca_engine_, 45)) {
                voca_engine_.set_aux_hooks(aux_.voca_hooks());
            } else {
                voca_engine_.set_aux_hooks({});
            }
            active_aux_owner_ = 2;
        }
        return true;
    }

    bool ensure_tiny_ready() {
        if (!tiny_engine_.is_loaded()) {
            if (!tiny_engine_.load(tiny_model_, tiny_g2p_)) return false;
        }
        if (active_aux_owner_ != 3) {
            nano_engine_.set_aux_hooks({});
            micro_engine_.set_aux_hooks({});
            voca_engine_.set_aux_hooks({});
            if (aux_.init(tiny_engine_)) {
                tiny_engine_.set_aux_hooks(aux_.hooks());
            } else {
                tiny_engine_.set_aux_hooks({});
            }
            active_aux_owner_ = 3;
        }
        return true;
    }

    std::string nano_model_, nano_voices_, nano_lex_us_, nano_lex_gb_;
    std::string micro_model_, voca_model_, voca_lex_;
    std::string tiny_model_, tiny_g2p_;
    std::string pron_path_;
    nano::NanoTtsEngine nano_engine_;
    voca::TinyVocaEngine micro_engine_;
    voca::TinyVocaEngine voca_engine_;
    tiny::TinyTtsEngine tiny_engine_;
    tiny::TinyAuxCoprocessor aux_;
    int active_aux_owner_ = 0; /* 0=none, 1=micro, 2=voca, 3=tiny, 4=nano */
    int last_sr_ = 24000;
};

/* =========================================================================
 * Built-In Paced Cadence Preview Fallback
 * ========================================================================= */

class PacedPreviewBackend : public ITtsBackend {
public:
    TtsBackendKind kind() const override { return TtsBackendKind::PACED_PREVIEW; }
    const char *name() const override { return "Cadence Preview (No Neural Model Found)"; }
    int sample_rate() const override { return 22050; }
    bool is_neural_ready() const override { return false; }

    bool synthesize(SpeechChunk &chunk,
                    int voice_idx,
                    float speed_mult,
                    std::vector<int16_t> &out_pcm) override {
        out_pcm.clear();
        if (chunk.words.empty()) return false;

        const float wpm = 165.0f * speed_mult / std::max(0.75f, chunk.length_scale);
        const float ms_per_char = (60000.0f / (wpm * 5.2f));
        float total_ms = 0.0f;
        for (const auto &w : chunk.words) {
            total_ms += std::max(110.0f, (float)w.word.size() * ms_per_char);
        }
        uint32_t speech_ms = (uint32_t)std::max(180.0f, total_ms);
        ProsodyParser::populate_estimated_word_timings(chunk, speech_ms);

        const int sr = sample_rate();
        size_t n_samples = (size_t)(((int64_t)sr * speech_ms) / 1000);
        out_pcm.assign(n_samples, 0);

        const float base_hz = (voice_idx == 2 || voice_idx == 3) ? 165.0f : 235.0f;
        const float pi2 = 6.28318530718f;

        for (size_t wi = 0; wi < chunk.words.size(); wi++) {
            size_t s0 = (size_t)(((int64_t)sr * chunk.words[wi].start_ms) / 1000);
            size_t s1 = (size_t)(((int64_t)sr * chunk.words[wi].end_ms) / 1000);
            if (s0 >= n_samples) break;
            if (s1 > n_samples) s1 = n_samples;
            size_t pulse = std::min<size_t>(s1 - s0, (size_t)(sr / 28));
            float freq = base_hz * (chunk.is_dialogue ? 1.12f : 1.0f) * (1.0f + 0.03f * (wi % 4));
            for (size_t k = 0; k < pulse; k++) {
                float t = (float)k / (float)sr;
                float env = std::sin(3.14159265f * (float)k / (float)pulse);
                env *= env;
                out_pcm[s0 + k] = (int16_t)(std::sin(pi2 * freq * t) * env * 1400.0f);
            }
        }

        ProsodyParser::apply_cosine_edges(out_pcm, sr, 6);
        ProsodyParser::append_silence(out_pcm, sr, chunk.pause_after_ms);
        return true;
    }
};

/* =========================================================================
 * Helpers: Fast-Start First-Clause Split & Rolling 20 MB Disk Cache
 * ========================================================================= */

static bool tts_file_exists(const std::string &p) {
    struct stat st{};
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static void ensure_dir_exists(const std::string &dir) {
    if (dir.empty()) return;
    mkdir(dir.c_str(), 0755);
}

static uint64_t fnv1a_64(const std::string &s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

/*
 * Fast-Start split: if the very first sentence on the current page is long (> 75 chars, >= 10 words),
 * split ONLY that initial sentence at its first early comma/semicolon/colon (word 4..10) so audio
 * begins speaking ~2.5x faster while the rest of the sentence synthesizes in the background!
 */
static void apply_fast_start_split(std::vector<SpeechChunk> &chunks, size_t idx) {
    if (idx >= chunks.size()) return;
    const SpeechChunk &orig = chunks[idx];
    if (orig.text.size() < 75 || orig.words.size() < 10) return;

    int split_wi = -1;
    int max_w = std::min<int>((int)orig.words.size() - 4, 10);
    for (int wi = 3; wi <= max_w; wi++) {
        const std::string &w = orig.words[(size_t)wi].word;
        if (!w.empty()) {
            char last = w.back();
            if (last == ',' || last == ';' || last == ':') {
                split_wi = wi;
                break;
            }
        }
    }
    if (split_wi < 0) return;

    /* Find matching punctuation split point in normalized orig.text */
    size_t text_split = std::string::npos;
    size_t search_from = 20;
    size_t search_to = std::min(orig.text.size() - 12, (size_t)95);
    for (size_t p = search_from; p < search_to; p++) {
        if (orig.text[p] == ',' || orig.text[p] == ';' || orig.text[p] == ':') {
            text_split = p + 1;
            break;
        }
    }
    if (text_split == std::string::npos || text_split >= orig.text.size() - 8) return;

    SpeechChunk first = orig;
    SpeechChunk rest  = orig;

    first.text = orig.text.substr(0, text_split);
    size_t rs = text_split;
    while (rs < orig.text.size() && orig.text[rs] == ' ') rs++;
    rest.text = orig.text.substr(rs);
    if (first.text.size() < 12 || rest.text.size() < 12) return;

    first.words.assign(orig.words.begin(), orig.words.begin() + split_wi + 1);
    rest.words.assign(orig.words.begin() + split_wi + 1, orig.words.end());
    if (first.words.empty() || rest.words.empty()) return;

    first.pause_after_ms = 120;
    first.boundary = BoundaryType::CLAUSE_COMMA;
    uint32_t split_off = rest.words.front().chapter_byte_offset;
    if (split_off > orig.text_offset && split_off < orig.text_offset + orig.text_length) {
        first.text_length = (uint16_t)(split_off - orig.text_offset);
        rest.text_offset  = split_off;
        rest.text_length  = (uint16_t)((orig.text_offset + orig.text_length) - split_off);
    }

    chunks[idx] = std::move(first);
    chunks.insert(chunks.begin() + (ptrdiff_t)idx + 1, std::move(rest));
}

/* =========================================================================
 * TtsEngine Implementation
 * ========================================================================= */

static void sdl_audio_cb(void *userdata, Uint8 *stream, int len) {
    auto *eng = (TtsEngine *)userdata;
    if (eng) eng->audio_callback(stream, len);
}

TtsEngine::TtsEngine() = default;
TtsEngine::~TtsEngine() { shutdown(); }

const char *TtsEngine::voice_name(int voice_idx) {
    static const char *kNames[10] = {
        "Kokoro Heart (US)",
        "Kokoro George (UK)",
        "Kokoro Bella (US)",
        "Kokoro Michael (US)",
        "Kokoro Fenrir (US)",
        "Kokoro Emma (UK)",
        "Kokoro Isabella (UK)",
        "Kokoro Lewis (UK)",
        "Micro Story F",
        "Micro Story M"
    };
    if (voice_idx < 0 || voice_idx >= 10) voice_idx = 0;
    return kNames[voice_idx];
}

const char *TtsEngine::voice_desc(int voice_idx) {
    static const char *kDescs[10] = {
        "Kokoro Nano Heart — Warm US Female",
        "Kokoro Nano George — Classic British Male",
        "Kokoro Nano Bella — Expressive US Female",
        "Kokoro Nano Michael — Smooth US Male",
        "Kokoro Nano Fenrir — Deep Audiobook US Male",
        "Kokoro Nano Emma — Refined British Female",
        "Kokoro Nano Isabella — Warm British Female",
        "Kokoro Nano Lewis — Crisp British Male",
        "Micro-Voca Story Female (Classic)",
        "Micro-Voca Story Male (Classic)"
    };
    if (voice_idx < 0 || voice_idx >= 10) voice_idx = 0;
    return kDescs[voice_idx];
}

/* =========================================================================
 * 4:1 IMA-ADPCM Codec (24 kHz speech = 12 KB/s -> ~300 MB per 7h novel!)
 * ========================================================================= */
static const int kImaIndexTable[16] = {
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8
};
static const int kImaStepTable[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31,
    34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143,
    157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
    724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024,
    3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
};

static void encode_ima_adpcm(const int16_t *pcm, size_t n, std::vector<uint8_t> &out) {
    out.assign((n + 1) / 2, 0);
    int pred = 0;
    int idx = 0;
    for (size_t i = 0; i < n; i++) {
        int diff = (int)pcm[i] - pred;
        int sign = 0;
        if (diff < 0) { sign = 8; diff = -diff; }
        int step = kImaStepTable[idx];
        int delta = 0;
        int vpdiff = step >> 3;
        if (diff >= step) { delta |= 4; diff -= step; vpdiff += step; }
        step >>= 1;
        if (diff >= step) { delta |= 2; diff -= step; vpdiff += step; }
        step >>= 1;
        if (diff >= step) { delta |= 1; vpdiff += step; }
        if (sign) pred -= vpdiff;
        else      pred += vpdiff;
        if (pred > 32767) pred = 32767;
        else if (pred < -32768) pred = -32768;
        idx += kImaIndexTable[delta];
        if (idx < 0) idx = 0;
        else if (idx > 88) idx = 88;
        uint8_t nib = (uint8_t)(delta | sign);
        if ((i & 1U) == 0) out[i >> 1] = nib;
        else               out[i >> 1] |= (uint8_t)(nib << 4);
    }
}

static void decode_ima_adpcm(const uint8_t *in, size_t n, int16_t *pcm) {
    int pred = 0;
    int idx = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t nib = ((i & 1U) == 0) ? (in[i >> 1] & 0x0FU) : ((in[i >> 1] >> 4) & 0x0FU);
        int step = kImaStepTable[idx];
        int vpdiff = step >> 3;
        if (nib & 4) vpdiff += step;
        if (nib & 2) vpdiff += (step >> 1);
        if (nib & 1) vpdiff += (step >> 2);
        if (nib & 8) pred -= vpdiff;
        else         pred += vpdiff;
        if (pred > 32767) pred = 32767;
        else if (pred < -32768) pred = -32768;
        idx += kImaIndexTable[nib];
        if (idx < 0) idx = 0;
        else if (idx > 88) idx = 88;
        pcm[i] = (int16_t)pred;
    }
}

std::string TtsEngine::cache_filename_for(const std::string &text, int voice_idx, int speed_pct) const {
    std::string key = text + "|" + std::to_string(voice_idx) + "|" + std::to_string(speed_pct) + "|v4";
    if (pron_hash_ != 0) {
        key += "|p" + std::to_string((unsigned long long)pron_hash_);
    }
    uint64_t h = fnv1a_64(key);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "/%016llx.ttc", (unsigned long long)h);
    return std::string(buf);
}

std::string TtsEngine::cache_path_for(const std::string &text, int voice_idx, int speed_pct) const {
    if (cache_dir_.empty()) return "";
    return cache_dir_ + cache_filename_for(text, voice_idx, speed_pct);
}

std::string TtsEngine::baked_path_for(const std::string &book_id, const std::string &text, int voice_idx, int speed_pct) const {
    if (audiobooks_dir_.empty() || book_id.empty()) return "";
    return audiobooks_dir_ + "/" + book_id + cache_filename_for(text, voice_idx, speed_pct);
}

bool TtsEngine::load_from_cache(const std::string &path, SpeechChunk &chunk, std::vector<int16_t> &out_pcm) const {
    if (path.empty()) return false;
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;

    uint8_t hdr[16];
    if (std::fread(hdr, 1, 16, f) != 16) {
        std::fclose(f);
        return false;
    }
    bool is_v1 = (std::memcmp(hdr, "TTC1", 4) == 0);
    bool is_v2 = (std::memcmp(hdr, "TTC2", 4) == 0);
    if (!is_v1 && !is_v2) {
        std::fclose(f);
        return false;
    }
    uint32_t sr = 0, nw = 0, ns = 0;
    std::memcpy(&sr, hdr + 4, 4);
    std::memcpy(&nw, hdr + 8, 4);
    std::memcpy(&ns, hdr + 12, 4);
    if (sr != (uint32_t)sample_rate_ || ns == 0 || ns > 2000000 || nw != chunk.words.size()) {
        std::fclose(f);
        return false;
    }

    for (uint32_t i = 0; i < nw; i++) {
        uint32_t se[2];
        if (std::fread(se, 4, 2, f) != 2) { std::fclose(f); return false; }
        chunk.words[i].start_ms = se[0];
        chunk.words[i].end_ms   = se[1];
    }
    out_pcm.resize(ns);
    if (is_v1) {
        if (std::fread(out_pcm.data(), 2, ns, f) != ns) {
            out_pcm.clear();
            std::fclose(f);
            return false;
        }
    } else {
        size_t nb = (ns + 1U) / 2U;
        std::vector<uint8_t> enc(nb);
        if (std::fread(enc.data(), 1, nb, f) != nb) {
            out_pcm.clear();
            std::fclose(f);
            return false;
        }
        decode_ima_adpcm(enc.data(), ns, out_pcm.data());
    }
    std::fclose(f);
    utime(path.c_str(), nullptr); /* Touch mtime for LRU */
    return true;
}

void TtsEngine::save_to_cache(const std::string &path, const SpeechChunk &chunk, const std::vector<int16_t> &pcm, bool prune_lru) {
    if (path.empty() || pcm.empty()) return;
    std::string tmp = path + ".tmp";
    FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;

    uint32_t sr = (uint32_t)sample_rate_;
    uint32_t nw = (uint32_t)chunk.words.size();
    uint32_t ns = (uint32_t)pcm.size();
    std::fwrite("TTC2", 1, 4, f);
    std::fwrite(&sr, 4, 1, f);
    std::fwrite(&nw, 4, 1, f);
    std::fwrite(&ns, 4, 1, f);
    for (uint32_t i = 0; i < nw; i++) {
        uint32_t se[2] = { chunk.words[i].start_ms, chunk.words[i].end_ms };
        std::fwrite(se, 4, 2, f);
    }
    std::vector<uint8_t> enc;
    encode_ima_adpcm(pcm.data(), ns, enc);
    std::fwrite(enc.data(), 1, enc.size(), f);
    std::fclose(f);
    rename(tmp.c_str(), path.c_str());

    if (prune_lru && (++cache_writes_ % 10 == 0)) {
        prune_cache_lru();
    }
}

void TtsEngine::prune_cache_lru() {
    if (cache_dir_.empty()) return;
    DIR *d = opendir(cache_dir_.c_str());
    if (!d) return;
    struct Entry { std::string path; time_t mtime; uint64_t size; };
    std::vector<Entry> files;
    uint64_t total = 0;
    while (struct dirent *ent = readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        std::string p = cache_dir_ + "/" + ent->d_name;
        struct stat st{};
        if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            files.push_back({p, st.st_mtime, (uint64_t)st.st_size});
            total += (uint64_t)st.st_size;
        }
    }
    closedir(d);

    constexpr uint64_t MAX_CACHE_BYTES = 64ULL * 1024ULL * 1024ULL; /* 64 MB ADPCM ~= 90 min! */
    if (total <= MAX_CACHE_BYTES) return;

    std::sort(files.begin(), files.end(), [](const Entry &a, const Entry &b) {
        return a.mtime < b.mtime;
    });
    for (const auto &e : files) {
        if (total <= MAX_CACHE_BYTES * 8 / 10) break;
        unlink(e.path.c_str());
        total = (total > e.size) ? (total - e.size) : 0;
    }
}

bool TtsEngine::init(const std::string &voice_dir,
                     const std::string &bundled_tts_dir,
                     const std::string &pron_dict_path,
                     const std::string &cache_dir,
                     const std::string &audiobooks_dir) {
    pron_path_      = pron_dict_path;
    cache_dir_      = cache_dir;
    audiobooks_dir_ = audiobooks_dir;
    if (!cache_dir_.empty()) {
        ensure_dir_exists(cache_dir_);
    }
    if (!audiobooks_dir_.empty()) {
        ensure_dir_exists(audiobooks_dir_);
    }

    /* 1. Try Unified Dual-Core Neural Backend: Kokoro Nano (8 US/UK voices) + Micro-Voca */
    if (!backend_) {
        auto find_asset = [&](const std::string &fname) -> std::string {
            if (tts_file_exists(voice_dir + "/" + fname)) return voice_dir + "/" + fname;
            if (tts_file_exists(bundled_tts_dir + "/" + fname)) return bundled_tts_dir + "/" + fname;
            if (tts_file_exists("assets/tts/" + fname)) return "assets/tts/" + fname;
            if (tts_file_exists("/mnt/assets/tts/" + fname)) return "/mnt/assets/tts/" + fname;
            return "";
        };

        std::string nm = find_asset("nano_edge.ne8");
        std::string nv = find_asset("nano_voices.bin");
        std::string nu = find_asset("nano_lex_us.bin");
        std::string ng = find_asset("nano_lex_gb.bin");
        std::string mm = find_asset("microvoca_en.tv8");
        std::string vm = find_asset("tinyvoca_en.tv8");
        std::string vl = find_asset("voca_lex.bin");
        std::string tm = find_asset("tinytts_en.t16");
        std::string tg = find_asset("tiny_cmu.g2p");

        if ((!nm.empty() && !nv.empty() && !nu.empty()) ||
            (!mm.empty() && !vl.empty()) || (!vm.empty() && !vl.empty()) || (!tm.empty() && !tg.empty())) {
            auto *hb = new HybridNeuralBackend();
            if (hb->configure(nm, nv, nu, ng, mm, vm, vl, tm, tg)) {
                hb->set_pronunciation_path(pron_path_);
                hb->reload_pronunciations(&pron_hash_);
                backend_ = hb;
            } else {
                delete hb;
            }
        }
    }

    /* 2. Optional Kitten-TTS-2 Pico fallback if user placed it on SD */
    if (!backend_) {
        std::string k2p, g2p;
        if (tts_file_exists(voice_dir + "/kitten_pico_en.k2p")) k2p = voice_dir + "/kitten_pico_en.k2p";
        if (tts_file_exists(voice_dir + "/cmu_en.g2p")) g2p = voice_dir + "/cmu_en.g2p";
        if (!k2p.empty() && !g2p.empty()) {
            auto *kb = new kitten::KittenTtsBackend();
            if (kb->load(k2p, g2p)) backend_ = kb;
            else delete kb;
        }
    }

    /* 3. Graceful fallback */
    if (!backend_) {
        backend_ = new PacedPreviewBackend();
    }
    sample_rate_ = backend_->sample_rate();

    if (SDL_WasInit(SDL_INIT_AUDIO) == 0) {
        SDL_InitSubSystem(SDL_INIT_AUDIO);
    }

    SDL_AudioSpec want{}, have{};
    want.freq     = sample_rate_;
    want.format   = AUDIO_S16SYS;
    want.channels = 1;
    want.samples  = 1024;
    want.callback = sdl_audio_cb;
    want.userdata = this;

    audio_dev_ = SDL_OpenAudioDevice(nullptr, 0, &want, &have, 0);
    if (audio_dev_ == 0) {
        want.freq = 22050;
        audio_dev_ = SDL_OpenAudioDevice(nullptr, 0, &want, &have, 0);
    }
    if (audio_dev_ != 0) {
        sample_rate_ = have.freq;
        SDL_PauseAudioDevice(audio_dev_, 1);
    }

    quit_worker_ = false;
    worker_ = std::thread(&TtsEngine::worker_loop, this);
    return true;
}

void TtsEngine::shutdown() {
    stop_bake();
    stop();
    {
        std::lock_guard<std::mutex> lk(mtx_);
        quit_worker_ = true;
        prebuf_q_.clear();
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();

    if (audio_dev_ != 0) {
        SDL_CloseAudioDevice(audio_dev_);
        audio_dev_ = 0;
    }
    delete backend_;
    backend_ = nullptr;
}

bool TtsEngine::is_neural_loaded() const {
    return backend_ && backend_->is_neural_ready();
}

bool TtsEngine::is_aux_active() const {
    if (!backend_ || backend_->kind() != TtsBackendKind::HYBRID_DUALCORE) return false;
    return static_cast<const HybridNeuralBackend *>(backend_)->is_aux_active();
}

const char *TtsEngine::backend_name() const {
    return backend_ ? backend_->name() : "None";
}

void TtsEngine::set_idle_prebuffer(bool enabled) {
    idle_prebuf_enabled_.store(enabled);
    if (!enabled) {
        std::lock_guard<std::mutex> lk(mtx_);
        prebuf_q_.clear();
    }
}

void TtsEngine::hint_reading_position(const Chapter &chapter,
                                      int chapter_idx,
                                      uint32_t start_byte_offset,
                                      int voice_idx,
                                      int speed_pct) {
    if (!idle_prebuf_enabled_.load() || !is_neural_loaded() || state_playing_.load()) return;
    auto chunks = parser_.parse_chapter(chapter, chapter_idx);
    if (chunks.empty()) return;

    size_t start_idx = 0;
    for (size_t i = 0; i < chunks.size(); i++) {
        if (chunks[i].text_offset + chunks[i].text_length > start_byte_offset) {
            start_idx = i;
            break;
        }
    }
    /* Match the exact Fast-Start split that pressing A will request so cache keys match 100%! */
    apply_fast_start_split(chunks, start_idx);

    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (state_playing_.load()) return;
        prebuf_q_.clear();
        prebuf_voice_idx_ = voice_idx;
        prebuf_speed_pct_ = std::max(75, std::min(200, speed_pct));
        /* Queue up to 4 upcoming chunks at the current page for silent background caching */
        for (size_t k = 0; k < 4 && start_idx + k < chunks.size(); k++) {
            std::string cp = cache_path_for(chunks[start_idx + k].text, prebuf_voice_idx_, prebuf_speed_pct_);
            if (!tts_file_exists(cp)) {
                prebuf_q_.push_back(std::move(chunks[start_idx + k]));
            }
        }
    }
    cv_.notify_one();
}

bool TtsEngine::start_chapter(const Chapter &chapter,
                              int chapter_idx,
                              uint32_t start_byte_offset,
                              int voice_idx,
                              int speed_pct,
                              int sleep_minutes) {
    auto chunks = parser_.parse_chapter(chapter, chapter_idx);
    if (chunks.empty()) return false;

    /* Find first chunk at or containing start_byte_offset */
    size_t start_idx = 0;
    for (size_t i = 0; i < chunks.size(); i++) {
        if (chunks[i].text_offset + chunks[i].text_length > start_byte_offset) {
            start_idx = i;
            break;
        }
    }

    /* Fast-Start: split long opening sentence at its first clause for ~2.5x faster first audio! */
    apply_fast_start_split(chunks, start_idx);

    if (audio_dev_ != 0) SDL_LockAudioDevice(audio_dev_);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        prebuf_q_.clear();
        chapter_chunks_ = std::move(chunks);
        next_synth_idx_ = start_idx;
        ready_q_.clear();
        voice_idx_      = voice_idx;
        speed_pct_      = std::max(75, std::min(200, speed_pct));
        sleep_mode_min_ = sleep_minutes;
        fade_out_gain_  = 1.0f;
        if (sleep_minutes > 0) {
            sleep_deadline_ms_ = SDL_GetTicks() + (uint64_t)sleep_minutes * 60000ULL;
        } else {
            sleep_deadline_ms_ = 0;
        }
        cur_hl_ = ActiveSpeechHighlight();
        cur_hl_.active       = true;
        cur_hl_.chapter_idx  = chapter_idx;
        cur_hl_.chunk_index  = (uint32_t)start_idx;
        cur_hl_.total_chunks = (uint32_t)chapter_chunks_.size();
        cur_hl_.sent_offset  = chapter_chunks_[start_idx].text_offset;
        cur_hl_.sent_len     = chapter_chunks_[start_idx].text_length;
        if (!chapter_chunks_[start_idx].words.empty()) {
            cur_hl_.word_offset = chapter_chunks_[start_idx].words[0].chapter_byte_offset;
            cur_hl_.word_len    = chapter_chunks_[start_idx].words[0].byte_len;
        } else {
            cur_hl_.word_offset = cur_hl_.sent_offset;
            cur_hl_.word_len    = 1;
        }
        chapter_finished_.store(false);
        state_buffering_.store(true);
        state_playing_.store(true);
        state_paused_.store(false);
    }
    if (audio_dev_ != 0) {
        SDL_UnlockAudioDevice(audio_dev_);
        SDL_PauseAudioDevice(audio_dev_, 0);
    }
    cv_.notify_all();
    return true;
}

void TtsEngine::pause() {
    if (!state_playing_.load()) return;
    state_paused_.store(true);
    if (audio_dev_ != 0) SDL_PauseAudioDevice(audio_dev_, 1);
}

void TtsEngine::resume() {
    if (!state_playing_.load()) return;
    /* Smart Resume: replay active sentence from start (or previous sentence if < 0.5s in!) */
    if (audio_dev_ != 0) SDL_LockAudioDevice(audio_dev_);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!ready_q_.empty()) {
            const size_t half_sec = (size_t)std::max(1, sample_rate_ / 2);
            if (ready_q_.front().play_pos > half_sec) {
                ready_q_.front().play_pos = 0;
            } else if (has_last_completed_ && !last_completed_chunk_.pcm.empty() &&
                       last_completed_chunk_.chunk_index + 1U == ready_q_.front().chunk_index) {
                last_completed_chunk_.play_pos = 0;
                ready_q_.push_front(std::move(last_completed_chunk_));
                has_last_completed_ = false;
            } else {
                ready_q_.front().play_pos = 0;
            }
            const ReadyAudioChunk &front = ready_q_.front();
            cur_hl_.active      = true;
            cur_hl_.chapter_idx = front.chunk.chapter_idx;
            cur_hl_.chunk_index = front.chunk_index;
            cur_hl_.sent_offset = front.chunk.text_offset;
            cur_hl_.sent_len    = front.chunk.text_length;
            if (!front.chunk.words.empty()) {
                cur_hl_.word_offset = front.chunk.words.front().chapter_byte_offset;
                cur_hl_.word_len    = front.chunk.words.front().byte_len;
            }
        }
    }
    if (audio_dev_ != 0) SDL_UnlockAudioDevice(audio_dev_);
    state_paused_.store(false);
    if (audio_dev_ != 0) SDL_PauseAudioDevice(audio_dev_, 0);
}

void TtsEngine::toggle_pause() {
    if (state_paused_.load()) resume();
    else pause();
}

void TtsEngine::stop() {
    if (audio_dev_ != 0) {
        SDL_PauseAudioDevice(audio_dev_, 1);
        SDL_LockAudioDevice(audio_dev_);
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        state_playing_.store(false);
        state_paused_.store(false);
        state_buffering_.store(false);
        ready_q_.clear();
        has_last_completed_ = false;
        last_completed_chunk_.pcm.clear();
        cur_hl_.active = false;
    }
    if (audio_dev_ != 0) SDL_UnlockAudioDevice(audio_dev_);
}

void TtsEngine::skip_sentences(int delta) {
    if (!state_playing_.load()) return;
    if (audio_dev_ != 0) SDL_LockAudioDevice(audio_dev_);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!chapter_chunks_.empty()) {
            int cur_idx = (int)cur_hl_.chunk_index;
            int target = std::max(0, std::min((int)chapter_chunks_.size() - 1, cur_idx + delta));
            ready_q_.clear();
            has_last_completed_ = false;
            last_completed_chunk_.pcm.clear();
            next_synth_idx_ = (size_t)target;
            cur_hl_.chunk_index = (uint32_t)target;
            cur_hl_.sent_offset = chapter_chunks_[(size_t)target].text_offset;
            cur_hl_.sent_len    = chapter_chunks_[(size_t)target].text_length;
            if (!chapter_chunks_[(size_t)target].words.empty()) {
                cur_hl_.word_offset = chapter_chunks_[(size_t)target].words[0].chapter_byte_offset;
                cur_hl_.word_len    = chapter_chunks_[(size_t)target].words[0].byte_len;
            }
            state_buffering_.store(true);
        }
    }
    if (audio_dev_ != 0) SDL_UnlockAudioDevice(audio_dev_);
    cv_.notify_all();
}

void TtsEngine::set_speed(int speed_pct) {
    std::lock_guard<std::mutex> lk(mtx_);
    speed_pct_ = std::max(75, std::min(200, speed_pct));
}

void TtsEngine::set_voice(int voice_idx) {
    std::lock_guard<std::mutex> lk(mtx_);
    voice_idx_ = std::max(0, std::min(voice_count() - 1, voice_idx));
}

int TtsEngine::reload_pronunciations() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!backend_ || backend_->kind() != TtsBackendKind::HYBRID_DUALCORE) return 0;
    auto *hb = static_cast<HybridNeuralBackend *>(backend_);
    hb->set_pronunciation_path(pron_path_);
    uint64_t h = 0;
    int cnt = hb->reload_pronunciations(&h);
    pron_hash_ = h;
    return cnt;
}

void TtsEngine::set_sleep_timer(int minutes) {
    std::lock_guard<std::mutex> lk(mtx_);
    sleep_mode_min_ = minutes;
    fade_out_gain_ = 1.0f;
    sleep_deadline_ms_ = (minutes > 0) ? (SDL_GetTicks() + (uint64_t)minutes * 60000ULL) : 0;
}

ActiveSpeechHighlight TtsEngine::get_active_highlight() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return cur_hl_;
}

bool TtsEngine::consume_chapter_finished() {
    return chapter_finished_.exchange(false);
}

int TtsEngine::estimated_remaining_sec() const {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!state_playing_.load() || chapter_chunks_.empty()) return 0;
    size_t idx = cur_hl_.chunk_index;
    size_t chars = 0;
    for (size_t i = idx; i < chapter_chunks_.size(); i++) {
        chars += chapter_chunks_[i].text.size();
    }
    float chars_per_sec = 14.5f * ((float)speed_pct_ / 100.0f);
    return (int)(chars / std::max(5.0f, chars_per_sec));
}

void TtsEngine::set_active_book_id(const std::string &book_id) {
    std::lock_guard<std::mutex> lk(mtx_);
    active_book_id_ = book_id;
}

void TtsEngine::build_chapter_chunks(const Chapter &chapter,
                                     int chapter_idx,
                                     std::vector<SpeechChunk> &out_chunks) const {
    out_chunks = parser_.parse_chapter(chapter, chapter_idx);
    apply_fast_start_split(out_chunks, 0);
}

bool TtsEngine::audition_word(const std::string &word, int voice_idx, int speed_pct) {
    if (word.empty()) return false;
    stop_bake();
    stop();

    SpeechChunk c;
    c.chapter_idx    = -1;
    c.text_offset    = 0;
    c.text_length    = (uint16_t)std::min<size_t>(word.size(), 65535);
    c.text           = word + ".";
    c.boundary       = BoundaryType::SENTENCE_END;
    c.pause_after_ms = 120;
    WordSpanTiming wt;
    wt.chapter_byte_offset = 0;
    wt.byte_len            = (uint16_t)std::min<size_t>(word.size(), 65535);
    c.words.push_back(wt);

    if (audio_dev_ != 0) SDL_LockAudioDevice(audio_dev_);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        chapter_chunks_.clear();
        chapter_chunks_.push_back(std::move(c));
        ready_q_.clear();
        has_last_completed_ = false;
        last_completed_chunk_.pcm.clear();
        next_synth_idx_     = 0;
        voice_idx_          = std::max(0, std::min(voice_count() - 1, voice_idx));
        speed_pct_          = std::max(75, std::min(200, speed_pct));
        sleep_mode_min_     = 0;
        sleep_deadline_ms_  = 0;
        fade_out_gain_      = 1.0f;
        bypass_cache_once_  = true;
        cur_hl_             = ActiveSpeechHighlight();
        cur_hl_.active      = false;
        chapter_finished_.store(false);
        state_buffering_.store(true);
        state_playing_.store(true);
        state_paused_.store(false);
    }
    if (audio_dev_ != 0) {
        SDL_UnlockAudioDevice(audio_dev_);
        SDL_PauseAudioDevice(audio_dev_, 0);
    }
    cv_.notify_all();
    return true;
}

bool TtsEngine::start_bake(const std::string &book_id,
                           const std::vector<SpeechChunk> &chunks,
                           const std::vector<int> &chunk_chapters,
                           int total_chapters,
                           int voice_idx,
                           int speed_pct) {
    if (book_id.empty() || chunks.empty() || audiobooks_dir_.empty()) return false;
    stop();
    ensure_dir_exists(audiobooks_dir_);
    ensure_dir_exists(audiobooks_dir_ + "/" + book_id);

    {
        std::lock_guard<std::mutex> lk(mtx_);
        bake_book_id_        = book_id;
        bake_chunks_         = chunks;
        bake_chunk_chapters_ = chunk_chapters;
        bake_next_idx_       = 0;
        bake_voice_idx_      = std::max(0, std::min(voice_count() - 1, voice_idx));
        bake_speed_pct_      = std::max(75, std::min(200, speed_pct));
        bake_start_ms_       = SDL_GetTicks();
        bake_synth_ms_sum_   = 0;
        bake_synth_count_    = 0;
        bake_status_         = BakeStatus();
        bake_status_.active         = true;
        bake_status_.finished       = false;
        bake_status_.total_chunks   = (int)chunks.size();
        bake_status_.total_chapters = total_chapters;
        bake_status_.cur_chapter    = chunk_chapters.empty() ? 0 : chunk_chapters[0];
        state_baking_.store(true);
    }
    cv_.notify_all();
    return true;
}

void TtsEngine::stop_bake() {
    std::lock_guard<std::mutex> lk(mtx_);
    state_baking_.store(false);
    bake_status_.active = false;
    bake_chunks_.clear();
    bake_chunk_chapters_.clear();
    bake_next_idx_ = 0;
}

BakeStatus TtsEngine::get_bake_status() const {
    std::lock_guard<std::mutex> lk(mtx_);
    BakeStatus s = bake_status_;
    if (s.active) s.elapsed_ms = SDL_GetTicks() - bake_start_ms_;
    return s;
}

int TtsEngine::count_baked_files(const std::string &book_id, uint64_t *bytes_out) const {
    if (bytes_out) *bytes_out = 0;
    if (audiobooks_dir_.empty() || book_id.empty()) return 0;
    std::string dir = audiobooks_dir_ + "/" + book_id;
    DIR *d = opendir(dir.c_str());
    if (!d) return 0;
    int cnt = 0;
    uint64_t bytes = 0;
    while (struct dirent *ent = readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        std::string p = dir + "/" + ent->d_name;
        struct stat st{};
        if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            cnt++;
            bytes += (uint64_t)st.st_size;
        }
    }
    closedir(d);
    if (bytes_out) *bytes_out = bytes;
    return cnt;
}

int TtsEngine::delete_baked_book(const std::string &book_id) {
    stop_bake();
    if (audiobooks_dir_.empty() || book_id.empty()) return 0;
    std::string dir = audiobooks_dir_ + "/" + book_id;
    DIR *d = opendir(dir.c_str());
    if (!d) return 0;
    int removed = 0;
    while (struct dirent *ent = readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        std::string p = dir + "/" + ent->d_name;
        if (unlink(p.c_str()) == 0) removed++;
    }
    closedir(d);
    rmdir(dir.c_str());
    return removed;
}

void TtsEngine::scan_unknown_words(const Book &book,
                                   int voice_idx,
                                   std::vector<UnknownWordEntry> &out) const {
    out.clear();
    nano::NanoG2P local_g2p;
    const nano::NanoTtsEngine *eng_ptr = nullptr;
    char accent = (voice_idx == 1 || voice_idx == 5 || voice_idx == 6 || voice_idx == 7) ? 'b' : 'a';

    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (backend_ && backend_->kind() == TtsBackendKind::HYBRID_DUALCORE) {
            auto *hb = static_cast<HybridNeuralBackend *>(backend_);
            if (hb->nano_engine().is_loaded()) {
                eng_ptr = &hb->nano_engine();
            } else if (!hb->nano_lex_us().empty()) {
                local_g2p.load(hb->nano_lex_us(), hb->nano_lex_gb());
                if (!hb->pron_path().empty()) local_g2p.load_pronunciation_overrides(hb->pron_path());
            }
        }
    }
    if (!eng_ptr && !local_g2p.is_loaded()) return;

    struct Stat { std::string display; int count = 0; int cap_count = 0; };
    std::unordered_map<std::string, Stat> counts;
    counts.reserve(4096);

    for (const auto &ch : book.chapters) {
        if (!ch.loaded) continue;
        for (const auto &p : ch.paragraphs) {
            const std::string &s = p.text;
            size_t i = 0, n = s.size();
            while (i < n) {
                while (i < n && !std::isalpha((unsigned char)s[i])) i++;
                size_t st = i;
                while (i < n) {
                    unsigned char c = (unsigned char)s[i];
                    if (std::isalpha(c)) { i++; continue; }
                    if ((c == '\'' || c == '-') && i + 1 < n && std::isalpha((unsigned char)s[i + 1])) {
                        i++;
                        continue;
                    }
                    /* UTF-8 right single curly quote E2 80 99 inside word (e.g. F’lar) */
                    if (c == 0xE2 && i + 3 < n && (unsigned char)s[i + 1] == 0x80 &&
                        (unsigned char)s[i + 2] == 0x99 && std::isalpha((unsigned char)s[i + 3])) {
                        i += 3;
                        continue;
                    }
                    break;
                }
                if (i > st + 1) {
                    std::string raw = s.substr(st, i - st);
                    /* Normalize curly apostrophe to ASCII ' */
                    std::string clean;
                    clean.reserve(raw.size());
                    for (size_t k = 0; k < raw.size(); k++) {
                        if ((unsigned char)raw[k] == 0xE2 && k + 2 < raw.size() &&
                            (unsigned char)raw[k + 1] == 0x80 && (unsigned char)raw[k + 2] == 0x99) {
                            clean.push_back('\'');
                            k += 2;
                        } else {
                            clean.push_back(raw[k]);
                        }
                    }
                    /* Strip possessive 's for base-name grouping */
                    if (clean.size() > 3 && clean.substr(clean.size() - 2) == "'s") {
                        clean.resize(clean.size() - 2);
                    }
                    if (clean.size() < 2) continue;
                    std::string low;
                    low.reserve(clean.size());
                    for (unsigned char c : clean) low.push_back((char)std::tolower(c));
                    auto &entry = counts[low];
                    if (entry.display.empty()) entry.display = clean;
                    if (std::isupper((unsigned char)clean[0])) {
                        entry.cap_count++;
                        if (std::islower((unsigned char)entry.display[0])) entry.display = clean;
                    }
                    entry.count++;
                }
            }
        }
    }

    for (const auto &kv : counts) {
        const std::string &w = kv.second.display;
        std::string ov = eng_ptr ? eng_ptr->get_custom_override(w) : local_g2p.get_custom_override(w);
        bool known = eng_ptr ? eng_ptr->is_in_lexicon(w, accent) : local_g2p.is_in_lexicon(w, accent);
        if (!known || !ov.empty()) {
            UnknownWordEntry u;
            u.word            = w;
            u.count           = kv.second.count;
            u.is_proper       = (kv.second.cap_count * 2 >= kv.second.count);
            u.custom_override = ov;
            out.push_back(std::move(u));
        }
    }

    std::sort(out.begin(), out.end(), [](const UnknownWordEntry &a, const UnknownWordEntry &b) {
        int sa = a.count * (a.is_proper ? 3 : 1) + (a.custom_override.empty() ? 0 : 10000);
        int sb = b.count * (b.is_proper ? 3 : 1) + (b.custom_override.empty() ? 0 : 10000);
        if (sa != sb) return sa > sb;
        return a.word < b.word;
    });
    if (out.size() > 80) out.resize(80);
}

void TtsEngine::worker_loop() {
    /* Run synthesis at nice +10 so UI page turns & nice -20 SDL audio stay 100% responsive */
    setpriority(PRIO_PROCESS, 0, 10);

    while (true) {
        SpeechChunk job;
        size_t job_idx = 0;
        int vidx = 0;
        int spct = 100;
        int job_mode = 0; /* 0 = live, 1 = prebuf, 2 = permanent bake */
        std::string book_id;
        bool bypass_cache = false;

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]() {
                if (quit_worker_) return true;
                if (state_playing_.load() &&
                    next_synth_idx_ < chapter_chunks_.size() &&
                    ready_q_.size() < 6) {
                    return true;
                }
                if (!state_playing_.load() && state_baking_.load() && bake_next_idx_ < bake_chunks_.size()) {
                    return true;
                }
                if (!state_playing_.load() && !state_baking_.load() && idle_prebuf_enabled_.load() && !prebuf_q_.empty()) {
                    return true;
                }
                return false;
            });
            if (quit_worker_) break;

            if (state_playing_.load() && next_synth_idx_ < chapter_chunks_.size() && ready_q_.size() < 6) {
                job_idx      = next_synth_idx_++;
                job          = chapter_chunks_[job_idx];
                vidx         = voice_idx_;
                spct         = speed_pct_;
                book_id      = active_book_id_;
                bypass_cache = bypass_cache_once_;
                bypass_cache_once_ = false;
                job_mode     = 0;
            } else if (!state_playing_.load() && state_baking_.load() && bake_next_idx_ < bake_chunks_.size()) {
                job_idx      = bake_next_idx_++;
                job          = bake_chunks_[job_idx];
                vidx         = bake_voice_idx_;
                spct         = bake_speed_pct_;
                book_id      = bake_book_id_;
                if (job_idx < bake_chunk_chapters_.size()) {
                    bake_status_.cur_chapter = bake_chunk_chapters_[job_idx];
                }
                job_mode     = 2;
            } else if (!prebuf_q_.empty()) {
                job          = std::move(prebuf_q_.front());
                prebuf_q_.pop_front();
                vidx         = prebuf_voice_idx_;
                spct         = prebuf_speed_pct_;
                book_id      = active_book_id_;
                job_mode     = 1;
            } else {
                continue;
            }
        }

        if (job_mode == 2) {
            /* Permanent Chapter / Book Baker: skip any already-baked file at 0.00s! */
            std::string bpath = baked_path_for(book_id, job.text, vidx, spct);
            struct stat st{};
            bool already = (!bpath.empty() && stat(bpath.c_str(), &st) == 0 && st.st_size > 20);
            if (!already && backend_) {
                uint32_t st0 = SDL_GetTicks();
                std::vector<int16_t> pcm;
                float speed = (float)spct / 100.0f;
                bool ok = backend_->synthesize(job, vidx, speed, pcm) && !pcm.empty();
                uint32_t st1 = SDL_GetTicks();
                if (ok) {
                    int src_sr = backend_->last_sample_rate();
                    if (sample_rate_ != src_sr && src_sr > 0) {
                        double ratio = (double)src_sr / (double)sample_rate_;
                        size_t out_n = (size_t)((double)pcm.size() / ratio);
                        std::vector<int16_t> res(out_n);
                        for (size_t i = 0; i < out_n; i++) {
                            double src_pos = i * ratio;
                            size_t i0 = (size_t)src_pos;
                            size_t i1 = std::min(i0 + 1, pcm.size() - 1);
                            double frac = src_pos - (double)i0;
                            res[i] = (int16_t)((1.0 - frac) * pcm[i0] + frac * pcm[i1]);
                        }
                        pcm.swap(res);
                    }
                    save_to_cache(bpath, job, pcm, false);
                    std::lock_guard<std::mutex> lk(mtx_);
                    bake_synth_ms_sum_ += (uint64_t)(st1 - st0);
                    bake_synth_count_++;
                    bake_status_.avg_ms_synth = (uint32_t)(bake_synth_ms_sum_ / (uint64_t)bake_synth_count_);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (state_baking_.load()) {
                    bake_status_.done_chunks++;
                    if (already) bake_status_.skipped_cached++;
                    if (bake_status_.done_chunks >= bake_status_.total_chunks) {
                        bake_status_.active   = false;
                        bake_status_.finished = true;
                        bake_status_.elapsed_ms = SDL_GetTicks() - bake_start_ms_;
                        state_baking_.store(false);
                    }
                }
            }
            continue;
        }

        std::string bpath = baked_path_for(book_id, job.text, vidx, spct);
        std::string cpath = cache_path_for(job.text, vidx, spct);
        std::vector<int16_t> pcm;
        bool from_cache = false;
        if (!bypass_cache) {
            if (!bpath.empty()) from_cache = load_from_cache(bpath, job, pcm);
            if (!from_cache)    from_cache = load_from_cache(cpath, job, pcm);
        }
        bool ok = from_cache;

        if (!ok && backend_) {
            uint32_t st0 = SDL_GetTicks();
            float speed = (float)spct / 100.0f;
            ok = backend_->synthesize(job, vidx, speed, pcm) && !pcm.empty();
            uint32_t st1 = SDL_GetTicks();
            if (ok) {
                int src_sr = backend_->last_sample_rate();
                if (sample_rate_ != src_sr && src_sr > 0) {
                    double ratio = (double)src_sr / (double)sample_rate_;
                    size_t out_n = (size_t)((double)pcm.size() / ratio);
                    std::vector<int16_t> res(out_n);
                    for (size_t i = 0; i < out_n; i++) {
                        double src_pos = i * ratio;
                        size_t i0 = (size_t)src_pos;
                        size_t i1 = std::min(i0 + 1, pcm.size() - 1);
                        double frac = src_pos - (double)i0;
                        res[i] = (int16_t)((1.0 - frac) * pcm[i0] + frac * pcm[i1]);
                    }
                    pcm.swap(res);
                }
                if (!bypass_cache) save_to_cache(cpath, job, pcm, true);
                std::fprintf(stderr, "TTS %s chunk %zu: %.2fs audio in %.2fs\n",
                             job_mode == 1 ? "prebuf" : "live", job_idx,
                             (double)pcm.size() / (double)std::max(1, sample_rate_),
                             (double)(st1 - st0) / 1000.0);
            }
        } else if (from_cache) {
            std::fprintf(stderr, "TTS cache HIT chunk %zu (0.00s)\n", job_idx);
        }

        if (ok && job_mode == 0) {
            if (audio_dev_ != 0) SDL_LockAudioDevice(audio_dev_);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (state_playing_.load()) {
                    ReadyAudioChunk r;
                    r.chunk       = std::move(job);
                    r.chunk_index = (uint32_t)job_idx;
                    r.pcm         = std::move(pcm);
                    r.play_pos    = 0;
                    ready_q_.push_back(std::move(r));
                    state_buffering_.store(false);
                }
            }
            if (audio_dev_ != 0) SDL_UnlockAudioDevice(audio_dev_);
        }
    }
}

void TtsEngine::audio_callback(uint8_t *stream, int len) {
    int16_t *out = (int16_t *)stream;
    size_t want_samples = (size_t)(len / (int)sizeof(int16_t));
    std::memset(stream, 0, (size_t)len);

    if (!state_playing_.load() || state_paused_.load()) return;

    std::lock_guard<std::mutex> lk(mtx_);

    /* Check sleep timer fade-out */
    if (sleep_deadline_ms_ > 0 && SDL_GetTicks() >= sleep_deadline_ms_) {
        fade_out_gain_ -= 0.04f;
        if (fade_out_gain_ <= 0.0f) {
            state_playing_.store(false);
            cur_hl_.active = false;
            ready_q_.clear();
            return;
        }
    }

    size_t written = 0;
    while (written < want_samples) {
        if (ready_q_.empty()) {
            if (next_synth_idx_ >= chapter_chunks_.size()) {
                state_playing_.store(false);
                cur_hl_.active = false;
                if (sleep_mode_min_ != -1) {
                    chapter_finished_.store(true);
                }
            } else {
                state_buffering_.store(true);
            }
            break;
        }

        ReadyAudioChunk &front = ready_q_.front();
        size_t avail = front.pcm.size() - front.play_pos;
        size_t take  = std::min(want_samples - written, avail);

        if (fade_out_gain_ < 0.999f) {
            for (size_t i = 0; i < take; i++) {
                out[written + i] = (int16_t)(front.pcm[front.play_pos + i] * fade_out_gain_);
            }
        } else {
            std::memcpy(out + written, front.pcm.data() + front.play_pos, take * sizeof(int16_t));
        }

        front.play_pos += take;
        written += take;

        uint32_t cur_ms = (uint32_t)(((uint64_t)front.play_pos * 1000ULL) / (uint64_t)std::max(1, sample_rate_));
        cur_hl_.active       = true;
        cur_hl_.chapter_idx  = front.chunk.chapter_idx;
        cur_hl_.sent_offset  = front.chunk.text_offset;
        cur_hl_.sent_len     = front.chunk.text_length;
        cur_hl_.chunk_index  = front.chunk_index;
        cur_hl_.total_chunks = (uint32_t)chapter_chunks_.size();

        if (!front.chunk.words.empty()) {
            const WordSpanTiming *best = &front.chunk.words.front();
            for (const auto &wt : front.chunk.words) {
                if (cur_ms >= wt.start_ms) best = &wt;
                else break;
            }
            cur_hl_.word_offset = best->chapter_byte_offset;
            cur_hl_.word_len    = best->byte_len;
        }

        if (front.play_pos >= front.pcm.size()) {
            last_completed_chunk_ = std::move(ready_q_.front());
            last_completed_chunk_.play_pos = 0;
            has_last_completed_ = true;
            ready_q_.pop_front();
            cv_.notify_one();
        }
    }
}

} /* namespace ereader */
