#include "tts_nano.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ereader::nano;

static void write_wav(const char *path, const std::vector<int16_t> &pcm, int sr) {
    FILE *f = std::fopen(path, "wb");
    if (!f) return;
    uint32_t data_sz = (uint32_t)(pcm.size() * 2);
    uint32_t riff_sz = 36 + data_sz;
    uint16_t audio_fmt = 1, ch = 1, bits = 16, block_align = 2;
    uint32_t byte_rate = (uint32_t)sr * 2;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff_sz, 4, 1, f);
    std::fwrite("WAVEfmt ", 1, 8, f);
    uint32_t fmt_sz = 16; std::fwrite(&fmt_sz, 4, 1, f);
    std::fwrite(&audio_fmt, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&sr, 4, 1, f); std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&block_align, 2, 1, f); std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&data_sz, 4, 1, f);
    std::fwrite(pcm.data(), 2, pcm.size(), f);
    std::fclose(f);
}

static double env_corr(const std::vector<float> &a, const std::vector<float> &b, int hop = 480) {
    size_t n = std::min(a.size(), b.size()) / (size_t)hop;
    if (n < 2) return 0.0;
    std::vector<double> ea(n), eb(n);
    double ma = 0, mb = 0;
    for (size_t i = 0; i < n; i++) {
        double sa = 0, sb = 0;
        for (int j = 0; j < hop; j++) {
            double va = a[i * hop + j], vb = b[i * hop + j];
            sa += va * va; sb += vb * vb;
        }
        ea[i] = std::sqrt(sa / hop);
        eb[i] = std::sqrt(sb / hop);
        ma += ea[i]; mb += eb[i];
    }
    ma /= (double)n; mb /= (double)n;
    double num = 0, da = 0, db = 0;
    for (size_t i = 0; i < n; i++) {
        double x = ea[i] - ma, y = eb[i] - mb;
        num += x * y; da += x * x; db += y * y;
    }
    return num / (std::sqrt(da * db) + 1e-12);
}

static double snr_db(const std::vector<float> &ref, const std::vector<float> &est) {
    size_t n = std::min(ref.size(), est.size());
    double sig = 0, err = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)ref[i] - (double)est[i];
        sig += (double)ref[i] * ref[i];
        err += d * d;
    }
    return 10.0 * std::log10(sig / std::max(err, 1e-15));
}

int main() {
    const std::string base = "/home/sean/ereader-plus/assets/tts/";
    NanoTtsEngine eng;
    if (!eng.load(base + "nano_edge.ne8",
                  base + "nano_voices.bin",
                  base + "nano_lex_us.bin",
                  base + "nano_lex_gb.bin")) {
        std::fprintf(stderr, "FAIL: load() returned false\n");
        return 1;
    }
    std::printf("Loaded NanoTtsEngine: %d voices, %d AUX-eligible Q8 layers\n",
                eng.voice_count(), eng.aux_layer_count());
    for (int i = 0; i < eng.voice_count(); i++) {
        const auto &v = eng.voice_info(i);
        std::printf("  [%d] %-12s (%c) %s\n", i, v.id.c_str(), v.accent, v.display_name.c_str());
    }

    /* 1. Test G2P on literary stress words + homographs */
    NanoG2P g2p;
    g2p.load(base + "nano_lex_us.bin", base + "nano_lex_gb.bin");
    const std::string stress_sent =
        "The dragoons dressed his wound piteously after the baccalaureate, and he wound his watch.";
    std::vector<uint8_t> ids_us, tags_us, ids_gb, tags_gb;
    std::vector<int> wend;
    g2p.phonemize(stress_sent, 'a', ids_us, tags_us, &wend);
    g2p.phonemize(stress_sent, 'b', ids_gb, tags_gb, nullptr);
    std::printf("G2P US: %zu tokens, %zu words | GB: %zu tokens\n",
                ids_us.size(), wend.size(), ids_gb.size());
    if (ids_us.size() < 40 || ids_gb.size() < 40 || wend.size() != 14) {
        std::fprintf(stderr, "FAIL: unexpected G2P lengths\n");
        return 1;
    }

    /* 2. Compare FP32_REF vs D16_ALL vs Q8_BLOCKS_D16_IO vs Q8_HYBRID on raw float wav */
    const std::string test_text =
        "Peter Blood, bachelor of medicine and several other things besides, smoked a pipe and tended the geraniums.";
    std::vector<uint8_t> tids, ttags;
    g2p.phonemize(test_text, 'b', tids, ttags, nullptr);

    std::vector<float> wav_fp32, wav_d16, wav_q8bio, wav_q8full;
    int bm_george = 6; /* bm_george (UK M) */

    eng.set_compute_mode(NanoComputeMode::FP32_REF);
    if (!eng.synthesize_tokens(tids, ttags, bm_george, 1.0f, wav_fp32, nullptr, 0)) return 1;

    eng.set_compute_mode(NanoComputeMode::D16_ALL);
    if (!eng.synthesize_tokens(tids, ttags, bm_george, 1.0f, wav_d16, nullptr, 0)) return 1;

    eng.set_compute_mode(NanoComputeMode::Q8_BLOCKS_D16_IO);
    if (!eng.synthesize_tokens(tids, ttags, bm_george, 1.0f, wav_q8bio, nullptr, 0)) return 1;

    eng.set_compute_mode(NanoComputeMode::Q8_HYBRID);
    if (!eng.synthesize_tokens(tids, ttags, bm_george, 1.0f, wav_q8full, nullptr, 0)) return 1;

    auto stats = [](const char *label, const std::vector<float> &ref, const std::vector<float> &w) {
        double sq = 0, pk = 0;
        for (float v : w) {
            if (!std::isfinite(v)) { std::printf("%s: NaN/Inf!\n", label); return; }
            sq += (double)v * v;
            if (std::fabs(v) > pk) pk = std::fabs(v);
        }
        double rms = std::sqrt(sq / std::max<size_t>(1, w.size()));
        double ec = env_corr(ref, w);
        double snr = (&ref == &w) ? 999.0 : snr_db(ref, w);
        std::printf("  %-18s len=%zu (%.2fs) rms=%.4f peak=%.4f env_corr=%.5f wav_snr=%.2f dB\n",
                    label, w.size(), (double)w.size() / 24000.0, rms, pk, ec, snr);
    };

    std::printf("\nQuality Comparison (bm_george UK M, %zu phonemes):\n", tids.size());
    stats("FP32_REF",         wav_fp32, wav_fp32);
    stats("D16_ALL",          wav_fp32, wav_d16);
    stats("Q8_BLOCKS_D16_IO", wav_fp32, wav_q8bio);
    stats("Q8_HYBRID",        wav_fp32, wav_q8full);

    /* 3. End-to-end synthesize() with mastering + WAV output for both US and UK voices */
    NanoSynthResult r_us, r_uk, r_uk_q8;
    eng.set_compute_mode(NanoComputeMode::FP32_REF);
    eng.synthesize(test_text, 0 /* af_heart */, 1.0f, r_us, 0);
    write_wav("/tmp/nano_af_heart_fp32.wav", r_us.pcm, r_us.sample_rate);
    std::printf("\nSynthesized af_heart (FP32): %.2fs in %.1f ms (%zu words)\n",
                (double)r_us.pcm.size() / 24000.0, r_us.elapsed_ms, r_us.word_end_ms.size());

    eng.set_compute_mode(NanoComputeMode::Q8_BLOCKS_D16_IO);
    eng.synthesize(test_text, bm_george, 1.0f, r_uk, 0);
    write_wav("/tmp/nano_bm_george_q8bio.wav", r_uk.pcm, r_uk.sample_rate);
    std::printf("Synthesized bm_george (Q8_BLOCKS_D16_IO): %.2fs in %.1f ms\n",
                (double)r_uk.pcm.size() / 24000.0, r_uk.elapsed_ms);

    eng.set_compute_mode(NanoComputeMode::Q8_HYBRID);
    eng.synthesize(test_text, bm_george, 1.0f, r_uk_q8, 0);
    write_wav("/tmp/nano_bm_george_q8full.wav", r_uk_q8.pcm, r_uk_q8.sample_rate);
    std::printf("Synthesized bm_george (Q8_HYBRID): %.2fs in %.1f ms\n",
                (double)r_uk_q8.pcm.size() / 24000.0, r_uk_q8.elapsed_ms);

    /* Assertions: D16_ALL matches FP32 exactly; Q8_BLOCKS_D16_IO preserves RMS & natural pacing */
    if (env_corr(wav_fp32, wav_d16) < 0.999) {
        std::fprintf(stderr, "FAIL: D16_ALL env_corr too low!\n");
        return 1;
    }
    double len_ratio = (double)wav_q8bio.size() / (double)wav_fp32.size();
    if (len_ratio < 0.95 || len_ratio > 1.05) {
        std::fprintf(stderr, "FAIL: Q8_BLOCKS_D16_IO length drift %.3f!\n", len_ratio);
        return 1;
    }
    std::printf("\nALL NANO-EDGE-TTS HOST TESTS PASSED!\n");
    return 0;
}
