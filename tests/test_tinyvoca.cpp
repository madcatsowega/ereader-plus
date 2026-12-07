#include "../src/tts_voca.h"
#include "../src/tiny_aux_host.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static void write_wav(const char *path, const std::vector<int16_t> &pcm, int sr) {
    FILE *f = std::fopen(path, "wb");
    if (!f) return;
    uint32_t data_bytes = (uint32_t)(pcm.size() * 2);
    uint32_t riff_size = 36 + data_bytes;
    uint16_t fmt_pcm = 1, ch = 1, bits = 16, align = 2;
    uint32_t fmt_sz = 16, rate = (uint32_t)sr, byte_rate = rate * 2;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff_size, 4, 1, f);
    std::fwrite("WAVEfmt ", 1, 8, f); std::fwrite(&fmt_sz, 4, 1, f);
    std::fwrite(&fmt_pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&rate, 4, 1, f); std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&align, 2, 1, f); std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&data_bytes, 4, 1, f);
    std::fwrite(pcm.data(), 2, pcm.size(), f);
    std::fclose(f);
}

int main(int argc, char **argv) {
    int aux_pct = 0;
    bool verify_aux = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--aux") == 0 && i + 1 < argc) {
            aux_pct = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--verify-aux") == 0 && i + 1 < argc) {
            aux_pct = std::atoi(argv[++i]);
            verify_aux = true;
        }
    }

    const char *model_path = (argc > 1 && argv[1][0] != '-') ? argv[1] : "/home/sean/ereader-plus/assets/tts/tinyvoca_en.tv8";
    const char *lex_path   = (argc > 2 && argv[2][0] != '-') ? argv[2] : "/home/sean/ereader-plus/assets/tts/voca_lex.bin";
    int spk                = (argc > 3 && argv[3][0] != '-') ? std::atoi(argv[3]) : 0;
    const char *out_wav    = (argc > 4 && argv[4][0] != '-') ? argv[4] : "-";
    const char *text       = (argc > 5 && argv[5][0] != '-') ? argv[5] : "Peter Blood, bachelor of medicine.";

    ereader::voca::TinyVocaEngine voca;
    if (!voca.load(model_path, lex_path)) {
        std::fprintf(stderr, "FAIL: voca.load failed\n");
        return 1;
    }

    std::vector<int16_t> pcm_ref;
    if (verify_aux) {
        int sr0 = 0;
        std::vector<ereader::voca::VocaWordTiming> t0;
        ereader::voca::VocaPerf p0;
        if (!voca.synthesize(text, spk, 1.0f, pcm_ref, sr0, t0, &p0)) {
            std::fprintf(stderr, "FAIL: Core0 ref synthesize failed\n");
            return 2;
        }
        std::printf("REF Core0: TOTAL=%.1fms (pros=%.1f acou=%.1f dsp=%.1f) RTF=%.3fx\n",
                    p0.total_ms, p0.prosody_ms, p0.acoustic_ms, p0.dsp_ms,
                    (p0.total_ms / 1000.0) / p0.audio_sec);
    }

    ereader::tiny::TinyAuxCoprocessor aux;
    if (aux_pct > 0) {
        if (aux.init_voca(voca, aux_pct)) {
            voca.set_aux_hooks(aux.voca_hooks());
        } else {
            std::fprintf(stderr, "WARN: AUX init_voca failed, falling back to Core 0\n");
        }
    }

    std::vector<int16_t> pcm;
    int sr = 0;
    std::vector<ereader::voca::VocaWordTiming> timings;
    ereader::voca::VocaPerf perf;

    if (!voca.synthesize(text, spk, 1.0f, pcm, sr, timings, &perf)) {
        std::fprintf(stderr, "FAIL: synthesize failed\n");
        return 2;
    }

    if (verify_aux) {
        int max_diff = 0;
        int diffs = 0;
        if (pcm.size() != pcm_ref.size()) {
            std::fprintf(stderr, "FAIL: size mismatch (%zu vs %zu)\n", pcm.size(), pcm_ref.size());
            return 4;
        }
        for (size_t i = 0; i < pcm.size(); i++) {
            int d = std::abs((int)pcm[i] - (int)pcm_ref[i]);
            if (d > max_diff) max_diff = d;
            if (d > 0) diffs++;
        }
        std::printf("BIT-EXACT CHECK (aux=%d%%): max_diff=%d diffs=%d/%zu\n",
                    aux_pct, max_diff, diffs, pcm.size());
        if (max_diff > 0) {
            std::fprintf(stderr, "FAIL: AUX output diverged from Core 0 (max_diff=%d)!\n", max_diff);
            return 5;
        }
    }

    int peak = 0;
    double sum_sq = 0.0;
    int zc = 0;
    for (size_t i = 0; i < pcm.size(); i++) {
        int a = std::abs((int)pcm[i]);
        if (a > peak) peak = a;
        sum_sq += (double)pcm[i] * (double)pcm[i];
        if (i > 0 && ((pcm[i] >= 0) != (pcm[i - 1] >= 0))) zc++;
    }
    double rms = std::sqrt(sum_sq / (double)std::max<size_t>(1, pcm.size()));
    double zcr_hz = (double)zc / (2.0 * perf.audio_sec);

    std::printf("OK TinyVoca (spk=%s): %.2fs @ %d Hz (%zu samples), tokens=%d frames=%d\n",
                spk == 1 ? "M2" : "F2", perf.audio_sec, sr, pcm.size(), perf.n_tokens, perf.n_frames);
    std::printf("  Timing: g2p=%.1fms enc+dur=%.1fms pros=%.1fms acou=%.1fms dsp=%.1fms TOTAL=%.1fms (RTF=%.3fx)\n",
                perf.g2p_ms, perf.enc_dur_ms, perf.prosody_ms, perf.acoustic_ms, perf.dsp_ms,
                perf.total_ms, (perf.total_ms / 1000.0) / perf.audio_sec);
    std::printf("  Audio : peak=%d rms=%.1f zcr=%.0f Hz words=%zu\n",
                peak, rms, zcr_hz, timings.size());
    for (const auto &wt : timings) {
        std::printf("    word[%2d]: %.3fs .. %.3fs\n",
                    wt.word_index, (double)wt.start_sample / sr, (double)wt.end_sample / sr);
    }

    if (out_wav && out_wav[0] && std::strcmp(out_wav, "-") != 0) {
        write_wav(out_wav, pcm, sr);
        std::printf("  Saved : %s\n", out_wav);
    }
    if (peak < 1500 || rms < 300 || timings.size() < 4) {
        std::fprintf(stderr, "FAIL: audio abnormal (peak=%d rms=%.1f)\n", peak, rms);
        return 3;
    }
    return 0;
}
