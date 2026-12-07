#include "../src/tts_tiny.h"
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
    bool use_aux = false;
    std::vector<const char *> pos;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--aux") == 0) use_aux = true;
        else pos.push_back(argv[i]);
    }
    const char *model_path = (pos.size() > 0) ? pos[0] : "/home/sean/ereader-plus/assets/tts/tinytts_en.t16";
    const char *g2p_path   = (pos.size() > 1) ? pos[1] : "/home/sean/ereader-plus/assets/tts/tiny_cmu.g2p";
    const char *out_wav    = (pos.size() > 2) ? pos[2] : "/home/sean/ereader-plus/build/test/tinytts_sample.wav";
    const char *text       = (pos.size() > 3) ? pos[3]
        : "Peter Blood, bachelor of medicine and several other things besides, smoked a pipe.";

    ereader::tiny::TinyTtsEngine tts;
    if (!tts.load(model_path, g2p_path)) {
        std::fprintf(stderr, "FAIL: load failed\n");
        return 1;
    }

    ereader::tiny::TinyAuxCoprocessor aux;
    if (use_aux) {
        if (aux.init(tts)) {
            tts.set_aux_hooks(aux.hooks());
            std::printf("AUX: ENABLED (330 MHz dual-core DMAGP1)\n");
        } else {
            std::printf("AUX: unavailable, using Core 0 only\n");
        }
    }

    std::vector<int16_t> pcm;
    int sr = 0;
    std::vector<ereader::tiny::TinyWordTiming> timings;
    ereader::tiny::SynthTimings perf;

    if (!tts.synthesize(text, 1.0f, pcm, sr, timings, false, &perf)) {
        std::fprintf(stderr, "FAIL: synthesize failed\n");
        return 2;
    }

    int peak = 0;
    double sum_sq = 0.0;
    int zero_cross = 0;
    for (size_t i = 0; i < pcm.size(); i++) {
        int a = std::abs((int)pcm[i]);
        if (a > peak) peak = a;
        sum_sq += (double)pcm[i] * (double)pcm[i];
        if (i > 0 && ((pcm[i] >= 0) != (pcm[i - 1] >= 0))) zero_cross++;
    }
    double rms = std::sqrt(sum_sq / (double)std::max<size_t>(1, pcm.size()));
    double zcr_hz = (double)zero_cross / (2.0 * perf.audio_sec);

    std::printf("OK TinyTTS (%s): %.2fs @ %d Hz (%zu samples), tokens=%d frames=%d\n",
                aux.is_ready() ? "DUAL-CORE Core0+AUX" : "Core0-only",
                perf.audio_sec, sr, pcm.size(), perf.n_tokens, perf.n_frames);
    std::printf("  Timing: g2p=%.1fms enc+dp=%.1fms flow=%.1fms dec=%.1fms TOTAL=%.1fms (RTF=%.3fx)\n",
                perf.g2p_ms, perf.enc_dp_ms, perf.flow_ms, perf.dec_ms,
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

    if (peak < 2000 || rms < 500 || timings.size() < 5) {
        std::fprintf(stderr, "FAIL: audio metrics look abnormal (peak=%d rms=%.1f)\n", peak, rms);
        return 3;
    }
    return 0;
}
