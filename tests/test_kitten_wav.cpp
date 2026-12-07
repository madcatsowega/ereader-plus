#include "prosody.h"
#include "tts_kitten.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace ereader;
using namespace ereader::kitten;

static bool write_wav(const std::string &path, const std::vector<int16_t> &pcm, int sr) {
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    uint32_t data_sz = (uint32_t)(pcm.size() * 2);
    uint32_t riff_sz = 36 + data_sz;
    uint16_t audio_fmt = 1, ch = 1, bits = 16, block_align = 2;
    uint32_t byte_rate = (uint32_t)sr * 2, fmt_sz = 16, sample_rate = (uint32_t)sr;

    f.write("RIFF", 4); f.write((char *)&riff_sz, 4); f.write("WAVE", 4);
    f.write("fmt ", 4); f.write((char *)&fmt_sz, 4); f.write((char *)&audio_fmt, 2);
    f.write((char *)&ch, 2); f.write((char *)&sample_rate, 4); f.write((char *)&byte_rate, 4);
    f.write((char *)&block_align, 2); f.write((char *)&bits, 2);
    f.write("data", 4); f.write((char *)&data_sz, 4);
    f.write((char *)pcm.data(), (std::streamsize)data_sz);
    return f.good();
}

int main() {
    KittenTtsBackend tts;
    auto t0 = std::chrono::steady_clock::now();
    if (!tts.load("assets/tts/kitten_pico_en.k2p", "assets/tts/cmu_en.g2p")) {
        std::fprintf(stderr, "FAILED to load Kitten-TTS-2 Pico model\n");
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("Model loaded in %.1f ms\n", load_ms);

    /* Parse a real multi-sentence excerpt through our ProsodyParser */
    Chapter ch;
    ch.title = "Chapter I";
    ch.paragraphs.push_back({ParaKind::NORMAL,
        "Although the night was cold, Dr. Elena Vance kept reading beside the warm amber lantern.",
        {}, "", 0});
    ch.paragraphs.push_back({ParaKind::NORMAL,
        "\"Have you heard how natural this voice sounds?\" she asked softly.",
        {}, "", 92});

    ProsodyParser parser;
    auto chunks = parser.parse_chapter(ch, 0);
    std::printf("ProsodyParser produced %zu speech chunks.\n", chunks.size());

    std::vector<int16_t> full_pcm;
    double total_synth_sec = 0.0;

    for (size_t ci = 0; ci < chunks.size(); ci++) {
        auto &sc = chunks[ci];
        std::vector<int16_t> chunk_pcm;
        auto s0 = std::chrono::steady_clock::now();
        bool ok = tts.synthesize(sc, 0 /* Eleanor */, 1.0f, chunk_pcm);
        auto s1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(s1 - s0).count();
        total_synth_sec += dt;

        if (!ok || chunk_pcm.empty()) {
            std::fprintf(stderr, "FAILED to synthesize chunk %zu!\n", ci);
            return 2;
        }

        double audio_sec = (double)chunk_pcm.size() / 24000.0;
        double sum_sq = 0.0;
        int16_t peak = 0;
        for (int16_t v : chunk_pcm) {
            sum_sq += (double)v * (double)v;
            int16_t av = (v < 0 && v > -32768) ? -v : v;
            if (av > peak) peak = av;
        }
        double rms = std::sqrt(sum_sq / (double)chunk_pcm.size());

        std::printf("\nChunk %zu (\"%s\"):\n", ci, sc.text.c_str());
        std::printf("  audio=%.2fs, synth=%.2fs (host %.2fx RT), peak=%d, rms=%.1f\n",
                    audio_sec, dt, audio_sec / std::max(1e-6, dt), (int)peak, rms);
        std::printf("  Exact Neural Word Timings:");
        for (size_t wi = 0; wi < sc.words.size(); wi++) {
            std::printf(" [%s:%u-%ums]", sc.words[wi].word.c_str(),
                        sc.words[wi].start_ms, sc.words[wi].end_ms);
        }
        std::printf("\n");

        /* Sanity check: real speech audio must have non-trivial energy & no NaN/full-scale rails */
        if (rms < 200.0 || peak < 1500) {
            std::fprintf(stderr, "WARNING: suspiciously quiet audio (rms=%.1f, peak=%d)\n", rms, (int)peak);
            return 3;
        }

        full_pcm.insert(full_pcm.end(), chunk_pcm.begin(), chunk_pcm.end());
    }

    const std::string out_wav = "build/test/eleanor_sample.wav";
    if (!write_wav(out_wav, full_pcm, 24000)) {
        std::fprintf(stderr, "FAILED to write %s\n", out_wav.c_str());
        return 4;
    }

    double total_audio = (double)full_pcm.size() / 24000.0;
    std::printf("\n[PASS] Synthesized %.2fs of 24 kHz neural audio in %.2fs (host %.2fx RT) -> %s\n",
                total_audio, total_synth_sec, total_audio / std::max(1e-6, total_synth_sec), out_wav.c_str());
    return 0;
}
