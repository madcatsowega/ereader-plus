#include "tts_nano.h"
#include "tiny_aux_host.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace ereader::nano;
using namespace ereader::tiny;

static double now_clock_mhz() {
    FILE *f = std::fopen("/proc/jz/clock", "r");
    if (!f) return 0.0;
    char buf[256];
    double mhz = 0.0;
    while (std::fgets(buf, sizeof(buf), f)) {
        if (std::strstr(buf, "CCLK")) {
            char *p = std::strchr(buf, ':');
            if (p) mhz = std::atof(p + 1);
            break;
        }
    }
    std::fclose(f);
    return mhz;
}

int main(int argc, char **argv) {
    const std::string dir = (argc > 1) ? argv[1] : "/tmp/nano_assets";
    const int aux_pct = (argc > 2) ? std::atoi(argv[2]) : 45;

    std::printf("=== NanoEdgeTTS (Kokoro v2.4) JZ4760B Silicon Verification ===\n");
    std::printf("CCLK: %.1f MHz | aux_pct=%d%%\n", now_clock_mhz(), aux_pct);

    NanoTtsEngine eng;
    if (!eng.load(dir + "/nano_edge.ne8",
                  dir + "/nano_voices.bin",
                  dir + "/nano_lex_us.bin",
                  dir + "/nano_lex_gb.bin")) {
        std::fprintf(stderr, "FAIL: could not load NanoEdgeTTS assets from %s\n", dir.c_str());
        return 1;
    }

    const std::string sent =
        "Peter Blood smoked a pipe and tended the geraniums in the bright morning sun.";

    /* 1. Core 0 only baseline (Q8_HYBRID) */
    NanoSynthResult r_c0_full, r_aux_full, r_c0_bio, r_aux_bio;
    eng.set_aux_hooks({});
    eng.set_compute_mode(NanoComputeMode::Q8_HYBRID);
    if (!eng.synthesize(sent, 6 /* bm_george */, 1.0f, r_c0_full, 0)) {
        std::fprintf(stderr, "FAIL: Core 0 Q8_HYBRID synth failed\n");
        return 1;
    }
    double dur_s = (double)r_c0_full.pcm.size() / 24000.0;
    std::printf("Core0 Q8_HYBRID       : %.2fs audio in %.1f ms (RTF=%.3fx)\n",
                dur_s, r_c0_full.elapsed_ms, (r_c0_full.elapsed_ms / 1000.0) / dur_s);

    eng.set_compute_mode(NanoComputeMode::Q8_BLOCKS_D16_IO);
    if (!eng.synthesize(sent, 6, 1.0f, r_c0_bio, 0)) {
        std::fprintf(stderr, "FAIL: Core 0 Q8_BLOCKS_D16_IO synth failed\n");
        return 1;
    }
    std::printf("Core0 Q8_BLOCKS_D16_IO: %.2fs audio in %.1f ms (RTF=%.3fx)\n",
                dur_s, r_c0_bio.elapsed_ms, (r_c0_bio.elapsed_ms / 1000.0) / dur_s);

    /* 2. Init 333 MHz AUX OP_GEMM_Q8 */
    TinyAuxCoprocessor aux;
    if (!aux.init_nano(eng, aux_pct)) {
        std::fprintf(stderr, "FAIL: TinyAuxCoprocessor::init_nano() failed!\n");
        return 2;
    }
    eng.set_aux_hooks(aux.nano_hooks());

    /* 3. Dual-Core Q8_HYBRID + bit-exact check vs Core 0! */
    eng.set_compute_mode(NanoComputeMode::Q8_HYBRID);
    if (!eng.synthesize(sent, 6, 1.0f, r_aux_full, 0)) {
        std::fprintf(stderr, "FAIL: AUX Q8_HYBRID synth failed\n");
        return 1;
    }
    int diffs_full = 0, max_diff_full = 0;
    for (size_t i = 0; i < r_c0_full.pcm.size() && i < r_aux_full.pcm.size(); i++) {
        int d = std::abs((int)r_c0_full.pcm[i] - (int)r_aux_full.pcm[i]);
        if (d > 0) { diffs_full++; if (d > max_diff_full) max_diff_full = d; }
    }
    std::printf("AUX   Q8_HYBRID       : %.2fs audio in %.1f ms (RTF=%.3fx) | diffs=%d/%zu (max=%d)\n",
                dur_s, r_aux_full.elapsed_ms, (r_aux_full.elapsed_ms / 1000.0) / dur_s,
                diffs_full, r_c0_full.pcm.size(), max_diff_full);

    /* 4. Dual-Core Q8_BLOCKS_D16_IO + bit-exact check vs Core 0! */
    eng.set_compute_mode(NanoComputeMode::Q8_BLOCKS_D16_IO);
    if (!eng.synthesize(sent, 6, 1.0f, r_aux_bio, 0)) {
        std::fprintf(stderr, "FAIL: AUX Q8_BLOCKS_D16_IO synth failed\n");
        return 1;
    }
    int diffs_bio = 0, max_diff_bio = 0;
    for (size_t i = 0; i < r_c0_bio.pcm.size() && i < r_aux_bio.pcm.size(); i++) {
        int d = std::abs((int)r_c0_bio.pcm[i] - (int)r_aux_bio.pcm[i]);
        if (d > 0) { diffs_bio++; if (d > max_diff_bio) max_diff_bio = d; }
    }
    std::printf("AUX   Q8_BLOCKS_D16_IO: %.2fs audio in %.1f ms (RTF=%.3fx) | diffs=%d/%zu (max=%d)\n",
                dur_s, r_aux_bio.elapsed_ms, (r_aux_bio.elapsed_ms / 1000.0) / dur_s,
                diffs_bio, r_c0_bio.pcm.size(), max_diff_bio);

    /* 5. Test af_heart (US F) with AUX too */
    NanoSynthResult r_us;
    eng.set_compute_mode(NanoComputeMode::Q8_HYBRID);
    eng.synthesize("The dragoons dressed his wound piteously after the baccalaureate.", 0, 1.0f, r_us, 0);
    double dur_us = (double)r_us.pcm.size() / 24000.0;
    std::printf("AUX   af_heart (US F) : %.2fs audio in %.1f ms (RTF=%.3fx)\n",
                dur_us, r_us.elapsed_ms, (r_us.elapsed_ms / 1000.0) / dur_us);

    aux.shutdown();
    return (diffs_full == 0 && diffs_bio == 0) ? 0 : 3;
}
