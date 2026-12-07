#include "kitten_mxu.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace ereader::kitten;

static uint32_t rng = 0xCAFEBABEU;
static int8_t next_i8() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return (int8_t)((rng & 0xFFU) - 128);
}

int main() {
    mxu_enable_once();
    int errs = 0;

    /* 1. Bit-exactness verification across 200 randomized vectors */
    const int lengths[] = { 16, 20, 32, 64, 96, 128, 192, 320, 384, 512, 1024 };
    for (int len : lengths) {
        alignas(4) std::vector<int8_t> w(len), a(len);
        for (int trial = 0; trial < 20; trial++) {
            int32_t ref = 0, sw = 0, sa = 0;
            for (int i = 0; i < len; i++) {
                w[i] = next_i8();
                a[i] = next_i8();
                ref += (int32_t)w[i] * (int32_t)a[i];
                sw  += ((int32_t)w[i] + 128);
                sa  += ((int32_t)a[i] + 128);
            }
            int32_t got = dot_q8_q8(w.data(), a.data(), len, sw, sa);
            if (got != ref) {
                if (errs < 5) {
                    std::printf("MISMATCH len=%d trial=%d: got=%d ref=%d\n", len, trial, got, ref);
                }
                errs++;
            }
        }
    }

    /* 2. Micro-benchmark throughput (len=320, 20000 iters = 6.4M MACs) */
    alignas(4) std::vector<int8_t> bw(320), ba(320);
    int32_t bsw = 0, bsa = 0;
    for (int i = 0; i < 320; i++) {
        bw[i] = next_i8(); ba[i] = next_i8();
        bsw += (int32_t)bw[i] + 128; bsa += (int32_t)ba[i] + 128;
    }
    volatile int32_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20000; it++) {
        sink += dot_q8_q8(bw.data(), ba.data(), 320, bsw, bsa);
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double mmacs = (20000.0 * 320.0) / (ms * 1000.0);

    std::printf("MXU_Q8_SELFTEST: errs=%d, 6.4M MACs in %.2f ms (%.1f MMAC/s), sink=%d\n",
                errs, ms, mmacs, (int)sink);
    return errs == 0 ? 0 : 1;
}
