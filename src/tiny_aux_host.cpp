#include "tiny_aux_host.h"

#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef RETROFW
#include <libjzaux.h>
#include "../aux_fw/tiny_aux_proto.h"
#include "../aux_fw/tiny_aux_fw.h"
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

#ifndef SCHED_IDLE
#define SCHED_IDLE 5
#endif
#endif

namespace ereader {
namespace tiny {

#ifdef RETROFW

namespace {

constexpr uint32_t DMA_SLOT_1MB    = 1024U * 1024U;      /* order:8 (4x safer than order:10 4 MB!) */
constexpr uint32_t DMA_SLOT_512KB  = 512U * 1024U;       /* order:7 fallback */
constexpr uint32_t DMA_SLOT_256KB  = 256U * 1024U;       /* order:6 (TinyTTS weights = 127 KB) */
constexpr int      VOCA_MAX_GEMMS  = 64;

struct GlobalAuxPool {
    jz_aux_ctx_t *aux = nullptr;
    jz_aux_dma_buf_t dma[JZ_AUX_MAX_DMA_BUFS]{};
    int n_dma = 0;
    bool borrowed = false;
};
static GlobalAuxPool g_aux_pool{};

void aux_log(const char *fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "%s\n", buf);
    if (FILE *fp = std::fopen("/media/RETROFW/.ereader-plus/boot.log", "a")) {
        std::fprintf(fp, "%s\n", buf);
        std::fclose(fp);
    }
}

void compute_base_mul_bias(const float *w_scales, const float *bias_f32,
                           int C_out, float S_res,
                           int32_t *out_mul, int32_t *out_bias, int32_t &out_lshift) {
    float max_m = 0.0f;
    for (int co = 0; co < C_out; co++) {
        if (w_scales[co] > max_m) max_m = w_scales[co];
    }
    int32_t lsh = 0;
    while (lsh < 12 && ((double)max_m * (double)(1ULL << (32 - lsh))) >= 2100000000.0) {
        lsh++;
    }
    out_lshift = lsh;
    const double scale_f = (double)(1ULL << (32 - lsh));
    const double inv_out = 1.0 / (double)S_res;
    for (int co = 0; co < C_out; co++) {
        double mv = (double)w_scales[co] * scale_f;
        if (mv > 2147483647.0) mv = 2147483647.0;
        out_mul[co] = (int32_t)(mv + 0.5);
        double bv = (double)bias_f32[co] * inv_out;
        int32_t bi = (int32_t)(bv >= 0.0 ? (bv + 0.5) : (bv - 0.5));
        if (bi > 32767) bi = 32767;
        else if (bi < -32767) bi = -32767;
        out_bias[co] = bi;
    }
}

} // namespace

struct TinyAuxCoprocessor::Impl {
    static constexpr int MAX_SLOTS = (int)JZ_AUX_MAX_DMA_BUFS;

    jz_aux_ctx_t *aux = nullptr;
    jz_aux_dma_buf_t dma[MAX_SLOTS]{};
    int n_dma = 0;
    int reserved_n = 0;
    int used_dma = 0;
    bool borrowed_pool = false;
    volatile struct tiny_aux_sram *sram = nullptr;

    /* TinyTTS multi-slot DMA indices (all <= 1 MB order:8!) */
    int      tiny_w_slot    = -1;
    int      tiny_outa_slot = -1;
    int      tiny_outb_slot = -1;
    int      tiny_mid_slot  = -1;
    uint32_t tiny_buf_max   = 0;

    /* TinyVoca / MicroVoca multi-slot DMA indices (all <= 1 MB order:8!) */
    int      voca_x_slot    = -1;
    uint32_t voca_x_off     = 0;
    uint32_t voca_x_max     = 0;
    int      voca_y_slot    = -1;
    uint32_t voca_y_off     = 0;
    uint32_t voca_y_max     = 0;

    uint32_t w_pa_k7[5][6]{};      /* pre-uploaded k=7 weights for stage 0..4, layer 0..5 */
    uint32_t w_bytes_k7[5][6]{};
    uint32_t w_pa_k3[5][6]{};      /* pre-uploaded k=3 weights for stage 1..4, layer 0..5 */
    uint32_t w_bytes_k3[5][6]{};

    /* Pre-uploaded TinyVoca / Nano Q8MAC tail weight slices (indexed by gemm_id) */
    uint32_t voca_w_pa[VOCA_MAX_GEMMS]{};
    int      voca_co_start[VOCA_MAX_GEMMS]{};
    int      voca_n_co[VOCA_MAX_GEMMS]{};
    int      voca_c_in[VOCA_MAX_GEMMS]{};

    /* Pre-uploaded Nano 16-bit D16MAC tail weight slices (TextSide + Heads, Slot 3) */
    static constexpr int NANO_MAX_D16 = 16;
    uint32_t d16_w_pa[NANO_MAX_D16]{};
    int      d16_co_start[NANO_MAX_D16]{};
    int      d16_n_co[NANO_MAX_D16]{};
    int      d16_c_in[NANO_MAX_D16]{};

    uint32_t pending_seq = 0;
    bool job_in_flight = false;
    bool voca_job_in_flight = false;
    int16_t *pending_dst_a = nullptr;
    int16_t *pending_dst_b = nullptr;
    uint32_t pending_bytes = 0;

    int32_t *voca_dst_acc = nullptr;
    int      voca_T = 0;
    int      voca_C_out = 0;
    int      voca_cur_co_start = 0;
    int      voca_cur_n_co = 0;

    bool open_or_borrow_aux() {
        if (g_aux_pool.aux && !g_aux_pool.borrowed) {
            aux = g_aux_pool.aux;
            n_dma = g_aux_pool.n_dma;
            reserved_n = g_aux_pool.n_dma;
            used_dma = 0;
            for (int i = 0; i < n_dma; i++) dma[i] = g_aux_pool.dma[i];
            borrowed_pool = true;
            g_aux_pool.borrowed = true;
            return true;
        }
        aux = jz_aux_open();
        if (!aux || !aux->sram) {
            if (aux) { jz_aux_close(aux); aux = nullptr; }
            return false;
        }
        return true;
    }

    int alloc_dma_slot(uint32_t pref_bytes, uint32_t min_bytes) {
        if (!aux) return -1;
        if (used_dma < reserved_n && dma[used_dma].size >= min_bytes) {
            return used_dma++;
        }
        if (n_dma >= MAX_SLOTS) return -1;
        uint32_t sz = pref_bytes;
        while (sz >= min_bytes) {
            jz_aux_dma_buf_t buf{};
            if (jz_aux_dma_alloc(aux, sz, JZ_AUX_DMA_CACHED, &buf) == 0) {
                int idx = n_dma++;
                dma[idx] = buf;
                if (used_dma < n_dma) used_dma = n_dma;
                return idx;
            }
            sz >>= 1;
        }
        return -1;
    }

    void free_all_dma() {
        if (!aux) return;
        for (int i = reserved_n; i < n_dma; i++) {
            jz_aux_dma_free(aux, &dma[i]);
        }
        n_dma = reserved_n;
        used_dma = 0;
    }

    void close_or_return_aux() {
        if (!aux) return;
        free_all_dma();
        if (borrowed_pool) {
            g_aux_pool.borrowed = false;
            borrowed_pool = false;
        } else {
            jz_aux_close(aux);
        }
        aux = nullptr;
    }

    /* Mandatory SCHED_IDLE anti-idle guard thread (prevents JZ4760B cpu_idle() erratum!) */
    pthread_t guard_thr{};
    pthread_mutex_t guard_mtx = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t guard_cv   = PTHREAD_COND_INITIALIZER;
    volatile int guard_busy   = 0;
    volatile int guard_stop   = 0;
    bool guard_started        = false;

    static void *guard_fn(void *arg) {
        Impl *self = (Impl *)arg;
        struct sched_param sp{};
        if (sched_setscheduler(0, SCHED_IDLE, &sp) < 0) {
            setpriority(PRIO_PROCESS, 0, 19);
        }
        for (;;) {
            pthread_mutex_lock(&self->guard_mtx);
            while (!self->guard_busy && !self->guard_stop) {
                pthread_cond_wait(&self->guard_cv, &self->guard_mtx);
            }
            int stop = self->guard_stop;
            pthread_mutex_unlock(&self->guard_mtx);
            if (stop) break;
            while (self->guard_busy && !self->guard_stop) {
                __asm__ __volatile__("" ::: "memory");
            }
        }
        return nullptr;
    }

    void guard_arm() {
        pthread_mutex_lock(&guard_mtx);
        guard_busy = 1;
        pthread_cond_signal(&guard_cv);
        pthread_mutex_unlock(&guard_mtx);
    }

    void guard_disarm() {
        pthread_mutex_lock(&guard_mtx);
        guard_busy = 0;
        pthread_mutex_unlock(&guard_mtx);
    }
};

TinyAuxCoprocessor::TinyAuxCoprocessor() = default;
TinyAuxCoprocessor::~TinyAuxCoprocessor() { shutdown(); }

void TinyAuxCoprocessor::pre_reserve_global_dma(int max_slots) {
    if (g_aux_pool.aux) return;
    if (max_slots < 1) max_slots = 1;
    if (max_slots > (int)JZ_AUX_MAX_DMA_BUFS) max_slots = (int)JZ_AUX_MAX_DMA_BUFS;
    jz_aux_ctx_t *a = jz_aux_open();
    if (!a || !a->sram) {
        if (a) jz_aux_close(a);
        return;
    }
    g_aux_pool.aux = a;
    g_aux_pool.n_dma = 0;
    g_aux_pool.borrowed = false;
    uint32_t total_kb = 0;
    for (int i = 0; i < max_slots; i++) {
        uint32_t sz = (i < 3) ? DMA_SLOT_1MB : DMA_SLOT_512KB;
        bool ok = false;
        while (sz >= DMA_SLOT_512KB) {
            jz_aux_dma_buf_t buf{};
            if (jz_aux_dma_alloc(a, sz, JZ_AUX_DMA_CACHED, &buf) == 0) {
                g_aux_pool.dma[g_aux_pool.n_dma++] = buf;
                total_kb += buf.size / 1024U;
                ok = true;
                break;
            }
            sz >>= 1;
        }
        if (!ok) break;
    }
    if (g_aux_pool.n_dma == 0) {
        jz_aux_close(a);
        g_aux_pool.aux = nullptr;
        return;
    }
    aux_log("[NanoAUX] pre-reserved %d DMA slots (%u KB total)", g_aux_pool.n_dma, total_kb);
}

void TinyAuxCoprocessor::release_global_dma() {
    if (!g_aux_pool.aux || g_aux_pool.borrowed) return;
    for (int i = 0; i < g_aux_pool.n_dma; i++) {
        jz_aux_dma_free(g_aux_pool.aux, &g_aux_pool.dma[i]);
    }
    jz_aux_close(g_aux_pool.aux);
    g_aux_pool.aux = nullptr;
    g_aux_pool.n_dma = 0;
}

#ifndef EREADER_NANO_ONLY
bool TinyAuxCoprocessor::init(const TinyTtsEngine &engine) {
    shutdown();
    auto *im = new Impl();

    if (!im->open_or_borrow_aux()) {
        aux_log("[TinyAUX] /dev/jz_aux unavailable (running Core 0 only)");
        delete im;
        return false;
    }

    /* Multi-slot <= 1 MB (order:8) DMA allocation: avoids Linux 2.6 order:10 fragmentation! */
    im->tiny_w_slot    = im->alloc_dma_slot(DMA_SLOT_256KB, DMA_SLOT_256KB);
    im->tiny_outa_slot = im->alloc_dma_slot(DMA_SLOT_1MB, DMA_SLOT_512KB);
    im->tiny_mid_slot  = im->alloc_dma_slot(DMA_SLOT_1MB, DMA_SLOT_512KB);
    if (im->tiny_w_slot < 0 || im->tiny_outa_slot < 0 || im->tiny_mid_slot < 0) {
        aux_log("[TinyAUX] Multi-slot DMA alloc failed (slots=%d)", im->n_dma);
        im->close_or_return_aux();
        delete im;
        return false;
    }
    im->tiny_buf_max = im->dma[im->tiny_outa_slot].size;
    if (im->dma[im->tiny_mid_slot].size < im->tiny_buf_max) {
        im->tiny_buf_max = im->dma[im->tiny_mid_slot].size;
    }

    /* Pre-upload k=7 weights (all 5 stages) + k=3 weights (stages 1..4) once into weight slot */
    const auto &wdma = im->dma[im->tiny_w_slot];
    uint8_t *w_base = (uint8_t *)wdma.virt;
    uint32_t off = 0;
    auto upload_rb = [&](const ResBlockWeights &rb, uint32_t pa_out[6], uint32_t bytes_out[6]) -> bool {
        const uint32_t nb = (uint32_t)(rb.channels * rb.kernel_size * rb.channels * 2);
        for (int d = 0; d < 3; d++) {
            const TensorView *ws[2] = { rb.c1_w[d], rb.c2_w[d] };
            for (int g = 0; g < 2; g++) {
                off = (off + 31U) & ~31U;
                if (off + nb > wdma.size) return false;
                std::memcpy(w_base + off, ws[g]->i16, nb);
                pa_out[d * 2 + g]    = wdma.phys + off;
                bytes_out[d * 2 + g] = nb;
                off += nb;
            }
        }
        return true;
    };
    for (int st = 0; st < 5; st++) {
        if (!upload_rb(engine.resblock_weights(st * 3 + 1), im->w_pa_k7[st], im->w_bytes_k7[st]) ||
            (st >= 1 && !upload_rb(engine.resblock_weights(st * 3 + 0), im->w_pa_k3[st], im->w_bytes_k3[st]))) {
            aux_log("[TinyAUX] Weight arena overflow");
            im->close_or_return_aux();
            delete im;
            return false;
        }
    }
    jz_aux_dma_sync(im->aux, &im->dma[im->tiny_w_slot], 0, off, JZ_AUX_SYNC_TO_DEV);

    /* Clear SRAM header and load bare-metal firmware to 0xF4000000 (TCSM1) */
    im->sram = (volatile struct tiny_aux_sram *)im->aux->sram;
    im->sram->magic        = 0;
    im->sram->submit_seq   = 0;
    im->sram->done_seq     = 0;
    im->sram->status_flags = 0;

    if (pthread_create(&im->guard_thr, nullptr, Impl::guard_fn, im) == 0) {
        im->guard_started = true;
    }

    im->guard_arm();
    int rc = jz_aux_load(im->aux, tiny_aux_fw_bin, tiny_aux_fw_bin_len, 1, 1);
    bool booted = false;
    if (rc == 0) {
        for (int tries = 0; tries < 200; tries++) {
            if (im->sram->magic == TINY_AUX_MAGIC && (im->sram->status_flags & 1U)) {
                booted = true;
                break;
            }
            usleep(500);
        }
    }
    im->guard_disarm();

    if (!booted) {
        aux_log("[TinyAUX] Firmware boot handshake failed (rc=%d magic=0x%08x)",
                rc, (unsigned)im->sram->magic);
        impl_ = im;
        shutdown();
        return false;
    }

    impl_ = im;
    ready_ = true;
    voca_mode_ = false;
    aux_log("[TinyAUX] 333 MHz AUX READY (TinyTTS, fw=%u B, weights=%u B, %d slots, buf=%u KB)",
            tiny_aux_fw_bin_len, off, im->n_dma, im->tiny_buf_max / 1024U);
    return true;
}

bool TinyAuxCoprocessor::init_voca(const voca::TinyVocaEngine &engine, int aux_pct) {
    shutdown();
    auto *im = new Impl();

    if (!im->open_or_borrow_aux()) {
        aux_log("[VocaAUX] /dev/jz_aux unavailable (running Core 0 only)");
        delete im;
        return false;
    }

    if (aux_pct < 20) aux_pct = 20;
    else if (aux_pct > 62) aux_pct = 62;

    /*
     * Multi-slot <= 1 MB (order:8, with 512 KB order:7 fallback) DMA allocation!
     * Eliminates Linux 2.6 page allocation failure (order:10 4 MB) after SDL2/FreeType/EPUB load.
     *   - Slot 0 (1 MB): X_Q input activations (up to 1024 frames = 10.9s on micro-voca!)
     *   - Weight slots (1..3 x 1 MB): 28 frame-rate AUX weight slices packed greedily
     *   - Y_ACC output accumulators: placed in tail of last weight slot (~785 KB micro / ~526 KB tiny)
     *     or a dedicated slot if space permits.
     */
    im->voca_x_slot = im->alloc_dma_slot(DMA_SLOT_1MB, DMA_SLOT_256KB);
    if (im->voca_x_slot < 0) {
        aux_log("[VocaAUX] DMA X slot alloc failed");
        im->close_or_return_aux();
        delete im;
        return false;
    }
    im->voca_x_off = 0;
    im->voca_x_max = im->dma[im->voca_x_slot].size;

    int cur_w_slot = -1;
    uint32_t cur_w_off = 0;
    uint32_t total_w_bytes = 0;
    int uploaded = 0;
    const auto &metas = engine.linear_weights();
    for (int id = 0; id < (int)metas.size() && id < VOCA_MAX_GEMMS; id++) {
        const auto &m = metas[id];
        if (!m.is_frame_layer || !m.w_u7 || m.rows < 128 || (m.cols & 31) != 0) continue;
        /* Both n_co and co_start MUST be multiples of 3 for 2x3 Q8MAC! */
        int n_co = (((m.rows_pad3 * aux_pct / 100) + 1) / 3) * 3;
        if (n_co < 3) n_co = 3;
        if (n_co >= m.rows_pad3) n_co = ((m.rows_pad3 / 3) / 3) * 3;
        int co_start = m.rows_pad3 - n_co;
        uint32_t nb = (uint32_t)n_co * (uint32_t)m.cols; /* 1 byte/weight = HALF DMA! */

        cur_w_off = (cur_w_off + 31U) & ~31U;
        if (cur_w_slot < 0 || cur_w_off + nb > im->dma[cur_w_slot].size) {
            if (cur_w_slot >= 0 && cur_w_off > 0) {
                jz_aux_dma_sync(im->aux, &im->dma[cur_w_slot], 0, cur_w_off, JZ_AUX_SYNC_TO_DEV);
            }
            int next_slot = im->alloc_dma_slot(DMA_SLOT_1MB, DMA_SLOT_512KB);
            if (next_slot < 0) {
                break;
            }
            cur_w_slot = next_slot;
            cur_w_off = 0;
        }
        std::memcpy((uint8_t *)im->dma[cur_w_slot].virt + cur_w_off,
                    m.w_u7 + (size_t)co_start * m.cols, nb);
        im->voca_w_pa[id]     = im->dma[cur_w_slot].phys + cur_w_off;
        im->voca_co_start[id] = co_start;
        im->voca_n_co[id]     = n_co;
        im->voca_c_in[id]     = m.cols;
        cur_w_off     += nb;
        total_w_bytes += nb;
        uploaded++;
    }
    if (cur_w_slot >= 0 && cur_w_off > 0) {
        jz_aux_dma_sync(im->aux, &im->dma[cur_w_slot], 0, cur_w_off, JZ_AUX_SYNC_TO_DEV);
    }

    /* Place Y_ACC in tail of last weight slot if >= 384 KB free, else allocate dedicated slot */
    const uint32_t y_tail_off = (cur_w_off + 63U) & ~63U;
    const uint32_t y_tail_rem = (cur_w_slot >= 0 && im->dma[cur_w_slot].size > y_tail_off)
                                ? (im->dma[cur_w_slot].size - y_tail_off) : 0U;
    if (y_tail_rem >= 384U * 1024U) {
        im->voca_y_slot = cur_w_slot;
        im->voca_y_off  = y_tail_off;
        im->voca_y_max  = y_tail_rem;
    } else if (im->n_dma < Impl::MAX_SLOTS) {
        int ys = im->alloc_dma_slot(DMA_SLOT_1MB, DMA_SLOT_256KB);
        if (ys >= 0) {
            im->voca_y_slot = ys;
            im->voca_y_off  = 0;
            im->voca_y_max  = im->dma[ys].size;
        }
    }
    if (im->voca_y_slot < 0) {
        if (y_tail_rem >= 128U * 1024U) {
            im->voca_y_slot = cur_w_slot;
            im->voca_y_off  = y_tail_off;
            im->voca_y_max  = y_tail_rem;
        } else if (im->voca_x_max >= 512U * 1024U) {
            /* Last-resort split of X slot into 50% X + 50% Y */
            uint32_t half = (im->voca_x_max >> 1) & ~63U;
            im->voca_x_max  = half;
            im->voca_y_slot = im->voca_x_slot;
            im->voca_y_off  = half;
            im->voca_y_max  = im->dma[im->voca_x_slot].size - half;
        }
    }

    if (uploaded == 0 || im->voca_y_slot < 0 || im->voca_y_max < 65536U) {
        aux_log("[VocaAUX] Multi-slot DMA insufficient (slots=%d layers=%d y_max=%u)",
                im->n_dma, uploaded, im->voca_y_max);
        im->close_or_return_aux();
        delete im;
        return false;
    }

    im->sram = (volatile struct tiny_aux_sram *)im->aux->sram;
    im->sram->magic        = 0;
    im->sram->submit_seq   = 0;
    im->sram->done_seq     = 0;
    im->sram->status_flags = 0;
    im->sram->op_mode      = TINY_AUX_OP_GEMM_Q8;

    if (pthread_create(&im->guard_thr, nullptr, Impl::guard_fn, im) == 0) {
        im->guard_started = true;
    }

    im->guard_arm();
    int rc = jz_aux_load(im->aux, tiny_aux_fw_bin, tiny_aux_fw_bin_len, 1, 1);
    bool booted = false;
    if (rc == 0) {
        for (int tries = 0; tries < 200; tries++) {
            if (im->sram->magic == TINY_AUX_MAGIC && (im->sram->status_flags & 1U)) {
                booted = true;
                break;
            }
            usleep(500);
        }
    }
    im->guard_disarm();

    if (!booted) {
        aux_log("[VocaAUX] Firmware boot handshake failed (rc=%d magic=0x%08x)",
                rc, (unsigned)im->sram->magic);
        impl_ = im;
        shutdown();
        return false;
    }

    impl_ = im;
    ready_ = true;
    voca_mode_ = true;
    aux_log("[VocaAUX] 333 MHz AUX Q8MAC READY (%d slots, %d layers, W=%u KB, X=%u KB, Y=%u KB, split=%d%%)",
            im->n_dma, uploaded, total_w_bytes / 1024U,
            im->voca_x_max / 1024U, im->voca_y_max / 1024U, aux_pct);
    return true;
}
#else
bool TinyAuxCoprocessor::init(const TinyTtsEngine &) { return false; }
bool TinyAuxCoprocessor::init_voca(const voca::TinyVocaEngine &, int) { return false; }
#endif

bool TinyAuxCoprocessor::init_nano(const nano::NanoTtsEngine &engine, int aux_pct) {
    shutdown();
    auto *im = new Impl();

    if (!im->open_or_borrow_aux()) {
        aux_log("[NanoAUX] /dev/jz_aux unavailable (running Core 0 only)");
        delete im;
        return false;
    }

    if (aux_pct < 20) aux_pct = 20;
    else if (aux_pct > 82) aux_pct = 82;

    /*
     * Fragmentation-proof & adaptive 4-slot layout:
     *   - Slot 0 (1 MB pref, 512 KB min): split 50/50 into cached X (>=256 KB) + cached Y (>=256 KB).
     *   - Slots 1..3: up to 3 weight slots (up to 3 MB when pre-reserved, min 1.5 MB under 512 KB fallback).
     *   - Auto-scales aux_pct down only if needed so ALL 30 Q8 + ALL 3 D16 slices ALWAYS fit!
     */
    int xy_slot = im->alloc_dma_slot(DMA_SLOT_1MB, DMA_SLOT_512KB);
    if (xy_slot < 0) {
        aux_log("[NanoAUX] DMA XY slot alloc failed");
        im->close_or_return_aux();
        delete im;
        return false;
    }
    const uint32_t xy_half = (im->dma[xy_slot].size >> 1) & ~63U;
    im->voca_x_slot = xy_slot;
    im->voca_x_off  = 0;
    im->voca_x_max  = xy_half;
    im->voca_y_slot = xy_slot;
    im->voca_y_off  = xy_half;
    im->voca_y_max  = im->dma[xy_slot].size - xy_half;

    /* Acquire available weight slots up front so we know exact capacity before choosing split */
    int w_slots[Impl::MAX_SLOTS];
    int n_w_slots = 0;
    while (n_w_slots < Impl::MAX_SLOTS - 1) {
        int s = im->alloc_dma_slot(DMA_SLOT_1MB, DMA_SLOT_512KB);
        if (s < 0) break;
        w_slots[n_w_slots++] = s;
    }
    if (n_w_slots == 0) {
        aux_log("[NanoAUX] No DMA weight slots available");
        im->close_or_return_aux();
        delete im;
        return false;
    }

    const int n_layers = engine.aux_layer_count();
    const int n_d16 = engine.aux_d16_layer_count();

    auto simulate_fit = [&](int q_pct, int d_pct) -> bool {
        int si = 0;
        uint32_t off = 0;
        for (int id = 0; id < n_layers && id < VOCA_MAX_GEMMS; id++) {
            const auto d = engine.aux_layer_desc(id);
            if (!d.w_u7 || d.rows_pad3 < 6 || (d.cols_pad32 & 31) != 0) continue;
            int n_co = (((d.rows_pad3 * q_pct / 100) + 1) / 3) * 3;
            if (n_co < 3) n_co = 3;
            if (n_co >= d.rows_pad3) n_co = d.rows_pad3 - 3;
            if (n_co < 3) continue;
            uint32_t nb = (uint32_t)n_co * (uint32_t)d.cols_pad32;
            off = (off + 31U) & ~31U;
            if (off + nb > im->dma[w_slots[si]].size) {
                if (++si >= n_w_slots) return false;
                off = 0;
                if (nb > im->dma[w_slots[si]].size) return false;
            }
            off += nb;
        }
        for (int id = 0; id < n_d16 && id < Impl::NANO_MAX_D16; id++) {
            const auto d = engine.aux_d16_layer_desc(id);
            if (!d.w_i16 || d.rows_d16 < 24 || (d.rows_d16 % 12) != 0 || (d.cols_pad4 & 3) != 0) continue;
            int n_co = ((d.rows_d16 * d_pct / 100) / 12) * 12;
            if (n_co < 12) n_co = 12;
            if (n_co >= d.rows_d16) n_co = d.rows_d16 - 12;
            uint32_t nb = (uint32_t)n_co * (uint32_t)d.cols_pad4 * 2U;
            off = (off + 31U) & ~31U;
            if (off + nb > im->dma[w_slots[si]].size) {
                if (++si >= n_w_slots) return false;
                off = 0;
                if (nb > im->dma[w_slots[si]].size) return false;
            }
            off += nb;
        }
        return true;
    };

    int eff_q_pct = aux_pct;
    int eff_d_pct = aux_pct - 4;
    if (eff_d_pct < 24) eff_d_pct = 24;
    if (eff_d_pct > 76) eff_d_pct = 76;
    while (eff_q_pct > 30 && !simulate_fit(eff_q_pct, eff_d_pct)) {
        eff_q_pct -= 2;
        eff_d_pct = eff_q_pct - 4;
        if (eff_d_pct < 24) eff_d_pct = 24;
    }

    int si = 0;
    uint32_t cur_w_off = 0;
    uint32_t total_w_bytes = 0;
    int uploaded = 0;
    for (int id = 0; id < n_layers && id < VOCA_MAX_GEMMS; id++) {
        const auto d = engine.aux_layer_desc(id);
        if (!d.w_u7 || d.rows_pad3 < 6 || (d.cols_pad32 & 31) != 0) continue;
        int n_co = (((d.rows_pad3 * eff_q_pct / 100) + 1) / 3) * 3;
        if (n_co < 3) n_co = 3;
        if (n_co >= d.rows_pad3) n_co = d.rows_pad3 - 3;
        if (n_co < 3) continue;
        int co_start = d.rows_pad3 - n_co;
        uint32_t nb = (uint32_t)n_co * (uint32_t)d.cols_pad32;

        cur_w_off = (cur_w_off + 31U) & ~31U;
        if (cur_w_off + nb > im->dma[w_slots[si]].size) {
            if (cur_w_off > 0) {
                jz_aux_dma_sync(im->aux, &im->dma[w_slots[si]], 0, cur_w_off, JZ_AUX_SYNC_TO_DEV);
            }
            if (++si >= n_w_slots) break;
            cur_w_off = 0;
        }
        int ws = w_slots[si];
        std::memcpy((uint8_t *)im->dma[ws].virt + cur_w_off,
                    d.w_u7 + (size_t)co_start * d.cols_pad32, nb);
        im->voca_w_pa[id]     = im->dma[ws].phys + cur_w_off;
        im->voca_co_start[id] = co_start;
        im->voca_n_co[id]     = n_co;
        im->voca_c_in[id]     = d.cols_pad32;
        cur_w_off     += nb;
        total_w_bytes += nb;
        uploaded++;
    }

    int d16_uploaded = 0;
    uint32_t d16_w_bytes = 0;
    for (int id = 0; id < n_d16 && id < Impl::NANO_MAX_D16 && si < n_w_slots; id++) {
        const auto d = engine.aux_d16_layer_desc(id);
        if (!d.w_i16 || d.rows_d16 < 24 || (d.rows_d16 % 12) != 0 || (d.cols_pad4 & 3) != 0) continue;
        int n_co = ((d.rows_d16 * eff_d_pct / 100) / 12) * 12;
        if (n_co < 12) n_co = 12;
        if (n_co >= d.rows_d16) n_co = d.rows_d16 - 12;
        int co_start = d.rows_d16 - n_co;
        uint32_t nb = (uint32_t)n_co * (uint32_t)d.cols_pad4 * 2U;

        cur_w_off = (cur_w_off + 31U) & ~31U;
        if (cur_w_off + nb > im->dma[w_slots[si]].size) {
            if (cur_w_off > 0) {
                jz_aux_dma_sync(im->aux, &im->dma[w_slots[si]], 0, cur_w_off, JZ_AUX_SYNC_TO_DEV);
            }
            if (++si >= n_w_slots) break;
            cur_w_off = 0;
        }
        int ws = w_slots[si];
        std::memcpy((uint8_t *)im->dma[ws].virt + cur_w_off,
                    d.w_i16 + (size_t)co_start * d.cols_pad4, nb);
        im->d16_w_pa[id]     = im->dma[ws].phys + cur_w_off;
        im->d16_co_start[id] = co_start;
        im->d16_n_co[id]     = n_co;
        im->d16_c_in[id]     = d.cols_pad4;
        cur_w_off   += nb;
        d16_w_bytes += nb;
        d16_uploaded++;
    }
    if (si < n_w_slots && cur_w_off > 0) {
        jz_aux_dma_sync(im->aux, &im->dma[w_slots[si]], 0, cur_w_off, JZ_AUX_SYNC_TO_DEV);
    }

    if (uploaded == 0) {
        aux_log("[NanoAUX] Multi-slot DMA insufficient (slots=%d layers=%d)", im->n_dma, uploaded);
        im->close_or_return_aux();
        delete im;
        return false;
    }

    im->sram = (volatile struct tiny_aux_sram *)im->aux->sram;
    im->sram->magic        = 0;
    im->sram->submit_seq   = 0;
    im->sram->done_seq     = 0;
    im->sram->status_flags = 0;
    im->sram->op_mode      = TINY_AUX_OP_GEMM_Q8;

    if (pthread_create(&im->guard_thr, nullptr, Impl::guard_fn, im) == 0) {
        im->guard_started = true;
    }

    im->guard_arm();
    int rc = jz_aux_load(im->aux, tiny_aux_fw_bin, tiny_aux_fw_bin_len, 1, 1);
    bool booted = false;
    if (rc == 0) {
        for (int tries = 0; tries < 200; tries++) {
            if (im->sram->magic == TINY_AUX_MAGIC && (im->sram->status_flags & 1U)) {
                booted = true;
                break;
            }
            usleep(500);
        }
    }
    im->guard_disarm();

    if (!booted) {
        aux_log("[NanoAUX] Firmware boot handshake failed (rc=%d magic=0x%08x)",
                rc, (unsigned)im->sram->magic);
        impl_ = im;
        shutdown();
        return false;
    }

    impl_ = im;
    ready_ = true;
    voca_mode_ = true;
    aux_log("[NanoAUX] 333 MHz AUX Q8+D16 READY (%d slots, split=%d%%/%d%%, q8=%d[%u KB], d16=%d[%u KB], X=%u KB, Y=%u KB)",
            im->n_dma, eff_q_pct, eff_d_pct, uploaded, total_w_bytes / 1024U,
            d16_uploaded, d16_w_bytes / 1024U,
            im->voca_x_max / 1024U, im->voca_y_max / 1024U);
    return true;
}

void TinyAuxCoprocessor::shutdown() {
    ready_ = false;
    voca_mode_ = false;
    if (!impl_) return;
    if (impl_->job_in_flight) wait_resblock();
    if (impl_->voca_job_in_flight) wait_voca_gemm();
    if (impl_->aux) {
        jz_aux_stop(impl_->aux);
    }
    if (impl_->guard_started) {
        pthread_mutex_lock(&impl_->guard_mtx);
        impl_->guard_busy = 0;
        impl_->guard_stop = 1;
        pthread_cond_signal(&impl_->guard_cv);
        pthread_mutex_unlock(&impl_->guard_mtx);
        pthread_join(impl_->guard_thr, nullptr);
        impl_->guard_started = false;
    }
    impl_->close_or_return_aux();
    delete impl_;
    impl_ = nullptr;
}

bool TinyAuxCoprocessor::submit_resblock(int stage,
                                         const ResBlockWeights &rb_a, const ResBlockWeights *rb_b,
                                         const int16_t *x_in_q, int T, float S_res,
                                         int16_t *x_out_a, int16_t *x_out_b) {
    if (!ready_ || !impl_ || stage < 0 || stage >= 5) return false;
    const uint32_t C = (uint32_t)rb_a.channels;
    const uint32_t bytes = (uint32_t)T * C * 2U;
    if (bytes == 0 || bytes > impl_->tiny_buf_max) return false;

    const bool dual = (rb_b != nullptr && x_out_b != nullptr && stage >= 1);
    if (dual && impl_->tiny_outb_slot < 0) return false;

    /* Copy input tensor into DDR2 DMA out_a (and out_b if dual) & flush D-cache */
    const auto &outa = impl_->dma[impl_->tiny_outa_slot];
    const auto &mid  = impl_->dma[impl_->tiny_mid_slot];
    std::memcpy(outa.virt, x_in_q, bytes);
    jz_aux_dma_sync(impl_->aux, &outa, 0, bytes, JZ_AUX_SYNC_TO_DEV);
    uint32_t outb_pa = 0;
    if (dual) {
        const auto &outb = impl_->dma[impl_->tiny_outb_slot];
        std::memcpy(outb.virt, x_in_q, bytes);
        jz_aux_dma_sync(impl_->aux, &outb, 0, bytes, JZ_AUX_SYNC_TO_DEV);
        outb_pa = outb.phys;
    }

    const uint32_t outa_pa = outa.phys;
    const uint32_t mid_pa  = mid.phys;
    const int32_t qmax_target = (C >= 32U) ? 1024 : (C >= 16U) ? 2048 : 4096;
    const uint32_t tile_T = (C >= 32U) ? 128U : (C >= 16U) ? 256U : (C >= 8U) ? 512U : (C >= 4U) ? 1024U : 2048U;
    const int dils[3] = {1, 3, 5};

    volatile struct tiny_aux_sram *s = impl_->sram;
    s->op_mode  = TINY_AUX_OP_RESBLOCK;
    s->T        = (uint32_t)T;
    s->C        = C;
    s->K        = (uint32_t)rb_a.kernel_size;
    s->tile_T   = tile_T;
    s->n_layers = dual ? 12U : 6U;

    auto emit_rb = [&](int base_li, const ResBlockWeights &rb,
                       const uint32_t w_pa_arr[6], const uint32_t w_b_arr[6],
                       uint32_t out_pa) {
        for (int d = 0; d < 3; d++) {
            const TensorView *ws[2] = { rb.c1_w[d], rb.c2_w[d] };
            const TensorView *bs[2] = { rb.c1_b[d], rb.c2_b[d] };
            const int layer_dils[2] = { dils[d], 1 };
            const uint32_t srcs[2]  = { out_pa, mid_pa };
            const uint32_t dsts[2]  = { mid_pa, out_pa };
            const int add_ress[2]   = { 0, 1 };

            for (int g = 0; g < 2; g++) {
                int li = base_li + d * 2 + g;
                s->layer_k[li] = (uint32_t)rb.kernel_size;
                struct tiny_aux_conv_desc tmp{};
                tmp.w_ddr_pa    = w_pa_arr[d * 2 + g];
                tmp.w_bytes     = w_b_arr[d * 2 + g];
                tmp.src_ddr_pa  = srcs[g];
                tmp.dst_ddr_pa  = dsts[g];
                tmp.dil         = layer_dils[g];
                tmp.pad         = (rb.kernel_size * layer_dils[g] - layer_dils[g]) / 2;
                tmp.qmax_target = qmax_target;
                tmp.add_res     = add_ress[g];
                compute_base_mul_bias(ws[g]->scales, bs[g]->f32, (int)C, S_res,
                                      tmp.mul, tmp.bias, tmp.lshift);

                volatile uint32_t *dst_v = (volatile uint32_t *)&s->layers[li];
                const uint32_t *src_v    = (const uint32_t *)&tmp;
                for (size_t w = 0; w < sizeof(tmp) / 4U; w++) dst_v[w] = src_v[w];
            }
        }
    };

    emit_rb(0, rb_a, impl_->w_pa_k7[stage], impl_->w_bytes_k7[stage], outa_pa);
    if (dual) {
        emit_rb(6, *rb_b, impl_->w_pa_k3[stage], impl_->w_bytes_k3[stage], outb_pa);
    }

    impl_->pending_dst_a = x_out_a;
    impl_->pending_dst_b = dual ? x_out_b : nullptr;
    impl_->pending_bytes = bytes;
    impl_->pending_seq   = s->submit_seq + 1U;
    impl_->job_in_flight = true;

    __asm__ __volatile__("sync" ::: "memory");
    s->submit_seq = impl_->pending_seq;
    return true;
}

void TinyAuxCoprocessor::wait_resblock() {
    if (!impl_ || !impl_->job_in_flight) return;
    volatile struct tiny_aux_sram *s = impl_->sram;
    const uint32_t seq = impl_->pending_seq;

    while (s->done_seq != seq) {
        sched_yield();
    }
    impl_->job_in_flight = false;

    const auto &outa = impl_->dma[impl_->tiny_outa_slot];
    jz_aux_dma_sync(impl_->aux, &outa, 0, impl_->pending_bytes, JZ_AUX_SYNC_TO_CPU);
    std::memcpy(impl_->pending_dst_a, outa.virt, impl_->pending_bytes);
    if (impl_->pending_dst_b && impl_->tiny_outb_slot >= 0) {
        const auto &outb = impl_->dma[impl_->tiny_outb_slot];
        jz_aux_dma_sync(impl_->aux, &outb, 0, impl_->pending_bytes, JZ_AUX_SYNC_TO_CPU);
        std::memcpy(impl_->pending_dst_b, outb.virt, impl_->pending_bytes);
    }
}

void *TinyAuxCoprocessor::voca_x_buf(uint32_t *x_max_out, uint32_t *y_max_out) const {
    if (!ready_ || !voca_mode_ || !impl_ || impl_->voca_x_slot < 0) return nullptr;
    if (x_max_out) *x_max_out = impl_->voca_x_max;
    if (y_max_out) *y_max_out = impl_->voca_y_max;
    return (uint8_t *)impl_->dma[impl_->voca_x_slot].virt + impl_->voca_x_off;
}

int TinyAuxCoprocessor::nano_layer_n_co(int id, bool is_d16) const {
    if (!ready_ || !voca_mode_ || !impl_ || id < 0) return 0;
    if (is_d16) {
        if (id >= Impl::NANO_MAX_D16 || impl_->d16_w_pa[id] == 0) return 0;
        return impl_->d16_n_co[id];
    }
    if (id >= VOCA_MAX_GEMMS || impl_->voca_w_pa[id] == 0) return 0;
    return impl_->voca_n_co[id];
}

bool TinyAuxCoprocessor::submit_voca_gemm(int gemm_id, const uint8_t *x_u6, int T_pad2, int C_in,
                                          int C_out_pad3, int *co_start_out, int32_t *acc_out) {
    if (!ready_ || !voca_mode_ || !impl_ || gemm_id < 0 || gemm_id >= VOCA_MAX_GEMMS) return false;
    if (impl_->voca_w_pa[gemm_id] == 0 || impl_->voca_c_in[gemm_id] != C_in) return false;

    const int co_start = impl_->voca_co_start[gemm_id];
    const int n_co     = impl_->voca_n_co[gemm_id];
    const uint32_t x_bytes = (uint32_t)T_pad2 * (uint32_t)C_in; /* 1 B/elem! */
    const uint32_t y_bytes = (uint32_t)T_pad2 * (uint32_t)n_co * 4U;
    if (x_bytes == 0 || x_bytes > impl_->voca_x_max || y_bytes > impl_->voca_y_max) return false;

    const auto &xdma = impl_->dma[impl_->voca_x_slot];
    const auto &ydma = impl_->dma[impl_->voca_y_slot];
    uint8_t *xdst = (uint8_t *)xdma.virt + impl_->voca_x_off;
    if (x_u6 != xdst) {
        std::memcpy(xdst, x_u6, x_bytes);
    }
    jz_aux_dma_sync(impl_->aux, &xdma, impl_->voca_x_off, x_bytes, JZ_AUX_SYNC_TO_DEV);

    /* Fit W_tile (<=10KB), X_tile (<=10KB), Y_tile (<=3.75KB = 960 i32) inside 1-cycle TCSM1!
     * Works safely for ALL C_in up to 1024 (including NanoEdgeTTS 544 and 832)!
     * co_tile MUST be mult of 3, t_tile MUST be even. */
    uint32_t max_co = (10240U / (uint32_t)C_in);
    max_co = (max_co / 3U) * 3U;
    if (max_co > 30U) max_co = 30U;
    if (max_co < 3U)  max_co = 3U;
    uint32_t max_t = (10240U / (uint32_t)C_in);
    max_t = (max_t / 2U) * 2U;
    if (max_t > 30U) max_t = 30U;
    if (max_t < 2U)  max_t = 2U;
    while (max_t > 2U && max_co * max_t > 960U) max_t -= 2U;

    struct tiny_aux_gemm_job g{};
    g.x_ddr_pa = xdma.phys + impl_->voca_x_off;
    g.w_ddr_pa = impl_->voca_w_pa[gemm_id];
    g.y_ddr_pa = ydma.phys + impl_->voca_y_off;
    g.T        = (uint32_t)T_pad2;
    g.C_in     = (uint32_t)C_in;
    g.n_co     = (uint32_t)n_co;
    g.co_tile  = max_co;
    g.t_tile   = max_t;

    volatile struct tiny_aux_sram *s = impl_->sram;
    s->op_mode = TINY_AUX_OP_GEMM_Q8;
    volatile uint32_t *dst_v = (volatile uint32_t *)&s->gemm;
    const uint32_t *src_v    = (const uint32_t *)&g;
    for (size_t w = 0; w < sizeof(g) / 4U; w++) dst_v[w] = src_v[w];

    impl_->voca_dst_acc      = acc_out;
    impl_->voca_T            = T_pad2;
    impl_->voca_C_out        = C_out_pad3;
    impl_->voca_cur_co_start = co_start;
    impl_->voca_cur_n_co     = n_co;
    impl_->pending_seq       = s->submit_seq + 1U;
    impl_->voca_job_in_flight = true;

    __asm__ __volatile__("sync" ::: "memory");
    s->submit_seq = impl_->pending_seq;
    if (co_start_out) *co_start_out = co_start;
    return true;
}

bool TinyAuxCoprocessor::submit_nano_d16(int d16_id, const int16_t *x_i16, int T_pad2, int C_in,
                                         int C_out_stride, int *co_start_out, int32_t *acc_out) {
    if (!ready_ || !voca_mode_ || !impl_ || d16_id < 0 || d16_id >= Impl::NANO_MAX_D16) return false;
    if (impl_->d16_w_pa[d16_id] == 0 || impl_->d16_c_in[d16_id] != C_in) return false;

    const int co_start = impl_->d16_co_start[d16_id];
    const int n_co     = impl_->d16_n_co[d16_id];
    const uint32_t x_bytes = (uint32_t)T_pad2 * (uint32_t)C_in * 2U; /* 2 B/elem int16 */
    const uint32_t y_bytes = (uint32_t)T_pad2 * (uint32_t)n_co * 4U;
    if (x_bytes == 0 || x_bytes > impl_->voca_x_max || y_bytes > impl_->voca_y_max) return false;

    const auto &xdma = impl_->dma[impl_->voca_x_slot];
    const auto &ydma = impl_->dma[impl_->voca_y_slot];
    uint8_t *xdst = (uint8_t *)xdma.virt + impl_->voca_x_off;
    if ((const void *)x_i16 != (const void *)xdst) {
        std::memcpy(xdst, x_i16, x_bytes);
    }
    jz_aux_dma_sync(impl_->aux, &xdma, impl_->voca_x_off, x_bytes, JZ_AUX_SYNC_TO_DEV);

    /* Fit W_tile (<=10KB), X_tile (<=10KB), Y_tile (<=3.75KB = 960 i32) in 1-cycle TCSM1!
     * OP_GEMM_I32 uses 4ch D16MAC -> co_tile MUST be a multiple of 4. */
    const uint32_t row_b = (uint32_t)C_in * 2U;
    uint32_t max_co = (10240U / row_b);
    max_co = (max_co / 4U) * 4U;
    if (max_co > 32U) max_co = 32U;
    if (max_co < 4U)  max_co = 4U;
    uint32_t max_t = (10240U / row_b);
    if (max_t > 32U) max_t = 32U;
    if (max_t < 1U)  max_t = 1U;
    while (max_t > 1U && max_co * max_t > 960U) max_t--;

    struct tiny_aux_gemm_job g{};
    g.x_ddr_pa = xdma.phys + impl_->voca_x_off;
    g.w_ddr_pa = impl_->d16_w_pa[d16_id];
    g.y_ddr_pa = ydma.phys + impl_->voca_y_off;
    g.T        = (uint32_t)T_pad2;
    g.C_in     = (uint32_t)C_in;
    g.n_co     = (uint32_t)n_co;
    g.co_tile  = max_co;
    g.t_tile   = max_t;

    volatile struct tiny_aux_sram *s = impl_->sram;
    s->op_mode = TINY_AUX_OP_GEMM_I32;
    volatile uint32_t *dst_v = (volatile uint32_t *)&s->gemm;
    const uint32_t *src_v    = (const uint32_t *)&g;
    for (size_t w = 0; w < sizeof(g) / 4U; w++) dst_v[w] = src_v[w];

    impl_->voca_dst_acc      = acc_out;
    impl_->voca_T            = T_pad2;
    impl_->voca_C_out        = C_out_stride;
    impl_->voca_cur_co_start = co_start;
    impl_->voca_cur_n_co     = n_co;
    impl_->pending_seq       = s->submit_seq + 1U;
    impl_->voca_job_in_flight = true;

    __asm__ __volatile__("sync" ::: "memory");
    s->submit_seq = impl_->pending_seq;
    if (co_start_out) *co_start_out = co_start;
    return true;
}

const int32_t *TinyAuxCoprocessor::wait_voca_gemm_ptr(int *n_co_out) {
    if (!impl_ || !impl_->voca_job_in_flight) return nullptr;
    volatile struct tiny_aux_sram *s = impl_->sram;
    const uint32_t seq = impl_->pending_seq;

    while (s->done_seq != seq) {
        sched_yield();
    }
    impl_->voca_job_in_flight = false;

    const int T    = impl_->voca_T;
    const int n_co = impl_->voca_cur_n_co;
    const uint32_t y_bytes = (uint32_t)T * (uint32_t)n_co * 4U;

    const auto &ydma = impl_->dma[impl_->voca_y_slot];
    jz_aux_dma_sync(impl_->aux, &ydma, impl_->voca_y_off, y_bytes, JZ_AUX_SYNC_TO_CPU);
    if (n_co_out) *n_co_out = n_co;
    return (const int32_t *)((const uint8_t *)ydma.virt + impl_->voca_y_off);
}

void TinyAuxCoprocessor::wait_voca_gemm() {
    if (!impl_ || !impl_->voca_job_in_flight) return;
    int n_co = 0;
    const int32_t *src = wait_voca_gemm_ptr(&n_co);
    if (!src || !impl_->voca_dst_acc) return;

    const int T        = impl_->voca_T;
    const int C_out    = impl_->voca_C_out;
    const int co_start = impl_->voca_cur_co_start;
    int32_t *dst = impl_->voca_dst_acc;
    const size_t row_b = (size_t)n_co * sizeof(int32_t);
    for (int t = 0; t < T; t++) {
        std::memcpy(dst + (size_t)t * C_out + co_start, src + (size_t)t * n_co, row_b);
    }
}

#else /* Host non-RETROFW stub */

struct TinyAuxCoprocessor::Impl {};
TinyAuxCoprocessor::TinyAuxCoprocessor() = default;
TinyAuxCoprocessor::~TinyAuxCoprocessor() = default;
void TinyAuxCoprocessor::pre_reserve_global_dma(int) {}
void TinyAuxCoprocessor::release_global_dma() {}
bool TinyAuxCoprocessor::init(const TinyTtsEngine &) { return false; }
bool TinyAuxCoprocessor::init_voca(const voca::TinyVocaEngine &, int) { return false; }
bool TinyAuxCoprocessor::init_nano(const nano::NanoTtsEngine &, int) { return false; }
void TinyAuxCoprocessor::shutdown() {}
bool TinyAuxCoprocessor::submit_resblock(int, const ResBlockWeights &, const ResBlockWeights *, const int16_t *, int, float, int16_t *, int16_t *) { return false; }
void TinyAuxCoprocessor::wait_resblock() {}
void *TinyAuxCoprocessor::voca_x_buf(uint32_t *, uint32_t *) const { return nullptr; }
int TinyAuxCoprocessor::nano_layer_n_co(int, bool) const { return 0; }
bool TinyAuxCoprocessor::submit_voca_gemm(int, const uint8_t *, int, int, int, int *, int32_t *) { return false; }
bool TinyAuxCoprocessor::submit_nano_d16(int, const int16_t *, int, int, int, int *, int32_t *) { return false; }
void TinyAuxCoprocessor::wait_voca_gemm() {}
const int32_t *TinyAuxCoprocessor::wait_voca_gemm_ptr(int *) { return nullptr; }

#endif

static bool aux_submit_trampoline(void *ctx, int stage,
                                  const ResBlockWeights &rb_a, const ResBlockWeights *rb_b,
                                  const int16_t *x_in_q, int T, float S_res,
                                  int16_t *x_out_a, int16_t *x_out_b) {
    return ((TinyAuxCoprocessor *)ctx)->submit_resblock(stage, rb_a, rb_b, x_in_q, T, S_res, x_out_a, x_out_b);
}

static void aux_wait_trampoline(void *ctx) {
    ((TinyAuxCoprocessor *)ctx)->wait_resblock();
}

AuxResBlockHooks TinyAuxCoprocessor::hooks() {
    AuxResBlockHooks h;
    if (ready_ && !voca_mode_) {
        h.ctx    = this;
        h.submit = aux_submit_trampoline;
        h.wait   = aux_wait_trampoline;
    }
    return h;
}

static bool voca_aux_submit_trampoline(void *ctx, int gemm_id, const uint8_t *x_u6, int T_pad2, int C_in,
                                       int C_out_pad3, int *co_start_out, int32_t *acc_out) {
    return ((TinyAuxCoprocessor *)ctx)->submit_voca_gemm(gemm_id, x_u6, T_pad2, C_in, C_out_pad3, co_start_out, acc_out);
}

static void voca_aux_wait_trampoline(void *ctx) {
    ((TinyAuxCoprocessor *)ctx)->wait_voca_gemm();
}

voca::VocaAuxGemmHooks TinyAuxCoprocessor::voca_hooks() {
    voca::VocaAuxGemmHooks h;
    if (ready_ && voca_mode_) {
        h.ctx    = this;
        h.submit = voca_aux_submit_trampoline;
        h.wait   = voca_aux_wait_trampoline;
    }
    return h;
}

static void *nano_aux_x_buf_trampoline(void *ctx, uint32_t *x_max_out, uint32_t *y_max_out) {
    return ((const TinyAuxCoprocessor *)ctx)->voca_x_buf(x_max_out, y_max_out);
}

static int nano_aux_layer_nco_trampoline(void *ctx, int id, bool is_d16) {
    return ((const TinyAuxCoprocessor *)ctx)->nano_layer_n_co(id, is_d16);
}

static bool nano_aux_submit_d16_trampoline(void *ctx, int d16_id, const int16_t *x_i16, int T_pad2, int C_in,
                                           int C_out_stride, int *co_start_out, int32_t *acc_out) {
    return ((TinyAuxCoprocessor *)ctx)->submit_nano_d16(d16_id, x_i16, T_pad2, C_in, C_out_stride, co_start_out, acc_out);
}

static const int32_t *nano_aux_wait_ptr_trampoline(void *ctx, int *n_co_out) {
    return ((TinyAuxCoprocessor *)ctx)->wait_voca_gemm_ptr(n_co_out);
}

nano::NanoAuxGemmHooks TinyAuxCoprocessor::nano_hooks() {
    nano::NanoAuxGemmHooks h;
    if (ready_ && voca_mode_) {
        h.ctx        = this;
        h.x_buf      = nano_aux_x_buf_trampoline;
        h.layer_n_co = nano_aux_layer_nco_trampoline;
        h.submit     = voca_aux_submit_trampoline;
        h.submit_d16 = nano_aux_submit_d16_trampoline;
        h.wait       = voca_aux_wait_trampoline;
        h.wait_ptr   = nano_aux_wait_ptr_trampoline;
    }
    return h;
}

} // namespace tiny
} // namespace ereader
