/*
 * Bare-metal JZ4760B 330 MHz AUX Core Neural Conv1D Coprocessor for TinyTTS.
 *
 * Runs at 0xF4000000 (zero-wait TCSM1 SRAM) using:
 *   - DMAGP1 (0x13220000) for 258-369 MB/s DDR2 <-> TCSM1 tile & weight transfers
 *   - TCSM0  (0x132B0000) for 1-cycle zero-wait weight storage (up to 14 KB)
 *   - Shared mxu_conv1d_4ch_batch_asm / mxu_conv1d_2ch_batch_asm (Base MXU 1.0 D16MAC!)
 *
 * Executes an entire 6-layer ResBlock (k=7, 33.3% of WaveformDecoder MACs)
 * asynchronously in parallel with Core 0 running ResBlocks k=3 & k=11 (66.7% of MACs)!
 */
#include <stdint.h>
#include "tiny_aux_proto.h"

/* JZ4760B DMAGP1 (DDR2 <-> TCSM1) MMIO registers */
#define DMAGP1_DHA (*(volatile uint32_t *)0x13220000U)
#define DMAGP1_DCS (*(volatile uint32_t *)0x13220004U)

#define GP_STRD(tst, frm, tdt) \
    ((((uint32_t)(tst) & 0x3FFFU) << 16) | (((uint32_t)(frm) & 3U) << 14) | ((uint32_t)(tdt) & 0x3FFFU))
#define GP_UNIT(ul, trn, num) \
    ((((uint32_t)(ul) & 1U) << 31) | (((uint32_t)(trn) & 0x7FFFU) << 16) | ((uint32_t)(num) & 0xFFFFU))

#define DESC_VA   ((volatile uint32_t *)TINY_DESC_VA)
#define XTILE_VA  ((int16_t *)TINY_XTILE_VA)
#define YTILE_VA  ((int16_t *)TINY_YTILE_VA)
#define WBUF_VA   ((int16_t *)TINY_WBUF_PA)

/* Must match src/mxu_d16.h & src/mxu_d16_mips.S layout byte-for-byte */
struct MxuConvBatchArgs {
    const int16_t *x_start;      /* +0x00 */
    const int16_t *w0;           /* +0x04 */
    const int16_t *w1;           /* +0x08 */
    const int16_t *w2;           /* +0x0C */
    const int16_t *w3;           /* +0x10 */
    int16_t       *y_start;      /* +0x14 */
    int32_t        mul[4];       /* +0x18..+0x24 */
    int32_t        bias[4];      /* +0x28..+0x34 */
    int32_t        t_count;      /* +0x38 */
    int32_t        c_in_pairs;   /* +0x3C */
    int32_t        K;            /* +0x40 */
    int32_t        dil_bytes;    /* +0x44 */
    int32_t        x_step_bytes; /* +0x48 */
    int32_t        y_step_bytes; /* +0x4C */
    int32_t        lshift;       /* +0x50 */
    int32_t        add_res;      /* +0x54 */
};

struct MxuGemm2x3Args {
    const void *x_start;      /* +0x00 */
    const void *w0;           /* +0x04 */
    const void *w1;           /* +0x08 */
    const void *w2;           /* +0x0C */
    int32_t    *y_start;      /* +0x10 */
    int32_t     t_pairs;      /* +0x14 */
    int32_t     k_blocks;     /* +0x18 */
    int32_t     x_step_bytes; /* +0x1C */
    int32_t     y_step_bytes; /* +0x20 */
};

extern void mxu_conv1d_4ch_batch_asm(const struct MxuConvBatchArgs *args);
extern void mxu_conv1d_2ch_batch_asm(const struct MxuConvBatchArgs *args);
extern void mxu_conv1d_4ch_batch_i32_asm(const struct MxuConvBatchArgs *args);
extern void mxu_gemm_2x3_q8_u6u7_asm(const struct MxuGemm2x3Args *args);

/*
 * Strict JZ4760B DMAGP1 1D transfer (DDR2 <-> TCSM1):
 *   - ALWAYS wait (DMAGP1_DCS & 4) != 0 before writing DHA/DCS
 *   - NEVER write 0x2 to DMAGP1_DCS
 *   - Perform mandatory dummy read of DMAGP1_DHA before polling ENDF
 * Note: TRN <= 16384 (15-bit max 32767, STRD 14-bit max 16383 -> split into <= 8192 B rows if needed!)
 */
static void gp1_copy_1d(uint32_t src_pa, uint32_t dst_pa, uint32_t nbytes)
{
    while (nbytes > 0) {
        uint32_t chunk = (nbytes > 8192U) ? 8192U : nbytes;
        /* Round up to 4 bytes (all buffers are 4-byte aligned) */
        uint32_t aligned = (chunk + 3U) & ~3U;
        while (!(DMAGP1_DCS & 4U)) {}
        DESC_VA[0] = src_pa;
        DESC_VA[1] = dst_pa;
        DESC_VA[2] = GP_STRD(aligned, 0U, aligned);
        DESC_VA[3] = GP_UNIT(1U, aligned, aligned);
        DMAGP1_DHA = TINY_DESC_PA;
        DMAGP1_DCS = 1U;
        (void)DMAGP1_DHA;
        while (!(DMAGP1_DCS & 4U)) {}
        src_pa += aligned;
        dst_pa += aligned;
        nbytes = (nbytes > aligned) ? (nbytes - aligned) : 0;
    }
}

static void gp1_copy_2d(uint32_t src_pa, uint32_t dst_pa,
                        uint32_t src_strd, uint32_t dst_strd,
                        uint32_t row_bytes, uint32_t rows)
{
    while (!(DMAGP1_DCS & 4U)) {}
    DESC_VA[0] = src_pa;
    DESC_VA[1] = dst_pa;
    DESC_VA[2] = GP_STRD(src_strd, 0U, dst_strd);
    DESC_VA[3] = GP_UNIT(1U, row_bytes, row_bytes * rows);
    DMAGP1_DHA = TINY_DESC_PA;
    DMAGP1_DCS = 1U;
    (void)DMAGP1_DHA;
    while (!(DMAGP1_DCS & 4U)) {}
}

static void zero_words(uint32_t *p, uint32_t nbytes)
{
    uint32_t n = nbytes >> 2;
    for (uint32_t i = 0; i < n; i++) p[i] = 0;
}

static void copy_words(uint32_t *dst, const uint32_t *src, uint32_t nbytes)
{
    uint32_t n = nbytes >> 2;
    for (uint32_t i = 0; i < n; i++) dst[i] = src[i];
}

static void run_conv_layer(const struct tiny_aux_conv_desc *L,
                           uint32_t T, uint32_t C, uint32_t K, uint32_t tile_T)
{
    /* 1. Pull weights from DDR2 -> XTILE (TCSM1), then copy into zero-wait TCSM0!
     *    (C=32, K=7 -> 14,336 B; split into two <= 8192 B pulls into XTILE -> WBUF) */
    uint32_t w_rem = L->w_bytes;
    uint32_t w_off = 0;
    while (w_rem > 0) {
        uint32_t ch = (w_rem > 8192U) ? 8192U : w_rem;
        gp1_copy_1d(L->w_ddr_pa + w_off, TINY_XTILE_PA, ch);
        copy_words((uint32_t *)((uint8_t *)WBUF_VA + w_off),
                   (const uint32_t *)XTILE_VA, ch);
        w_off += ch;
        w_rem -= ch;
    }

    const int32_t pad = L->pad;
    const int32_t dil = L->dil;
    const uint32_t row_bytes = C * 2U;
    const uint32_t w_ch_stride = K * C;

    /* 1b. Quick DMAGP1 scan of src_ddr_pa to find dynamic max(|LeakyReLU(x)|)
     *     so we pick the smallest rshift keeping max <= qmax_target (full 10-12 bit precision!) */
    int32_t mx_q = 0;
    for (uint32_t t0 = 0; t0 < T; t0 += tile_T) {
        uint32_t tc = T - t0;
        if (tc > tile_T) tc = tile_T;
        gp1_copy_1d(L->src_ddr_pa + t0 * row_bytes, TINY_XTILE_PA, tc * row_bytes);
        uint32_t elems = tc * C;
        for (uint32_t i = 0; i < elems; i++) {
            int32_t v = XTILE_VA[i];
            int32_t a = (v >= 0) ? v : ((-v * 3277) >> 15);
            if (a > mx_q) mx_q = a;
        }
    }
    int32_t rshift = 0;
    int32_t qmax = L->qmax_target;
    if (qmax < 256) qmax = 256;
    while (rshift < 10 && (mx_q >> rshift) > qmax) {
        rshift++;
    }
    const int32_t neg_sh = 15 + rshift;
    const int32_t eff_lshift = L->lshift + rshift;

    /* 2. Stream input/output tiles via DMAGP1 */
    for (uint32_t t0 = 0; t0 < T; t0 += tile_T) {
        uint32_t tc = T - t0;
        if (tc > tile_T) tc = tile_T;

        /* Compute valid source window [s_begin, s_end) for padded tile [t0 - pad, t0 + tc + pad) */
        int32_t win_start = (int32_t)t0 - pad;
        int32_t win_end   = (int32_t)(t0 + tc) + pad;
        uint32_t lead_zeros  = (win_start < 0) ? (uint32_t)(-win_start) : 0U;
        uint32_t trail_zeros = (win_end > (int32_t)T) ? (uint32_t)(win_end - (int32_t)T) : 0U;
        uint32_t src_start   = (win_start < 0) ? 0U : (uint32_t)win_start;
        uint32_t src_end     = (win_end > (int32_t)T) ? T : (uint32_t)win_end;
        uint32_t valid_rows  = (src_end > src_start) ? (src_end - src_start) : 0U;

        uint32_t lead_b  = lead_zeros * row_bytes;
        uint32_t valid_b = valid_rows * row_bytes;
        uint32_t trail_b = trail_zeros * row_bytes;

        if (lead_b > 0) {
            zero_words((uint32_t *)XTILE_VA, lead_b);
        }
        if (valid_b > 0) {
            gp1_copy_1d(L->src_ddr_pa + src_start * row_bytes,
                        TINY_XTILE_PA + lead_b, valid_b);
            /* Pure-integer LeakyReLU(0.1) + dynamic rshift in-place in 1-cycle TCSM1! */
            int16_t *xp = (int16_t *)((uint8_t *)XTILE_VA + lead_b);
            uint32_t elems = valid_rows * C;
            for (uint32_t i = 0; i < elems; i++) {
                int32_t v = xp[i];
                xp[i] = (int16_t)((v >= 0) ? (v >> rshift) : ((v * 3277) >> neg_sh));
            }
        }
        if (trail_b > 0) {
            zero_words((uint32_t *)((uint8_t *)XTILE_VA + lead_b + valid_b), trail_b);
        }

        /* If accumulating into residual (c2), pull current dst tile into YTILE */
        uint32_t out_b = tc * row_bytes;
        if (L->add_res) {
            gp1_copy_1d(L->dst_ddr_pa + t0 * row_bytes, TINY_YTILE_PA, out_b);
        }

        /* Execute Base MXU 1.0 D16MAC_AA_WW batch conv out of TCSM0 + TCSM1! */
        struct MxuConvBatchArgs args;
        args.x_start      = XTILE_VA;
        args.t_count      = (int32_t)tc;
        args.c_in_pairs   = (int32_t)(C >> 1);
        args.K            = (int32_t)K;
        args.dil_bytes    = dil * (int32_t)row_bytes;
        args.x_step_bytes = (int32_t)row_bytes;
        args.y_step_bytes = (int32_t)row_bytes;
        args.lshift       = eff_lshift;
        args.add_res      = L->add_res;

        if (C >= 4U) {
            for (uint32_t co = 0; co < C; co += 4U) {
                args.w0      = WBUF_VA + (co + 0U) * w_ch_stride;
                args.w1      = WBUF_VA + (co + 1U) * w_ch_stride;
                args.w2      = WBUF_VA + (co + 2U) * w_ch_stride;
                args.w3      = WBUF_VA + (co + 3U) * w_ch_stride;
                args.y_start = YTILE_VA + co;
                args.mul[0]  = L->mul[co + 0U];  args.mul[1]  = L->mul[co + 1U];
                args.mul[2]  = L->mul[co + 2U];  args.mul[3]  = L->mul[co + 3U];
                args.bias[0] = L->bias[co + 0U]; args.bias[1] = L->bias[co + 1U];
                args.bias[2] = L->bias[co + 2U]; args.bias[3] = L->bias[co + 3U];
                mxu_conv1d_4ch_batch_asm(&args);
            }
        } else {
            args.w0      = WBUF_VA + 0U * w_ch_stride;
            args.w1      = WBUF_VA + 1U * w_ch_stride;
            args.w2      = 0;
            args.w3      = 0;
            args.y_start = YTILE_VA;
            args.mul[0]  = L->mul[0];  args.mul[1]  = L->mul[1];
            args.bias[0] = L->bias[0]; args.bias[1] = L->bias[1];
            mxu_conv1d_2ch_batch_asm(&args);
        }

        /* Push completed output tile from TCSM1 -> DDR2 via DMAGP1 */
        gp1_copy_1d(TINY_YTILE_PA, L->dst_ddr_pa + t0 * row_bytes, out_b);
    }
}

static void run_gemm_job(const struct tiny_aux_gemm_job *G)
{
    const uint32_t T       = G->T;
    const uint32_t C_in    = G->C_in;
    const uint32_t n_co    = G->n_co;
    const uint32_t co_tile = G->co_tile;
    const uint32_t t_tile  = G->t_tile;
    const uint32_t x_row_b = C_in * 2U;
    const uint32_t y_dst_s = n_co * 4U;

    int16_t *const wtile_va = (int16_t *)GEMM_WTILE_VA;
    int16_t *const xtile_va = (int16_t *)GEMM_XTILE_VA;
    int32_t *const ytile_va = (int32_t *)GEMM_YTILE_VA;

    for (uint32_t co0 = 0; co0 < n_co; co0 += co_tile) {
        uint32_t co_cnt = n_co - co0;
        if (co_cnt > co_tile) co_cnt = co_tile;

        /* Pull weight tile [co_cnt, C_in] DIRECTLY into 1-cycle zero-wait TCSM1 (no TCSM0 AHB1 stalls!) */
        gp1_copy_1d(G->w_ddr_pa + co0 * x_row_b, GEMM_WTILE_PA, co_cnt * x_row_b);

        const uint32_t y_tile_s = co_cnt * 4U;

        /* Stream X tiles [tc, C_in] -> GEMM_XTILE, compute int32 GEMM -> GEMM_YTILE, 2D-push -> DDR2! */
        for (uint32_t t0 = 0; t0 < T; t0 += t_tile) {
            uint32_t tc = T - t0;
            if (tc > t_tile) tc = t_tile;

            gp1_copy_1d(G->x_ddr_pa + t0 * x_row_b, GEMM_XTILE_PA, tc * x_row_b);

            struct MxuConvBatchArgs args;
            args.x_start      = xtile_va;
            args.t_count      = (int32_t)tc;
            args.c_in_pairs   = (int32_t)(C_in >> 1);
            args.K            = 1;
            args.dil_bytes    = (int32_t)x_row_b;
            args.x_step_bytes = (int32_t)x_row_b;
            args.y_step_bytes = (int32_t)y_tile_s;
            args.lshift       = 0;
            args.add_res      = 0;

            for (uint32_t co = 0; co < co_cnt; co += 4U) {
                args.w0      = wtile_va + (co + 0U) * C_in;
                args.w1      = wtile_va + (co + 1U) * C_in;
                args.w2      = wtile_va + (co + 2U) * C_in;
                args.w3      = wtile_va + (co + 3U) * C_in;
                args.y_start = (int16_t *)(ytile_va + co);
                mxu_conv1d_4ch_batch_i32_asm(&args);
            }

            /* Hardware 2D strided push directly into Y_DDR[t0..t0+tc, co0..co0+co_cnt] */
            gp1_copy_2d(GEMM_YTILE_PA,
                        G->y_ddr_pa + t0 * y_dst_s + co0 * 4U,
                        y_tile_s, y_dst_s, y_tile_s, tc);
        }
    }
}

static void run_gemm_q8_job(const struct tiny_aux_gemm_job *G)
{
    const uint32_t T       = G->T;       /* always even (T_pad2) */
    const uint32_t C_in    = G->C_in;    /* multiple of 32 */
    const uint32_t n_co    = G->n_co;    /* multiple of 3 */
    const uint32_t co_tile = G->co_tile; /* multiple of 3 */
    const uint32_t t_tile  = G->t_tile;  /* even */
    const uint32_t x_row_b = C_in;       /* 1 byte/elem (HALF bandwidth of D16!) */
    const uint32_t y_dst_s = n_co * 4U;

    uint8_t *const wtile_va = (uint8_t *)GEMM_WTILE_VA;
    uint8_t *const xtile_va = (uint8_t *)GEMM_XTILE_VA;
    int32_t *const ytile_va = (int32_t *)GEMM_YTILE_VA;

    for (uint32_t co0 = 0; co0 < n_co; co0 += co_tile) {
        uint32_t co_cnt = n_co - co0;
        if (co_cnt > co_tile) co_cnt = co_tile;

        gp1_copy_1d(G->w_ddr_pa + co0 * x_row_b, GEMM_WTILE_PA, co_cnt * x_row_b);

        const uint32_t y_tile_s = co_cnt * 4U;
        for (uint32_t t0 = 0; t0 < T; t0 += t_tile) {
            uint32_t tc = T - t0;
            if (tc > t_tile) tc = t_tile;

            gp1_copy_1d(G->x_ddr_pa + t0 * x_row_b, GEMM_XTILE_PA, tc * x_row_b);

            struct MxuGemm2x3Args args;
            args.x_start      = xtile_va;
            args.t_pairs      = (int32_t)(tc >> 1);
            args.k_blocks     = (int32_t)(C_in >> 5);
            args.x_step_bytes = (int32_t)x_row_b;
            args.y_step_bytes = (int32_t)y_tile_s;

            for (uint32_t co = 0; co < co_cnt; co += 3U) {
                args.w0      = wtile_va + (co + 0U) * C_in;
                args.w1      = wtile_va + (co + 1U) * C_in;
                args.w2      = wtile_va + (co + 2U) * C_in;
                args.y_start = ytile_va + co;
                mxu_gemm_2x3_q8_u6u7_asm(&args);
            }

            gp1_copy_2d(GEMM_YTILE_PA,
                        G->y_ddr_pa + t0 * y_dst_s + co0 * 4U,
                        y_tile_s, y_dst_s, y_tile_s, tc);
        }
    }
}

void aux_main(void)
{
    volatile struct tiny_aux_sram *sram = (volatile struct tiny_aux_sram *)TINY_AUX_SRAM_PA;
    sram->magic        = TINY_AUX_MAGIC;
    sram->done_seq     = sram->submit_seq;
    sram->jobs_done    = 0;
    sram->last_err     = 0;
    sram->status_flags = 1U; /* ready */

    for (;;) {
        uint32_t sub = sram->submit_seq;
        if (sub == sram->done_seq) {
            continue;
        }
        sram->status_flags = 3U; /* ready | busy */

        if (sram->op_mode == TINY_AUX_OP_GEMM_Q8 || sram->op_mode == TINY_AUX_OP_GEMM_I32) {
            struct tiny_aux_gemm_job g;
            const volatile uint32_t *src_p = (const volatile uint32_t *)&sram->gemm;
            uint32_t *dst_p = (uint32_t *)&g;
            for (uint32_t w = 0; w < sizeof(g) / 4U; w++) dst_p[w] = src_p[w];
            if (sram->op_mode == TINY_AUX_OP_GEMM_Q8) run_gemm_q8_job(&g);
            else                                     run_gemm_job(&g);
        } else {
            uint32_t T        = sram->T;
            uint32_t C        = sram->C;
            uint32_t tile_T   = sram->tile_T;
            uint32_t n_layers = sram->n_layers;
            if (n_layers > 12U) n_layers = 12U;

            for (uint32_t li = 0; li < n_layers; li++) {
                uint32_t K = sram->layer_k[li];
                if (K == 0U) K = sram->K;
                /* Copy layer descriptor locally to avoid volatile overhead */
                struct tiny_aux_conv_desc desc;
                const volatile uint32_t *src_p = (const volatile uint32_t *)&sram->layers[li];
                uint32_t *dst_p = (uint32_t *)&desc;
                for (uint32_t w = 0; w < sizeof(desc) / 4U; w++) dst_p[w] = src_p[w];
                run_conv_layer(&desc, T, C, K, tile_T);
            }
        }

        sram->jobs_done++;
        sram->status_flags = 1U;
        __asm__ __volatile__("sync" ::: "memory");
        sram->done_seq = sub;
    }
}
