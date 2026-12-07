#ifndef _TINY_AUX_PROTO_H_
#define _TINY_AUX_PROTO_H_

#include <stdint.h>

#define TINY_AUX_MAGIC      0x544E5453U /* "TNTS" */

#define TINY_AUX_TCSM0_PA   0x132B0000U /* 16 KB TCSM0 */
#define TINY_AUX_TCSM1_VA   0xF4000000U /* 32 KB TCSM1 (AUX VA) */
#define TINY_AUX_TCSM1_PA   0x132C0000U /* 32 KB TCSM1 (DMAGP1 PA) */
#define TINY_AUX_SRAM_PA    0x132D0000U /* 12 KB SRAM */

/* Low 8 KB of TCSM1 = firmware (~4.6 KB) + stack; upper 24 KB = zero-wait DMAGP1 tile arena */
#define TINY_ARENA_OFF      0x2000U
#define TINY_ARENA_VA       (TINY_AUX_TCSM1_VA + TINY_ARENA_OFF)
#define TINY_ARENA_PA       (TINY_AUX_TCSM1_PA + TINY_ARENA_OFF)

/* Arena layout inside TCSM1 (24 KB = 0x6000 bytes):
 *   OP_RESBLOCK:
 *     +0x0000 .. +0x2FFF (12 KB): X_TILE
 *     +0x3000 .. +0x4FFF ( 8 KB): Y_TILE
 *     +0x5F00 .. +0x5FFF (256 B): DMAGP1 descriptor
 *   OP_GEMM_I32 (100% zero-wait TCSM1 — NO slow AHB1 TCSM0 weight reads!):
 *     +0x0000 .. +0x27FF (10 KB): GEMM_WTILE (up to 10,240 B weights directly in 1-cycle TCSM1!)
 *     +0x2800 .. +0x4FFF (10 KB): GEMM_XTILE (up to 10,240 B inputs directly in 1-cycle TCSM1!)
 *     +0x5000 .. +0x5EFF (3.75K): GEMM_YTILE (up to  3,840 B int32 outputs!)
 *     +0x5F00 .. +0x5FFF (256 B): DMAGP1 descriptor
 */
#define TINY_XTILE_VA       (TINY_ARENA_VA + 0x0000U)
#define TINY_XTILE_PA       (TINY_ARENA_PA + 0x0000U)
#define TINY_YTILE_VA       (TINY_ARENA_VA + 0x3000U)
#define TINY_YTILE_PA       (TINY_ARENA_PA + 0x3000U)
#define TINY_DESC_VA        (TINY_ARENA_VA + 0x5F00U)
#define TINY_DESC_PA        (TINY_ARENA_PA + 0x5F00U)

#define GEMM_WTILE_VA       (TINY_ARENA_VA + 0x0000U)
#define GEMM_WTILE_PA       (TINY_ARENA_PA + 0x0000U)
#define GEMM_XTILE_VA       (TINY_ARENA_VA + 0x2800U)
#define GEMM_XTILE_PA       (TINY_ARENA_PA + 0x2800U)
#define GEMM_YTILE_VA       (TINY_ARENA_VA + 0x5000U)
#define GEMM_YTILE_PA       (TINY_ARENA_PA + 0x5000U)

#define TINY_XTILE_MAX_B    12288U
#define TINY_YTILE_MAX_B    8192U

/* Single Conv1d layer descriptor inside a 6-layer ResBlock (k=7) */
struct tiny_aux_conv_desc {
    uint32_t w_ddr_pa;       /* Physical DDR2 addr of [C, K, C] int16 weights */
    uint32_t w_bytes;        /* C * K * C * 2 (<= 14,336 B for C=32, K=7) */
    uint32_t src_ddr_pa;     /* Physical DDR2 addr of input [T, C] int16 */
    uint32_t dst_ddr_pa;     /* Physical DDR2 addr of output/res [T, C] int16 */
    int32_t  dil;            /* 1, 3, or 5 */
    int32_t  pad;            /* (K * dil - dil) / 2 */
    int32_t  qmax_target;    /* 1024 (C=32), 2048 (C=16), 4096 (C<=8) for dynamic rshift */
    int32_t  lshift;         /* base fixed-point scale shift (for rshift=0) */
    int32_t  add_res;        /* 0 = overwrite dst, 1 = accumulate into dst */
    int32_t  mul[32];        /* per-channel Q(32 - lshift) multiplier */
    int32_t  bias[32];       /* per-channel int16 bias */
}; /* 292 bytes */

#define TINY_AUX_OP_RESBLOCK 0U
#define TINY_AUX_OP_GEMM_I32 1U
#define TINY_AUX_OP_GEMM_Q8  2U

/* TinyVoca dense GEMM job: Y[T, n_co] (int32) = X[T, C_in] (int16) @ W[n_co, C_in]^T (int16) */
struct tiny_aux_gemm_job {
    uint32_t x_ddr_pa;       /* Physical DDR2 addr of X[T, C_in] int16 */
    uint32_t w_ddr_pa;       /* Physical DDR2 addr of W[n_co, C_in] int16 */
    uint32_t y_ddr_pa;       /* Physical DDR2 addr of Y[T, n_co] int32 */
    uint32_t T;              /* sequence length */
    uint32_t C_in;           /* input channels (192 or 640, even) */
    uint32_t n_co;           /* output rows owned by AUX (multiple of 4) */
    uint32_t co_tile;        /* rows per TCSM0 weight tile (32 for C=192, 12 for C=640) */
    uint32_t t_tile;         /* frames per TCSM1 X/Y tile (32 for C=192, 8 for C=640) */
};

/* ResBlock / GEMM job descriptor (lives in 12 KB SRAM: ~3.7 KB total!) */
struct tiny_aux_sram {
    /* 64-byte /proc/jz_aux_stat telemetry & doorbell header */
    volatile uint32_t magic;        /* +0x00 = TINY_AUX_MAGIC */
    volatile uint32_t submit_seq;   /* +0x04 = Core 0 increments to launch job */
    volatile uint32_t done_seq;     /* +0x08 = AUX sets == submit_seq on completion */
    volatile uint32_t jobs_done;    /* +0x0C */
    volatile uint32_t status_flags; /* +0x10: bit0=ready, bit1=busy */
    volatile uint32_t last_err;     /* +0x14 */
    volatile uint32_t op_mode;      /* +0x18: 0 = RESBLOCK (TinyTTS), 1 = GEMM_I32 (TinyVoca) */
    volatile uint32_t pad0[9];      /* +0x1C..+0x3C */

    /* Active ResBlock job parameters (op_mode == 0) */
    uint32_t T;                     /* sequence length */
    uint32_t C;                     /* channels: 32, 16, 8, 4, or 2 */
    uint32_t K;                     /* default kernel size (overridden per layer if K_layer > 0) */
    uint32_t tile_T;                /* frames per DMAGP1 tile (128, 256, 512, 1024, 2048) */
    uint32_t n_layers;              /* 6 (k=7 alone) or 12 (k=3 + k=7 dual-block!) */
    uint32_t layer_k[12];           /* per-layer kernel size (3 or 7) */
    struct tiny_aux_conv_desc layers[12]; /* 12 * 292 = 3504 B << 12 KB SRAM! */

    /* Active GEMM job parameters (op_mode == 1) */
    struct tiny_aux_gemm_job gemm;
};

/* TCSM0 (16 KB at 0x132B0000): holds current layer's weights (up to 14,336 B)! */
#define TINY_WBUF_PA        TINY_AUX_TCSM0_PA

#endif /* _TINY_AUX_PROTO_H_ */
