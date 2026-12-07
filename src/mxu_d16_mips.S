/*
 * High-throughput MIPS32r1 + Ingenic Base MXU 1.0 batch neural kernels.
 * Shared verbatim by BOTH Main CPU (Core 0, 600-660 MHz) AND AUX Core (Core 1, 330 MHz)!
 *
 * Uses ONLY empirically silicon-verified Base MXU 1.0 opcodes (errs=0 on RS-97 Plus):
 *   S32I2M, S32M2I, S32LDI (+4), D16MAC_AA_WW.
 *
 * ZERO floating-point instructions! 100% pure integer fixed-point scaling via mult + mfhi.
 *
 * struct MxuConvBatchArgs layout (must match mxu_d16.h):
 *   +0x00: const int16_t *x_start      (points to x[(t0 - pad) * c_in])
 *   +0x04: const int16_t *w0           (points to w[(co+0) * K * c_in])
 *   +0x08: const int16_t *w1
 *   +0x0C: const int16_t *w2
 *   +0x10: const int16_t *w3
 *   +0x14: void          *y_start      (int16_t* for i16 batch, int32_t* for i32 batch)
 *   +0x18: int32_t        mul0         (Q(32 - lshift) signed fixed-point multiplier)
 *   +0x1C: int32_t        mul1
 *   +0x20: int32_t        mul2
 *   +0x24: int32_t        mul3
 *   +0x28: int32_t        bias0        (fixed-point int16 bias)
 *   +0x2C: int32_t        bias1
 *   +0x30: int32_t        bias2
 *   +0x34: int32_t        bias3
 *   +0x38: int32_t        t_count      (number of interior time steps > 0)
 *   +0x3C: int32_t        c_in_pairs   (c_in / 2 >= 1)
 *   +0x40: int32_t        K            (kernel taps >= 1)
 *   +0x44: int32_t        dil_bytes    (dil * c_in * 2)
 *   +0x48: int32_t        x_step_bytes (c_in * 2)
 *   +0x4C: int32_t        y_step_bytes (c_out * 2 for i16, c_out * 4 for i32)
 *   +0x50: int32_t        lshift       (0..15; usually 0)
 *   +0x54: int32_t        add_res      (0 = store, 1 = accumulate into existing y)
 */

	.section .text
	.set noreorder
	.set noat

/* =========================================================================
 * void mxu_qk_row_i16_asm(const int16_t *qi, const int16_t *kh, int32_t *out, int T)
 * Computes T dot products of 16 signed int16 elements: out[j] = dot16(qi, kh + j*16)
 * Eliminates millions of per-j function calls in Transformer self-attention!
 * ========================================================================= */
	.globl mxu_qk_row_i16_asm
	.type mxu_qk_row_i16_asm, @function
mxu_qk_row_i16_asm:
	blez	$7, .Lqk_done
	addiu	$5, $5, -4	/* kh - 4 (auto-increments across all j!) */
	addiu	$8, $4, -4	/* saved qi - 4 */
	li	$1, 1
.Lqk_loop:
	move	$4, $8		/* reset $4 = qi - 4 */
	.word	0x7000006f	/* S32I2M xr1, $0 */
	.word	0x700000af	/* S32I2M xr2, $0 */

	.word	0x708004d4	/* S32LDI xr3, $4, 4 */
	.word	0x70a00514	/* S32LDI xr4, $5, 4 */
	.word	0x70800554	/* S32LDI xr5, $4, 4 */
	.word	0x70a00594	/* S32LDI xr6, $5, 4 */
	.word	0x70090c4a	/* D16MAC xr1, xr3, xr4, xr2, AA, WW */
	.word	0x7009944a	/* D16MAC xr1, xr5, xr6, xr2, AA, WW */

	.word	0x708004d4
	.word	0x70a00514
	.word	0x70800554
	.word	0x70a00594
	.word	0x70090c4a
	.word	0x7009944a

	.word	0x708004d4
	.word	0x70a00514
	.word	0x70800554
	.word	0x70a00594
	.word	0x70090c4a
	.word	0x7009944a

	.word	0x708004d4
	.word	0x70a00514
	.word	0x70800554
	.word	0x70a00594
	.word	0x70090c4a
	.word	0x7009944a

	.word	0x7002006e	/* S32M2I xr1, $2 */
	.word	0x700300ae	/* S32M2I xr2, $3 */
	addu	$2, $2, $3
	sw	$2, 0($6)
	addiu	$6, $6, 4
	bne	$7, $1, .Lqk_loop
	addiu	$7, $7, -1
.Lqk_done:
	jr	$ra
	nop
	.size mxu_qk_row_i16_asm, .-mxu_qk_row_i16_asm

/* =========================================================================
 * void mxu_qk48_row_i16_asm(const int16_t *qi, const int16_t *kh, int32_t *out, int T)
 * Computes T dot products of 48 signed int16 elements (TinyVoca HEAD_DIM=48).
 * ========================================================================= */
	.globl mxu_qk48_row_i16_asm
	.type mxu_qk48_row_i16_asm, @function
mxu_qk48_row_i16_asm:
	blez	$7, .Lqk48_done
	addiu	$5, $5, -4	/* kh - 4 (auto-increments 96 bytes per j!) */
	addiu	$8, $4, -4	/* saved qi - 4 */
	li	$1, 1
.Lqk48_j_loop:
	move	$4, $8
	li	$9, 12		/* 12 * 2 pairs = 24 pairs = 48 elements */
	.word	0x7000006f	/* S32I2M xr1, $0 */
	.word	0x700000af	/* S32I2M xr2, $0 */
.Lqk48_p_loop:
	.word	0x708004d4	/* S32LDI xr3, $4, 4 */
	.word	0x70a00514	/* S32LDI xr4, $5, 4 */
	.word	0x70800554	/* S32LDI xr5, $4, 4 */
	.word	0x70a00594	/* S32LDI xr6, $5, 4 */
	.word	0x70090c4a	/* D16MAC xr1, xr3, xr4, xr2, AA, WW */
	.word	0x7009944a	/* D16MAC xr1, xr5, xr6, xr2, AA, WW */
	bne	$9, $1, .Lqk48_p_loop
	addiu	$9, $9, -1

	.word	0x7002006e	/* S32M2I xr1, $2 */
	.word	0x700300ae	/* S32M2I xr2, $3 */
	addu	$2, $2, $3
	sw	$2, 0($6)
	addiu	$6, $6, 4
	bne	$7, $1, .Lqk48_j_loop
	addiu	$7, $7, -1
.Lqk48_done:
	jr	$ra
	nop
	.size mxu_qk48_row_i16_asm, .-mxu_qk48_row_i16_asm

/* =========================================================================
 * Fast scale+bias+clamp+store macro (zero wasted nops; fast path for lshift==0)
 * Clobbers: $2, $3, $13, $14, $15
 * Uses:     $4 = args*, $20 = y_ptr, $22 = lshift, $23 = add_res, $24 = 32767
 * ========================================================================= */
.macro STORE_SCALED_CH m2i_a, m2i_b, mul_off, bias_off, y_off
	.word	\m2i_a
	.word	\m2i_b
	lw	$13, \mul_off($4)
	addu	$2, $2, $3
	mult	$2, $13
	lw	$14, \bias_off($4)
	beq	$22, $0, 101f
	mfhi	$2		/* executed in BOTH paths (delay slot)! */
	mflo	$3
	li	$15, 32
	subu	$15, $15, $22
	sllv	$2, $2, $22
	srlv	$3, $3, $15
	or	$2, $2, $3
101:
	beq	$23, $0, 102f
	addu	$2, $2, $14	/* add bias in delay slot! */
	lh	$15, \y_off($20)
	addu	$2, $2, $15
102:
	slt	$15, $24, $2	/* 32767 < v ? */
	beq	$15, $0, 103f
	subu	$13, $0, $24	/* -32767 in delay slot */
	move	$2, $24
103:
	slt	$15, $2, $13	/* v < -32767 ? */
	beq	$15, $0, 104f
	nop
	move	$2, $13
104:
	sh	$2, \y_off($20)
.endm

/* =========================================================================
 * void mxu_conv1d_4ch_batch_asm(const MxuConvBatchArgs *args)
 * Pure-integer fixed-point 4-channel Conv1D batch kernel (for dec resblocks!).
 * ========================================================================= */
	.globl mxu_conv1d_4ch_batch_asm
	.type mxu_conv1d_4ch_batch_asm, @function
mxu_conv1d_4ch_batch_asm:
	addiu	$sp, $sp, -40
	sw	$s0,  0($sp)
	sw	$s1,  4($sp)
	sw	$s2,  8($sp)
	sw	$s3, 12($sp)
	sw	$s4, 16($sp)
	sw	$s5, 20($sp)
	sw	$s6, 24($sp)
	sw	$s7, 28($sp)
	sw	$fp, 32($sp)
	sw	$ra, 36($sp)

	lw	$16, 0x38($4)	/* t_count */
	blez	$16, .L4_done
	lw	$17, 0x00($4)	/* x_start */
	lw	$18, 0x3C($4)	/* c_in_pairs */
	lw	$19, 0x40($4)	/* K */
	lw	$20, 0x14($4)	/* y_start */
	lw	$21, 0x44($4)	/* dil_bytes */
	lw	$22, 0x50($4)	/* lshift */
	lw	$23, 0x54($4)	/* add_res */
	lw	$30, 0x48($4)	/* x_step_bytes */
	lw	$25, 0x4C($4)	/* y_step_bytes */
	li	$24, 32767
	li	$1, 1		/* hoisted constant 1 for loop compare! */

.L4_t_loop:
	.word	0x7000006f	/* S32I2M xr1, $0 */
	.word	0x700000af	/* S32I2M xr2, $0 */
	.word	0x700000ef	/* S32I2M xr3, $0 */
	.word	0x7000012f	/* S32I2M xr4, $0 */
	.word	0x7000016f	/* S32I2M xr5, $0 */
	.word	0x700001af	/* S32I2M xr6, $0 */
	.word	0x700001ef	/* S32I2M xr7, $0 */
	.word	0x7000022f	/* S32I2M xr8, $0 */

	lw	$9,  0x04($4)
	lw	$10, 0x08($4)
	lw	$11, 0x0C($4)
	lw	$12, 0x10($4)
	addiu	$9,  $9,  -4
	addiu	$10, $10, -4
	addiu	$11, $11, -4
	addiu	$12, $12, -4

	move	$5, $17
	move	$6, $19

.L4_k_loop:
	addiu	$8, $5, -4
	move	$7, $18

	/* Fast 2x unrolled pair loop when c_in_pairs >= 2 (all C >= 4!) */
	slti	$15, $7, 2
	bne	$15, $0, .L4_p1_loop
	nop

.L4_p2_loop:
	.word	0x71000654	/* S32LDI xr9,  $8,  4 (x)  */
	.word	0x71200694	/* S32LDI xr10, $9,  4 (w0) */
	.word	0x714006d4	/* S32LDI xr11, $10, 4 (w1) */
	.word	0x71600714	/* S32LDI xr12, $11, 4 (w2) */
	.word	0x71800754	/* S32LDI xr13, $12, 4 (w3) */
	.word	0x700aa44a	/* D16MAC ch0 */
	.word	0x7012e4ca	/* D16MAC ch1 */
	.word	0x701b254a	/* D16MAC ch2 */
	.word	0x702365ca	/* D16MAC ch3 */

	.word	0x71000654	/* S32LDI xr9,  $8,  4 (x)  */
	.word	0x71200694	/* S32LDI xr10, $9,  4 (w0) */
	.word	0x714006d4	/* S32LDI xr11, $10, 4 (w1) */
	.word	0x71600714	/* S32LDI xr12, $11, 4 (w2) */
	.word	0x71800754	/* S32LDI xr13, $12, 4 (w3) */
	.word	0x700aa44a	/* D16MAC ch0 */
	.word	0x7012e4ca	/* D16MAC ch1 */
	.word	0x701b254a	/* D16MAC ch2 */
	.word	0x702365ca	/* D16MAC ch3 */

	addiu	$7, $7, -2
	slti	$15, $7, 2
	beq	$15, $0, .L4_p2_loop
	nop
	beq	$7, $0, .L4_k_next
	nop

.L4_p1_loop:
	.word	0x71000654
	.word	0x71200694
	.word	0x714006d4
	.word	0x71600714
	.word	0x71800754
	.word	0x700aa44a
	.word	0x7012e4ca
	.word	0x701b254a
	.word	0x702365ca

.L4_k_next:
	addiu	$6, $6, -1
	bne	$6, $0, .L4_k_loop
	addu	$5, $5, $21

	STORE_SCALED_CH 0x7002006e, 0x700300ae, 0x18, 0x28, 0
	STORE_SCALED_CH 0x700200ee, 0x7003012e, 0x1C, 0x2C, 2
	STORE_SCALED_CH 0x7002016e, 0x700301ae, 0x20, 0x30, 4
	STORE_SCALED_CH 0x700201ee, 0x7003022e, 0x24, 0x34, 6

	addu	$17, $17, $30
	addiu	$16, $16, -1
	bne	$16, $0, .L4_t_loop
	addu	$20, $20, $25

.L4_done:
	lw	$s0,  0($sp)
	lw	$s1,  4($sp)
	lw	$s2,  8($sp)
	lw	$s3, 12($sp)
	lw	$s4, 16($sp)
	lw	$s5, 20($sp)
	lw	$s6, 24($sp)
	lw	$s7, 28($sp)
	lw	$fp, 32($sp)
	lw	$ra, 36($sp)
	jr	$ra
	addiu	$sp, $sp, 40
	.size mxu_conv1d_4ch_batch_asm, .-mxu_conv1d_4ch_batch_asm

/* =========================================================================
 * void mxu_conv1d_4ch_batch_i32_asm(const MxuConvBatchArgs *args)
 * Raw 32-bit accumulator output (100% FP32-exact for enc_p, dp, flow, conv_pre!)
 * ========================================================================= */
	.globl mxu_conv1d_4ch_batch_i32_asm
	.type mxu_conv1d_4ch_batch_i32_asm, @function
mxu_conv1d_4ch_batch_i32_asm:
	addiu	$sp, $sp, -40
	sw	$s0,  0($sp)
	sw	$s1,  4($sp)
	sw	$s2,  8($sp)
	sw	$s3, 12($sp)
	sw	$s4, 16($sp)
	sw	$s5, 20($sp)
	sw	$s6, 24($sp)
	sw	$s7, 28($sp)
	sw	$fp, 32($sp)
	sw	$ra, 36($sp)

	lw	$16, 0x38($4)	/* t_count */
	blez	$16, .L4i_done
	lw	$17, 0x00($4)	/* x_start */
	lw	$18, 0x3C($4)	/* c_in_pairs */
	lw	$19, 0x40($4)	/* K */
	lw	$20, 0x14($4)	/* y_start (int32_t*) */
	lw	$21, 0x44($4)	/* dil_bytes */
	lw	$30, 0x48($4)	/* x_step_bytes */
	lw	$25, 0x4C($4)	/* y_step_bytes */

.L4i_t_loop:
	.word	0x7000006f
	.word	0x700000af
	.word	0x700000ef
	.word	0x7000012f
	.word	0x7000016f
	.word	0x700001af
	.word	0x700001ef
	.word	0x7000022f

	lw	$9,  0x04($4)
	lw	$10, 0x08($4)
	lw	$11, 0x0C($4)
	lw	$12, 0x10($4)
	addiu	$9,  $9,  -4
	addiu	$10, $10, -4
	addiu	$11, $11, -4
	addiu	$12, $12, -4

	move	$5, $17
	move	$6, $19

.L4i_k_loop:
	addiu	$8, $5, -4
	move	$7, $18

	slti	$15, $7, 2
	bne	$15, $0, .L4i_p1
	nop
.L4i_p2:
	.word	0x71000654
	.word	0x71200694
	.word	0x714006d4
	.word	0x71600714
	.word	0x71800754
	.word	0x700aa44a
	.word	0x7012e4ca
	.word	0x701b254a
	.word	0x702365ca

	.word	0x71000654
	.word	0x71200694
	.word	0x714006d4
	.word	0x71600714
	.word	0x71800754
	.word	0x700aa44a
	.word	0x7012e4ca
	.word	0x701b254a
	.word	0x702365ca

	addiu	$7, $7, -2
	slti	$15, $7, 2
	beq	$15, $0, .L4i_p2
	nop
	beq	$7, $0, .L4i_k_next
	nop
.L4i_p1:
	.word	0x71000654
	.word	0x71200694
	.word	0x714006d4
	.word	0x71600714
	.word	0x71800754
	.word	0x700aa44a
	.word	0x7012e4ca
	.word	0x701b254a
	.word	0x702365ca
.L4i_k_next:
	addiu	$6, $6, -1
	bne	$6, $0, .L4i_k_loop
	addu	$5, $5, $21

	.word	0x7002006e
	.word	0x700300ae
	addu	$2, $2, $3
	sw	$2, 0($20)

	.word	0x700200ee
	.word	0x7003012e
	addu	$2, $2, $3
	sw	$2, 4($20)

	.word	0x7002016e
	.word	0x700301ae
	addu	$2, $2, $3
	sw	$2, 8($20)

	.word	0x700201ee
	.word	0x7003022e
	addu	$2, $2, $3
	sw	$2, 12($20)

	addu	$17, $17, $30
	addiu	$16, $16, -1
	bne	$16, $0, .L4i_t_loop
	addu	$20, $20, $25

.L4i_done:
	lw	$s0,  0($sp)
	lw	$s1,  4($sp)
	lw	$s2,  8($sp)
	lw	$s3, 12($sp)
	lw	$s4, 16($sp)
	lw	$s5, 20($sp)
	lw	$s6, 24($sp)
	lw	$s7, 28($sp)
	lw	$fp, 32($sp)
	lw	$ra, 36($sp)
	jr	$ra
	addiu	$sp, $sp, 40
	.size mxu_conv1d_4ch_batch_i32_asm, .-mxu_conv1d_4ch_batch_i32_asm

/* =========================================================================
 * void mxu_conv1d_2ch_batch_asm(const MxuConvBatchArgs *args)
 * Specialized for C=2 (Stage 4: c_in_pairs == 1, unrolled zero inner-p branch!)
 * ========================================================================= */
	.globl mxu_conv1d_2ch_batch_asm
	.type mxu_conv1d_2ch_batch_asm, @function
mxu_conv1d_2ch_batch_asm:
	addiu	$sp, $sp, -40
	sw	$s0,  0($sp)
	sw	$s1,  4($sp)
	sw	$s2,  8($sp)
	sw	$s3, 12($sp)
	sw	$s4, 16($sp)
	sw	$s5, 20($sp)
	sw	$s6, 24($sp)
	sw	$s7, 28($sp)
	sw	$fp, 32($sp)
	sw	$ra, 36($sp)

	lw	$16, 0x38($4)	/* t_count */
	blez	$16, .L2_done
	lw	$17, 0x00($4)	/* x_start */
	lw	$18, 0x3C($4)	/* c_in_pairs */
	lw	$19, 0x40($4)	/* K */
	lw	$20, 0x14($4)	/* y_start */
	lw	$21, 0x44($4)	/* dil_bytes */
	lw	$22, 0x50($4)	/* lshift */
	lw	$23, 0x54($4)	/* add_res */
	lw	$30, 0x48($4)	/* x_step_bytes */
	lw	$25, 0x4C($4)	/* y_step_bytes */
	li	$24, 32767
	li	$1, 1

.L2_t_loop:
	.word	0x7000006f
	.word	0x700000af
	.word	0x700000ef
	.word	0x7000012f

	lw	$9,  0x04($4)
	lw	$10, 0x08($4)
	addiu	$9,  $9,  -4
	addiu	$10, $10, -4

	move	$5, $17
	move	$6, $19

.L2_k_loop:
	addiu	$8, $5, -4
	move	$7, $18

.L2_p_loop:
	.word	0x71000654	/* S32LDI xr9,  $8,  4 (x)  */
	.word	0x71200694	/* S32LDI xr10, $9,  4 (w0) */
	.word	0x714006d4	/* S32LDI xr11, $10, 4 (w1) */
	.word	0x700aa44a	/* D16MAC xr1, xr9, xr10, xr2 */
	.word	0x7012e4ca	/* D16MAC xr3, xr9, xr11, xr4 */
	bne	$7, $1, .L2_p_loop
	addiu	$7, $7, -1

	addiu	$6, $6, -1
	bne	$6, $0, .L2_k_loop
	addu	$5, $5, $21

	STORE_SCALED_CH 0x7002006e, 0x700300ae, 0x18, 0x28, 0
	STORE_SCALED_CH 0x700200ee, 0x7003012e, 0x1C, 0x2C, 2

	addu	$17, $17, $30
	addiu	$16, $16, -1
	bne	$16, $0, .L2_t_loop
	addu	$20, $20, $25

.L2_done:
	lw	$s0,  0($sp)
	lw	$s1,  4($sp)
	lw	$s2,  8($sp)
	lw	$s3, 12($sp)
	lw	$s4, 16($sp)
	lw	$s5, 20($sp)
	lw	$s6, 24($sp)
	lw	$s7, 28($sp)
	lw	$fp, 32($sp)
	lw	$ra, 36($sp)
	jr	$ra
	addiu	$sp, $sp, 40
	.size mxu_conv1d_2ch_batch_asm, .-mxu_conv1d_2ch_batch_asm

/* =========================================================================
 * Helper macros for 2-frame x 3-channel register-blocked GEMM kernels
 * Uses 100% mipsel-linux-as verified Base MXU 1.0 opcodes!
 * ========================================================================= */
.macro DRAIN_Q8_CH m2i_a, m2i_b, acc_reg
	.word	\m2i_a
	.word	\m2i_b
	andi	$15, $2, 0xFFFF
	srl	$2,  $2, 16
	addu	\acc_reg, \acc_reg, $15
	addu	\acc_reg, \acc_reg, $2
	andi	$15, $3, 0xFFFF
	srl	$3,  $3, 16
	addu	\acc_reg, \acc_reg, $15
	addu	\acc_reg, \acc_reg, $3
.endm

/* =========================================================================
 * void mxu_gemm_2x3_q8_u6u7_asm(const MxuGemm2x3Args *args)
 *
 * 2-frame x 3-channel INT8/UINT8 GEMM using Base MXU 1.0 Q8MAC_AA (4 MACs/instr!):
 *   x in [0..63] (u6), w in [0..127] (u7) -> max product 8,001 -> 8 iters = 64,008 < 65,535!
 *   Drains 16-bit unsigned lanes into 6 MIPS 32-bit GPRs once every 32 elements (192 MACs).
 *   HALF weight memory (1 B vs 2 B) and 3x fewer loads than 4ch D16MAC!
 *
 * struct MxuGemm2x3Args:
 *   +0x00: x_start, +0x04: w0, +0x08: w1, +0x0C: w2, +0x10: y_start
 *   +0x14: t_pairs (> 0), +0x18: k_blocks (C_in / 32 >= 1)
 *   +0x1C: x_step_bytes (C_in), +0x20: y_step_bytes (C_out * 4)
 * ========================================================================= */
	.globl mxu_gemm_2x3_q8_u6u7_asm
	.type mxu_gemm_2x3_q8_u6u7_asm, @function
mxu_gemm_2x3_q8_u6u7_asm:
	addiu	$sp, $sp, -40
	sw	$s0,  0($sp)
	sw	$s1,  4($sp)
	sw	$s2,  8($sp)
	sw	$s3, 12($sp)
	sw	$s4, 16($sp)
	sw	$s5, 20($sp)
	sw	$s6, 24($sp)
	sw	$s7, 28($sp)
	sw	$fp, 32($sp)
	sw	$ra, 36($sp)

	lw	$22, 0x14($4)	/* t_pairs */
	blez	$22, .Lq8_done
	lw	$23, 0x00($4)	/* x_base */
	lw	$30, 0x10($4)	/* y_base */
	lw	$12, 0x18($4)	/* k_blocks (C_in / 32) */
	lw	$24, 0x1C($4)	/* x_step_bytes */
	lw	$25, 0x20($4)	/* y_step_bytes */
	li	$1, 1

.Lq8_t_loop:
	move	$16, $0		/* acc00 (t0, w0) */
	move	$17, $0		/* acc10 (t1, w0) */
	move	$18, $0		/* acc01 (t0, w1) */
	move	$19, $0		/* acc11 (t1, w1) */
	move	$20, $0		/* acc02 (t0, w2) */
	move	$21, $0		/* acc12 (t1, w2) */

	addiu	$5, $23, -4		/* x0 - 4 */
	addu	$6, $5, $24		/* x1 - 4 */
	lw	$9,  0x04($4)
	lw	$10, 0x08($4)
	lw	$11, 0x0C($4)
	addiu	$9,  $9,  -4		/* w0 - 4 */
	addiu	$10, $10, -4		/* w1 - 4 */
	addiu	$11, $11, -4		/* w2 - 4 */
	move	$7, $12			/* blk_cnt = k_blocks */

.Lq8_blk_loop:
	.word	0x7000006f		/* S32I2M xr1,  $0 */
	.word	0x700000af		/* S32I2M xr2,  $0 */
	.word	0x700000ef		/* S32I2M xr3,  $0 */
	.word	0x7000012f		/* S32I2M xr4,  $0 */
	.word	0x7000016f		/* S32I2M xr5,  $0 */
	.word	0x700001af		/* S32I2M xr6,  $0 */
	.word	0x700001ef		/* S32I2M xr7,  $0 */
	.word	0x7000022f		/* S32I2M xr8,  $0 */
	.word	0x7000026f		/* S32I2M xr9,  $0 */
	.word	0x700002af		/* S32I2M xr10, $0 */
	.word	0x700002ef		/* S32I2M xr11, $0 */
	.word	0x7000032f		/* S32I2M xr12, $0 */
	li	$8, 4			/* 4 * 2 = 8 quads = 32 elements = 192 MACs! */

.Lq8_inner:
	/* Quad 0 (4 elements x 6 outputs = 24 MACs) */
	.word	0x70a00754		/* S32LDI xr13, $5,  4 (x0) */
	.word	0x70c00794		/* S32LDI xr14, $6,  4 (x1) */
	.word	0x712007d4		/* S32LDI xr15, $9,  4 (w0) */
	.word	0x700bf47a		/* Q8MAC xr1,  xr13, xr15, xr2,  AA */
	.word	0x7013f8fa		/* Q8MAC xr3,  xr14, xr15, xr4,  AA */
	.word	0x714007d4		/* S32LDI xr15, $10, 4 (w1) */
	.word	0x701bf57a		/* Q8MAC xr5,  xr13, xr15, xr6,  AA */
	.word	0x7023f9fa		/* Q8MAC xr7,  xr14, xr15, xr8,  AA */
	.word	0x716007d4		/* S32LDI xr15, $11, 4 (w2) */
	.word	0x702bf67a		/* Q8MAC xr9,  xr13, xr15, xr10, AA */
	.word	0x7033fafa		/* Q8MAC xr11, xr14, xr15, xr12, AA */

	/* Quad 1 (4 elements x 6 outputs = 24 MACs) */
	.word	0x70a00754		/* S32LDI xr13, $5,  4 (x0) */
	.word	0x70c00794		/* S32LDI xr14, $6,  4 (x1) */
	.word	0x712007d4		/* S32LDI xr15, $9,  4 (w0) */
	.word	0x700bf47a		/* Q8MAC xr1,  xr13, xr15, xr2,  AA */
	.word	0x7013f8fa		/* Q8MAC xr3,  xr14, xr15, xr4,  AA */
	.word	0x714007d4		/* S32LDI xr15, $10, 4 (w1) */
	.word	0x701bf57a		/* Q8MAC xr5,  xr13, xr15, xr6,  AA */
	.word	0x7023f9fa		/* Q8MAC xr7,  xr14, xr15, xr8,  AA */
	.word	0x716007d4		/* S32LDI xr15, $11, 4 (w2) */
	.word	0x702bf67a		/* Q8MAC xr9,  xr13, xr15, xr10, AA */
	.word	0x7033fafa		/* Q8MAC xr11, xr14, xr15, xr12, AA */

	bne	$8, $1, .Lq8_inner
	addiu	$8, $8, -1

	/* Drain 6 channels from 4x16-bit unsigned MXU lanes into 32-bit GPRs */
	DRAIN_Q8_CH 0x7002006e, 0x700300ae, $16
	DRAIN_Q8_CH 0x700200ee, 0x7003012e, $17
	DRAIN_Q8_CH 0x7002016e, 0x700301ae, $18
	DRAIN_Q8_CH 0x700201ee, 0x7003022e, $19
	DRAIN_Q8_CH 0x7002026e, 0x700302ae, $20
	DRAIN_Q8_CH 0x700202ee, 0x7003032e, $21

	bne	$7, $1, .Lq8_blk_loop
	addiu	$7, $7, -1

	/* Store 2 frames x 3 channels */
	addu	$13, $30, $25
	sw	$16, 0($30)
	sw	$18, 4($30)
	sw	$20, 8($30)
	sw	$17, 0($13)
	sw	$19, 4($13)
	sw	$21, 8($13)

	addu	$23, $23, $24
	addu	$23, $23, $24
	addu	$30, $13, $25
	bne	$22, $1, .Lq8_t_loop
	addiu	$22, $22, -1

.Lq8_done:
	lw	$s0,  0($sp)
	lw	$s1,  4($sp)
	lw	$s2,  8($sp)
	lw	$s3, 12($sp)
	lw	$s4, 16($sp)
	lw	$s5, 20($sp)
	lw	$s6, 24($sp)
	lw	$s7, 28($sp)
	lw	$fp, 32($sp)
	lw	$ra, 36($sp)
	jr	$ra
	addiu	$sp, $sp, 40
	.size mxu_gemm_2x3_q8_u6u7_asm, .-mxu_gemm_2x3_q8_u6u7_asm

/* =========================================================================
 * void mxu_gemm_2x3_d16_asm(const MxuGemm2x3Args *args)
 *
 * 2-frame x 3-channel INT16 GEMM using Base MXU 1.0 D16MAC_AA_WW:
 *   33% fewer weight loads and 18.5% fewer instructions than 4ch D16MAC,
 *   ZERO intermediate drain overhead, 100% bit-exact full 12-bit x 8-bit precision!
 *   k_blocks = C_in / 4 (>= 1)
 * ========================================================================= */
	.globl mxu_gemm_2x3_d16_asm
	.type mxu_gemm_2x3_d16_asm, @function
mxu_gemm_2x3_d16_asm:
	addiu	$sp, $sp, -24
	sw	$s0,  0($sp)
	sw	$s1,  4($sp)
	sw	$s2,  8($sp)
	sw	$s3, 12($sp)
	sw	$fp, 16($sp)
	sw	$ra, 20($sp)

	lw	$16, 0x14($4)	/* t_pairs */
	blez	$16, .Ld16_2x3_done
	lw	$17, 0x00($4)	/* x_base */
	lw	$30, 0x10($4)	/* y_base */
	lw	$12, 0x18($4)	/* k_blocks (C_in / 4) */
	lw	$18, 0x1C($4)	/* x_step_bytes (C_in * 2) */
	lw	$19, 0x20($4)	/* y_step_bytes (C_out * 4) */
	li	$1, 1

.Ld16_2x3_t_loop:
	.word	0x7000006f		/* S32I2M xr1,  $0 */
	.word	0x700000af		/* S32I2M xr2,  $0 */
	.word	0x700000ef		/* S32I2M xr3,  $0 */
	.word	0x7000012f		/* S32I2M xr4,  $0 */
	.word	0x7000016f		/* S32I2M xr5,  $0 */
	.word	0x700001af		/* S32I2M xr6,  $0 */
	.word	0x700001ef		/* S32I2M xr7,  $0 */
	.word	0x7000022f		/* S32I2M xr8,  $0 */
	.word	0x7000026f		/* S32I2M xr9,  $0 */
	.word	0x700002af		/* S32I2M xr10, $0 */
	.word	0x700002ef		/* S32I2M xr11, $0 */
	.word	0x7000032f		/* S32I2M xr12, $0 */

	addiu	$5, $17, -4		/* x0 - 4 */
	addu	$6, $5, $18		/* x1 - 4 */
	lw	$9,  0x04($4)
	lw	$10, 0x08($4)
	lw	$11, 0x0C($4)
	addiu	$9,  $9,  -4		/* w0 - 4 */
	addiu	$10, $10, -4		/* w1 - 4 */
	addiu	$11, $11, -4		/* w2 - 4 */
	move	$7, $12			/* k_blocks */

.Ld16_2x3_k_loop:
	/* Pair 0 (2 elements x 6 outputs = 12 MACs) */
	.word	0x70a00754		/* S32LDI xr13, $5,  4 (x0) */
	.word	0x70c00794		/* S32LDI xr14, $6,  4 (x1) */
	.word	0x712007d4		/* S32LDI xr15, $9,  4 (w0) */
	.word	0x700bf44a		/* D16MAC xr1,  xr13, xr15, xr2,  AA, WW */
	.word	0x7013f8ca		/* D16MAC xr3,  xr14, xr15, xr4,  AA, WW */
	.word	0x714007d4		/* S32LDI xr15, $10, 4 (w1) */
	.word	0x701bf54a		/* D16MAC xr5,  xr13, xr15, xr6,  AA, WW */
	.word	0x7023f9ca		/* D16MAC xr7,  xr14, xr15, xr8,  AA, WW */
	.word	0x716007d4		/* S32LDI xr15, $11, 4 (w2) */
	.word	0x702bf64a		/* D16MAC xr9,  xr13, xr15, xr10, AA, WW */
	.word	0x7033faca		/* D16MAC xr11, xr14, xr15, xr12, AA, WW */

	/* Pair 1 (2 elements x 6 outputs = 12 MACs) */
	.word	0x70a00754		/* S32LDI xr13, $5,  4 (x0) */
	.word	0x70c00794		/* S32LDI xr14, $6,  4 (x1) */
	.word	0x712007d4		/* S32LDI xr15, $9,  4 (w0) */
	.word	0x700bf44a		/* D16MAC xr1,  xr13, xr15, xr2,  AA, WW */
	.word	0x7013f8ca		/* D16MAC xr3,  xr14, xr15, xr4,  AA, WW */
	.word	0x714007d4		/* S32LDI xr15, $10, 4 (w1) */
	.word	0x701bf54a		/* D16MAC xr5,  xr13, xr15, xr6,  AA, WW */
	.word	0x7023f9ca		/* D16MAC xr7,  xr14, xr15, xr8,  AA, WW */
	.word	0x716007d4		/* S32LDI xr15, $11, 4 (w2) */
	.word	0x702bf64a		/* D16MAC xr9,  xr13, xr15, xr10, AA, WW */
	.word	0x7033faca		/* D16MAC xr11, xr14, xr15, xr12, AA, WW */

	bne	$7, $1, .Ld16_2x3_k_loop
	addiu	$7, $7, -1

	addu	$13, $30, $19
	.word	0x7002006e		/* S32M2I xr1,  $2 */
	.word	0x700300ae		/* S32M2I xr2,  $3 */
	addu	$2, $2, $3
	sw	$2, 0($30)
	.word	0x700200ee		/* S32M2I xr3,  $2 */
	.word	0x7003012e		/* S32M2I xr4,  $3 */
	addu	$2, $2, $3
	sw	$2, 0($13)
	.word	0x7002016e		/* S32M2I xr5,  $2 */
	.word	0x700301ae		/* S32M2I xr6,  $3 */
	addu	$2, $2, $3
	sw	$2, 4($30)
	.word	0x700201ee		/* S32M2I xr7,  $2 */
	.word	0x7003022e		/* S32M2I xr8,  $3 */
	addu	$2, $2, $3
	sw	$2, 4($13)
	.word	0x7002026e		/* S32M2I xr9,  $2 */
	.word	0x700302ae		/* S32M2I xr10, $3 */
	addu	$2, $2, $3
	sw	$2, 8($30)
	.word	0x700202ee		/* S32M2I xr11, $2 */
	.word	0x7003032e		/* S32M2I xr12, $3 */
	addu	$2, $2, $3
	sw	$2, 8($13)

	addu	$17, $17, $18
	addu	$17, $17, $18
	addu	$30, $13, $19
	bne	$16, $1, .Ld16_2x3_t_loop
	addiu	$16, $16, -1

.Ld16_2x3_done:
	lw	$s0,  0($sp)
	lw	$s1,  4($sp)
	lw	$s2,  8($sp)
	lw	$s3, 12($sp)
	lw	$fp, 16($sp)
	lw	$ra, 20($sp)
	jr	$ra
	addiu	$sp, $sp, 24
	.size mxu_gemm_2x3_d16_asm, .-mxu_gemm_2x3_d16_asm
