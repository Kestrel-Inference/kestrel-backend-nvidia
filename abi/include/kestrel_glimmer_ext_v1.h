#ifndef KESTREL_GLIMMER_EXT_V1_H
#define KESTREL_GLIMMER_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Muse-Glimmer model-specific backend extension contract v1.
 *
 * Query this vtable from KestrelBackendApi.query_extension with
 * KESTREL_GLIMMER_EXT_NAME and KESTREL_GLIMMER_EXT_VERSION. The returned
 * KestrelExtensionInfo.vtable points at a matching table valid for the plugin
 * lifetime; callers validate the returned version and struct_size first.
 *
 * The extension owns three Glimmer-specific operations:
 *   - logit_softcap: fused final-logit softcapping so the model never needs a
 *     host D2H/H2D roundtrip for the vocabulary-sized logits tensor;
 *   - kv_write_quant: quantizes K/V rows into a raw UINT8 block pool;
 *   - paged_attention_quant: paged causal (sliding-window or full) GQA
 *     attention reading the quantized KV rows and dequantizing on the fly.
 *
 * All tensor views are dense row-major and belong to the same live context as
 * the call. Compute dtype is the dtype of the dense activation views
 * (F32/F16/BF16); scalar parameters and intermediate math are FP32 (CPU
 * reference accumulates dots/softmax/output sums in FP64). Optional tensor
 * views are absent when buffer == NULL. Outputs must not alias inputs unless a
 * struct comment explicitly allows it. Flags bits not documented for a struct
 * return KESTREL_ERR_INVALID_ARG. Invalid arguments, dtypes, shapes, ranges,
 * block ids, slots or aliases return KESTREL_ERR_INVALID_ARG; unsupported
 * compute dtypes return KESTREL_ERR_UNSUPPORTED.
 */

#define KESTREL_GLIMMER_EXT_NAME "glimmer.ops"
#define KESTREL_GLIMMER_EXT_VERSION 1u
#define KESTREL_GLIMMER_EXT_V1_SIZE 32u

/* KV row quantization kinds (quant_kind fields below). 0 is invalid. */
#define KESTREL_GLIMMER_KV_QUANT_INT8 1u
#define KESTREL_GLIMMER_KV_QUANT_FP8 2u
#define KESTREL_GLIMMER_KV_QUANT_W4 3u

/* paged_attention_quant flags: causal attention is required. */
#define KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL (1u << 0)

/*
 * Fused final-logit softcap. flags must be 0.
 *
 * input:      [T, V] compute dtype
 * out:        [T, V] compute dtype; must not overlap input
 * cap:        finite and > 0
 * multiplier: finite
 * V > 0. T == 0 succeeds after validation.
 *
 * Semantics: for every element x (widened to FP32),
 *   out = cast(cap * tanh(x * multiplier / cap))
 * evaluated with FP32 math (the CPU reference computes tanh in FP64 and casts
 * the result to FP32 before the compute-dtype store).
 */
typedef struct KestrelGlimmerLogitSoftcapArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView out;
    float cap;
    float multiplier;
} KestrelGlimmerLogitSoftcapArgs;

/*
 * Quantized KV cache write. flags must be 0.
 *
 * k, v:          [T, num_kv_heads, head_dim] compute dtype (F32/F16/BF16)
 * k_cache, v_cache: UINT8 rank-1 raw quantized storage; total bytes must equal
 *                num_blocks * block_size * num_kv_heads * row_bytes
 * slot_mapping:  [T] INT32 token slot indices; every slot must be in
 *                [0, num_blocks * block_size) (negative slots are rejected)
 * num_tokens = T (may be 0), num_blocks > 0, block_size > 0,
 * num_kv_heads > 0, head_dim > 0 and divisible by 32,
 * quant_kind in {KESTREL_GLIMMER_KV_QUANT_INT8, _FP8, _W4}.
 * k_cache/v_cache must not overlap each other or any input view.
 * T == 0 succeeds after validation.
 *
 * Canonical quantized row layout (per token slot and KV head):
 *   groups = head_dim / 32
 *   data_bytes = head_dim        for INT8 and FP8
 *   data_bytes = head_dim / 2    for W4
 *   row_bytes = groups * 2 + data_bytes
 * A row stores `groups` little-endian FP16 scale values followed by the
 * quantized data bytes:
 *   [scale_0 .. scale_{groups-1}: 2 bytes each][data bytes]
 *
 * For each 32-element group g (elements x[0..32] widened to FP32):
 *   amax = max_d |x[d]|
 *   qmax = 127 (INT8), 448 (FP8), 7 (W4)
 *   scale_bits = IEEE-FP16 round-to-nearest-even encoding of amax / qmax
 *                (0 when amax == 0)
 *   scale = f16_to_f32(scale_bits)
 *   if scale == 0 all codes in the group are 0; otherwise:
 *     INT8: code = clamp(round_ties_even(x[d] / scale), -127, 127)
 *           stored as a signed two's-complement byte
 *     FP8:  code = E4M3 encode of x[d] / scale (round-to-nearest-even,
 *           magnitude clamped to 448, byte is the raw E4M3 encoding)
 *     W4:   code = clamp(round_ties_even(x[d] / scale), -8, 7)
 *           signed 4-bit two's-complement value; element index 2*j goes in
 *           the low nibble and 2*j+1 in the high nibble of byte j
 * The FP16-rounded scale is used both for encoding and decoding.
 *
 * Cache linear layout: token slot s = block_id * block_size + slot_in_block,
 * row index = s * num_kv_heads + head, byte offset = row index * row_bytes.
 * Dequantized element values:
 *   INT8: (int8_t)byte * scale
 *   FP8:  e4m3_decode(byte) * scale
 *   W4:   sign_extend_4bit(nibble) * scale
 * Both K and V use the same layout and quant_kind.
 */
typedef struct KestrelGlimmerKvWriteQuantArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView k;
    KestrelTensorView v;
    KestrelTensorView k_cache;
    KestrelTensorView v_cache;
    KestrelTensorView slot_mapping;
    uint32_t num_tokens;
    uint32_t num_blocks;
    uint32_t block_size;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t quant_kind;
} KestrelGlimmerKvWriteQuantArgs;

/*
 * Paged quantized-KV attention. flags must equal
 * KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL (causal attention is required; any
 * other flag bits or a missing causal bit return KESTREL_ERR_INVALID_ARG).
 *
 * q:          [T, num_q_heads, head_dim] compute dtype
 * k_cache, v_cache: UINT8 rank-1 raw quantized storage; total bytes must equal
 *             num_blocks * block_size * num_kv_heads * row_bytes (same row
 *             layout as kv_write_quant, with the same quant_kind)
 * out:        [T, num_q_heads, head_dim] compute dtype; must not overlap q,
 *             k_cache, v_cache, block_table, seq_lens or query_lens
 * block_table: [num_seqs, max_blocks] INT32 row-major physical block ids
 * seq_lens:   [num_seqs] UINT32 total KV length per sequence (> 0 for decode;
 *             <= max_blocks * block_size)
 * query_lens: optional [num_seqs] UINT32 query token count per sequence.
 *             Absent when buffer == NULL: decode mode, where num_tokens must
 *             equal num_seqs and every token maps to its sequence with
 *             abs_pos = seq_len - 1. Present: packed prefill mode, where
 *             sum(query_lens) == num_tokens, every query_len <= seq_len, tokens
 *             are packed in sequence order and token offset o of sequence s has
 *             abs_pos = seq_len - query_len + o.
 * softmax_scale: finite FP32 attention scale
 * sliding_window: INT32; <= 0 disables the window, > 0 limits causal keys to
 *             positions max(0, abs_pos + 1 - sliding_window) ..= abs_pos
 * num_q_heads > 0, num_kv_heads > 0, num_q_heads divisible by num_kv_heads,
 * head_dim > 0 divisible by 32, block_size > 0, num_blocks > 0,
 * quant_kind in {INT8, FP8, W4}. Non-causal attention is not supported.
 * Every block id referenced by positions 0..seq_len must be in
 * [0, num_blocks); unused trailing block_table columns are ignored.
 * k_cache and v_cache must not overlap each other. T == 0 succeeds after
 * validation.
 *
 * Semantics: grouped GQA with group = num_q_heads / num_kv_heads, kv head =
 * q head / group. For each query token at absolute position p:
 *   lower = sliding_window > 0 ? max(0, p + 1 - sliding_window) : 0
 *   upper = p + 1
 *   keys/values are dequantized from the cache row addressed through
 *   block_table[seq_row + position / block_size] (bit-identical to the row
 *   layout above); scores[d] = dot(q, k_decoded) * softmax_scale;
 *   softmax over positions lower..upper; out = cast(sum p_i * v_decoded_i).
 * The window mask is anchored to the query absolute position (matching the
 * generic paged_attention_prefill/decode semantics). Empty ranges write zeros.
 * All arithmetic is FP32 with FP64 accumulation in the CPU reference; outputs
 * are cast to the compute dtype.
 */
typedef struct KestrelGlimmerPagedAttentionQuantArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k_cache;
    KestrelTensorView v_cache;
    KestrelTensorView out;
    KestrelTensorView block_table;
    KestrelTensorView seq_lens;
    KestrelTensorView query_lens;
    float softmax_scale;
    int32_t sliding_window;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t num_blocks;
    uint32_t quant_kind;
} KestrelGlimmerPagedAttentionQuantArgs;

/*
 * Glimmer extension v1 ("glimmer.ops", version 1). struct_size must be
 * KESTREL_GLIMMER_EXT_V1_SIZE (32 bytes) and version must be
 * KESTREL_GLIMMER_EXT_VERSION (1). Each entry has signature
 * KestrelStatus (*)(KestrelContext *, KestrelStream *, const <Args> *).
 */
typedef struct KestrelGlimmerExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*logit_softcap)(KestrelContext *, KestrelStream *, const KestrelGlimmerLogitSoftcapArgs *);
    KestrelStatus (*kv_write_quant)(KestrelContext *, KestrelStream *, const KestrelGlimmerKvWriteQuantArgs *);
    KestrelStatus (*paged_attention_quant)(KestrelContext *, KestrelStream *, const KestrelGlimmerPagedAttentionQuantArgs *);
} KestrelGlimmerExtensionV1;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_GLIMMER_EXT_V1_H */