#ifndef KESTREL_DFLASH2_EXT_V1_H
#define KESTREL_DFLASH2_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * DFlash2 drafter model-specific backend extension contract.
 *
 * Query this vtable from the core KestrelBackendApi.query_extension entry point
 * using KESTREL_DFLASH2_EXT_NAME and KESTREL_DFLASH2_EXT_VERSION. The returned
 * KestrelExtensionInfo.vtable points at a matching table valid for the plugin
 * lifetime; callers must validate the returned version and table struct_size
 * before accessing entries.
 */

#define KESTREL_DFLASH2_EXT_NAME "dflash2.ops"
#define KESTREL_DFLASH2_EXT_VERSION 1u

/*
 * Optional flags for KestrelDflash2AttentionArgs and
 * KestrelDflash2SelectorArgs. Unknown bits (including bit 0, value 1) return
 * KESTREL_ERR_INVALID_ARG.
 *
 * KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED (bit 1, value 2): the caller
 * asserts the device-data invariants that would otherwise require a
 * device-to-host readback and host validation:
 *   - dflash2_attention: positions is contiguous and increases by exactly 1
 *     within the block (positions[r] == positions[0] + r for every row r).
 *   - dflash2_selector: every candidate_ids entry is < vocab, anchor_id <
 *     vocab, and every uniforms value used for sampling (temperature > 0) is
 *     finite and in [0, 1).
 * The backend skips those device-data validations and relies on the caller's
 * guarantee; violating an asserted invariant is undefined behavior
 * (out-of-bounds device reads or invalid outputs). Host-visible argument
 * validation still runs: views, dtypes, shapes, overlaps, geometry, scalar
 * ranges (including anchor_id < vocab), and temperature/uniform presence
 * rules. flags == 0 keeps the full validation path.
 */
#define KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED (1u << 1)
#define KESTREL_DFLASH2_FLAG_SUPPORTED_MASK \
    (KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED)

/*
 * DFlash2 grouped dynamic causal convolution. flags must be 0
 * (nonzero returns KESTREL_ERR_INVALID_ARG). All tensor views use the same
 * compute dtype (F32/F16/BF16) and are dense row-major. Let T =
 * input.shape[0], H = hidden_size, G = group_size, K = kernel_size,
 * B = block_size, S = side, ng = H / G, and DW = 2 * K * ng be the delta
 * width. Requirements: H > 0, G > 0, H % G == 0, K == 2 (other kernels
 * return KESTREL_ERR_UNSUPPORTED), B > 0, T % B == 0, S < 2.
 *
 * input:       [T, H] compute dtype
 * delta:       [T, DW] compute dtype; layout
 *              [row, (side * K + tap) * ng + group]
 *              (for H = 2048, G = 16, K = 2: DW = H / 4 = 512,
 *              index = (side * 2 + tap) * 128 + group)
 * base_kernel: [2, K, H] compute dtype contiguous, layout
 *              [side][tap][channel], or rank-1 [2*K*H] with the same flat
 *              layout (equivalently 2*K*H contiguous values; for K = 2 this
 *              is 4*H values)
 * out:         [T, H] compute dtype; must not overlap input, delta, or
 *              base_kernel (in-place update is not supported)
 * hidden_size, group_size, kernel_size, block_size, side: geometry above
 *
 * Semantics: rows are grouped into blocks of B rows. For each row index
 * t = b*B + r with 0 <= r < B and each channel c in [0, H):
 * out[t, c] = sum_{tap=0..K-1} (base_kernel[S, tap, c] +
 *   delta[t, (S*K + tap)*ng + c/G]) * input[t - tap, c],
 * where input[t - tap, c] is zero when r < tap (the causal window never
 * crosses a block boundary). Accumulation is FP32; out is cast to the
 * compute dtype. T == 0 succeeds without writing output.
 */
typedef struct KestrelDflash2ConvArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView delta;
    KestrelTensorView base_kernel;
    KestrelTensorView out;
    uint32_t hidden_size;
    uint32_t group_size;
    uint32_t kernel_size;
    uint32_t block_size;
    uint32_t side;
    uint32_t reserved0;
} KestrelDflash2ConvArgs;

/*
 * DFlash2 sliding-window causal GQA attention over a per-layer ring KV cache.
 * flags accepts only KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED (bit 1); with
 * that bit set the caller additionally asserts that positions is contiguous
 * and increases by 1 (positions[r] == positions[0] + r), and the backend skips
 * the device-to-host positions check. Unknown flag bits return
 * KESTREL_ERR_INVALID_ARG. When T <= 1 the contiguity check is vacuous and no
 * host validation readback occurs. All tensor views use the same compute dtype
 * (F32/F16/BF16). T is one draft block: T must equal block_size and
 * block_size > 0 (otherwise KESTREL_ERR_INVALID_ARG). n_q = num_q_heads > 0,
 * n_kv = num_kv_heads > 0, n_q divisible by n_kv, D = head_dim > 0,
 * ring_size > 0, softmax_scale finite, and window_left is the inclusive
 * maximum distance from the query position (0 attends only the query's own
 * position; window_left = 2047 matches sliding_window = 2048 including self).
 *
 * q:         [T, n_q, D] compute dtype
 * k_cache:   [ring_size, n_kv, D] compute dtype, dense per-layer ring
 * v_cache:   [ring_size, n_kv, D] compute dtype, same shape/dtype as k_cache
 * out:       [T, n_q, D] compute dtype; must not overlap q/k_cache/v_cache
 * positions: [T] UINT32 absolute positions; must be contiguous and increase
 *            by exactly 1 within the block (positions[r] == positions[0] + r).
 *            The host writes the block's K/V into ring slots before the call.
 *
 * Semantics: GQA query head h uses kv head h / (n_q / n_kv). For query row r
 * with position p = positions[r], iterate logical KV positions
 * k = max(0, p - window_left) .. p inclusive and read K/V from ring slot
 * k % ring_size. score = dot(q[r,h], k_cache[slot,kvh]) * softmax_scale;
 * softmax over the visible positions in FP32; out[r,h] = sum_j weight_j *
 * v_cache[slot_j,kvh]. A row with no visible positions outputs zeros. The op
 * does not mutate the cache. Internal math is FP32 (the CPU reference
 * accumulates in FP64 for parity); out is cast to the compute dtype.
 * Limitation: ring_size must hold all positions visible to the block; the op
 * reads exactly slot k % ring_size for each visible logical position k.
 */
typedef struct KestrelDflash2AttentionArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k_cache;
    KestrelTensorView v_cache;
    KestrelTensorView out;
    KestrelTensorView positions;
    float softmax_scale;
    uint32_t window_left;
    uint32_t ring_size;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t reserved0;
} KestrelDflash2AttentionArgs;

/*
 * DFlash2 candidate selector. flags accepts only
 * KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED (bit 1); with that bit set the
 * caller asserts that every candidate_ids entry is < vocab, anchor_id < vocab,
 * and every uniforms value used when temperature > 0 is finite and in [0, 1),
 * and the backend skips the device-to-host candidate and uniform checks.
 * Unknown flag bits return KESTREL_ERR_INVALID_ARG. Let R = rows,
 * K = topk, D = rank, V = vocab; all must be positive.
 *
 * hidden_proj: [R, D] F32/F16/BF16 (converted to F32 internally)
 * candidate_ids: [R, K] UINT32 token ids; every id must be < V
 * unary_logits: [R, K] F32
 * predecessor_codebook: prepared logical [V, D] (dense float or canonical
 *   quantized); row lookup decodes each row to F32 like embedding_lookup
 * successor_codebook: prepared logical [V, D] with the same conventions
 * out_proposals: [R] UINT32 selected token ids
 * out_q: optional [R, K] F32; absent when out_q.buffer == NULL
 * uniforms: optional [R] F32; required (buffer non-null) with every value
 *   finite and in [0, 1) when temperature > 0; ignored when temperature <= 0
 *   (may be absent, but when present its dtype/rank/shape are still validated)
 * anchor_id: u32 anchor token id; must be < V
 * temperature: finite f32; <= 0 selects greedy, > 0 samples with softmax
 * rows, topk, rank, vocab: geometry above
 * out_proposals and optional out_q must not overlap each other or any input
 * view (hidden_proj, candidate_ids, unary_logits, uniforms).
 *
 * Semantics: predecessor token id pred_id(e, p) = anchor_id when e == 0 and
 * candidate_ids[e - 1, p] when e >= 1. For candidate slot c of row e:
 * score(e, p, c) = unary_logits[e, c] +
 *   sum_{r=0..D-1} predecessor_codebook[pred_id(e, p), r] *
 *                   hidden_proj[e, r] *
 *                   successor_codebook[candidate_ids[e, c], r]
 * in F32. Rows are walked sequentially with prev_index initialized to 0.
 * For row e, use p = prev_index and choose:
 * - temperature <= 0 (greedy): argmax over c of score(e, p, c) with strict
 *   comparison and lower c winning ties. If out_q is present, its row is
 *   one-hot at the chosen c.
 * - temperature > 0 (sampling): probabilities probs[c] =
 *   softmax(score(e, p, c) / temperature) in F32. If out_q is present, write
 *   probs as its row. Walk the cumulative probability in increasing c order
 *   with u = uniforms[e] and choose the first c where u < cumulative; if no
 *   c satisfies it (floating-point total slightly below u), choose K - 1.
 * Then out_proposals[e] = candidate_ids[e, chosen] and prev_index = chosen
 * for row e + 1.
 */
typedef struct KestrelDflash2SelectorArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hidden_proj;
    KestrelTensorView candidate_ids;
    KestrelTensorView unary_logits;
    KestrelPreparedWeight *predecessor_codebook;
    KestrelPreparedWeight *successor_codebook;
    KestrelTensorView out_proposals;
    KestrelTensorView out_q;
    KestrelTensorView uniforms;
    uint32_t anchor_id;
    float temperature;
    uint32_t rows;
    uint32_t topk;
    uint32_t rank;
    uint32_t vocab;
} KestrelDflash2SelectorArgs;

/*
 * DFlash2 extension v1 ("dflash2.ops", version 1). struct_size must be
 * KESTREL_DFLASH2_EXT_V1_SIZE (32 bytes) and version must be
 * KESTREL_DFLASH2_EXT_VERSION (1). Each entry has the core
 * KestrelStatus (*)(KestrelContext *, KestrelStream *, const <Args> *) signature
 * and follows the argument contract documented above.
 */
#define KESTREL_DFLASH2_EXT_V1_SIZE 32u
typedef struct KestrelDflash2ExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*dflash2_conv)(KestrelContext *, KestrelStream *, const KestrelDflash2ConvArgs *);
    KestrelStatus (*dflash2_attention)(KestrelContext *, KestrelStream *, const KestrelDflash2AttentionArgs *);
    KestrelStatus (*dflash2_selector)(KestrelContext *, KestrelStream *, const KestrelDflash2SelectorArgs *);
} KestrelDflash2ExtensionV1;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_DFLASH2_EXT_V1_H */