#ifndef KESTREL_QWEN4_EXT_V1_H
#define KESTREL_QWEN4_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Qwen4 model-specific backend extension contracts.
 *
 * Query these vtables from the core KestrelBackendApi.query_extension entry
 * point with the exact extension name and version constants below. Returned
 * KestrelExtensionInfo.vtable points at a matching table valid for the plugin
 * lifetime; callers must validate the returned version and table struct_size
 * before accessing entries.
 */

#define KESTREL_QWEN4_OPS_EXT_NAME "qwen4.ops"
#define KESTREL_QWEN4_OPS_EXT_VERSION 1u
#define KESTREL_QWEN4_QSA_EXT_NAME "qwen4.qsa.ops"
#define KESTREL_QWEN4_QSA_EXT_VERSION 1u

/*
 * Optional input prevalidation flags. Each op accepts only its supported mask
 * (below); unknown bits (including bit 0 where not otherwise defined) are
 * rejected with KESTREL_ERR_INVALID_ARG.
 *
 * KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED (bit 1, value 2): the caller asserts
 * the device-data invariants that would otherwise require a device-to-host
 * readback and host validation for the op; the NVIDIA backend skips that
 * readback and validation and relies on the caller's guarantee. Host-visible
 * argument validation (views, dtypes, ranks/shapes, overlaps, geometry, scalar
 * ranges) still runs. Violating an asserted invariant is undefined behavior
 * (out-of-bounds device reads or invalid outputs). flags without this bit keep
 * the full validation path. Each op documents the exact asserted invariants.
 */
#define KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED (1u << 1)

#define KESTREL_GDN_FLAG_SIGMOID_GATE (1u << 0)
#define KESTREL_GDN_FLAG_SUPPORTED_MASK \
    (KESTREL_GDN_FLAG_SIGMOID_GATE | KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED)

#define KESTREL_PLE_FLAG_SUPPORTED_MASK (KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED)

#define KESTREL_QSA_INDEXER_FLAG_INTERLEAVED (1u << 0)
/* State-only mode: update pooled/tail state without score top-k selection or
 * selected_out writes. q and selected_out are still validated for shape/dtype
 * but are not dereferenced. */
#define KESTREL_QSA_INDEXER_FLAG_STATE_ONLY (1u << 3)
#define KESTREL_QSA_INDEXER_FLAG_SUPPORTED_MASK \
    (KESTREL_QSA_INDEXER_FLAG_INTERLEAVED | KESTREL_QSA_INDEXER_FLAG_STATE_ONLY | KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED)

#define KESTREL_QSA_ATTENTION_FLAG_SUPPORTED_MASK \
    (KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED)

/*
 * GatedDeltaNet core. flags accepts bit 0 KESTREL_GDN_FLAG_SIGMOID_GATE
 * (selects the gated RMSNorm gate: 1 = sigmoid, 0 = silu) and bit 1
 * KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED; other bits are rejected with
 * KESTREL_ERR_INVALID_ARG. With bit 1 the caller asserts seq_slots entries are
 * < num_slots and distinct within the call and query_lens sum to T; the
 * backend skips the device-to-host metadata readback/validation when the
 * multi-token device-metadata workspace fits (otherwise it falls back to the
 * full validation path). compute dtype is the dtype of qkv/z/out.
 *
 * qkv:        [T, conv_dim] compute dtype; conv_dim = 2*Kd + Vd where
 *             Kd = num_k_heads*key_head_dim and Vd = num_v_heads*value_head_dim
 * z:          [T, Vd] compute dtype
 * b:          [T, num_v_heads] compute dtype
 * a:          [T, num_v_heads] compute dtype
 * conv_weight:[conv_dim, conv_kernel] compute dtype; depthwise causal conv
 *             weights with row index 0 = oldest lag (kernel - 1) and last row
 *             = current token
 * dt_bias:    [num_v_heads] F32
 * a_log:      [num_v_heads] F32
 * norm_weight:[value_head_dim] compute dtype raw gamma (NOT 1 + weight; no
 *             unit offset is applied by the plugin)
 * out:        [T, Vd] compute dtype; must not alias any input
 * conv_state: [num_slots, conv_dim, conv_kernel - 1] compute dtype, in/out
 *             state holding oldest..newest raw conv inputs
 * ssm_state:  [num_slots, num_v_heads, key_head_dim, value_head_dim] F32,
 *             in/out recurrence state
 * seq_slots:  [num_seqs] UINT32 state slot index per sequence; each slot must
 *             be < num_slots and distinct within the call (duplicates return
 *             KESTREL_ERR_INVALID_ARG)
 * query_lens: [num_seqs] UINT32 token count per sequence; sum == T; tokens
 *             are packed in sequence order
 * rms_eps/l2norm_eps: RMSNorm and per-head L2 normalization epsilons
 *
 * Semantics: for each sequence in order, for each token: apply causal
 * depthwise conv over qkv with conv_weight and silu activation
 * (oldest->newest) and update conv_state; split q/k/v; beta = sigmoid(b),
 * g = -exp(a_log) * softplus(a + dt_bias) (F32); L2-normalize q and k per
 * k-head using l2norm_eps and scale q by 1/sqrt(key_head_dim); perform the
 * FP32 recurrent gated delta rule state update (decay state by exp(g),
 * kv_mem = k^T S, delta = (v - kv_mem) * beta, S += k delta^T, out = q^T S)
 * with q head repetition factor Hv/Hk consecutive; apply gated RMSNorm per
 * value head over value_head_dim using raw norm_weight gamma and gate =
 * act(z) where act is sigmoid if flag bit 0 is set, else silu; write out.
 */
typedef struct KestrelGdnCoreArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView qkv;
    KestrelTensorView z;
    KestrelTensorView b;
    KestrelTensorView a;
    KestrelTensorView conv_weight;
    KestrelTensorView dt_bias;
    KestrelTensorView a_log;
    KestrelTensorView norm_weight;
    KestrelTensorView out;
    KestrelTensorView conv_state;
    KestrelTensorView ssm_state;
    KestrelTensorView seq_slots;
    KestrelTensorView query_lens;
    float rms_eps;
    float l2norm_eps;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t key_head_dim;
    uint32_t value_head_dim;
    uint32_t conv_kernel;
    uint32_t reserved0;
} KestrelGdnCoreArgs;

/*
 * GatedDeltaNet core with separate read/write recurrent state views. This is
 * an additive extension ("qwen4.state.ops", version 1) for out-of-place verify
 * writes: inputs are validated and computed exactly like KestrelGdnCoreArgs,
 * but the updated entire state is written to conv_state_out and ssm_state_out
 * while conv_state_in and ssm_state_in remain untouched. flags accepts the
 * same mask as KestrelGdnCoreArgs. The four state views have the shapes/dtypes
 * documented for conv_state/ssm_state above; output state views must not
 * alias any input/output list view, and input state views must not alias each
 * other. Backends may return KESTREL_ERR_UNSUPPORTED when the geometry cannot
 * run the out-of-place fast path (the NVIDIA backend supports key/value head
 * dim 128, conv_kernel 4, 0 < tokens <= 16, num_k_heads > 0, 0 < num_v_heads
 * <= 0x7FFFFFFF and num_seqs <= 65535).
 */
#define KESTREL_GDN_STATE_OUT_ARGS_V1_SIZE 1960u
typedef struct KestrelGdnCoreStateOutArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView qkv;
    KestrelTensorView z;
    KestrelTensorView b;
    KestrelTensorView a;
    KestrelTensorView conv_weight;
    KestrelTensorView dt_bias;
    KestrelTensorView a_log;
    KestrelTensorView norm_weight;
    KestrelTensorView out;
    KestrelTensorView conv_state_in;
    KestrelTensorView ssm_state_in;
    KestrelTensorView conv_state_out;
    KestrelTensorView ssm_state_out;
    KestrelTensorView seq_slots;
    KestrelTensorView query_lens;
    float rms_eps;
    float l2norm_eps;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t key_head_dim;
    uint32_t value_head_dim;
    uint32_t conv_kernel;
    uint32_t reserved0;
} KestrelGdnCoreStateOutArgs;

/*
 * Qwen4 state ops extension v1 ("qwen4.state.ops", version 1). struct_size
 * must be KESTREL_QWEN4_STATE_EXT_V1_SIZE (16 bytes) and version must be
 * KESTREL_QWEN4_STATE_EXT_VERSION (1). When absent, callers fall back to the
 * base qwen4.ops extension and in-place state updates.
 */
#define KESTREL_QWEN4_STATE_EXT_NAME "qwen4.state.ops"
#define KESTREL_QWEN4_STATE_EXT_VERSION 1u
#define KESTREL_QWEN4_STATE_EXT_V1_SIZE 16u
typedef struct KestrelQwen4StateOpsExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*gdn_core_state_out)(KestrelContext *, KestrelStream *, const KestrelGdnCoreStateOutArgs *);
} KestrelQwen4StateOpsExtensionV1;

/*
 * Hyper-connection pre-mix. flags must be 0.
 *
 * input:         [T, hc_count*hidden_size] compute dtype
 * norm_weight:   [hc_count*hidden_size] compute dtype effective gamma (the
 *                host supplies 1 + weight; no unit offset is added)
 * down_weight:   prepared logical [lowrank, hc_count*hidden_size]
 * up_weight:     prepared logical [hc_count*hidden_size, lowrank]
 * inject_weight: optional (NULL = absent) prepared logical
 *                [hc_count, hc_count*hidden_size]
 * mixed_out:     [T, hidden_size] compute dtype
 * inject_out:    optional (buffer == NULL = absent) [T, hc_count] compute dtype;
 *                inject_weight and inject_out must both be present or both
 *                absent
 * eps, hc_count, hidden_size, lowrank: dimensions and RMSNorm epsilon
 *
 * Semantics: grouped RMSNorm per stream (group = hidden_size, eps, gamma =
 * norm_weight) -> hn; low = silu((hn @ down_weight^T) / hc_count);
 * up = sigmoid(low @ up_weight^T) per stream;
 * mixed_out[t, d] = mean_c(up[t, c*hidden_size + d] *
 * hn[t, c*hidden_size + d]); if inject_out is present,
 * inject_out[t, c] = 2 * sigmoid((hn @ inject_weight^T)[t, c] / hc_count).
 */
typedef struct KestrelHyperConnectionPreArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView norm_weight;
    KestrelPreparedWeight *down_weight;
    KestrelPreparedWeight *up_weight;
    KestrelPreparedWeight *inject_weight;
    KestrelTensorView mixed_out;
    KestrelTensorView inject_out;
    float eps;
    uint32_t hc_count;
    uint32_t hidden_size;
    uint32_t lowrank;
    uint32_t reserved0;
} KestrelHyperConnectionPreArgs;

/*
 * Hyper-connection post-mix. flags must be 0. residual and out are
 * [T, hc_count*hidden_size] compute dtype; block_out is [T, hidden_size]
 * compute dtype; inject_w is [T, hc_count] compute dtype. out may alias
 * residual in place. Semantics:
 * out[t, c*hidden_size + d] = residual[t, c*hidden_size + d] +
 * block_out[t, d] * inject_w[t, c].
 */
typedef struct KestrelHyperConnectionPostArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView residual;
    KestrelTensorView block_out;
    KestrelTensorView inject_w;
    KestrelTensorView out;
    uint32_t hc_count;
    uint32_t hidden_size;
    uint32_t reserved0;
    uint32_t reserved1;
} KestrelHyperConnectionPostArgs;

/*
 * Per-layer embedding / PLE forward. flags accepts only
 * KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED (bit 1); nonzero other bits
 * (including bit 0) return KESTREL_ERR_INVALID_ARG. With bit 1 the caller
 * asserts seq_slots entries are < num_slots and distinct within the call,
 * query_lens sum to T, and every ngram_rows entry is < table_weight rows; the
 * backend skips the device-to-host metadata readback/validation. Let H =
 * hidden_size, C = hc_count, CH = C*H, and ple_embed_dim = ngram_heads *
 * head_dim_per_ngram.
 *
 * hyper:         [T, CH] compute dtype
 * ngram_rows:    [T, ngram_heads] UINT32 global row indices into
 *                table_weight (already offset by the host)
 * key_weight:    prepared logical [CH, ple_embed_dim]
 * value_weight:  prepared logical [H, ple_embed_dim]
 * table_weight:  prepared logical [padded_vocab_rows, head_dim_per_ngram]
 *                compute dtype
 * norm_key/norm_query/norm_conv: [CH] compute dtype effective gamma
 * conv_weight:   [CH, ple_conv_kernel] compute dtype depthwise conv weights
 *                with index 0 = oldest lag
 * out:           [T, CH] compute dtype; may alias hyper in place (result is
 *                hyper + delta, using the original hyper input)
 * conv_state:    [num_slots, CH, (ple_conv_kernel - 1) * conv_dilation]
 *                compute dtype, in/out state
 * seq_slots:     [num_seqs] UINT32 state slot index per sequence (each <
 *                num_slots and distinct within the call)
 * query_lens:    [num_seqs] UINT32 token count per sequence; sum == T; tokens
 *                are packed in sequence order
 *
 * Semantics: gather rows emb[t, h*head_dim_per_ngram .. (h+1)*
 * head_dim_per_ngram] = table_weight[ngram_rows[t, h], :]; key =
 * emb @ key_weight^T [T, CH]; value = emb @ value_weight^T [T, H];
 * k_norm = grouped RMSNorm(key, norm_key, group H, eps);
 * q_norm = grouped RMSNorm(hyper, norm_query, group H, eps); for each stream c,
 * gate_raw = (sum_d k_norm[t, c*H + d] * q_norm[t, c*H + d]) / sqrt(H);
 * gate = sign(gate_raw) * sqrt(max(|gate_raw|, 1e-6));
 * gated[t, c*H + d] = sigmoid(gate) * value[t, d]; gated_normed = grouped
 * RMSNorm(gated flattened as [T, CH], norm_conv, group H, eps); apply causal
 * depthwise conv over channels CH with kernel ple_conv_kernel, dilation
 * conv_dilation, weight index 0 = oldest lag, left zero padding, update
 * conv_state per sequence slot, then silu(conv); out = hyper + gated +
 * silu(conv) (using the original hyper input when out aliases hyper). All
 * internal math is FP32.
 */
typedef struct KestrelPleForwardArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hyper;
    KestrelTensorView ngram_rows;
    KestrelPreparedWeight *key_weight;
    KestrelPreparedWeight *value_weight;
    KestrelPreparedWeight *table_weight;
    KestrelTensorView norm_key;
    KestrelTensorView norm_query;
    KestrelTensorView norm_conv;
    KestrelTensorView conv_weight;
    KestrelTensorView out;
    KestrelTensorView conv_state;
    KestrelTensorView seq_slots;
    KestrelTensorView query_lens;
    float eps;
    uint32_t hc_count;
    uint32_t hidden_size;
    uint32_t ngram_heads;
    uint32_t head_dim_per_ngram;
    uint32_t ple_conv_kernel;
    uint32_t conv_dilation;
    uint32_t reserved0;
} KestrelPleForwardArgs;

/*
 * Per-layer embedding / PLE forward with host-gathered embeddings.
 * flags accepts only KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED (bit 1); other
 * bits (including bit 0) are rejected with KESTREL_ERR_INVALID_ARG. With bit 1
 * the caller asserts seq_slots entries are < num_slots and distinct within the
 * call and query_lens sum to T; the backend skips the device-to-host metadata
 * readback/validation. Let H = hidden_size, C = hc_count, CH = C*H, and
 * E = ple_embed_dim. Semantics match KestrelPleForwardArgs except that the
 * host supplies the gathered, dequantized embedding rows directly:
 *
 * hyper:         [T, CH] compute dtype
 * embeddings:    [T, E] compute dtype = concatenation over h in
 *                [0, ngram_heads) of table_weight[ngram_rows[t, h], :]
 * key_weight:    prepared logical [CH, E]
 * value_weight:  prepared logical [H, E]
 * norm_key/norm_query/norm_conv: [CH] compute dtype effective gamma
 * conv_weight:   [CH, ple_conv_kernel] compute dtype depthwise conv weights
 *                with index 0 = oldest lag
 * out:           [T, CH] compute dtype; may alias hyper in place
 * conv_state:    [num_slots, CH, (ple_conv_kernel - 1) * conv_dilation]
 *                compute dtype, in/out state
 * seq_slots:     [num_seqs] UINT32 state slot index per sequence (distinct
 *                and < num_slots)
 * query_lens:    [num_seqs] UINT32 token count per sequence; sum == T
 * eps, hc_count, hidden_size, ple_embed_dim, ple_conv_kernel, conv_dilation:
 *                geometry and RMSNorm epsilon; E must equal ngram_heads *
 *                head_dim_per_ngram and match embeddings/key/value weights
 *
 * Semantics: key = embeddings @ key_weight^T [T, CH];
 * value = embeddings @ value_weight^T [T, H]; remaining normalization,
 * gating, dilated causal conv state update and residual output follow
 * KestrelPleForwardArgs exactly.
 */
typedef struct KestrelPleEmbeddedArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hyper;
    KestrelTensorView embeddings;
    KestrelPreparedWeight *key_weight;
    KestrelPreparedWeight *value_weight;
    KestrelTensorView norm_key;
    KestrelTensorView norm_query;
    KestrelTensorView norm_conv;
    KestrelTensorView conv_weight;
    KestrelTensorView out;
    KestrelTensorView conv_state;
    KestrelTensorView seq_slots;
    KestrelTensorView query_lens;
    float eps;
    uint32_t hc_count;
    uint32_t hidden_size;
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel;
    uint32_t conv_dilation;
    uint32_t reserved0;
} KestrelPleEmbeddedArgs;

/*
 * Qwen4 QSA sparse indexer. flags accepts bit 0
 * KESTREL_QSA_INDEXER_FLAG_INTERLEAVED (interleaved RoPE pairs), bit 1
 * KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED and bit 3
 * KESTREL_QSA_INDEXER_FLAG_STATE_ONLY (update indexer state only, skip
 * selection); other bits are rejected with
 * KESTREL_ERR_INVALID_ARG. With bit 1 the caller asserts:
 *   - every positions entry is < cos_sin_cache.shape[0] (max_positions);
 *   - seq_slots entries are < pooled_keys.shape[0] and distinct within the call;
 *   - for every sequence, query_len <= seq_len, sum(query_lens) == T, and
 *     floor(seq_len / compress_ratio) <= pooled_keys.shape[1] (max_groups);
 *   - when (seq_len - query_len) % compress_ratio != 0,
 *     tail_group_start_pos[slot] < max_positions.
 * The backend skips the device-to-host metadata readback/validation and uses
 * ceil(T / compress_ratio) as the max_new_groups upper bound (as in graph
 * capture). Let T be the number of query tokens, n_h = num_heads, n_kv =
 * kv_heads, D = head_dim, R = compress_ratio, B = budget, W = B + R - 1,
 * S = number of query sequences, N_slots = pooled_keys.shape[0],
 * G = pooled_keys.shape[1] (maximum groups).
 * n_h must be positive and divisible by n_kv; D, B, R must be positive;
 * rotary_dim must be positive, even, and <= D; B/R is the group budget and
 * budget not divisible by R is padded like the reference.
 *
 * q:            [T, n_h, D] compute dtype; q projected, per-head RMSNormed
 *               (effective gamma) and already RoPE'd at positions[t]
 * k_raw:        [T, n_kv, D] compute dtype; projected raw indexer keys,
 *               neither normalized nor rotated
 * k_norm:       [D] compute dtype effective gamma (host supplies 1 + weight;
 *               no unit offset is added)
 * positions:    [T] UINT32 token positions used for new tail group start and
 *               pooled-key RoPE
 * cos_sin_cache:[max_positions, rotary_dim] F32 cache; row p holds
 *               cos[0..rotary_dim/2) then sin[0..rotary_dim/2)
 * seq_slots:    [S] UINT32 state slot per sequence (< N_slots, distinct)
 * seq_lens:     [S] UINT32 total KV length after this call (cached + query)
 * query_lens:   [S] UINT32 query tokens in this call; sum == T; each query_len
 *               <= seq_lens
 * pooled_keys:  [N_slots, G, n_kv, D] compute dtype in/out state; group g is
 *               stored at row g (g < floor(seq_lens / R))
 * tail_keys:    [N_slots, R, n_kv, D] compute dtype in/out state; row m holds
 *               raw key of token rank (tail_group_start + m) for m <
 *               seq_len % R; other rows are unused
 * tail_group_start_pos: [N_slots] UINT32 in/out state; position of the first
 *               token of the incomplete tail group (0 when empty)
 * selected_out: [T, W] INT32; per query token row, selected absolute sequence
 *               positions (0..seq_len-1). Up to floor(B/R) complete groups are
 *               chosen by deterministic top-k (higher score, then lower group
 *               id), each expanded in ascending member order to its R token
 *               ranks, followed by the current incomplete tail tokens in
 *               ascending order; unused entries (including group-budget pad
 *               and tail > current rank) are -1.
 *
 * Semantics: tokens have sequence-local ranks r = 0..seq_lens-1. Complete
 * groups g have members [g*R, g*R+R). For each token, its raw key is appended
 * to the tail; when the tail reaches R members it forms complete group g with
 * pooled key = RMSNorm_RMS(mean_F32(raw_keys) cast to compute dtype, k_norm,
 * eps) then RoPE at the group's first member's position (cos/sin cache row),
 * stored to pooled_keys. For query token rank r (visible complete groups C_r
 * = floor((r+1)/R)), score(r, g) for g < C_r is
 * (1/sqrt(D)) * sum_h ReLU(dot(q[r,h], pooled_k[g, kv_head(h)])) in F32 with
 * kv_head(h) = h / (n_h / n_kv). The first min(B/R, C_r) groups by descending
 * score (tie lower g) are expanded into the first B slots; the tail positions
 * C_r*R + o for o in 0..R-2 with C_r*R + o < r+1 are appended after slot B.
 * State updates happen in query-token order; query_lens sum to T and tokens
 * are packed in sequence order. T == 0 returns KESTREL_OK without touching
 * state. All internal math is FP32/FP64; repeated calls update persistent
 * tail and pooled state per state slot so chunked prefill and decode match
 * one-shot prefill.
 */
typedef struct KestrelQsaIndexerArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k_raw;
    KestrelTensorView k_norm;
    KestrelTensorView positions;
    KestrelTensorView cos_sin_cache;
    KestrelTensorView seq_slots;
    KestrelTensorView seq_lens;
    KestrelTensorView query_lens;
    KestrelTensorView pooled_keys;
    KestrelTensorView tail_keys;
    KestrelTensorView tail_group_start_pos;
    KestrelTensorView selected_out;
    float eps;
    uint32_t rotary_dim;
    uint32_t num_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t compress_ratio;
    uint32_t budget;
    uint32_t reserved0;
} KestrelQsaIndexerArgs;

/*
 * Qwen4 QSA sparse paged attention. flags accepts only
 * KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED (bit 1); other bits (including bit 0)
 * return KESTREL_ERR_INVALID_ARG. With bit 1 the caller asserts, for every
 * sequence, query_len <= seq_len, sum(query_lens) == T,
 * seq_len <= block_table.shape[1] * block_size, and every block_table entry
 * used by seq_len is in [0, k_cache.shape[0]); the backend skips the
 * device-to-host metadata readback/validation. q, out:
 * [T, n_q, D] compute dtype; k_cache, v_cache: [num_blocks, block_size, n_kv,
 * D] compute dtype; block_table: [S, max_blocks] INT32; seq_lens: [S] UINT32
 * total KV length; query_lens: [S] UINT32 query token count per sequence
 * (sum == T); selected_indices: [T, W] INT32 per query token row (entries <
 * 0 or >= seq_lens are ignored). T query rows are packed in sequence order
 * matching query_lens, and query row j of sequence s has sequence position
 * seq_len - query_len + j. For each query head h (kv head h / (n_q / n_kv)),
 * the output is the softmax over the selected positions of
 * dot(q[t,h], k_cache[seq, pos, kvh]) * softmax_scale, weighted sum of
 * v_cache values. The selection list replaces causal masking; no other mask
 * is applied. A row with no valid selected positions outputs zero. The op
 * supports both prefill chunks and decode rows (query_len == 1). All internal
 * math is FP32/FP64.
 */
typedef struct KestrelQsaAttentionArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k_cache;
    KestrelTensorView v_cache;
    KestrelTensorView out;
    KestrelTensorView block_table;
    KestrelTensorView seq_lens;
    KestrelTensorView query_lens;
    KestrelTensorView selected_indices;
    float softmax_scale;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t reserved0;
    uint32_t reserved1;
} KestrelQsaAttentionArgs;

/*
 * Qwen4 ops extension v1 ("qwen4.ops", version 1). struct_size must be
 * KESTREL_QWEN4_OPS_EXT_V1_SIZE (48 bytes) and version must be
 * KESTREL_QWEN4_OPS_EXT_VERSION (1). Each entry has the core
 * KestrelStatus (*)(KestrelContext *, KestrelStream *, const <Args> *) signature
 * and follows the argument contract documented above.
 */
#define KESTREL_QWEN4_OPS_EXT_V1_SIZE 48u
typedef struct KestrelQwen4OpsExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*gdn_core)(KestrelContext *, KestrelStream *, const KestrelGdnCoreArgs *);
    KestrelStatus (*hyper_connection_pre)(KestrelContext *, KestrelStream *, const KestrelHyperConnectionPreArgs *);
    KestrelStatus (*hyper_connection_post)(KestrelContext *, KestrelStream *, const KestrelHyperConnectionPostArgs *);
    KestrelStatus (*ple_forward)(KestrelContext *, KestrelStream *, const KestrelPleForwardArgs *);
    KestrelStatus (*ple_forward_embedded)(KestrelContext *, KestrelStream *, const KestrelPleEmbeddedArgs *);
} KestrelQwen4OpsExtensionV1;

/*
 * Qwen4 QSA ops extension v1 ("qwen4.qsa.ops", version 1). struct_size must
 * be KESTREL_QWEN4_QSA_EXT_V1_SIZE (24 bytes) and version must be
 * KESTREL_QWEN4_QSA_EXT_VERSION (1). Each entry has the core
 * KestrelStatus (*)(KestrelContext *, KestrelStream *, const <Args> *) signature
 * and follows the argument contract documented above.
 */
#define KESTREL_QWEN4_QSA_EXT_V1_SIZE 24u
typedef struct KestrelQwen4QsaExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*qsa_indexer)(KestrelContext *, KestrelStream *, const KestrelQsaIndexerArgs *);
    KestrelStatus (*qsa_attention)(KestrelContext *, KestrelStream *, const KestrelQsaAttentionArgs *);
} KestrelQwen4QsaExtensionV1;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_QWEN4_EXT_V1_H */