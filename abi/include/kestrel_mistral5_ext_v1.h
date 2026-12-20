#ifndef KESTREL_MISTRAL5_EXT_V1_H
#define KESTREL_MISTRAL5_EXT_V1_H

#include "kestrel_backend_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Mistral 5 (NemoChonk / ML5) model-specific backend extension contract v1.
 *
 * Query this vtable from KestrelBackendApi.query_extension with
 * KESTREL_MISTRAL5_EXT_NAME and KESTREL_MISTRAL5_EXT_VERSION. The returned
 * KestrelExtensionInfo.vtable points at a matching table valid for the plugin
 * lifetime; callers validate the returned version and struct_size first.
 *
 * The v1 extension owns seven core entries plus latent_moe_route
 * (routing-only latent MoE selection) and latent_moe_cached (routed + shared
 * latent MoE output using a generic KestrelExpertPool).
 *
 * All tensor views are dense row-major and belong to the same live context as
 * the call. Compute dtype is the dtype of the dense activation views
 * (F32/F16/BF16); scalar parameters and intermediate math are FP32. Optional
 * tensor views are absent when buffer == NULL. Outputs must not alias inputs
 * unless a struct comment explicitly allows it. Flags bits not documented for
 * a struct return KESTREL_ERR_INVALID_ARG.
 */

#define KESTREL_MISTRAL5_EXT_NAME "mistral5.ops"
#define KESTREL_MISTRAL5_EXT_VERSION 1u
#define KESTREL_MISTRAL5_EXT_V1_SIZE 80u

#define KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND (1u << 0)
#define KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER (1u << 0)
#define KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE (1u << 0)
#define KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS (1u << 0)

/*
 * Wide-residual stream read + RMSNorm. flags must be 0.
 *
 * streams:     [T, S*H] compute dtype
 * read_logit:  [S] F32
 * norm_weight: [H] compute dtype raw RMSNorm gamma (no unit offset)
 * out:         [T, H] compute dtype; must not overlap streams
 * num_streams = S > 0, hidden_size = H > 0, eps finite and >= 0.
 *
 * Semantics: for each token row t and column d:
 *   mix[t, d] = sum_{s=0..S-1} sigmoid(read_logit[s]) * streams[t, s*H + d]
 *   rstd = 1 / sqrt(mean_d(mix[t, d]^2) + eps)
 *   out[t, d] = cast(mix[t, d] * rstd * norm_weight[d])
 * All arithmetic is FP32 (the CPU reference accumulates dot/reductions in
 * FP64); out is cast to the compute dtype. T == 0 succeeds.
 */
typedef struct KestrelMistral5WideReadArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView streams;
    KestrelTensorView read_logit;
    KestrelTensorView norm_weight;
    KestrelTensorView out;
    uint32_t num_streams;
    uint32_t hidden_size;
    float eps;
    uint32_t reserved0;
} KestrelMistral5WideReadArgs;

/*
 * Wide-residual stream write. flags must be 0.
 *
 * streams:         [T, S*H] compute dtype (prior streams)
 * update:          [T, H] compute dtype (sub-layer update)
 * extra_update:    optional [T, H] compute dtype; absent when buffer == NULL
 * write_logit:     [S] F32
 * retention_logit: [S] F32
 * out:             [T, S*H] compute dtype; must not overlap inputs
 * num_streams = S > 0, hidden_size = H > 0, max_forget finite.
 *
 * Semantics: total_update[t, d] = update[t, d] + extra_update[t, d] when
 * extra_update is present (otherwise update[t, d]);
 *   write[s] = 2 * sigmoid(write_logit[s])
 *   retention[s] = 1 - max_forget * sigmoid(-retention_logit[s])
 *   out[t, s*H + d] = cast(streams[t, s*H + d] * retention[s]
 *                          + total_update[t, d] * write[s])
 * All arithmetic is FP32; out is cast to the compute dtype.
 */
typedef struct KestrelMistral5WideWriteArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView streams;
    KestrelTensorView update;
    KestrelTensorView extra_update;
    KestrelTensorView write_logit;
    KestrelTensorView retention_logit;
    KestrelTensorView out;
    uint32_t num_streams;
    uint32_t hidden_size;
    float max_forget;
    uint32_t reserved0;
} KestrelMistral5WideWriteArgs;

/*
 * Clamped squared-ReLU activation (Mistral 5 dense FFN / shared experts).
 * flags must be 0. input and out are [T, N] compute dtype and out must not
 * overlap input. clamp_scale must be finite and > 0.
 *
 * Semantics: y = clamp_scale * tanh(x / clamp_scale) in FP32;
 * out = cast(relu(y)^2). T == 0 succeeds.
 */
typedef struct KestrelMistral5ClampedRelu2Args {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView input;
    KestrelTensorView out;
    float clamp_scale;
    uint32_t reserved0;
} KestrelMistral5ClampedRelu2Args;

/*
 * Mistral 5 Gated DeltaProduct (GDP) linear-attention core: causal depthwise
 * convolution with SiLU, gated delta-rule recurrence with num_householder
 * Householder updates per token, and SiLU-gated grouped RMSNorm.
 * Flags: bit 0 KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND enables clamping
 * log_decay >= decay_lower_bound; other bits are invalid.
 *
 * Let Hk = num_k_heads, Hv = num_v_heads, NH = num_householder,
 * K = key_head_dim, V = value_head_dim, KERNEL = conv_kernel,
 * q_dim = Hk*K, k_dim = Hk*NH*K, v_dim = Hv*NH*V, out_dim = Hv*V,
 * conv_dim = q_dim + k_dim + v_dim. Requires Hk == Hv > 0, NH > 0, K > 0,
 * V > 0, KERNEL > 0, finite non-negative rms_eps and l2norm_eps.
 *
 * q:           [T, q_dim] compute dtype
 * k:           [T, k_dim] compute dtype (layout [token, head, householder, K])
 * v:           [T, v_dim] compute dtype (layout [token, head, householder, V])
 * gate:        [T, out_dim] compute dtype (layout [token, head, V])
 * decay:       [T, Hv] compute dtype (pre-softplus decay logits)
 * beta:        [T, Hv*NH] compute dtype (layout [token, head, householder])
 * conv_weight: [conv_dim, KERNEL] compute dtype; row 0 = oldest lag, last
 *              column = current token; per-channel depthwise filter over the
 *              channel concatenation [q | k | v]
 * dt_bias:     [Hv] F32
 * a_log:       [Hv] F32
 * norm_weight: [out_dim] compute dtype raw RMSNormGated gamma
 * out:         [T, out_dim] compute dtype; must not overlap any input
 * conv_state:  [num_slots, conv_dim, KERNEL-1] compute dtype, in/out state
 *              holding oldest..newest raw (pre-activation) conv inputs
 * ssm_state:   [num_slots, Hv, V, K] F32, in/out recurrent state
 * seq_slots:   [num_seqs] UINT32 state slot per sequence; each < num_slots
 *              and distinct within the call
 * query_lens:  [num_seqs] UINT32 token count per sequence; sum == T; tokens
 *              are packed in sequence order
 *
 * Semantics: for each sequence in order and each token:
 *   1. For each channel c, acc = sum_{j=0..KERNEL-1} conv_weight[c, j] *
 *      x[t - (KERNEL-1-j), c] where x uses conv_state history (oldest..newest)
 *      and the current concatenated [q|k|v] token values; shift conv_state
 *      and append the raw current values; conv[c] = silu(acc).
 *   2. Split conv into q [Hk, K], k [Hk, NH, K], v [Hv, NH, V]. L2-normalize
 *      each q and k head over K as x / sqrt(sum(x^2) + l2norm_eps); scale q
 *      by 1/sqrt(K).
 *   3. g[h] = -exp(a_log[h]) * softplus(decay[t, h] + dt_bias[h]) in FP32,
 *      where softplus(x) = x if x > 20 else log(1+exp(x)); if flagged, clamp
 *      g[h] = max(g[h], decay_lower_bound). beta[t, h, r] =
 *      sigmoid(beta[t, h*NH + r]) in FP32.
 *   4. S = ssm_state[slot, h] ([V, K], FP32). First apply S *= exp(g[h]) once
 *      per token. Then for r = 0..NH-1 in order:
 *        mem[v] = sum_k S[v, k] * k_hat[h, r, k]
 *        delta[v] = (v_raw[h, r, v] - mem[v]) * beta[t, h, r]
 *        S[v, k] += delta[v] * k_hat[h, r, k]
 *      After all updates: o[h, v] = sum_k S[v, k] * q_scaled[h, k].
 *   5. Gated RMSNorm per value head over V with norm_before_gate=false:
 *      x[h, v] = o[h, v] * silu(gate[t, h*V + v]); then per head group V,
 *      rstd = 1/sqrt(mean_v(x[h, v]^2) + rms_eps); out[t, h*V + v] =
 *      cast(x[h, v] * rstd * norm_weight[h*V + v]).
 * All arithmetic is FP32 (state updated in FP32); outputs are cast to the
 * compute dtype. T == 0 succeeds.
 */
typedef struct KestrelMistral5GdpArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k;
    KestrelTensorView v;
    KestrelTensorView gate;
    KestrelTensorView decay;
    KestrelTensorView beta;
    KestrelTensorView conv_weight;
    KestrelTensorView dt_bias;
    KestrelTensorView a_log;
    KestrelTensorView norm_weight;
    KestrelTensorView out;
    KestrelTensorView conv_state;
    KestrelTensorView ssm_state;
    KestrelTensorView seq_slots;
    KestrelTensorView query_lens;
    float decay_lower_bound;
    float rms_eps;
    float l2norm_eps;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t num_householder;
    uint32_t key_head_dim;
    uint32_t value_head_dim;
    uint32_t conv_kernel;
    uint32_t reserved0;
} KestrelMistral5GdpArgs;

/*
 * Mistral 5 DSA lightning indexer. Flags: bit 0
 * KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER selects the FP8/UE8M0 indexer
 * path; other bits are invalid.
 *
 * Let H = hidden_size, Hn = num_heads, D = index_head_dim, TOPK = topk.
 * hidden:              [T, H] compute dtype (already-wide-read RMSNormed row)
 * q_input_norm_weight: [H] compute dtype
 * q_input_norm_bias:   [H] compute dtype
 * wq_b_weight:         prepared logical [Hn*D, H]
 * wk_weight:           prepared logical [D, H]
 * weights_proj_weight: prepared logical [Hn, H]
 * k_norm_weight:       [D] compute dtype
 * k_norm_bias:         [D] compute dtype
 * k_cache:             [num_slots, max_context, D] compute dtype in/out
 * positions:           [T] UINT32 sequence-relative positions (< max_context)
 * seq_slots:           [num_seqs] UINT32 state slot per sequence (< num_slots,
 *                      distinct within the call)
 * query_lens:          [num_seqs] UINT32 token count per sequence; sum == T;
 *                      tokens are packed in sequence order
 * selected_out:        [T, TOPK] INT32; must not overlap any input
 * norm_eps, q_amax_floor, k_amax_floor: finite; floors >= 0; norm_eps > 0;
 * num_heads, index_head_dim, topk > 0.
 *
 * Semantics: for each token t (in packed sequence order, positions ascending):
 *   x = hidden[t] in FP32
 *   qn = LayerNorm(x, q_input_norm_weight, q_input_norm_bias, norm_eps)
 *      (biased variance: mean over H, var = mean((x-mean)^2),
 *       rstd = 1/sqrt(var + eps), y = (x-mean)*rstd*w + b)
 *   q_raw[h, d] = row (h*D + d) of wq_b_weight dot qn   ([Hn, D])
 *   k_raw[d] = row d of wk_weight dot x                 ([D])
 *   w_raw[h] = row h of weights_proj_weight dot x       ([Hn])
 *   k_norm = LayerNorm(k_raw, k_norm_weight, k_norm_bias, norm_eps)
 *   If FP8 flag:
 *     weights_scale = D^-0.5 * Hn^-0.5
 *     q_scale[h] = upward_pow2(max(max_d |q_raw[h,d]|, q_amax_floor) / 448)
 *     q_val[h,d] = decode_e4m3(clamp(q_raw[h,d] / q_scale[h], -448, 448))
 *                  (all zero when q_scale[h] == 0)
 *     w_out[h] = w_raw[h] * q_scale[h] * weights_scale
 *     k_scale = upward_pow2(max(max_d |k_norm[d]|, k_amax_floor) / 448)
 *     k_val[d] = decode_e4m3(clamp(k_norm[d] / k_scale, -448, 448))
 *     cache_value[d] = k_val[d] * k_scale
 *   Else:
 *     q_val = q_raw, w_out[h] = w_raw[h] * D^-0.5 * Hn^-0.5,
 *     cache_value = k_norm
 *   where upward_pow2(v) = from_bits((v.to_bits() + 0x007FFFFF) & 0x7F800000)
 *   (0 stays 0) and E4M3 rounding is round-to-nearest-even; q_scale is
 *   folding the quantization scale back into the weight as in the reference.
 *   Write cast(cache_value) to k_cache[seq_slots[s], positions[t], :].
 *   Score candidates j = 0..=positions[t] (causal inclusive):
 *     logit[j] = sum_h max(dot(cache_row[j], q_val[h]), 0) * w_out[h]
 *   Select the min(TOPK, positions[t]+1) largest logits, descending by logit
 *   (ties choose smaller j), write their sequence-relative positions j to
 *   selected_out[t, :], and fill remaining entries with -1.
 */
typedef struct KestrelMistral5DsaIndexerArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView hidden;
    KestrelTensorView q_input_norm_weight;
    KestrelTensorView q_input_norm_bias;
    KestrelPreparedWeight *wq_b_weight;
    KestrelPreparedWeight *wk_weight;
    KestrelPreparedWeight *weights_proj_weight;
    KestrelTensorView k_norm_weight;
    KestrelTensorView k_norm_bias;
    KestrelTensorView k_cache;
    KestrelTensorView positions;
    KestrelTensorView seq_slots;
    KestrelTensorView query_lens;
    KestrelTensorView selected_out;
    float norm_eps;
    float q_amax_floor;
    float k_amax_floor;
    uint32_t num_heads;
    uint32_t index_head_dim;
    uint32_t topk;
    uint32_t reserved0;
} KestrelMistral5DsaIndexerArgs;

/*
 * Mistral 5 DSA sparse MQA attention with per-layer KV cache write.
 * Flags: bit 0 KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE selects the
 * reference fp8 cache write quantization; other bits invalid.
 *
 * q:               [T, n_q, D] compute dtype
 * k:               [T, 1, D] compute dtype
 * v:               [T, 1, D] compute dtype
 * k_cache:         [num_slots, max_context, D] compute dtype in/out
 * v_cache:         [num_slots, max_context, D] compute dtype in/out
 * positions:       [T] UINT32 sequence-relative positions (< max_context)
 * seq_slots:       [num_seqs] UINT32 state slot per sequence
 * query_lens:      [num_seqs] UINT32 token count per sequence; sum == T
 * selected_indices: optional [T, K] INT32; absent when buffer == NULL selects
 *                   dense causal attention over positions 0..=positions[t]
 * out:             [T, n_q, D] compute dtype; must not overlap inputs
 * softmax_scale:   finite FP32 attention scale (head_dim^-0.5)
 * kv_cache_scale_floor: finite >= 0 (used only with FP8 flag)
 * n_q > 0, n_kv_heads must equal 1, D > 0. With FP8 flag, D must be a
 * multiple of 128.
 *
 * Semantics: for each token t, first write K/V into the cache row
 * [seq_slots[s], positions[t]]: without FP8, store cast(k), cast(v). With
 * FP8, for each 128-element group independently:
 *   amax = max(max_d |x[d]|, 448 * kv_cache_scale_floor)
 *   scale = upward_pow2(amax / 448) (0 if amax == 0)
 *   qv = decode_e4m3(clamp(x / scale, -448, 448)) (0 if scale == 0)
 *   cache_value = qv * scale
 * and store cast(cache_value) for K and V.
 * Then, for each query token t with position p = positions[t]:
 * - Dense (selected absent): candidate key positions are j = 0..=p.
 * - Sparse (selected present): candidate positions are each entry idx of
 *   selected_indices[t] with 0 <= idx <= p and idx < max_context, in row
 *   order; -1 and out-of-range entries are skipped.
 * For each query head h, scores[j] = dot(q[t,h,:], k_cache[slot, j, :]) *
 * softmax_scale in FP32; softmax over the valid candidates; out[t,h,:] =
 * cast(sum_j prob[j] * v_cache[slot, j, :]). An empty candidate set writes
 * zeros. All cache rows are read from the same sequence slot as the token.
 */
typedef struct KestrelMistral5DsaAttentionArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView q;
    KestrelTensorView k;
    KestrelTensorView v;
    KestrelTensorView k_cache;
    KestrelTensorView v_cache;
    KestrelTensorView positions;
    KestrelTensorView seq_slots;
    KestrelTensorView query_lens;
    KestrelTensorView selected_indices;
    KestrelTensorView out;
    float softmax_scale;
    float kv_cache_scale_floor;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t reserved0;
} KestrelMistral5DsaAttentionArgs;

/*
 * Mistral 5 latent shortcut MoE with resident prepared expert weights. Flags:
 * bit 0 KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS selects router bias keys in
 * logit space (keys = logits + bias); without it bias keys are score space
 * (keys = sigmoid(logits) + bias). Other flag bits invalid.
 *
 * Let T = tokens, H = hidden_size, L = latent_size, I = expert_hidden_size,
 * IS = shared_hidden_size, E = num_experts, K = top_k.
 *
 * ffn_input:          [T, H] compute dtype (input to shared experts)
 * shortcut:           [T, H] compute dtype (input to router + latent down)
 * gate_weight:        prepared logical [E, H]
 * router_bias:        optional [E] F32; absent when buffer == NULL
 * routed_down_weight: prepared logical [L, H]
 * routed_norm_weight: [L] compute dtype raw RMSNorm gamma
 * routed_up_weight:   prepared logical [H, L]
 * expert_w1:          array of E prepared weights each logical [I, L]
 * expert_w2:          array of E prepared weights each logical [L, I]
 * shared_w1:          prepared logical [IS, H]
 * shared_w2:          prepared logical [H, IS]
 * out:                [T, H] compute dtype; must not overlap inputs
 * routed_scale, clamp_scale, eps: finite; clamp_scale > 0; eps >= 0;
 * num_experts > 0, 0 < top_k <= num_experts, geometry > 0.
 * Router renorm strategy is NORMALIZED_SIGMOID only:
 *
 * For each token t:
 *   logits[e] = dot(shortcut[t], row e of gate_weight) in FP32
 *   score[e] = sigmoid(logits[e])
 *   keys[e] = logits[e] + bias[e] (flag) or score[e] + bias[e] (no flag),
 *             or logits[e]/score[e] when router_bias is absent
 *   select top_k experts with largest keys (ties: smaller expert id wins)
 *   weight[k] = score[id[k]] / sum_k score[id[k]] * routed_scale
 *   latent[L] = shortcut[t] @ routed_down_weight^T
 *   acc[L] = 0; for each selected expert id in selection order:
 *     h[I] = latent @ expert_w1[id]^T
 *     a[I] = relu(clamp_scale * tanh(h / clamp_scale))^2
 *     e_out[L] = a @ expert_w2[id]^T
 *     acc += weight * e_out
 *   routed_norm[l] = RMSNorm(acc, routed_norm_weight, eps) over L
 *   routed_out[H] = routed_norm @ routed_up_weight^T
 *   shared_h[IS] = ffn_input[t] @ shared_w1^T
 *   shared_a = clamped_relu2(shared_h)
 *   shared_out[H] = shared_a @ shared_w2^T
 *   out[t, d] = cast(routed_out[d] + shared_out[d])
 * All arithmetic is FP32; outputs cast to compute dtype. T == 0 succeeds.
 */
typedef struct KestrelMistral5LatentMoeArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView ffn_input;
    KestrelTensorView shortcut;
    KestrelPreparedWeight *gate_weight;
    KestrelTensorView router_bias;
    KestrelPreparedWeight *routed_down_weight;
    KestrelTensorView routed_norm_weight;
    KestrelPreparedWeight *routed_up_weight;
    KestrelPreparedWeight *const *expert_w1;
    KestrelPreparedWeight *const *expert_w2;
    KestrelPreparedWeight *shared_w1;
    KestrelPreparedWeight *shared_w2;
    KestrelTensorView out;
    float routed_scale;
    float clamp_scale;
    float eps;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t latent_size;
    uint32_t expert_hidden_size;
    uint32_t shared_hidden_size;
    uint32_t reserved0;
} KestrelMistral5LatentMoeArgs;

/*
 * Mistral 5 latent shortcut MoE routing only (extension v1). Flags: bit 0
 * KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS selects logit-space router bias
 * keys; other bits invalid.
 *
 * shortcut:        [T, H] compute dtype
 * gate_weight:     prepared logical [E, H]
 * router_bias:     optional [E] F32; absent when buffer == NULL
 * selected_idx:    [T, K] UINT32; must not overlap inputs or selected_weight
 * selected_weight: [T, K] F32; must not overlap inputs or selected_idx
 * routed_scale, num_experts > 0, 0 < top_k <= num_experts, hidden_size > 0.
 *
 * Semantics: for each token t, identical to the latent_moe router:
 *   logits[e] = dot(shortcut[t], row e of gate_weight) in FP32
 *   score[e] = sigmoid(logits[e])
 *   keys[e] = bias-aware router key (logits/score selected by the flag)
 *   select top_k experts with largest keys (ties: smaller expert id wins)
 *   selected_idx[t, r] = selected expert id, in descending key order
 *   selected_weight[t, r] = score[id] / sum_k score[id] * routed_scale
 *                           (FP32; zero when the selected score sum <= 0)
 * All arithmetic is FP32 (the CPU reference accumulates dot/score sums in
 * FP64). T == 0 succeeds after argument/weight validation.
 */
typedef struct KestrelMistral5LatentMoeRouteArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView shortcut;
    KestrelPreparedWeight *gate_weight;
    KestrelTensorView router_bias;
    KestrelTensorView selected_idx;
    KestrelTensorView selected_weight;
    float routed_scale;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t reserved0;
} KestrelMistral5LatentMoeRouteArgs;

/*
 * Mistral 5 latent shortcut MoE routed + shared output using a generic
 * backend KestrelExpertPool for routed expert weights (extension v1). flags
 * must be 0.
 *
 * Let T = tokens, H = hidden_size, L = latent_size, I = expert_hidden_size,
 * IS = shared_hidden_size, E = num_experts, K = top_k.
 *
 * ffn_input:          [T, H] compute dtype (input to shared experts)
 * shortcut:           [T, H] compute dtype (input to latent down)
 * routed_down_weight: prepared logical [L, H]
 * routed_norm_weight: [L] compute dtype raw RMSNorm gamma
 * routed_up_weight:   prepared logical [H, L]
 * shared_w1:          prepared logical [IS, H]
 * shared_w2:          prepared logical [H, IS]
 * expert_pool:        KestrelExpertPool created on the same context with
 *                     layout gate_up_rows = 2*I, gate_up_cols = L,
 *                     down_rows = L, down_cols = I and a quant kind supported
 *                     by generic pools (canonical W4 group-32, W8 per-channel,
 *                     or native GGUF/OCP MX blocks including MXFP4). Within
 *                     each pool slot the first I rows of gate_up are W1
 *                     [I, L]; the second I rows are ignored (callers upload
 *                     duplicated W1 blocks to satisfy the generic 2*I layout).
 *                     Slot down is W2 [L, I].
 * expert_slots:       [E] UINT32 device view; value is a pool slot index or
 *                     UINT32_MAX when the expert is absent from the pool
 * selected_idx:       [T, K] UINT32 device view (from latent_moe_route)
 * selected_weight:    [T, K] F32 device view (already scaled, from
 *                     latent_moe_route)
 * out:                [T, H] compute dtype; must not overlap inputs
 * clamp_scale finite > 0; eps finite >= 0; geometry > 0;
 * num_experts > 0, 0 < top_k <= num_experts.
 *
 * Semantics:
 *   latent[t] = shortcut[t] @ routed_down_weight^T in FP32
 *   acc[L] = 0
 *   for r = 0..K-1 in selection order:
 *     id = selected_idx[t, r]
 *     if id >= E: contribute zero (generic moe_forward_cached skip)
 *     slot = expert_slots[id]
 *     if slot == UINT32_MAX or slot >= pool.max_slots: contribute zero
 *     else:
 *       h[I] = latent @ W1_slot^T
 *       a[I] = clamped_relu2(h, clamp_scale)
 *       e_out[L] = a @ W2_slot^T
 *       acc += selected_weight[t, r] * e_out
 *   routed_norm[L] = RMSNorm(acc, routed_norm_weight, eps) over L
 *   routed_out[H] = routed_norm @ routed_up_weight^T
 *   shared_out[H] = clamped_relu2(ffn_input[t] @ shared_w1^T) @ shared_w2^T
 *   out[t, d] = cast(routed_out[d] + shared_out[d])
 * All arithmetic is FP32 (the CPU reference accumulates dot/reductions in
 * FP64); outputs cast to compute dtype. A null/foreign pool, magic mismatch,
 * pool context mismatch, or pool layout/geometry mismatch returns
 * KESTREL_ERR_INVALID_ARG. T == 0 succeeds after validation.
 */
typedef struct KestrelMistral5LatentMoeCachedArgs {
    uint32_t struct_size;
    uint32_t flags;
    KestrelTensorView ffn_input;
    KestrelTensorView shortcut;
    KestrelPreparedWeight *routed_down_weight;
    KestrelTensorView routed_norm_weight;
    KestrelPreparedWeight *routed_up_weight;
    KestrelPreparedWeight *shared_w1;
    KestrelPreparedWeight *shared_w2;
    KestrelExpertPool *expert_pool;
    KestrelTensorView expert_slots;
    KestrelTensorView selected_idx;
    KestrelTensorView selected_weight;
    KestrelTensorView out;
    float clamp_scale;
    float eps;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t latent_size;
    uint32_t expert_hidden_size;
    uint32_t shared_hidden_size;
    uint32_t reserved0;
} KestrelMistral5LatentMoeCachedArgs;

/*
 * Mistral 5 extension v1 ("mistral5.ops", version 1). struct_size must be
 * KESTREL_MISTRAL5_EXT_V1_SIZE (80 bytes) and version must be
 * KESTREL_MISTRAL5_EXT_VERSION (1). Each entry has signature
 * KestrelStatus (*)(KestrelContext *, KestrelStream *, const <Args> *).
 */
typedef struct KestrelMistral5ExtensionV1 {
    uint32_t struct_size;
    uint32_t version;
    KestrelStatus (*wide_read)(KestrelContext *, KestrelStream *, const KestrelMistral5WideReadArgs *);
    KestrelStatus (*wide_write)(KestrelContext *, KestrelStream *, const KestrelMistral5WideWriteArgs *);
    KestrelStatus (*clamped_relu2)(KestrelContext *, KestrelStream *, const KestrelMistral5ClampedRelu2Args *);
    KestrelStatus (*gdp)(KestrelContext *, KestrelStream *, const KestrelMistral5GdpArgs *);
    KestrelStatus (*dsa_indexer)(KestrelContext *, KestrelStream *, const KestrelMistral5DsaIndexerArgs *);
    KestrelStatus (*dsa_attention)(KestrelContext *, KestrelStream *, const KestrelMistral5DsaAttentionArgs *);
    KestrelStatus (*latent_moe)(KestrelContext *, KestrelStream *, const KestrelMistral5LatentMoeArgs *);
    KestrelStatus (*latent_moe_route)(KestrelContext *, KestrelStream *, const KestrelMistral5LatentMoeRouteArgs *);
    KestrelStatus (*latent_moe_cached)(KestrelContext *, KestrelStream *, const KestrelMistral5LatentMoeCachedArgs *);
} KestrelMistral5ExtensionV1;

#ifdef __cplusplus
}
#endif

#endif /* KESTREL_MISTRAL5_EXT_V1_H */