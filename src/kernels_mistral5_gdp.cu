#include "mistral5_kernels.h"

#include "kernels_mistral5_common.cuh"

#include <cuda_runtime.h>

namespace kestrel_nvidia {

namespace {

__global__ void m5_gdp_kernel(uint32_t dtype,
                              const void* q,
                              const void* k,
                              const void* v,
                              const void* gate,
                              const void* decay,
                              const void* beta,
                              const void* conv_weight,
                              const void* dt_bias,
                              const void* a_log,
                              const void* norm_weight,
                              void* out,
                              void* conv_state,
                              void* ssm_state,
                              const void* seq_slots,
                              const void* query_lens,
                              uint64_t tokens,
                              uint64_t num_seqs,
                              uint64_t num_slots,
                              uint32_t heads,
                              uint32_t householder,
                              uint32_t key_dim,
                              uint32_t value_dim,
                              uint32_t kernel,
                              float decay_lower_bound,
                              bool has_lower_bound,
                              float rms_eps,
                              float l2norm_eps,
                              float* workspace) {
    const uint64_t seq_index = blockIdx.x;
    if (seq_index >= num_seqs) {
        return;
    }
    __shared__ M5SeqInfo shared_info;
    const M5SeqInfo info = m5_resolve_seq_info(
        seq_slots, query_lens, seq_index, tokens, num_slots, &shared_info,
        threadIdx.x);
    if (info.len == 0) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    const uint64_t q_dim = static_cast<uint64_t>(heads) * key_dim;
    const uint64_t k_dim =
        static_cast<uint64_t>(heads) * householder * key_dim;
    const uint64_t v_dim =
        static_cast<uint64_t>(heads) * householder * value_dim;
    const uint64_t out_dim = static_cast<uint64_t>(heads) * value_dim;
    const uint64_t conv_dim = q_dim + k_dim + v_dim;
    const uint64_t history = static_cast<uint64_t>(kernel) - 1ull;
    const uint64_t workspace_stride = conv_dim + q_dim + k_dim + out_dim;
    float* seq_workspace = workspace + seq_index * workspace_stride;
    float* conv = seq_workspace;
    float* q_hat = conv + conv_dim;
    float* k_hat = q_hat + q_dim;
    float* o_raw = k_hat + k_dim;

    const double inv_sqrt_k_f64 = 1.0 / sqrt(static_cast<double>(key_dim));
    const float q_scale = static_cast<float>(inv_sqrt_k_f64);
    const uint64_t conv_state_stride =
        conv_dim * history;
    const uint64_t ssm_state_stride =
        static_cast<uint64_t>(heads) * value_dim * key_dim;

    for (uint64_t offset = 0; offset < info.len; ++offset) {
        const uint64_t token = info.start + offset;

        /* 1. Causal depthwise conv + SiLU. */
        for (uint64_t channel = tid; channel < conv_dim;
             channel += block_threads) {
            float raw_value = 0.0f;
            if (channel < q_dim) {
                raw_value = m5_load_f32(
                    dtype, q, token * q_dim + channel);
            } else if (channel < q_dim + k_dim) {
                raw_value = m5_load_f32(
                    dtype, k, token * k_dim + (channel - q_dim));
            } else {
                raw_value = m5_load_f32(
                    dtype, v, token * v_dim + (channel - q_dim - k_dim));
            }
            const uint64_t state_base =
                info.slot * conv_state_stride + channel * history;
            const uint64_t weight_base = channel * kernel;
            double acc = 0.0;
            for (uint32_t tap = 0; tap + 1u < kernel; ++tap) {
                const float weight_value = m5_load_f32(
                    dtype, conv_weight, weight_base + tap);
                const float state_value =
                    m5_load_f32(dtype, conv_state, state_base + tap);
                acc += static_cast<double>(weight_value) *
                       static_cast<double>(state_value);
            }
            const float last_weight = m5_load_f32(
                dtype, conv_weight, weight_base + kernel - 1u);
            acc += static_cast<double>(last_weight) *
                   static_cast<double>(raw_value);
            conv[channel] = m5_silu_f32(static_cast<float>(acc));
            if (history > 0ull) {
                for (uint64_t index = 0; index + 1ull < history; ++index) {
                    const float shifted =
                        m5_load_f32(dtype, conv_state, state_base + index + 1ull);
                    m5_store_f32(dtype, conv_state, state_base + index, shifted);
                }
                m5_store_f32(dtype, conv_state,
                             state_base + history - 1ull, raw_value);
            }
        }
        __syncthreads();

        /* 2. L2-normalize q (scaled by K^-0.5) and k groups. */
        for (uint32_t head = tid; head < heads; head += block_threads) {
            const uint64_t base = static_cast<uint64_t>(head) * key_dim;
            double sum = 0.0;
            for (uint32_t d = 0; d < key_dim; ++d) {
                const double value = static_cast<double>(conv[base + d]);
                sum += value * value;
            }
            const double inv = 1.0 / sqrt(sum + static_cast<double>(l2norm_eps));
            for (uint32_t d = 0; d < key_dim; ++d) {
                q_hat[base + d] = static_cast<float>(
                    (static_cast<double>(conv[base + d]) * inv) *
                    static_cast<double>(q_scale));
            }
        }
        const uint64_t k_groups = static_cast<uint64_t>(heads) * householder;
        for (uint64_t group = tid; group < k_groups;
             group += block_threads) {
            const uint64_t base = group * key_dim;
            const uint64_t conv_base = q_dim + base;
            double sum = 0.0;
            for (uint32_t d = 0; d < key_dim; ++d) {
                const double value =
                    static_cast<double>(conv[conv_base + d]);
                sum += value * value;
            }
            const double inv =
                1.0 / sqrt(sum + static_cast<double>(l2norm_eps));
            for (uint32_t d = 0; d < key_dim; ++d) {
                k_hat[base + d] = static_cast<float>(
                    static_cast<double>(conv[conv_base + d]) * inv);
            }
        }
        __syncthreads();

        /* 3. Decay + Householder delta recurrence + output projection. */
        const uint64_t units =
            static_cast<uint64_t>(heads) * value_dim;
        const float* v_conv = conv + q_dim + k_dim;
        for (uint64_t unit = tid; unit < units; unit += block_threads) {
            const uint32_t head = static_cast<uint32_t>(unit / value_dim);
            const uint32_t v_index =
                static_cast<uint32_t>(unit - static_cast<uint64_t>(head) * value_dim);
            const float decay_value =
                m5_load_f32(dtype, decay, token * heads + head);
            const float dt_value =
                m5_load_f32(KESTREL_DTYPE_F32, dt_bias, head);
            const float decay_logit = decay_value + dt_value;
            const float a_value =
                m5_load_f32(KESTREL_DTYPE_F32, a_log, head);
            double log_decay =
                -exp(static_cast<double>(a_value)) *
                static_cast<double>(m5_softplus_f32(decay_logit));
            if (has_lower_bound &&
                log_decay < static_cast<double>(decay_lower_bound)) {
                log_decay = static_cast<double>(decay_lower_bound);
            }
            const float decay_factor =
                static_cast<float>(exp(log_decay));
            const uint64_t state_base =
                info.slot * ssm_state_stride +
                (static_cast<uint64_t>(head) * value_dim + v_index) * key_dim;
            for (uint64_t key_index = 0; key_index < key_dim; ++key_index) {
                const float state_value = m5_load_f32(
                    KESTREL_DTYPE_F32, ssm_state, state_base + key_index);
                m5_store_f32(KESTREL_DTYPE_F32, ssm_state,
                             state_base + key_index,
                             state_value * decay_factor);
            }
            for (uint32_t step = 0; step < householder; ++step) {
                const uint64_t beta_index =
                    (token * heads + head) * householder + step;
                const float beta_logit =
                    m5_load_f32(dtype, beta, beta_index);
                const float beta_value = m5_sigmoid_f32(beta_logit);
                const uint64_t k_step_base =
                    (static_cast<uint64_t>(head) * householder + step) * key_dim;
                const float* k_step = k_hat + k_step_base;
                double mem_acc = 0.0;
                for (uint64_t key_index = 0; key_index < key_dim; ++key_index) {
                    mem_acc += static_cast<double>(m5_load_f32(
                                   KESTREL_DTYPE_F32, ssm_state,
                                   state_base + key_index)) *
                               static_cast<double>(k_step[key_index]);
                }
                const float mem = static_cast<float>(mem_acc);
                const uint64_t v_step_base =
                    (static_cast<uint64_t>(head) * householder + step) *
                        value_dim +
                    v_index;
                const float v_value = v_conv[v_step_base];
                const float delta = (v_value - mem) * beta_value;
                for (uint64_t key_index = 0; key_index < key_dim; ++key_index) {
                    const float state_value = m5_load_f32(
                        KESTREL_DTYPE_F32, ssm_state, state_base + key_index);
                    m5_store_f32(KESTREL_DTYPE_F32, ssm_state,
                                 state_base + key_index,
                                 state_value + delta * k_step[key_index]);
                }
            }
            const float* q_head = q_hat + static_cast<uint64_t>(head) * key_dim;
            double out_acc = 0.0;
            for (uint64_t key_index = 0; key_index < key_dim; ++key_index) {
                out_acc += static_cast<double>(m5_load_f32(
                               KESTREL_DTYPE_F32, ssm_state,
                               state_base + key_index)) *
                           static_cast<double>(q_head[key_index]);
            }
            o_raw[static_cast<uint64_t>(head) * value_dim + v_index] =
                static_cast<float>(out_acc);
        }
        __syncthreads();

        /* 4. SiLU gating + grouped RMSNorm. */
        for (uint32_t head = tid; head < heads; head += block_threads) {
            const uint64_t base = static_cast<uint64_t>(head) * value_dim;
            double sum_squares = 0.0;
            for (uint32_t d = 0; d < value_dim; ++d) {
                const float gate_value = m5_load_f32(
                    dtype, gate, token * out_dim + base + d);
                const float gated =
                    o_raw[base + d] * m5_silu_f32(gate_value);
                sum_squares += static_cast<double>(gated) *
                               static_cast<double>(gated);
            }
            const double rstd =
                1.0 /
                sqrt(sum_squares / static_cast<double>(value_dim) +
                     static_cast<double>(rms_eps));
            for (uint32_t d = 0; d < value_dim; ++d) {
                const float gate_value = m5_load_f32(
                    dtype, gate, token * out_dim + base + d);
                const float gated =
                    o_raw[base + d] * m5_silu_f32(gate_value);
                const float norm_value = m5_load_f32(
                    dtype, norm_weight, base + d);
                const float result = static_cast<float>(
                    (static_cast<double>(gated) * rstd) *
                    static_cast<double>(norm_value));
                m5_store_f32(dtype, out, token * out_dim + base + d, result);
            }
        }
        __syncthreads();
    }
}

/* ------------------------- Fast production-shape GDP ------------------ */
/* Register-resident pure-FP32 serial recurrence for the production shape
 * (householder rank 3, key head dim 128, value head dim 64, conv kernel 4,
 * gate-before-RMSNorm). Falls back to the general kernel above for every
 * other shape/dtype. Layout of `workspace` for this path:
 *   [tokens * conv_dim] conv+SiLU outputs (f32, token-major)
 *   [tokens * out_dim]  raw recurrence outputs (f32, token-major)
 * The host op sizes the workspace to the larger of this and the general
 * per-sequence region. */

constexpr uint32_t kM5GdpFastKeyDim = 128;
constexpr uint32_t kM5GdpFastValueDim = 64;
constexpr uint32_t kM5GdpFastRank = 3;
constexpr uint32_t kM5GdpFastConvKernel = 4;
constexpr uint32_t kM5GdpFastVTile = 4;
constexpr uint32_t kM5GdpFastVTilesPerHead = 16;
constexpr uint32_t kM5GdpFastRecThreads = 128;
constexpr uint32_t kM5GdpFastConvThreads = 256;
constexpr uint32_t kM5GdpFastRmsThreads = 128;
constexpr uint32_t kM5GdpFastRmsWarps = 4;
constexpr float kM5GdpFastInvSqrt128 = 0.08838834764831844f;

__device__ __forceinline__ float m5_gdp_fast_sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ __forceinline__ float m5_gdp_fast_silu(float value) {
    return value / (1.0f + expf(-value));
}

__device__ __forceinline__ float m5_gdp_fast_softplus(float value) {
    if (value > 20.0f) {
        return value;
    }
    const float magnitude = fabsf(value);
    return fmaxf(value, 0.0f) + log1pf(expf(-magnitude));
}

/* Mirrors m5_resolve_seq_info's validity rules to suppress writes for tokens
 * not covered by any valid sequence (only reachable through device-driven
 * capture metadata). */
__device__ __forceinline__ bool m5_gdp_token_valid(const void* seq_slots,
                                                   const void* query_lens,
                                                   uint64_t tokens,
                                                   uint64_t num_seqs,
                                                   uint64_t num_slots,
                                                   uint64_t token) {
    uint64_t offset = 0;
    for (uint64_t index = 0; index < num_seqs; ++index) {
        const uint64_t slot =
            static_cast<uint64_t>(m5_load_u32(seq_slots, index));
        const uint64_t len =
            static_cast<uint64_t>(m5_load_u32(query_lens, index));
        if (slot < num_slots && len <= tokens &&
            offset <= tokens - len) {
            if (token >= offset && token < offset + len) {
                return true;
            }
        }
        if (len > tokens || offset > tokens - len) {
            return false;
        }
        offset += len;
    }
    return false;
}

template <uint32_t DT>
__global__ void m5_gdp_conv_fast_kernel(const void* q,
                                        const void* k,
                                        const void* v,
                                        const void* conv_weight,
                                        float* conv_out,
                                        void* conv_state,
                                        const void* seq_slots,
                                        const void* query_lens,
                                        uint64_t tokens,
                                        uint64_t num_seqs,
                                        uint64_t num_slots,
                                        uint32_t heads,
                                        uint32_t c_blocks) {
    const uint64_t linear = static_cast<uint64_t>(blockIdx.x);
    const uint32_t c_block = static_cast<uint32_t>(linear % c_blocks);
    const uint64_t seq_index = linear / c_blocks;
    if (seq_index >= num_seqs) {
        return;
    }
    __shared__ M5SeqInfo shared_info;
    const M5SeqInfo info = m5_resolve_seq_info(
        seq_slots, query_lens, seq_index, tokens, num_slots, &shared_info,
        threadIdx.x);
    if (info.len == 0) {
        return;
    }
    const uint32_t channel =
        c_block * blockDim.x + static_cast<uint32_t>(threadIdx.x);
    const uint64_t conv_dim =
        static_cast<uint64_t>(heads) *
        (kM5GdpFastKeyDim + kM5GdpFastRank * kM5GdpFastKeyDim +
         kM5GdpFastRank * kM5GdpFastValueDim);
    if (channel >= conv_dim) {
        return;
    }
    const uint64_t q_dim =
        static_cast<uint64_t>(heads) * kM5GdpFastKeyDim;
    const uint64_t k_dim =
        static_cast<uint64_t>(heads) * kM5GdpFastRank * kM5GdpFastKeyDim;
    const uint64_t v_dim =
        static_cast<uint64_t>(heads) * kM5GdpFastRank *
        kM5GdpFastValueDim;
    const void* source = q;
    uint64_t source_stride = q_dim;
    uint64_t source_col = channel;
    if (channel >= q_dim + k_dim) {
        source = v;
        source_stride = v_dim;
        source_col = static_cast<uint64_t>(channel) - q_dim - k_dim;
    } else if (channel >= q_dim) {
        source = k;
        source_stride = k_dim;
        source_col = static_cast<uint64_t>(channel) - q_dim;
    }
    const float w0 = m5_load_f32(
        DT, conv_weight, static_cast<uint64_t>(channel) * 4ull + 0ull);
    const float w1 = m5_load_f32(
        DT, conv_weight, static_cast<uint64_t>(channel) * 4ull + 1ull);
    const float w2 = m5_load_f32(
        DT, conv_weight, static_cast<uint64_t>(channel) * 4ull + 2ull);
    const float w3 = m5_load_f32(
        DT, conv_weight, static_cast<uint64_t>(channel) * 4ull + 3ull);
    const uint64_t state_base =
        (info.slot * conv_dim + static_cast<uint64_t>(channel)) * 3ull;
    float h0 = m5_load_f32(DT, conv_state, state_base + 0ull);
    float h1 = m5_load_f32(DT, conv_state, state_base + 1ull);
    float h2 = m5_load_f32(DT, conv_state, state_base + 2ull);
    for (uint64_t offset = 0; offset < info.len; ++offset) {
        const uint64_t token = info.start + offset;
        const float raw = m5_load_f32(
            DT, source, token * source_stride + source_col);
        const float acc = fmaf(
            h0, w0, fmaf(h1, w1, fmaf(h2, w2, raw * w3)));
        conv_out[token * conv_dim + channel] = m5_gdp_fast_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = raw;
    }
    m5_store_f32(DT, conv_state, state_base + 0ull, h0);
    m5_store_f32(DT, conv_state, state_base + 1ull, h1);
    m5_store_f32(DT, conv_state, state_base + 2ull, h2);
}

template <uint32_t DT>
__global__ void m5_gdp_recurrence_fast_kernel(
    const float* conv_out,
    const void* decay,
    const void* beta,
    const float* dt_bias,
    const float* a_log,
    float* ssm_state,
    const void* seq_slots,
    const void* query_lens,
    uint64_t tokens,
    uint64_t num_seqs,
    uint64_t num_slots,
    uint32_t heads,
    float decay_lower_bound,
    bool has_lower_bound,
    float l2norm_eps,
    float* o_out) {
    const uint64_t linear = static_cast<uint64_t>(blockIdx.x);
    const uint64_t v_tile = linear % kM5GdpFastVTilesPerHead;
    const uint64_t hvseq = linear / kM5GdpFastVTilesPerHead;
    const uint64_t head = hvseq % heads;
    const uint64_t seq_index = hvseq / heads;
    if (seq_index >= num_seqs) {
        return;
    }
    __shared__ M5SeqInfo shared_info;
    const M5SeqInfo info = m5_resolve_seq_info(
        seq_slots, query_lens, seq_index, tokens, num_slots, &shared_info,
        threadIdx.x);
    if (info.len == 0) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5u;
    const unsigned lane = tid & 31u;
    const uint32_t v_row =
        static_cast<uint32_t>(v_tile) * kM5GdpFastVTile + warp;
    if (v_row >= kM5GdpFastValueDim) {
        return;
    }
    const uint64_t q_dim =
        static_cast<uint64_t>(heads) * kM5GdpFastKeyDim;
    const uint64_t k_dim =
        static_cast<uint64_t>(heads) * kM5GdpFastRank * kM5GdpFastKeyDim;
    const uint64_t conv_dim =
        static_cast<uint64_t>(heads) *
        (kM5GdpFastKeyDim + kM5GdpFastRank * kM5GdpFastKeyDim +
         kM5GdpFastRank * kM5GdpFastValueDim);
    const uint64_t out_dim =
        static_cast<uint64_t>(heads) * kM5GdpFastValueDim;
    const uint64_t q_ch_base =
        head * static_cast<uint64_t>(kM5GdpFastKeyDim);
    const uint64_t k_ch_base =
        q_dim + head * static_cast<uint64_t>(kM5GdpFastRank) *
                    kM5GdpFastKeyDim;
    const uint64_t v_ch_base =
        q_dim + k_dim +
        head * static_cast<uint64_t>(kM5GdpFastRank) *
            kM5GdpFastValueDim;
    float neg_exp_a = 0.0f;
    float dt_b = 0.0f;
    if (lane == 0u) {
        neg_exp_a = -expf(a_log[head]);
        dt_b = dt_bias[head];
    }
    neg_exp_a = __shfl_sync(0xFFFFFFFFu, neg_exp_a, 0);
    dt_b = __shfl_sync(0xFFFFFFFFu, dt_b, 0);
    const uint64_t state_row =
        ((info.slot * heads + head) * kM5GdpFastValueDim + v_row) *
        kM5GdpFastKeyDim;
    float4 state =
        reinterpret_cast<const float4*>(ssm_state + state_row)[lane];
    const uint64_t beta_row_stride =
        static_cast<uint64_t>(heads) * kM5GdpFastRank;
    for (uint64_t offset = 0; offset < info.len; ++offset) {
        const uint64_t token = info.start + offset;
        const uint64_t token_conv = token * conv_dim;
        float decay_mul = 0.0f;
        if (lane == 0u) {
            const float decay_logit =
                m5_load_f32(DT, decay, token * heads + head) + dt_b;
            const float softplus = m5_gdp_fast_softplus(decay_logit);
            float log_decay = neg_exp_a * softplus;
            if (has_lower_bound && log_decay < decay_lower_bound) {
                log_decay = decay_lower_bound;
            }
            decay_mul = expf(log_decay);
        }
        decay_mul = __shfl_sync(0xFFFFFFFFu, decay_mul, 0);
        state.x *= decay_mul;
        state.y *= decay_mul;
        state.z *= decay_mul;
        state.w *= decay_mul;
        float beta_lane = 0.0f;
        if (lane < kM5GdpFastRank) {
            const float beta_logit = m5_load_f32(
                DT, beta, token * beta_row_stride +
                              head * kM5GdpFastRank + lane);
            beta_lane = m5_gdp_fast_sigmoid(beta_logit);
        }
        const uint64_t v_token_base =
            token_conv + v_ch_base +
            static_cast<uint64_t>(v_row);
#pragma unroll
        for (uint32_t step = 0; step < kM5GdpFastRank; ++step) {
            const float* key_ptr =
                conv_out + token_conv + k_ch_base +
                static_cast<uint64_t>(step) * kM5GdpFastKeyDim;
            const float v_value =
                conv_out[v_token_base + static_cast<uint64_t>(step) *
                                             kM5GdpFastValueDim];
            const float beta_step =
                __shfl_sync(0xFFFFFFFFu, beta_lane,
                            static_cast<int>(step));
            const float4 key =
                reinterpret_cast<const float4*>(key_ptr)[lane];
            float key_sq = key.x * key.x + key.y * key.y +
                           key.z * key.z + key.w * key.w;
            float dot = state.x * key.x + state.y * key.y +
                        state.z * key.z + state.w * key.w;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                key_sq += __shfl_xor_sync(0xFFFFFFFFu, key_sq, mask);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
            }
            const float key_inv = rsqrtf(key_sq + l2norm_eps);
            const float delta =
                beta_step * (v_value - dot * key_inv) * key_inv;
            state.x = fmaf(delta, key.x, state.x);
            state.y = fmaf(delta, key.y, state.y);
            state.z = fmaf(delta, key.z, state.z);
            state.w = fmaf(delta, key.w, state.w);
        }
        const float* query_ptr = conv_out + token_conv + q_ch_base;
        const float4 query =
            reinterpret_cast<const float4*>(query_ptr)[lane];
        float query_sq = query.x * query.x + query.y * query.y +
                         query.z * query.z + query.w * query.w;
        float out_raw = state.x * query.x + state.y * query.y +
                        state.z * query.z + state.w * query.w;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            query_sq += __shfl_xor_sync(0xFFFFFFFFu, query_sq, mask);
            out_raw += __shfl_xor_sync(0xFFFFFFFFu, out_raw, mask);
        }
        const float out_value =
            out_raw * (rsqrtf(query_sq + l2norm_eps) *
                       kM5GdpFastInvSqrt128);
        if (lane == 0u) {
            o_out[token * out_dim +
                  head * kM5GdpFastValueDim +
                  static_cast<uint64_t>(v_row)] = out_value;
        }
    }
    reinterpret_cast<float4*>(ssm_state + state_row)[lane] = state;
}

template <uint32_t DT>
__global__ void m5_gdp_rmsnorm_fast_kernel(
    const float* o_raw,
    const void* gate,
    const void* norm_weight,
    void* out,
    const void* seq_slots,
    const void* query_lens,
    uint64_t tokens,
    uint64_t num_seqs,
    uint64_t num_slots,
    uint32_t heads,
    float rms_eps) {
    const uint64_t head_groups =
        (static_cast<uint64_t>(heads) + kM5GdpFastRmsWarps - 1ull) /
        kM5GdpFastRmsWarps;
    const uint64_t linear = static_cast<uint64_t>(blockIdx.x);
    const uint64_t token = linear / head_groups;
    if (token >= tokens) {
        return;
    }
    const unsigned tid = threadIdx.x;
    __shared__ int shared_valid;
    if (tid == 0u) {
        shared_valid = m5_gdp_token_valid(
            seq_slots, query_lens, tokens, num_seqs, num_slots, token)
            ? 1 : 0;
    }
    __syncthreads();
    if (shared_valid == 0) {
        return;
    }
    const unsigned warp = tid >> 5u;
    const unsigned lane = tid & 31u;
    const uint64_t head =
        (linear % head_groups) * kM5GdpFastRmsWarps + warp;
    if (head >= heads) {
        return;
    }
    const uint64_t out_dim =
        static_cast<uint64_t>(heads) * kM5GdpFastValueDim;
    const uint64_t channel =
        head * kM5GdpFastValueDim + static_cast<uint64_t>(lane) * 2ull;
    const uint64_t index = token * out_dim + channel;
    const float2 raw = *reinterpret_cast<const float2*>(o_raw + index);
    const float gate0 = m5_load_f32(DT, gate, index);
    const float gate1 = m5_load_f32(DT, gate, index + 1ull);
    const float gated0 = raw.x * m5_gdp_fast_silu(gate0);
    const float gated1 = raw.y * m5_gdp_fast_silu(gate1);
    float sum_sq = gated0 * gated0 + gated1 * gated1;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    const float rstd = rsqrtf(
        sum_sq * (1.0f / static_cast<float>(kM5GdpFastValueDim)) + rms_eps);
    const float weight0 = m5_load_f32(DT, norm_weight, channel);
    const float weight1 = m5_load_f32(DT, norm_weight, channel + 1ull);
    m5_store_f32(DT, out, index, (gated0 * rstd) * weight0);
    m5_store_f32(DT, out, index + 1ull, (gated1 * rstd) * weight1);
}

inline bool m5_gdp_fast_eligible(uint32_t dtype,
                                 uint64_t num_seqs,
                                 uint64_t tokens,
                                 uint64_t heads,
                                 uint32_t householder,
                                 uint32_t key_dim,
                                 uint32_t value_dim,
                                 uint32_t kernel,
                                 const float* workspace) {
    if (workspace == nullptr || num_seqs == 0 || tokens == 0 || heads == 0 ||
        householder != kM5GdpFastRank || key_dim != kM5GdpFastKeyDim ||
        value_dim != kM5GdpFastValueDim ||
        kernel != kM5GdpFastConvKernel) {
        return false;
    }
    if (dtype != KESTREL_DTYPE_F32 && dtype != KESTREL_DTYPE_F16 &&
        dtype != KESTREL_DTYPE_BF16) {
        return false;
    }
    const uint64_t conv_dim = heads * 704ull;
    const uint64_t c_blocks = (conv_dim + kM5GdpFastConvThreads - 1ull) /
                              kM5GdpFastConvThreads;
    const uint64_t conv_grid = num_seqs * c_blocks;
    const uint64_t rec_grid =
        num_seqs * heads * kM5GdpFastVTilesPerHead;
    const uint64_t head_groups =
        (heads + kM5GdpFastRmsWarps - 1ull) / kM5GdpFastRmsWarps;
    const uint64_t rms_grid = tokens * head_groups;
    return conv_grid <= 0x7FFFFFFFull &&
           rec_grid <= 0x7FFFFFFFull &&
           rms_grid <= 0x7FFFFFFFull;
}

template <uint32_t DT>
KestrelStatus launch_m5_gdp_fast(const void* q,
                                const void* k,
                                const void* v,
                                const void* gate,
                                const void* decay,
                                const void* beta,
                                const void* conv_weight,
                                const void* dt_bias,
                                const void* a_log,
                                const void* norm_weight,
                                void* out,
                                void* conv_state,
                                void* ssm_state,
                                const void* seq_slots,
                                const void* query_lens,
                                uint64_t tokens,
                                uint64_t num_seqs,
                                uint64_t num_slots,
                                uint32_t heads,
                                float decay_lower_bound,
                                bool has_lower_bound,
                                float rms_eps,
                                float l2norm_eps,
                                float* workspace,
                                cudaStream_t stream) {
    const uint64_t conv_dim = static_cast<uint64_t>(heads) * 704ull;
    float* conv_out = workspace;
    float* o_out = workspace + tokens * conv_dim;
    const uint64_t c_blocks64 =
        (conv_dim + kM5GdpFastConvThreads - 1ull) /
        kM5GdpFastConvThreads;
    const uint32_t c_blocks = static_cast<uint32_t>(c_blocks64);
    const uint64_t conv_grid = num_seqs * c_blocks64;
    m5_gdp_conv_fast_kernel<DT>
        <<<static_cast<unsigned>(conv_grid), kM5GdpFastConvThreads, 0,
           stream>>>(
            q, k, v, conv_weight, conv_out, conv_state, seq_slots,
            query_lens, tokens, num_seqs, num_slots, heads, c_blocks);
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t rec_grid =
        num_seqs * heads * kM5GdpFastVTilesPerHead;
    m5_gdp_recurrence_fast_kernel<DT>
        <<<static_cast<unsigned>(rec_grid), kM5GdpFastRecThreads, 0,
           stream>>>(
            conv_out, decay, beta, static_cast<const float*>(dt_bias),
            static_cast<const float*>(a_log), static_cast<float*>(ssm_state),
            seq_slots, query_lens, tokens, num_seqs, num_slots, heads,
            decay_lower_bound, has_lower_bound, l2norm_eps, o_out);
    status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t head_groups =
        (static_cast<uint64_t>(heads) + kM5GdpFastRmsWarps - 1ull) /
        kM5GdpFastRmsWarps;
    const uint64_t rms_grid = tokens * head_groups;
    m5_gdp_rmsnorm_fast_kernel<DT>
        <<<static_cast<unsigned>(rms_grid), kM5GdpFastRmsThreads, 0,
           stream>>>(
            o_out, gate, norm_weight, out, seq_slots, query_lens, tokens,
            num_seqs, num_slots, heads, rms_eps);
    return check_kernel_launch();
}

}  // namespace

KestrelStatus launch_m5_gdp(uint32_t dtype,
                           const void* q,
                           const void* k,
                           const void* v,
                           const void* gate,
                           const void* decay,
                           const void* beta,
                           const void* conv_weight,
                           const void* dt_bias,
                           const void* a_log,
                           const void* norm_weight,
                           void* out,
                           void* conv_state,
                           void* ssm_state,
                           const void* seq_slots,
                           const void* query_lens,
                           uint64_t tokens,
                           uint64_t num_seqs,
                           uint64_t num_slots,
                           uint32_t heads,
                           uint32_t householder,
                           uint32_t key_dim,
                           uint32_t value_dim,
                           uint32_t kernel,
                           float decay_lower_bound,
                           bool has_lower_bound,
                           float rms_eps,
                           float l2norm_eps,
                           float* workspace,
                           cudaStream_t stream) {
    if (num_seqs == 0) {
        return KESTREL_OK;
    }
    if (num_seqs > 0x7FFFFFFFull || workspace == nullptr ||
        seq_slots == nullptr || query_lens == nullptr) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (m5_gdp_fast_eligible(dtype, num_seqs, tokens, heads, householder,
                             key_dim, value_dim, kernel, workspace)) {
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                return launch_m5_gdp_fast<KESTREL_DTYPE_F32>(
                    q, k, v, gate, decay, beta, conv_weight, dt_bias, a_log,
                    norm_weight, out, conv_state, ssm_state, seq_slots,
                    query_lens, tokens, num_seqs, num_slots, heads,
                    decay_lower_bound, has_lower_bound, rms_eps, l2norm_eps,
                    workspace, stream);
            case KESTREL_DTYPE_F16:
                return launch_m5_gdp_fast<KESTREL_DTYPE_F16>(
                    q, k, v, gate, decay, beta, conv_weight, dt_bias, a_log,
                    norm_weight, out, conv_state, ssm_state, seq_slots,
                    query_lens, tokens, num_seqs, num_slots, heads,
                    decay_lower_bound, has_lower_bound, rms_eps, l2norm_eps,
                    workspace, stream);
            case KESTREL_DTYPE_BF16:
                return launch_m5_gdp_fast<KESTREL_DTYPE_BF16>(
                    q, k, v, gate, decay, beta, conv_weight, dt_bias, a_log,
                    norm_weight, out, conv_state, ssm_state, seq_slots,
                    query_lens, tokens, num_seqs, num_slots, heads,
                    decay_lower_bound, has_lower_bound, rms_eps, l2norm_eps,
                    workspace, stream);
            default:
                break;
        }
    }
    m5_gdp_kernel<<<static_cast<unsigned>(num_seqs), 128, 0, stream>>>(
        dtype, q, k, v, gate, decay, beta, conv_weight, dt_bias, a_log,
        norm_weight, out, conv_state, ssm_state, seq_slots, query_lens,
        tokens, num_seqs, num_slots, heads, householder, key_dim, value_dim,
        kernel, decay_lower_bound, has_lower_bound, rms_eps, l2norm_eps,
        workspace);
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia