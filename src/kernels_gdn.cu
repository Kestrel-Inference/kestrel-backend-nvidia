#include "kernels.h"

#include "kernels_common.cuh"
#include "kernels_gdn_fast.h"

#include <cstddef>
#include <cstdint>

namespace kestrel_nvidia {

namespace {

constexpr unsigned kGdnStateThreads = 256;

template <typename T>
__global__ void gdn_conv_kernel(const T* __restrict__ qkv,
                                const T* __restrict__ conv_weight,
                                T* __restrict__ conv_state,
                                float* __restrict__ conv_out,
                                uint64_t token_index,
                                uint64_t slot,
                                uint64_t conv_dim,
                                uint64_t kernel,
                                uint64_t history) {
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t channel = static_cast<size_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
         channel < conv_dim; channel += grid_stride) {
        const float current =
            to_float(qkv[static_cast<size_t>(token_index * conv_dim + channel)]);
        const size_t weight_base = channel * kernel;
        float sum = 0.0f;
        if (history > 0) {
            const size_t history_base =
                (static_cast<size_t>(slot) * conv_dim + channel) * history;
            for (uint64_t lag = 0; lag + 1 < kernel; ++lag) {
                const float weight =
                    to_float(conv_weight[weight_base + lag]);
                const float history_value =
                    to_float(conv_state[history_base + lag]);
                sum = fmaf(weight, history_value, sum);
            }
            const float current_weight =
                to_float(conv_weight[weight_base + kernel - 1]);
            sum = fmaf(current_weight, current, sum);
            for (uint64_t lag = 0; lag + 1 < history; ++lag) {
                conv_state[history_base + lag] =
                    conv_state[history_base + lag + 1];
            }
            store_float(conv_state + history_base + history - 1, current);
        } else {
            const float current_weight =
                to_float(conv_weight[weight_base + kernel - 1]);
            sum = fmaf(current_weight, current, sum);
        }
        const float conv_value = sum;
        conv_out[channel] = silu_f32(conv_value);
    }
}

/* Multi-token causal depthwise conv for GDN prefill. Each thread processes one
 * channel over all tokens of a sequence, keeping short conv histories in
 * registers and shifting conv_state in place only for unusually long kernels. */
constexpr uint64_t kGdnConvRegisterHistoryCap = 16;

template <typename T>
__global__ void gdn_conv_multi_kernel(const T* __restrict__ qkv,
                                      const T* __restrict__ conv_weight,
                                      T* __restrict__ conv_state,
                                      float* __restrict__ conv_out,
                                      SeqLaunchMetadata meta,
                                      uint64_t conv_dim,
                                      uint64_t kernel,
                                      uint64_t history) {
    uint64_t token_offset = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    resolve_seq_launch_metadata(meta, &token_offset, &seq_len, &slot);
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t channel = static_cast<size_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
         channel < conv_dim; channel += grid_stride) {
        const size_t weight_base = channel * kernel;
        if (history > 0 && history <= kGdnConvRegisterHistoryCap) {
            const size_t history_base =
                (static_cast<size_t>(slot) * conv_dim + channel) * history;
            T local_history[kGdnConvRegisterHistoryCap];
            for (uint64_t lag = 0; lag < history; ++lag) {
                local_history[lag] = conv_state[history_base + lag];
            }
            for (uint64_t pos = 0; pos < seq_len; ++pos) {
                const size_t token_index =
                    static_cast<size_t>(token_offset + pos);
                const float current =
                    to_float(qkv[token_index * conv_dim + channel]);
                float sum = 0.0f;
                for (uint64_t lag = 0; lag < history; ++lag) {
                    const float weight =
                        to_float(conv_weight[weight_base + lag]);
                    const float history_value = to_float(local_history[lag]);
                    sum = fmaf(weight, history_value, sum);
                }
                const float current_weight =
                    to_float(conv_weight[weight_base + kernel - 1]);
                sum = fmaf(current_weight, current, sum);
                for (uint64_t lag = 0; lag + 1 < history; ++lag) {
                    local_history[lag] = local_history[lag + 1];
                }
                store_float(local_history + history - 1, current);
                conv_out[token_index * conv_dim + channel] = silu_f32(sum);
            }
            for (uint64_t lag = 0; lag < history; ++lag) {
                conv_state[history_base + lag] = local_history[lag];
            }
        } else if (history > 0) {
            const size_t history_base =
                (static_cast<size_t>(slot) * conv_dim + channel) * history;
            for (uint64_t pos = 0; pos < seq_len; ++pos) {
                const size_t token_index =
                    static_cast<size_t>(token_offset + pos);
                const float current =
                    to_float(qkv[token_index * conv_dim + channel]);
                float sum = 0.0f;
                for (uint64_t lag = 0; lag + 1 < kernel; ++lag) {
                    const float weight =
                        to_float(conv_weight[weight_base + lag]);
                    const float history_value =
                        to_float(conv_state[history_base + lag]);
                    sum = fmaf(weight, history_value, sum);
                }
                const float current_weight =
                    to_float(conv_weight[weight_base + kernel - 1]);
                sum = fmaf(current_weight, current, sum);
                for (uint64_t lag = 0; lag + 1 < history; ++lag) {
                    conv_state[history_base + lag] =
                        conv_state[history_base + lag + 1];
                }
                store_float(conv_state + history_base + history - 1, current);
                conv_out[token_index * conv_dim + channel] = silu_f32(sum);
            }
        } else {
            const float current_weight =
                to_float(conv_weight[weight_base + kernel - 1]);
            for (uint64_t pos = 0; pos < seq_len; ++pos) {
                const size_t token_index =
                    static_cast<size_t>(token_offset + pos);
                const float current =
                    to_float(qkv[token_index * conv_dim + channel]);
                float sum = 0.0f;
                sum = fmaf(current_weight, current, sum);
                conv_out[token_index * conv_dim + channel] = silu_f32(sum);
            }
        }
    }
}

__global__ void gdn_norm_kernel(const float* __restrict__ conv_out,
                                float* __restrict__ q_norm,
                                float* __restrict__ k_norm,
                                uint64_t k_heads,
                                uint64_t k_dim,
                                float l2norm_eps) {
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t k_total = static_cast<size_t>(k_heads * k_dim);
    const double eps_f = static_cast<double>(l2norm_eps);
    const double sqrt_k_dim = sqrt(static_cast<double>(k_dim));
    for (size_t head = static_cast<size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
         head < k_heads; head += grid_stride) {
        const size_t base = head * k_dim;
        double q_sq = 0.0;
        double k_sq = 0.0;
        for (uint64_t d = 0; d < k_dim; ++d) {
            const double qv = static_cast<double>(conv_out[base + d]);
            const double kv =
                static_cast<double>(conv_out[k_total + base + d]);
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        const double q_scale = 1.0 / sqrt(q_sq + eps_f) / sqrt_k_dim;
        const double k_scale = 1.0 / sqrt(k_sq + eps_f);
        for (uint64_t d = 0; d < k_dim; ++d) {
            q_norm[base + d] = static_cast<float>(
                static_cast<double>(conv_out[base + d]) * q_scale);
            k_norm[base + d] = static_cast<float>(
                static_cast<double>(conv_out[k_total + base + d]) * k_scale);
        }
    }
}

/* Parallel block-per-value-head GDN state update. Each block normalizes the
 * k-head q/k slices into shared memory, updates the recurrent state with all
 * threads cooperating over (k, dim) elements, and writes the gated RMSNorm
 * output. */
template <typename T>
__global__ void gdn_state_kernel(const T* __restrict__ z,
                                 const T* __restrict__ b,
                                 const T* __restrict__ a,
                                 const T* __restrict__ norm_weight,
                                 const float* __restrict__ dt_bias,
                                 const float* __restrict__ a_log,
                                 const float* __restrict__ conv_out,
                                 float* __restrict__ ssm_state,
                                 T* __restrict__ out,
                                 SeqLaunchMetadata meta,
                                 uint64_t conv_stride,
                                 uint64_t num_k_heads,
                                 uint64_t num_v_heads,
                                 uint64_t k_dim,
                                 uint64_t v_dim,
                                 float rms_eps,
                                 float l2norm_eps,
                                 int sigmoid_gate) {
    uint64_t token_offset = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    resolve_seq_launch_metadata(meta, &token_offset, &seq_len, &slot);
    extern __shared__ unsigned char smem_raw[];
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    float* s_part = reinterpret_cast<float*>(smem_raw);
    float* s_delta = s_part + block_threads;
    float* s_o = s_delta + v_dim;
    float* s_q = s_o + v_dim;
    float* s_k = s_q + k_dim;
    float* s_meta = s_k + k_dim;
    const uint64_t float_count =
        static_cast<uint64_t>(block_threads) + 2 * v_dim + 2 * k_dim + 8;
    const uint64_t float_bytes = float_count * sizeof(float);
    const uintptr_t dbl_addr =
        (reinterpret_cast<uintptr_t>(smem_raw) + float_bytes + 7u) &
        ~static_cast<uintptr_t>(7u);
    double* s_red = reinterpret_cast<double*>(dbl_addr);
    double* s_scales = s_red + block_threads;
    const uint64_t repeat = num_v_heads / num_k_heads;
    const size_t k_total = static_cast<size_t>(num_k_heads * k_dim);
    const size_t v_total = static_cast<size_t>(num_v_heads * v_dim);
    for (uint64_t v_head = blockIdx.x; v_head < num_v_heads;
         v_head += gridDim.x) {
        const uint64_t k_head = v_head / repeat;
        const size_t k_base = static_cast<size_t>(k_head * k_dim);
        const size_t v_base = static_cast<size_t>(v_head * v_dim);
        for (uint64_t pos = 0; pos < seq_len; ++pos) {
            const uint64_t token_index = token_offset + pos;
            const size_t conv_base =
                static_cast<size_t>(token_index * conv_stride);
            for (uint64_t i = tid; i < k_dim; i += block_threads) {
                s_q[i] = conv_out[conv_base + k_base + i];
                s_k[i] = conv_out[conv_base + k_total + k_base + i];
            }
            if (tid == 0) {
                const float beta_value =
                    to_float(b[static_cast<size_t>(
                        token_index * num_v_heads + v_head)]);
                const float a_value =
                    to_float(a[static_cast<size_t>(
                        token_index * num_v_heads + v_head)]);
                const float dt_value = dt_bias[v_head];
                const float a_log_value = a_log[v_head];
                const float softplus_value =
                    softplus_f32(a_value + dt_value);
                const double exponent =
                    -(exp(static_cast<double>(a_log_value)) *
                      static_cast<double>(softplus_value));
                s_meta[0] = sigmoid_f32(beta_value);
                s_meta[1] = static_cast<float>(exp(exponent));
            }
            __syncthreads();
        const float beta = s_meta[0];
        const float decay = s_meta[1];
        double q_sq = 0.0;
        double k_sq = 0.0;
        for (uint64_t i = tid; i < k_dim; i += block_threads) {
            const double qv = static_cast<double>(s_q[i]);
            const double kv = static_cast<double>(s_k[i]);
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        s_red[tid] = q_sq;
        __syncthreads();
        for (unsigned offset = block_threads / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                s_red[tid] += s_red[tid + offset];
            }
            __syncthreads();
        }
        const double q_total = s_red[0];
        __syncthreads();
        s_red[tid] = k_sq;
        __syncthreads();
        for (unsigned offset = block_threads / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                s_red[tid] += s_red[tid + offset];
            }
            __syncthreads();
        }
        const double k_total_sq = s_red[0];
        if (tid == 0) {
            s_scales[0] = 1.0 /
                          sqrt(q_total +
                               static_cast<double>(l2norm_eps)) /
                          sqrt(static_cast<double>(k_dim));
            s_scales[1] =
                1.0 / sqrt(k_total_sq + static_cast<double>(l2norm_eps));
        }
        __syncthreads();
        const double q_scale = s_scales[0];
        const double k_scale = s_scales[1];
        for (uint64_t i = tid; i < k_dim; i += block_threads) {
            s_q[i] = static_cast<float>(
                static_cast<double>(s_q[i]) * q_scale);
            s_k[i] = static_cast<float>(
                static_cast<double>(s_k[i]) * k_scale);
        }
        __syncthreads();
        const size_t state_base =
            (static_cast<size_t>(slot) * num_v_heads + v_head) *
            static_cast<size_t>(k_dim * v_dim);
        if (v_dim <= block_threads) {
            const uint64_t k_parts = block_threads / v_dim;
            const uint64_t active = k_parts * v_dim;
            if (tid < active) {
                const uint64_t dim = tid % v_dim;
                const uint64_t kp = tid / v_dim;
                float kv_part = 0.0f;
                for (uint64_t k = kp; k < k_dim; k += k_parts) {
                    const size_t idx =
                        state_base +
                        static_cast<size_t>(k * v_dim + dim);
                    const float decayed = ssm_state[idx] * decay;
                    ssm_state[idx] = decayed;
                    kv_part = fmaf(s_k[k], decayed, kv_part);
                }
                s_part[tid] = kv_part;
            }
            __syncthreads();
            if (tid < v_dim) {
                float kv = 0.0f;
                for (uint64_t kp = 0; kp < k_parts; ++kp) {
                    kv += s_part[kp * v_dim + tid];
                }
                const float v_value =
                    conv_out[conv_base + 2 * k_total + v_base + tid];
                s_delta[tid] = (v_value - kv) * beta;
            }
            __syncthreads();
            if (tid < active) {
                const uint64_t dim = tid % v_dim;
                const uint64_t kp = tid / v_dim;
                const float delta = s_delta[dim];
                float o_part = 0.0f;
                for (uint64_t k = kp; k < k_dim; k += k_parts) {
                    const size_t idx =
                        state_base +
                        static_cast<size_t>(k * v_dim + dim);
                    const float updated =
                        fmaf(s_k[k], delta, ssm_state[idx]);
                    ssm_state[idx] = updated;
                    o_part = fmaf(s_q[k], updated, o_part);
                }
                s_part[tid] = o_part;
            }
            __syncthreads();
            if (tid < v_dim) {
                float o_value = 0.0f;
                for (uint64_t kp = 0; kp < k_parts; ++kp) {
                    o_value += s_part[kp * v_dim + tid];
                }
                s_o[tid] = o_value;
            }
            __syncthreads();
        } else {
            for (uint64_t dim = tid; dim < v_dim; dim += block_threads) {
                float kv = 0.0f;
                for (uint64_t k = 0; k < k_dim; ++k) {
                    const size_t idx =
                        state_base +
                        static_cast<size_t>(k * v_dim + dim);
                    const float decayed = ssm_state[idx] * decay;
                    ssm_state[idx] = decayed;
                    kv = fmaf(s_k[k], decayed, kv);
                }
                const float v_value =
                    conv_out[conv_base + 2 * k_total + v_base + dim];
                s_delta[dim] = (v_value - kv) * beta;
            }
            __syncthreads();
            for (uint64_t dim = tid; dim < v_dim; dim += block_threads) {
                const float delta = s_delta[dim];
                float o_value = 0.0f;
                for (uint64_t k = 0; k < k_dim; ++k) {
                    const size_t idx =
                        state_base +
                        static_cast<size_t>(k * v_dim + dim);
                    const float updated =
                        fmaf(s_k[k], delta, ssm_state[idx]);
                    ssm_state[idx] = updated;
                    o_value = fmaf(s_q[k], updated, o_value);
                }
                s_o[dim] = o_value;
            }
            __syncthreads();
        }
        double sum_sq = 0.0;
        for (uint64_t dim = tid; dim < v_dim; dim += block_threads) {
            const double value = static_cast<double>(s_o[dim]);
            sum_sq += value * value;
        }
        s_red[tid] = sum_sq;
        __syncthreads();
        for (unsigned offset = block_threads / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                s_red[tid] += s_red[tid + offset];
            }
            __syncthreads();
        }
        const double inv_scale =
            1.0 / sqrt(s_red[0] / static_cast<double>(v_dim) +
                       static_cast<double>(rms_eps));
        __syncthreads();
        for (uint64_t dim = tid; dim < v_dim; dim += block_threads) {
            const double o_value = static_cast<double>(s_o[dim]);
            const float z_value = to_float(
                z[static_cast<size_t>(token_index * v_total + v_base + dim)]);
            const float gate =
                sigmoid_gate != 0 ? sigmoid_f32(z_value) : silu_f32(z_value);
            const double gamma =
                static_cast<double>(to_float(norm_weight[dim]));
            const double value =
                o_value * inv_scale * gamma * static_cast<double>(gate);
            store_float(
                out + static_cast<size_t>(token_index * v_total + v_base +
                                          dim),
                static_cast<float>(value));
        }
        __syncthreads();
        }
    }
}

/* Register-cached GDN state update: each thread keeps its SPT state values
 * in registers so the recurrent state is read once and written once, and
 * norm reductions use warp shuffles instead of full-block trees. */
template <typename T, int SPT>
__global__ void gdn_state_kernel_cached(const T* __restrict__ z,
                                        const T* __restrict__ b,
                                        const T* __restrict__ a,
                                        const T* __restrict__ norm_weight,
                                        const float* __restrict__ dt_bias,
                                        const float* __restrict__ a_log,
                                        const float* __restrict__ conv_out,
                                        float* __restrict__ ssm_state,
                                        T* __restrict__ out,
                                        SeqLaunchMetadata meta,
                                        uint64_t conv_stride,
                                        uint64_t num_k_heads,
                                        uint64_t num_v_heads,
                                        uint64_t k_dim,
                                        uint64_t v_dim,
                                        float rms_eps,
                                        float l2norm_eps,
                                        int sigmoid_gate) {
    uint64_t token_offset = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    resolve_seq_launch_metadata(meta, &token_offset, &seq_len, &slot);
    extern __shared__ unsigned char smem_raw[];
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = (block_threads + 31u) >> 5;
    float* s_part = reinterpret_cast<float*>(smem_raw);
    float* s_delta = s_part + block_threads;
    float* s_o = s_delta + v_dim;
    float* s_q = s_o + v_dim;
    float* s_k = s_q + k_dim;
    float* s_meta = s_k + k_dim;
    const uint64_t float_count =
        static_cast<uint64_t>(block_threads) + 2 * v_dim + 2 * k_dim + 8;
    const uint64_t float_bytes = float_count * sizeof(float);
    const uintptr_t dbl_addr =
        (reinterpret_cast<uintptr_t>(smem_raw) + float_bytes + 7u) &
        ~static_cast<uintptr_t>(7u);
    double* s_red = reinterpret_cast<double*>(dbl_addr);
    const uint64_t repeat = num_v_heads / num_k_heads;
    const size_t k_total = static_cast<size_t>(num_k_heads * k_dim);
    const size_t v_total = static_cast<size_t>(num_v_heads * v_dim);
    const uint64_t k_parts = block_threads / v_dim;
    const uint64_t active = k_parts * v_dim;
    for (uint64_t v_head = blockIdx.x; v_head < num_v_heads;
         v_head += gridDim.x) {
        const uint64_t k_head = v_head / repeat;
        const size_t k_base = static_cast<size_t>(k_head * k_dim);
        const size_t v_base = static_cast<size_t>(v_head * v_dim);
        const size_t state_base =
            (static_cast<size_t>(slot) * num_v_heads + v_head) *
            static_cast<size_t>(k_dim * v_dim);
        float st[SPT];
        const uint64_t dim = tid % v_dim;
        const uint64_t kp = tid / v_dim;
        if (tid < active) {
#pragma unroll
            for (int s = 0; s < SPT; ++s) {
                const uint64_t k =
                    kp + static_cast<uint64_t>(s) * k_parts;
                st[s] = ssm_state[state_base +
                                  static_cast<size_t>(k * v_dim + dim)];
            }
        }
        for (uint64_t pos = 0; pos < seq_len; ++pos) {
            const uint64_t token_index = token_offset + pos;
            const size_t conv_base =
                static_cast<size_t>(token_index * conv_stride);
            for (uint64_t i = tid; i < k_dim; i += block_threads) {
                s_q[i] = conv_out[conv_base + k_base + i];
                s_k[i] = conv_out[conv_base + k_total + k_base + i];
            }
            if (tid == 0) {
                const float beta_value =
                    to_float(b[token_index * num_v_heads + v_head]);
                const float a_value =
                    to_float(a[token_index * num_v_heads + v_head]);
                const float dt_value = dt_bias[v_head];
                const float a_log_value = a_log[v_head];
                const float softplus_value =
                    softplus_f32(a_value + dt_value);
                const double exponent =
                    -(exp(static_cast<double>(a_log_value)) *
                      static_cast<double>(softplus_value));
                s_meta[0] = sigmoid_f32(beta_value);
                s_meta[1] = static_cast<float>(exp(exponent));
            }
            __syncthreads();
            const float beta = s_meta[0];
            const float decay = s_meta[1];
            double q_sq = 0.0;
            double k_sq = 0.0;
            for (uint64_t i = tid; i < k_dim; i += block_threads) {
                const double qv = static_cast<double>(s_q[i]);
                const double kv = static_cast<double>(s_k[i]);
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            q_sq = warp_reduce_sum_f64(q_sq);
            k_sq = warp_reduce_sum_f64(k_sq);
            if (lane == 0) {
                s_red[warp] = q_sq;
                s_red[warps + warp] = k_sq;
            }
            __syncthreads();
            if (tid == 0) {
                double q_total = 0.0;
                double k_total_sq = 0.0;
                for (unsigned w = 0; w < warps; ++w) {
                    q_total += s_red[w];
                    k_total_sq += s_red[warps + w];
                }
                s_red[0] = 1.0 / sqrt(q_total +
                                      static_cast<double>(l2norm_eps)) /
                           sqrt(static_cast<double>(k_dim));
                s_red[1] = 1.0 / sqrt(k_total_sq +
                                      static_cast<double>(l2norm_eps));
            }
            __syncthreads();
            const double q_scale = s_red[0];
            const double k_scale = s_red[1];
            for (uint64_t i = tid; i < k_dim; i += block_threads) {
                s_q[i] = static_cast<float>(
                    static_cast<double>(s_q[i]) * q_scale);
                s_k[i] = static_cast<float>(
                    static_cast<double>(s_k[i]) * k_scale);
            }
            __syncthreads();
            if (tid < active) {
#pragma unroll
                for (int s = 0; s < SPT; ++s) {
                    st[s] = st[s] * decay;
                }
                float kv_part = 0.0f;
#pragma unroll
                for (int s = 0; s < SPT; ++s) {
                    const uint64_t k =
                        kp + static_cast<uint64_t>(s) * k_parts;
                    kv_part = fmaf(s_k[k], st[s], kv_part);
                }
                s_part[tid] = kv_part;
            }
            __syncthreads();
            if (tid < v_dim) {
                float kv = 0.0f;
                for (uint64_t p = 0; p < k_parts; ++p) {
                    kv += s_part[p * v_dim + tid];
                }
                const float v_value =
                    conv_out[conv_base + 2 * k_total + v_base + tid];
                s_delta[tid] = (v_value - kv) * beta;
            }
            __syncthreads();
            if (tid < active) {
                const float delta = s_delta[dim];
                float o_part = 0.0f;
#pragma unroll
                for (int s = 0; s < SPT; ++s) {
                    const uint64_t k =
                        kp + static_cast<uint64_t>(s) * k_parts;
                    const float updated = fmaf(s_k[k], delta, st[s]);
                    st[s] = updated;
                    o_part = fmaf(s_q[k], updated, o_part);
                }
                s_part[tid] = o_part;
            }
            __syncthreads();
            if (tid < v_dim) {
                float o_value = 0.0f;
                for (uint64_t p = 0; p < k_parts; ++p) {
                    o_value += s_part[p * v_dim + tid];
                }
                s_o[tid] = o_value;
            }
            __syncthreads();
            double sum_sq = 0.0;
            for (uint64_t d = tid; d < v_dim; d += block_threads) {
                const double value = static_cast<double>(s_o[d]);
                sum_sq += value * value;
            }
            sum_sq = warp_reduce_sum_f64(sum_sq);
            if (lane == 0) {
                s_red[warp] = sum_sq;
            }
            __syncthreads();
            if (tid == 0) {
                double total = 0.0;
                for (unsigned w = 0; w < warps; ++w) {
                    total += s_red[w];
                }
                s_red[0] = 1.0 / sqrt(total / static_cast<double>(v_dim) +
                                      static_cast<double>(rms_eps));
            }
            __syncthreads();
            const double inv_scale = s_red[0];
            for (uint64_t d = tid; d < v_dim; d += block_threads) {
                const double o_value = static_cast<double>(s_o[d]);
                const float z_value =
                    to_float(z[token_index * v_total + v_base + d]);
                const float gate = sigmoid_gate != 0 ? sigmoid_f32(z_value)
                                                      : silu_f32(z_value);
                const double gamma =
                    static_cast<double>(to_float(norm_weight[d]));
                const double value =
                    o_value * inv_scale * gamma * static_cast<double>(gate);
                store_float(out + token_index * v_total + v_base + d,
                            static_cast<float>(value));
            }
            __syncthreads();
        }
        if (tid < active && seq_len > 0) {
#pragma unroll
            for (int s = 0; s < SPT; ++s) {
                const uint64_t k =
                    kp + static_cast<uint64_t>(s) * k_parts;
                const size_t idx =
                    state_base + static_cast<size_t>(k * v_dim + dim);
                ssm_state[idx] = st[s];
            }
        }
        __syncthreads();
    }
}

/* Fallback single-thread-per-value-head state kernel for abnormally large
 * shared-memory dimensions. */
template <typename T>
__global__ void gdn_state_kernel_fallback(const T* __restrict__ z,
                                        const T* __restrict__ b,
                                        const T* __restrict__ a,
                                        const T* __restrict__ norm_weight,
                                        const float* __restrict__ dt_bias,
                                        const float* __restrict__ a_log,
                                        const float* __restrict__ conv_out,
                                        const float* __restrict__ q_norm,
                                        const float* __restrict__ k_norm,
                                        float* __restrict__ kv_delta,
                                        float* __restrict__ o_tmp,
                                        float* __restrict__ ssm_state,
                                        T* __restrict__ out,
                                        uint64_t token_index,
                                        uint64_t slot,
                                        uint64_t num_k_heads,
                                        uint64_t num_v_heads,
                                        uint64_t k_dim,
                                        uint64_t v_dim,
                                        float rms_eps,
                                        int sigmoid_gate) {
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const uint64_t repeat = num_v_heads / num_k_heads;
    const size_t k_total = static_cast<size_t>(num_k_heads * k_dim);
    const size_t v_total = static_cast<size_t>(num_v_heads * v_dim);
    for (size_t v_head = static_cast<size_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
         v_head < num_v_heads; v_head += grid_stride) {
        const uint64_t k_head_index = v_head / repeat;
        const size_t k_base = static_cast<size_t>(k_head_index * k_dim);
        const size_t v_base = v_head * static_cast<size_t>(v_dim);
        const float beta =
            sigmoid_f32(to_float(b[static_cast<size_t>(
                token_index * num_v_heads + v_head)]));
        const float a_value =
            to_float(a[static_cast<size_t>(token_index * num_v_heads +
                                           v_head)]);
        const float dt_value = dt_bias[v_head];
        const float a_log_value = a_log[v_head];
        const float softplus_value = softplus_f32(a_value + dt_value);
        const double exponent =
            -(exp(static_cast<double>(a_log_value)) *
              static_cast<double>(softplus_value));
        const float decay = static_cast<float>(exp(exponent));
        const size_t state_base =
            (static_cast<size_t>(slot) * num_v_heads + v_head) *
            static_cast<size_t>(k_dim * v_dim);
        const size_t state_size = static_cast<size_t>(k_dim * v_dim);
        for (size_t idx = 0; idx < state_size; ++idx) {
            ssm_state[state_base + idx] *= decay;
        }
        for (uint64_t dim = 0; dim < v_dim; ++dim) {
            double sum = 0.0;
            for (uint64_t k_idx = 0; k_idx < k_dim; ++k_idx) {
                const size_t index =
                    state_base + static_cast<size_t>(k_idx * v_dim + dim);
                sum += static_cast<double>(k_norm[k_base + k_idx]) *
                       static_cast<double>(ssm_state[index]);
            }
            kv_delta[v_base + dim] = static_cast<float>(sum);
        }
        for (uint64_t dim = 0; dim < v_dim; ++dim) {
            const float v_value =
                conv_out[2 * k_total + static_cast<size_t>(v_base + dim)];
            const float kv_value = kv_delta[v_base + dim];
            kv_delta[v_base + dim] = (v_value - kv_value) * beta;
        }
        for (uint64_t k_idx = 0; k_idx < k_dim; ++k_idx) {
            const float k_value = k_norm[k_base + k_idx];
            for (uint64_t dim = 0; dim < v_dim; ++dim) {
                const size_t index =
                    state_base + static_cast<size_t>(k_idx * v_dim + dim);
                const float product = k_value * kv_delta[v_base + dim];
                ssm_state[index] = ssm_state[index] + product;
            }
        }
        for (uint64_t dim = 0; dim < v_dim; ++dim) {
            double sum = 0.0;
            for (uint64_t k_idx = 0; k_idx < k_dim; ++k_idx) {
                const size_t index =
                    state_base + static_cast<size_t>(k_idx * v_dim + dim);
                sum += static_cast<double>(q_norm[k_base + k_idx]) *
                       static_cast<double>(ssm_state[index]);
            }
            o_tmp[v_base + dim] = static_cast<float>(sum);
        }
        double sum_sq = 0.0;
        for (uint64_t dim = 0; dim < v_dim; ++dim) {
            const double value = static_cast<double>(o_tmp[v_base + dim]);
            sum_sq += value * value;
        }
        const double inv_scale = 1.0 / sqrt(
            sum_sq / static_cast<double>(v_dim) +
            static_cast<double>(rms_eps));
        for (uint64_t dim = 0; dim < v_dim; ++dim) {
            const double o_value =
                static_cast<double>(o_tmp[v_base + dim]);
            const float z_value =
                to_float(z[static_cast<size_t>(token_index * v_total + v_base +
                                               dim)]);
            const float gate =
                sigmoid_gate != 0 ? sigmoid_f32(z_value) : silu_f32(z_value);
            const double gamma =
                static_cast<double>(to_float(norm_weight[dim]));
            const double value = o_value * inv_scale * gamma *
                                 static_cast<double>(gate);
            store_float(out + static_cast<size_t>(token_index * v_total +
                                                  v_base + dim),
                        static_cast<float>(value));
        }
    }
}

template <typename T>
KestrelStatus launch_gdn_typed(const T* qkv,
                              const T* z,
                              const T* b,
                              const T* a,
                              const T* conv_weight,
                              const float* dt_bias,
                              const float* a_log,
                              const T* norm_weight,
                              T* out,
                              T* conv_state,
                              float* ssm_state,
                              const uint32_t* seq_slots,
                              const uint32_t* query_lens,
                              int metadata_on_device,
                              uint32_t dtype,
                              uint64_t tokens,
                              uint64_t num_k_heads,
                              uint64_t num_v_heads,
                              uint64_t k_dim,
                              uint64_t v_dim,
                              uint64_t kernel,
                              uint64_t num_seqs,
                              float rms_eps,
                              float l2norm_eps,
                              int sigmoid_gate,
                              float* workspace,
                              size_t workspace_floats,
                              uint64_t conv_dim,
                              uint64_t history,
                              cudaStream_t stream) {
    const uint64_t k_total = num_k_heads * k_dim;
    const uint64_t v_total = num_v_heads * v_dim;
    const uint64_t extra_floats = 2 * k_total + 2 * v_total;
    const unsigned conv_blocks = grid_stride_blocks(
        static_cast<size_t>(conv_dim));
    const unsigned state_blocks =
        num_v_heads > 65535u ? 65535u : static_cast<unsigned>(num_v_heads);
    const uint64_t float_count =
        static_cast<uint64_t>(kGdnStateThreads) + 2 * v_dim + 2 * k_dim + 8;
    const uint64_t shared_bytes =
        float_count * sizeof(float) + 9u +
        (static_cast<uint64_t>(kGdnStateThreads) + 2) * sizeof(double);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    const bool fast_state =
        shared_bytes <= max_shared && k_dim <= 4096u && v_dim <= 4096u;
    int cached_spt = 0;
    if (fast_state && v_dim > 0 && v_dim <= kGdnStateThreads) {
        const uint64_t k_parts = kGdnStateThreads / v_dim;
        if (k_parts >= 1 && (k_dim % k_parts) == 0) {
            const uint64_t spt = k_dim / k_parts;
            switch (spt) {
                case 2:
                case 4:
                case 8:
                case 16:
                case 32:
                case 64:
                    cached_spt = static_cast<int>(spt);
                    break;
                default:
                    break;
            }
        }
    }
    const bool device_meta = metadata_on_device != 0;
    uint64_t multi_floats = 0;
    const bool multi_mode =
        fast_state && tokens > 0 &&
        gdn_multi_token_workspace_floats(tokens, conv_dim, extra_floats,
                                         &multi_floats) &&
        static_cast<uint64_t>(workspace_floats) >= multi_floats;
    const bool fast_device_ok =
        k_dim == 128 && v_dim == 128 && kernel == 4 && num_k_heads > 0 &&
        num_v_heads > 0 && num_v_heads <= 0x7FFFFFFFull &&
        num_seqs > 0 && num_seqs <= 65535u;
    /* Device-driven capture needs the fast-state multi-token layout or the
     * fused 128-dim fast path, which reads device metadata directly. */
    if (device_meta && !multi_mode && !fast_device_ok) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (device_meta && num_seqs == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (num_seqs > 0 &&
        gdn_fast_supported(k_dim, v_dim, kernel, num_v_heads)) {
        return launch_gdn_fast(
            qkv, z, b, a, conv_weight, dt_bias, a_log, norm_weight, out,
            conv_state, ssm_state, seq_slots, query_lens,
            metadata_on_device, dtype, tokens, num_k_heads, num_v_heads,
            k_dim, v_dim, kernel, num_seqs, rms_eps, l2norm_eps,
            sigmoid_gate, workspace, workspace_floats, stream);
    }
    const uint64_t conv_out_floats =
        multi_mode ? tokens * conv_dim : conv_dim;
    float* conv_out = workspace;
    float* q_norm = conv_out + conv_out_floats;
    float* k_norm = q_norm + k_total;
    float* kv_delta = k_norm + k_total;
    float* o_tmp = kv_delta + v_total;
    if (fast_state) {
        static thread_local DynamicSharedKernelCache shared_cache{};
        KestrelStatus shared_status = KESTREL_OK;
        if (cached_spt != 0) {
            switch (cached_spt) {
#define KESTREL_PREP_GDN_SPT(SPT)                                         \
                case SPT:                                                \
                    shared_status = ensure_kernel_dynamic_shared(        \
                        reinterpret_cast<const void*>(                   \
                            gdn_state_kernel_cached<T, SPT>),            \
                        static_cast<size_t>(shared_bytes), max_shared,   \
                        &shared_cache);                                  \
                    break;
                KESTREL_PREP_GDN_SPT(2)
                KESTREL_PREP_GDN_SPT(4)
                KESTREL_PREP_GDN_SPT(8)
                KESTREL_PREP_GDN_SPT(16)
                KESTREL_PREP_GDN_SPT(32)
                KESTREL_PREP_GDN_SPT(64)
#undef KESTREL_PREP_GDN_SPT
                default:
                    return KESTREL_ERR_INTERNAL;
            }
        } else {
            shared_status = ensure_kernel_dynamic_shared(
                reinterpret_cast<const void*>(gdn_state_kernel<T>),
                static_cast<size_t>(shared_bytes), max_shared,
                &shared_cache);
        }
        if (shared_status != KESTREL_OK) {
            return shared_status;
        }
    }
    const unsigned norm_blocks = grid_stride_blocks(
        static_cast<size_t>(num_k_heads));
    uint64_t token_index = 0;
    if (multi_mode) {
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            SeqLaunchMetadata meta{};
            if (device_meta) {
                meta.use_device = 1;
                meta.query_lens_device = query_lens;
                meta.seq_slots_device = seq_slots;
                meta.seq_index = seq;
            } else {
                const uint64_t slot = seq_slots[seq];
                const uint64_t seq_len = query_lens[seq];
                if (seq_len == 0) {
                    continue;
                }
                meta.token_offset = token_index;
                meta.seq_len = seq_len;
                meta.slot = slot;
            }
            gdn_conv_multi_kernel<T><<<conv_blocks, 256, 0, stream>>>(
                qkv, conv_weight, conv_state, conv_out, meta, conv_dim,
                kernel, history);
            KestrelStatus status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            if (cached_spt != 0) {
#define KESTREL_LAUNCH_GDN_MULTI_SPT(SPT)                                    \
    gdn_state_kernel_cached<T, SPT>                                         \
        <<<state_blocks, kGdnStateThreads,                                  \
           static_cast<size_t>(shared_bytes), stream>>>(                    \
            z, b, a, norm_weight, dt_bias, a_log, conv_out, ssm_state,      \
            out, meta, conv_dim, num_k_heads, num_v_heads, k_dim, v_dim,    \
            rms_eps, l2norm_eps, sigmoid_gate)
                switch (cached_spt) {
                    case 2:
                        KESTREL_LAUNCH_GDN_MULTI_SPT(2);
                        break;
                    case 4:
                        KESTREL_LAUNCH_GDN_MULTI_SPT(4);
                        break;
                    case 8:
                        KESTREL_LAUNCH_GDN_MULTI_SPT(8);
                        break;
                    case 16:
                        KESTREL_LAUNCH_GDN_MULTI_SPT(16);
                        break;
                    case 32:
                        KESTREL_LAUNCH_GDN_MULTI_SPT(32);
                        break;
                    default:
                        KESTREL_LAUNCH_GDN_MULTI_SPT(64);
                        break;
                }
#undef KESTREL_LAUNCH_GDN_MULTI_SPT
            } else {
                gdn_state_kernel<T>
                    <<<state_blocks, kGdnStateThreads,
                       static_cast<size_t>(shared_bytes), stream>>>(
                        z, b, a, norm_weight, dt_bias, a_log, conv_out,
                        ssm_state, out, meta, conv_dim, num_k_heads,
                        num_v_heads, k_dim, v_dim, rms_eps, l2norm_eps,
                        sigmoid_gate);
            }
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            if (!device_meta) {
                token_index += meta.seq_len;
            }
        }
        return KESTREL_OK;
    }
    for (uint64_t seq = 0; seq < num_seqs; ++seq) {
        const uint64_t slot = seq_slots[seq];
        const uint64_t seq_len = query_lens[seq];
        for (uint64_t pos = 0; pos < seq_len; ++pos) {
            gdn_conv_kernel<T><<<conv_blocks, 256, 0, stream>>>(
                qkv, conv_weight, conv_state, conv_out, token_index, slot,
                conv_dim, kernel, history);
            KestrelStatus status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            SeqLaunchMetadata meta{};
            meta.token_offset = token_index;
            meta.seq_len = 1;
            meta.slot = slot;
            if (cached_spt != 0) {
#define KESTREL_LAUNCH_GDN_SPT(SPT)                                        \
    gdn_state_kernel_cached<T, SPT>                                       \
        <<<state_blocks, kGdnStateThreads,                                \
           static_cast<size_t>(shared_bytes), stream>>>(                  \
            z, b, a, norm_weight, dt_bias, a_log, conv_out, ssm_state,    \
            out, meta, 0, num_k_heads, num_v_heads, k_dim, v_dim,         \
            rms_eps, l2norm_eps, sigmoid_gate)
                switch (cached_spt) {
                    case 2:
                        KESTREL_LAUNCH_GDN_SPT(2);
                        break;
                    case 4:
                        KESTREL_LAUNCH_GDN_SPT(4);
                        break;
                    case 8:
                        KESTREL_LAUNCH_GDN_SPT(8);
                        break;
                    case 16:
                        KESTREL_LAUNCH_GDN_SPT(16);
                        break;
                    case 32:
                        KESTREL_LAUNCH_GDN_SPT(32);
                        break;
                    default:
                        KESTREL_LAUNCH_GDN_SPT(64);
                        break;
                }
#undef KESTREL_LAUNCH_GDN_SPT
            } else if (fast_state) {
                gdn_state_kernel<T>
                    <<<state_blocks, kGdnStateThreads,
                       static_cast<size_t>(shared_bytes), stream>>>(
                        z, b, a, norm_weight, dt_bias, a_log, conv_out,
                        ssm_state, out, meta, 0, num_k_heads, num_v_heads,
                        k_dim, v_dim, rms_eps, l2norm_eps, sigmoid_gate);
            } else {
                gdn_norm_kernel<<<norm_blocks, 256, 0, stream>>>(
                    conv_out, q_norm, k_norm, num_k_heads, k_dim, l2norm_eps);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                gdn_state_kernel_fallback<T><<<state_blocks, 256, 0, stream>>>(
                    z, b, a, norm_weight, dt_bias, a_log, conv_out, q_norm,
                    k_norm, kv_delta, o_tmp, ssm_state, out, token_index, slot,
                    num_k_heads, num_v_heads, k_dim, v_dim, rms_eps,
                    sigmoid_gate);
            }
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            ++token_index;
        }
    }
    return KESTREL_OK;
}

}  // namespace

KestrelStatus launch_gdn_core(
    const void* qkv,
    const void* z,
    const void* b,
    const void* a,
    const void* conv_weight,
    const float* dt_bias,
    const float* a_log,
    const void* norm_weight,
    void* out,
    void* conv_state,
    float* ssm_state,
    const uint32_t* seq_slots,
    const uint32_t* query_lens,
    int metadata_on_device,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_slots,
    uint64_t num_k_heads,
    uint64_t num_v_heads,
    uint64_t key_head_dim,
    uint64_t value_head_dim,
    uint64_t conv_kernel,
    uint64_t num_seqs,
    float rms_eps,
    float l2norm_eps,
    int sigmoid_gate,
    float* workspace,
    size_t workspace_floats,
    cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    (void)num_slots;
    const uint64_t k_total = num_k_heads * key_head_dim;
    const uint64_t v_total = num_v_heads * value_head_dim;
    const uint64_t conv_dim = 2 * k_total + v_total;
    const uint64_t history = conv_kernel - 1;
    const uint64_t extra_floats = 2 * k_total + 2 * v_total;
    const uint64_t needed = conv_dim + extra_floats;
    if (workspace == nullptr ||
        static_cast<uint64_t>(workspace_floats) < needed) {
        return KESTREL_ERR_INTERNAL;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gdn_typed<float>(
                static_cast<const float*>(qkv), static_cast<const float*>(z),
                static_cast<const float*>(b), static_cast<const float*>(a),
                static_cast<const float*>(conv_weight), dt_bias, a_log,
                static_cast<const float*>(norm_weight),
                static_cast<float*>(out), static_cast<float*>(conv_state),
                ssm_state, seq_slots, query_lens, metadata_on_device,
                KESTREL_DTYPE_F32, tokens,
                num_k_heads, num_v_heads, key_head_dim, value_head_dim,
                conv_kernel, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                workspace, workspace_floats, conv_dim, history, stream);
        case KESTREL_DTYPE_F16:
            return launch_gdn_typed<__half>(
                static_cast<const __half*>(qkv), static_cast<const __half*>(z),
                static_cast<const __half*>(b), static_cast<const __half*>(a),
                static_cast<const __half*>(conv_weight), dt_bias, a_log,
                static_cast<const __half*>(norm_weight),
                static_cast<__half*>(out), static_cast<__half*>(conv_state),
                ssm_state, seq_slots, query_lens, metadata_on_device,
                KESTREL_DTYPE_F16, tokens,
                num_k_heads, num_v_heads, key_head_dim, value_head_dim,
                conv_kernel, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                workspace, workspace_floats, conv_dim, history, stream);
        case KESTREL_DTYPE_BF16:
            return launch_gdn_typed<__nv_bfloat16>(
                static_cast<const __nv_bfloat16*>(qkv),
                static_cast<const __nv_bfloat16*>(z),
                static_cast<const __nv_bfloat16*>(b),
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(conv_weight), dt_bias, a_log,
                static_cast<const __nv_bfloat16*>(norm_weight),
                static_cast<__nv_bfloat16*>(out),
                static_cast<__nv_bfloat16*>(conv_state), ssm_state,
                seq_slots, query_lens, metadata_on_device,
                KESTREL_DTYPE_BF16, tokens,
                num_k_heads, num_v_heads, key_head_dim, value_head_dim,
                conv_kernel, num_seqs, rms_eps, l2norm_eps, sigmoid_gate,
                workspace, workspace_floats, conv_dim, history, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

}  // namespace kestrel_nvidia
