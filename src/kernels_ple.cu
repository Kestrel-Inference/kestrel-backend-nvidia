#include "kernels.h"

#include "kernels_common.cuh"

#include <cstddef>
#include <cstdint>

namespace kestrel_nvidia {

namespace {

template <typename T>
__global__ void ple_to_f32_kernel(const T* __restrict__ src,
                                  float* __restrict__ dst,
                                  size_t count) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = to_float(src[i]);
    }
}

template <typename T>
__global__ void ple_from_f32_kernel(const float* __restrict__ src,
                                    T* __restrict__ dst,
                                    size_t count) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        store_float(dst + i, src[i]);
    }
}

__global__ void ple_gather_kernel(const uint32_t* __restrict__ ngram_rows,
                                  const float* __restrict__ table_weight,
                                  float* __restrict__ emb,
                                  uint64_t tokens,
                                  uint64_t ngram_heads,
                                  uint64_t head_dim,
                                  uint64_t embed_dim) {
    const size_t total = static_cast<size_t>(tokens * embed_dim);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t token = static_cast<uint64_t>(index) / embed_dim;
        const uint64_t dim = static_cast<uint64_t>(index) % embed_dim;
        const uint64_t head = dim / head_dim;
        const uint64_t local = dim % head_dim;
        const uint32_t row =
            ngram_rows[static_cast<size_t>(token * ngram_heads + head)];
        emb[index] =
            table_weight[static_cast<size_t>(row) * head_dim + local];
    }
}

__global__ void ple_matmul_rows_kernel(const float* __restrict__ a,
                                       const float* __restrict__ weight,
                                       float* __restrict__ out,
                                       uint64_t rows,
                                       uint64_t out_features,
                                       uint64_t k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = rows * out_features;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t row = work / out_features;
        const uint64_t col = work % out_features;
        const float* a_row = a + static_cast<size_t>(row * k);
        const float* w_row = weight + static_cast<size_t>(col * k);
        float sum = 0.0f;
        for (uint64_t i = lane; i < k; i += 32) {
            sum = fmaf(a_row[i], w_row[i], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            out[work] = sum;
        }
    }
}

__global__ void ple_rmsnorm_kernel(const float* __restrict__ input,
                                   const float* __restrict__ gamma,
                                   float* __restrict__ out,
                                   uint64_t tokens,
                                   uint64_t hc,
                                   uint64_t hidden,
                                   float eps) {
    __shared__ double reduction[256];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = (blockDim.x + 31u) >> 5;
    const uint64_t groups = tokens * hc;
    const double hidden_f = static_cast<double>(hidden);
    const double eps_f = static_cast<double>(eps);
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const uint64_t stream = group % hc;
        const size_t base = static_cast<size_t>(group * hidden);
        double sum = 0.0;
        for (uint64_t col = tid; col < hidden; col += blockDim.x) {
            const double value =
                static_cast<double>(input[base + col]);
            sum += value * value;
        }
        sum = warp_reduce_sum_f64(sum);
        if (lane == 0) {
            reduction[warp] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            double total = 0.0;
            for (unsigned w = 0; w < warps; ++w) {
                total += reduction[w];
            }
            reduction[0] = 1.0 / sqrt(total / hidden_f + eps_f);
        }
        __syncthreads();
        const double inv_scale = reduction[0];
        for (uint64_t col = tid; col < hidden; col += blockDim.x) {
            const double value =
                static_cast<double>(input[base + col]);
            const double gamma_value =
                static_cast<double>(gamma[static_cast<size_t>(stream * hidden + col)]);
            out[base + col] =
                static_cast<float>(value * inv_scale * gamma_value);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float signed_sqrt_gate(float value) {
    if (isnan(value)) {
        return value;
    }
    const float sign = value > 0.0f ? 1.0f : (value < 0.0f ? -1.0f : 0.0f);
    const float magnitude = fabsf(value) > 1e-6f ? fabsf(value) : 1e-6f;
    return sign * sqrtf(magnitude);
}

__global__ void ple_gate_kernel(const float* __restrict__ k_norm,
                                const float* __restrict__ q_norm,
                                const float* __restrict__ value,
                                float* __restrict__ gated,
                                uint64_t tokens,
                                uint64_t hc,
                                uint64_t hidden) {
    __shared__ double reduction[256];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = (blockDim.x + 31u) >> 5;
    const uint64_t groups = tokens * hc;
    const double inv_sqrt_hidden =
        1.0 / sqrt(static_cast<double>(hidden));
    for (uint64_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const uint64_t token = group / hc;
        const uint64_t stream = group % hc;
        const size_t base =
            static_cast<size_t>((token * hc + stream) * hidden);
        double dot = 0.0;
        for (uint64_t dim = tid; dim < hidden; dim += blockDim.x) {
            dot += static_cast<double>(k_norm[base + dim]) *
                   static_cast<double>(q_norm[base + dim]);
        }
        dot = warp_reduce_sum_f64(dot);
        if (lane == 0) {
            reduction[warp] = dot;
        }
        __syncthreads();
        if (tid == 0) {
            double total = 0.0;
            for (unsigned w = 0; w < warps; ++w) {
                total += reduction[w];
            }
            reduction[0] = total;
        }
        __syncthreads();
        const float gate_raw =
            static_cast<float>(reduction[0] * inv_sqrt_hidden);
        const float gate_sigmoid = sigmoid_f32(signed_sqrt_gate(gate_raw));
        const size_t value_base = static_cast<size_t>(token * hidden);
        for (uint64_t dim = tid; dim < hidden; dim += blockDim.x) {
            gated[base + dim] =
                gate_sigmoid * value[value_base + dim];
        }
        __syncthreads();
    }
}

/* Multi-token PLE causal conv for prefill. Each thread processes one channel
 * across all tokens of a sequence, preserving the dilated history shift
 * semantics and keeping short conv histories in registers. */
constexpr uint64_t kPleConvRegisterHistoryCap = 16;

template <typename T>
__global__ void ple_conv_multi_kernel(const T* __restrict__ conv_weight,
                                      const float* __restrict__ gated_norm,
                                      const float* __restrict__ hyper_f32,
                                      const float* __restrict__ gated,
                                      T* __restrict__ conv_state,
                                      T* __restrict__ out,
                                      SeqLaunchMetadata meta,
                                      uint64_t channel,
                                      uint64_t kernel,
                                      uint64_t dilation,
                                      uint64_t history) {
    uint64_t token_offset = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    resolve_seq_launch_metadata(meta, &token_offset, &seq_len, &slot);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t ch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         ch < channel; ch += stride) {
        const size_t weight_base = ch * kernel;
        if (history > 0 && history <= kPleConvRegisterHistoryCap) {
            const size_t history_base =
                (static_cast<size_t>(slot) * channel + ch) * history;
            T local_history[kPleConvRegisterHistoryCap];
            for (uint64_t lag = 0; lag < history; ++lag) {
                local_history[lag] = conv_state[history_base + lag];
            }
            for (uint64_t pos = 0; pos < seq_len; ++pos) {
                const size_t token_index =
                    static_cast<size_t>(token_offset + pos);
                const size_t index = token_index * channel + ch;
                const float current = gated_norm[index];
                float sum = 0.0f;
                for (uint64_t tap = 0; tap + 1 < kernel; ++tap) {
                    const float weight =
                        to_float(conv_weight[weight_base + tap]);
                    const float tap_value =
                        to_float(local_history[tap * dilation]);
                    sum = fmaf(weight, tap_value, sum);
                }
                const float current_weight =
                    to_float(conv_weight[weight_base + kernel - 1]);
                sum = fmaf(current_weight, current, sum);
                for (uint64_t lag = 0; lag + 1 < history; ++lag) {
                    local_history[lag] = local_history[lag + 1];
                }
                store_float(local_history + history - 1, current);
                const float silu_conv = silu_f32(sum);
                const float hyper_value = hyper_f32[index];
                const float gated_value = gated[index];
                store_float(out + index,
                            hyper_value + gated_value + silu_conv);
            }
            for (uint64_t lag = 0; lag < history; ++lag) {
                conv_state[history_base + lag] = local_history[lag];
            }
        } else if (history > 0) {
            const size_t history_base =
                (static_cast<size_t>(slot) * channel + ch) * history;
            for (uint64_t pos = 0; pos < seq_len; ++pos) {
                const size_t token_index =
                    static_cast<size_t>(token_offset + pos);
                const size_t index = token_index * channel + ch;
                const float current = gated_norm[index];
                float sum = 0.0f;
                for (uint64_t tap = 0; tap + 1 < kernel; ++tap) {
                    const float weight =
                        to_float(conv_weight[weight_base + tap]);
                    const float tap_value = to_float(
                        conv_state[history_base + tap * dilation]);
                    sum = fmaf(weight, tap_value, sum);
                }
                const float current_weight =
                    to_float(conv_weight[weight_base + kernel - 1]);
                sum = fmaf(current_weight, current, sum);
                for (uint64_t lag = 0; lag + 1 < history; ++lag) {
                    conv_state[history_base + lag] =
                        conv_state[history_base + lag + 1];
                }
                store_float(conv_state + history_base + history - 1,
                            current);
                const float silu_conv = silu_f32(sum);
                const float hyper_value = hyper_f32[index];
                const float gated_value = gated[index];
                store_float(out + index,
                            hyper_value + gated_value + silu_conv);
            }
        } else {
            const float current_weight =
                to_float(conv_weight[weight_base + kernel - 1]);
            for (uint64_t pos = 0; pos < seq_len; ++pos) {
                const size_t token_index =
                    static_cast<size_t>(token_offset + pos);
                const size_t index = token_index * channel + ch;
                const float current = gated_norm[index];
                const float sum = fmaf(current_weight, current, 0.0f);
                const float silu_conv = silu_f32(sum);
                const float hyper_value = hyper_f32[index];
                const float gated_value = gated[index];
                store_float(out + index,
                            hyper_value + gated_value + silu_conv);
            }
        }
    }
}

__global__ void ple_gather_quant_kernel(const uint32_t* __restrict__ ngram_rows,
                                        WeightDesc table_weight,
                                        float* __restrict__ emb,
                                        uint64_t tokens,
                                        uint64_t ngram_heads,
                                        uint64_t head_dim,
                                        uint64_t embed_dim) {
    const size_t total = static_cast<size_t>(tokens * embed_dim);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t token = static_cast<uint64_t>(index) / embed_dim;
        const uint64_t dim = static_cast<uint64_t>(index) % embed_dim;
        const uint64_t head = dim / head_dim;
        const uint64_t local = dim % head_dim;
        const uint32_t row =
            ngram_rows[static_cast<size_t>(token * ngram_heads + head)];
        emb[index] = weight_at(table_weight, row, local, head_dim);
    }
}

__global__ void ple_matmul_rows_quant_kernel(const float* __restrict__ a,
                                             WeightDesc weight,
                                             float* __restrict__ out,
                                             uint64_t rows,
                                             uint64_t out_features,
                                             uint64_t k) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = rows * out_features;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t row = work / out_features;
        const uint64_t col = work % out_features;
        const float dot = warp_dot_weight_row(
            weight, col, k, a + row * k, lane);
        if (lane == 0) {
            out[work] = dot;
        }
    }
}

unsigned ple_warp_blocks(uint64_t total) {
    const uint64_t blocks = (total + 3) / 4;
    if (blocks == 0) {
        return 1;
    }
    if (blocks > 65535) {
        return 65535;
    }
    return static_cast<unsigned>(blocks);
}

}  // namespace

namespace {

KestrelStatus launch_ple_core(
    const void* hyper,
    const void* embeddings,
    const void* ngram_rows,
    WeightDesc key_weight,
    WeightDesc value_weight,
    WeightDesc table_weight,
    const void* norm_key,
    const void* norm_query,
    const void* norm_conv,
    const void* conv_weight,
    void* out,
    void* conv_state,
    const uint32_t* seq_slots,
    const uint32_t* query_lens,
    int metadata_on_device,
    int embedded_mode,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_slots,
    uint64_t hc,
    uint64_t hidden,
    uint64_t embed_dim,
    uint64_t ngram_heads,
    uint64_t head_dim,
    uint64_t ple_conv_kernel,
    uint64_t conv_dilation,
    uint64_t num_seqs,
    float eps,
    float* workspace,
    size_t workspace_floats,
    cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    const uint64_t channel = hc * hidden;
    const uint64_t history = (ple_conv_kernel - 1) * conv_dilation;
    const uint64_t t_channel = tokens * channel;
    const uint64_t gamma_count = 3 * channel;
    const uint64_t emb_count = tokens * embed_dim;
    const uint64_t value_count = tokens * hidden;
    const uint64_t conv_state_count = num_slots * channel * history;
    const uint64_t needed = 7 * t_channel + gamma_count + emb_count +
                            value_count + conv_state_count;
    if (workspace == nullptr ||
        static_cast<uint64_t>(workspace_floats) < needed) {
        return KESTREL_ERR_INTERNAL;
    }
    float* hyper_f32 = workspace;
    float* gamma_f32 = hyper_f32 + t_channel;
    float* norm_key_f32 = gamma_f32;
    float* norm_query_f32 = gamma_f32 + channel;
    float* norm_conv_f32 = gamma_f32 + 2 * channel;
    float* emb = gamma_f32 + gamma_count;
    float* key = emb + emb_count;
    float* value = key + t_channel;
    float* k_norm = value + value_count;
    float* q_norm = k_norm + t_channel;
    float* gated = q_norm + t_channel;
    float* gated_norm = gated + t_channel;

    KestrelStatus status = KESTREL_OK;
    auto check = [&]() -> bool {
        status = check_kernel_launch();
        return status == KESTREL_OK;
    };
    const unsigned blocks_tc =
        grid_stride_blocks(static_cast<size_t>(t_channel));
    const unsigned blocks_gamma =
        grid_stride_blocks(static_cast<size_t>(gamma_count));
    const unsigned blocks_emb =
        grid_stride_blocks(static_cast<size_t>(emb_count));
    const unsigned blocks_value = ple_warp_blocks(value_count);
    const unsigned blocks_key = ple_warp_blocks(t_channel);
    const unsigned blocks_norm_groups =
        (tokens * hc) > 65535 ? 65535u : static_cast<unsigned>(tokens * hc);
    const unsigned blocks_channel =
        grid_stride_blocks(static_cast<size_t>(channel));

    switch (dtype) {
        case KESTREL_DTYPE_F32:
            ple_to_f32_kernel<float><<<blocks_tc, 256, 0, stream>>>(
                static_cast<const float*>(hyper), hyper_f32,
                static_cast<size_t>(t_channel));
            break;
        case KESTREL_DTYPE_F16:
            ple_to_f32_kernel<__half><<<blocks_tc, 256, 0, stream>>>(
                static_cast<const __half*>(hyper), hyper_f32,
                static_cast<size_t>(t_channel));
            break;
        case KESTREL_DTYPE_BF16:
            ple_to_f32_kernel<__nv_bfloat16><<<blocks_tc, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(hyper), hyper_f32,
                static_cast<size_t>(t_channel));
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    if (!check()) return status;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            ple_to_f32_kernel<float><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const float*>(norm_key), norm_key_f32,
                static_cast<size_t>(channel));
            ple_to_f32_kernel<float><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const float*>(norm_query), norm_query_f32,
                static_cast<size_t>(channel));
            ple_to_f32_kernel<float><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const float*>(norm_conv), norm_conv_f32,
                static_cast<size_t>(channel));
            break;
        case KESTREL_DTYPE_F16:
            ple_to_f32_kernel<__half><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const __half*>(norm_key), norm_key_f32,
                static_cast<size_t>(channel));
            ple_to_f32_kernel<__half><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const __half*>(norm_query), norm_query_f32,
                static_cast<size_t>(channel));
            ple_to_f32_kernel<__half><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const __half*>(norm_conv), norm_conv_f32,
                static_cast<size_t>(channel));
            break;
        case KESTREL_DTYPE_BF16:
            ple_to_f32_kernel<__nv_bfloat16><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(norm_key), norm_key_f32,
                static_cast<size_t>(channel));
            ple_to_f32_kernel<__nv_bfloat16><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(norm_query), norm_query_f32,
                static_cast<size_t>(channel));
            ple_to_f32_kernel<__nv_bfloat16><<<blocks_gamma, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(norm_conv), norm_conv_f32,
                static_cast<size_t>(channel));
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    if (!check()) return status;

    if (embedded_mode != 0) {
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                ple_to_f32_kernel<float><<<blocks_emb, 256, 0, stream>>>(
                    static_cast<const float*>(embeddings), emb,
                    static_cast<size_t>(emb_count));
                break;
            case KESTREL_DTYPE_F16:
                ple_to_f32_kernel<__half><<<blocks_emb, 256, 0, stream>>>(
                    static_cast<const __half*>(embeddings), emb,
                    static_cast<size_t>(emb_count));
                break;
            case KESTREL_DTYPE_BF16:
                ple_to_f32_kernel<__nv_bfloat16>
                    <<<blocks_emb, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(embeddings), emb,
                        static_cast<size_t>(emb_count));
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
    } else if (table_weight.kind == KESTREL_QUANT_NONE) {
        ple_gather_kernel<<<blocks_emb, 256, 0, stream>>>(
            static_cast<const uint32_t*>(ngram_rows), table_weight.values, emb,
            tokens, ngram_heads, head_dim, embed_dim);
    } else {
        ple_gather_quant_kernel<<<blocks_emb, 256, 0, stream>>>(
            static_cast<const uint32_t*>(ngram_rows), table_weight, emb,
            tokens, ngram_heads, head_dim, embed_dim);
    }
    if (!check()) return status;
    if (key_weight.kind == KESTREL_QUANT_NONE) {
        ple_matmul_rows_kernel<<<blocks_key, 128, 0, stream>>>(
            emb, key_weight.values, key, tokens, channel, embed_dim);
    } else {
        const unsigned blocks = ple_warp_blocks(tokens * channel);
        ple_matmul_rows_quant_kernel<<<blocks, 128, 0, stream>>>(
            emb, key_weight, key, tokens, channel, embed_dim);
    }
    if (!check()) return status;
    if (value_weight.kind == KESTREL_QUANT_NONE) {
        ple_matmul_rows_kernel<<<blocks_value, 128, 0, stream>>>(
            emb, value_weight.values, value, tokens, hidden, embed_dim);
    } else {
        const unsigned blocks = ple_warp_blocks(tokens * hidden);
        ple_matmul_rows_quant_kernel<<<blocks, 128, 0, stream>>>(
            emb, value_weight, value, tokens, hidden, embed_dim);
    }
    if (!check()) return status;
    ple_rmsnorm_kernel<<<blocks_norm_groups, 256, 0, stream>>>(
        key, norm_key_f32, k_norm, tokens, hc, hidden, eps);
    if (!check()) return status;
    ple_rmsnorm_kernel<<<blocks_norm_groups, 256, 0, stream>>>(
        hyper_f32, norm_query_f32, q_norm, tokens, hc, hidden, eps);
    if (!check()) return status;
    ple_gate_kernel<<<blocks_norm_groups, 256, 0, stream>>>(
        k_norm, q_norm, value, gated, tokens, hc, hidden);
    if (!check()) return status;
    ple_rmsnorm_kernel<<<blocks_norm_groups, 256, 0, stream>>>(
        gated, norm_conv_f32, gated_norm, tokens, hc, hidden, eps);
    if (!check()) return status;

    const bool device_meta = metadata_on_device != 0;
    if (device_meta && num_seqs == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t token_offset = 0;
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
            meta.token_offset = token_offset;
            meta.seq_len = seq_len;
            meta.slot = slot;
        }
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                ple_conv_multi_kernel<float><<<blocks_channel, 256, 0,
                                               stream>>>(
                    static_cast<const float*>(conv_weight), gated_norm,
                    hyper_f32, gated, static_cast<float*>(conv_state),
                    static_cast<float*>(out), meta, channel, ple_conv_kernel,
                    conv_dilation, history);
                break;
            case KESTREL_DTYPE_F16:
                ple_conv_multi_kernel<__half><<<blocks_channel, 256, 0,
                                                stream>>>(
                    static_cast<const __half*>(conv_weight), gated_norm,
                    hyper_f32, gated, static_cast<__half*>(conv_state),
                    static_cast<__half*>(out), meta, channel, ple_conv_kernel,
                    conv_dilation, history);
                break;
            case KESTREL_DTYPE_BF16:
                ple_conv_multi_kernel<__nv_bfloat16>
                    <<<blocks_channel, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(conv_weight),
                        gated_norm, hyper_f32, gated,
                        static_cast<__nv_bfloat16*>(conv_state),
                        static_cast<__nv_bfloat16*>(out), meta, channel,
                        ple_conv_kernel, conv_dilation, history);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        if (!check()) return status;
        if (!device_meta) {
            token_offset += meta.seq_len;
        }
    }
    return KESTREL_OK;
}

}  // namespace

KestrelStatus launch_ple_forward(
    const void* hyper,
    const void* ngram_rows,
    WeightDesc key_weight,
    WeightDesc value_weight,
    WeightDesc table_weight,
    const void* norm_key,
    const void* norm_query,
    const void* norm_conv,
    const void* conv_weight,
    void* out,
    void* conv_state,
    const uint32_t* seq_slots,
    const uint32_t* query_lens,
    int metadata_on_device,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_slots,
    uint64_t hc,
    uint64_t hidden,
    uint64_t ngram_heads,
    uint64_t head_dim,
    uint64_t ple_conv_kernel,
    uint64_t conv_dilation,
    uint64_t num_seqs,
    float eps,
    float* workspace,
    size_t workspace_floats,
    cudaStream_t stream) {
    return launch_ple_core(
        hyper, nullptr, ngram_rows, key_weight, value_weight, table_weight,
        norm_key, norm_query, norm_conv, conv_weight, out, conv_state,
        seq_slots, query_lens, metadata_on_device, 0, dtype, tokens,
        num_slots, hc, hidden, ngram_heads * head_dim, ngram_heads, head_dim,
        ple_conv_kernel, conv_dilation, num_seqs, eps, workspace,
        workspace_floats, stream);
}

KestrelStatus launch_ple_forward_embedded(
    const void* hyper,
    const void* embeddings,
    WeightDesc key_weight,
    WeightDesc value_weight,
    const void* norm_key,
    const void* norm_query,
    const void* norm_conv,
    const void* conv_weight,
    void* out,
    void* conv_state,
    const uint32_t* seq_slots,
    const uint32_t* query_lens,
    int metadata_on_device,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_slots,
    uint64_t hc,
    uint64_t hidden,
    uint64_t embed_dim,
    uint64_t ple_conv_kernel,
    uint64_t conv_dilation,
    uint64_t num_seqs,
    float eps,
    float* workspace,
    size_t workspace_floats,
    cudaStream_t stream) {
    return launch_ple_core(
        hyper, embeddings, nullptr, key_weight, value_weight, WeightDesc{},
        norm_key, norm_query, norm_conv, conv_weight, out, conv_state,
        seq_slots, query_lens, metadata_on_device, 1, dtype, tokens,
        num_slots, hc, hidden, embed_dim, 0, 0, ple_conv_kernel, conv_dilation,
        num_seqs, eps, workspace, workspace_floats, stream);
}

}  // namespace kestrel_nvidia
