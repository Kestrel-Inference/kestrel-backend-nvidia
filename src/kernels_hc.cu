#include "kernels.h"

#include "kernels_common.cuh"

#include <cstddef>

namespace kestrel_nvidia {

namespace {

template <typename T>
__global__ void hc_pre_norm_kernel(const T* __restrict__ input,
                                   const T* __restrict__ norm_weight,
                                   float* __restrict__ hn,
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
        const uint64_t token = group / hc;
        const uint64_t stream = group % hc;
        const size_t row_base = static_cast<size_t>(token * hc * hidden);
        const size_t base = row_base + static_cast<size_t>(stream * hidden);
        double sum = 0.0;
        for (uint64_t col = tid; col < hidden; col += blockDim.x) {
            const double value =
                static_cast<double>(to_float(input[base + col]));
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
                static_cast<double>(to_float(input[base + col]));
            const double gamma = static_cast<double>(
                to_float(norm_weight[static_cast<size_t>(stream * hidden + col)]));
            hn[base + col] = static_cast<float>(value * inv_scale * gamma);
        }
        __syncthreads();
    }
}

__global__ void hc_pre_low_kernel(const float* __restrict__ hn,
                                  const float* __restrict__ down_weight,
                                  float* __restrict__ low,
                                  uint64_t tokens,
                                  uint64_t hc,
                                  uint64_t channel,
                                  uint64_t lowrank) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = tokens * lowrank;
    const double hc_f = static_cast<double>(hc);
    for (uint64_t work = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total; work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / lowrank;
        const uint64_t rank = work % lowrank;
        const float* hn_row = hn + token * channel;
        const float* w_row = down_weight + rank * channel;
        float sum = 0.0f;
        for (uint64_t idx = lane; idx < channel; idx += 32) {
            sum = fmaf(hn_row[idx], w_row[idx], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            const float value = sum;
            const float scaled = static_cast<float>(
                static_cast<double>(value) / hc_f);
            low[work] = silu_f32(scaled);
        }
    }
}

__global__ void hc_pre_up_kernel(const float* __restrict__ low,
                                 const float* __restrict__ up_weight,
                                 float* __restrict__ up,
                                 uint64_t tokens,
                                 uint64_t channel,
                                 uint64_t lowrank) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = tokens * channel;
    for (uint64_t work = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total; work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / channel;
        const uint64_t channel_index = work % channel;
        const float* low_row = low + token * lowrank;
        const float* w_row = up_weight + channel_index * lowrank;
        float sum = 0.0f;
        for (uint64_t rank = lane; rank < lowrank; rank += 32) {
            sum = fmaf(low_row[rank], w_row[rank], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            up[work] = sigmoid_f32(sum);
        }
    }
}

unsigned hc_warp_blocks(uint64_t total) {
    const uint64_t blocks = (total + 3) / 4;
    if (blocks == 0) {
        return 1;
    }
    if (blocks > 65535) {
        return 65535;
    }
    return static_cast<unsigned>(blocks);
}

__global__ void hc_pre_low_quant_kernel(const float* __restrict__ hn,
                                        WeightDesc weight,
                                        float* __restrict__ low,
                                        uint64_t tokens,
                                        uint64_t hc,
                                        uint64_t channel,
                                        uint64_t lowrank) {
    __shared__ float shared[32];
    const unsigned tid = threadIdx.x;
    const uint64_t total = tokens * lowrank;
    for (uint64_t work = blockIdx.x; work < total; work += gridDim.x) {
        const uint64_t token = work / lowrank;
        const uint64_t rank = work % lowrank;
        const float dot = block_dot_weight_row(
            weight, rank, channel, hn + token * channel, tid, blockDim.x,
            shared);
        if (tid == 0) {
            const float scaled = static_cast<float>(
                static_cast<double>(dot) / static_cast<double>(hc));
            low[work] = silu_f32(scaled);
        }
        __syncthreads();
    }
}

__global__ void hc_pre_up_quant_kernel(const float* __restrict__ low,
                                       WeightDesc weight,
                                       float* __restrict__ up,
                                       uint64_t tokens,
                                       uint64_t channel,
                                       uint64_t lowrank) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = tokens * channel;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / channel;
        const uint64_t out_channel = work % channel;
        const float dot = warp_dot_weight_row(
            weight, out_channel, lowrank, low + token * lowrank, lane);
        if (lane == 0) {
            up[work] = sigmoid_f32(dot);
        }
    }
}

template <typename T>
__global__ void hc_pre_inject_quant_kernel(const float* __restrict__ hn,
                                           WeightDesc weight,
                                           T* __restrict__ inject_out,
                                           uint64_t tokens,
                                           uint64_t hc,
                                           uint64_t channel) {
    __shared__ float shared[32];
    const unsigned tid = threadIdx.x;
    const uint64_t total = tokens * hc;
    for (uint64_t work = blockIdx.x; work < total; work += gridDim.x) {
        const uint64_t token = work / hc;
        const uint64_t stream = work % hc;
        const float dot = block_dot_weight_row(
            weight, stream, channel, hn + token * channel, tid, blockDim.x,
            shared);
        if (tid == 0) {
            const float scaled = static_cast<float>(
                static_cast<double>(dot) / static_cast<double>(hc));
            store_float(inject_out + work, 2.0f * sigmoid_f32(scaled));
        }
        __syncthreads();
    }
}

template <typename T>
__global__ void hc_pre_mix_kernel(const float* __restrict__ up,
                                  const float* __restrict__ hn,
                                  T* __restrict__ mixed_out,
                                  uint64_t tokens,
                                  uint64_t hc,
                                  uint64_t hidden) {
    const size_t total = static_cast<size_t>(tokens * hidden);
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += grid_stride) {
        const uint64_t token = static_cast<uint64_t>(index) / hidden;
        const uint64_t dim = static_cast<uint64_t>(index) % hidden;
        float sum = 0.0f;
        for (uint64_t stream = 0; stream < hc; ++stream) {
            const size_t offset =
                static_cast<size_t>((token * hc + stream) * hidden + dim);
            sum = fmaf(up[offset], hn[offset], sum);
        }
        store_float(mixed_out + index, sum * inv_hc);
    }
}

template <typename T>
__global__ void hc_pre_inject_kernel(const float* __restrict__ hn,
                                     const float* __restrict__ inject_weight,
                                     T* __restrict__ inject_out,
                                     uint64_t tokens,
                                     uint64_t hc,
                                     uint64_t channel) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = tokens * hc;
    const double hc_f = static_cast<double>(hc);
    for (uint64_t work = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total; work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / hc;
        const uint64_t stream = work % hc;
        const float* hn_row = hn + token * channel;
        const float* w_row = inject_weight + stream * channel;
        float sum = 0.0f;
        for (uint64_t idx = lane; idx < channel; idx += 32) {
            sum = fmaf(hn_row[idx], w_row[idx], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            const float scaled = static_cast<float>(
                static_cast<double>(sum) / hc_f);
            store_float(inject_out + work, 2.0f * sigmoid_f32(scaled));
        }
    }
}

template <typename T>
__global__ void hc_post_kernel(const T* __restrict__ residual,
                               const T* __restrict__ block_out,
                               const T* __restrict__ inject_w,
                               T* __restrict__ out,
                               uint64_t tokens,
                               uint64_t hc,
                               uint64_t hidden) {
    const uint64_t channel = hc * hidden;
    const size_t total = static_cast<size_t>(tokens * channel);
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += grid_stride) {
        const uint64_t token = static_cast<uint64_t>(index) / channel;
        const uint64_t rem = static_cast<uint64_t>(index) % channel;
        const uint64_t stream = rem / hidden;
        const uint64_t dim = rem % hidden;
        const float residual_value = to_float(residual[index]);
        const float block_value =
            to_float(block_out[static_cast<size_t>(token * hidden + dim)]);
        const float inject_value =
            to_float(inject_w[static_cast<size_t>(token * hc + stream)]);
        store_float(out + index, residual_value + block_value * inject_value);
    }
}

}  // namespace

KestrelStatus launch_hc_pre(const void* input,
                           const void* norm_weight,
                           WeightDesc down_weight,
                           WeightDesc up_weight,
                           WeightDesc inject_weight,
                           int has_inject,
                           void* mixed_out,
                           void* inject_out,
                           uint32_t dtype,
                           uint64_t tokens,
                           uint64_t hc,
                           uint64_t hidden,
                           uint64_t lowrank,
                           float eps,
                           float* workspace,
                           size_t workspace_floats,
                           cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    const uint64_t channel = hc * hidden;
    const uint64_t hn_floats = tokens * channel;
    const uint64_t low_floats = tokens * lowrank;
    if (workspace == nullptr ||
        static_cast<uint64_t>(workspace_floats) <
            hn_floats * 2 + low_floats) {
        return KESTREL_ERR_INTERNAL;
    }
    float* hn = workspace;
    float* low = hn + hn_floats;
    float* up = low + low_floats;
    const uint64_t groups = tokens * hc;
    const unsigned norm_blocks =
        groups > 65535 ? 65535u : static_cast<unsigned>(groups);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            hc_pre_norm_kernel<float><<<norm_blocks, 256, 0, stream>>>(
                static_cast<const float*>(input),
                static_cast<const float*>(norm_weight), hn, tokens, hc, hidden,
                eps);
            break;
        case KESTREL_DTYPE_F16:
            hc_pre_norm_kernel<__half><<<norm_blocks, 256, 0, stream>>>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(norm_weight), hn, tokens, hc,
                hidden, eps);
            break;
        case KESTREL_DTYPE_BF16:
            hc_pre_norm_kernel<__nv_bfloat16><<<norm_blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(norm_weight), hn, tokens, hc,
                hidden, eps);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const bool any_quant =
        down_weight.kind != KESTREL_QUANT_NONE ||
        up_weight.kind != KESTREL_QUANT_NONE ||
        (has_inject != 0 && inject_weight.kind != KESTREL_QUANT_NONE);
    {
        if (any_quant) {
            const unsigned blocks = hc_warp_blocks(tokens * lowrank);
            const unsigned row_blocks =
                (tokens * lowrank) > 65535u
                    ? 65535u
                    : static_cast<unsigned>(tokens * lowrank);
            (void)blocks;
            hc_pre_low_quant_kernel<<<row_blocks, 256, 0, stream>>>(
                hn, down_weight, low, tokens, hc, channel, lowrank);
        } else {
            const unsigned blocks = hc_warp_blocks(tokens * lowrank);
            hc_pre_low_kernel<<<blocks, 128, 0, stream>>>(
                hn, down_weight.values, low, tokens, hc, channel, lowrank);
        }
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    {
        if (any_quant) {
            const unsigned blocks = hc_warp_blocks(tokens * channel);
            hc_pre_up_quant_kernel<<<blocks, 128, 0, stream>>>(
                low, up_weight, up, tokens, channel, lowrank);
        } else {
            const unsigned blocks = hc_warp_blocks(tokens * channel);
            hc_pre_up_kernel<<<blocks, 128, 0, stream>>>(
                low, up_weight.values, up, tokens, channel, lowrank);
        }
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    {
        const size_t total = static_cast<size_t>(tokens * hidden);
        const unsigned blocks = grid_stride_blocks(total);
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                hc_pre_mix_kernel<float><<<blocks, 256, 0, stream>>>(
                    up, hn, static_cast<float*>(mixed_out), tokens, hc, hidden);
                break;
            case KESTREL_DTYPE_F16:
                hc_pre_mix_kernel<__half><<<blocks, 256, 0, stream>>>(
                    up, hn, static_cast<__half*>(mixed_out), tokens, hc, hidden);
                break;
            case KESTREL_DTYPE_BF16:
                hc_pre_mix_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                    up, hn, static_cast<__nv_bfloat16*>(mixed_out), tokens, hc,
                    hidden);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    if (has_inject != 0 && inject_out != nullptr) {
        if (any_quant) {
            const unsigned blocks = hc_warp_blocks(tokens * hc);
            const unsigned row_blocks =
                (tokens * hc) > 65535u
                    ? 65535u
                    : static_cast<unsigned>(tokens * hc);
            (void)blocks;
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    hc_pre_inject_quant_kernel<float>
                        <<<row_blocks, 256, 0, stream>>>(
                            hn, inject_weight,
                            static_cast<float*>(inject_out), tokens, hc,
                            channel);
                    break;
                case KESTREL_DTYPE_F16:
                    hc_pre_inject_quant_kernel<__half>
                        <<<row_blocks, 256, 0, stream>>>(
                            hn, inject_weight,
                            static_cast<__half*>(inject_out), tokens, hc,
                            channel);
                    break;
                case KESTREL_DTYPE_BF16:
                    hc_pre_inject_quant_kernel<__nv_bfloat16>
                        <<<row_blocks, 256, 0, stream>>>(
                            hn, inject_weight,
                            static_cast<__nv_bfloat16*>(inject_out), tokens, hc,
                            channel);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            return check_kernel_launch();
        }
        const unsigned blocks = hc_warp_blocks(tokens * hc);
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                hc_pre_inject_kernel<float><<<blocks, 128, 0, stream>>>(
                    hn, inject_weight.values, static_cast<float*>(inject_out),
                    tokens, hc, channel);
                break;
            case KESTREL_DTYPE_F16:
                hc_pre_inject_kernel<__half><<<blocks, 128, 0, stream>>>(
                    hn, inject_weight.values, static_cast<__half*>(inject_out),
                    tokens, hc, channel);
                break;
            case KESTREL_DTYPE_BF16:
                hc_pre_inject_kernel<__nv_bfloat16><<<blocks, 128, 0, stream>>>(
                    hn, inject_weight.values,
                    static_cast<__nv_bfloat16*>(inject_out), tokens, hc,
                    channel);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        return check_kernel_launch();
    }
    return KESTREL_OK;
}

KestrelStatus launch_hc_post(const void* residual,
                            const void* block_out,
                            const void* inject_w,
                            void* out,
                            uint32_t dtype,
                            uint64_t tokens,
                            uint64_t hc,
                            uint64_t hidden,
                            cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    const uint64_t channel = hc * hidden;
    const size_t total = static_cast<size_t>(tokens * channel);
    const unsigned blocks = grid_stride_blocks(total);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            hc_post_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(residual),
                static_cast<const float*>(block_out),
                static_cast<const float*>(inject_w), static_cast<float*>(out),
                tokens, hc, hidden);
            break;
        case KESTREL_DTYPE_F16:
            hc_post_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(residual),
                static_cast<const __half*>(block_out),
                static_cast<const __half*>(inject_w),
                static_cast<__half*>(out), tokens, hc, hidden);
            break;
        case KESTREL_DTYPE_BF16:
            hc_post_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(residual),
                static_cast<const __nv_bfloat16*>(block_out),
                static_cast<const __nv_bfloat16*>(inject_w),
                static_cast<__nv_bfloat16*>(out), tokens, hc, hidden);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia
