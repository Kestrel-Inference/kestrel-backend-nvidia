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
    __shared__ float reduction[32];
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
        float sum = 0.0f;
        for (uint64_t col = tid; col < hidden; col += blockDim.x) {
            const float value = to_float(input[base + col]);
            sum = fmaf(value, value, sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            reduction[warp] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            double total = 0.0;
            for (unsigned w = 0; w < warps; ++w) {
                total += static_cast<double>(reduction[w]);
            }
            reduction[0] = static_cast<float>(
                1.0 / sqrt(total / hidden_f + eps_f));
        }
        __syncthreads();
        const float inv_scale = reduction[0];
        for (uint64_t col = tid; col < hidden; col += blockDim.x) {
            const float value = to_float(input[base + col]);
            const float gamma = to_float(
                norm_weight[static_cast<size_t>(stream * hidden + col)]);
            hn[base + col] = value * inv_scale * gamma;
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

/* Fused token-1 quantized up projection and hyper-connection mix for
 * lowrank=256 (eight W4W8 groups). Each warp handles one hidden dimension
 * across all `hc` streams with an 8-lane subwarp per stream. */
template <typename T>
__global__ void hc_pre_up_mix_narrow256_kernel(
    const float* __restrict__ low,
    WeightDesc weight,
    const float* __restrict__ hn,
    T* __restrict__ mixed_out,
    uint64_t hc,
    uint64_t hidden) {
    __shared__ float int4_lut[16];
    __shared__ __align__(16) float low_shared[8 * 36];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    for (unsigned idx = tid; idx < 256u; idx += blockDim.x) {
        const unsigned g = idx >> 5;
        const unsigned j = idx & 31u;
        low_shared[g * 36 + j] = low[idx];
    }
    __syncthreads();
    const uint64_t dim =
        static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (dim >= hidden || hc != 4) {
        return;
    }
    const unsigned stream = lane >> 3;
    const unsigned group = lane & 7u;
    const uint64_t row = static_cast<uint64_t>(stream) * hidden + dim;
    const uint8_t* row_bytes = weight.qdata + row * 128;
    const uint16_t* row_scales =
        weight.scales + row * 8;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
    const uint4 packed =
        load_uint4_safe(row_bytes + (group << 4), w_aligned);
    const float scale = f16_bits_to_f32(row_scales[group]);
    float xs[32];
    load_x16_values(low_shared + group * 36, true, xs);
    load_x16_values(low_shared + group * 36 + 16, true, xs + 16);
    float sum = dot_int4_group32_lut(packed, xs, int4_lut) * scale;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset, 8);
    }
    const float sig =
        (lane & 7u) == 0 ? sigmoid_f32(sum) : 0.0f;
    float mixed = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < 4; ++s) {
        const float up_value = __shfl_sync(0xFFFFFFFFu, sig, s * 8);
        mixed = fmaf(up_value,
                     hn[static_cast<size_t>(s * hidden + dim)], mixed);
    }
    if (lane == 0) {
        store_float(mixed_out + dim,
                    mixed * (1.0f / static_cast<float>(hc)));
    }
}

/* Split-K block-scaled GEMV for narrow output matrices (HC down/inject):
 * one block (8 warps) per output row, each lane owns one W4 group. Keeps
 * enough warps in flight for large-k rows with only a few outputs. */
template <typename OutT, int Mode>
__global__ void hc_pre_splitk_block_scaled_kernel(
    const float* __restrict__ a,
    WeightDesc weight,
    OutT* __restrict__ out,
    uint64_t n,
    uint64_t k,
    float divisor) {
    constexpr unsigned kWarps = 8;
    __shared__ float warp_sums[kWarps];
    __shared__ float int4_lut[16];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    __syncthreads();
    const uint64_t row = static_cast<uint64_t>(blockIdx.x);
    if (row >= n || warp >= kWarps) {
        return;
    }
    const uint64_t groups = k >> 5;
    const uint8_t* row_bytes = weight.qdata + row * (k >> 1);
    const uint16_t* row_scales = weight.scales + row * groups;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
    const bool x_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float sum = 0.0f;
    for (uint64_t group = static_cast<uint64_t>(warp) * 32 + lane;
         group < groups; group += kWarps * 32) {
        const uint4 packed =
            load_uint4_safe(row_bytes + (group << 4), w_aligned);
        const float scale = f16_bits_to_f32(row_scales[group]);
        float xs[32];
        const uint64_t col = group << 5;
        load_x16_values(a + col, x_aligned, xs);
        load_x16_values(a + col + 16, x_aligned, xs + 16);
        sum += dot_int4_group32_lut(packed, xs, int4_lut) * scale;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < kWarps; ++w) {
            total += warp_sums[w];
        }
        const double scaled =
            static_cast<double>(total) / static_cast<double>(divisor);
        if constexpr (Mode == 1) {
            store_float(out + row, silu_f32(static_cast<float>(scaled)));
        } else {
            store_float(out + row,
                        2.0f * sigmoid_f32(static_cast<float>(scaled)));
        }
    }
}

template <typename T>
__global__ void hc_pre_down_inject_splitk_kernel(
    const float* __restrict__ a,
    WeightDesc down_weight,
    WeightDesc inject_weight,
    float* __restrict__ low,
    T* __restrict__ inject_out,
    uint64_t lowrank,
    uint64_t hc,
    uint64_t k,
    uint64_t inject_rows) {
    constexpr unsigned kWarps = 8;
    __shared__ float warp_sums[kWarps];
    __shared__ float int4_lut[16];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    __syncthreads();
    const uint64_t block_row = static_cast<uint64_t>(blockIdx.x);
    const bool is_inject = block_row >= lowrank;
    const uint64_t row = is_inject ? block_row - lowrank : block_row;
    const bool valid = is_inject ? row < inject_rows : block_row < lowrank;
    if (!valid || warp >= kWarps) {
        return;
    }
    const WeightDesc weight = is_inject ? inject_weight : down_weight;
    const uint64_t groups = k >> 5;
    const uint8_t* row_bytes = weight.qdata + row * (k >> 1);
    const uint16_t* row_scales = weight.scales + row * groups;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
    const bool x_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float sum = 0.0f;
    for (uint64_t group = static_cast<uint64_t>(warp) * 32 + lane;
         group < groups; group += kWarps * 32) {
        const uint4 packed =
            load_uint4_safe(row_bytes + (group << 4), w_aligned);
        const float scale = f16_bits_to_f32(row_scales[group]);
        float xs[32];
        const uint64_t col = group << 5;
        load_x16_values(a + col, x_aligned, xs);
        load_x16_values(a + col + 16, x_aligned, xs + 16);
        sum += dot_int4_group32_lut(packed, xs, int4_lut) * scale;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < kWarps; ++w) {
            total += warp_sums[w];
        }
        const double scaled =
            static_cast<double>(total) / static_cast<double>(hc);
        if (is_inject) {
            store_float(inject_out + row,
                        2.0f * sigmoid_f32(static_cast<float>(scaled)));
        } else {
            store_float(low + row, silu_f32(static_cast<float>(scaled)));
        }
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

__global__ void hc_pre_low_epilogue_kernel(float* __restrict__ low,
                                           uint64_t count,
                                           uint64_t hc) {
    const size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        const float scaled = static_cast<float>(
            static_cast<double>(low[index]) / static_cast<double>(hc));
        low[index] = silu_f32(scaled);
    }
}

__global__ void hc_pre_up_epilogue_kernel(float* __restrict__ up,
                                          uint64_t count) {
    const size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        up[index] = sigmoid_f32(up[index]);
    }
}

template <typename T>
__global__ void hc_pre_inject_epilogue_kernel(const float* __restrict__ tmp,
                                              T* __restrict__ out,
                                              uint64_t count,
                                              uint64_t hc) {
    const size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        const float scaled = static_cast<float>(
            static_cast<double>(tmp[index]) / static_cast<double>(hc));
        store_float(out + index, 2.0f * sigmoid_f32(scaled));
    }
}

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
    const unsigned norm_threads = tokens == 1 ? 1024u : 256u;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            hc_pre_norm_kernel<float><<<norm_blocks, norm_threads, 0, stream>>>(
                static_cast<const float*>(input),
                static_cast<const float*>(norm_weight), hn, tokens, hc, hidden,
                eps);
            break;
        case KESTREL_DTYPE_F16:
            hc_pre_norm_kernel<__half><<<norm_blocks, norm_threads, 0, stream>>>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(norm_weight), hn, tokens, hc,
                hidden, eps);
            break;
        case KESTREL_DTYPE_BF16:
            hc_pre_norm_kernel<__nv_bfloat16><<<norm_blocks, norm_threads, 0, stream>>>(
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
    bool fused_inject_down = false;
    {
        if (tokens == 1 && any_quant &&
            down_weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
            (channel % 32) == 0 &&
            (has_inject == 0 || inject_out == nullptr ||
             inject_weight.kind == KESTREL_QUANT_BLOCK_SCALED)) {
            const uint64_t inject_rows =
                (has_inject != 0 && inject_out != nullptr &&
                 inject_weight.kind == KESTREL_QUANT_BLOCK_SCALED)
                    ? hc
                    : 0;
            const uint64_t total_rows = lowrank + inject_rows;
            const unsigned blocks = total_rows > 65535u
                                        ? 65535u
                                        : static_cast<unsigned>(total_rows);
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    hc_pre_down_inject_splitk_kernel<float>
                        <<<blocks, 256, 0, stream>>>(
                            hn, down_weight, inject_weight, low,
                            static_cast<float*>(inject_out), lowrank, hc,
                            channel, inject_rows);
                    break;
                case KESTREL_DTYPE_F16:
                    hc_pre_down_inject_splitk_kernel<__half>
                        <<<blocks, 256, 0, stream>>>(
                            hn, down_weight, inject_weight, low,
                            static_cast<__half*>(inject_out), lowrank, hc,
                            channel, inject_rows);
                    break;
                case KESTREL_DTYPE_BF16:
                    hc_pre_down_inject_splitk_kernel<__nv_bfloat16>
                        <<<blocks, 256, 0, stream>>>(
                            hn, down_weight, inject_weight, low,
                            static_cast<__nv_bfloat16*>(inject_out), lowrank,
                            hc, channel, inject_rows);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            fused_inject_down = inject_rows != 0;
        } else if (any_quant) {
            if (tokens == 1) {
                status = launch_gemm_quantized_gemv_post(
                    down_weight, hn, low, KESTREL_DTYPE_F32, lowrank, channel,
                    1, static_cast<float>(hc), stream);
                if (status != KESTREL_OK) {
                    return status;
                }
            } else {
                status = launch_gemm_quantized(
                    down_weight, hn, low, nullptr, 0, KESTREL_DTYPE_F32,
                    tokens, lowrank, channel, 1.0f, 0.0f, stream);
                if (status != KESTREL_OK) {
                    return status;
                }
                const size_t total = static_cast<size_t>(tokens * lowrank);
                const unsigned blocks = grid_stride_blocks(total);
                hc_pre_low_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                    low, static_cast<uint64_t>(total), hc);
            }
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
    bool fused_up_mix = false;
    {
        if (tokens == 1 && any_quant &&
            up_weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
            lowrank == 256 && hc == 4) {
            const unsigned block_count =
                static_cast<unsigned>((hidden + 3) / 4);
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    hc_pre_up_mix_narrow256_kernel<float>
                        <<<block_count, 128, 0, stream>>>(
                            low, up_weight, hn,
                            static_cast<float*>(mixed_out), hc, hidden);
                    break;
                case KESTREL_DTYPE_F16:
                    hc_pre_up_mix_narrow256_kernel<__half>
                        <<<block_count, 128, 0, stream>>>(
                            low, up_weight, hn,
                            static_cast<__half*>(mixed_out), hc, hidden);
                    break;
                case KESTREL_DTYPE_BF16:
                    hc_pre_up_mix_narrow256_kernel<__nv_bfloat16>
                        <<<block_count, 128, 0, stream>>>(
                            low, up_weight, hn,
                            static_cast<__nv_bfloat16*>(mixed_out), hc,
                            hidden);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            fused_up_mix = true;
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        } else if (any_quant) {
            if (tokens == 1) {
                status = launch_gemm_quantized_gemv_post(
                    up_weight, low, up, KESTREL_DTYPE_F32, channel, lowrank, 2,
                    1.0f, stream);
                if (status != KESTREL_OK) {
                    return status;
                }
            } else {
                status = launch_gemm_quantized(
                    up_weight, low, up, nullptr, 0, KESTREL_DTYPE_F32, tokens,
                    channel, lowrank, 1.0f, 0.0f, stream);
                if (status != KESTREL_OK) {
                    return status;
                }
                const size_t total = static_cast<size_t>(tokens * channel);
                const unsigned blocks = grid_stride_blocks(total);
                hc_pre_up_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                    up, static_cast<uint64_t>(total));
            }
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
    if (!fused_up_mix) {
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
    if (has_inject != 0 && inject_out != nullptr && !fused_inject_down) {
        if (tokens == 1 && any_quant &&
            inject_weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
            (channel % 32) == 0) {
            const unsigned rows =
                hc > 65535u ? 65535u : static_cast<unsigned>(hc);
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    hc_pre_splitk_block_scaled_kernel<float, 2>
                        <<<rows, 256, 0, stream>>>(
                            hn, inject_weight,
                            static_cast<float*>(inject_out), hc, channel,
                            static_cast<float>(hc));
                    break;
                case KESTREL_DTYPE_F16:
                    hc_pre_splitk_block_scaled_kernel<__half, 2>
                        <<<rows, 256, 0, stream>>>(
                            hn, inject_weight,
                            static_cast<__half*>(inject_out), hc, channel,
                            static_cast<float>(hc));
                    break;
                case KESTREL_DTYPE_BF16:
                    hc_pre_splitk_block_scaled_kernel<__nv_bfloat16, 2>
                        <<<rows, 256, 0, stream>>>(
                            hn, inject_weight,
                            static_cast<__nv_bfloat16*>(inject_out), hc,
                            channel, static_cast<float>(hc));
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            return check_kernel_launch();
        }
        if (any_quant) {
            status = launch_gemm_quantized(
                inject_weight, hn, up, nullptr, 0, KESTREL_DTYPE_F32, tokens,
                hc, channel, 1.0f, 0.0f, stream);
            if (status != KESTREL_OK) {
                return status;
            }
            const size_t total = static_cast<size_t>(tokens * hc);
            const unsigned blocks = grid_stride_blocks(total);
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    hc_pre_inject_epilogue_kernel<float>
                        <<<blocks, 256, 0, stream>>>(
                            up, static_cast<float*>(inject_out),
                            static_cast<uint64_t>(total), hc);
                    break;
                case KESTREL_DTYPE_F16:
                    hc_pre_inject_epilogue_kernel<__half>
                        <<<blocks, 256, 0, stream>>>(
                            up, static_cast<__half*>(inject_out),
                            static_cast<uint64_t>(total), hc);
                    break;
                case KESTREL_DTYPE_BF16:
                    hc_pre_inject_epilogue_kernel<__nv_bfloat16>
                        <<<blocks, 256, 0, stream>>>(
                            up, static_cast<__nv_bfloat16*>(inject_out),
                            static_cast<uint64_t>(total), hc);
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
    return check_kernel_launch();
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
