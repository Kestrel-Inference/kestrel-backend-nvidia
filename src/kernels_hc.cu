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

template <typename T>
__device__ __forceinline__ T hc_from_float(float value) {
    if constexpr (std::is_same<T, __half>::value) {
        return __float2half_rn(value);
    } else {
        return __float2bfloat16_rn(value);
    }
}

template <typename T>
__device__ __forceinline__ void hc_unpack8(uint4 raw, float out[8]) {
    alignas(16) T tmp[8];
    memcpy(tmp, &raw, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = to_float(tmp[i]);
    }
}

template <typename T>
__device__ __forceinline__ uint4 hc_pack8(const float in[8]) {
    alignas(16) T tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        tmp[i] = hc_from_float<T>(in[i]);
    }
    uint4 raw;
    memcpy(&raw, tmp, 16);
    return raw;
}

/* Vectorized HC post for hc=4, hidden=2048: one block per token, each
 * thread owns one 8-element dim chunk and reuses the block output vector
 * across the four streams. */
template <typename T, int HC>
__global__ void hc_post_vec_kernel(const T* __restrict__ residual,
                                   const T* __restrict__ block_out,
                                   const T* __restrict__ inject_w,
                                   T* __restrict__ out,
                                   uint64_t tokens) {
    constexpr uint64_t kHidden = 2048;
    constexpr uint64_t kChunks = kHidden / 8;
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    const T* res_row = residual + token * static_cast<uint64_t>(HC * 2048);
    const T* blk_row = block_out + token * kHidden;
    T* out_row = out + token * static_cast<uint64_t>(HC * 2048);
    for (uint64_t chunk = threadIdx.x; chunk < kChunks;
         chunk += blockDim.x) {
        const uint64_t dim = chunk * 8ull;
        float b[8];
        hc_unpack8<T>(*reinterpret_cast<const uint4*>(blk_row + dim), b);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const uint64_t off = static_cast<uint64_t>(s) * kHidden + dim;
            float r[8];
            hc_unpack8<T>(*reinterpret_cast<const uint4*>(res_row + off), r);
            const float inj =
                to_float(inject_w[token * static_cast<uint64_t>(HC) +
                                  static_cast<uint64_t>(s)]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                r[i] = fmaf(b[i], inj, r[i]);
            }
            *reinterpret_cast<uint4*>(out_row + off) = hc_pack8<T>(r);
        }
    }
}

/* Vectorized HC post with fused per-(token, stream) sum-of-squares totals,
 * summed in hc_pre_prepare_kernel's exact order so hc_pre can reconstruct the
 * identical RMS inverse scales without rescanning the input. */
template <typename T, int HC>
__global__ void hc_post_vec_stats_kernel(const T* __restrict__ residual,
                                         const T* __restrict__ block_out,
                                         const T* __restrict__ inject_w,
                                         T* __restrict__ out,
                                         double* __restrict__ stats_total,
                                         uint64_t tokens) {
    constexpr uint64_t kHidden = 2048;
    constexpr uint64_t kChunks = kHidden / 8;
    __shared__ __align__(16) uint16_t s_out[HC * 2048];
    __shared__ float s_sum[8];
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    const T* res_row = residual + token * static_cast<uint64_t>(HC * 2048);
    const T* blk_row = block_out + token * kHidden;
    T* out_row = out + token * static_cast<uint64_t>(HC * 2048);
    const int tid = static_cast<int>(threadIdx.x);
    for (uint64_t chunk = static_cast<uint64_t>(tid); chunk < kChunks;
         chunk += static_cast<uint64_t>(blockDim.x)) {
        const uint64_t dim = chunk * 8ull;
        float b[8];
        hc_unpack8<T>(*reinterpret_cast<const uint4*>(blk_row + dim), b);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const uint64_t off = static_cast<uint64_t>(s) * kHidden + dim;
            float r[8];
            hc_unpack8<T>(*reinterpret_cast<const uint4*>(res_row + off), r);
            const float inj =
                to_float(inject_w[token * static_cast<uint64_t>(HC) +
                                  static_cast<uint64_t>(s)]);
#pragma unroll
            for (int i = 0; i < 8; ++i) r[i] = fmaf(b[i], inj, r[i]);
            const uint4 packed = hc_pack8<T>(r);
            *reinterpret_cast<uint4*>(out_row + off) = packed;
            *reinterpret_cast<uint4*>(&s_out[s * 2048 + dim]) = packed;
        }
    }
    __syncthreads();
    const int stream = tid >> 6;
    const int off = (tid & 63) * 32;
    const T* src = reinterpret_cast<const T*>(&s_out[stream * 2048 + off]);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = to_float(src[j]);
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) {
        s_sum[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid < 4) {
        const double total = static_cast<double>(s_sum[tid * 2]) +
                             static_cast<double>(s_sum[tid * 2 + 1]);
        stats_total[token * 4ull + static_cast<uint64_t>(tid)] = total;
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

namespace {

__device__ __forceinline__ float hc_fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hc_fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t hc_pack_f16x2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t hc_load_shared_f16x2(const __half* ptr) {
    return *reinterpret_cast<const uint32_t*>(ptr);
}

__device__ __forceinline__ void hc_mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

template <typename T>
__device__ __forceinline__ void hc_load16_float(const T* __restrict__ src,
                                                float out[16]) {
    alignas(16) T tmp[16];
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const uint4 p0 = *reinterpret_cast<const uint4*>(src);
        const uint4 p1 = *reinterpret_cast<const uint4*>(src + 8);
        memcpy(tmp, &p0, 16);
        memcpy(tmp + 8, &p1, 16);
    } else {
        for (int i = 0; i < 16; ++i) {
            tmp[i] = src[i];
        }
    }
    for (int i = 0; i < 16; ++i) {
        out[i] = to_float(tmp[i]);
    }
}

inline bool hc_device_supports_mma() {
    static thread_local int cached = -1;
    if (cached >= 0) {
        return cached != 0;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        cached = 0;
        return false;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               device) != cudaSuccess) {
        (void)cudaGetLastError();
        cached = 0;
        return false;
    }
    cached = (major >= 8) ? 1 : 0;
    return cached != 0;
}

/* Compute per-(token, stream) RMS inverse scale for HC pre. One block per
 * token; 256 threads each read 32 contiguous channels (one stream = 2048
 * channels = 64 threads = 2 warps). */
template <typename T>
__global__ void hc_pre_norm_stats_kernel(const T* __restrict__ input,
                                         float* __restrict__ inv_scale,
                                         uint64_t tokens,
                                         float eps) {
    __shared__ float s_sum[8];
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    constexpr uint64_t kHidden = 2048;
    constexpr uint64_t kChannel = 8192;
    constexpr uint64_t kHC = 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t base = token * kChannel + static_cast<uint64_t>(tid) * 32ull;
    float sum = 0.0f;
    const T* src = input + base;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = to_float(src[i]);
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        s_sum[warp] = sum;
    }
    __syncthreads();
    if (tid < 4) {
        const int stream = tid;
        double total = 0.0;
        total += static_cast<double>(s_sum[stream * 2 + 0]);
        total += static_cast<double>(s_sum[stream * 2 + 1]);
        const double scale =
            1.0 / sqrt(total / static_cast<double>(kHidden) +
                       static_cast<double>(eps));
        inv_scale[token * kHC + static_cast<uint64_t>(stream)] =
            static_cast<float>(scale);
    }
}

/* Small-token (tokens <= 511) down + inject projection using FP16 MMA with
 * 8 warps splitting K=8192 into eight 1024-element slices. Each block emits
 * 8 output rows (down rows 0..255 or inject rows appended) and up to 16
 * tokens. Never needs block barriers inside the K loop (warp-private tiles);
 * a single block barrier reduces the 8 K-partials. */
template <typename T, int QMode>
__global__ void hc_pre_down_inject_small_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    WeightDesc down_weight,
    WeightDesc inject_weight,
    int has_inject,
    float* __restrict__ low_flat,
    T* __restrict__ inject_out,
    uint64_t tokens,
    float hc_f) {
    constexpr int KTotal = 8192;
    constexpr int kHidden = 2048;
    constexpr int kChannel = 8192;
    constexpr int kHC = 4;
    constexpr int kLowrank = 256;
    constexpr int kStride = 40;
    __shared__ __align__(16) __half s_a[8][16 * kStride];
    __shared__ __align__(16) __half s_w[8][8 * kStride];
    __shared__ float s_part[8][16 * 8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * 8ull;
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * 16ull;
    const bool is_inject = n0 >= static_cast<uint64_t>(kLowrank);
    const uint64_t inject_rows =
        (has_inject != 0) ? static_cast<uint64_t>(kHC) : 0ull;
    const uint64_t n_total = static_cast<uint64_t>(kLowrank) + inject_rows;
    const WeightDesc weight = is_inject ? inject_weight : down_weight;
    const uint64_t wrow_base =
        is_inject ? (n0 - static_cast<uint64_t>(kLowrank)) : n0;
    const uint64_t wrows =
        is_inject ? inject_rows : static_cast<uint64_t>(kLowrank);
    const int group = lane >> 2;
    const int pair = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kWarpK = KTotal / 8;
    const int k_begin = warp * kWarpK;
    __half* sa = s_a[warp];
    __half* sw = s_w[warp];
    for (int k0 = k_begin; k0 < k_begin + kWarpK; k0 += 32) {
        const int stream = k0 / kHidden;
        // A tile: lanes load 16 tokens x 32 channels (two 16-channel halves).
        {
            const int token_local = lane >> 1;
            const int half_k = lane & 1;
            const uint64_t token = m0 + static_cast<uint64_t>(token_local);
            const int col0 = half_k * 16;
            if (token < tokens) {
                const T* src = input +
                    token * static_cast<uint64_t>(kChannel) +
                    static_cast<uint64_t>(k0) + static_cast<uint64_t>(col0);
                float vals[16];
                hc_load16_float(src, vals);
                float gam[16];
                hc_load16_float(norm_weight + k0 + col0, gam);
                const float inv =
                    inv_scale[token * kHC + static_cast<uint64_t>(stream)];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sa[token_local * kStride + col0 + i] =
                        __float2half_rn(vals[i] * inv * gam[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sa[token_local * kStride + col0 + i] = __float2half_rn(0.0f);
                }
            }
        }
        // W tile: lanes decode 8 rows x 32 weights (four 8-weight chunks/row).
        {
            const int row_local = lane >> 2;
            const int chunk = lane & 3;
            const uint64_t grow = wrow_base + static_cast<uint64_t>(row_local);
            const bool valid =
                grow < wrows && (n0 + static_cast<uint64_t>(row_local) < n_total);
            if (valid) {
                const int kk = k0 + chunk * 8;
                if (QMode == 0) {
                    const uint8_t* row_bytes =
                        weight.qdata + grow * (KTotal / 2);
                    const uint32_t packed =
                        *reinterpret_cast<const uint32_t*>(
                            row_bytes + (kk >> 1));
                    const float scale = f16_bits_to_f32(
                        weight.scales[grow * (KTotal / 32) + (k0 >> 5)]);
                    const uint32_t words[1] = {packed};
                    (void)words;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t nibble =
                            (packed >> (4 * j)) & 0x0Fu;
                        sw[row_local * kStride + chunk * 8 + j] =
                            __float2half_rn(int4_nibble_to_f32(nibble) *
                                            scale);
                    }
                } else {
                    const int8_t* row_data =
                        reinterpret_cast<const int8_t*>(weight.qdata) +
                        grow * KTotal + static_cast<uint64_t>(kk);
                    alignas(8) int8_t tmp[8];
                    *reinterpret_cast<uint2*>(tmp) =
                        *reinterpret_cast<const uint2*>(row_data);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sw[row_local * kStride + chunk * 8 + j] =
                            __float2half_rn(static_cast<float>(tmp[j]));
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sw[row_local * kStride + chunk * 8 + i] =
                        __float2half_rn(0.0f);
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int ksub = 0; ksub < 32; ksub += 16) {
            const int ar0 = group;
            const int ar1 = group + 8;
            const int ac0 = ksub + 2 * pair;
            const int ac1 = ac0 + 8;
            const uint32_t a0 =
                hc_load_shared_f16x2(&sa[ar0 * kStride + ac0]);
            const uint32_t a1 =
                hc_load_shared_f16x2(&sa[ar1 * kStride + ac0]);
            const uint32_t a2 =
                hc_load_shared_f16x2(&sa[ar0 * kStride + ac1]);
            const uint32_t a3 =
                hc_load_shared_f16x2(&sa[ar1 * kStride + ac1]);
            const uint32_t b0 =
                hc_load_shared_f16x2(&sw[group * kStride + ac0]);
            const uint32_t b1 =
                hc_load_shared_f16x2(&sw[group * kStride + ac1]);
            hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }
    {
        const int row0 = group;
        const int row1 = group + 8;
        const int col0 = 2 * pair;
        const int col1 = col0 + 1;
        s_part[warp][row0 * 8 + col0] = acc[0];
        s_part[warp][row0 * 8 + col1] = acc[1];
        s_part[warp][row1 * 8 + col0] = acc[2];
        s_part[warp][row1 * 8 + col1] = acc[3];
    }
    __syncthreads();
    if (tid < 128) {
        const int row_l = tid >> 3;
        const int col_l = tid & 7;
        const uint64_t token = m0 + static_cast<uint64_t>(row_l);
        const uint64_t global_col = n0 + static_cast<uint64_t>(col_l);
        if (token < tokens && global_col < n_total) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_part[w][row_l * 8 + col_l];
            }
            if (is_inject) {
                if (global_col - static_cast<uint64_t>(kLowrank) <
                    inject_rows) {
                    if (QMode == 1) {
                        sum *= f16_bits_to_f32(weight.scales[wrow_base +
                            static_cast<uint64_t>(col_l)]);
                    }
                    const float scaled = static_cast<float>(
                        static_cast<double>(sum) / static_cast<double>(hc_f));
                    store_float(inject_out + token * kHC +
                                    (global_col - static_cast<uint64_t>(kLowrank)),
                                2.0f * hc_fast_sigmoid(scaled));
                }
            } else {
                if (QMode == 1) {
                    sum *= f16_bits_to_f32(weight.scales[global_col]);
                }
                const float scaled = static_cast<float>(
                    static_cast<double>(sum) / static_cast<double>(hc_f));
                low_flat[token * static_cast<uint64_t>(kLowrank) + global_col] =
                    hc_fast_silu(scaled);
            }
        }
    }
}

/* Large-token down + inject projection (tokens >= 512). Tiled 64x128 FP16
 * MMA kernel with BK=32; 8 warps cover 4 row-groups x 2 col-groups. N includes
 * down rows then inject rows so the same epilogue handles both. */
template <typename T, int QMode>
__global__ void hc_pre_down_inject_mma_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    WeightDesc down_weight,
    WeightDesc inject_weight,
    int has_inject,
    float* __restrict__ low_flat,
    T* __restrict__ inject_out,
    uint64_t tokens,
    float hc_f) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int BStride = 40;
    constexpr int KTotal = 8192;
    constexpr int kHidden = 2048;
    constexpr int kChannel = 8192;
    constexpr int kHC = 4;
    constexpr int kLowrank = 256;
    __shared__ __align__(16) __half s_a[BM][BStride];
    __shared__ __align__(16) __half s_w[BN][BStride];
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;
    const unsigned warp = static_cast<unsigned>(tid) >> 5;
    const unsigned lane = static_cast<unsigned>(tid) & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t inject_rows =
        (has_inject != 0) ? static_cast<uint64_t>(kHC) : 0ull;
    const uint64_t n_total = static_cast<uint64_t>(kLowrank) + inject_rows;
    float acc[8][4] = {};
    const uint64_t groups = KTotal / 32;
    for (int k0 = 0; k0 < KTotal; k0 += BK) {
        const int stream = k0 / kHidden;
        // Load W tile with threads 0..127.
        if (tid < BN) {
            const uint64_t grow = n0 + static_cast<uint64_t>(tid);
            __half* dst = &s_w[tid][0];
            bool wrote = false;
            if (grow < n_total) {
                const bool is_inj =
                    grow >= static_cast<uint64_t>(kLowrank);
                const uint64_t wrow =
                    is_inj ? (grow - static_cast<uint64_t>(kLowrank)) : grow;
                const WeightDesc& weight =
                    is_inj ? inject_weight : down_weight;
                const uint64_t wrows = is_inj ? inject_rows
                                              : static_cast<uint64_t>(kLowrank);
                if (wrow < wrows) {
                    if constexpr (QMode == 0) {
                        const uint8_t* row_bytes =
                            weight.qdata + wrow * (KTotal / 2);
                        const uint4 packed = *reinterpret_cast<const uint4*>(
                            row_bytes + (k0 >> 1));
                        const float scale = f16_bits_to_f32(
                            weight.scales[wrow * groups + (k0 >> 5)]);
                        const uint32_t words[4] = {packed.x, packed.y,
                                                   packed.z, packed.w};
#pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            const uint32_t byte =
                                (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
                            const float lo =
                                int4_nibble_to_f32(byte & 0x0Fu) * scale;
                            const float hi =
                                int4_nibble_to_f32(byte >> 4) * scale;
                            *reinterpret_cast<uint32_t*>(dst + p * 2) =
                                hc_pack_f16x2(lo, hi);
                        }
                    } else {
                        const int8_t* row_data =
                            reinterpret_cast<const int8_t*>(weight.qdata) +
                            wrow * KTotal + static_cast<uint64_t>(k0);
                        alignas(16) int8_t tmp[32];
                        const uint4 p0 =
                            *reinterpret_cast<const uint4*>(row_data);
                        const uint4 p1 =
                            *reinterpret_cast<const uint4*>(row_data + 16);
                        memcpy(tmp, &p0, 16);
                        memcpy(tmp + 16, &p1, 16);
#pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            *reinterpret_cast<uint32_t*>(dst + p * 2) =
                                hc_pack_f16x2(
                                    static_cast<float>(tmp[p * 2]),
                                    static_cast<float>(tmp[p * 2 + 1]));
                        }
                    }
                    wrote = true;
                }
            }
            if (!wrote) {
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    *reinterpret_cast<uint32_t*>(dst + p * 2) = 0u;
                }
            }
        } else if (tid < BN + (BM * BK) / 16) {
            const unsigned idx = static_cast<unsigned>(tid) - BN;
            const unsigned row_local = idx >> 1;
            const unsigned half_k = idx & 1u;
            const uint64_t token = m0 + row_local;
            __half* dst = &s_a[row_local][half_k * 16];
            if (token < tokens) {
                const int col0 = half_k * 16;
                const T* src = input + token * static_cast<uint64_t>(kChannel) +
                               static_cast<uint64_t>(k0) + static_cast<uint64_t>(col0);
                float vals[16];
                hc_load16_float(src, vals);
                float gam[16];
                hc_load16_float(norm_weight + k0 + col0, gam);
                const float inv =
                    inv_scale[token * kHC + static_cast<uint64_t>(stream)];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<uint32_t*>(dst + j * 2) =
                        hc_pack_f16x2(vals[j * 2] * inv * gam[j * 2],
                                      vals[j * 2 + 1] * inv * gam[j * 2 + 1]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<uint32_t*>(dst + j * 2) = 0u;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int ksub = 0; ksub < BK; ksub += 16) {
            const unsigned ar0 = warp_m * 16 + group;
            const unsigned ar1 = ar0 + 8;
            const unsigned ac0 = ksub + 2 * pair;
            const unsigned ac1 = ac0 + 8;
            const uint32_t a0 =
                hc_load_shared_f16x2(&s_a[ar0][ac0]);
            const uint32_t a1 =
                hc_load_shared_f16x2(&s_a[ar1][ac0]);
            const uint32_t a2 =
                hc_load_shared_f16x2(&s_a[ar0][ac1]);
            const uint32_t a3 =
                hc_load_shared_f16x2(&s_a[ar1][ac1]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned wr = warp_n * 64 + nt * 8 + group;
                const uint32_t b0 =
                    hc_load_shared_f16x2(&s_w[wr][ksub + 2 * pair]);
                const uint32_t b1 =
                    hc_load_shared_f16x2(&s_w[wr][ksub + 2 * pair + 8]);
                hc_mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    const uint64_t row0 = m0 + warp_m * 16 + group;
    const uint64_t row1 = row0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const uint64_t col0 =
            n0 + warp_n * 64 + nt * 8 + 2 * pair;
        const uint64_t col1 = col0 + 1;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint64_t gcol = (c == 0) ? col0 : col1;
            if (gcol >= n_total) {
                continue;
            }
            const bool is_inj = gcol >= static_cast<uint64_t>(kLowrank);
            const uint64_t wrow =
                is_inj ? (gcol - static_cast<uint64_t>(kLowrank)) : gcol;
            const WeightDesc& weight = is_inj ? inject_weight : down_weight;
            const uint64_t wrows =
                is_inj ? inject_rows : static_cast<uint64_t>(kLowrank);
            if (wrow >= wrows) {
                continue;
            }
            const float scale = (QMode == 1)
                                    ? f16_bits_to_f32(weight.scales[wrow])
                                    : 1.0f;
            const int base = c;
            const float v0 = acc[nt][base] * scale;
            const float v1 = acc[nt][base + 2] * scale;
            if (row0 < tokens) {
                const float scaled = static_cast<float>(
                    static_cast<double>(v0) / static_cast<double>(hc_f));
                if (is_inj) {
                    store_float(inject_out + row0 * kHC + wrow,
                                2.0f * hc_fast_sigmoid(scaled));
                } else {
                    low_flat[row0 * static_cast<uint64_t>(kLowrank) + gcol] =
                        hc_fast_silu(scaled);
                }
            }
            if (row1 < tokens) {
                const float scaled = static_cast<float>(
                    static_cast<double>(v1) / static_cast<double>(hc_f));
                if (is_inj) {
                    store_float(inject_out + row1 * kHC + wrow,
                                2.0f * hc_fast_sigmoid(scaled));
                } else {
                    low_flat[row1 * static_cast<uint64_t>(kLowrank) + gcol] =
                        hc_fast_silu(scaled);
                }
            }
        }
    }
}

/* Up projection (channel x lowrank) fused with per-token 4-stream mixing:
 * computes all four stream logits for a 64-token x 64-dim tile, applies
 * sigmoid and accumulates sigmoid(up)*norm(input)/hc directly into the mixed
 * output. FP16 MMA with BM=64, BD=64 dims, BK=32. */
template <typename T, int QMode>
__global__ void hc_pre_up_mix_mma_kernel(
    const float* __restrict__ low_flat,
    WeightDesc up_weight,
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    T* __restrict__ mixed_out,
    uint64_t tokens) {
    constexpr int BM = 64;
    constexpr int BD = 64;
    constexpr int BK = 32;
    constexpr int KTotal = 256;
    constexpr int kStrideA = 264;
    constexpr int kStrideW = 40;
    constexpr int kHidden = 2048;
    constexpr int kChannel = 8192;
    constexpr int kHC = 4;
    __shared__ __align__(16) __half s_a[BM][kStrideA];
    __shared__ __align__(16) __half s_w[BD][kStrideW];
    __shared__ __align__(16) __half s_h[BM][BD];
    __shared__ float s_g[kHC][BD];
    const int tid = static_cast<int>(threadIdx.x);
    const unsigned warp = static_cast<unsigned>(tid) >> 5;
    const unsigned lane = static_cast<unsigned>(tid) & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint64_t d0 = static_cast<uint64_t>(blockIdx.x) * BD;
    // Preload gamma for the 4 streams x 64 dims tile.
    {
        const int stream = tid >> 6;
        const int dim = tid & 63;
        s_g[stream][dim] =
            to_float(norm_weight[stream * kHidden + d0 + dim]);
    }
    // Load low tile (tokens x 256) into shared half; 4 threads per row.
    {
        const int row = tid >> 2;
        const int chunk = tid & 3;
        const uint64_t token = m0 + static_cast<uint64_t>(row);
        __half* dst = &s_a[row][chunk * 64];
        if (token < tokens) {
            const float* src = low_flat +
                token * static_cast<uint64_t>(KTotal) +
                static_cast<uint64_t>(chunk) * 64ull;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 packed =
                    *reinterpret_cast<const float4*>(src + j * 4);
                *reinterpret_cast<uint32_t*>(dst + j * 4) =
                    hc_pack_f16x2(packed.x, packed.y);
                *reinterpret_cast<uint32_t*>(dst + j * 4 + 2) =
                    hc_pack_f16x2(packed.z, packed.w);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                *reinterpret_cast<uint32_t*>(dst + j * 2) = 0u;
            }
        }
    }
    __syncthreads();
    float mixed[4][4] = {};
    const uint64_t groups = KTotal / 32;
    for (int stream = 0; stream < kHC; ++stream) {
        // Build normalized hn tile for this stream: 64 rows x 64 dims half.
        {
            const int row = tid >> 2;
            const int chunk = tid & 3;
            const uint64_t token = m0 + static_cast<uint64_t>(row);
            const int dim_off = chunk * 16;
            __half* dst = &s_h[row][dim_off];
            if (token < tokens) {
                const T* src = input +
                    token * static_cast<uint64_t>(kChannel) +
                    stream * kHidden + d0 + dim_off;
                float vals[16];
                hc_load16_float(src, vals);
                const float inv =
                    inv_scale[token * kHC + static_cast<uint64_t>(stream)];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float g0 = s_g[stream][dim_off + j * 2];
                    const float g1 = s_g[stream][dim_off + j * 2 + 1];
                    *reinterpret_cast<uint32_t*>(dst + j * 2) =
                        hc_pack_f16x2(vals[j * 2] * inv * g0,
                                      vals[j * 2 + 1] * inv * g1);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<uint32_t*>(dst + j * 2) = 0u;
                }
            }
        }
        __syncthreads();
        float acc[4][4] = {};
        for (int k0 = 0; k0 < KTotal; k0 += BK) {
            // Decode W tile: 64 output rows (dims) x 32 weights.
            {
                const int row = tid >> 2;
                const int chunk = tid & 3;
                const uint64_t dim = d0 + static_cast<uint64_t>(row);
                const uint64_t wrow =
                    static_cast<uint64_t>(stream) * kHidden + dim;
                __half* dst = &s_w[row][chunk * 8];
                if (dim < kHidden) {
                    const int kk = k0 + chunk * 8;
                    if (QMode == 0) {
                        const uint8_t* row_bytes =
                            up_weight.qdata + wrow * (KTotal / 2);
                        const uint32_t packed =
                            *reinterpret_cast<const uint32_t*>(
                                row_bytes + (kk >> 1));
                        const float scale = f16_bits_to_f32(
                            up_weight.scales[wrow * groups + (k0 >> 5)]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t nibble =
                                (packed >> (4 * j)) & 0x0Fu;
                            dst[j] = __float2half_rn(
                                int4_nibble_to_f32(nibble) * scale);
                        }
                    } else {
                        const int8_t* row_data =
                            reinterpret_cast<const int8_t*>(
                                up_weight.qdata) +
                            wrow * KTotal + static_cast<uint64_t>(kk);
                        alignas(8) int8_t tmp[8];
                        *reinterpret_cast<uint2*>(tmp) =
                            *reinterpret_cast<const uint2*>(row_data);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dst[j] = __float2half_rn(
                                static_cast<float>(tmp[j]));
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dst[j] = __float2half_rn(0.0f);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int ksub = 0; ksub < BK; ksub += 16) {
                const unsigned ar0 = warp_m * 16 + group;
                const unsigned ar1 = ar0 + 8;
                const unsigned ac0 = k0 + ksub + 2 * pair;
                const unsigned ac1 = ac0 + 8;
                const uint32_t a0 =
                    hc_load_shared_f16x2(&s_a[ar0][ac0]);
                const uint32_t a1 =
                    hc_load_shared_f16x2(&s_a[ar1][ac0]);
                const uint32_t a2 =
                    hc_load_shared_f16x2(&s_a[ar0][ac1]);
                const uint32_t a3 =
                    hc_load_shared_f16x2(&s_a[ar1][ac1]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const unsigned wr = warp_n * 32 + nt * 8 + group;
                    const uint32_t b0 = hc_load_shared_f16x2(
                        &s_w[wr][ksub + 2 * pair]);
                    const uint32_t b1 = hc_load_shared_f16x2(
                        &s_w[wr][ksub + 2 * pair + 8]);
                    hc_mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
        // Epilogue for this stream: sigmoid(acc * scale) * hn.
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col_base = static_cast<int>(warp_n) * 32 +
                                 nt * 8 + static_cast<int>(2 * pair);
            const int dim0 = col_base;
            const int dim1 = col_base + 1;
            const uint64_t wrow0 =
                static_cast<uint64_t>(stream) * kHidden + d0 +
                static_cast<uint64_t>(dim0);
            const uint64_t wrow1 =
                static_cast<uint64_t>(stream) * kHidden + d0 +
                static_cast<uint64_t>(dim1);
            const float sc0 = (QMode == 1)
                                  ? f16_bits_to_f32(up_weight.scales[wrow0])
                                  : 1.0f;
            const float sc1 = (QMode == 1)
                                  ? f16_bits_to_f32(up_weight.scales[wrow1])
                                  : 1.0f;
            const int row0_l = static_cast<int>(warp_m) * 16 +
                               static_cast<int>(group);
            const int row1_l = row0_l + 8;
            const float up0 = hc_fast_sigmoid(acc[nt][0] * sc0);
            const float up1 = hc_fast_sigmoid(acc[nt][1] * sc1);
            const float up2 = hc_fast_sigmoid(acc[nt][2] * sc0);
            const float up3 = hc_fast_sigmoid(acc[nt][3] * sc1);
            const float h00 = __half2float(s_h[row0_l][dim0]);
            const float h01 = __half2float(s_h[row0_l][dim1]);
            const float h10 = __half2float(s_h[row1_l][dim0]);
            const float h11 = __half2float(s_h[row1_l][dim1]);
            mixed[nt][0] = fmaf(up0, h00, mixed[nt][0]);
            mixed[nt][1] = fmaf(up1, h01, mixed[nt][1]);
            mixed[nt][2] = fmaf(up2, h10, mixed[nt][2]);
            mixed[nt][3] = fmaf(up3, h11, mixed[nt][3]);
        }
        __syncthreads();
    }
    // Store mixed output / 4.
    const float inv_hc = 0.25f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col_base = static_cast<int>(warp_n) * 32 +
                             nt * 8 + static_cast<int>(2 * pair);
        const int dim0 = col_base;
        const int dim1 = col_base + 1;
        const int row0_l = static_cast<int>(warp_m) * 16 +
                           static_cast<int>(group);
        const int row1_l = row0_l + 8;
        const uint64_t token0 = m0 + static_cast<uint64_t>(row0_l);
        const uint64_t token1 = m0 + static_cast<uint64_t>(row1_l);
        if (token0 < tokens) {
            store_float(mixed_out + token0 * kHidden + d0 + dim0,
                        mixed[nt][0] * inv_hc);
            store_float(mixed_out + token0 * kHidden + d0 + dim1,
                        mixed[nt][1] * inv_hc);
        }
        if (token1 < tokens) {
            store_float(mixed_out + token1 * kHidden + d0 + dim0,
                        mixed[nt][2] * inv_hc);
            store_float(mixed_out + token1 * kHidden + d0 + dim1,
                        mixed[nt][3] * inv_hc);
        }
    }
}


/* Single-token HC pre fast path. Kernel 1 computes the grouped RMSNorm once
 * per block into padded shared memory (conflict-free stride 33) and projects
 * down + inject rows (one block loops over a strided subset of the 260 rows).
 * Kernel 2 fuses the four-stream up projection and hyper-connection mix,
 * computing normalized input values on the fly from the saved per-stream
 * inverse scales. Two kernel launches replace up to six in the generic path. */
template <typename T, int QMode>
__global__ void hc_pre_decode_down_inject_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    WeightDesc down_weight,
    WeightDesc inject_weight,
    int has_inject,
    float* __restrict__ low_flat,
    T* __restrict__ inject_out,
    float* __restrict__ inv_out,
    float eps) {
    constexpr int kHidden = 2048;
    constexpr int kChannel = 8192;
    constexpr int kHC = 4;
    constexpr int kLowrank = 256;
    constexpr int kGroups = 256;
    constexpr int kStride = 33;
    __shared__ float s_hn[kGroups][kStride];
    __shared__ float s_sums[8];
    __shared__ float s_inv[4];
    __shared__ float s_red[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = tid;
    const int ch0 = g * 32;
    const int stream = g >> 6;
    float v0[16];
    float v1[16];
    hc_load16_float(input + ch0, v0);
    hc_load16_float(input + ch0 + 16, v1);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        sum = fmaf(v0[i], v0[i], sum);
        sum = fmaf(v1[i], v1[i], sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        s_sums[warp] = sum;
    }
    __syncthreads();
    if (tid < 4) {
        double total = 0.0;
        total += static_cast<double>(s_sums[tid * 2 + 0]);
        total += static_cast<double>(s_sums[tid * 2 + 1]);
        const double scale =
            1.0 / sqrt(total / static_cast<double>(kHidden) +
                       static_cast<double>(eps));
        const float scale_f = static_cast<float>(scale);
        s_inv[tid] = scale_f;
        inv_out[tid] = scale_f;
    }
    __syncthreads();
    const float inv = s_inv[stream];
    float g0[16];
    float g1[16];
    hc_load16_float(norm_weight + ch0, g0);
    hc_load16_float(norm_weight + ch0 + 16, g1);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_hn[g][i] = v0[i] * inv * g0[i];
        s_hn[g][16 + i] = v1[i] * inv * g1[i];
    }
    __syncthreads();
    const uint64_t inject_rows =
        (has_inject != 0) ? static_cast<uint64_t>(kHC) : 0ull;
    const uint64_t total_rows = static_cast<uint64_t>(kLowrank) + inject_rows;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x); row < total_rows;
         row += static_cast<uint64_t>(gridDim.x)) {
        const bool is_inj = row >= static_cast<uint64_t>(kLowrank);
        const uint64_t wrow =
            is_inj ? (row - static_cast<uint64_t>(kLowrank)) : row;
        const uint64_t wrows =
            is_inj ? inject_rows : static_cast<uint64_t>(kLowrank);
        const WeightDesc& weight = is_inj ? inject_weight : down_weight;
        float partial = 0.0f;
        if (wrow < wrows) {
            if constexpr (QMode == 0) {
                const uint8_t* row_bytes =
                    weight.qdata + wrow * (kChannel / 2);
                const uint4 packed = *reinterpret_cast<const uint4*>(
                    row_bytes + static_cast<uint64_t>(g) * 16ull);
                const float scale = f16_bits_to_f32(
                    weight.scales[wrow * (kChannel / 32) +
                                  static_cast<uint64_t>(g)]);
                const uint32_t words[4] = {packed.x, packed.y, packed.z,
                                           packed.w};
                float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t word = words[wi];
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const uint32_t byte = (word >> (bi * 8)) & 0xFFu;
                        const int j = wi * 8 + bi * 2;
                        const float q0 =
                            int4_nibble_to_f32(byte & 0x0Fu);
                        const float q1 =
                            int4_nibble_to_f32(byte >> 4);
                        sums[bi] = fmaf(q0, s_hn[g][j], sums[bi]);
                        sums[bi] = fmaf(q1, s_hn[g][j + 1], sums[bi]);
                    }
                }
                partial = ((sums[0] + sums[2]) + (sums[1] + sums[3])) * scale;
            } else {
                const int8_t* row_data =
                    reinterpret_cast<const int8_t*>(weight.qdata) +
                    wrow * kChannel + static_cast<uint64_t>(ch0);
                alignas(16) int8_t tmp[32];
                const uint4 p0 = *reinterpret_cast<const uint4*>(row_data);
                const uint4 p1 =
                    *reinterpret_cast<const uint4*>(row_data + 16);
                memcpy(tmp, &p0, 16);
                memcpy(tmp + 16, &p1, 16);
                float wf0[16];
                float wf1[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    wf0[i] = static_cast<float>(tmp[i]);
                    wf1[i] = static_cast<float>(tmp[16 + i]);
                }
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc = fmaf(wf0[i], s_hn[g][i], acc);
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc = fmaf(wf1[i], s_hn[g][16 + i], acc);
                }
                partial = acc;
            }
        }
        partial = warp_reduce_sum(partial);
        if (lane == 0) {
            s_red[warp] = partial;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                total += s_red[w];
            }
            if (QMode == 1 && wrow < wrows) {
                total *= f16_bits_to_f32(weight.scales[wrow]);
            }
            const float scaled = static_cast<float>(
                static_cast<double>(total) / static_cast<double>(kHC));
            if (is_inj) {
                store_float(inject_out + wrow,
                            2.0f * hc_fast_sigmoid(scaled));
            } else {
                low_flat[wrow] = hc_fast_silu(scaled);
            }
        }
        __syncthreads();
    }
}

template <typename T, int QMode>
__global__ void hc_pre_decode_up_mix_kernel(
    const float* __restrict__ low_flat,
    WeightDesc up_weight,
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    T* __restrict__ mixed_out) {
    constexpr int kHidden = 2048;
    constexpr int kLowrank = 256;
    __shared__ float int4_lut[16];
    __shared__ float low_shared[8 * 36];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < 16) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    for (int idx = tid; idx < kLowrank; idx += static_cast<int>(blockDim.x)) {
        const int g = idx >> 5;
        const int j = idx & 31;
        low_shared[g * 36 + j] = low_flat[idx];
    }
    __syncthreads();
    const int dim = static_cast<int>(blockIdx.x) * 4 + warp;
    if (dim >= kHidden) {
        return;
    }
    const int stream = lane >> 3;
    const int group = lane & 7;
    const uint64_t wrow =
        static_cast<uint64_t>(stream) * kHidden + static_cast<uint64_t>(dim);
    float xs[32];
    load_x16_values(low_shared + group * 36, true, xs);
    load_x16_values(low_shared + group * 36 + 16, true, xs + 16);
    float sum = 0.0f;
    if constexpr (QMode == 0) {
        const uint8_t* row_bytes = up_weight.qdata + wrow * (kLowrank / 2);
        const uint4 packed = *reinterpret_cast<const uint4*>(
            row_bytes + static_cast<uint64_t>(group) * 16ull);
        const float scale = f16_bits_to_f32(
            up_weight.scales[wrow * (kLowrank / 32) +
                             static_cast<uint64_t>(group)]);
        sum = dot_int4_group32_lut(packed, xs, int4_lut) * scale;
    } else {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(up_weight.qdata) +
            wrow * kLowrank + static_cast<uint64_t>(group) * 32ull;
        alignas(16) int8_t tmp[32];
        const uint4 p0 = *reinterpret_cast<const uint4*>(row_data);
        const uint4 p1 = *reinterpret_cast<const uint4*>(row_data + 16);
        memcpy(tmp, &p0, 16);
        memcpy(tmp + 16, &p1, 16);
        float wf[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            wf[i] = static_cast<float>(tmp[i]);
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            sum = fmaf(wf[i], xs[i], sum);
        }
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset, 8);
    }
    if (group == 0 && QMode == 1) {
        sum *= f16_bits_to_f32(up_weight.scales[wrow]);
    }
    const float sig = (group == 0) ? hc_fast_sigmoid(sum) : 0.0f;
    float mixed = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float up_value = __shfl_sync(0xFFFFFFFFu, sig, s * 8);
        const uint64_t ch = static_cast<uint64_t>(s) * kHidden +
                            static_cast<uint64_t>(dim);
        const float in_v = to_float(input[ch]);
        const float gam_v = to_float(norm_weight[ch]);
        const float hn = in_v * inv_scale[s] * gam_v;
        mixed = fmaf(up_value, hn, mixed);
    }
    if (lane == 0) {
        store_float(mixed_out + dim, mixed * 0.25f);
    }
}

template <typename T, int QMode>
KestrelStatus launch_hc_pre_decode_typed(
    const T* input,
    const T* norm_weight,
    const WeightDesc& down_weight,
    const WeightDesc& up_weight,
    const WeightDesc& inject_weight,
    int has_inject,
    T* mixed_out,
    T* inject_out,
    float eps,
    float* workspace,
    cudaStream_t stream) {
    constexpr uint64_t kHC = 4;
    constexpr uint64_t kRows = 260;
    float* inv_scale = workspace;
    float* low_flat = workspace + kHC;
    uint64_t sm = current_device_sm_count();
    if (sm == 0) {
        sm = 32;
    }
    uint64_t blocks = sm * 2;
    if (blocks > kRows) {
        blocks = kRows;
    }
    if (blocks == 0) {
        blocks = 1;
    }
    hc_pre_decode_down_inject_kernel<T, QMode>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            input, norm_weight, down_weight, inject_weight, has_inject,
            low_flat, inject_out, inv_scale, eps);
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const unsigned up_blocks = static_cast<unsigned>((2048 + 3) / 4);
    hc_pre_decode_up_mix_kernel<T, QMode>
        <<<up_blocks, 128, 0, stream>>>(low_flat, up_weight, input,
                                        norm_weight, inv_scale, mixed_out);
    return check_kernel_launch();
}

template <typename T, int QMode>
__global__ void hc_pre_up_mix_small_kernel(
    const float* __restrict__ low_flat,
    WeightDesc up_weight,
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    T* __restrict__ mixed_out,
    uint64_t tokens);

template <typename T, int QMode>
KestrelStatus launch_hc_pre_multi_typed(
    const T* input,
    const T* norm_weight,
    const WeightDesc& down_weight,
    const WeightDesc& up_weight,
    const WeightDesc& inject_weight,
    int has_inject,
    T* mixed_out,
    T* inject_out,
    uint64_t tokens,
    uint64_t hc,
    uint64_t hidden,
    uint64_t lowrank,
    float eps,
    float* workspace,
    cudaStream_t stream) {
    if (hc != 4 || hidden != 2048 || lowrank != 256 ||
        tokens > 0x7FFFFFFFull) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    constexpr uint64_t kHC = 4;
    constexpr uint64_t kLowrank = 256;
    if (workspace == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    float* inv_scale = workspace;
    float* low_flat = workspace + tokens * kHC;
    const uint64_t grid_tokens = tokens;
    hc_pre_norm_stats_kernel<T>
        <<<static_cast<unsigned>(grid_tokens), 256, 0, stream>>>(
            input, inv_scale, tokens, eps);
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t n_total =
        kLowrank + (has_inject != 0 ? kHC : 0ull);
    if (tokens >= 512) {
        const uint64_t n_tiles = (n_total + 127ull) / 128ull;
        const uint64_t m_tiles = (tokens + 63ull) / 64ull;
        const dim3 grid(static_cast<unsigned>(n_tiles),
                        static_cast<unsigned>(m_tiles));
        hc_pre_down_inject_mma_kernel<T, QMode><<<grid, 256, 0, stream>>>(
            input, norm_weight, inv_scale, down_weight, inject_weight,
            has_inject, low_flat, inject_out, tokens,
            static_cast<float>(hc));
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    } else {
        const uint64_t n_tiles = (n_total + 7ull) / 8ull;
        const uint64_t m_tiles = (tokens + 15ull) / 16ull;
        const dim3 grid(static_cast<unsigned>(n_tiles),
                        static_cast<unsigned>(m_tiles));
        hc_pre_down_inject_small_kernel<T, QMode><<<grid, 256, 0, stream>>>(
            input, norm_weight, inv_scale, down_weight, inject_weight,
            has_inject, low_flat, inject_out, tokens,
            static_cast<float>(hc));
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    if (tokens <= 16) {
        hc_pre_up_mix_small_kernel<T, QMode><<<64, 128, 0, stream>>>(
            low_flat, up_weight, input, norm_weight, inv_scale, mixed_out,
            tokens);
        return check_kernel_launch();
    }
    const uint64_t dim_tiles = 2048ull / 64ull;
    const uint64_t m_tiles = (tokens + 63ull) / 64ull;
    const dim3 up_grid(static_cast<unsigned>(dim_tiles),
                       static_cast<unsigned>(m_tiles));
    hc_pre_up_mix_mma_kernel<T, QMode><<<up_grid, 256, 0, stream>>>(
        low_flat, up_weight, input, norm_weight, inv_scale, mixed_out,
        tokens);
    return check_kernel_launch();
}

__device__ __forceinline__ void hc_cp_async_16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr =
        static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr),
                 "l"(gmem));
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void hc_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void hc_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

template <typename T>
__device__ __forceinline__ float2 hc_to_float2_bits(uint32_t v) {
    if constexpr (std::is_same<T, __half>::value) {
        const float lo = __half2float(
            __ushort_as_half(static_cast<unsigned short>(v & 0xFFFFu)));
        const float hi = __half2float(
            __ushort_as_half(static_cast<unsigned short>(v >> 16)));
        return make_float2(lo, hi);
    } else {
        const float lo = __uint_as_float((v & 0x0000FFFFu) << 16);
        const float hi = __uint_as_float(v & 0xFFFF0000u);
        return make_float2(lo, hi);
    }
}

template <typename T>
__device__ __forceinline__ void hc_store_pair(T* dst, float a, float b) {
    if constexpr (std::is_same<T, __half>::value) {
        const __half2 v = __floats2half2_rn(a, b);
        dst[0] = __low2half(v);
        dst[1] = __high2half(v);
    } else {
        const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
        dst[0] = __low2bfloat16(v);
        dst[1] = __high2bfloat16(v);
    }
}

template <typename T>
__device__ __forceinline__ uint32_t hc_scale_pair(uint32_t raw, float2 g,
                                                  float inv) {
    const float2 f = hc_to_float2_bits<T>(raw);
    const float x0 = (f.x * inv) * g.x;
    const float x1 = (f.y * inv) * g.y;
    return hc_pack_f16x2(x0, x1);
}

__device__ __forceinline__ float hc_round_half(float x) {
    return __half2float(__float2half_rn(x));
}

template <int QMode, int K>
__device__ __forceinline__ void hc_decode_weight_group(
    WeightDesc weight, uint64_t gid, __half* __restrict__ out) {
    constexpr uint64_t kGroups = K / 32;
    const uint64_t row = gid / kGroups;
    const uint64_t grp = gid % kGroups;
    __half* dst = out + row * static_cast<uint64_t>(K) + grp * 32ull;
    if constexpr (QMode == 0) {
        const uint8_t* row_bytes =
            weight.qdata + row * static_cast<uint64_t>(K / 2);
        const uint4 packed = *reinterpret_cast<const uint4*>(
            row_bytes + grp * 16ull);
        const float scale = f16_bits_to_f32(
            weight.scales[row * kGroups + grp]);
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t word = words[w];
            uint32_t pairs[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte = (word >> (b * 8)) & 0xFFu;
                const float lo = int4_nibble_to_f32(byte & 0x0Fu) * scale;
                const float hi = int4_nibble_to_f32(byte >> 4) * scale;
                pairs[b] = hc_pack_f16x2(lo, hi);
            }
            *reinterpret_cast<uint4*>(dst + w * 8) =
                make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        }
    } else {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(weight.qdata) +
            row * static_cast<uint64_t>(K) + grp * 32ull;
        alignas(16) int8_t tmp[32];
        const uint4 p0 = *reinterpret_cast<const uint4*>(row_data);
        const uint4 p1 = *reinterpret_cast<const uint4*>(row_data + 16);
        memcpy(tmp, &p0, 16);
        memcpy(tmp + 16, &p1, 16);
        const float scale = f16_bits_to_f32(weight.scales[row]);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t pairs[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int idx = w * 8 + b * 2;
                const float lo = static_cast<float>(tmp[idx]) * scale;
                const float hi = static_cast<float>(tmp[idx + 1]) * scale;
                pairs[b] = hc_pack_f16x2(lo, hi);
            }
            *reinterpret_cast<uint4*>(dst + w * 8) =
                make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        }
    }
}

/* Prepare stage for the fast multi-token HC pre path. The first 512/520
 * blocks predecode W4/W8 weights into FP16 workspace tiles; the remaining
 * one-block-per-token blocks compute per-stream RMS inverse scales. */
template <typename T, int QMode>
__global__ void hc_pre_prepare_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    WeightDesc down_weight,
    WeightDesc inject_weight,
    WeightDesc up_weight,
    int has_inject,
    float* __restrict__ inv_scale,
    __half* __restrict__ down_h,
    __half* __restrict__ inject_h,
    __half* __restrict__ up_h,
    uint64_t tokens,
    float eps) {
    __shared__ float s_sum[8];
    const unsigned tid = threadIdx.x;
    const uint64_t decode_blocks = has_inject != 0 ? 516ull : 512ull;
    if (static_cast<uint64_t>(blockIdx.x) < decode_blocks) {
        const uint64_t gid =
            static_cast<uint64_t>(blockIdx.x) * 256ull + tid;
        constexpr uint64_t kDownGroups = 256ull * 256ull;
        constexpr uint64_t kUpGroups = 8192ull * 8ull;
        if (gid < kDownGroups) {
            hc_decode_weight_group<QMode, 8192>(down_weight, gid, down_h);
        } else if (gid < kDownGroups + kUpGroups) {
            hc_decode_weight_group<QMode, 256>(
                up_weight, gid - kDownGroups, up_h);
        } else if (has_inject != 0) {
            hc_decode_weight_group<QMode, 8192>(
                inject_weight, gid - kDownGroups - kUpGroups, inject_h);
        }
        return;
    }
    const uint64_t token =
        static_cast<uint64_t>(blockIdx.x) - decode_blocks;
    if (token >= tokens) {
        return;
    }
    const int lane = static_cast<int>(tid) & 31;
    const int warp = static_cast<int>(tid) >> 5;
    const uint64_t base = token * 8192ull + static_cast<uint64_t>(tid) * 32ull;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 p = *reinterpret_cast<const uint4*>(input + base + j * 8);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float2 f = hc_to_float2_bits<T>(words[w]);
            sum = fmaf(f.x, f.x, sum);
            sum = fmaf(f.y, f.y, sum);
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        s_sum[warp] = sum;
    }
    __syncthreads();
    if (tid < 4) {
        const int stream = static_cast<int>(tid);
        const double total =
            static_cast<double>(s_sum[stream * 2]) +
            static_cast<double>(s_sum[stream * 2 + 1]);
        const double scale =
            1.0 / sqrt(total / 2048.0 + static_cast<double>(eps));
        inv_scale[token * 4ull + static_cast<uint64_t>(stream)] =
            static_cast<float>(scale);
    }
}

/* Weight decode only (no per-token norm scan), used when hc_post already
 * produced this call's per-(token, stream) sum-of-squares totals. */
template <int QMode>
__global__ void hc_pre_decode_weights_kernel(
    WeightDesc down_weight,
    WeightDesc inject_weight,
    WeightDesc up_weight,
    int has_inject,
    __half* __restrict__ down_h,
    __half* __restrict__ inject_h,
    __half* __restrict__ up_h) {
    const uint64_t gid =
        static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    constexpr uint64_t kDownGroups = 256ull * 256ull;
    constexpr uint64_t kUpGroups = 8192ull * 8ull;
    if (gid < kDownGroups) {
        hc_decode_weight_group<QMode, 8192>(down_weight, gid, down_h);
    } else if (gid < kDownGroups + kUpGroups) {
        hc_decode_weight_group<QMode, 256>(up_weight, gid - kDownGroups, up_h);
    } else if (has_inject != 0) {
        const uint64_t idx = gid - kDownGroups - kUpGroups;
        if (idx < 4ull * 256ull) {
            hc_decode_weight_group<QMode, 8192>(inject_weight, idx, inject_h);
        }
    }
}

__global__ void hc_pre_totals_to_inv_kernel(
    const double* __restrict__ totals,
    float* __restrict__ inv_scale,
    uint64_t count,
    float eps) {
    const uint64_t i =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    inv_scale[i] = static_cast<float>(
        1.0 / sqrt(totals[i] / 2048.0 + static_cast<double>(eps)));
}

/* Fast multi-token down + inject GEMM (BM=96, BN=64, BK=64). Four warps
 * each own a 48x32 output tile (R=3 m16 tiles, C=4 n8 tiles). Block x == 0
 * also computes the four inject rows as an extra N=8 MMA tile per m16 row,
 * with the row tiles split across its two warp_n halves to keep work
 * balanced and reuse the already-scaled A fragments. */
template <typename T>
__global__ void hc_pre_down_inject_fast2_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    const __half* __restrict__ down_h,
    const __half* __restrict__ inject_h,
    int has_inject,
    float* __restrict__ low_flat,
    T* __restrict__ inject_out,
    uint64_t tokens) {
    constexpr int BM = 96;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BStride = 72;
    constexpr int nsteps = 8192 / BK;
    __shared__ __align__(16) T s_a[2][BM][BStride];
    __shared__ __align__(16) __half s_w[2][BN][BStride];
    __shared__ __align__(16) __half s_iw[2][8][BStride];
    __shared__ __align__(16) float s_gamma[2][BK];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group = lane >> 2;
    const int pair = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const bool compute_inj = (blockIdx.x == 0) && (has_inject != 0);
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;

    auto load_tile = [&](int buf, int k0) {
#pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int chunk = tid + it * 128;
            const int row = chunk >> 3;
            const int kc = chunk & 7;
            const uint64_t tok = m0 + static_cast<uint64_t>(row);
            T* dst = &s_a[buf][row][kc * 8];
            if (tok < tokens) {
                hc_cp_async_16(
                    dst, input + tok * 8192ull +
                             static_cast<uint64_t>(k0) +
                             static_cast<uint64_t>(kc) * 8u);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int chunk = tid + it * 128;
            const int row = chunk >> 3;
            const int kc = chunk & 7;
            const uint64_t wrow = n0 + static_cast<uint64_t>(row);
            hc_cp_async_16(
                &s_w[buf][row][kc * 8],
                down_h + wrow * 8192ull +
                    static_cast<uint64_t>(k0 + kc * 8));
        }
        if (compute_inj && tid < 64) {
            const int row = tid >> 3;
            const int kc = tid & 7;
            hc_cp_async_16(
                &s_iw[buf][row][kc * 8],
                inject_h + static_cast<uint64_t>(row) * 8192ull +
                    static_cast<uint64_t>(k0 + kc * 8));
        }
        if (tid < BK) {
            s_gamma[buf][tid] = to_float(norm_weight[k0 + tid]);
        }
        hc_cp_async_commit();
    };

    load_tile(0, 0);
    load_tile(1, BK);
    float acc[3][4][4] = {};
    float acc_inj[2][4] = {};
    float inv[3][2];
    const int base_row = warp_m * 48;
    for (int step = 0; step < nsteps; ++step) {
        const int buf = step & 1;
        if (step + 1 < nsteps) {
            hc_cp_async_wait<1>();
        } else {
            hc_cp_async_wait<0>();
        }
        __syncthreads();
        const int k0 = step * BK;
        if ((k0 & 2047) == 0) {
            const int stream = k0 >> 11;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const uint64_t t0 =
                    m0 + static_cast<uint64_t>(base_row + r * 16 + group);
                const uint64_t t1 = t0 + 8;
                inv[r][0] =
                    (t0 < tokens)
                        ? inv_scale[t0 * 4ull + static_cast<uint64_t>(stream)]
                        : 0.0f;
                inv[r][1] =
                    (t1 < tokens)
                        ? inv_scale[t1 * 4ull + static_cast<uint64_t>(stream)]
                        : 0.0f;
            }
        }
#pragma unroll
        for (int ksub = 0; ksub < BK; ksub += 16) {
            const int ac0 = ksub + 2 * pair;
            const int ac1 = ac0 + 8;
            const float2 g0 =
                *reinterpret_cast<const float2*>(&s_gamma[buf][ac0]);
            const float2 g1 =
                *reinterpret_cast<const float2*>(&s_gamma[buf][ac1]);
            uint32_t a_reg[3][4];
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int row0 = base_row + r * 16 + group;
                const int row1 = row0 + 8;
                const T* b0a = &s_a[buf][row0][0];
                const T* b1a = &s_a[buf][row1][0];
                const uint32_t ra0 =
                    *reinterpret_cast<const uint32_t*>(b0a + ac0);
                const uint32_t ra2 =
                    *reinterpret_cast<const uint32_t*>(b0a + ac1);
                const uint32_t ra1 =
                    *reinterpret_cast<const uint32_t*>(b1a + ac0);
                const uint32_t ra3 =
                    *reinterpret_cast<const uint32_t*>(b1a + ac1);
                a_reg[r][0] = hc_scale_pair<T>(ra0, g0, inv[r][0]);
                a_reg[r][1] = hc_scale_pair<T>(ra1, g0, inv[r][1]);
                a_reg[r][2] = hc_scale_pair<T>(ra2, g1, inv[r][0]);
                a_reg[r][3] = hc_scale_pair<T>(ra3, g1, inv[r][1]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int wr = warp_n * 32 + c * 8 + group;
                const __half* wb = &s_w[buf][wr][0];
                const uint32_t b0 =
                    *reinterpret_cast<const uint32_t*>(wb + ksub + 2 * pair);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                    wb + ksub + 2 * pair + 8);
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    hc_mma_f16_m16n8k16(acc[r][c], a_reg[r][0], a_reg[r][1],
                                        a_reg[r][2], a_reg[r][3], b0, b1);
                }
            }
            if (compute_inj) {
                const uint32_t ib0 = *reinterpret_cast<const uint32_t*>(
                    &s_iw[buf][group][ksub + 2 * pair]);
                const uint32_t ib1 = *reinterpret_cast<const uint32_t*>(
                    &s_iw[buf][group][ksub + 2 * pair + 8]);
                if (warp_n == 0) {
                    hc_mma_f16_m16n8k16(acc_inj[0], a_reg[0][0], a_reg[0][1],
                                        a_reg[0][2], a_reg[0][3], ib0, ib1);
                    hc_mma_f16_m16n8k16(acc_inj[1], a_reg[1][0], a_reg[1][1],
                                        a_reg[1][2], a_reg[1][3], ib0, ib1);
                } else {
                    hc_mma_f16_m16n8k16(acc_inj[0], a_reg[2][0], a_reg[2][1],
                                        a_reg[2][2], a_reg[2][3], ib0, ib1);
                }
            }
        }
        __syncthreads();
        const int next = step + 2;
        if (next < nsteps) {
            load_tile(buf, next * BK);
        }
    }
    constexpr float inv_hc = 0.25f;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int row0 = base_row + r * 16 + group;
        const int row1 = row0 + 8;
        const uint64_t t0 = m0 + static_cast<uint64_t>(row0);
        const uint64_t t1 = m0 + static_cast<uint64_t>(row1);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = warp_n * 32 + c * 8 + 2 * pair;
            const uint64_t gcol = n0 + static_cast<uint64_t>(col);
            if (t0 < tokens) {
                const float v0 = acc[r][c][0] * inv_hc;
                const float v1 = acc[r][c][1] * inv_hc;
                *reinterpret_cast<float2*>(low_flat + t0 * 256ull + gcol) =
                    make_float2(hc_fast_silu(v0), hc_fast_silu(v1));
            }
            if (t1 < tokens) {
                const float v0 = acc[r][c][2] * inv_hc;
                const float v1 = acc[r][c][3] * inv_hc;
                *reinterpret_cast<float2*>(low_flat + t1 * 256ull + gcol) =
                    make_float2(hc_fast_silu(v0), hc_fast_silu(v1));
            }
        }
    }
    if (compute_inj && pair < 2) {
        const int col = 2 * pair;
        const uint64_t ccol = static_cast<uint64_t>(col);
        if (warp_n == 0) {
            const int r0row = base_row + group;
            const uint64_t a0t0 = m0 + static_cast<uint64_t>(r0row);
            const uint64_t a0t1 = a0t0 + 8;
            if (a0t0 < tokens) {
                hc_store_pair<T>(inject_out + a0t0 * 4ull + ccol,
                    2.0f * hc_fast_sigmoid(acc_inj[0][0] * inv_hc),
                    2.0f * hc_fast_sigmoid(acc_inj[0][1] * inv_hc));
            }
            if (a0t1 < tokens) {
                hc_store_pair<T>(inject_out + a0t1 * 4ull + ccol,
                    2.0f * hc_fast_sigmoid(acc_inj[0][2] * inv_hc),
                    2.0f * hc_fast_sigmoid(acc_inj[0][3] * inv_hc));
            }
            const int r1row = base_row + 16 + group;
            const uint64_t a1t0 = m0 + static_cast<uint64_t>(r1row);
            const uint64_t a1t1 = a1t0 + 8;
            if (a1t0 < tokens) {
                hc_store_pair<T>(inject_out + a1t0 * 4ull + ccol,
                    2.0f * hc_fast_sigmoid(acc_inj[1][0] * inv_hc),
                    2.0f * hc_fast_sigmoid(acc_inj[1][1] * inv_hc));
            }
            if (a1t1 < tokens) {
                hc_store_pair<T>(inject_out + a1t1 * 4ull + ccol,
                    2.0f * hc_fast_sigmoid(acc_inj[1][2] * inv_hc),
                    2.0f * hc_fast_sigmoid(acc_inj[1][3] * inv_hc));
            }
        } else {
            const int r2row = base_row + 32 + group;
            const uint64_t a2t0 = m0 + static_cast<uint64_t>(r2row);
            const uint64_t a2t1 = a2t0 + 8;
            if (a2t0 < tokens) {
                hc_store_pair<T>(inject_out + a2t0 * 4ull + ccol,
                    2.0f * hc_fast_sigmoid(acc_inj[0][0] * inv_hc),
                    2.0f * hc_fast_sigmoid(acc_inj[0][1] * inv_hc));
            }
            if (a2t1 < tokens) {
                hc_store_pair<T>(inject_out + a2t1 * 4ull + ccol,
                    2.0f * hc_fast_sigmoid(acc_inj[0][2] * inv_hc),
                    2.0f * hc_fast_sigmoid(acc_inj[0][3] * inv_hc));
            }
        }
    }
}

/* Fast multi-token up projection fused with the four-stream mix. Low-rank
 * activations stay resident in shared memory as FP16; predecoded up weights
 * stream through a double-buffered cp.async pipeline. */
template <typename T>
__global__ void hc_pre_up_mix_fast_kernel(
    const float* __restrict__ low_flat,
    const __half* __restrict__ up_h,
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    T* __restrict__ mixed_out,
    uint64_t tokens) {
    constexpr int BM = 64;
    constexpr int BD = 64;
    constexpr int BK = 32;
    constexpr int AStride = 264;
    constexpr int WStride = 40;
    __shared__ __align__(16) __half s_a[BM][AStride];
    __shared__ __align__(16) __half s_w[2][BD][WStride];
    __shared__ __align__(16) float s_gamma[4][BD];
    __shared__ __align__(16) float s_inv[BM][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group = lane >> 2;
    const int pair = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const uint64_t d0 = static_cast<uint64_t>(blockIdx.x) * BD;
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;

#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx4 = tid + it * 256;
        const int row = idx4 >> 6;
        const int c4 = idx4 & 63;
        const uint64_t tok = m0 + static_cast<uint64_t>(row);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok < tokens) {
            v = *reinterpret_cast<const float4*>(
                low_flat + tok * 256ull + static_cast<uint64_t>(c4) * 4ull);
        }
        *reinterpret_cast<uint2*>(&s_a[row][c4 * 4]) =
            make_uint2(hc_pack_f16x2(v.x, v.y), hc_pack_f16x2(v.z, v.w));
    }
    {
        const int s = tid >> 6;
        const int di = tid & 63;
        s_gamma[s][di] = to_float(
            norm_weight[static_cast<uint64_t>(s) * 2048ull + d0 +
                        static_cast<uint64_t>(di)]);
        const int tok = tid >> 2;
        const int si = tid & 3;
        const uint64_t gt = m0 + static_cast<uint64_t>(tok);
        s_inv[tok][si] = (gt < tokens)
                             ? inv_scale[gt * 4ull + static_cast<uint64_t>(si)]
                             : 0.0f;
    }
    __syncthreads();

    const int row0_l = warp_m * 16 + group;
    const int row1_l = row0_l + 8;
    const uint64_t t0 = m0 + static_cast<uint64_t>(row0_l);
    const uint64_t t1 = m0 + static_cast<uint64_t>(row1_l);
    float mixed[4][4] = {};
    for (int s = 0; s < 4; ++s) {
        float acc[4][4] = {};
        auto load_w = [&](int buf, int k0) {
            const int row = tid >> 2;
            const int kc = tid & 3;
            const uint64_t wrow =
                static_cast<uint64_t>(s) * 2048ull + d0 +
                static_cast<uint64_t>(row);
            hc_cp_async_16(
                &s_w[buf][row][kc * 8],
                up_h + wrow * 256ull +
                    static_cast<uint64_t>(k0 + kc * 8));
            hc_cp_async_commit();
        };
        load_w(0, 0);
        load_w(1, BK);
        for (int step = 0; step < 8; ++step) {
            const int buf = step & 1;
            if (step + 1 < 8) {
                hc_cp_async_wait<1>();
            } else {
                hc_cp_async_wait<0>();
            }
            __syncthreads();
            const int kbase = step * BK;
#pragma unroll
            for (int ksub = 0; ksub < BK; ksub += 16) {
                const int ac0 = kbase + ksub + 2 * pair;
                const int ac1 = ac0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
                    &s_a[row0_l][ac0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
                    &s_a[row1_l][ac0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
                    &s_a[row0_l][ac1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
                    &s_a[row1_l][ac1]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int wr = warp_n * 32 + nt * 8 + group;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                        &s_w[buf][wr][ksub + 2 * pair]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                        &s_w[buf][wr][ksub + 2 * pair + 8]);
                    hc_mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
            const int next = step + 2;
            if (next < 8) {
                load_w(buf, next * BK);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int dim_l = warp_n * 32 + nt * 8 + 2 * pair;
            const uint64_t gd = d0 + static_cast<uint64_t>(dim_l);
            const float2 gam =
                *reinterpret_cast<const float2*>(&s_gamma[s][dim_l]);
            const float inv0 = s_inv[row0_l][s];
            const float inv1 = s_inv[row1_l][s];
            const uint64_t ch =
                static_cast<uint64_t>(s) * 2048ull + gd;
            float2 x0 = make_float2(0.0f, 0.0f);
            float2 x1 = make_float2(0.0f, 0.0f);
            if (t0 < tokens) {
                const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                    input + t0 * 8192ull + ch);
                x0 = hc_to_float2_bits<T>(raw);
            }
            if (t1 < tokens) {
                const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                    input + t1 * 8192ull + ch);
                x1 = hc_to_float2_bits<T>(raw);
            }
            const float h00 = hc_round_half((x0.x * inv0) * gam.x);
            const float h01 = hc_round_half((x0.y * inv0) * gam.y);
            const float h10 = hc_round_half((x1.x * inv1) * gam.x);
            const float h11 = hc_round_half((x1.y * inv1) * gam.y);
            mixed[nt][0] = fmaf(hc_fast_sigmoid(acc[nt][0]), h00,
                                mixed[nt][0]);
            mixed[nt][1] = fmaf(hc_fast_sigmoid(acc[nt][1]), h01,
                                mixed[nt][1]);
            mixed[nt][2] = fmaf(hc_fast_sigmoid(acc[nt][2]), h10,
                                mixed[nt][2]);
            mixed[nt][3] = fmaf(hc_fast_sigmoid(acc[nt][3]), h11,
                                mixed[nt][3]);
        }
    }
    constexpr float inv_hc = 0.25f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dim_l = warp_n * 32 + nt * 8 + 2 * pair;
        const uint64_t gd = d0 + static_cast<uint64_t>(dim_l);
        if (t0 < tokens) {
            hc_store_pair<T>(mixed_out + t0 * 2048ull + gd,
                             mixed[nt][0] * inv_hc, mixed[nt][1] * inv_hc);
        }
        if (t1 < tokens) {
            hc_store_pair<T>(mixed_out + t1 * 2048ull + gd,
                             mixed[nt][2] * inv_hc, mixed[nt][3] * inv_hc);
        }
    }
}

/* ---- Basalt-style prefill HC kernels -------------------------------------
 * 128-token tiles, 3-stage cp.async, XOR-swizzled shared, ldmatrix and
 * m16n8k16 FP16 MMA. The down kernel normalizes the raw input tile in place
 * inside shared memory (stream-major K order) and fuses the inject rows in
 * the first N tile; the up kernel fuses the up product with the four-stream
 * gate mix and prefetches the residual rows into L2 before its epilogue. */
__device__ __forceinline__ int hc_pref_swz(int row, int chunk) {
    return row * 32 + ((chunk ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ void hc_pref_ldsm4(uint32_t (&r)[4],
                                              const void* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa =
        static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(sa));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}
__device__ __forceinline__ void hc_pref_cp16(void* smem, const void* gmem,
                                             bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa =
        static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa),
                 "l"(gmem), "r"(valid ? 16 : 0));
#else
    (void)valid;
    *reinterpret_cast<uint4*>(smem) =
        *reinterpret_cast<const uint4*>(gmem);
#endif
}
__device__ __forceinline__ void hc_pref_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void hc_pref_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
__device__ __forceinline__ void hc_pref_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(ptr));
}

constexpr int HC_PREF_BM = 128;
constexpr int HC_PREF_BD = 32;
constexpr int HC_PREF_BN = 128;
constexpr int HC_PREF_BK = 32;
constexpr int HC_PREF_ST = 3;
constexpr int HC_PREF_DOWN_KT = 8192 / HC_PREF_BK;
constexpr int HC_PREF_UP_KT = 256 / HC_PREF_BK;
constexpr int HC_PREF_SMEM = HC_PREF_ST * (HC_PREF_BM + HC_PREF_BN) *
                             HC_PREF_BK * 2;

template <typename T>
__global__ void __launch_bounds__(256, 2) hc_pre_down_inject_fast3_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    const __half* __restrict__ down_h,
    const __half* __restrict__ inject_h,
    int has_inject,
    __half* __restrict__ low_h,
    T* __restrict__ inject_out,
    uint64_t tokens) {
    extern __shared__ __align__(16) uint16_t dn_smem[];
    uint16_t* As = dn_smem;
    uint16_t* Bs = dn_smem + HC_PREF_ST * HC_PREF_BM * HC_PREF_BK;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 3;
    const int wn = warp >> 2;
    const int g = lane >> 2;
    const int q = lane & 3;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * HC_PREF_BN;
    const uint64_t t0 = static_cast<uint64_t>(blockIdx.y) * HC_PREF_BM;
    const bool n_tile0 = (blockIdx.x == 0);
    const bool do_inj = n_tile0 && (has_inject != 0) && (wn == 0);
    const int arow0 = tid >> 2;
    const int ach = tid & 3;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const bool ok = t0 + static_cast<uint64_t>(row) < tokens;
            const T* src = input +
                           (ok ? (t0 + static_cast<uint64_t>(row)) * 8192ull
                               : 0ull) +
                           static_cast<uint64_t>(kt) * HC_PREF_BK +
                               static_cast<uint64_t>(ch) * 8u;
            hc_pref_cp16(As + st * HC_PREF_BM * HC_PREF_BK +
                             hc_pref_swz(row, ch),
                         src, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            hc_pref_cp16(Bs + st * HC_PREF_BN * HC_PREF_BK +
                             hc_pref_swz(row, ch),
                         down_h + (n0 + static_cast<uint64_t>(row)) * 8192ull +
                             static_cast<uint64_t>(kt * HC_PREF_BK + ch * 8),
                         true);
        }
        hc_pref_commit();
    };
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;
    float acc_inj[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc_inj[mt][e] = 0.0f;
    load(0, 0);
    load(1, 1);
    int prev_stream = -1;
    float inv_a = 0.0f, inv_b = 0.0f;
#pragma unroll 1
    for (int kt = 0; kt < HC_PREF_DOWN_KT; ++kt) {
        hc_pref_wait1();
        const int stage = kt % HC_PREF_ST;
        const int stream = kt >> 6;
        if (stream != prev_stream) {
            prev_stream = stream;
            const uint64_t ta = t0 + static_cast<uint64_t>(arow0);
            const uint64_t tb = ta + 64ull;
            inv_a = (ta < tokens)
                        ? inv_scale[ta * 4ull + static_cast<uint64_t>(stream)]
                        : 0.0f;
            inv_b = (tb < tokens)
                        ? inv_scale[tb * 4ull + static_cast<uint64_t>(stream)]
                        : 0.0f;
        }
        const uint4 gr = *reinterpret_cast<const uint4*>(
            norm_weight +
            static_cast<uint64_t>(kt) * HC_PREF_BK +
            static_cast<uint64_t>(ach) * 8u);
        const float2 g0 = hc_to_float2_bits<T>(gr.x);
        const float2 g1 = hc_to_float2_bits<T>(gr.y);
        const float2 g2 = hc_to_float2_bits<T>(gr.z);
        const float2 g3 = hc_to_float2_bits<T>(gr.w);
        uint16_t* p0 = As + stage * HC_PREF_BM * HC_PREF_BK +
                       hc_pref_swz(arow0, ach);
        uint16_t* p1 = As + stage * HC_PREF_BM * HC_PREF_BK +
                       hc_pref_swz(arow0 + 64, ach);
        const uint4 r0 = *reinterpret_cast<const uint4*>(p0);
        const uint4 r1 = *reinterpret_cast<const uint4*>(p1);
        const float2 a0 = hc_to_float2_bits<T>(r0.x);
        const float2 a1 = hc_to_float2_bits<T>(r0.y);
        const float2 a2 = hc_to_float2_bits<T>(r0.z);
        const float2 a3 = hc_to_float2_bits<T>(r0.w);
        const float2 b0 = hc_to_float2_bits<T>(r1.x);
        const float2 b1 = hc_to_float2_bits<T>(r1.y);
        const float2 b2 = hc_to_float2_bits<T>(r1.z);
        const float2 b3 = hc_to_float2_bits<T>(r1.w);
        *reinterpret_cast<uint4*>(p0) = make_uint4(
            hc_pack_f16x2((a0.x * inv_a) * g0.x, (a0.y * inv_a) * g0.y),
            hc_pack_f16x2((a1.x * inv_a) * g1.x, (a1.y * inv_a) * g1.y),
            hc_pack_f16x2((a2.x * inv_a) * g2.x, (a2.y * inv_a) * g2.y),
            hc_pack_f16x2((a3.x * inv_a) * g3.x, (a3.y * inv_a) * g3.y));
        *reinterpret_cast<uint4*>(p1) = make_uint4(
            hc_pack_f16x2((b0.x * inv_b) * g0.x, (b0.y * inv_b) * g0.y),
            hc_pack_f16x2((b1.x * inv_b) * g1.x, (b1.y * inv_b) * g1.y),
            hc_pack_f16x2((b2.x * inv_b) * g2.x, (b2.y * inv_b) * g2.y),
            hc_pack_f16x2((b3.x * inv_b) * g3.x, (b3.y * inv_b) * g3.y));
        __syncthreads();
        if (kt + HC_PREF_ST - 1 < HC_PREF_DOWN_KT) {
            load((kt + HC_PREF_ST - 1) % HC_PREF_ST,
                 kt + HC_PREF_ST - 1);
        } else {
            hc_pref_commit();
        }
        const uint16_t* a_s = As + stage * HC_PREF_BM * HC_PREF_BK;
        const uint16_t* b_s = Bs + stage * HC_PREF_BN * HC_PREF_BK;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[2][4], b[4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                hc_pref_ldsm4(
                    a[mt],
                    a_s + hc_pref_swz(wm * 32 + mt * 16 + (lane & 15),
                                      kk * 2 + (lane >> 4)));
#pragma unroll
            for (int g4 = 0; g4 < 4; ++g4)
                hc_pref_ldsm4(
                    b[g4],
                    b_s + hc_pref_swz(wn * 64 + g4 * 16 + (lane & 7) +
                                          ((lane >> 4) << 3),
                                      kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int g4 = 0; g4 < 4; ++g4)
#pragma unroll
                    for (int db = 0; db < 2; ++db) {
                        const int nt = g4 * 2 + db;
                        hc_mma_f16_m16n8k16(
                            acc[mt][nt], a[mt][0], a[mt][1], a[mt][2],
                            a[mt][3], b[g4][db * 2], b[g4][db * 2 + 1]);
                    }
            if (do_inj) {
                uint32_t ib0 = 0u, ib1 = 0u;
                if (g < 4) {
                    const __half* ip =
                        inject_h + static_cast<uint64_t>(g) * 8192ull +
                        static_cast<uint64_t>(kt * HC_PREF_BK + kk * 16 +
                                              2 * q);
                    ib0 = *reinterpret_cast<const uint32_t*>(ip);
                    ib1 = *reinterpret_cast<const uint32_t*>(ip + 8);
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
                    hc_mma_f16_m16n8k16(acc_inj[mt], a[mt][0], a[mt][1],
                                        a[mt][2], a[mt][3], ib0, ib1);
            }
        }
    }
    constexpr float inv_hc = 0.25f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col = static_cast<int>(n0) + wn * 64 + nt * 8 + 2 * q;
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const uint64_t t =
                    t0 + static_cast<uint64_t>(wm * 32 + mt * 16 + rh * 8 + g);
                if (t >= tokens) continue;
                const float v0 = acc[mt][nt][rh * 2 + 0] * inv_hc;
                const float v1 = acc[mt][nt][rh * 2 + 1] * inv_hc;
                *reinterpret_cast<uint32_t*>(low_h + t * 256ull +
                                             static_cast<uint64_t>(col)) =
                    hc_pack_f16x2(hc_fast_silu(v0), hc_fast_silu(v1));
            }
        }
    if (do_inj && q < 2) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const uint64_t t =
                    t0 + static_cast<uint64_t>(wm * 32 + mt * 16 + rh * 8 + g);
                if (t >= tokens) continue;
                const int col = 2 * q;
                hc_store_pair<T>(
                    inject_out + t * 4ull + static_cast<uint64_t>(col),
                    2.0f * hc_fast_sigmoid(acc_inj[mt][rh * 2 + 0] * inv_hc),
                    2.0f * hc_fast_sigmoid(acc_inj[mt][rh * 2 + 1] * inv_hc));
            }
    }
}

template <typename T>
__global__ void __launch_bounds__(256, 2) hc_pre_up_mix_fast3_kernel(
    const __half* __restrict__ low_h,
    const __half* __restrict__ up_h,
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    T* __restrict__ mixed_out,
    uint64_t tokens) {
    extern __shared__ __align__(16) uint16_t um_smem[];
    uint16_t* As = um_smem;
    uint16_t* Bs = um_smem + HC_PREF_ST * HC_PREF_BM * HC_PREF_BK;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp & 3;
    const int wn = warp >> 2;
    const uint64_t d0 = static_cast<uint64_t>(blockIdx.x) * HC_PREF_BD;
    const uint64_t t0 = static_cast<uint64_t>(blockIdx.y) * HC_PREF_BM;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const bool ok = t0 + static_cast<uint64_t>(row) < tokens;
            const __half* src =
                low_h + (ok ? (t0 + static_cast<uint64_t>(row)) * 256ull
                            : 0ull) +
                static_cast<uint64_t>(kt * HC_PREF_BK + ch * 8);
            hc_pref_cp16(As + st * HC_PREF_BM * HC_PREF_BK +
                             hc_pref_swz(row, ch),
                         src, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int ch = id & 3;
            const uint64_t wr =
                static_cast<uint64_t>(row / HC_PREF_BD) * 2048ull + d0 +
                static_cast<uint64_t>(row % HC_PREF_BD);
            hc_pref_cp16(Bs + st * HC_PREF_BN * HC_PREF_BK +
                             hc_pref_swz(row, ch),
                         up_h + wr * 256ull +
                             static_cast<uint64_t>(kt * HC_PREF_BK + ch * 8),
                         true);
        }
        hc_pref_commit();
    };
    if constexpr (true) {
        // Bring this tile's residual rows into L2 while the up product runs.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256;
            const int row = id >> 2;
            const int c = id & 3;
            const uint64_t t = t0 + static_cast<uint64_t>(row);
            if (t < tokens) {
                hc_pref_l2(input + t * 8192ull +
                           static_cast<uint64_t>(c) * 2048ull + d0);
            }
        }
    }
    float acc[2][4][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0.0f;
    load(0, 0);
    load(1, 1);
#pragma unroll 1
    for (int kt = 0; kt < HC_PREF_UP_KT; ++kt) {
        hc_pref_wait1();
        __syncthreads();
        if (kt + HC_PREF_ST - 1 < HC_PREF_UP_KT) {
            load((kt + HC_PREF_ST - 1) % HC_PREF_ST,
                 kt + HC_PREF_ST - 1);
        } else {
            hc_pref_commit();
        }
        const uint16_t* a_s = As + (kt % HC_PREF_ST) * HC_PREF_BM *
                                       HC_PREF_BK;
        const uint16_t* b_s = Bs + (kt % HC_PREF_ST) * HC_PREF_BN *
                                       HC_PREF_BK;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[2][4], b[4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                hc_pref_ldsm4(
                    a[mt],
                    a_s + hc_pref_swz(wm * 32 + mt * 16 + (lane & 15),
                                      kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < 4; ++c)
                hc_pref_ldsm4(
                    b[c],
                    b_s + hc_pref_swz(c * HC_PREF_BD + wn * 16 +
                                          (lane & 7) + ((lane >> 4) << 3),
                                      kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int c = 0; c < 4; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db)
                        hc_mma_f16_m16n8k16(
                            acc[mt][c][db], a[mt][0], a[mt][1], a[mt][2],
                            a[mt][3], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    const int g = lane >> 2;
    const int q = lane & 3;
    const int dbase = static_cast<int>(d0) + wn * 16 + 2 * q;
    constexpr float inv_hc = 0.25f;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const uint64_t t =
                t0 + static_cast<uint64_t>(wm * 32 + mt * 16 + rh * 8 + g);
            if (t >= tokens) continue;
            const float4 inv4 =
                *reinterpret_cast<const float4*>(inv_scale + t * 4ull);
            const float invv[4] = {inv4.x, inv4.y, inv4.z, inv4.w};
            float out0[2] = {0.0f, 0.0f};
            float out1[2] = {0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint64_t nbase =
                    static_cast<uint64_t>(c) * 2048ull +
                    static_cast<uint64_t>(dbase);
                const float2 ga0 = hc_to_float2_bits<T>(
                    *reinterpret_cast<const uint32_t*>(norm_weight + nbase));
                const float2 ga1 = hc_to_float2_bits<T>(
                    *reinterpret_cast<const uint32_t*>(norm_weight + nbase + 8));
                const uint64_t base = t * 8192ull + nbase;
                const float2 x0 = hc_to_float2_bits<T>(
                    *reinterpret_cast<const uint32_t*>(input + base));
                const float2 x1 = hc_to_float2_bits<T>(
                    *reinterpret_cast<const uint32_t*>(input + base + 8));
                const float inv = invv[c];
                const float h00 = hc_round_half((x0.x * inv) * ga0.x);
                const float h01 = hc_round_half((x0.y * inv) * ga0.y);
                const float h10 = hc_round_half((x1.x * inv) * ga1.x);
                const float h11 = hc_round_half((x1.y * inv) * ga1.y);
                out0[0] = fmaf(hc_fast_sigmoid(acc[mt][c][0][rh * 2 + 0]), h00,
                               out0[0]);
                out0[1] = fmaf(hc_fast_sigmoid(acc[mt][c][0][rh * 2 + 1]), h01,
                               out0[1]);
                out1[0] = fmaf(hc_fast_sigmoid(acc[mt][c][1][rh * 2 + 0]), h10,
                               out1[0]);
                out1[1] = fmaf(hc_fast_sigmoid(acc[mt][c][1][rh * 2 + 1]), h11,
                               out1[1]);
            }
            hc_store_pair<T>(mixed_out + t * 2048ull +
                                 static_cast<uint64_t>(dbase),
                             out0[0] * inv_hc, out0[1] * inv_hc);
            hc_store_pair<T>(mixed_out + t * 2048ull +
                                 static_cast<uint64_t>(dbase) + 8u,
                             out1[0] * inv_hc, out1[1] * inv_hc);
        }
}

/* Small-token (<= 16 tokens) up projection fused with the four-stream mix.
 * Tiles BM=16 x BD=32 per block (four warps each own one 8-column n-tile).
 * Up weights are decoded directly from the quantized source one BK=32
 * step ahead into a double-buffered shared tile; the low-rank activations
 * stay resident in shared memory. */
template <typename T, int QMode>
__global__ void hc_pre_up_mix_small_kernel(
    const float* __restrict__ low_flat,
    WeightDesc up_weight,
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    const float* __restrict__ inv_scale,
    T* __restrict__ mixed_out,
    uint64_t tokens) {
    constexpr int BM = 16;
    constexpr int BD = 32;
    constexpr int BK = 32;
    constexpr int AStride = 264;
    constexpr int WStride = 40;
    constexpr int nsteps = 256 / BK;
    __shared__ __align__(16) __half s_a[BM][AStride];
    __shared__ __align__(16) __half s_w[2][BD][WStride];
    __shared__ __align__(16) float s_gamma[4][BD];
    __shared__ __align__(16) float s_inv[BM][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int group = lane >> 2;
    const int pair = lane & 3;
    const uint64_t d0 = static_cast<uint64_t>(blockIdx.x) * BD;
    const int total_chunks = static_cast<int>(tokens) * 64;
    for (int idx4 = tid; idx4 < total_chunks; idx4 += 128) {
        const int tok = idx4 >> 6;
        const int c4 = idx4 & 63;
        const float4 v = *reinterpret_cast<const float4*>(
            low_flat + static_cast<uint64_t>(tok) * 256ull +
            static_cast<uint64_t>(c4) * 4ull);
        *reinterpret_cast<uint2*>(&s_a[tok][c4 * 4]) =
            make_uint2(hc_pack_f16x2(v.x, v.y), hc_pack_f16x2(v.z, v.w));
    }
    for (int tok = static_cast<int>(tokens); tok < BM; ++tok) {
        for (int c4 = tid; c4 < 64; c4 += 128) {
            *reinterpret_cast<uint2*>(&s_a[tok][c4 * 4]) =
                make_uint2(0u, 0u);
        }
    }
    for (int idx = tid; idx < 4 * BD; idx += 128) {
        const int s = idx / BD;
        const int di = idx % BD;
        s_gamma[s][di] = to_float(
            norm_weight[static_cast<uint64_t>(s) * 2048ull + d0 +
                        static_cast<uint64_t>(di)]);
    }
    for (int idx = tid; idx < BM * 4; idx += 128) {
        const int tok = idx >> 2;
        const int s = idx & 3;
        s_inv[tok][s] =
            (static_cast<uint64_t>(tok) < tokens)
                ? inv_scale[static_cast<uint64_t>(tok) * 4ull +
                            static_cast<uint64_t>(s)]
                : 0.0f;
    }
    __syncthreads();
    const int warp_dim_base = warp * 8;
    float mixed[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < 4; ++s) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto decode_tile = [&](int buf, int kstep) {
            const int row = tid >> 2;
            const int kc = tid & 3;
            const uint64_t wrow =
                static_cast<uint64_t>(s) * 2048ull + d0 +
                static_cast<uint64_t>(row);
            __half* dst = &s_w[buf][row][kc * 8];
            if constexpr (QMode == 0) {
                const uint8_t* row_bytes = up_weight.qdata + wrow * 128ull;
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                    row_bytes + static_cast<uint64_t>(kstep) * 16ull +
                    static_cast<uint64_t>(kc) * 4ull);
                const float scale = f16_bits_to_f32(
                    up_weight.scales[wrow * 8ull +
                                     static_cast<uint64_t>(kstep)]);
                uint32_t pairs[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (packed >> (b * 8)) & 0xFFu;
                    pairs[b] = hc_pack_f16x2(
                        int4_nibble_to_f32(byte & 0x0Fu) * scale,
                        int4_nibble_to_f32(byte >> 4) * scale);
                }
                *reinterpret_cast<uint4*>(dst) =
                    make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            } else {
                const int8_t* row_data =
                    reinterpret_cast<const int8_t*>(up_weight.qdata) +
                    wrow * 256ull + static_cast<uint64_t>(kstep) * 32ull +
                    static_cast<uint64_t>(kc) * 8ull;
                alignas(8) int8_t tmp[8];
                *reinterpret_cast<uint2*>(tmp) =
                    *reinterpret_cast<const uint2*>(row_data);
                const float scale = f16_bits_to_f32(up_weight.scales[wrow]);
                uint32_t pairs[4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    pairs[b] = hc_pack_f16x2(
                        static_cast<float>(tmp[b * 2]) * scale,
                        static_cast<float>(tmp[b * 2 + 1]) * scale);
                }
                *reinterpret_cast<uint4*>(dst) =
                    make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            }
        };
        decode_tile(0, 0);
        __syncthreads();
        for (int step = 0; step < nsteps; ++step) {
            const int buf = step & 1;
            const int kbase = step * BK;
#pragma unroll
            for (int ksub = 0; ksub < BK; ksub += 16) {
                const int ac0 = kbase + ksub + 2 * pair;
                const int ac1 = ac0 + 8;
                const int row0 = group;
                const int row1 = group + 8;
                const uint32_t a0 =
                    *reinterpret_cast<const uint32_t*>(&s_a[row0][ac0]);
                const uint32_t a1 =
                    *reinterpret_cast<const uint32_t*>(&s_a[row1][ac0]);
                const uint32_t a2 =
                    *reinterpret_cast<const uint32_t*>(&s_a[row0][ac1]);
                const uint32_t a3 =
                    *reinterpret_cast<const uint32_t*>(&s_a[row1][ac1]);
                const int wr = warp_dim_base + group;
                const __half* wb = &s_w[buf][wr][0];
                const uint32_t b0 =
                    *reinterpret_cast<const uint32_t*>(wb + ksub + 2 * pair);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                    wb + ksub + 2 * pair + 8);
                hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            }
            if (step + 1 < nsteps) {
                decode_tile(buf ^ 1, step + 1);
            }
            __syncthreads();
        }
        const int row0 = group;
        const int row1 = group + 8;
        const int dim_local = warp_dim_base + 2 * pair;
        const uint64_t gd = d0 + static_cast<uint64_t>(dim_local);
        const float g0 = s_gamma[s][dim_local];
        const float g1 = s_gamma[s][dim_local + 1];
        float2 x0 = make_float2(0.0f, 0.0f);
        float2 x1 = make_float2(0.0f, 0.0f);
        const uint64_t ch =
            static_cast<uint64_t>(s) * 2048ull + gd;
        if (static_cast<uint64_t>(row0) < tokens) {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                input + static_cast<uint64_t>(row0) * 8192ull + ch);
            x0 = hc_to_float2_bits<T>(raw);
        }
        if (static_cast<uint64_t>(row1) < tokens) {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                input + static_cast<uint64_t>(row1) * 8192ull + ch);
            x1 = hc_to_float2_bits<T>(raw);
        }
        const float inv0 = s_inv[row0][s];
        const float inv1 = s_inv[row1][s];
        mixed[0] = fmaf(hc_fast_sigmoid(acc[0]),
                        hc_round_half((x0.x * inv0) * g0), mixed[0]);
        mixed[1] = fmaf(hc_fast_sigmoid(acc[1]),
                        hc_round_half((x0.y * inv0) * g1), mixed[1]);
        mixed[2] = fmaf(hc_fast_sigmoid(acc[2]),
                        hc_round_half((x1.x * inv1) * g0), mixed[2]);
        mixed[3] = fmaf(hc_fast_sigmoid(acc[3]),
                        hc_round_half((x1.y * inv1) * g1), mixed[3]);
    }
    const int row0 = group;
    const int row1 = group + 8;
    const int dim_local = warp_dim_base + 2 * pair;
    const uint64_t gd = d0 + static_cast<uint64_t>(dim_local);
    if (static_cast<uint64_t>(row0) < tokens) {
        hc_store_pair<T>(mixed_out + static_cast<uint64_t>(row0) * 2048ull +
                             gd,
                         mixed[0] * 0.25f, mixed[1] * 0.25f);
    }
    if (static_cast<uint64_t>(row1) < tokens) {
        hc_store_pair<T>(mixed_out + static_cast<uint64_t>(row1) * 2048ull +
                             gd,
                         mixed[2] * 0.25f, mixed[3] * 0.25f);
    }
}

/* Small-token (2..8) HC pre fast path. The norm kernel materializes the
 * per-stream normalized activations in FP16 workspace (identical rounding to
 * the legacy small path). The down/inject kernel reads W4/W8 weights with one
 * 64-thread group per output row and conflict-free float shared chunks of the
 * normalized activations. The up kernel computes 16 output dims x 8 token
 * columns per block with transposed FP16 MMA (four warps, one per stream),
 * preserving the K accumulation order of the legacy m16n8k16 path. */
template <typename T>
__global__ void hc_pre_norm_half_small_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    __half* __restrict__ norm_half,
    uint64_t tokens,
    float eps) {
    constexpr uint64_t kChannel = 8192;
    constexpr uint64_t kHidden = 2048;
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    if (token >= tokens) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_sum[8];
    __shared__ float s_inv[4];
    const uint64_t ch0 = static_cast<uint64_t>(tid) * 32ull;
    float vals[32];
    hc_load16_float(input + token * kChannel + ch0, vals);
    hc_load16_float(input + token * kChannel + ch0 + 16, vals + 16);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        sum = fmaf(vals[i], vals[i], sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        s_sum[warp] = sum;
    }
    __syncthreads();
    if (tid < 4) {
        double total = 0.0;
        total += static_cast<double>(s_sum[tid * 2 + 0]);
        total += static_cast<double>(s_sum[tid * 2 + 1]);
        const double scale =
            1.0 / sqrt(total / static_cast<double>(kHidden) +
                       static_cast<double>(eps));
        s_inv[tid] = static_cast<float>(scale);
    }
    __syncthreads();
    const int stream = tid >> 6;
    const float inv = s_inv[stream];
    float gam[32];
    hc_load16_float(norm_weight + ch0, gam);
    hc_load16_float(norm_weight + ch0 + 16, gam + 16);
    uint32_t pairs[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        pairs[i] = hc_pack_f16x2((vals[2 * i] * inv) * gam[2 * i],
                                 (vals[2 * i + 1] * inv) * gam[2 * i + 1]);
    }
    __half* dst = norm_half + token * kChannel + ch0;
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    *reinterpret_cast<uint4*>(dst + 8) =
        make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
    *reinterpret_cast<uint4*>(dst + 16) =
        make_uint4(pairs[8], pairs[9], pairs[10], pairs[11]);
    *reinterpret_cast<uint4*>(dst + 24) =
        make_uint4(pairs[12], pairs[13], pairs[14], pairs[15]);
}

template <typename T>
__global__ void hc_pre_norm_stream_small_kernel(
    const T* __restrict__ input,
    const T* __restrict__ norm_weight,
    __half* __restrict__ norm_half,
    uint64_t tokens,
    float eps) {
    const uint64_t token = static_cast<uint64_t>(blockIdx.x);
    const uint64_t stream = static_cast<uint64_t>(blockIdx.y);
    if (token >= tokens) {
        return;
    }
    constexpr uint64_t kChannel = 8192;
    constexpr uint64_t kHidden = 2048;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_sum[2];
    const uint64_t ch0 = stream * kHidden + static_cast<uint64_t>(tid) * 32ull;
    float vals[32];
    hc_load16_float(input + token * kChannel + ch0, vals);
    hc_load16_float(input + token * kChannel + ch0 + 16, vals + 16);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        sum = fmaf(vals[i], vals[i], sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        s_sum[warp] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        const double total =
            static_cast<double>(s_sum[0]) + static_cast<double>(s_sum[1]);
        s_sum[0] = static_cast<float>(
            1.0 / sqrt(total / static_cast<double>(kHidden) +
                       static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv = s_sum[0];
    float gam[32];
    hc_load16_float(norm_weight + ch0, gam);
    hc_load16_float(norm_weight + ch0 + 16, gam + 16);
    uint32_t pairs[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        pairs[i] = hc_pack_f16x2((vals[2 * i] * inv) * gam[2 * i],
                                 (vals[2 * i + 1] * inv) * gam[2 * i + 1]);
    }
    __half* dst = norm_half + token * kChannel + ch0;
    *reinterpret_cast<uint4*>(dst) =
        make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    *reinterpret_cast<uint4*>(dst + 8) =
        make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
    *reinterpret_cast<uint4*>(dst + 16) =
        make_uint4(pairs[8], pairs[9], pairs[10], pairs[11]);
    *reinterpret_cast<uint4*>(dst + 24) =
        make_uint4(pairs[12], pairs[13], pairs[14], pairs[15]);
}

template <typename T, int QMode, int kWarps>
__global__ void hc_pre_down_inject_small_transposed_kernel(
    const __half* __restrict__ norm_half,
    WeightDesc down_weight,
    WeightDesc inject_weight,
    int has_inject,
    float* __restrict__ low_flat,
    T* __restrict__ inject_out,
    uint64_t tokens) {
    constexpr int KTotal = 8192;
    constexpr int kLowrank = 256;
    constexpr int kHC = 4;
    constexpr int kDimTile = 16;
    constexpr int kSliceK = KTotal / kWarps;
    constexpr int kSteps = kSliceK / 32;
    __shared__ __align__(16) __half s_w[kWarps][kDimTile][40];
    __shared__ float s_part[kWarps][kDimTile][8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int pair = lane & 3;
    const int row_lane = lane >> 1;
    const int half_lane = lane & 1;
    const uint64_t row_base = static_cast<uint64_t>(blockIdx.x) * kDimTile;
    const uint64_t inject_rows =
        (has_inject != 0) ? static_cast<uint64_t>(kHC) : 0ull;
    const uint64_t n_total = static_cast<uint64_t>(kLowrank) + inject_rows;
    const uint64_t grow = row_base + static_cast<uint64_t>(row_lane);
    const bool row_valid = grow < n_total;
    const bool row_inj = grow >= static_cast<uint64_t>(kLowrank);
    const uint64_t wrow =
        row_inj ? (grow - static_cast<uint64_t>(kLowrank)) : grow;
    const uint64_t wrows =
        row_inj ? inject_rows : static_cast<uint64_t>(kLowrank);
    const WeightDesc& weight = row_inj ? inject_weight : down_weight;
    const bool lane_valid = row_valid && wrow < wrows;
    const int k_base = warp * kSliceK;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Preload first raw weight chunk into registers.
    uint4 raw_cur = make_uint4(0, 0, 0, 0);
    float scale_cur = 0.0f;
    auto load_raw = [&](int step, uint4& raw, float& scale) {
        raw = make_uint4(0, 0, 0, 0);
        scale = 0.0f;
        if (!lane_valid) return;
        if constexpr (QMode == 0) {
            const uint8_t* row_bytes =
                weight.qdata + wrow * (KTotal / 2);
            const uint64_t off =
                static_cast<uint64_t>(k_base) / 2ull +
                static_cast<uint64_t>(step) * 16ull +
                static_cast<uint64_t>(half_lane) * 8ull;
            uint2 v = *reinterpret_cast<const uint2*>(row_bytes + off);
            raw = make_uint4(v.x, v.y, 0, 0);
            scale = f16_bits_to_f32(
                weight.scales[wrow * (KTotal / 32) +
                              static_cast<uint64_t>(k_base / 32 + step)]);
        } else {
            const uint8_t* row_data = weight.qdata + wrow * KTotal;
            const uint64_t off =
                static_cast<uint64_t>(k_base) +
                static_cast<uint64_t>(step) * 32ull +
                static_cast<uint64_t>(half_lane) * 16ull;
            raw = *reinterpret_cast<const uint4*>(row_data + off);
        }
    };
    auto decode_store = [&](const uint4& raw, float scale) {
        __half* dst = &s_w[warp][row_lane][half_lane * 16];
        uint32_t pairs[8];
        if constexpr (QMode == 0) {
            const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const uint32_t word = words[wi];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (word >> (b * 8)) & 0xFFu;
                    pairs[wi * 4 + b] = hc_pack_f16x2(
                        int4_nibble_to_f32(byte & 0x0Fu) * scale,
                        int4_nibble_to_f32(byte >> 4) * scale);
                }
            }
        } else {
            alignas(16) int8_t tmp[16];
            memcpy(tmp, &raw, 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                pairs[j] = hc_pack_f16x2(static_cast<float>(tmp[2 * j]),
                                         static_cast<float>(tmp[2 * j + 1]));
            }
        }
        *reinterpret_cast<uint4*>(dst) =
            make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        *reinterpret_cast<uint4*>(dst + 8) =
            make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
    };
    load_raw(0, raw_cur, scale_cur);
    decode_store(raw_cur, scale_cur);
    __syncwarp();
    const bool b_valid = static_cast<uint64_t>(group) < tokens;
    for (int step = 0; step < kSteps; ++step) {
        uint4 raw_next = make_uint4(0, 0, 0, 0);
        float scale_next = 0.0f;
        if (step + 1 < kSteps) {
            load_raw(step + 1, raw_next, scale_next);
        }
#pragma unroll
        for (int ksub = 0; ksub < 32; ksub += 16) {
            const int ac0 = ksub + 2 * pair;
            const int ac1 = ac0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][group][ac0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][group + 8][ac0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][group][ac1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][group + 8][ac1]);
            uint32_t b0 = 0u;
            uint32_t b1 = 0u;
            if (b_valid) {
                const uint64_t kb =
                    static_cast<uint64_t>(k_base) +
                    static_cast<uint64_t>(step) * 32ull +
                    static_cast<uint64_t>(ksub + 2 * pair);
                const __half* bp =
                    norm_half + static_cast<uint64_t>(group) * KTotal + kb;
                b0 = *reinterpret_cast<const uint32_t*>(bp);
                b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
            }
            hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
        if (step + 1 < kSteps) {
            decode_store(raw_next, scale_next);
            __syncwarp();
        }
    }
    s_part[warp][group][2 * pair] = acc[0];
    s_part[warp][group][2 * pair + 1] = acc[1];
    s_part[warp][group + 8][2 * pair] = acc[2];
    s_part[warp][group + 8][2 * pair + 1] = acc[3];
    __syncthreads();
    if (tid < 128) {
        const int m = tid >> 3;
        const int tok = tid & 7;
        const uint64_t grow_out =
            row_base + static_cast<uint64_t>(m);
        if (static_cast<uint64_t>(tok) < tokens && grow_out < n_total) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += s_part[w][m][tok];
            }
            const bool inj =
                grow_out >= static_cast<uint64_t>(kLowrank);
            const uint64_t rw =
                inj ? (grow_out - static_cast<uint64_t>(kLowrank))
                    : grow_out;
            const WeightDesc& ow = inj ? inject_weight : down_weight;
            if (QMode == 1) {
                total *= f16_bits_to_f32(ow.scales[rw]);
            }
            const float scaled = static_cast<float>(
                static_cast<double>(total) / static_cast<double>(kHC));
            if (inj) {
                store_float(inject_out + static_cast<uint64_t>(tok) * kHC + rw,
                            2.0f * hc_fast_sigmoid(scaled));
            } else {
                low_flat[static_cast<uint64_t>(tok) * kLowrank + grow_out] =
                    hc_fast_silu(scaled);
            }
        }
    }
}

template <typename T, int QMode>
__global__ void hc_pre_up_mix_small_transposed_kernel(
    const float* __restrict__ low_flat,
    WeightDesc up_weight,
    const __half* __restrict__ norm_half,
    T* __restrict__ mixed_out,
    uint64_t tokens) {
    constexpr int kHidden = 2048;
    constexpr int kLowrank = 256;
    constexpr int kDimTile = 16;
    constexpr int kKStep = 32;
    __shared__ __align__(16) __half s_w[4][2][kDimTile][40];
    __shared__ __align__(16) __half s_low[8][264];
    __shared__ float s_up[4][kDimTile][8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int pair = lane & 3;
    const uint64_t d0 = static_cast<uint64_t>(blockIdx.x) * kDimTile;
    // Load low activations as FP16 (all 8 token columns, zero padded).
    for (int idx = tid; idx < 8 * 64; idx += 128) {
        const int tok = idx >> 6;
        const int c4 = idx & 63;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (static_cast<uint64_t>(tok) < tokens) {
            v = *reinterpret_cast<const float4*>(
                low_flat + static_cast<uint64_t>(tok) * kLowrank +
                static_cast<uint64_t>(c4) * 4ull);
        }
        *reinterpret_cast<uint2*>(&s_low[tok][c4 * 4]) =
            make_uint2(hc_pack_f16x2(v.x, v.y), hc_pack_f16x2(v.z, v.w));
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row = lane >> 1;
    const int half = lane & 1;
    const uint64_t wrow = static_cast<uint64_t>(warp) * kHidden + d0 +
                          static_cast<uint64_t>(row);
    for (int step = 0; step < 8; ++step) {
        const int buf = step & 1;
        __half* dst = &s_w[warp][buf][row][half * 16];
        if constexpr (QMode == 0) {
            const uint8_t* row_bytes =
                up_weight.qdata + wrow * (kLowrank / 2);
            alignas(8) uint8_t raw[8];
            *reinterpret_cast<uint2*>(raw) = *reinterpret_cast<const uint2*>(
                row_bytes + static_cast<uint64_t>(step) * 16ull +
                static_cast<uint64_t>(half) * 8ull);
            const float scale = f16_bits_to_f32(
                up_weight.scales[wrow * 8ull + static_cast<uint64_t>(step)]);
            uint32_t pairs[8];
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                uint32_t word;
                memcpy(&word, raw + wi * 4, 4);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (word >> (b * 8)) & 0xFFu;
                    pairs[wi * 4 + b] = hc_pack_f16x2(
                        int4_nibble_to_f32(byte & 0x0Fu) * scale,
                        int4_nibble_to_f32(byte >> 4) * scale);
                }
            }
            *reinterpret_cast<uint4*>(dst) =
                make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            *reinterpret_cast<uint4*>(dst + 8) =
                make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
        } else {
            const int8_t* row_data =
                reinterpret_cast<const int8_t*>(up_weight.qdata) +
                wrow * kLowrank + static_cast<uint64_t>(step) * 32ull +
                static_cast<uint64_t>(half) * 16ull;
            alignas(16) int8_t tmp[16];
            *reinterpret_cast<uint4*>(tmp) =
                *reinterpret_cast<const uint4*>(row_data);
            const float scale = f16_bits_to_f32(up_weight.scales[wrow]);
            uint32_t pairs[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                pairs[j] = hc_pack_f16x2(
                    static_cast<float>(tmp[2 * j]) * scale,
                    static_cast<float>(tmp[2 * j + 1]) * scale);
            }
            *reinterpret_cast<uint4*>(dst) =
                make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            *reinterpret_cast<uint4*>(dst + 8) =
                make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
        }
        __syncwarp();
#pragma unroll
        for (int ksub = 0; ksub < 32; ksub += 16) {
            const int ac0 = ksub + 2 * pair;
            const int ac1 = ac0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][buf][group][ac0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][buf][group + 8][ac0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][buf][group][ac1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
                &s_w[warp][buf][group + 8][ac1]);
            const int kb = step * 32 + ksub + 2 * pair;
            const uint32_t b0 =
                *reinterpret_cast<const uint32_t*>(&s_low[group][kb]);
            const uint32_t b1 =
                *reinterpret_cast<const uint32_t*>(&s_low[group][kb + 8]);
            hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }
    s_up[warp][group][2 * pair] = acc[0];
    s_up[warp][group][2 * pair + 1] = acc[1];
    s_up[warp][group + 8][2 * pair] = acc[2];
    s_up[warp][group + 8][2 * pair + 1] = acc[3];
    __syncthreads();
    int tok = tid >> 4;
    const int dim = tid & 15;
    if (static_cast<uint64_t>(tok) < tokens) {
        const uint64_t gd = d0 + static_cast<uint64_t>(dim);
        float mixed = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = hc_fast_sigmoid(s_up[s][dim][tok]);
            const float hn = __half2float(
                norm_half[static_cast<uint64_t>(tok) * 8192ull +
                          static_cast<uint64_t>(s) * kHidden + gd]);
            mixed = fmaf(gate, hn, mixed);
        }
        store_float(mixed_out + static_cast<uint64_t>(tok) * kHidden + gd,
                    mixed * 0.25f);
    }
    (void)tok;
}

__device__ __forceinline__ uint32_t dec_byte_h2_direct(uint32_t byte,
                                                           float scale) {
    return hc_pack_f16x2(int4_nibble_to_f32(byte & 0x0Fu) * scale,
                         int4_nibble_to_f32((byte >> 4) & 0x0Fu) * scale);
}

__device__ __forceinline__ void hc_unpack8_scales(uint4 raw, float out[8]) {
    out[0] = f16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    out[1] = f16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
    out[2] = f16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    out[3] = f16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
    out[4] = f16_bits_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
    out[5] = f16_bits_to_f32(static_cast<uint16_t>(raw.z >> 16));
    out[6] = f16_bits_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
    out[7] = f16_bits_to_f32(static_cast<uint16_t>(raw.w >> 16));
}

/* Small-token (2..8) direct-register decode path. Weights are decoded
 * straight into the MMA A fragments (each lane reads the two rows it owns),
 * split-K across blocks for occupancy, then a tiny reduction emits low/inject,
 * and the up+mix kernel decodes its weights the same way. */
template <typename T, int kSplit>
__global__ void hc_pre_down_inject_direct_kernel(
    const __half* __restrict__ norm_half,
    WeightDesc down_weight,
    WeightDesc inject_weight,
    int has_inject,
    float* __restrict__ part_low,
    float* __restrict__ part_inj,
    uint64_t tokens) {
    constexpr int KTotal = 8192, kLowrank = 256, kHC = 4, kDimTile = 16;
    constexpr int kWarps = 8;
    constexpr int kSliceK = KTotal / (kWarps * kSplit);
    constexpr int kSteps = kSliceK / 32;
    __shared__ float s_part[kWarps][kDimTile][8];
    const int tile = blockIdx.x / kSplit;
    const int split = blockIdx.x % kSplit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, pair = lane & 3;
    const uint64_t row_base = (uint64_t)tile * kDimTile;
    const uint64_t inject_rows = (has_inject != 0) ? (uint64_t)kHC : 0ull;
    const uint64_t n_total = (uint64_t)kLowrank + inject_rows;
    const uint64_t r0i = row_base + (uint64_t)group;
    const uint64_t r1i = row_base + (uint64_t)group + 8;
    const bool v0 = r0i < n_total, v1 = r1i < n_total;
    const bool inj0 = r0i >= (uint64_t)kLowrank;
    const bool inj1 = r1i >= (uint64_t)kLowrank;
    const uint64_t wr0 = inj0 ? (r0i - (uint64_t)kLowrank) : r0i;
    const uint64_t wr1 = inj1 ? (r1i - (uint64_t)kLowrank) : r1i;
    const uint64_t wlim0 = inj0 ? inject_rows : (uint64_t)kLowrank;
    const uint64_t wlim1 = inj1 ? inject_rows : (uint64_t)kLowrank;
    const bool ok0 = v0 && wr0 < wlim0, ok1 = v1 && wr1 < wlim1;
    const WeightDesc& wd0 = inj0 ? inject_weight : down_weight;
    const WeightDesc& wd1 = inj1 ? inject_weight : down_weight;
    const uint8_t* q0 = ok0 ? (wd0.qdata + wr0 * (KTotal / 2)) : nullptr;
    const uint8_t* q1 = ok1 ? (wd1.qdata + wr1 * (KTotal / 2)) : nullptr;
    const uint16_t* s0 = ok0 ? (wd0.scales + wr0 * (KTotal / 32)) : nullptr;
    const uint16_t* s1 = ok1 ? (wd1.scales + wr1 * (KTotal / 32)) : nullptr;
    const int k_base = (split * kWarps + warp) * kSliceK;
    const uint32_t bshift = (uint32_t)pair * 8u;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const bool b_valid = (uint64_t)group < tokens;
    if (row_base + 15ull < (uint64_t)kLowrank) {
        const uint8_t* qf0 =
            down_weight.qdata + (row_base + (uint64_t)group) * (KTotal / 2);
        const uint8_t* qf1 = down_weight.qdata +
                             (row_base + (uint64_t)group + 8ull) * (KTotal / 2);
        const uint16_t* sf0 =
            down_weight.scales + (row_base + (uint64_t)group) * (KTotal / 32);
        const uint16_t* sf1 = down_weight.scales +
                              (row_base + (uint64_t)group + 8ull) * (KTotal / 32);
        float sc0[8], sc1[8];
        hc_unpack8_scales(*reinterpret_cast<const uint4*>(sf0 + (k_base >> 5)),
                          sc0);
        hc_unpack8_scales(*reinterpret_cast<const uint4*>(sf1 + (k_base >> 5)),
                          sc1);
        const uint64_t boff0 = (uint64_t)(k_base >> 1);
        uint4 c0 = *reinterpret_cast<const uint4*>(qf0 + boff0);
        uint4 c1 = *reinterpret_cast<const uint4*>(qf1 + boff0);
        for (int step = 0; step < kSteps; ++step) {
            uint4 n0 = make_uint4(0, 0, 0, 0), n1 = make_uint4(0, 0, 0, 0);
            if (step + 1 < kSteps) {
                const uint64_t boffn = boff0 + (uint64_t)(step + 1) * 16ull;
                n0 = *reinterpret_cast<const uint4*>(qf0 + boffn);
                n1 = *reinterpret_cast<const uint4*>(qf1 + boffn);
            }
            const float ssc0 = sc0[step], ssc1 = sc1[step];
            const uint32_t x0 = (c0.x >> bshift) & 0xFFu;
            const uint32_t y0 = (c0.y >> bshift) & 0xFFu;
            const uint32_t z0 = (c0.z >> bshift) & 0xFFu;
            const uint32_t w0 = (c0.w >> bshift) & 0xFFu;
            const uint32_t x1 = (c1.x >> bshift) & 0xFFu;
            const uint32_t y1 = (c1.y >> bshift) & 0xFFu;
            const uint32_t z1 = (c1.z >> bshift) & 0xFFu;
            const uint32_t w1 = (c1.w >> bshift) & 0xFFu;
            uint32_t a0 = dec_byte_h2_direct(x0, ssc0);
            uint32_t a1 = dec_byte_h2_direct(x1, ssc1);
            uint32_t a2 = dec_byte_h2_direct(y0, ssc0);
            uint32_t a3 = dec_byte_h2_direct(y1, ssc1);
            uint32_t b0 = 0u, b1 = 0u;
            if (b_valid) {
                const uint64_t kb = (uint64_t)k_base +
                                    (uint64_t)step * 32ull +
                                    (uint64_t)(2 * pair);
                const __half* bp = norm_half + (uint64_t)group * KTotal + kb;
                b0 = *reinterpret_cast<const uint32_t*>(bp);
                b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
            }
            hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            a0 = dec_byte_h2_direct(z0, ssc0);
            a1 = dec_byte_h2_direct(z1, ssc1);
            a2 = dec_byte_h2_direct(w0, ssc0);
            a3 = dec_byte_h2_direct(w1, ssc1);
            if (b_valid) {
                const uint64_t kb = (uint64_t)k_base +
                                    (uint64_t)step * 32ull + 16ull +
                                    (uint64_t)(2 * pair);
                const __half* bp = norm_half + (uint64_t)group * KTotal + kb;
                b0 = *reinterpret_cast<const uint32_t*>(bp);
                b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
            } else {
                b0 = 0u;
                b1 = 0u;
            }
            hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            c0 = n0;
            c1 = n1;
        }
    } else {
        for (int step = 0; step < kSteps; ++step) {
            const int kg = (k_base >> 5) + step;
            const uint64_t boff =
                (uint64_t)(k_base >> 1) + (uint64_t)step * 16ull;
            uint4 c0 = make_uint4(0, 0, 0, 0), c1 = make_uint4(0, 0, 0, 0);
            if (ok0) c0 = *reinterpret_cast<const uint4*>(q0 + boff);
            if (ok1) c1 = *reinterpret_cast<const uint4*>(q1 + boff);
            const float sc0 = ok0 ? f16_bits_to_f32(s0[kg]) : 0.f;
            const float sc1 = ok1 ? f16_bits_to_f32(s1[kg]) : 0.f;
            const uint32_t x0 = (c0.x >> bshift) & 0xFFu;
            const uint32_t y0 = (c0.y >> bshift) & 0xFFu;
            const uint32_t z0 = (c0.z >> bshift) & 0xFFu;
            const uint32_t w0 = (c0.w >> bshift) & 0xFFu;
            const uint32_t x1 = (c1.x >> bshift) & 0xFFu;
            const uint32_t y1 = (c1.y >> bshift) & 0xFFu;
            const uint32_t z1 = (c1.z >> bshift) & 0xFFu;
            const uint32_t w1 = (c1.w >> bshift) & 0xFFu;
            uint32_t a0 = dec_byte_h2_direct(x0, sc0);
            uint32_t a1 = dec_byte_h2_direct(x1, sc1);
            uint32_t a2 = dec_byte_h2_direct(y0, sc0);
            uint32_t a3 = dec_byte_h2_direct(y1, sc1);
            uint32_t b0 = 0u, b1 = 0u;
            if (b_valid) {
                const uint64_t kb = (uint64_t)k_base +
                                    (uint64_t)step * 32ull +
                                    (uint64_t)(2 * pair);
                const __half* bp = norm_half + (uint64_t)group * KTotal + kb;
                b0 = *reinterpret_cast<const uint32_t*>(bp);
                b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
            }
            hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            a0 = dec_byte_h2_direct(z0, sc0);
            a1 = dec_byte_h2_direct(z1, sc1);
            a2 = dec_byte_h2_direct(w0, sc0);
            a3 = dec_byte_h2_direct(w1, sc1);
            if (b_valid) {
                const uint64_t kb = (uint64_t)k_base +
                                    (uint64_t)step * 32ull + 16ull +
                                    (uint64_t)(2 * pair);
                const __half* bp = norm_half + (uint64_t)group * KTotal + kb;
                b0 = *reinterpret_cast<const uint32_t*>(bp);
                b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
            } else {
                b0 = 0u;
                b1 = 0u;
            }
            hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }
    s_part[warp][group][2 * pair] = acc[0];
    s_part[warp][group][2 * pair + 1] = acc[1];
    s_part[warp][group + 8][2 * pair] = acc[2];
    s_part[warp][group + 8][2 * pair + 1] = acc[3];
    __syncthreads();
    if (tid < 128) {
        const int m = tid >> 3, tok = tid & 7;
        const uint64_t grow_out = row_base + (uint64_t)m;
        if ((uint64_t)tok < tokens && grow_out < n_total) {
            float total = 0.f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total += s_part[w][m][tok];
            if (grow_out < (uint64_t)kLowrank) {
                part_low[((uint64_t)split * tokens + (uint64_t)tok) * 256ull +
                         grow_out] = total;
            } else {
                part_inj[((uint64_t)split * tokens + (uint64_t)tok) * 4ull +
                         (grow_out - (uint64_t)kLowrank)] = total;
            }
        }
    }
}

template <typename T, int kSplit>
__global__ void hc_pre_reduce_low_inject_kernel(
    const float* __restrict__ part_low,
    const float* __restrict__ part_inj,
    float* __restrict__ low_flat,
    T* __restrict__ inject_out,
    int has_inject,
    uint64_t tokens) {
    const int tid = threadIdx.x;
    for (uint64_t tok = blockIdx.x; tok < tokens; tok += gridDim.x) {
        if (tid < 256) {
            float total = 0.f;
#pragma unroll
            for (int s = 0; s < kSplit; ++s) {
                total += part_low[((uint64_t)s * tokens + tok) * 256ull +
                                  (uint64_t)tid];
            }
            low_flat[tok * 256ull + (uint64_t)tid] =
                hc_fast_silu((float)((double)total / 4.0));
        }
        if (has_inject != 0 && inject_out != nullptr && tid < 4) {
            float total = 0.f;
#pragma unroll
            for (int s = 0; s < kSplit; ++s) {
                total += part_inj[((uint64_t)s * tokens + tok) * 4ull +
                                  (uint64_t)tid];
            }
            store_float(inject_out + tok * 4ull + (uint64_t)tid,
                        2.0f * hc_fast_sigmoid((float)((double)total / 4.0)));
        }
    }
}

template <typename T>
__global__ void hc_pre_up_mix_direct_kernel(
    const float* __restrict__ low_flat,
    WeightDesc up_weight,
    const __half* __restrict__ norm_half,
    T* __restrict__ mixed_out,
    uint64_t tokens) {
    constexpr int kHidden = 2048, kLowrank = 256, kDimTile = 16, kSteps = 8;
    __shared__ __align__(16) __half s_low[8][264];
    __shared__ float s_up[4][16][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, pair = lane & 3;
    const uint64_t d0 = (uint64_t)blockIdx.x * kDimTile;
    const bool b_valid = (uint64_t)group < tokens;
    for (int idx = tid; idx < static_cast<int>(tokens * 64ull); idx += 128) {
        const int tok = idx >> 6, c4 = idx & 63;
        const float4 v = *reinterpret_cast<const float4*>(
            low_flat + (uint64_t)tok * kLowrank + (uint64_t)c4 * 4ull);
        *reinterpret_cast<uint2*>(&s_low[tok][c4 * 4]) =
            make_uint2(hc_pack_f16x2(v.x, v.y), hc_pack_f16x2(v.z, v.w));
    }
    __syncthreads();
    const uint64_t wrow0 = (uint64_t)warp * kHidden + d0 + (uint64_t)group;
    const uint64_t wrow1 = wrow0 + 8;
    const uint8_t* q0 = up_weight.qdata + wrow0 * (kLowrank / 2);
    const uint8_t* q1 = up_weight.qdata + wrow1 * (kLowrank / 2);
    const uint16_t* s0 = up_weight.scales + wrow0 * 8ull;
    const uint16_t* s1 = up_weight.scales + wrow1 * 8ull;
    const uint32_t bshift = (uint32_t)pair * 8u;
    float sc0[8], sc1[8];
    hc_unpack8_scales(*reinterpret_cast<const uint4*>(s0), sc0);
    hc_unpack8_scales(*reinterpret_cast<const uint4*>(s1), sc1);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint4 c0 = *reinterpret_cast<const uint4*>(q0);
    uint4 c1 = *reinterpret_cast<const uint4*>(q1);
    for (int step = 0; step < kSteps; ++step) {
        uint4 n0 = make_uint4(0, 0, 0, 0), n1 = make_uint4(0, 0, 0, 0);
        if (step + 1 < kSteps) {
            const uint64_t boffn = (uint64_t)(step + 1) * 16ull;
            n0 = *reinterpret_cast<const uint4*>(q0 + boffn);
            n1 = *reinterpret_cast<const uint4*>(q1 + boffn);
        }
        const float ssc0 = sc0[step], ssc1 = sc1[step];
        const uint32_t x0 = (c0.x >> bshift) & 0xFFu;
        const uint32_t y0 = (c0.y >> bshift) & 0xFFu;
        const uint32_t z0 = (c0.z >> bshift) & 0xFFu;
        const uint32_t w0 = (c0.w >> bshift) & 0xFFu;
        const uint32_t x1 = (c1.x >> bshift) & 0xFFu;
        const uint32_t y1 = (c1.y >> bshift) & 0xFFu;
        const uint32_t z1 = (c1.z >> bshift) & 0xFFu;
        const uint32_t w1 = (c1.w >> bshift) & 0xFFu;
        uint32_t a0 = dec_byte_h2_direct(x0, ssc0);
        uint32_t a1 = dec_byte_h2_direct(x1, ssc1);
        uint32_t a2 = dec_byte_h2_direct(y0, ssc0);
        uint32_t a3 = dec_byte_h2_direct(y1, ssc1);
        const int kb = step * 32 + 2 * pair;
        uint32_t b0 = 0u, b1 = 0u;
        if (b_valid) {
            b0 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb]);
            b1 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb + 8]);
        }
        hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        a0 = dec_byte_h2_direct(z0, ssc0);
        a1 = dec_byte_h2_direct(z1, ssc1);
        a2 = dec_byte_h2_direct(w0, ssc0);
        a3 = dec_byte_h2_direct(w1, ssc1);
        b0 = 0u;
        b1 = 0u;
        if (b_valid) {
            b0 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb + 16]);
            b1 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb + 24]);
        }
        hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        c0 = n0;
        c1 = n1;
    }
    s_up[warp][group][2 * pair] = acc[0];
    s_up[warp][group][2 * pair + 1] = acc[1];
    s_up[warp][group + 8][2 * pair] = acc[2];
    s_up[warp][group + 8][2 * pair + 1] = acc[3];
    __syncthreads();
    const int tok = tid >> 4, dim = tid & 15;
    if ((uint64_t)tok < tokens) {
        const uint64_t gd = d0 + (uint64_t)dim;
        float mixed = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = hc_fast_sigmoid(s_up[s][dim][tok]);
            const float hn = __half2float(
                norm_half[(uint64_t)tok * 8192ull +
                          (uint64_t)s * kHidden + gd]);
            mixed = fmaf(gate, hn, mixed);
        }
        store_float(mixed_out + (uint64_t)tok * kHidden + gd,
                    mixed * 0.25f);
    }
}

template <typename T>
__global__ void hc_pre_up_mix_fused_kernel(
    const float* __restrict__ part_low,
    const float* __restrict__ part_inj,
    WeightDesc up_weight,
    const __half* __restrict__ norm_half,
    T* __restrict__ mixed_out,
    T* __restrict__ inject_out,
    int has_inject,
    uint64_t tokens) {
    constexpr int kHidden = 2048, kLowrank = 256, kDimTile = 16, kSteps = 8;
    constexpr int kSplit = 4;
    __shared__ __align__(16) __half s_low[8][264];
    __shared__ float s_up[4][16][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, pair = lane & 3;
    const uint64_t d0 = (uint64_t)blockIdx.x * kDimTile;
    if (blockIdx.x == 0 && has_inject != 0 && inject_out != nullptr &&
        tid < static_cast<int>(tokens * 4ull)) {
        const int tok = tid >> 2, stream = tid & 3;
        float total = 0.f;
#pragma unroll
        for (int s = 0; s < kSplit; ++s) {
            total += part_inj[((uint64_t)s * tokens + (uint64_t)tok) * 4ull +
                              (uint64_t)stream];
        }
        store_float(inject_out + (uint64_t)tok * 4ull + (uint64_t)stream,
                    2.0f * hc_fast_sigmoid((float)((double)total / 4.0)));
    }
    for (int idx = tid; idx < static_cast<int>(tokens * 64ull); idx += 128) {
        const int tok = idx >> 6, c4 = idx & 63;
        float vals[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint64_t c = (uint64_t)c4 * 4ull + (uint64_t)j;
            float total = 0.f;
#pragma unroll
            for (int s = 0; s < kSplit; ++s) {
                total +=
                    part_low[((uint64_t)s * tokens + (uint64_t)tok) * 256ull +
                             c];
            }
            vals[j] = hc_fast_silu((float)((double)total / 4.0));
        }
        *reinterpret_cast<uint2*>(&s_low[tok][c4 * 4]) =
            make_uint2(hc_pack_f16x2(vals[0], vals[1]),
                       hc_pack_f16x2(vals[2], vals[3]));
    }
    __syncthreads();
    const bool b_valid = (uint64_t)group < tokens;
    const uint64_t wrow0 = (uint64_t)warp * kHidden + d0 + (uint64_t)group;
    const uint64_t wrow1 = wrow0 + 8;
    const uint8_t* q0 = up_weight.qdata + wrow0 * (kLowrank / 2);
    const uint8_t* q1 = up_weight.qdata + wrow1 * (kLowrank / 2);
    const uint16_t* s0 = up_weight.scales + wrow0 * 8ull;
    const uint16_t* s1 = up_weight.scales + wrow1 * 8ull;
    const uint32_t bshift = (uint32_t)pair * 8u;
    float sc0[8], sc1[8];
    hc_unpack8_scales(*reinterpret_cast<const uint4*>(s0), sc0);
    hc_unpack8_scales(*reinterpret_cast<const uint4*>(s1), sc1);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint4 c0 = *reinterpret_cast<const uint4*>(q0);
    uint4 c1 = *reinterpret_cast<const uint4*>(q1);
    for (int step = 0; step < kSteps; ++step) {
        uint4 n0 = make_uint4(0, 0, 0, 0), n1 = make_uint4(0, 0, 0, 0);
        if (step + 1 < kSteps) {
            const uint64_t boffn = (uint64_t)(step + 1) * 16ull;
            n0 = *reinterpret_cast<const uint4*>(q0 + boffn);
            n1 = *reinterpret_cast<const uint4*>(q1 + boffn);
        }
        const float ssc0 = sc0[step], ssc1 = sc1[step];
        const uint32_t x0 = (c0.x >> bshift) & 0xFFu;
        const uint32_t y0 = (c0.y >> bshift) & 0xFFu;
        const uint32_t z0 = (c0.z >> bshift) & 0xFFu;
        const uint32_t w0 = (c0.w >> bshift) & 0xFFu;
        const uint32_t x1 = (c1.x >> bshift) & 0xFFu;
        const uint32_t y1 = (c1.y >> bshift) & 0xFFu;
        const uint32_t z1 = (c1.z >> bshift) & 0xFFu;
        const uint32_t w1 = (c1.w >> bshift) & 0xFFu;
        uint32_t a0 = dec_byte_h2_direct(x0, ssc0);
        uint32_t a1 = dec_byte_h2_direct(x1, ssc1);
        uint32_t a2 = dec_byte_h2_direct(y0, ssc0);
        uint32_t a3 = dec_byte_h2_direct(y1, ssc1);
        const int kb = step * 32 + 2 * pair;
        uint32_t b0 = 0u, b1 = 0u;
        if (b_valid) {
            b0 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb]);
            b1 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb + 8]);
        }
        hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        a0 = dec_byte_h2_direct(z0, ssc0);
        a1 = dec_byte_h2_direct(z1, ssc1);
        a2 = dec_byte_h2_direct(w0, ssc0);
        a3 = dec_byte_h2_direct(w1, ssc1);
        b0 = 0u;
        b1 = 0u;
        if (b_valid) {
            b0 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb + 16]);
            b1 = *reinterpret_cast<const uint32_t*>(&s_low[group][kb + 24]);
        }
        hc_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        c0 = n0;
        c1 = n1;
    }
    s_up[warp][group][2 * pair] = acc[0];
    s_up[warp][group][2 * pair + 1] = acc[1];
    s_up[warp][group + 8][2 * pair] = acc[2];
    s_up[warp][group + 8][2 * pair + 1] = acc[3];
    __syncthreads();
    const int tok = tid >> 4, dim = tid & 15;
    if ((uint64_t)tok < tokens) {
        const uint64_t gd = d0 + (uint64_t)dim;
        float mixed = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = hc_fast_sigmoid(s_up[s][dim][tok]);
            const float hn = __half2float(
                norm_half[(uint64_t)tok * 8192ull + (uint64_t)s * kHidden + gd]);
            mixed = fmaf(gate, hn, mixed);
        }
        store_float(mixed_out + (uint64_t)tok * kHidden + gd, mixed * 0.25f);
    }
}

template <typename T, int QMode>
KestrelStatus launch_hc_pre_small_fast_typed(
    const T* input,
    const T* norm_weight,
    WeightDesc down_weight,
    WeightDesc up_weight,
    WeightDesc inject_weight,
    int has_inject,
    T* mixed_out,
    T* inject_out,
    uint64_t tokens,
    float eps,
    float* workspace,
    size_t workspace_floats,
    cudaStream_t stream) {
    if (workspace == nullptr ||
        static_cast<uint64_t>(workspace_floats) < tokens * 4352ull) {
        return KESTREL_ERR_INTERNAL;
    }
    __half* norm_half = reinterpret_cast<__half*>(workspace);
    float* low_flat = workspace + tokens * 4096ull;
    if constexpr (QMode == 0) {
        constexpr uint64_t kSplit = 4;
        const uint64_t needed = tokens * (4352ull + kSplit * 260ull);
        if (static_cast<uint64_t>(workspace_floats) >= needed) {
            float* part_low = low_flat + tokens * 256ull;
            float* part_inj = part_low + kSplit * tokens * 256ull;
            hc_pre_norm_stream_small_kernel<T>
                <<<dim3(static_cast<unsigned>(tokens), 4),
                   static_cast<unsigned>(tokens > 0 ? 64 : 1), 0, stream>>>(
                    input, norm_weight, norm_half, tokens, eps);
            KestrelStatus status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            const uint64_t n_total =
                256ull + (has_inject != 0 ? 4ull : 0ull);
            const uint64_t blocks = (n_total + 15ull) / 16ull;
            hc_pre_down_inject_direct_kernel<T, static_cast<int>(kSplit)>
                <<<static_cast<unsigned>(blocks * kSplit), 256, 0,
                   stream>>>(norm_half, down_weight, inject_weight, has_inject,
                             part_low, part_inj, tokens);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            if (tokens <= 4) {
                hc_pre_up_mix_fused_kernel<T>
                    <<<128, 128, 0, stream>>>(
                        part_low, part_inj, up_weight, norm_half, mixed_out,
                        inject_out, has_inject, tokens);
                return check_kernel_launch();
            }
            hc_pre_reduce_low_inject_kernel<T, static_cast<int>(kSplit)>
                <<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
                    part_low, part_inj, low_flat, inject_out, has_inject,
                    tokens);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            hc_pre_up_mix_direct_kernel<T>
                <<<128, 128, 0, stream>>>(low_flat, up_weight, norm_half,
                                          mixed_out, tokens);
            return check_kernel_launch();
        }
    }
    hc_pre_norm_half_small_kernel<T>
        <<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            input, norm_weight, norm_half, tokens, eps);
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t n_total = 256ull + (has_inject != 0 ? 4ull : 0ull);
    const uint64_t blocks = (n_total + 15ull) / 16ull;
    hc_pre_down_inject_small_transposed_kernel<T, QMode, 8>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            norm_half, down_weight, inject_weight, has_inject, low_flat,
            inject_out, tokens);
    status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    hc_pre_up_mix_small_transposed_kernel<T, QMode>
        <<<128, 128, 0, stream>>>(low_flat, up_weight, norm_half, mixed_out,
                                  tokens);
    return check_kernel_launch();
}

inline uint64_t hc_pre_fast_workspace_floats(uint64_t tokens) {
    const uint64_t base = tokens * 260ull;
    const uint64_t woff = (base + 63ull) & ~63ull;
    // 256x8192 + 8192x256 + 4x8192 half weight-decode buffers = 2113536 floats.
    return woff + 2113536ull;
}

template <typename T, int QMode>
KestrelStatus launch_hc_pre_fast_typed(
    const T* input,
    const T* norm_weight,
    WeightDesc down_weight,
    WeightDesc up_weight,
    WeightDesc inject_weight,
    int has_inject,
    T* mixed_out,
    T* inject_out,
    uint64_t tokens,
    float eps,
    float* workspace,
    size_t workspace_floats,
    int stats_cached,
    cudaStream_t stream) {
    const uint64_t inv_floats = tokens * 4ull;
    const uint64_t low_floats = tokens * 256ull;
    const uint64_t woff = (inv_floats + low_floats + 63ull) & ~63ull;
    if (static_cast<uint64_t>(workspace_floats) < woff + 2113536ull) {
        return KESTREL_ERR_INTERNAL;
    }
    float* inv_scale = workspace;
    __half* low_h = reinterpret_cast<__half*>(workspace + inv_floats);
    __half* down_h = reinterpret_cast<__half*>(workspace + woff);
    __half* up_h = down_h + 256ull * 8192ull;
    __half* inject_h = up_h + 8192ull * 256ull;
    const uint64_t decode_blocks = has_inject != 0 ? 516ull : 512ull;
    KestrelStatus status = KESTREL_OK;
    if (stats_cached != 0) {
        hc_pre_decode_weights_kernel<QMode>
            <<<static_cast<unsigned>(decode_blocks), 256, 0, stream>>>(
                down_weight, inject_weight, up_weight, has_inject, down_h,
                inject_h, up_h);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t count = tokens * 4ull;
        const double* totals = reinterpret_cast<const double*>(
            workspace + inv_floats + tokens * 128ull);
        const uint64_t vblocks = (count + 255ull) / 256ull;
        hc_pre_totals_to_inv_kernel<<<static_cast<unsigned>(vblocks), 256, 0,
                                      stream>>>(totals, inv_scale, count, eps);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    } else {
        hc_pre_prepare_kernel<T, QMode>
            <<<static_cast<unsigned>(decode_blocks + tokens), 256, 0, stream>>>(
                input, norm_weight, down_weight, inject_weight, up_weight,
                has_inject, inv_scale, down_h, inject_h, up_h, tokens, eps);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    const uint64_t down_m_tiles = (tokens + 127ull) / 128ull;
    const dim3 down_grid(2u, static_cast<unsigned>(down_m_tiles));
    hc_pre_down_inject_fast3_kernel<T>
        <<<down_grid, 256, HC_PREF_SMEM, stream>>>(
            input, norm_weight, inv_scale, down_h, inject_h, has_inject,
            low_h, inject_out, tokens);
    status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t m_tiles = (tokens + 127ull) / 128ull;
    const dim3 up_grid(64u, static_cast<unsigned>(m_tiles));
    hc_pre_up_mix_fast3_kernel<T>
        <<<up_grid, 256, HC_PREF_SMEM, stream>>>(
            low_h, up_h, input, norm_weight, inv_scale, mixed_out, tokens);
    return check_kernel_launch();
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
                           int stats_cached,
                           cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    const uint64_t channel = hc * hidden;
    const uint64_t hn_floats = tokens * channel;
    const uint64_t low_floats = tokens * lowrank;
    if (workspace == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    const bool hc_mma_ok =
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
        tokens >= 2 && tokens <= 0x7FFFFFFFull && hc == 4 && hidden == 2048 &&
        lowrank == 256 &&
        workspace_floats >= tokens * (4ull + 256ull) &&
        hc_device_supports_mma();
    const bool hc_kinds_ok =
        (down_weight.kind == KESTREL_QUANT_PER_CHANNEL ||
         down_weight.kind == KESTREL_QUANT_BLOCK_SCALED) &&
        up_weight.kind == down_weight.kind &&
        (has_inject == 0 || inject_weight.kind == down_weight.kind) &&
        (down_weight.qdata != nullptr) && (up_weight.qdata != nullptr) &&
        (has_inject == 0 || inject_weight.qdata != nullptr) &&
        (has_inject == 0 || inject_out != nullptr);
    const bool hc_decode_ok =
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
        tokens == 1 && hc == 4 && hidden == 2048 && lowrank == 256 &&
        workspace_floats >= 4ull + 256ull && hc_kinds_ok;
    if (hc_decode_ok) {
        const bool w4 = down_weight.kind == KESTREL_QUANT_BLOCK_SCALED;
        if (dtype == KESTREL_DTYPE_F16) {
            if (w4) {
                return launch_hc_pre_decode_typed<__half, 0>(
                    static_cast<const __half*>(input),
                    static_cast<const __half*>(norm_weight), down_weight,
                    up_weight, inject_weight, has_inject,
                    static_cast<__half*>(mixed_out),
                    static_cast<__half*>(inject_out), eps, workspace, stream);
            }
            return launch_hc_pre_decode_typed<__half, 1>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(norm_weight), down_weight,
                up_weight, inject_weight, has_inject,
                static_cast<__half*>(mixed_out),
                static_cast<__half*>(inject_out), eps, workspace, stream);
        }
        if (w4) {
            return launch_hc_pre_decode_typed<__nv_bfloat16, 0>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
                up_weight, inject_weight, has_inject,
                static_cast<__nv_bfloat16*>(mixed_out),
                static_cast<__nv_bfloat16*>(inject_out), eps, workspace,
                stream);
        }
        return launch_hc_pre_decode_typed<__nv_bfloat16, 1>(
            static_cast<const __nv_bfloat16*>(input),
            static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
            up_weight, inject_weight, has_inject,
            static_cast<__nv_bfloat16*>(mixed_out),
            static_cast<__nv_bfloat16*>(inject_out), eps, workspace, stream);
    }
    const bool hc_small_fast_ok =
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
        tokens >= 2 && tokens <= 8 && hc == 4 && hidden == 2048 &&
        lowrank == 256 && hc_kinds_ok && hc_device_supports_mma() &&
        static_cast<uint64_t>(workspace_floats) >= tokens * 4352ull;
    if (hc_small_fast_ok) {
        const bool w4 = down_weight.kind == KESTREL_QUANT_BLOCK_SCALED;
        if (dtype == KESTREL_DTYPE_F16) {
            if (w4) {
                return launch_hc_pre_small_fast_typed<__half, 0>(
                    static_cast<const __half*>(input),
                    static_cast<const __half*>(norm_weight), down_weight,
                    up_weight, inject_weight, has_inject,
                    static_cast<__half*>(mixed_out),
                    static_cast<__half*>(inject_out), tokens, eps, workspace,
                    workspace_floats, stream);
            }
            return launch_hc_pre_small_fast_typed<__half, 1>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(norm_weight), down_weight, up_weight,
                inject_weight, has_inject, static_cast<__half*>(mixed_out),
                static_cast<__half*>(inject_out), tokens, eps, workspace,
                workspace_floats, stream);
        }
        if (w4) {
            return launch_hc_pre_small_fast_typed<__nv_bfloat16, 0>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
                up_weight, inject_weight, has_inject,
                static_cast<__nv_bfloat16*>(mixed_out),
                static_cast<__nv_bfloat16*>(inject_out), tokens, eps,
                workspace, workspace_floats, stream);
        }
        return launch_hc_pre_small_fast_typed<__nv_bfloat16, 1>(
            static_cast<const __nv_bfloat16*>(input),
            static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
            up_weight, inject_weight, has_inject,
            static_cast<__nv_bfloat16*>(mixed_out),
            static_cast<__nv_bfloat16*>(inject_out), tokens, eps, workspace,
            workspace_floats, stream);
    }
    if (hc_mma_ok && hc_kinds_ok && tokens >= 512 &&
        static_cast<uint64_t>(workspace_floats) >=
            hc_pre_fast_workspace_floats(tokens)) {
        const bool w4 = down_weight.kind == KESTREL_QUANT_BLOCK_SCALED;
        if (dtype == KESTREL_DTYPE_F16) {
            if (w4) {
                return launch_hc_pre_fast_typed<__half, 0>(
                    static_cast<const __half*>(input),
                    static_cast<const __half*>(norm_weight), down_weight,
                    up_weight, inject_weight, has_inject,
                    static_cast<__half*>(mixed_out),
                    static_cast<__half*>(inject_out), tokens, eps, workspace,
                    workspace_floats, stats_cached, stream);
            }
            return launch_hc_pre_fast_typed<__half, 1>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(norm_weight), down_weight,
                up_weight, inject_weight, has_inject,
                static_cast<__half*>(mixed_out),
                static_cast<__half*>(inject_out), tokens, eps, workspace,
                workspace_floats, stats_cached, stream);
        }
        if (w4) {
            return launch_hc_pre_fast_typed<__nv_bfloat16, 0>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
                up_weight, inject_weight, has_inject,
                static_cast<__nv_bfloat16*>(mixed_out),
                static_cast<__nv_bfloat16*>(inject_out), tokens, eps,
                workspace, workspace_floats, stats_cached, stream);
        }
        return launch_hc_pre_fast_typed<__nv_bfloat16, 1>(
            static_cast<const __nv_bfloat16*>(input),
            static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
            up_weight, inject_weight, has_inject,
            static_cast<__nv_bfloat16*>(mixed_out),
            static_cast<__nv_bfloat16*>(inject_out), tokens, eps, workspace,
            workspace_floats, stats_cached, stream);
    }
    if (hc_mma_ok && hc_kinds_ok) {
        const bool w4 = down_weight.kind == KESTREL_QUANT_BLOCK_SCALED;
        if (dtype == KESTREL_DTYPE_F16) {
            if (w4) {
                return launch_hc_pre_multi_typed<__half, 0>(
                    static_cast<const __half*>(input),
                    static_cast<const __half*>(norm_weight), down_weight,
                    up_weight, inject_weight, has_inject,
                    static_cast<__half*>(mixed_out),
                    static_cast<__half*>(inject_out), tokens, hc, hidden,
                    lowrank, eps, workspace, stream);
            }
            return launch_hc_pre_multi_typed<__half, 1>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(norm_weight), down_weight,
                up_weight, inject_weight, has_inject,
                static_cast<__half*>(mixed_out),
                static_cast<__half*>(inject_out), tokens, hc, hidden, lowrank,
                eps, workspace, stream);
        }
        if (w4) {
            return launch_hc_pre_multi_typed<__nv_bfloat16, 0>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
                up_weight, inject_weight, has_inject,
                static_cast<__nv_bfloat16*>(mixed_out),
                static_cast<__nv_bfloat16*>(inject_out), tokens, hc, hidden,
                lowrank, eps, workspace, stream);
        }
        return launch_hc_pre_multi_typed<__nv_bfloat16, 1>(
            static_cast<const __nv_bfloat16*>(input),
            static_cast<const __nv_bfloat16*>(norm_weight), down_weight,
            up_weight, inject_weight, has_inject,
            static_cast<__nv_bfloat16*>(mixed_out),
            static_cast<__nv_bfloat16*>(inject_out), tokens, hc, hidden,
            lowrank, eps, workspace, stream);
    }
    if (static_cast<uint64_t>(workspace_floats) <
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
                            cudaStream_t stream,
                            double* stats_out) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    const bool post_vec_aligned =
        (reinterpret_cast<uintptr_t>(residual) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(block_out) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
    if (hc == 4 && hidden == 2048 && tokens >= 8 && post_vec_aligned &&
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16)) {
        const unsigned blocks = static_cast<unsigned>(tokens);
        if (stats_out != nullptr) {
            if (dtype == KESTREL_DTYPE_F16) {
                hc_post_vec_stats_kernel<__half, 4>
                    <<<blocks, 256, 0, stream>>>(
                        static_cast<const __half*>(residual),
                        static_cast<const __half*>(block_out),
                        static_cast<const __half*>(inject_w),
                        static_cast<__half*>(out), stats_out, tokens);
            } else {
                hc_post_vec_stats_kernel<__nv_bfloat16, 4>
                    <<<blocks, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(residual),
                        static_cast<const __nv_bfloat16*>(block_out),
                        static_cast<const __nv_bfloat16*>(inject_w),
                        static_cast<__nv_bfloat16*>(out), stats_out, tokens);
            }
            return check_kernel_launch();
        }
        if (dtype == KESTREL_DTYPE_F16) {
            hc_post_vec_kernel<__half, 4><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(residual),
                static_cast<const __half*>(block_out),
                static_cast<const __half*>(inject_w),
                static_cast<__half*>(out), tokens);
        } else {
            hc_post_vec_kernel<__nv_bfloat16, 4><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(residual),
                static_cast<const __nv_bfloat16*>(block_out),
                static_cast<const __nv_bfloat16*>(inject_w),
                static_cast<__nv_bfloat16*>(out), tokens);
        }
        return check_kernel_launch();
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
