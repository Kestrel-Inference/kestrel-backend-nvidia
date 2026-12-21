// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "glimmer_kernels.h"
#include "kestrel_glimmer_ext_v1.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace kestrel_nvidia {

// Canonical W4 rows start with four little-endian half scales. Each
// lane reads one signed nibble from each of the four 32-channel groups.
__device__ __forceinline__ float glimmer_w4_value(
    const uint8_t* row, unsigned group, unsigned lane) {
    const unsigned bits = row[2 * group] | (unsigned(row[2 * group + 1]) << 8);
    const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    const unsigned packed = row[8 + group * 16 + lane / 2];
    const unsigned nibble = (packed >> (4 * (lane & 1))) & 15;
    return static_cast<float>(static_cast<int>(nibble ^ 8) - 8) * scale;
}

// Split short verification batches across warps. Prefill already has enough
// independent queries to keep one online softmax per warp.
template<unsigned Parts>
__global__ void glimmer_attention_w4_128(GlimmerAttentionParams p) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x / 32;
    const uint64_t first = Parts == 1 ? static_cast<uint64_t>(blockIdx.x) * 4 + warp : blockIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * (Parts == 1 ? 4 : 1);
    const unsigned length = p.seq_lens[0];
    const unsigned queries = p.decode ? 1u : p.query_lens[0];
    for (uint64_t pair = first; pair < p.num_tokens * p.num_q_heads; pair += stride) {
        const unsigned token = static_cast<unsigned>(pair / p.num_q_heads);
        const unsigned end = length - queries + token + 1;
        const unsigned window = static_cast<unsigned>(p.sliding_window);
        const unsigned start = p.sliding_window > 0 && end > window ? end - window : 0;
        const uint64_t head = (pair % p.num_q_heads) / (p.num_q_heads / p.num_kv_heads);
        const uint64_t base = pair * 128 + lane;
        float q[4];
        float value[4] = {};
#pragma unroll
        for (unsigned g = 0; g < 4; ++g) {
            q[g] = __bfloat162float(static_cast<const __nv_bfloat16*>(p.q)[base + 32 * g]);
        }
        float peak = -CUDART_INF_F;
        float mass = 0.0f;
        for (unsigned pos = start + (Parts == 1 ? 0 : warp); pos < end; pos += Parts) {
            const auto id = static_cast<uint64_t>(p.block_table[pos >> 4]);
            const uint64_t row = ((id * 16 + (pos & 15)) * p.num_kv_heads + head) * 72;
            float dot = 0.0f;
#pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                dot = fmaf(q[g], glimmer_w4_value(p.k_cache + row, g, lane), dot);
            }
#pragma unroll
            for (int offset = 16; offset != 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            const float score = dot * p.softmax_scale;
            const float next = fmaxf(peak, score);
            const float alpha = peak == next ? 1.0f : __expf(peak - next);
            const float beta = score == next ? 1.0f : __expf(score - next);
            mass = fmaf(mass, alpha, beta);
            peak = next;
#pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                const float v = glimmer_w4_value(p.v_cache + row, g, lane);
                value[g] = fmaf(beta, v, value[g] * alpha);
            }
        }
        if constexpr (Parts > 1) {
            __shared__ float peaks[Parts], sums[Parts], partial[Parts][128];
            if (lane == 0) {
                peaks[warp] = peak;
                sums[warp] = mass;
            }
#pragma unroll
            for (unsigned g = 0; g < 4; ++g) partial[warp][g * 32 + lane] = value[g];
            __syncthreads();
            if (warp == 0) {
                // Empty partitions have zero mass. At least one partition is nonempty.
#pragma unroll
                for (unsigned i = 1; i < Parts; ++i) peak = fmaxf(peak, peaks[i]);
                mass = 0.0f;
#pragma unroll
                for (unsigned g = 0; g < 4; ++g) value[g] = 0.0f;
#pragma unroll
                for (unsigned i = 0; i < Parts; ++i) {
                    const float factor = __expf(peaks[i] - peak);
                    mass = fmaf(sums[i], factor, mass);
#pragma unroll
                    for (unsigned g = 0; g < 4; ++g) {
                        value[g] = fmaf(partial[i][g * 32 + lane], factor, value[g]);
                    }
                }
            }
            __syncthreads();
            if (warp != 0) continue;
        }
#pragma unroll
        for (unsigned g = 0; g < 4; ++g) {
            static_cast<__nv_bfloat16*>(p.out)[base + 32 * g] = __float2bfloat16(value[g] / mass);
        }
    }
}

}  // namespace kestrel_nvidia
