// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernels_common.cuh"
#include <initializer_list>

namespace kestrel_nvidia {

// Multi-architecture builds use the portable kernel if any target lacks
// BF16 MMA. No device property queries during graph capture or replay.
constexpr bool nvfp4_mma_build() {
#ifdef __CUDA_ARCH_LIST__
    for (int arch : {__CUDA_ARCH_LIST__}) {
        if (arch < 800) {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}


// A product of E2M1 and E4M3 fits exactly in BF16. Keep the tensor-wide
// multiplier for the epilogue. Inputs already have BF16 precision.
__device__ __forceinline__ uint2 nvfp4_fragment(unsigned packed, float scale) {
    float q[4];
    native_e2m1_quad(packed, q);
    const __nv_bfloat162 a = __floats2bfloat162_rn(q[0] * scale, q[1] * scale);
    const __nv_bfloat162 b = __floats2bfloat162_rn(q[2] * scale, q[3] * scale);
    const __nv_bfloat162_raw lo = a;
    const __nv_bfloat162_raw hi = b;
    return make_uint2(lo.x | (static_cast<unsigned>(lo.y) << 16),
                      hi.x | (static_cast<unsigned>(hi.y) << 16));
}

// Eight warps share 16 output channels and 8, 16 or 32 input rows. Permute K
// identically in both operands so each lane can load one scale group.
template <int Tiles>
__global__ void nvfp4_mma(const __nv_bfloat16* __restrict__ a, WeightDesc w,
                          __nv_bfloat16* __restrict__ out, uint64_t m,
                          uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
    kestrel_pdl_trigger();
    const uint64_t base = static_cast<uint64_t>(blockIdx.y) * (8 * Tiles);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 16;
    float d[Tiles][4] = {};
    const auto* scales = reinterpret_cast<const uint8_t*>(w.scales);
    for (uint64_t col = warp * 64 + pair * 16; col < k; col += 512) {
        const uint64_t index = ((row + group) * k + col) >> 4;
        const uint2 q0 = reinterpret_cast<const uint2*>(w.qdata)[index];
        const uint2 q1 = reinterpret_cast<const uint2*>(w.qdata)[index + k / 2];
        const float scale0 = native_decode_e4m3(scales[index]);
        const float scale1 = native_decode_e4m3(scales[index + k / 2]);
        uint2 activations[Tiles][4];
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const uint64_t token = base + t * 8 + group;
            const uint4* ptr = reinterpret_cast<const uint4*>(
                a + (token < m ? token * k : 0) + col);
            const uint4 first = token < m ? ptr[0] : make_uint4(0,0,0,0);
            const uint4 last = token < m ? ptr[1] : make_uint4(0,0,0,0);
            activations[t][0] = make_uint2(first.x, first.y);
            activations[t][1] = make_uint2(first.z, first.w);
            activations[t][2] = make_uint2(last.x, last.y);
            activations[t][3] = make_uint2(last.z, last.w);
        }
#pragma unroll
        for (int slice = 0; slice < 4; ++slice) {
            const unsigned shift = (slice & 1) * 16;
            const uint2 low = nvfp4_fragment((slice < 2 ? q0.x : q0.y) >> shift, scale0);
            const uint2 high = nvfp4_fragment((slice < 2 ? q1.x : q1.y) >> shift, scale1);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const uint2 x = activations[t][slice];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[t][0]), "+f"(d[t][1]), "+f"(d[t][2]), "+f"(d[t][3])
                    : "r"(low.x), "r"(high.x), "r"(low.y), "r"(high.y),
                      "r"(x.x), "r"(x.y));
            }
        }
    }
    __shared__ float scratch[Tiles][8][4][32];
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            scratch[t][warp][j][lane] = d[t][j];
        }
    }
    __syncthreads();
    // Each warp reduces a second fragment for a 32-row prefill tile.
#pragma unroll
    for (unsigned fragment = warp; fragment < Tiles * 4; fragment += 8) {
        const unsigned t = fragment / 4;
        const unsigned j = fragment % 4;
        const uint64_t token = base + t * 8 + pair * 2 + (j & 1);
        if (token < m) {
            const uint64_t channel = row + group + (j >= 2 ? 8 : 0);
            float sums[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sums[i] = scratch[t][2 * i][j][lane] + scratch[t][2 * i + 1][j][lane];
            }
            const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
            out[token * n + channel] = __float2bfloat16_rn(sum * w.global_scale);
        }
    }
#endif
}

}  // namespace kestrel_nvidia
