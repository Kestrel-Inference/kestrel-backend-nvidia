#include "kernels.h"

#include "kernels_common.cuh"
#include "nvfp4_mma.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace kestrel_nvidia {

namespace {

constexpr int kGemvThreads = 128;
constexpr int kGemvWarps = kGemvThreads / 32;
constexpr uint64_t kMaxSharedCols = 8192;

constexpr int kTileK = 32;
constexpr int kTilePad = 4;

// A lane reads one complete NVFP4 scale group. Apply both scales before
// the FP32 dot product. Four independent accumulators shorten the FMA
// dependency chain. The reduction order differs from the scalar path.
template <typename T>
__device__ __forceinline__ float nvfp4_group_dot(const T* a, WeightDesc weight,
                                                  uint64_t row, uint64_t k,
                                                  unsigned lane) {
    const auto* codes = reinterpret_cast<const uint2*>(weight.qdata + row * (k >> 1));
    const auto* scales = reinterpret_cast<const uint8_t*>(weight.scales) + row * (k >> 4);
    float sum = 0.0f;
    for (uint64_t group = lane; group < (k >> 4); group += 32) {
        const uint2 packed = codes[group];
        const float scale = native_decode_e4m3(scales[group]);
        float parts[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float q[4], x[4];
            const uint32_t word = i < 2 ? packed.x : packed.y;
            native_e2m1_quad(word >> ((i & 1) * 16), q);
            load_vec_as_float<T, 4>(a + group * 16 + 4 * i, x);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                parts[j] = fmaf((q[j] * scale) * weight.global_scale, x[j], parts[j]);
            }
        }
        const float dot = (parts[0] + parts[2]) + (parts[1] + parts[3]);
        sum += dot;
    }
    return sum;
}

/* Quantized GEMV: one warp per output row, lanes sweep the row one column
 * per lane stride-32 so shared activation loads are bank-conflict-free and
 * weight bytes/scales are coalesced/broadcast. */
template <typename T, bool Nvfp4 = false>
__global__ void gemm_quant_gemv_kernel(const T* __restrict__ a,
                                       WeightDesc weight,
                                       T* __restrict__ c,
                                       const T* __restrict__ bias,
                                       int has_bias,
                                       uint64_t n,
                                       uint64_t k,
                                       float alpha,
                                       float beta,
                                       int use_shared,
                                       int epilogue,
                                       float divisor) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ float int4_lut[16];
    float* shared_x = reinterpret_cast<float*>(smem_raw);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    if (use_shared != 0) {
        for (uint64_t col = tid; col < k; col += blockDim.x) {
            shared_x[col + ((col >> 5) << 2)] = to_float(a[col]);
        }
    }
    __syncthreads();
    for (uint64_t row =
             static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp;
         row < n;
         row += static_cast<uint64_t>(gridDim.x) * kGemvWarps) {
        float sum = 0.0f;
        if constexpr (Nvfp4) {
            sum = nvfp4_group_dot(a, weight, row, k, lane);
        } else if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
            const uint64_t groups = k >> 5;
            const uint8_t* row_bytes = weight.qdata + row * (k >> 1);
            const uint16_t* row_scales = weight.scales + row * groups;
            const bool w_aligned =
                (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
            const bool x_aligned =
                (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
            for (uint64_t group = lane; group < groups; group += 32) {
                const uint64_t col = group << 5;
                const uint4 packed =
                    load_uint4_safe(row_bytes + (group << 4), w_aligned);
                const float scale = f16_bits_to_f32(row_scales[group]);
                float xs[32];
                if (use_shared != 0) {
                    const uint64_t sidx = col + ((col >> 5) << 2);
                    load_x16_values(shared_x + sidx, true, xs);
                    load_x16_values(shared_x + sidx + 16, true, xs + 16);
                } else {
                    load_x16_values(a + col, x_aligned, xs);
                    load_x16_values(a + col + 16, x_aligned, xs + 16);
                }
                sum += dot_int4_group32_lut(packed, xs, int4_lut) * scale;
            }
        } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
            const int8_t* row_data =
                reinterpret_cast<const int8_t*>(weight.qdata) + row * k;
            const bool w_aligned =
                (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
            const bool x_aligned =
                (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
            const uint64_t chunks = k >> 4;
            float parts[4] = {};
            for (uint64_t chunk = lane; chunk < chunks; chunk += 32) {
                const uint64_t col = chunk << 4;
                float wf[16];
                float xf[16];
                unpack_int8_16(row_data + col, w_aligned, wf);
                if (use_shared != 0) {
                    load_x16_values(shared_x + col + ((col >> 5) << 2), true, xf);
                } else {
                    load_x16_values(a + col, x_aligned, xf);
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    parts[i & 3] = fmaf(wf[i], xf[i], parts[i & 3]);
                }
            }
            sum = (parts[0] + parts[2]) + (parts[1] + parts[3]);
            for (uint64_t col = (chunks << 4) + lane; col < k; col += 32) {
                const float xv =
                    use_shared != 0 ? shared_x[col + ((col >> 5) << 2)]
                                    : to_float(a[col]);
                sum = fmaf(static_cast<float>(row_data[col]), xv, sum);
            }
            if (k > 0) {
                sum *= f16_bits_to_f32(weight.scales[row]);
            }
        } else if (native_device_is_weight_codec(weight.kind)) {
            for (uint64_t col = lane; col < k; col += 32) {
                const float xv =
                    use_shared != 0 ? shared_x[col + ((col >> 5) << 2)]
                                    : to_float(a[col]);
                sum = fmaf(native_weight_at(weight, row, col, k), xv, sum);
            }
        } else {
            const float* row_values = weight.values + row * k;
            for (uint64_t col = lane; col < k; col += 32) {
                const float xv =
                    use_shared != 0 ? shared_x[col + ((col >> 5) << 2)]
                                    : to_float(a[col]);
                sum = fmaf(row_values[col], xv, sum);
            }
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            double value = static_cast<double>(alpha) *
                           static_cast<double>(sum);
            if (beta != 0.0f) {
                value += static_cast<double>(beta) *
                         static_cast<double>(to_float(c[row]));
            }
            if (has_bias != 0) {
                value += static_cast<double>(to_float(bias[row]));
            }
            float result = static_cast<float>(value);
            if (epilogue == 1) {
                result = silu_f32(static_cast<float>(
                    static_cast<double>(result) / static_cast<double>(divisor)));
            } else if (epilogue == 2) {
                result = sigmoid_f32(result);
            } else if (epilogue == 3) {
                result = 2.0f * sigmoid_f32(static_cast<float>(
                    static_cast<double>(result) / static_cast<double>(divisor)));
            }
            store_float(c + row, result);
        }
    }
}

/* Small-batch weight-stationary quantized GEMV. One warp owns one output
 * row and reuses each decoded W4 scale group across up to eight tokens,
 * returning all token rows to the caller in one kernel launch. */
template <typename T>
__global__ void gemm_quant_gemv_batch_kernel(const T* __restrict__ a,
                                             WeightDesc weight,
                                             T* __restrict__ c, uint64_t m,
                                             uint64_t n, uint64_t k) {
    __shared__ float int4_lut[16];
    const unsigned tid = threadIdx.x;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    __syncthreads();
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool x_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    for (uint64_t row =
             static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp;
         row < n;
         row += static_cast<uint64_t>(gridDim.x) * kGemvWarps) {
        const uint8_t* row_data = weight.qdata + row * row_bytes;
        const uint16_t* row_scales = weight.scales + row * groups;
        float acc0[8] = {};
        float acc1[8] = {};
        for (uint64_t group = lane; group < groups; group += 32) {
            const uint4 packed = load_uint4_safe(
                row_data + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            const uint32_t words[4] = {packed.x, packed.y, packed.z,
                                       packed.w};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float q[16];
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int word_index = half * 2 + (p >> 2);
                    const uint32_t byte =
                        (words[word_index] >> ((p & 3) * 8)) & 0xFFu;
                    q[p * 2] = int4_lut[byte & 0x0Fu] * scale;
                    q[p * 2 + 1] = int4_lut[byte >> 4] * scale;
                }
                const uint64_t col = (group << 5) + half * 16;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (static_cast<uint64_t>(t) >= m) {
                        break;
                    }
                    float xs[16];
                    load_x16_values(a + static_cast<uint64_t>(t) * k + col,
                                    x_aligned, xs);
#pragma unroll
                    for (int i = 0; i < 16; i += 2) {
                        acc0[t] = fmaf(q[i], xs[i], acc0[t]);
                        acc1[t] = fmaf(q[i + 1], xs[i + 1], acc1[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (static_cast<uint64_t>(t) >= m) {
                break;
            }
            const float sum = warp_reduce_sum(acc0[t] + acc1[t]);
            if (lane == 0) {
                store_float(c + static_cast<uint64_t>(t) * n + row, sum);
            }
        }
    }
}

/* Narrow-K GEMV: several output rows share one warp so small reductions keep
 * all lanes busy (Width lanes cooperatively reduce one row). */
template <typename T, int Width>
__global__ void gemm_quant_gemv_narrow_kernel(const T* __restrict__ a,
                                              WeightDesc weight,
                                              T* __restrict__ c,
                                              const T* __restrict__ bias,
                                              int has_bias, uint64_t n,
                                              uint64_t k, float alpha,
                                              float beta, int use_shared,
                                              int epilogue, float divisor) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ float int4_lut[16];
    float* shared_x = reinterpret_cast<float*>(smem_raw);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    if (use_shared != 0) {
        for (uint64_t col = tid; col < k; col += blockDim.x) {
            shared_x[col + ((col >> 5) << 2)] = to_float(a[col]);
        }
    }
    __syncthreads();
    constexpr unsigned kRowsPerWarp = 32u / Width;
    const unsigned sub_row = lane / Width;
    const unsigned lane_in_row = lane % Width;
    const uint64_t row_base =
        (static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp) *
            kRowsPerWarp +
        sub_row;
    const bool valid = row_base < n;
    const uint64_t row = valid ? row_base : 0;
    const bool x_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float sum = 0.0f;
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = k >> 5;
        const uint8_t* row_bytes = weight.qdata + row * (k >> 1);
        const uint16_t* row_scales = weight.scales + row * groups;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
        for (uint64_t group = lane_in_row; group < groups; group += Width) {
            const uint4 packed =
                load_uint4_safe(row_bytes + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            const uint64_t col = group << 5;
            float xs[32];
            if (use_shared != 0) {
                const uint64_t sidx = col + ((col >> 5) << 2);
                load_x16_values(shared_x + sidx, true, xs);
                load_x16_values(shared_x + sidx + 16, true, xs + 16);
            } else {
                load_x16_values(a + col, x_aligned, xs);
                load_x16_values(a + col + 16, x_aligned, xs + 16);
            }
            sum += dot_int4_group32_lut(packed, xs, int4_lut) * scale;
        }
    } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + row * k;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
        const uint64_t chunks = k >> 4;
        for (uint64_t chunk = lane_in_row; chunk < chunks; chunk += Width) {
            const uint64_t col = chunk << 4;
            float wf[16];
            float xf[16];
            unpack_int8_16(row_data + col, w_aligned, wf);
            if (use_shared != 0) {
                load_x16_values(shared_x + col + ((col >> 5) << 2), true, xf);
            } else {
                load_x16_values(a + col, x_aligned, xf);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sum = fmaf(wf[i], xf[i], sum);
            }
        }
        if (k > 0) {
            sum *= f16_bits_to_f32(weight.scales[row]);
        }
    }
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset, Width);
    }
    if (valid && lane_in_row == 0) {
        double value = static_cast<double>(alpha) * static_cast<double>(sum);
        if (beta != 0.0f) {
            value += static_cast<double>(beta) *
                     static_cast<double>(to_float(c[row]));
        }
        if (has_bias != 0) {
            value += static_cast<double>(to_float(bias[row]));
        }
        float result = static_cast<float>(value);
        if (epilogue == 1) {
            result = silu_f32(static_cast<float>(
                static_cast<double>(result) / static_cast<double>(divisor)));
        } else if (epilogue == 2) {
            result = sigmoid_f32(result);
        } else if (epilogue == 3) {
            result = 2.0f * sigmoid_f32(static_cast<float>(
                static_cast<double>(result) / static_cast<double>(divisor)));
        }
        store_float(c + row, result);
    }
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t load_shared_f16x2(const __half* ptr) {
    return *reinterpret_cast<const uint32_t*>(ptr);
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* FP16 Tensor Core prefill GEMM for canonical W4 group-32 weights.
 * Block tile 64x64, K stage 32; eight warps each own 16 rows x 32 cols.
 * Weights (int4 * f16 group scale) and activations (compiled from BF16)
 * are held in FP16 for better mantissa precision than BF16. */
__global__ void gemm_quant_w4_mma_kernel(const __nv_bfloat16* __restrict__ a,
                                         WeightDesc weight,
                                         __nv_bfloat16* __restrict__ c,
                                         uint64_t m, uint64_t n, uint64_t k) {
#if __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int BStride = 40;
    __shared__ __align__(16) __half s_a[BM][BStride];
    __shared__ __align__(16) __half s_w[BN][BStride];
    __shared__ float int4_lut[16];
    const unsigned tid = threadIdx.x;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    __syncthreads();
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const bool w_aligned =
        (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool a_aligned =
        (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float acc[8][4] = {};
    for (uint64_t k0 = 0; k0 < k; k0 += BK) {
        if (tid < BN) {
            const uint64_t wrow = tid;
            const uint64_t nrow = n0 + wrow;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_w[wrow][0]);
            if (nrow < n) {
                const uint8_t* src =
                    weight.qdata + nrow * row_bytes + (k0 >> 1);
                const uint4 packed = load_uint4_safe(src, w_aligned);
                const uint32_t words[4] = {packed.x, packed.y, packed.z,
                                           packed.w};
                const float scale = f16_bits_to_f32(
                    weight.scales[nrow * groups + (k0 >> 5)]);
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    const uint32_t byte =
                        (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
                    const float lo = int4_lut[byte & 0x0Fu] * scale;
                    const float hi = int4_lut[byte >> 4] * scale;
                    dst[p] = pack_f16x2(lo, hi);
                }
            } else {
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    dst[p] = 0u;
                }
            }
        } else if (tid < BN + (BM * BK) / 16) {
            const unsigned idx = tid - BN;
            const unsigned row_local = idx >> 1;
            const unsigned half = idx & 1u;
            const uint64_t row = m0 + row_local;
            uint4* dst = reinterpret_cast<uint4*>(
                &s_a[row_local][half * 16]);
            if (row < m) {
                const __nv_bfloat16* src =
                    a + row * k + k0 + half * 16;
                alignas(16) __nv_bfloat16 tmp[16];
                if (a_aligned) {
                    const uint4* v = reinterpret_cast<const uint4*>(src);
                    uint4 first = v[0];
                    uint4 second = v[1];
                    memcpy(tmp, &first, 16);
                    memcpy(tmp + 8, &second, 16);
                } else {
                    memcpy(tmp, src, sizeof(tmp));
                }
                uint32_t* out = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat16* pair = tmp + j * 2;
                    out[j] = pack_f16x2(__bfloat162float(pair[0]),
                                        __bfloat162float(pair[1]));
                }
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
#pragma unroll
        for (int ksub = 0; ksub < BK; ksub += 16) {
            const unsigned ar0 = warp_m * 16 + group;
            const unsigned ar1 = ar0 + 8;
            const unsigned ac0 = ksub + 2 * pair;
            const unsigned ac1 = ac0 + 8;
            const uint32_t a0 = load_shared_f16x2(&s_a[ar0][ac0]);
            const uint32_t a1 = load_shared_f16x2(&s_a[ar1][ac0]);
            const uint32_t a2 = load_shared_f16x2(&s_a[ar0][ac1]);
            const uint32_t a3 = load_shared_f16x2(&s_a[ar1][ac1]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned wr = warp_n * 64 + nt * 8 + group;
                const uint32_t b0 =
                    load_shared_f16x2(&s_w[wr][ksub + 2 * pair]);
                const uint32_t b1 =
                    load_shared_f16x2(&s_w[wr][ksub + 2 * pair + 8]);
                mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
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
        if (row0 < m) {
            if (col0 < n) {
                c[row0 * n + col0] = __float2bfloat16_rn(acc[nt][0]);
            }
            if (col1 < n) {
                c[row0 * n + col1] = __float2bfloat16_rn(acc[nt][1]);
            }
        }
        if (row1 < m) {
            if (col0 < n) {
                c[row1 * n + col0] = __float2bfloat16_rn(acc[nt][2]);
            }
            if (col1 < n) {
                c[row1 * n + col1] = __float2bfloat16_rn(acc[nt][3]);
            }
        }
    }
#endif
}

/* Register-blocked quantized GEMM: canonical W4/W8 weight tiles are decoded
 * once per K stage into transposed shared tiles with vectorized row-chunk
 * loads, then each thread computes a RowsPerThread x ColsPerThread output
 * block with float4 shared reads and f32 outer-product accumulation. The
 * block tile is TileM x TileN x kTileK with `BlockThreads` (a warp owns
 * ColsPerThread-per-lane columns so shared loads stay bank-conflict-free). */
template <typename T, int TileM, int TileN, int RowsPerThread,
          int ColsPerThread, int BlockThreads>
__global__ void gemm_quant_tiled_kernel(const T* __restrict__ a,
                                        WeightDesc weight,
                                        T* __restrict__ c,
                                        const T* __restrict__ bias,
                                        int has_bias,
                                        uint64_t m,
                                        uint64_t n,
                                        uint64_t k,
                                        float alpha,
                                        float beta) {
    static_assert(RowsPerThread % 4 == 0,
                  "RowsPerThread must be a multiple of 4");
    static_assert(ColsPerThread == 1 || ColsPerThread == 2 ||
                      ColsPerThread == 4,
                  "ColsPerThread must be 1, 2, or 4");
    static_assert(BlockThreads ==
                      (TileM / RowsPerThread) * (TileN / ColsPerThread),
                  "block thread count must cover the output tile");
    constexpr unsigned kThreadCols = TileN / ColsPerThread;
    constexpr unsigned kWeightChunks = kTileK / 8;
    constexpr unsigned kWeightTasks = TileN * kWeightChunks;
    constexpr int kWeightPasses =
        (kWeightTasks + BlockThreads - 1) / BlockThreads;
    __shared__ __align__(16) float a_tile[kTileK][TileM + kTilePad];
    __shared__ __align__(16) float w_tile[kTileK][TileN + kTilePad];
    const unsigned tid = threadIdx.x;
    const unsigned row_thread = tid / kThreadCols;
    const unsigned col_thread = tid % kThreadCols;
    const unsigned r_base = row_thread * RowsPerThread;
    const unsigned c_base = col_thread * ColsPerThread;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * TileN;
    const uint64_t m_start =
        static_cast<uint64_t>(blockIdx.y) * TileM;
    const uint64_t m_step =
        static_cast<uint64_t>(gridDim.y) * TileM;
    const uint64_t groups = k >> 5;
    for (uint64_t m0 = m_start; m0 < m; m0 += m_step) {
        float acc[RowsPerThread][ColsPerThread];
#pragma unroll
        for (int i = 0; i < RowsPerThread; ++i) {
#pragma unroll
            for (int j = 0; j < ColsPerThread; ++j) {
                acc[i][j] = 0.0f;
            }
        }
        for (uint64_t k0 = 0; k0 < k; k0 += kTileK) {
            for (unsigned idx = tid; idx < TileM * kTileK;
                 idx += BlockThreads) {
                const unsigned r = idx / kTileK;
                const unsigned kk = idx % kTileK;
                const uint64_t gm = m0 + r;
                const uint64_t gk = k0 + kk;
                float value = 0.0f;
                if (gm < m && gk < k) {
                    value = to_float(a[gm * k + gk]);
                }
                a_tile[kk][r] = value;
            }
#pragma unroll
            for (int pass = 0; pass < kWeightPasses; ++pass) {
                const unsigned task = tid + pass * BlockThreads;
                if (task >= kWeightTasks) {
                    continue;
                }
                const unsigned w_row = task / kWeightChunks;
                const unsigned w_chunk = task % kWeightChunks;
                const uint64_t w_n = n0 + w_row;
                const bool w_row_valid = w_n < n;
                float wvals[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    wvals[j] = 0.0f;
                }
                if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
                    if (w_row_valid) {
                        const uint8_t* row_bytes =
                            weight.qdata + w_n * (k >> 1);
                        const uint64_t byte_off =
                            (k0 >> 1) +
                            static_cast<uint64_t>(w_chunk) * 4;
                        const uint8_t* p = row_bytes + byte_off;
                        uint32_t packed = 0;
                        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
                            packed =
                                *reinterpret_cast<const uint32_t*>(p);
                        } else {
                            packed =
                                static_cast<uint32_t>(p[0]) |
                                (static_cast<uint32_t>(p[1]) << 8) |
                                (static_cast<uint32_t>(p[2]) << 16) |
                                (static_cast<uint32_t>(p[3]) << 24);
                        }
                        const float scale = f16_bits_to_f32(
                            weight.scales[w_n * groups + (k0 >> 5)]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t nibble =
                                (packed >> (4 * j)) & 0x0Fu;
                            wvals[j] =
                                int4_nibble_to_f32(nibble) * scale;
                        }
                    }
                } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
                    const uint64_t col0 =
                        k0 + static_cast<uint64_t>(w_chunk) * 8;
                    if (w_row_valid && col0 < k) {
                        const int8_t* row_data =
                            reinterpret_cast<const int8_t*>(weight.qdata) +
                            w_n * k;
                        const float scale =
                            f16_bits_to_f32(weight.scales[w_n]);
                        if (col0 + 8 <= k) {
                            if ((reinterpret_cast<uintptr_t>(
                                     row_data + col0) &
                                 7u) == 0) {
                                alignas(8) int8_t tmp[8];
                                *reinterpret_cast<uint2*>(tmp) =
                                    *reinterpret_cast<const uint2*>(
                                        row_data + col0);
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    wvals[j] =
                                        static_cast<float>(tmp[j]) *
                                        scale;
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    wvals[j] = static_cast<float>(
                                                   row_data[col0 + j]) *
                                               scale;
                                }
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                if (col0 + j < k) {
                                    wvals[j] = static_cast<float>(
                                                   row_data[col0 + j]) *
                                               scale;
                                }
                            }
                        }
                    }
                } else if (w_row_valid) {
                    const uint64_t col0 =
                        k0 + static_cast<uint64_t>(w_chunk) * 8;
                    if (weight.kind == KESTREL_QUANT_NVFP4 && col0 < k &&
                        (reinterpret_cast<uintptr_t>(weight.qdata) & 3u) == 0) {
                        // NVFP4 rows are aligned to 16 columns. Each group
                        // of eight stays inside one scale block.
                        const uint64_t pos = w_n * k + col0;
                        const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                            weight.qdata + (pos >> 1));
                        const auto* scales = reinterpret_cast<const uint8_t*>(weight.scales);
                        const float scale = native_decode_e4m3(scales[pos >> 4]);
                        native_e2m1_quad(packed, wvals);
                        native_e2m1_quad(packed >> 16u, wvals + 4);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            wvals[j] = (wvals[j] * scale) * weight.global_scale;
                        }
                    } else if (native_device_is_weight_codec(weight.kind)) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (col0 + j < k) {
                                wvals[j] = native_weight_at(
                                    weight, w_n, col0 + j, k);
                            }
                        }
                    } else {
                        const float* row_values = weight.values + w_n * k;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (col0 + j < k) {
                                wvals[j] = row_values[col0 + j];
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w_tile[w_chunk * 8 + j][w_row] = wvals[j];
                }
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < kTileK; ++kk) {
                float wv[ColsPerThread];
                if constexpr (ColsPerThread == 4) {
                    const float4 packed = *reinterpret_cast<const float4*>(
                        &w_tile[kk][c_base]);
                    wv[0] = packed.x;
                    wv[1] = packed.y;
                    wv[2] = packed.z;
                    wv[3] = packed.w;
                } else if constexpr (ColsPerThread == 2) {
                    const float2 packed = *reinterpret_cast<const float2*>(
                        &w_tile[kk][c_base]);
                    wv[0] = packed.x;
                    wv[1] = packed.y;
                } else {
                    wv[0] = w_tile[kk][c_base];
                }
#pragma unroll
                for (int ig = 0; ig < RowsPerThread; ig += 4) {
                    const float4 packed = *reinterpret_cast<const float4*>(
                        &a_tile[kk][r_base + ig]);
                    const float av[4] = {packed.x, packed.y, packed.z,
                                         packed.w};
#pragma unroll
                    for (int ii = 0; ii < 4; ++ii) {
#pragma unroll
                        for (int j = 0; j < ColsPerThread; ++j) {
                            acc[ig + ii][j] =
                                fmaf(av[ii], wv[j], acc[ig + ii][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        const uint64_t row_base = m0 + r_base;
        const uint64_t col_base = n0 + c_base;
#pragma unroll
        for (int i = 0; i < RowsPerThread; ++i) {
            const uint64_t row = row_base + i;
            if (row >= m) {
                continue;
            }
#pragma unroll
            for (int j = 0; j < ColsPerThread; ++j) {
                const uint64_t col = col_base + j;
                if (col >= n) {
                    continue;
                }
                const size_t index = static_cast<size_t>(row * n + col);
                double value = static_cast<double>(alpha) *
                               static_cast<double>(acc[i][j]);
                if (beta != 0.0f) {
                    value += static_cast<double>(beta) *
                             static_cast<double>(to_float(c[index]));
                }
                if (has_bias != 0) {
                    value += static_cast<double>(to_float(bias[col]));
                }
                store_float(c + index, static_cast<float>(value));
            }
        }
    }
}

GemmTileShape choose_gemm_quant_tile(uint64_t m,
                                     uint64_t n,
                                     uint64_t k) {
    (void)k;
    if (m <= 16) {
        return kGemmTile16x64;
    }
    if (m <= 32) {
        return kGemmTile32x64;
    }
    const uint64_t sm_count = current_device_sm_count();
    if (m <= 64) {
        if (n <= 1024) {
            return kGemmTile32x64;
        }
        const uint64_t blocks_64x128 = gemm_tile_blocks(m, n, 64, 128);
        if (n >= 2048 && gemm_tile_fits_device(blocks_64x128, sm_count)) {
            return kGemmTile64x128;
        }
        const uint64_t blocks_64x64 = gemm_tile_blocks(m, n, 64, 64);
        if (sm_count != 0 && blocks_64x64 < sm_count &&
            gemm_tile_blocks(m, n, 32, 64) >= sm_count) {
            return kGemmTile32x64;
        }
        return kGemmTile64x64;
    }
    if (m < 128) {
        const uint64_t blocks_64x128 = gemm_tile_blocks(m, n, 64, 128);
        if (n >= 2048 && gemm_tile_fits_device(blocks_64x128, sm_count)) {
            return kGemmTile64x128;
        }
        const uint64_t blocks_64x64 = gemm_tile_blocks(m, n, 64, 64);
        if (sm_count != 0 && blocks_64x64 < sm_count &&
            gemm_tile_blocks(m, n, 32, 64) >= sm_count) {
            return kGemmTile32x64;
        }
        return kGemmTile64x64;
    }
    if (m >= 512 && n >= 2048 &&
        gemm_tile_fits_device(gemm_tile_blocks(m, n, 128, 128), sm_count)) {
        return kGemmTile128x128;
    }
    if (gemm_tile_fits_device(gemm_tile_blocks(m, n, 128, 64), sm_count)) {
        return kGemmTile128x64;
    }
    if (gemm_tile_fits_device(gemm_tile_blocks(m, n, 64, 64), sm_count)) {
        return kGemmTile64x64;
    }
    return kGemmTile32x64;
}

template <typename T, int TileM, int TileN, int RowsPerThread,
          int ColsPerThread, int BlockThreads>
KestrelStatus launch_gemm_quant_tile(const WeightDesc& weight,
                                    const void* a,
                                    void* c,
                                    const void* bias,
                                    int has_bias,
                                    uint64_t m,
                                    uint64_t n,
                                    uint64_t k,
                                    float alpha,
                                    float beta,
                                    cudaStream_t stream) {
    const uint64_t n_tiles = (n + TileN - 1) / TileN;
    if (n_tiles == 0 || n_tiles > 0x7FFFFFFFu) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t m_tiles = (m + TileM - 1) / TileM;
    const unsigned grid_y =
        m_tiles > 65535u ? 65535u : static_cast<unsigned>(m_tiles);
    const dim3 grid(static_cast<unsigned>(n_tiles), grid_y);
    gemm_quant_tiled_kernel<T, TileM, TileN, RowsPerThread, ColsPerThread,
                            BlockThreads><<<grid, BlockThreads, 0, stream>>>(
        static_cast<const T*>(a), weight, static_cast<T*>(c),
        static_cast<const T*>(bias), has_bias, m, n, k, alpha, beta);
    return check_kernel_launch();
}

template <typename T>
KestrelStatus launch_gemm_quantized_typed(const WeightDesc& weight,
                                         const void* a,
                                         void* c,
                                         const void* bias,
                                         int has_bias,
                                         uint64_t m,
                                         uint64_t n,
                                         uint64_t k,
                                         float alpha,
                                         float beta,
                                         cudaStream_t stream,
                                         int epilogue = 0,
                                         float divisor = 1.0f) {
    if (m == 1) {
        const bool grouped = weight.kind == KESTREL_QUANT_NVFP4 && sizeof(T) == 2 &&
            (reinterpret_cast<uintptr_t>(a) % (4 * sizeof(T))) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.qdata) % alignof(uint2)) == 0;
        const uint64_t needed = (n + kGemvWarps - 1) / kGemvWarps;
        const unsigned blocks = static_cast<unsigned>(
            needed > 65535u ? 65535u : needed);
        if (grouped) {
            gemm_quant_gemv_kernel<T, true><<<blocks, kGemvThreads, 0, stream>>>(
                static_cast<const T*>(a), weight, static_cast<T*>(c),
                static_cast<const T*>(bias), has_bias, n, k, alpha, beta, 0,
                epilogue, divisor);
            return check_kernel_launch();
        }
        const int use_shared = 0;
        const size_t shared_bytes =
            use_shared != 0
                ? static_cast<size_t>(k + ((k >> 5) << 2) + 4) * sizeof(float)
                : 0;
        const bool narrow_kind =
            (weight.kind == KESTREL_QUANT_BLOCK_SCALED && k % 32 == 0) ||
            (weight.kind == KESTREL_QUANT_PER_CHANNEL && k % 16 == 0);
        const uint64_t items =
            weight.kind == KESTREL_QUANT_BLOCK_SCALED
                ? k >> 5
                : (weight.kind == KESTREL_QUANT_PER_CHANNEL ? k >> 4 : 0);
        if (narrow_kind && items > 0 && items <= 16) {
            const int width = items <= 8 ? 8 : 16;
            const uint64_t rows_per_warp = 32 / static_cast<unsigned>(width);
            const uint64_t narrow = (n + kGemvWarps * rows_per_warp - 1) /
                                    (kGemvWarps * rows_per_warp);
            const unsigned narrow_blocks = static_cast<unsigned>(
                narrow > 65535u ? 65535u : narrow);
            if (width == 8) {
                gemm_quant_gemv_narrow_kernel<T, 8>
                    <<<narrow_blocks, kGemvThreads, shared_bytes, stream>>>(
                        static_cast<const T*>(a), weight,
                        static_cast<T*>(c), static_cast<const T*>(bias),
                        has_bias, n, k, alpha, beta, use_shared, epilogue,
                        divisor);
            } else {
                gemm_quant_gemv_narrow_kernel<T, 16>
                    <<<narrow_blocks, kGemvThreads, shared_bytes, stream>>>(
                        static_cast<const T*>(a), weight,
                        static_cast<T*>(c), static_cast<const T*>(bias),
                        has_bias, n, k, alpha, beta, use_shared, epilogue,
                        divisor);
            }
            return check_kernel_launch();
        }
        gemm_quant_gemv_kernel<T><<<blocks, kGemvThreads, shared_bytes,
                                     stream>>>(
            static_cast<const T*>(a), weight, static_cast<T*>(c),
            static_cast<const T*>(bias), has_bias, n, k, alpha, beta,
            use_shared, epilogue, divisor);
        return check_kernel_launch();
    }
    if (epilogue != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (m >= 2 && m <= 8 && n > 0 &&
        weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
        (k % 32) == 0 && alpha == 1.0f && beta == 0.0f &&
        has_bias == 0) {
        const uint64_t needed = (n + kGemvWarps - 1) / kGemvWarps;
        const unsigned blocks = static_cast<unsigned>(
            needed > 65535u ? 65535u : needed);
        gemm_quant_gemv_batch_kernel<T><<<blocks, kGemvThreads, 0, stream>>>(
            static_cast<const T*>(a), weight, static_cast<T*>(c), m, n, k);
        return check_kernel_launch();
    }
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (m >= 64 && n >= 128 &&
            weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
            (k % 32) == 0 && alpha == 1.0f && beta == 0.0f &&
            has_bias == 0 && (m + 63) / 64 <= 65535u &&
            (reinterpret_cast<uintptr_t>(a) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0) {
            const dim3 grid(static_cast<unsigned>((n + 127) / 128),
                            static_cast<unsigned>((m + 63) / 64));
            gemm_quant_w4_mma_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a), weight,
                static_cast<__nv_bfloat16*>(c), m, n, k);
            return check_kernel_launch();
        }
    }
    switch (choose_gemm_quant_tile(m, n, k)) {
        case kGemmTile16x64:
            return launch_gemm_quant_tile<T, 16, 64, 4, 2, 128>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile32x64:
            return launch_gemm_quant_tile<T, 32, 64, 4, 4, 128>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile64x64:
            return launch_gemm_quant_tile<T, 64, 64, 4, 4, 256>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile64x128:
            return launch_gemm_quant_tile<T, 64, 128, 8, 4, 256>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile128x64:
            return launch_gemm_quant_tile<T, 128, 64, 8, 4, 256>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile128x128:
            return launch_gemm_quant_tile<T, 128, 128, 8, 4, 512>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
    }
    return KESTREL_ERR_UNSUPPORTED;
}

template <typename T>
__global__ void embedding_lookup_quant_kernel(
    const uint32_t* __restrict__ token_ids,
    WeightDesc weight,
    T* __restrict__ out,
    uint64_t tokens,
    uint64_t hidden) {
    const size_t total = static_cast<size_t>(tokens * hidden);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t row = static_cast<uint64_t>(index) / hidden;
        const uint64_t col = static_cast<uint64_t>(index) % hidden;
        const uint32_t token = token_ids[row];
        store_float(out + index, weight_at(weight, token, col, hidden));
    }
}

}  // namespace

KestrelStatus launch_gemm_quantized_gemv_post(
    const WeightDesc& weight, const void* a, void* c, uint32_t dtype,
    uint64_t n, uint64_t k, int epilogue, float divisor,
    cudaStream_t stream) {
    if (n == 0) {
        return KESTREL_OK;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gemm_quantized_typed<float>(
                weight, a, c, nullptr, 0, 1, n, k, 1.0f, 0.0f, stream,
                epilogue, divisor);
        case KESTREL_DTYPE_F16:
            return launch_gemm_quantized_typed<__half>(
                weight, a, c, nullptr, 0, 1, n, k, 1.0f, 0.0f, stream,
                epilogue, divisor);
        case KESTREL_DTYPE_BF16:
            return launch_gemm_quantized_typed<__nv_bfloat16>(
                weight, a, c, nullptr, 0, 1, n, k, 1.0f, 0.0f, stream,
                epilogue, divisor);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_gemm_quantized(const WeightDesc& weight,
                                   const void* a,
                                   void* c,
                                   const void* bias,
                                   int has_bias,
                                   uint32_t dtype,
                                   uint64_t m,
                                   uint64_t n,
                                   uint64_t k,
                                   float alpha,
                                   float beta,
                                   cudaStream_t stream) {
    if (m == 0 || n == 0) {
        return KESTREL_OK;
    }
    uint32_t native_elements = 0;
    const bool native = native_quant_block_info(weight.kind, &native_elements,
                                                nullptr);
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED && (k % 32) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (native && (k % native_elements) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (weight.kind == KESTREL_QUANT_NVFP4) {
        if ((k % 16) != 0 || weight.qdata == nullptr ||
            weight.scales == nullptr ||
            !std::isfinite(weight.global_scale) ||
            weight.global_scale <= 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!native && weight.kind != KESTREL_QUANT_NONE &&
        weight.kind != KESTREL_QUANT_BLOCK_SCALED &&
        weight.kind != KESTREL_QUANT_PER_CHANNEL &&
        weight.kind != KESTREL_QUANT_NVFP4) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gemm_quantized_typed<float>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case KESTREL_DTYPE_F16:
            return launch_gemm_quantized_typed<__half>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case KESTREL_DTYPE_BF16:
            if constexpr (nvfp4_mma_build()) {
                if (weight.kind == KESTREL_QUANT_NVFP4 && m >= 2 &&
                    m <= 65535u * 16u && n % 16 == 0 && n / 16 <= 0x7fffffffu &&
                    k >= 512 && k % 64 == 0 && !has_bias && alpha == 1.0f &&
                    beta == 0.0f && reinterpret_cast<uintptr_t>(a) % alignof(uint4) == 0 &&
                    reinterpret_cast<uintptr_t>(weight.qdata) % alignof(uint2) == 0) {
                    // Wide tiles halve weight decoding, but a short K or a narrow
                    // output grid cannot amortize the extra registers and reduction.
                    const bool wide = m % 32 == 0 && n >= 4096 && k >= 4096;
                    const unsigned rows = wide ? 32 : 16;
                    const dim3 grid(static_cast<unsigned>(n / 16),
                                    static_cast<unsigned>((m + rows - 1) / rows));
                    const auto* input = static_cast<const __nv_bfloat16*>(a);
                    auto* output = static_cast<__nv_bfloat16*>(c);
                    if (m <= 8) {
                        nvfp4_mma<1><<<grid, 256, 0, stream>>>(input, weight, output, m, n, k);
                    } else if (wide) {
                        nvfp4_mma<4><<<grid, 256, 0, stream>>>(input, weight, output, m, n, k);
                    } else {
                        nvfp4_mma<2><<<grid, 256, 0, stream>>>(input, weight, output, m, n, k);
                    }
                    return check_kernel_launch();
                }
            }
            return launch_gemm_quantized_typed<__nv_bfloat16>(
                weight, a, c, bias, has_bias, m, n, k, alpha, beta, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_embedding_lookup_quantized(const WeightDesc& weight,
                                               const uint32_t* token_ids,
                                               void* out,
                                               uint32_t out_dtype,
                                               uint64_t tokens,
                                               uint64_t hidden,
                                               cudaStream_t stream) {
    if (tokens == 0 || hidden == 0) {
        return KESTREL_OK;
    }
    uint32_t native_elements = 0;
    const bool native = native_quant_block_info(weight.kind, &native_elements,
                                                nullptr);
    if (native && (hidden % native_elements) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (weight.kind == KESTREL_QUANT_NVFP4) {
        if ((hidden % 16) != 0 || weight.qdata == nullptr ||
            weight.scales == nullptr ||
            !std::isfinite(weight.global_scale) ||
            weight.global_scale <= 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!native && weight.kind != KESTREL_QUANT_NONE &&
        weight.kind != KESTREL_QUANT_BLOCK_SCALED &&
        weight.kind != KESTREL_QUANT_PER_CHANNEL &&
        weight.kind != KESTREL_QUANT_NVFP4) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const size_t total = static_cast<size_t>(tokens * hidden);
    const unsigned blocks = grid_stride_blocks(total);
    switch (out_dtype) {
        case KESTREL_DTYPE_F32:
            embedding_lookup_quant_kernel<float><<<blocks, 256, 0, stream>>>(
                token_ids, weight, static_cast<float*>(out), tokens, hidden);
            break;
        case KESTREL_DTYPE_F16:
            embedding_lookup_quant_kernel<__half><<<blocks, 256, 0, stream>>>(
                token_ids, weight, static_cast<__half*>(out), tokens, hidden);
            break;
        case KESTREL_DTYPE_BF16:
            embedding_lookup_quant_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(token_ids, weight,
                                             static_cast<__nv_bfloat16*>(out),
                                             tokens, hidden);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia
