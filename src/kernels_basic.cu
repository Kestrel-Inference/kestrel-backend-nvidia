#include "kernels.h"

#include "kernels_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace kestrel_nvidia {

namespace {

template <typename T>
__global__ void convert_to_f32_kernel(const T* __restrict__ src,
                                      float* __restrict__ dst,
                                      size_t count) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = to_float(src[i]);
    }
}

template <typename T>
__global__ void convert_from_f32_kernel(const float* __restrict__ src,
                                        T* __restrict__ dst,
                                        size_t count) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        store_float(dst + i, src[i]);
    }
}

template <typename T>
__global__ void embedding_lookup_kernel(const uint32_t* __restrict__ token_ids,
                                        const float* __restrict__ weight,
                                        T* __restrict__ out,
                                        size_t total,
                                        uint64_t hidden) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const size_t row = index / static_cast<size_t>(hidden);
        const size_t col = index % static_cast<size_t>(hidden);
        const uint32_t token = token_ids[row];
        store_float(out + index,
                    weight[static_cast<size_t>(token) * hidden + col]);
    }
}

template <typename T>
__global__ void rms_norm_kernel(const T* __restrict__ input,
                                const T* __restrict__ weight,
                                T* __restrict__ out,
                                uint64_t rows,
                                uint64_t hidden,
                                float eps) {
    __shared__ double reduction[256];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = (blockDim.x + 31u) >> 5;
    const double hidden_f = static_cast<double>(hidden);
    const double eps_f = static_cast<double>(eps);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t base = static_cast<size_t>(row * hidden);
        double sum = 0.0;
        for (uint64_t col = tid; col < hidden; col += blockDim.x) {
            const double value = static_cast<double>(to_float(input[base + col]));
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
            const double value = static_cast<double>(to_float(input[base + col]));
            const double gamma =
                static_cast<double>(to_float(weight[static_cast<size_t>(col)]));
            store_float(out + base + col,
                        static_cast<float>(value * inv_scale * gamma));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float warp_reduce_sum_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

/* Vectorized warp-per-row RMSNorm for hidden widths matching 32 lanes of
 * VEC elements (128/256 for BF16/F16). Accumulates in FP32 (the standard
 * attention norm precision) and keeps the row data in registers so each
 * element is read and written exactly once. */
template <typename T, int VEC>
__global__ __launch_bounds__(256, 4) void rms_norm_warp_vec_kernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    T* __restrict__ out,
    uint64_t rows,
    float eps) {
    constexpr uint64_t kHidden = 32u * static_cast<uint64_t>(VEC);
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = blockDim.x >> 5;
    float gamma[VEC];
    load_vec_as_float<T, VEC>(weight + static_cast<size_t>(lane) * VEC,
                              gamma);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * warps;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         row < rows; row += stride) {
        const size_t base =
            static_cast<size_t>(row * kHidden) + static_cast<size_t>(lane) * VEC;
        float x[VEC];
        load_vec_as_float<T, VEC>(input + base, x);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
            sum = fmaf(x[i], x[i], sum);
        }
        sum = warp_reduce_sum_f32(sum);
        float inv_local = 0.0f;
        if (lane == 0) {
            inv_local = 1.0f / sqrtf(sum * kInvHidden + eps);
        }
        const float inv_scale = __shfl_sync(0xFFFFFFFFu, inv_local, 0);
        alignas(16) T tmp[VEC];
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
            store_float(tmp + i, x[i] * inv_scale * gamma[i]);
        }
        if constexpr (sizeof(T) * VEC == 16) {
            *reinterpret_cast<uint4*>(out + base) =
                *reinterpret_cast<const uint4*>(tmp);
        } else if constexpr (sizeof(T) * VEC == 8) {
            *reinterpret_cast<uint2*>(out + base) =
                *reinterpret_cast<const uint2*>(tmp);
        } else {
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                out[base + i] = tmp[i];
            }
        }
    }
}

/* Generic warp-per-row FP32 RMSNorm for small hidden widths (<= 256). Each
 * warp owns a row and processes at most eight 32-lane groups without shared
 * memory barriers. */
template <typename T>
__global__ __launch_bounds__(256, 4) void rms_norm_warp_small_kernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    T* __restrict__ out,
    uint64_t rows,
    uint64_t hidden,
    float eps) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned groups = static_cast<unsigned>((hidden + 31u) >> 5);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * warps;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         row < rows; row += stride) {
        const size_t base = static_cast<size_t>(row * hidden);
        float values[8];
        float total = 0.0f;
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const uint64_t col = static_cast<uint64_t>(g) * 32u + lane;
            float sum = 0.0f;
            float value = 0.0f;
            if (g < groups && col < hidden) {
                value = to_float(input[base + col]);
                sum = value * value;
            }
            values[g] = value;
            sum = warp_reduce_sum_f32(sum);
            if (lane == 0) {
                total += sum;
            }
        }
        float inv_local = 0.0f;
        if (lane == 0) {
            inv_local =
                1.0f / sqrtf(total / static_cast<float>(hidden) + eps);
        }
        inv_local = __shfl_sync(0xFFFFFFFFu, inv_local, 0);
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const uint64_t col = static_cast<uint64_t>(g) * 32u + lane;
            if (g < groups && col < hidden) {
                const float gamma = to_float(weight[static_cast<size_t>(col)]);
                store_float(out + base + col, values[g] * inv_local * gamma);
            }
        }
    }
}

template <typename T>
__global__ void add_kernel(const T* __restrict__ a,
                           const T* __restrict__ b,
                           T* __restrict__ out,
                           size_t count) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        store_float(out + i, to_float(a[i]) + to_float(b[i]));
    }
}

template <typename T>
__global__ void silu_and_mul_kernel(const T* __restrict__ input,
                                    T* __restrict__ out,
                                    size_t total,
                                    uint64_t width) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t input_width = static_cast<size_t>(width) * 2;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const size_t row = index / static_cast<size_t>(width);
        const size_t col = index % static_cast<size_t>(width);
        const size_t base = row * input_width;
        const float gate = to_float(input[base + col]);
        const float up =
            to_float(input[base + static_cast<size_t>(width) + col]);
        const float silu = gate / (1.0f + expf(-gate));
        store_float(out + index, silu * up);
    }
}

template <typename T>
__device__ __forceinline__ float sigmoid_mul_fast_f32(float g) {
    return 1.0f / (1.0f + expf(-g));
}

template <typename T>
__global__ void sigmoid_mul_kernel(const T* __restrict__ value,
                                   const T* __restrict__ gate,
                                   T* __restrict__ out,
                                   size_t count) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const float v = to_float(value[i]);
        const float g = to_float(gate[i]);
        store_float(out + i, v * sigmoid_mul_fast_f32<T>(g));
    }
}

template <typename T>
__device__ __forceinline__ void set_vec8(T* __restrict__ dst, const float values[8]) {
    alignas(16) T tmp[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        store_float(tmp + i, values[i]);
    }
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
}

template <typename T>
__global__ void sigmoid_mul_vec8_kernel(const T* __restrict__ value,
                                        const T* __restrict__ gate,
                                        T* __restrict__ out,
                                        size_t count) {
    constexpr int kVec = 8;
    const size_t vectors = count / kVec;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t index = tid; index < vectors; index += stride) {
        const size_t base = index * kVec;
        alignas(16) float v[kVec];
        alignas(16) float g[kVec];
        load_vec_as_float<T, kVec>(value + base, v);
        load_vec_as_float<T, kVec>(gate + base, g);
        float result[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
            result[i] = v[i] * sigmoid_mul_fast_f32<T>(g[i]);
        }
        set_vec8<T>(out + base, result);
    }
    const size_t tail = vectors * kVec;
    for (size_t index = tail + tid; index < count; index += stride) {
        store_float(out + index, to_float(value[index]) *
                                      sigmoid_mul_fast_f32<T>(to_float(gate[index])));
    }
}

__global__ void sigmoid_mul_f32_vec4_kernel(const float* __restrict__ value,
                                            const float* __restrict__ gate,
                                            float* __restrict__ out,
                                            size_t count) {
    constexpr int kVec = 4;
    const size_t vectors = count / kVec;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t index = tid; index < vectors; index += stride) {
        const size_t base = index * kVec;
        const float4 v = *reinterpret_cast<const float4*>(value + base);
        const float4 g = *reinterpret_cast<const float4*>(gate + base);
        const float4 r{
            v.x / (1.0f + expf(-g.x)),
            v.y / (1.0f + expf(-g.y)),
            v.z / (1.0f + expf(-g.z)),
            v.w / (1.0f + expf(-g.w))};
        *reinterpret_cast<float4*>(out + base) = r;
    }
    const size_t tail = vectors * kVec;
    for (size_t index = tail + tid; index < count; index += stride) {
        out[index] = value[index] / (1.0f + expf(-gate[index]));
    }
}

template <typename T>
__global__ void rope_kernel(T* __restrict__ data,
                            uint64_t heads,
                            uint64_t head_dim,
                            uint64_t rotary_dim,
                            const float* __restrict__ cache,
                            const uint32_t* __restrict__ positions,
                            uint64_t tokens,
                            int interleaved,
                            size_t total_pairs) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const uint64_t half = rotary_dim / 2;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total_pairs; index += stride) {
        const uint64_t pair = static_cast<uint64_t>(index) % half;
        const uint64_t tmp = static_cast<uint64_t>(index) / half;
        const uint64_t head = tmp % heads;
        const uint64_t token = tmp / heads;
        const uint64_t position = positions[token];
        const size_t cache_base = static_cast<size_t>(position * rotary_dim);
        const double cos_value = static_cast<double>(cache[cache_base + pair]);
        const double sin_value =
            static_cast<double>(cache[cache_base + half + pair]);
        const uint64_t first =
            interleaved != 0 ? (pair * 2) : pair;
        const uint64_t second =
            interleaved != 0 ? (pair * 2 + 1) : (pair + half);
        const size_t base =
            static_cast<size_t>((token * heads + head) * head_dim);
        const size_t first_index = base + static_cast<size_t>(first);
        const size_t second_index = base + static_cast<size_t>(second);
        const double x1 = static_cast<double>(to_float(data[first_index]));
        const double x2 = static_cast<double>(to_float(data[second_index]));
        const double y1 = x1 * cos_value - x2 * sin_value;
        const double y2 = x2 * cos_value + x1 * sin_value;
        store_float(data + first_index, static_cast<float>(y1));
        store_float(data + second_index, static_cast<float>(y2));
    }
}

template <typename T>
__global__ void rope_qk_kernel(T* __restrict__ q, uint64_t q_heads,
                               T* __restrict__ k, uint64_t k_heads,
                               uint64_t head_dim, uint64_t rotary_dim,
                               const float* __restrict__ cache,
                               const uint32_t* __restrict__ positions,
                               uint64_t tokens, int interleaved,
                               uint64_t q_pairs, uint64_t k_pairs) {
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const uint64_t half = rotary_dim / 2;
    const size_t total = static_cast<size_t>(q_pairs + k_pairs);
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const bool is_q = index < static_cast<size_t>(q_pairs);
        const size_t local = is_q ? index : index - static_cast<size_t>(q_pairs);
        const uint64_t heads = is_q ? q_heads : k_heads;
        T* data = is_q ? q : k;
        const uint64_t pair = static_cast<uint64_t>(local) % half;
        const uint64_t tmp = static_cast<uint64_t>(local) / half;
        const uint64_t head = tmp % heads;
        const uint64_t token = tmp / heads;
        const uint64_t position = positions[token];
        const size_t cache_base = static_cast<size_t>(position * rotary_dim);
        const float cos_value = cache[cache_base + pair];
        const float sin_value = cache[cache_base + half + pair];
        const uint64_t first = interleaved != 0 ? (pair * 2) : pair;
        const uint64_t second =
            interleaved != 0 ? (pair * 2 + 1) : (pair + half);
        const size_t base =
            static_cast<size_t>((token * heads + head) * head_dim);
        const size_t first_index = base + static_cast<size_t>(first);
        const size_t second_index = base + static_cast<size_t>(second);
        const float x1 = to_float(data[first_index]);
        const float x2 = to_float(data[second_index]);
        const float y1 = x1 * cos_value - x2 * sin_value;
        const float y2 = x2 * cos_value + x1 * sin_value;
        store_float(data + first_index, y1);
        store_float(data + second_index, y2);
    }
}

template <typename T>
__global__ void kv_cache_write_kernel(const T* __restrict__ k,
                                      const T* __restrict__ v,
                                      T* __restrict__ k_cache,
                                      T* __restrict__ v_cache,
                                      const int32_t* __restrict__ slot_mapping,
                                      uint64_t stride_per_token,
                                      size_t total) {
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += grid_stride) {
        const size_t token = index / static_cast<size_t>(stride_per_token);
        const size_t elem = index % static_cast<size_t>(stride_per_token);
        const int32_t slot = slot_mapping[token];
        if (slot < 0) {
            continue;
        }
        const size_t dst =
            static_cast<size_t>(slot) * static_cast<size_t>(stride_per_token) + elem;
        k_cache[dst] = k[index];
        v_cache[dst] = v[index];
    }
}

constexpr int kGemvWarps = 8;
constexpr uint64_t kGemvMaxSharedK = 8192;

/* Decode / single-row GEMV: one warp per output row, weight rows are
 * contiguous so lanes stream them with float4 loads while the activation row
 * is cached once per block in shared memory. */
template <typename T>
__global__ void gemm_gemv_kernel(const T* __restrict__ a,
                                 const float* __restrict__ weight,
                                 T* __restrict__ c,
                                 const T* __restrict__ bias,
                                 int has_bias,
                                 uint64_t n,
                                 uint64_t k,
                                 float alpha,
                                 float beta,
                                 int use_shared) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* shared_x = reinterpret_cast<float*>(smem_raw);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (use_shared != 0) {
        for (uint64_t col = tid; col < k; col += blockDim.x) {
            shared_x[col] = to_float(a[col]);
        }
        __syncthreads();
    }
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kGemvWarps + warp;
    if (row >= n) {
        return;
    }
    const float* w = weight + row * k;
    float sum = 0.0f;
    if (use_shared != 0) {
        if ((reinterpret_cast<uintptr_t>(w) & 15u) == 0) {
            const uint64_t vec_cols = k & ~static_cast<uint64_t>(3);
            const float4* w4 = reinterpret_cast<const float4*>(w);
            const float4* x4 = reinterpret_cast<const float4*>(shared_x);
            for (uint64_t col = static_cast<uint64_t>(lane) * 4; col < vec_cols;
                 col += 128) {
                const float4 wv = w4[col >> 2];
                const float4 xv = x4[col >> 2];
                sum = fmaf(wv.x, xv.x, sum);
                sum = fmaf(wv.y, xv.y, sum);
                sum = fmaf(wv.z, xv.z, sum);
                sum = fmaf(wv.w, xv.w, sum);
            }
            for (uint64_t col = vec_cols + lane; col < k; col += 32) {
                sum = fmaf(w[col], shared_x[col], sum);
            }
        } else {
            for (uint64_t col = lane; col < k; col += 32) {
                sum = fmaf(w[col], shared_x[col], sum);
            }
        }
    } else {
        for (uint64_t col = lane; col < k; col += 32) {
            sum = fmaf(w[col], to_float(a[col]), sum);
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        double value = static_cast<double>(alpha) * static_cast<double>(sum);
        if (beta != 0.0f) {
            value += static_cast<double>(beta) *
                     static_cast<double>(to_float(c[row]));
        }
        if (has_bias != 0) {
            value += static_cast<double>(to_float(bias[row]));
        }
        store_float(c + row, static_cast<float>(value));
    }
}

constexpr int kGemmTileK = 32;
constexpr int kGemmPad = 4;

/* Prefill / multi-row tiled GEMM with register blocking (RowsPerThread x
 * ColsPerThread outputs per thread, 256 threads, TileM x TileN block tile,
 * 32-deep K stage). Weight and activation tiles are staged transposed in
 * padded shared memory so the inner loop issues vector loads and
 * outer-product FMAs. */
template <typename T, int TileM, int TileN, int RowsPerThread,
          int ColsPerThread, int BlockThreads>
__global__ void gemm_tiled_kernel(const T* __restrict__ a,
                                  const float* __restrict__ weight,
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
    __shared__ __align__(16) float a_tile[kGemmTileK][TileM + kGemmPad];
    __shared__ __align__(16) float w_tile[kGemmTileK][TileN + kGemmPad];
    const unsigned tid = threadIdx.x;
    const unsigned row_thread = tid / kThreadCols;
    const unsigned col_thread = tid % kThreadCols;
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * TileM;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * TileN;
    const unsigned r_base = row_thread * RowsPerThread;
    const unsigned c_base = col_thread * ColsPerThread;
    float acc[RowsPerThread][ColsPerThread];
#pragma unroll
    for (int i = 0; i < RowsPerThread; ++i) {
#pragma unroll
        for (int j = 0; j < ColsPerThread; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    for (uint64_t k0 = 0; k0 < k; k0 += kGemmTileK) {
        for (unsigned idx = tid; idx < TileM * kGemmTileK;
             idx += BlockThreads) {
            const unsigned r = idx / kGemmTileK;
            const unsigned kk = idx % kGemmTileK;
            const uint64_t gm = m0 + r;
            const uint64_t gk = k0 + kk;
            float value = 0.0f;
            if (gm < m && gk < k) {
                value = to_float(a[gm * k + gk]);
            }
            a_tile[kk][r] = value;
        }
        for (unsigned idx = tid; idx < TileN * kGemmTileK;
             idx += BlockThreads) {
            const unsigned col = idx / kGemmTileK;
            const unsigned kk = idx % kGemmTileK;
            const uint64_t gn = n0 + col;
            const uint64_t gk = k0 + kk;
            float value = 0.0f;
            if (gn < n && gk < k) {
                value = weight[gn * k + gk];
            }
            w_tile[kk][col] = value;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kGemmTileK; ++kk) {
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
                const float av[4] = {packed.x, packed.y, packed.z, packed.w};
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
            double value =
                static_cast<double>(alpha) * static_cast<double>(acc[i][j]);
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

template <typename T>
__global__ void gemm_fallback_kernel(const T* __restrict__ a,
                                     const float* __restrict__ weight,
                                     T* __restrict__ c,
                                     const T* __restrict__ bias,
                                     int has_bias,
                                     uint64_t m,
                                     uint64_t n,
                                     uint64_t k,
                                     float alpha,
                                     float beta,
                                     size_t total) {
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += grid_stride) {
        const uint64_t row = static_cast<uint64_t>(index) / n;
        const uint64_t col = static_cast<uint64_t>(index) % n;
        const size_t a_base = static_cast<size_t>(row * k);
        const size_t w_base = static_cast<size_t>(col * k);
        float sum = 0.0f;
        for (uint64_t kk = 0; kk < k; ++kk) {
            sum = fmaf(to_float(a[a_base + kk]), weight[w_base + kk], sum);
        }
        double value = static_cast<double>(alpha) * static_cast<double>(sum);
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

template <typename T>
__global__ void argmax_kernel(const T* __restrict__ logits,
                              uint32_t* __restrict__ out_indices,
                              float* __restrict__ out_values,
                              int has_values,
                              uint64_t rows,
                              uint64_t vocab) {
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows;
         row += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const size_t base = static_cast<size_t>(row * vocab);
        uint32_t best_index = 0;
        float best_value = -INFINITY;
        bool found = false;
        for (uint64_t col = 0; col < vocab; ++col) {
            const float value = to_float(logits[base + col]);
            if (isnan(value)) {
                continue;
            }
            if (!found || value > best_value) {
                best_value = value;
                best_index = static_cast<uint32_t>(col);
                found = true;
            }
        }
        if (!found) {
            best_index = 0;
            best_value = NAN;
        }
        out_indices[row] = best_index;
        if (has_values != 0) {
            out_values[row] = best_value;
        }
    }
}


constexpr int kDenseM8NCols = 16;
constexpr int kDenseM8Rows = 8;
constexpr int kDenseM8BlockK = 128;
constexpr int kDenseM8Pad = 1;
constexpr int kDenseM8Threads = 128;

/* Small-M/small-N dense GEMM for latency-bound context-head scoring:
 * out[m, n] = sum_k a[m, k] * weight[n, k] with FP32 accumulation in
 * increasing k order, matching gemm_tiled_kernel bit-for-bit. One 128-thread
 * block owns up to 8 rows x 16 output columns and walks K in 128-wide tiles;
 * weight uses float4 loads and input uses 16-byte vector loads. */
template <typename T>
__global__ __launch_bounds__(kDenseM8Threads) void gemm_dense_m8_smalln_kernel(
    const T* __restrict__ a,
    const float* __restrict__ weight,
    T* __restrict__ out,
    uint64_t m,
    uint64_t n,
    uint64_t k) {
    __shared__ __align__(16) float w_s[kDenseM8NCols][kDenseM8BlockK + kDenseM8Pad];
    __shared__ __align__(16) float a_s[kDenseM8Rows][kDenseM8BlockK + kDenseM8Pad];
    const unsigned tid = threadIdx.x;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * kDenseM8NCols;
    const bool w_vec =
        ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) && ((k & 3u) == 0u);
    const bool a_vec =
        ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u) && ((k & 7u) == 0u);
    const unsigned col_local = tid & 15u;
    const unsigned row_local = tid >> 4u;
    const uint64_t gcol = n0 + col_local;
    const bool active = row_local < m && gcol < n;
    float acc = 0.0f;
    for (uint64_t k0 = 0; k0 < k; k0 += kDenseM8BlockK) {
        for (unsigned task = tid;
             task < static_cast<unsigned>(kDenseM8NCols * (kDenseM8BlockK / 4));
             task += kDenseM8Threads) {
            const unsigned c = task >> 5u;
            const unsigned kk = (task & 31u) << 2u;
            const uint64_t gc = n0 + c;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (gc < n) {
                const float* row = weight + gc * k;
                const uint64_t gk = k0 + kk;
                if (w_vec && gk + 4u <= k) {
                    const float4 packed =
                        *reinterpret_cast<const float4*>(row + gk);
                    v0 = packed.x;
                    v1 = packed.y;
                    v2 = packed.z;
                    v3 = packed.w;
                } else {
                    if (gk < k) v0 = row[gk];
                    if (gk + 1u < k) v1 = row[gk + 1u];
                    if (gk + 2u < k) v2 = row[gk + 2u];
                    if (gk + 3u < k) v3 = row[gk + 3u];
                }
            }
            w_s[c][kk] = v0;
            w_s[c][kk + 1u] = v1;
            w_s[c][kk + 2u] = v2;
            w_s[c][kk + 3u] = v3;
        }
        {
            const unsigned r = tid >> 4u;
            const unsigned kk = (tid & 15u) << 3u;
            const uint64_t gk = k0 + kk;
            if (r < m && gk < k) {
                const T* row = a + static_cast<uint64_t>(r) * k + gk;
                float vals[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                                 0.0f, 0.0f, 0.0f, 0.0f};
                if (a_vec && gk + 8u <= k) {
                    const uint4 packed = *reinterpret_cast<const uint4*>(row);
                    alignas(16) T tmp[8];
                    memcpy(tmp, &packed, sizeof(tmp));
#pragma unroll
                    for (int i = 0; i < 8; ++i) vals[i] = to_float(tmp[i]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (gk + static_cast<unsigned>(i) < k) {
                            vals[i] = to_float(row[i]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) a_s[r][kk + i] = vals[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) a_s[r][kk + i] = 0.0f;
            }
        }
        __syncthreads();
        if (active) {
#pragma unroll 8
            for (int kk = 0; kk < kDenseM8BlockK; ++kk) {
                acc = fmaf(a_s[row_local][kk], w_s[col_local][kk], acc);
            }
        }
        __syncthreads();
    }
    if (active) {
        store_float(out + static_cast<uint64_t>(row_local) * n + gcol, acc);
    }
}

GemmTileShape choose_gemm_dense_tile(uint64_t m,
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
    if (n <= 1024 && m >= 256 &&
        gemm_tile_fits_device(gemm_tile_blocks(m, n, 64, 128), sm_count)) {
        return kGemmTile64x128;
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
KestrelStatus launch_gemm_tiled(const void* a,
                               const float* weight,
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
    const uint64_t m_tiles = (m + TileM - 1) / TileM;
    if (n_tiles == 0 || n_tiles > 0x7FFFFFFFu || m_tiles > 65535u) {
        const size_t total = static_cast<size_t>(m * n);
        const unsigned blocks = grid_stride_blocks(total);
        gemm_fallback_kernel<T><<<blocks, 256, 0, stream>>>(
            static_cast<const T*>(a), weight, static_cast<T*>(c),
            static_cast<const T*>(bias), has_bias, m, n, k, alpha, beta,
            total);
        return check_kernel_launch();
    }
    const dim3 grid(static_cast<unsigned>(n_tiles),
                    static_cast<unsigned>(m_tiles));
    gemm_tiled_kernel<T, TileM, TileN, RowsPerThread, ColsPerThread,
                      BlockThreads><<<grid, BlockThreads, 0, stream>>>(
        static_cast<const T*>(a), weight, static_cast<T*>(c),
        static_cast<const T*>(bias), has_bias, m, n, k, alpha, beta);
    return check_kernel_launch();
}

template <typename T>
KestrelStatus launch_gemm_tiled_typed(const void* a,
                                     const float* weight,
                                     void* c,
                                     const void* bias,
                                     int has_bias,
                                     uint64_t m,
                                     uint64_t n,
                                     uint64_t k,
                                     float alpha,
                                     float beta,
                                     cudaStream_t stream) {
    switch (choose_gemm_dense_tile(m, n, k)) {
        case kGemmTile16x64:
            return launch_gemm_tiled<T, 16, 64, 4, 2, 128>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile32x64:
            return launch_gemm_tiled<T, 32, 64, 4, 4, 128>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile64x64:
            return launch_gemm_tiled<T, 64, 64, 4, 4, 256>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile64x128:
            return launch_gemm_tiled<T, 64, 128, 8, 4, 256>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile128x64:
            return launch_gemm_tiled<T, 128, 64, 8, 4, 256>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case kGemmTile128x128:
            return launch_gemm_tiled<T, 128, 128, 8, 4, 512>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
    }
    return KESTREL_ERR_UNSUPPORTED;
}

template <typename T>
KestrelStatus launch_kernel_by_type_convert_to_f32(const void* src,
                                                  float* dst,
                                                  uint64_t count,
                                                  cudaStream_t stream) {
    const auto* ptr = static_cast<const T*>(src);
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(count));
    convert_to_f32_kernel<T><<<blocks, 256, 0, stream>>>(
        ptr, dst, static_cast<size_t>(count));
    return check_kernel_launch();
}

}  // namespace

KestrelStatus launch_convert_to_f32(const void* src,
                                   uint32_t src_dtype,
                                   float* dst,
                                   uint64_t count,
                                   cudaStream_t stream) {
    if (count == 0) {
        return KESTREL_OK;
    }
    switch (src_dtype) {
        case KESTREL_DTYPE_F32:
            return launch_kernel_by_type_convert_to_f32<float>(src, dst, count,
                                                               stream);
        case KESTREL_DTYPE_F16:
            return launch_kernel_by_type_convert_to_f32<__half>(src, dst, count,
                                                                stream);
        case KESTREL_DTYPE_BF16:
            return launch_kernel_by_type_convert_to_f32<__nv_bfloat16>(
                src, dst, count, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_convert_from_f32(const float* src,
                                     uint32_t dst_dtype,
                                     void* dst,
                                     uint64_t count,
                                     cudaStream_t stream) {
    if (count == 0) {
        return KESTREL_OK;
    }
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(count));
    switch (dst_dtype) {
        case KESTREL_DTYPE_F32: {
            auto* ptr = static_cast<float*>(dst);
            // F32 conversion is a plain copy.
            cudaError_t error = cudaMemcpyAsync(
                ptr, src, static_cast<size_t>(count) * sizeof(float),
                cudaMemcpyDeviceToDevice, stream);
            return cuda_to_status(error);
        }
        case KESTREL_DTYPE_F16: {
            auto* ptr = static_cast<__half*>(dst);
            convert_from_f32_kernel<__half><<<blocks, 256, 0, stream>>>(
                src, ptr, static_cast<size_t>(count));
            return check_kernel_launch();
        }
        case KESTREL_DTYPE_BF16: {
            auto* ptr = static_cast<__nv_bfloat16*>(dst);
            convert_from_f32_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                src, ptr, static_cast<size_t>(count));
            return check_kernel_launch();
        }
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_embedding_lookup(const uint32_t* token_ids,
                                     const float* weight,
                                     void* out,
                                     uint32_t dtype,
                                     uint64_t tokens,
                                     uint64_t hidden,
                                     uint64_t vocab,
                                     cudaStream_t stream) {
    (void)vocab;
    if (tokens == 0 || hidden == 0) {
        return KESTREL_OK;
    }
    const size_t total = static_cast<size_t>(tokens * hidden);
    const unsigned blocks = grid_stride_blocks(total);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            embedding_lookup_kernel<float><<<blocks, 256, 0, stream>>>(
                token_ids, weight, static_cast<float*>(out), total, hidden);
            break;
        case KESTREL_DTYPE_F16:
            embedding_lookup_kernel<__half><<<blocks, 256, 0, stream>>>(
                token_ids, weight, static_cast<__half*>(out), total, hidden);
            break;
        case KESTREL_DTYPE_BF16:
            embedding_lookup_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                token_ids, weight, static_cast<__nv_bfloat16*>(out), total,
                hidden);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

/* Block-per-row vectorized RMSNorm for wide hidden sizes that fit one
 * 256-thread block with VEC elements per thread. Keeps row values in
 * registers so each element is loaded and stored once, accumulates the
 * reduction in FP32, and folds the per-thread gamma into the write. */
template <typename T, int VEC>
__global__ __launch_bounds__(256, 2) void rms_norm_block_vec_kernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    T* __restrict__ out,
    uint64_t rows,
    uint64_t hidden,
    float eps) {
    constexpr unsigned kThreads = 256u;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    __shared__ float warp_sums[8];
    float gamma[VEC];
    const uint64_t col0 = static_cast<uint64_t>(tid) * VEC;
    if (col0 + VEC <= hidden) {
        load_vec_as_float<T, VEC>(weight + col0, gamma);
    } else {
#pragma unroll
        for (int i = 0; i < VEC; ++i) gamma[i] = 0.0f;
    }
    const float inv_hidden = hidden > 0 ? 1.0f / static_cast<float>(hidden) : 0.0f;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t base = static_cast<size_t>(row * hidden);
        float x[VEC];
        float sum = 0.0f;
        if (col0 + VEC <= hidden) {
            load_vec_as_float<T, VEC>(input + base + col0, x);
#pragma unroll
            for (int i = 0; i < VEC; ++i) sum = fmaf(x[i], x[i], sum);
        } else {
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                x[i] = (col0 + i < hidden) ? to_float(input[base + col0 + i]) : 0.0f;
                sum = fmaf(x[i], x[i], sum);
            }
        }
        sum = warp_reduce_sum_f32(sum);
        if (lane == 0) warp_sums[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
#pragma unroll
            for (unsigned w = 0; w < kThreads / 32u; ++w) total += warp_sums[w];
            warp_sums[0] = 1.0f / sqrtf(total * inv_hidden + eps);
        }
        __syncthreads();
        const float inv_scale = warp_sums[0];
        if (col0 + VEC <= hidden) {
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                store_float(out + base + col0 + i, x[i] * inv_scale * gamma[i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                if (col0 + i < hidden) {
                    store_float(out + base + col0 + i, x[i] * inv_scale * gamma[i]);
                }
            }
        }
        __syncthreads();
    }
}

KestrelStatus launch_rms_norm(const void* input,
                             const void* weight,
                             void* out,
                             uint32_t dtype,
                             uint64_t rows,
                             uint64_t hidden,
                             float eps,
                             cudaStream_t stream) {
    if (rows == 0) {
        return KESTREL_OK;
    }
    const unsigned warp_blocks = static_cast<unsigned>(
        std::min<uint64_t>((rows + 7u) / 8u, 65535u));
    const uintptr_t align_mask =
        (dtype == KESTREL_DTYPE_BF16 ? sizeof(__nv_bfloat16) : sizeof(__half)) *
            8u - 1u;
    const bool aligned_vec =
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(out) |
          reinterpret_cast<uintptr_t>(weight)) &
         align_mask) == 0;
    if (hidden == 2048 && aligned_vec &&
        (dtype == KESTREL_DTYPE_BF16 || dtype == KESTREL_DTYPE_F16)) {
        const unsigned blocks = static_cast<unsigned>(
            rows > 65535 ? 65535 : rows);
        if (dtype == KESTREL_DTYPE_BF16) {
            rms_norm_block_vec_kernel<__nv_bfloat16, 8>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(input),
                    static_cast<const __nv_bfloat16*>(weight),
                    static_cast<__nv_bfloat16*>(out), rows, hidden, eps);
        } else {
            rms_norm_block_vec_kernel<__half, 8>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const __half*>(input),
                    static_cast<const __half*>(weight),
                    static_cast<__half*>(out), rows, hidden, eps);
        }
        return check_kernel_launch();
    }
    if (hidden <= 256) {
        if (aligned_vec && hidden == 256 &&
            (dtype == KESTREL_DTYPE_BF16 || dtype == KESTREL_DTYPE_F16)) {
            if (dtype == KESTREL_DTYPE_BF16) {
                rms_norm_warp_vec_kernel<__nv_bfloat16, 8>
                    <<<warp_blocks, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(input),
                        static_cast<const __nv_bfloat16*>(weight),
                        static_cast<__nv_bfloat16*>(out), rows, eps);
            } else {
                rms_norm_warp_vec_kernel<__half, 8>
                    <<<warp_blocks, 256, 0, stream>>>(
                        static_cast<const __half*>(input),
                        static_cast<const __half*>(weight),
                        static_cast<__half*>(out), rows, eps);
            }
            return check_kernel_launch();
        }
        if (aligned_vec && hidden == 128 &&
            (dtype == KESTREL_DTYPE_BF16 || dtype == KESTREL_DTYPE_F16)) {
            if (dtype == KESTREL_DTYPE_BF16) {
                rms_norm_warp_vec_kernel<__nv_bfloat16, 4>
                    <<<warp_blocks, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(input),
                        static_cast<const __nv_bfloat16*>(weight),
                        static_cast<__nv_bfloat16*>(out), rows, eps);
            } else {
                rms_norm_warp_vec_kernel<__half, 4>
                    <<<warp_blocks, 256, 0, stream>>>(
                        static_cast<const __half*>(input),
                        static_cast<const __half*>(weight),
                        static_cast<__half*>(out), rows, eps);
            }
            return check_kernel_launch();
        }
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                rms_norm_warp_small_kernel<float><<<warp_blocks, 256, 0, stream>>>(
                    static_cast<const float*>(input),
                    static_cast<const float*>(weight),
                    static_cast<float*>(out), rows, hidden, eps);
                break;
            case KESTREL_DTYPE_F16:
                rms_norm_warp_small_kernel<__half><<<warp_blocks, 256, 0, stream>>>(
                    static_cast<const __half*>(input),
                    static_cast<const __half*>(weight),
                    static_cast<__half*>(out), rows, hidden, eps);
                break;
            case KESTREL_DTYPE_BF16:
                rms_norm_warp_small_kernel<__nv_bfloat16>
                    <<<warp_blocks, 256, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(input),
                        static_cast<const __nv_bfloat16*>(weight),
                        static_cast<__nv_bfloat16*>(out), rows, hidden, eps);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        return check_kernel_launch();
    }
    const unsigned blocks =
        rows > 65535 ? 65535u : static_cast<unsigned>(rows);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            rms_norm_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(input),
                static_cast<const float*>(weight),
                static_cast<float*>(out), rows, hidden, eps);
            break;
        case KESTREL_DTYPE_F16:
            rms_norm_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(weight),
                static_cast<__half*>(out), rows, hidden, eps);
            break;
        case KESTREL_DTYPE_BF16:
            rms_norm_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<const __nv_bfloat16*>(weight),
                static_cast<__nv_bfloat16*>(out), rows, hidden, eps);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_add(const void* a,
                        const void* b,
                        void* out,
                        uint32_t dtype,
                        uint64_t numel,
                        cudaStream_t stream) {
    if (numel == 0) {
        return KESTREL_OK;
    }
    const size_t total = static_cast<size_t>(numel);
    const unsigned blocks = grid_stride_blocks(total);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            add_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(a), static_cast<const float*>(b),
                static_cast<float*>(out), total);
            break;
        case KESTREL_DTYPE_F16:
            add_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(a), static_cast<const __half*>(b),
                static_cast<__half*>(out), total);
            break;
        case KESTREL_DTYPE_BF16:
            add_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a),
                static_cast<const __nv_bfloat16*>(b),
                static_cast<__nv_bfloat16*>(out), total);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_silu_and_mul(const void* input,
                                 void* out,
                                 uint32_t dtype,
                                 uint64_t rows,
                                 uint64_t width,
                                 cudaStream_t stream) {
    if (rows == 0 || width == 0) {
        return KESTREL_OK;
    }
    const size_t total = static_cast<size_t>(rows * width);
    const unsigned blocks = grid_stride_blocks(total);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            silu_and_mul_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(input), static_cast<float*>(out),
                total, width);
            break;
        case KESTREL_DTYPE_F16:
            silu_and_mul_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(input), static_cast<__half*>(out),
                total, width);
            break;
        case KESTREL_DTYPE_BF16:
            silu_and_mul_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<__nv_bfloat16*>(out), total, width);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_sigmoid_mul(const void* value,
                                const void* gate,
                                void* out,
                                uint32_t dtype,
                                uint64_t numel,
                                cudaStream_t stream) {
    if (numel == 0) {
        return KESTREL_OK;
    }
    const size_t total = static_cast<size_t>(numel);
    const unsigned blocks = grid_stride_blocks(total);
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(value) |
                            reinterpret_cast<uintptr_t>(gate) |
                            reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            if (aligned8) {
                const unsigned vec_blocks = grid_stride_blocks(total / 4 + 1);
                sigmoid_mul_f32_vec4_kernel<<<vec_blocks, 256, 0, stream>>>(
                    static_cast<const float*>(value),
                    static_cast<const float*>(gate), static_cast<float*>(out),
                    total);
            } else {
                sigmoid_mul_kernel<float><<<blocks, 256, 0, stream>>>(
                    static_cast<const float*>(value),
                    static_cast<const float*>(gate), static_cast<float*>(out),
                    total);
            }
            break;
        case KESTREL_DTYPE_F16:
            if (aligned8) {
                const unsigned vec_blocks = grid_stride_blocks(total / 8 + 1);
                sigmoid_mul_vec8_kernel<__half><<<vec_blocks, 256, 0, stream>>>(
                    static_cast<const __half*>(value),
                    static_cast<const __half*>(gate), static_cast<__half*>(out),
                    total);
            } else {
                sigmoid_mul_kernel<__half><<<blocks, 256, 0, stream>>>(
                    static_cast<const __half*>(value),
                    static_cast<const __half*>(gate), static_cast<__half*>(out),
                    total);
            }
            break;
        case KESTREL_DTYPE_BF16:
            if (aligned8) {
                const unsigned vec_blocks = grid_stride_blocks(total / 8 + 1);
                sigmoid_mul_vec8_kernel<__nv_bfloat16><<<vec_blocks, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(value),
                    static_cast<const __nv_bfloat16*>(gate),
                    static_cast<__nv_bfloat16*>(out), total);
            } else {
                sigmoid_mul_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(value),
                    static_cast<const __nv_bfloat16*>(gate),
                    static_cast<__nv_bfloat16*>(out), total);
            }
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_rope(void* q,
                         uint64_t q_heads,
                         void* k,
                         uint64_t k_heads,
                         int has_k,
                         const uint32_t* positions,
                         const float* cache,
                         uint32_t dtype,
                         uint64_t tokens,
                         uint64_t head_dim,
                         uint64_t rotary_dim,
                         int interleaved,
                         cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    const uint64_t half = rotary_dim / 2;
    const uint64_t q_pairs = tokens * q_heads * half;
    const uint64_t k_pairs = tokens * k_heads * half;
    if (has_k != 0 && k != nullptr && q != nullptr &&
        (q_pairs + k_pairs) > 0 && half > 0) {
        const size_t total = static_cast<size_t>(q_pairs + k_pairs);
        const unsigned blocks = grid_stride_blocks(total);
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                rope_qk_kernel<float><<<blocks, 256, 0, stream>>>(
                    static_cast<float*>(q), q_heads, static_cast<float*>(k),
                    k_heads, head_dim, rotary_dim, cache, positions, tokens,
                    interleaved, q_pairs, k_pairs);
                break;
            case KESTREL_DTYPE_F16:
                rope_qk_kernel<__half><<<blocks, 256, 0, stream>>>(
                    static_cast<__half*>(q), q_heads, static_cast<__half*>(k),
                    k_heads, head_dim, rotary_dim, cache, positions, tokens,
                    interleaved, q_pairs, k_pairs);
                break;
            case KESTREL_DTYPE_BF16:
                rope_qk_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                    static_cast<__nv_bfloat16*>(q), q_heads,
                    static_cast<__nv_bfloat16*>(k), k_heads, head_dim,
                    rotary_dim, cache, positions, tokens, interleaved, q_pairs,
                    k_pairs);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        return check_kernel_launch();
    }
    if (q_pairs > 0) {
        const size_t total = static_cast<size_t>(q_pairs);
        const unsigned blocks = grid_stride_blocks(total);
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                rope_kernel<float><<<blocks, 256, 0, stream>>>(
                    static_cast<float*>(q), q_heads, head_dim, rotary_dim, cache,
                    positions, tokens, interleaved, total);
                break;
            case KESTREL_DTYPE_F16:
                rope_kernel<__half><<<blocks, 256, 0, stream>>>(
                    static_cast<__half*>(q), q_heads, head_dim, rotary_dim,
                    cache, positions, tokens, interleaved, total);
                break;
            case KESTREL_DTYPE_BF16:
                rope_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                    static_cast<__nv_bfloat16*>(q), q_heads, head_dim,
                    rotary_dim, cache, positions, tokens, interleaved, total);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    if (has_k != 0 && k != nullptr) {
        if (k_pairs > 0) {
            const size_t total = static_cast<size_t>(k_pairs);
            const unsigned blocks = grid_stride_blocks(total);
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    rope_kernel<float><<<blocks, 256, 0, stream>>>(
                        static_cast<float*>(k), k_heads, head_dim, rotary_dim,
                        cache, positions, tokens, interleaved, total);
                    break;
                case KESTREL_DTYPE_F16:
                    rope_kernel<__half><<<blocks, 256, 0, stream>>>(
                        static_cast<__half*>(k), k_heads, head_dim, rotary_dim,
                        cache, positions, tokens, interleaved, total);
                    break;
                case KESTREL_DTYPE_BF16:
                    rope_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                        static_cast<__nv_bfloat16*>(k), k_heads, head_dim,
                        rotary_dim, cache, positions, tokens, interleaved, total);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            return check_kernel_launch();
        }
    }
    return KESTREL_OK;
}

KestrelStatus launch_kv_cache_write(const void* k,
                                   const void* v,
                                   void* k_cache,
                                   void* v_cache,
                                   const int32_t* slot_mapping,
                                   uint32_t dtype,
                                   uint64_t num_tokens,
                                   uint64_t num_blocks,
                                   uint64_t block_size,
                                   uint64_t num_kv_heads,
                                   uint64_t head_dim,
                                   cudaStream_t stream) {
    (void)num_blocks;
    (void)block_size;
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    const uint64_t stride = num_kv_heads * head_dim;
    if (stride == 0) {
        return KESTREL_OK;
    }
    const size_t total = static_cast<size_t>(num_tokens * stride);
    const unsigned blocks = grid_stride_blocks(total);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            kv_cache_write_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(k), static_cast<const float*>(v),
                static_cast<float*>(k_cache), static_cast<float*>(v_cache),
                slot_mapping, stride, total);
            break;
        case KESTREL_DTYPE_F16:
            kv_cache_write_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(k), static_cast<const __half*>(v),
                static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
                slot_mapping, stride, total);
            break;
        case KESTREL_DTYPE_BF16:
            kv_cache_write_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k),
                static_cast<const __nv_bfloat16*>(v),
                static_cast<__nv_bfloat16*>(k_cache),
                static_cast<__nv_bfloat16*>(v_cache), slot_mapping, stride,
                total);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_gemm(const void* a,
                         const float* weight,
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
    if (dtype == KESTREL_DTYPE_BF16 && m >= 2 && m <= 8 &&
        n <= 1024 && k >= 128 && alpha == 1.0f && beta == 0.0f &&
        has_bias == 0) {
        const unsigned blocks =
            static_cast<unsigned>((n + kDenseM8NCols - 1) / kDenseM8NCols);
        gemm_dense_m8_smalln_kernel<__nv_bfloat16>
            <<<blocks, kDenseM8Threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(a), weight,
                static_cast<__nv_bfloat16*>(c), m, n, k);
        return check_kernel_launch();
    }
    if (m == 1) {
        const unsigned blocks = static_cast<unsigned>(
            (n + kGemvWarps - 1) / kGemvWarps);
        const int use_shared = k <= kGemvMaxSharedK ? 1 : 0;
        const size_t shared_bytes =
            use_shared != 0 ? static_cast<size_t>(k) * sizeof(float) : 0;
        const unsigned threads = kGemvWarps * 32;
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                gemm_gemv_kernel<float><<<blocks, threads, shared_bytes,
                                          stream>>>(
                    static_cast<const float*>(a), weight,
                    static_cast<float*>(c), static_cast<const float*>(bias),
                    has_bias, n, k, alpha, beta, use_shared);
                break;
            case KESTREL_DTYPE_F16:
                gemm_gemv_kernel<__half><<<blocks, threads, shared_bytes,
                                           stream>>>(
                    static_cast<const __half*>(a), weight,
                    static_cast<__half*>(c),
                    static_cast<const __half*>(bias), has_bias, n, k, alpha,
                    beta, use_shared);
                break;
            case KESTREL_DTYPE_BF16:
                gemm_gemv_kernel<__nv_bfloat16>
                    <<<blocks, threads, shared_bytes, stream>>>(
                        static_cast<const __nv_bfloat16*>(a), weight,
                        static_cast<__nv_bfloat16*>(c),
                        static_cast<const __nv_bfloat16*>(bias), has_bias, n,
                        k, alpha, beta, use_shared);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        return check_kernel_launch();
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_gemm_tiled_typed<float>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case KESTREL_DTYPE_F16:
            return launch_gemm_tiled_typed<__half>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        case KESTREL_DTYPE_BF16:
            return launch_gemm_tiled_typed<__nv_bfloat16>(
                a, weight, c, bias, has_bias, m, n, k, alpha, beta, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_argmax(const void* logits,
                           uint32_t dtype,
                           uint32_t* out_indices,
                           float* out_values,
                           int has_values,
                           uint64_t rows,
                           uint64_t vocab,
                           cudaStream_t stream) {
    if (rows == 0) {
        return KESTREL_OK;
    }
    const unsigned blocks =
        rows > 65535 ? 65535u : static_cast<unsigned>(rows);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            argmax_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(logits), out_indices, out_values,
                has_values, rows, vocab);
            break;
        case KESTREL_DTYPE_F16:
            argmax_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(logits), out_indices, out_values,
                has_values, rows, vocab);
            break;
        case KESTREL_DTYPE_BF16:
            argmax_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(logits), out_indices,
                out_values, has_values, rows, vocab);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia
