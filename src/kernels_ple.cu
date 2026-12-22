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

namespace {

__device__ __forceinline__ float ple_fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ple_fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t ple_pack_f16x2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t ple_load_shared_f16x2(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void ple_mma_f16_m16n8k16(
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
__device__ __forceinline__ void ple_load16_float(const T* __restrict__ src,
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

inline bool ple_device_supports_mma() {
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

/* Key + value projection GEMM for PLE embedded mode. Concatenated output
 * rows: first 8192 rows use key_weight, next 2048 rows use value_weight.
 * Tile 64 tokens x 128 output rows, BK=32 over embed_dim=2048; FP16 MMA,
 * FP32 accumulation, float outputs. */
template <typename T, int QMode>
__global__ void ple_key_value_mma_kernel(
    const T* __restrict__ embeddings,
    WeightDesc key_weight,
    WeightDesc value_weight,
    float* __restrict__ key_out,
    float* __restrict__ value_out,
    uint64_t tokens) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int BStride = 40;
    constexpr int kChannel = 8192;
    constexpr int kHidden = 2048;
    constexpr int KTotal = 2048;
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
    float acc[8][4] = {};
    const uint64_t groups = KTotal / 32;
    for (int k0 = 0; k0 < KTotal; k0 += BK) {
        if (tid < BN) {
            const uint64_t grow = n0 + static_cast<uint64_t>(tid);
            __half* dst = &s_w[tid][0];
            const bool is_value = grow >= static_cast<uint64_t>(kChannel);
            if (grow < static_cast<uint64_t>(kChannel) + static_cast<uint64_t>(kHidden)) {
                const uint64_t wrow =
                    is_value ? (grow - static_cast<uint64_t>(kChannel))
                             : grow;
                const WeightDesc& weight =
                    is_value ? value_weight : key_weight;
                if constexpr (QMode == 0) {
                    const uint8_t* row_bytes =
                        weight.qdata + wrow * (KTotal / 2);
                    const uint4 packed = *reinterpret_cast<const uint4*>(
                        row_bytes + (k0 >> 1));
                    const float scale = f16_bits_to_f32(
                        weight.scales[wrow * groups + (k0 >> 5)]);
                    const uint32_t words[4] = {packed.x, packed.y, packed.z,
                                               packed.w};
#pragma unroll
                    for (int p = 0; p < 16; ++p) {
                        const uint32_t byte =
                            (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
                        const float lo =
                            int4_nibble_to_f32(byte & 0x0Fu) * scale;
                        const float hi = int4_nibble_to_f32(byte >> 4) * scale;
                        *reinterpret_cast<uint32_t*>(dst + p * 2) =
                            ple_pack_f16x2(lo, hi);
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
                            ple_pack_f16x2(static_cast<float>(tmp[p * 2]),
                                           static_cast<float>(tmp[p * 2 + 1]));
                    }
                }
            } else {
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
                const T* src = embeddings +
                    token * static_cast<uint64_t>(KTotal) +
                    static_cast<uint64_t>(k0) + half_k * 16;
                float vals[16];
                ple_load16_float(src, vals);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<uint32_t*>(dst + j * 2) =
                        ple_pack_f16x2(vals[j * 2], vals[j * 2 + 1]);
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
            const uint32_t a0 = ple_load_shared_f16x2(&s_a[ar0][ac0]);
            const uint32_t a1 = ple_load_shared_f16x2(&s_a[ar1][ac0]);
            const uint32_t a2 = ple_load_shared_f16x2(&s_a[ar0][ac1]);
            const uint32_t a3 = ple_load_shared_f16x2(&s_a[ar1][ac1]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned wr = warp_n * 64 + nt * 8 + group;
                const uint32_t b0 =
                    ple_load_shared_f16x2(&s_w[wr][ksub + 2 * pair]);
                const uint32_t b1 =
                    ple_load_shared_f16x2(&s_w[wr][ksub + 2 * pair + 8]);
                ple_mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    const uint64_t row0 = m0 + warp_m * 16 + group;
    const uint64_t row1 = row0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const uint64_t col0 = n0 + warp_n * 64 + nt * 8 + 2 * pair;
        const uint64_t col1 = col0 + 1;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint64_t gcol = (c == 0) ? col0 : col1;
            if (gcol >= static_cast<uint64_t>(kChannel) + static_cast<uint64_t>(kHidden)) {
                continue;
            }
            const bool is_value = gcol >= static_cast<uint64_t>(kChannel);
            const uint64_t wrow =
                is_value ? (gcol - static_cast<uint64_t>(kChannel)) : gcol;
            const WeightDesc& weight = is_value ? value_weight : key_weight;
            const float scale = (QMode == 1)
                                    ? f16_bits_to_f32(weight.scales[wrow])
                                    : 1.0f;
            const float v0 = acc[nt][c] * scale;
            const float v1 = acc[nt][c + 2] * scale;
            if (row0 < tokens) {
                if (is_value) {
                    value_out[row0 * static_cast<uint64_t>(kHidden) + wrow] =
                        v0;
                } else {
                    key_out[row0 * static_cast<uint64_t>(kChannel) + wrow] =
                        v0;
                }
            }
            if (row1 < tokens) {
                if (is_value) {
                    value_out[row1 * static_cast<uint64_t>(kHidden) + wrow] =
                        v1;
                } else {
                    key_out[row1 * static_cast<uint64_t>(kChannel) + wrow] =
                        v1;
                }
            }
        }
    }
}

/* Key + value projection GEMM with two M tiles (128 tokens x 128 output
 * rows) per block so each decoded W4 weight tile is reused by 128 tokens
 * instead of 64. Arithmetic order per output matches ple_key_value_mma_kernel. */
template <typename T, int QMode>
__global__ __launch_bounds__(256, 2) void ple_key_value_mma_wide_kernel(
    const T* __restrict__ embeddings,
    WeightDesc key_weight,
    WeightDesc value_weight,
    float* __restrict__ key_out,
    float* __restrict__ value_out,
    uint64_t tokens) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int BStride = 40;
    constexpr int kChannel = 8192;
    constexpr int kHidden = 2048;
    constexpr int KTotal = 2048;
    constexpr int kMTiles = 2;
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
    float acc[kMTiles][8][4] = {};
    const uint64_t groups = KTotal / 32;
    for (int k0 = 0; k0 < KTotal; k0 += BK) {
        if (tid < BN) {
            const uint64_t grow = n0 + static_cast<uint64_t>(tid);
            __half* dst = &s_w[tid][0];
            const bool is_value = grow >= static_cast<uint64_t>(kChannel);
            if (grow < static_cast<uint64_t>(kChannel) + static_cast<uint64_t>(kHidden)) {
                const uint64_t wrow =
                    is_value ? (grow - static_cast<uint64_t>(kChannel))
                             : grow;
                const WeightDesc& weight =
                    is_value ? value_weight : key_weight;
                if constexpr (QMode == 0) {
                    const uint8_t* row_bytes =
                        weight.qdata + wrow * (KTotal / 2);
                    const uint4 packed = *reinterpret_cast<const uint4*>(
                        row_bytes + (k0 >> 1));
                    const float scale = f16_bits_to_f32(
                        weight.scales[wrow * groups + (k0 >> 5)]);
                    const uint32_t words[4] = {packed.x, packed.y, packed.z,
                                               packed.w};
#pragma unroll
                    for (int p = 0; p < 16; ++p) {
                        const uint32_t byte =
                            (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
                        const float lo =
                            int4_nibble_to_f32(byte & 0x0Fu) * scale;
                        const float hi = int4_nibble_to_f32(byte >> 4) * scale;
                        *reinterpret_cast<uint32_t*>(dst + p * 2) =
                            ple_pack_f16x2(lo, hi);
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
                            ple_pack_f16x2(static_cast<float>(tmp[p * 2]),
                                           static_cast<float>(tmp[p * 2 + 1]));
                    }
                }
            } else {
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    *reinterpret_cast<uint32_t*>(dst + p * 2) = 0u;
                }
            }
        }
        {
            const unsigned row_local = static_cast<unsigned>(tid) >> 1;
            const unsigned half_k = static_cast<unsigned>(tid) & 1u;
            const uint64_t token = m0 + row_local;
            __half* dst = &s_a[row_local][half_k * 16];
            if (token < tokens) {
                const T* src = embeddings +
                    token * static_cast<uint64_t>(KTotal) +
                    static_cast<uint64_t>(k0) + half_k * 16;
                float vals[16];
                ple_load16_float(src, vals);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<uint32_t*>(dst + j * 2) =
                        ple_pack_f16x2(vals[j * 2], vals[j * 2 + 1]);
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
            const unsigned ac0 = ksub + 2 * pair;
            const unsigned ac1 = ac0 + 8;
            uint32_t a[kMTiles][4];
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const unsigned ar0 =
                    static_cast<unsigned>(mt * 64) + warp_m * 16 + group;
                const unsigned ar1 = ar0 + 8;
                a[mt][0] = ple_load_shared_f16x2(&s_a[ar0][ac0]);
                a[mt][1] = ple_load_shared_f16x2(&s_a[ar1][ac0]);
                a[mt][2] = ple_load_shared_f16x2(&s_a[ar0][ac1]);
                a[mt][3] = ple_load_shared_f16x2(&s_a[ar1][ac1]);
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned wr = warp_n * 64 + nt * 8 + group;
                const uint32_t b0 =
                    ple_load_shared_f16x2(&s_w[wr][ksub + 2 * pair]);
                const uint32_t b1 =
                    ple_load_shared_f16x2(&s_w[wr][ksub + 2 * pair + 8]);
#pragma unroll
                for (int mt = 0; mt < kMTiles; ++mt) {
                    ple_mma_f16_m16n8k16(acc[mt][nt], a[mt][0], a[mt][1],
                                         a[mt][2], a[mt][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const uint64_t row0 =
            m0 + static_cast<uint64_t>(mt * 64) + warp_m * 16 + group;
        const uint64_t row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint64_t col0 = n0 + warp_n * 64 + nt * 8 + 2 * pair;
            const uint64_t col1 = col0 + 1;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint64_t gcol = (c == 0) ? col0 : col1;
                if (gcol >= static_cast<uint64_t>(kChannel) + static_cast<uint64_t>(kHidden)) {
                    continue;
                }
                const bool is_value = gcol >= static_cast<uint64_t>(kChannel);
                const uint64_t wrow =
                    is_value ? (gcol - static_cast<uint64_t>(kChannel)) : gcol;
                const WeightDesc& weight = is_value ? value_weight : key_weight;
                const float scale = (QMode == 1)
                                        ? f16_bits_to_f32(weight.scales[wrow])
                                        : 1.0f;
                const float v0 = acc[mt][nt][c] * scale;
                const float v1 = acc[mt][nt][c + 2] * scale;
                if (row0 < tokens) {
                    if (is_value) {
                        value_out[row0 * static_cast<uint64_t>(kHidden) + wrow] =
                            v0;
                    } else {
                        key_out[row0 * static_cast<uint64_t>(kChannel) + wrow] =
                            v0;
                    }
                }
                if (row1 < tokens) {
                    if (is_value) {
                        value_out[row1 * static_cast<uint64_t>(kHidden) + wrow] =
                            v1;
                    } else {
                        key_out[row1 * static_cast<uint64_t>(kChannel) + wrow] =
                            v1;
                    }
                }
            }
        }
    }
}

/* Fused PLE RMSNorm(q_hyper) + RMSNorm(key) + gate + RMSNorm(gated) per
 * (token, stream) group. Hidden=2048, 256 threads x 8 contiguous dims. */
template <typename T>
__global__ void ple_norm_gate_fused_kernel(
    const T* __restrict__ hyper,
    const float* __restrict__ key_in,
    const float* __restrict__ value_in,
    const T* __restrict__ norm_key,
    const T* __restrict__ norm_query,
    const T* __restrict__ norm_conv,
    float* __restrict__ gate_out,
    float* __restrict__ gated_norm_out,
    uint64_t tokens,
    float eps) {
    constexpr uint64_t kChannel = 8192;
    constexpr uint64_t kHidden = 2048;
    constexpr uint64_t kHC = 4;
    __shared__ float s_red[4][8];
    const uint64_t group = static_cast<uint64_t>(blockIdx.x);
    const uint64_t total_groups = tokens * kHC;
    if (group >= total_groups) {
        return;
    }
    const uint64_t token = group / kHC;
    const uint64_t stream = group % kHC;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint64_t dim0 = static_cast<uint64_t>(tid) * 8ull;
    const uint64_t ch_base = stream * kHidden + dim0;
    const uint64_t h_base = token * kChannel + ch_base;
    const uint64_t v_base = token * kHidden + dim0;
    float h_val[8];
    float k_val[8];
    float v_val[8];
    float nk_val[8];
    float nq_val[8];
    float nc_val[8];
    {
        const T* hp = hyper + h_base;
        const T* nkp = norm_key + ch_base;
        const T* nqp = norm_query + ch_base;
        const T* ncp = norm_conv + ch_base;
        alignas(16) T tmp[8];
        if ((reinterpret_cast<uintptr_t>(hp) & 15u) == 0u) {
            const uint4 packed = *reinterpret_cast<const uint4*>(hp);
            memcpy(tmp, &packed, 16);
        } else {
            for (int i = 0; i < 8; ++i) tmp[i] = hp[i];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h_val[i] = to_float(tmp[i]);
        }
        if ((reinterpret_cast<uintptr_t>(nkp) & 15u) == 0u) {
            const uint4 packed = *reinterpret_cast<const uint4*>(nkp);
            memcpy(tmp, &packed, 16);
        } else {
            for (int i = 0; i < 8; ++i) tmp[i] = nkp[i];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) nk_val[i] = to_float(tmp[i]);
        if ((reinterpret_cast<uintptr_t>(nqp) & 15u) == 0u) {
            const uint4 packed = *reinterpret_cast<const uint4*>(nqp);
            memcpy(tmp, &packed, 16);
        } else {
            for (int i = 0; i < 8; ++i) tmp[i] = nqp[i];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) nq_val[i] = to_float(tmp[i]);
        if ((reinterpret_cast<uintptr_t>(ncp) & 15u) == 0u) {
            const uint4 packed = *reinterpret_cast<const uint4*>(ncp);
            memcpy(tmp, &packed, 16);
        } else {
            for (int i = 0; i < 8; ++i) tmp[i] = ncp[i];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) nc_val[i] = to_float(tmp[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        k_val[i] = key_in[h_base + static_cast<uint64_t>(i)];
        v_val[i] = value_in[v_base + static_cast<uint64_t>(i)];
    }
    float hsq = 0.0f;
    float ksq = 0.0f;
    float vsq = 0.0f;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        hsq = fmaf(h_val[i], h_val[i], hsq);
        ksq = fmaf(k_val[i], k_val[i], ksq);
        vsq = fmaf(v_val[i], v_val[i], vsq);
        dot = fmaf(k_val[i] * nk_val[i], h_val[i] * nq_val[i], dot);
    }
    hsq = warp_reduce_sum(hsq);
    ksq = warp_reduce_sum(ksq);
    vsq = warp_reduce_sum(vsq);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        s_red[0][warp] = hsq;
        s_red[1][warp] = ksq;
        s_red[2][warp] = vsq;
        s_red[3][warp] = dot;
    }
    __syncthreads();
    float gate = 0.0f;
    float inv_g = 0.0f;
    if (tid == 0) {
        double htot = 0.0;
        double ktot = 0.0;
        double vtot = 0.0;
        double dtot = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            htot += static_cast<double>(s_red[0][w]);
            ktot += static_cast<double>(s_red[1][w]);
            vtot += static_cast<double>(s_red[2][w]);
            dtot += static_cast<double>(s_red[3][w]);
        }
        const double eps_d = static_cast<double>(eps);
        const double hidden_d = static_cast<double>(kHidden);
        const float inv_q = static_cast<float>(
            1.0 / sqrt(htot / hidden_d + eps_d));
        const float inv_k = static_cast<float>(
            1.0 / sqrt(ktot / hidden_d + eps_d));
        const double dot_val =
            dtot * static_cast<double>(inv_k) * static_cast<double>(inv_q);
        const double gate_raw = dot_val / sqrt(hidden_d);
        const float gate_raw_f = static_cast<float>(gate_raw);
        float gate_arg;
        if (isnan(gate_raw_f)) {
            gate_arg = gate_raw_f;
        } else if (gate_raw_f > 0.0f) {
            const float mag = fabsf(gate_raw_f) > 1e-6f
                                  ? fabsf(gate_raw_f) : 1e-6f;
            gate_arg = sqrtf(mag);
        } else if (gate_raw_f < 0.0f) {
            const float mag = fabsf(gate_raw_f) > 1e-6f
                                  ? fabsf(gate_raw_f) : 1e-6f;
            gate_arg = -sqrtf(mag);
        } else {
            gate_arg = 0.0f;
        }
        gate = ple_fast_sigmoid(gate_arg);
        const double gated_sq =
            static_cast<double>(gate) * static_cast<double>(gate) * vtot;
        inv_g = static_cast<float>(
            1.0 / sqrt(gated_sq / hidden_d + eps_d));
        s_red[0][0] = gate;
        s_red[1][0] = inv_g;
        gate_out[group] = gate;
    }
    __syncthreads();
    gate = s_red[0][0];
    inv_g = s_red[1][0];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        gated_norm_out[h_base + static_cast<uint64_t>(i)] =
            (gate * v_val[i]) * inv_g * nc_val[i];
    }
}

/* PLE causal conv (kernel 4, dilation 3, history 9) fused with the final
 * hyper + gated + silu(conv) sum and conv_state update. Parallel over tokens
 * and channels: grid.x tokens (global for device metadata, per-seq local for
 * host metadata), grid.y channel blocks (256 channels/block). */
template <typename T>
__global__ void ple_fast_conv_kernel(
    const float* __restrict__ gated_norm,
    const float* __restrict__ gate_in,
    const float* __restrict__ value_in,
    const T* __restrict__ hyper,
    const T* __restrict__ conv_weight,
    T* __restrict__ conv_state,
    T* __restrict__ out,
    SeqLaunchMetadata meta,
    uint64_t num_seqs,
    uint64_t channel) {
    constexpr uint64_t kChannel = 8192;
    constexpr uint64_t kHidden = 2048;
    constexpr uint64_t kHC = 4;
    constexpr uint64_t kHistory = 9;
    __shared__ uint64_t s_meta[5];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        uint64_t seq_start = 0;
        uint64_t seq_len = 0;
        uint64_t slot = 0;
        uint64_t pos = 0;
        uint64_t token = 0;
        if (meta.use_device == 0) {
            pos = static_cast<uint64_t>(blockIdx.x);
            token = meta.token_offset + pos;
            seq_start = meta.token_offset;
            seq_len = meta.seq_len;
            slot = meta.slot;
        } else {
            token = static_cast<uint64_t>(blockIdx.x);
            uint64_t offset = 0;
            uint64_t found = num_seqs;
            for (uint64_t s = 0; s < num_seqs; ++s) {
                const uint64_t len =
                    static_cast<uint64_t>(meta.query_lens_device[s]);
                if (token < offset + len) {
                    found = s;
                    break;
                }
                offset += len;
            }
            if (found < num_seqs) {
                seq_start = offset;
                seq_len = static_cast<uint64_t>(
                    meta.query_lens_device[found]);
                slot = static_cast<uint64_t>(
                    meta.seq_slots_device[found]);
                pos = token - offset;
            }
        }
        s_meta[0] = seq_start;
        s_meta[1] = seq_len;
        s_meta[2] = slot;
        s_meta[3] = pos;
        s_meta[4] = token;
    }
    __syncthreads();
    const uint64_t seq_start = s_meta[0];
    const uint64_t seq_len = s_meta[1];
    const uint64_t slot = s_meta[2];
    const uint64_t pos = s_meta[3];
    const uint64_t token = s_meta[4];
    if (seq_len == 0) {
        return;
    }
    const uint64_t ch = static_cast<uint64_t>(blockIdx.y) * 256ull +
                        static_cast<uint64_t>(tid);
    if (ch >= channel) {
        return;
    }
    const uint64_t dim = ch % kHidden;
    const uint64_t stream = ch / kHidden;
    const float w0 = to_float(conv_weight[ch * 4ull + 0ull]);
    const float w1 = to_float(conv_weight[ch * 4ull + 1ull]);
    const float w2 = to_float(conv_weight[ch * 4ull + 2ull]);
    const float w3 = to_float(conv_weight[ch * 4ull + 3ull]);
    float tap[3];
    if (pos >= kHistory) {
        tap[0] = gated_norm[(token - 9ull) * kChannel + ch];
        tap[1] = gated_norm[(token - 6ull) * kChannel + ch];
        tap[2] = gated_norm[(token - 3ull) * kChannel + ch];
    } else {
        const T* st = conv_state + (slot * kChannel + ch) * kHistory;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const uint64_t idx = static_cast<uint64_t>(t) * 3u;
            if (idx + pos < kHistory) {
                tap[t] = to_float(st[idx + pos]);
            } else {
                tap[t] = gated_norm[
                    (seq_start + idx + pos - kHistory) * kChannel + ch];
            }
        }
    }
    const float cur = gated_norm[token * kChannel + ch];
    float sum = fmaf(w0, tap[0], 0.0f);
    sum = fmaf(w1, tap[1], sum);
    sum = fmaf(w2, tap[2], sum);
    sum = fmaf(w3, cur, sum);
    const uint64_t out_index = token * kChannel + ch;
    const float hyper_v = to_float(hyper[out_index]);
    const float value_v = value_in[token * kHidden + dim];
    const float gate_v = gate_in[token * kHC + stream];
    store_float(out + out_index,
                hyper_v + gate_v * value_v + ple_fast_silu(sum));

}

template <typename T>
__global__ void ple_fast_conv_state_kernel(
    const float* __restrict__ gated_norm,
    T* __restrict__ conv_state,
    SeqLaunchMetadata meta,
    uint64_t channel) {
    constexpr uint64_t kChannel = 8192;
    constexpr uint64_t kHistory = 9;
    const int tid = static_cast<int>(threadIdx.x);
    uint64_t seq_start = 0;
    uint64_t seq_len = 0;
    uint64_t slot = 0;
    if (meta.use_device == 0) {
        seq_start = meta.token_offset;
        seq_len = meta.seq_len;
        slot = meta.slot;
    } else {
        const uint64_t seq = static_cast<uint64_t>(blockIdx.x);
        uint64_t offset = 0;
        for (uint64_t s = 0; s < seq; ++s) {
            offset += static_cast<uint64_t>(meta.query_lens_device[s]);
        }
        seq_start = offset;
        seq_len = static_cast<uint64_t>(meta.query_lens_device[seq]);
        slot = static_cast<uint64_t>(meta.seq_slots_device[seq]);
    }
    if (seq_len == 0) {
        return;
    }
    const uint64_t ch = static_cast<uint64_t>(blockIdx.y) * 256ull +
                        static_cast<uint64_t>(tid);
    if (ch >= channel) {
        return;
    }
    T* dst = conv_state + (slot * kChannel + ch) * kHistory;
    float finals[9];
    if (seq_len >= kHistory) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            finals[j] = gated_norm[
                (seq_start + static_cast<uint64_t>(j) + seq_len - 9) *
                    kChannel +
                ch];
        }
    } else {
        float init[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            init[j] = to_float(dst[j]);
        }
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            if (static_cast<uint64_t>(j) + seq_len < kHistory) {
                finals[j] = init[j + seq_len];
            } else {
                finals[j] = gated_norm[
                    (seq_start + static_cast<uint64_t>(j) + seq_len - 9) *
                        kChannel +
                    ch];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        store_float(dst + j, finals[j]);
    }
}

template <typename T>
__global__ void ple_emb_to_half_kernel(const T* __restrict__ src,
                                       __half* __restrict__ dst,
                                       uint64_t count) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
         i < count; i += stride) {
        dst[i] = __float2half_rn(to_float(src[i]));
    }
}

/* Small-token (<=8) PLE key+value projection using transposed FP16 MMA:
 * 16 output rows x 8 token columns per block, one warp per block, K split in
 * 32-element steps. Weight decode is prefetched one step ahead. */
template <typename T, int QMode>
__global__ void ple_key_value_small_kernel(
    const T* __restrict__ embeddings,
    WeightDesc key_weight,
    WeightDesc value_weight,
    const __half* __restrict__ emb_half,
    float* __restrict__ key_out,
    float* __restrict__ value_out,
    uint64_t tokens) {
    constexpr int kChannel = 8192;
    constexpr int kHidden = 2048;
    constexpr int KTotal = 2048;
    constexpr int kDimTile = 16;
    constexpr int kSteps = KTotal / 32;
    __shared__ __align__(16) __half s_w[kDimTile][40];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int pair = lane & 3;
    const int row_lane = lane >> 1;
    const int half_lane = lane & 1;
    const uint64_t row_base = static_cast<uint64_t>(blockIdx.x) * kDimTile;
    const uint64_t grow = row_base + static_cast<uint64_t>(row_lane);
    const bool is_value = grow >= static_cast<uint64_t>(kChannel);
    const uint64_t wrow =
        is_value ? (grow - static_cast<uint64_t>(kChannel)) : grow;
    const WeightDesc& weight_lane = is_value ? value_weight : key_weight;
    uint4 raw_cur = make_uint4(0, 0, 0, 0);
    float scale_cur = 0.0f;
    auto load_raw = [&](int step, uint4& raw, float& scale) {
        if constexpr (QMode == 0) {
            if (is_value) {
                const uint8_t* row_bytes =
                    value_weight.qdata + wrow * (KTotal / 2);
                uint2 v = *reinterpret_cast<const uint2*>(
                    row_bytes + static_cast<uint64_t>(step) * 16ull +
                    static_cast<uint64_t>(half_lane) * 8ull);
                raw = make_uint4(v.x, v.y, 0, 0);
                scale = f16_bits_to_f32(
                    value_weight.scales[wrow * (KTotal / 32) +
                                       static_cast<uint64_t>(step)]);
            } else {
                const uint8_t* row_bytes =
                    key_weight.qdata + wrow * (KTotal / 2);
                uint2 v = *reinterpret_cast<const uint2*>(
                    row_bytes + static_cast<uint64_t>(step) * 16ull +
                    static_cast<uint64_t>(half_lane) * 8ull);
                raw = make_uint4(v.x, v.y, 0, 0);
                scale = f16_bits_to_f32(
                    key_weight.scales[wrow * (KTotal / 32) +
                                     static_cast<uint64_t>(step)]);
            }
        } else {
            if (is_value) {
                const uint8_t* row_data =
                    value_weight.qdata + wrow * KTotal;
                raw = *reinterpret_cast<const uint4*>(
                    row_data + static_cast<uint64_t>(step) * 32ull +
                    static_cast<uint64_t>(half_lane) * 16ull);
            } else {
                const uint8_t* row_data =
                    key_weight.qdata + wrow * KTotal;
                raw = *reinterpret_cast<const uint4*>(
                    row_data + static_cast<uint64_t>(step) * 32ull +
                    static_cast<uint64_t>(half_lane) * 16ull);
            }
        }
    };
    auto decode_store = [&](const uint4& raw, float scale) {
        __half* dst = &s_w[row_lane][half_lane * 16];
        uint32_t pairs[8];
        if constexpr (QMode == 0) {
            const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const uint32_t word = words[wi];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (word >> (b * 8)) & 0xFFu;
                    pairs[wi * 4 + b] = ple_pack_f16x2(
                        int4_nibble_to_f32(byte & 0x0Fu) * scale,
                        int4_nibble_to_f32(byte >> 4) * scale);
                }
            }
        } else {
            alignas(16) int8_t tmp[16];
            memcpy(tmp, &raw, 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                pairs[j] = ple_pack_f16x2(static_cast<float>(tmp[2 * j]),
                                          static_cast<float>(tmp[2 * j + 1]));
            }
        }
        *reinterpret_cast<uint4*>(dst) =
            make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        *reinterpret_cast<uint4*>(dst + 8) =
            make_uint4(pairs[4], pairs[5], pairs[6], pairs[7]);
    };
    load_raw(0, raw_cur, scale_cur);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool b_valid = static_cast<uint64_t>(group) < tokens;
    for (int step = 0; step < kSteps; ++step) {
        decode_store(raw_cur, scale_cur);
        __syncwarp();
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
                &s_w[group][ac0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
                &s_w[group + 8][ac0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
                &s_w[group][ac1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
                &s_w[group + 8][ac1]);
            uint32_t b0 = 0u;
            uint32_t b1 = 0u;
            if (b_valid) {
                const uint64_t kb = static_cast<uint64_t>(step) * 32ull +
                                    static_cast<uint64_t>(ksub) +
                                    static_cast<uint64_t>(2 * pair);
                const __half* bp =
                    emb_half + static_cast<uint64_t>(group) * KTotal + kb;
                b0 = *reinterpret_cast<const uint32_t*>(bp);
                b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
            }
            ple_mma_f16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
        raw_cur = raw_next;
        scale_cur = scale_next;
    }
    const uint64_t tok0 = static_cast<uint64_t>(pair) * 2u;
    const uint64_t tok1 = tok0 + 1;
    const uint64_t row0 = row_base + static_cast<uint64_t>(group);
    const uint64_t row1 = row0 + 8;
    auto store_value = [&](uint64_t row, uint64_t tok, float v) {
        const bool val = row >= static_cast<uint64_t>(kChannel);
        const uint64_t r =
            val ? (row - static_cast<uint64_t>(kChannel)) : row;
        const WeightDesc& w = val ? value_weight : key_weight;
        if (QMode == 1) {
            v *= f16_bits_to_f32(w.scales[r]);
        }
        if (val) {
            value_out[tok * kHidden + r] = v;
        } else {
            key_out[tok * kChannel + r] = v;
        }
    };
    (void)weight_lane;
    if (tok0 < tokens) {
        store_value(row0, tok0, acc[0]);
        store_value(row1, tok0, acc[2]);
    }
    if (tok1 < tokens) {
        store_value(row0, tok1, acc[1]);
        store_value(row1, tok1, acc[3]);
    }
}

template <typename T, int QMode>
KestrelStatus launch_ple_fast_embedded_typed(
    const T* hyper,
    const T* embeddings,
    const WeightDesc& key_weight,
    const WeightDesc& value_weight,
    const T* norm_key,
    const T* norm_query,
    const T* norm_conv,
    const T* conv_weight,
    T* out,
    T* conv_state,
    const uint32_t* seq_slots,
    const uint32_t* query_lens,
    int metadata_on_device,
    uint64_t tokens,
    uint64_t hc,
    uint64_t hidden,
    uint64_t embed_dim,
    uint64_t ple_conv_kernel,
    uint64_t conv_dilation,
    uint64_t num_seqs,
    float eps,
    float* workspace,
    cudaStream_t stream) {
    if (hc != 4 || hidden != 2048 || embed_dim != 2048 ||
        ple_conv_kernel != 4 || conv_dilation != 3 || tokens == 0 ||
        tokens > 0x7FFFFFFFull) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    constexpr uint64_t kChannel = 8192;
    constexpr uint64_t kHidden = 2048;
    constexpr uint64_t kHC = 4;
    if (workspace == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    float* key_out = workspace;
    float* value_out = key_out + tokens * kChannel;
    float* gate_out = value_out + tokens * kHidden;
    float* gated_norm = gate_out + tokens * kHC;
    const uint64_t n_tiles = (kChannel + kHidden + 127ull) / 128ull;
    const uint64_t m_tiles = (tokens + 63ull) / 64ull;
    const dim3 gemm_grid(static_cast<unsigned>(n_tiles),
                         static_cast<unsigned>(m_tiles));
    __half* emb_half =
        reinterpret_cast<__half*>(gated_norm + tokens * kChannel);
    KestrelStatus status = KESTREL_OK;
    if (tokens <= 8) {
        const uint64_t half_count = tokens * kHidden;
        const unsigned half_blocks = static_cast<unsigned>(
            (half_count + 255ull) / 256ull);
        ple_emb_to_half_kernel<T><<<half_blocks, 256, 0, stream>>>(
            embeddings, emb_half, half_count);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        constexpr uint64_t kSmallTiles = (kChannel + kHidden) / 16ull;
        ple_key_value_small_kernel<T, QMode>
            <<<static_cast<unsigned>(kSmallTiles), 32, 0, stream>>>(
                embeddings, key_weight, value_weight, emb_half, key_out,
                value_out, tokens);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    } else if (tokens <= 64) {
        ple_key_value_mma_kernel<T, QMode><<<gemm_grid, 256, 0, stream>>>(
            embeddings, key_weight, value_weight, key_out, value_out, tokens);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    } else {
        const uint64_t wide_tiles = (tokens + 127ull) / 128ull;
        const dim3 wide_grid(static_cast<unsigned>(n_tiles),
                             static_cast<unsigned>(wide_tiles));
        ple_key_value_mma_wide_kernel<T, QMode>
            <<<wide_grid, 256, 0, stream>>>(
                embeddings, key_weight, value_weight, key_out, value_out,
                tokens);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    const uint64_t groups = tokens * kHC;
    ple_norm_gate_fused_kernel<T>
        <<<static_cast<unsigned>(groups), 256, 0, stream>>>(
            hyper, key_out, value_out, norm_key, norm_query, norm_conv,
            gate_out, gated_norm, tokens, eps);
    status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t channel = kChannel;
    const unsigned ch_blocks = static_cast<unsigned>((channel + 255ull) / 256ull);
    const bool device_meta = metadata_on_device != 0;
    if (device_meta) {
        if (num_seqs == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        SeqLaunchMetadata meta{};
        meta.use_device = 1;
        meta.query_lens_device = query_lens;
        meta.seq_slots_device = seq_slots;
        meta.seq_index = 0;
        const dim3 grid(static_cast<unsigned>(tokens), ch_blocks);
        ple_fast_conv_kernel<T><<<grid, 256, 0, stream>>>(
            gated_norm, gate_out, value_out, hyper, conv_weight, conv_state,
            out, meta, num_seqs, channel);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        const dim3 state_grid(static_cast<unsigned>(num_seqs), ch_blocks);
        ple_fast_conv_state_kernel<T><<<state_grid, 256, 0, stream>>>(
            gated_norm, conv_state, meta, channel);
        return check_kernel_launch();
    }
    uint64_t token_index = 0;
    for (uint64_t seq = 0; seq < num_seqs; ++seq) {
        const uint64_t slot = seq_slots[seq];
        const uint64_t seq_len = query_lens[seq];
        if (seq_len == 0) {
            continue;
        }
        SeqLaunchMetadata meta{};
        meta.use_device = 0;
        meta.token_offset = token_index;
        meta.seq_len = seq_len;
        meta.slot = slot;
        const dim3 grid(static_cast<unsigned>(seq_len), ch_blocks);
        ple_fast_conv_kernel<T><<<grid, 256, 0, stream>>>(
            gated_norm, gate_out, value_out, hyper, conv_weight, conv_state,
            out, meta, num_seqs, channel);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        const dim3 state_grid(1u, ch_blocks);
        ple_fast_conv_state_kernel<T><<<state_grid, 256, 0, stream>>>(
            gated_norm, conv_state, meta, channel);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        token_index += seq_len;
    }
    return KESTREL_OK;
}

}  // namespace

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
    const bool ple_fast_ok =
        embedded_mode != 0 &&
        ple_fast_embedded_eligible(dtype, tokens, hc, hidden, embed_dim,
                                   ple_conv_kernel, conv_dilation, key_weight,
                                   value_weight) &&
        workspace != nullptr && workspace_floats >= tokens * 19460ull;
    if (workspace == nullptr ||
        (!ple_fast_ok && static_cast<uint64_t>(workspace_floats) < needed)) {
        return KESTREL_ERR_INTERNAL;
    }
    if (ple_fast_ok) {
        const bool w4 = key_weight.kind == KESTREL_QUANT_BLOCK_SCALED;
        if (dtype == KESTREL_DTYPE_F16) {
            if (w4) {
                return launch_ple_fast_embedded_typed<__half, 0>(
                    static_cast<const __half*>(hyper),
                    static_cast<const __half*>(embeddings), key_weight,
                    value_weight, static_cast<const __half*>(norm_key),
                    static_cast<const __half*>(norm_query),
                    static_cast<const __half*>(norm_conv),
                    static_cast<const __half*>(conv_weight),
                    static_cast<__half*>(out),
                    static_cast<__half*>(conv_state), seq_slots, query_lens,
                    metadata_on_device, tokens, hc, hidden, embed_dim,
                    ple_conv_kernel, conv_dilation, num_seqs, eps, workspace,
                    stream);
            }
            return launch_ple_fast_embedded_typed<__half, 1>(
                static_cast<const __half*>(hyper),
                static_cast<const __half*>(embeddings), key_weight,
                value_weight, static_cast<const __half*>(norm_key),
                static_cast<const __half*>(norm_query),
                static_cast<const __half*>(norm_conv),
                static_cast<const __half*>(conv_weight),
                static_cast<__half*>(out), static_cast<__half*>(conv_state),
                seq_slots, query_lens, metadata_on_device, tokens, hc, hidden,
                embed_dim, ple_conv_kernel, conv_dilation, num_seqs, eps,
                workspace, stream);
        }
        if (w4) {
            return launch_ple_fast_embedded_typed<__nv_bfloat16, 0>(
                static_cast<const __nv_bfloat16*>(hyper),
                static_cast<const __nv_bfloat16*>(embeddings), key_weight,
                value_weight, static_cast<const __nv_bfloat16*>(norm_key),
                static_cast<const __nv_bfloat16*>(norm_query),
                static_cast<const __nv_bfloat16*>(norm_conv),
                static_cast<const __nv_bfloat16*>(conv_weight),
                static_cast<__nv_bfloat16*>(out),
                static_cast<__nv_bfloat16*>(conv_state), seq_slots,
                query_lens, metadata_on_device, tokens, hc, hidden, embed_dim,
                ple_conv_kernel, conv_dilation, num_seqs, eps, workspace,
                stream);
        }
        return launch_ple_fast_embedded_typed<__nv_bfloat16, 1>(
            static_cast<const __nv_bfloat16*>(hyper),
            static_cast<const __nv_bfloat16*>(embeddings), key_weight,
            value_weight, static_cast<const __nv_bfloat16*>(norm_key),
            static_cast<const __nv_bfloat16*>(norm_query),
            static_cast<const __nv_bfloat16*>(norm_conv),
            static_cast<const __nv_bfloat16*>(conv_weight),
            static_cast<__nv_bfloat16*>(out),
            static_cast<__nv_bfloat16*>(conv_state), seq_slots, query_lens,
            metadata_on_device, tokens, hc, hidden, embed_dim, ple_conv_kernel,
            conv_dilation, num_seqs, eps, workspace, stream);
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

bool ple_fast_embedded_eligible(uint32_t dtype,
                                uint64_t tokens,
                                uint64_t hc,
                                uint64_t hidden,
                                uint64_t embed_dim,
                                uint64_t ple_conv_kernel,
                                uint64_t conv_dilation,
                                WeightDesc key_weight,
                                WeightDesc value_weight) {
    return tokens >= 2 && tokens <= 0x7FFFFFFFull && hc == 4 &&
           hidden == 2048 && embed_dim == 2048 && ple_conv_kernel == 4 &&
           conv_dilation == 3 &&
           (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
           (key_weight.kind == KESTREL_QUANT_PER_CHANNEL ||
            key_weight.kind == KESTREL_QUANT_BLOCK_SCALED) &&
           value_weight.kind == key_weight.kind &&
           key_weight.qdata != nullptr && value_weight.qdata != nullptr &&
           ple_device_supports_mma();
}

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
