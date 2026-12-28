#include "kernels.h"

#include "kernels_common.cuh"

#include <cmath>
#include <cstddef>

namespace kestrel_nvidia {

namespace {

struct Dflash2ConvParams {
    const void* input;
    const void* delta;
    const void* base_kernel;
    void* out;
    uint64_t tokens;
    uint64_t hidden;
    uint64_t group_size;
    uint64_t kernel;
    uint64_t block_size;
    uint64_t side;
    uint64_t num_groups;
    uint64_t delta_width;
};

template <typename T>
__global__ void dflash2_conv_kernel(Dflash2ConvParams p) {
    const T* input = static_cast<const T*>(p.input);
    const T* delta = static_cast<const T*>(p.delta);
    const T* base = static_cast<const T*>(p.base_kernel);
    T* out = static_cast<T*>(p.out);
    const uint64_t total = p.tokens * p.hidden;
    const uint64_t stride =
        static_cast<uint64_t>(blockDim.x) * static_cast<uint64_t>(gridDim.x);
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t row = index / p.hidden;
        const uint64_t channel = index % p.hidden;
        const uint64_t row_in_block = row % p.block_size;
        const uint64_t group = channel / p.group_size;
        float acc = 0.0f;
        for (uint64_t tap = 0; tap < p.kernel; ++tap) {
            if (row_in_block < tap) {
                continue;
            }
            const uint64_t base_index =
                (p.side * p.kernel + tap) * p.hidden + channel;
            const uint64_t delta_index =
                row * p.delta_width +
                (p.side * p.kernel + tap) * p.num_groups + group;
            const float coeff = to_float(base[base_index]) + to_float(delta[delta_index]);
            const float x = to_float(input[(row - tap) * p.hidden + channel]);
            acc = fmaf(coeff, x, acc);
        }
        store_float(out + index, acc);
    }
}

struct Dflash2AttentionParams {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    void* out;
    const uint32_t* positions;
    uint64_t tokens;
    uint64_t ring_size;
    uint64_t q_heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t window_left;
    float softmax_scale;
};

constexpr unsigned kDflash2AttentionFastWarps = 18u;
constexpr unsigned kDflash2AttentionFallbackWarps = 8u;
constexpr unsigned kDflash2AttentionFastStride = 130u;
constexpr int kDflash2AttentionSmallChunks = 4;
constexpr int kDflash2AttentionLargeChunks = 32;

__device__ __forceinline__ float attention_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

/* Fast path for head_dim == 128 and even GQA groups. Each block owns one
 * (token, kv_head, 2-head slice); `split_warps` warps split the visible key
 * window, share K/V loads across the two q heads, and write online-softmax
 * partials that warp 0/1 merge deterministically. Each lane owns 4 contiguous
 * head dimensions so K/V loads vectorize as a single 16-byte (F32) or 8-byte
 * (F16/BF16) load per lane. */
template <typename T>
__global__ void dflash2_attention_fast_128_kernel(Dflash2AttentionParams p,
                                                  unsigned split_warps) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    T* out = static_cast<T*>(p.out);
    extern __shared__ float partial[];
    const uint64_t group = p.q_heads / p.kv_heads;
    const unsigned num_warps = split_warps;
    const unsigned stride = kDflash2AttentionFastStride;
    const uint64_t slices = group >> 1;
    const uint64_t total_blocks = p.tokens * p.kv_heads * slices;
    for (uint64_t blk = blockIdx.x; blk < total_blocks; blk += gridDim.x) {
        const uint64_t slice = blk % slices;
        const uint64_t t = blk / slices;
        const uint64_t row = t / p.kv_heads;
        const uint64_t kvh = t % p.kv_heads;
        const uint64_t head_base = kvh * group + slice * 2;
        const uint64_t position = static_cast<uint64_t>(p.positions[row]);
        const uint64_t start =
            position > p.window_left ? position - p.window_left : 0;
        const uint64_t count = position - start + 1;
        const uint64_t chunk =
            (count + static_cast<uint64_t>(num_warps) - 1) / num_warps;
        const uint64_t begin = static_cast<uint64_t>(warp) * chunk;
        const uint64_t end =
            (begin < count)
                ? ((begin + chunk < count) ? begin + chunk : count)
                : begin;
        float qv0[4];
        float qv1[4];
        const uint64_t qb0 = (row * p.q_heads + head_base) * 128ull;
        const uint64_t qb1 = qb0 + 128ull;
        load_vec_as_float<T, 4>(q + qb0 + lane * 4, qv0);
        load_vec_as_float<T, 4>(q + qb1 + lane * 4, qv1);
        float acc0[4];
        float acc1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0[j] = 0.0f;
            acc1[j] = 0.0f;
        }
        float m0 = -INFINITY;
        float m1 = -INFINITY;
        float l0 = 0.0f;
        float l1 = 0.0f;
        uint64_t slot = (end > begin) ? ((start + begin) % p.ring_size) : 0;
        for (uint64_t off = begin; off < end; ++off) {
            const uint64_t kv_base = (slot * p.kv_heads + kvh) * 128ull;
            ++slot;
            if (slot == p.ring_size) {
                slot = 0;
            }
            float kv[4];
            float vv[4];
            load_vec_as_float<T, 4>(k_cache + kv_base + lane * 4, kv);
            load_vec_as_float<T, 4>(v_cache + kv_base + lane * 4, vv);
            float d0 = fmaf(qv0[0], kv[0],
                            fmaf(qv0[1], kv[1],
                                 fmaf(qv0[2], kv[2], qv0[3] * kv[3])));
            float d1 = fmaf(qv1[0], kv[0],
                            fmaf(qv1[1], kv[1],
                                 fmaf(qv1[2], kv[2], qv1[3] * kv[3])));
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, offset);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, offset);
            }
            const float s0 = d0 * p.softmax_scale;
            const float s1 = d1 * p.softmax_scale;
            if (s0 > m0) {
                const float alpha = (m0 == -INFINITY) ? 0.0f : expf(m0 - s0);
                m0 = s0;
                l0 = l0 * alpha + 1.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc0[j] = fmaf(acc0[j], alpha, vv[j]);
                }
            } else {
                const float beta = expf(s0 - m0);
                l0 += beta;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc0[j] = fmaf(beta, vv[j], acc0[j]);
                }
            }
            if (s1 > m1) {
                const float alpha = (m1 == -INFINITY) ? 0.0f : expf(m1 - s1);
                m1 = s1;
                l1 = l1 * alpha + 1.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc1[j] = fmaf(acc1[j], alpha, vv[j]);
                }
            } else {
                const float beta = expf(s1 - m1);
                l1 += beta;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc1[j] = fmaf(beta, vv[j], acc1[j]);
                }
            }
        }
        {
            float* dst0 = partial + (warp * 2u + 0u) * stride;
            float* dst1 = partial + (warp * 2u + 1u) * stride;
            if (lane == 0u) {
                dst0[0] = m0;
                dst0[1] = l0;
                dst1[0] = m1;
                dst1[1] = l1;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst0[2 + lane * 4 + j] = acc0[j];
                dst1[2 + lane * 4 + j] = acc1[j];
            }
        }
        __syncthreads();
        if (warp < 2u) {
            const int head_slot = static_cast<int>(warp);
            const uint64_t out_base =
                (row * p.q_heads + head_base + head_slot) * 128ull;
            float global_m = -INFINITY;
            for (unsigned w = 0; w < num_warps; ++w) {
                const float mw = partial[(w * 2u + head_slot) * stride];
                if (mw > global_m) {
                    global_m = mw;
                }
            }
            float sum = 0.0f;
            float merged[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (unsigned w = 0; w < num_warps; ++w) {
                const float* src = partial + (w * 2u + head_slot) * stride;
                const float mw = src[0];
                if (mw == -INFINITY) {
                    continue;
                }
                const float wt = expf(mw - global_m);
                sum += src[1] * wt;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    merged[j] = fmaf(src[2 + lane * 4 + j], wt, merged[j]);
                }
            }
            const bool ok = sum > 0.0f && isfinite(sum);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float value = ok ? (merged[j] / sum) : 0.0f;
                store_float(out + out_base + lane * 4 + j, value);
            }
        }
        __syncthreads();
    }
}

/* General fallback: one block per (token, q_head) pair; `split_warps` warps
 * split the visible key window, accumulate online-softmax partials with two
 * keys per step, and merge via a fixed warp order. */
template <typename T, int CHUNKS>
__global__ void dflash2_attention_fallback_kernel(Dflash2AttentionParams p,
                                                  unsigned split_warps) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    T* out = static_cast<T*>(p.out);
    extern __shared__ float partial[];
    const uint64_t total_pairs = p.tokens * p.q_heads;
    const uint64_t group = p.q_heads / p.kv_heads;
    const uint64_t d = p.head_dim;
    const unsigned num_warps = split_warps;
    const unsigned stride = 2u + static_cast<unsigned>(d);
    for (uint64_t pair = blockIdx.x; pair < total_pairs; pair += gridDim.x) {
        const uint64_t row = pair / p.q_heads;
        const uint64_t head = pair % p.q_heads;
        const uint64_t kvh = head / group;
        const uint64_t out_base = pair * d;
        const uint64_t position = static_cast<uint64_t>(p.positions[row]);
        const uint64_t start =
            position > p.window_left ? position - p.window_left : 0;
        const uint64_t count = position - start + 1;
        const uint64_t chunk =
            (count + static_cast<uint64_t>(num_warps) - 1) / num_warps;
        const uint64_t begin = static_cast<uint64_t>(warp) * chunk;
        const uint64_t end =
            (begin < count)
                ? ((begin + chunk < count) ? begin + chunk : count)
                : begin;
        float qv[CHUNKS];
        float acc[CHUNKS];
#pragma unroll
        for (int j = 0; j < CHUNKS; ++j) {
            const uint64_t dim = lane + j * 32;
            qv[j] = (dim < d) ? to_float(q[out_base + dim]) : 0.0f;
            acc[j] = 0.0f;
        }
        float m = -INFINITY;
        float l = 0.0f;
        uint64_t slot = (end > begin) ? ((start + begin) % p.ring_size) : 0;
        uint64_t off = begin;
        for (; off + 1 < end; off += 2) {
            const uint64_t base0 = (slot * p.kv_heads + kvh) * d;
            ++slot;
            if (slot == p.ring_size) {
                slot = 0;
            }
            const uint64_t base1 = (slot * p.kv_heads + kvh) * d;
            ++slot;
            if (slot == p.ring_size) {
                slot = 0;
            }
            float k0[CHUNKS];
            float k1[CHUNKS];
            float v0[CHUNKS];
            float v1[CHUNKS];
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                const uint64_t dim = lane + j * 32;
                if (dim < d) {
                    k0[j] = to_float(k_cache[base0 + dim]);
                    k1[j] = to_float(k_cache[base1 + dim]);
                    v0[j] = to_float(v_cache[base0 + dim]);
                    v1[j] = to_float(v_cache[base1 + dim]);
                } else {
                    k0[j] = 0.0f;
                    k1[j] = 0.0f;
                    v0[j] = 0.0f;
                    v1[j] = 0.0f;
                }
            }
            float dot0 = 0.0f;
            float dot1 = 0.0f;
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                dot0 = fmaf(qv[j], k0[j], dot0);
                dot1 = fmaf(qv[j], k1[j], dot1);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot0 += __shfl_xor_sync(0xFFFFFFFFu, dot0, offset);
                dot1 += __shfl_xor_sync(0xFFFFFFFFu, dot1, offset);
            }
            const float s0 = dot0 * p.softmax_scale;
            const float s1 = dot1 * p.softmax_scale;
            const float new_m = fmaxf(m, fmaxf(s0, s1));
            const float alpha =
                (new_m > m) ? ((m == -INFINITY) ? 0.0f : expf(m - new_m)) : 1.0f;
            const float beta0 = expf(s0 - new_m);
            const float beta1 = expf(s1 - new_m);
            m = new_m;
            l = l * alpha + beta0 + beta1;
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                acc[j] = fmaf(acc[j], alpha, fmaf(beta0, v0[j], beta1 * v1[j]));
            }
        }
        if (off < end) {
            const uint64_t base = (slot * p.kv_heads + kvh) * d;
            float kv0[CHUNKS];
            float vv0[CHUNKS];
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                const uint64_t dim = lane + j * 32;
                if (dim < d) {
                    kv0[j] = to_float(k_cache[base + dim]);
                    vv0[j] = to_float(v_cache[base + dim]);
                } else {
                    kv0[j] = 0.0f;
                    vv0[j] = 0.0f;
                }
            }
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                dot = fmaf(qv[j], kv0[j], dot);
            }
            dot = attention_warp_sum(dot);
            const float s = dot * p.softmax_scale;
            if (s > m) {
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - s);
                m = s;
                l = l * alpha + 1.0f;
#pragma unroll
                for (int j = 0; j < CHUNKS; ++j) {
                    acc[j] = fmaf(acc[j], alpha, vv0[j]);
                }
            } else {
                const float beta = expf(s - m);
                l += beta;
#pragma unroll
                for (int j = 0; j < CHUNKS; ++j) {
                    acc[j] = fmaf(beta, vv0[j], acc[j]);
                }
            }
        }
        if (lane == 0u) {
            partial[warp * stride + 0] = m;
            partial[warp * stride + 1] = l;
        }
#pragma unroll
        for (int j = 0; j < CHUNKS; ++j) {
            const uint64_t dim = lane + j * 32;
            if (dim < d) {
                partial[warp * stride + 2 + dim] = acc[j];
            }
        }
        __syncthreads();
        if (warp == 0u) {
            float global_m = -INFINITY;
            for (unsigned w = 0; w < num_warps; ++w) {
                const float mw = partial[w * stride + 0];
                if (mw > global_m) {
                    global_m = mw;
                }
            }
            float sum = 0.0f;
            float merged[CHUNKS];
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                merged[j] = 0.0f;
            }
            for (unsigned w = 0; w < num_warps; ++w) {
                const float* src = partial + w * stride;
                const float mw = src[0];
                if (mw == -INFINITY) {
                    continue;
                }
                const float wt = expf(mw - global_m);
                sum += src[1] * wt;
#pragma unroll
                for (int j = 0; j < CHUNKS; ++j) {
                    const uint64_t dim = lane + j * 32;
                    if (dim < d) {
                        merged[j] = fmaf(src[2 + dim], wt, merged[j]);
                    }
                }
            }
            const bool ok = sum > 0.0f && isfinite(sum);
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                const uint64_t dim = lane + j * 32;
                if (dim < d) {
                    const float value = ok ? (merged[j] / sum) : 0.0f;
                    store_float(out + out_base + dim, value);
                }
            }
        }
        __syncthreads();
    }
}

inline size_t dflash2_attention_fast_shared_bytes(unsigned warps) {
    return static_cast<size_t>(warps) * 2u * kDflash2AttentionFastStride *
           sizeof(float);
}

inline size_t dflash2_attention_fallback_shared_bytes(unsigned warps,
                                                      uint64_t head_dim) {
    return static_cast<size_t>(warps) *
           static_cast<size_t>(2u + static_cast<unsigned>(head_dim)) *
           sizeof(float);
}

struct TopkParams {
    const void* logits;
    uint32_t* out_indices;
    float* out_values;
    uint64_t rows;
    uint64_t vocab;
    uint64_t k;
};

constexpr unsigned kTopkThreads = 512u;
constexpr unsigned kTopkMinThreads = 32u;

__host__ __device__ __forceinline__ bool topk_better(float value,
                                                     uint32_t index,
                                                     float other_value,
                                                     uint32_t other_index) {
    return value > other_value ||
           (value == other_value && index < other_index);
}

/* Shared layout for one row block: per-thread sorted rows of k (value, index)
 * pairs with an odd stride to avoid shared-memory bank conflicts, followed by
 * double-buffered per-warp reduction scratch. */
__host__ __device__ __forceinline__ uint64_t topk_row_stride(uint64_t k) {
    return k + (((k & 1u) == 0u) ? 1u : 0u);
}

inline uint64_t topk_shared_bytes(uint64_t threads, uint64_t k) {
    if (threads == 0 || k == 0) {
        return 0;
    }
    if (k > ((~0ull) / 8ull) - 1ull) {
        return ~0ull;
    }
    const uint64_t stride = topk_row_stride(k);
    if (stride > (~0ull) / 8ull ||
        threads > (~0ull) / (stride * 8ull)) {
        return ~0ull;
    }
    const uint64_t row_bytes = threads * stride * 8ull;
    const uint64_t scratch_bytes = (threads / 32ull) * 24ull;
    if (row_bytes > (~0ull) - scratch_bytes) {
        return ~0ull;
    }
    return row_bytes + scratch_bytes;
}

__device__ __forceinline__ void topk_insert(float value,
                                            uint32_t index,
                                            float* row_val,
                                            uint32_t* row_idx,
                                            unsigned k,
                                            float& worst_value,
                                            uint32_t& worst_index) {
    if (isnan(value)) {
        value = -INFINITY;
    }
    if (!topk_better(value, index, worst_value, worst_index)) {
        return;
    }
    int pos = static_cast<int>(k) - 1;
    while (pos > 0) {
        const float prev_value = row_val[pos - 1];
        const uint32_t prev_index = row_idx[pos - 1];
        if (!topk_better(value, index, prev_value, prev_index)) {
            break;
        }
        row_val[pos] = prev_value;
        row_idx[pos] = prev_index;
        --pos;
    }
    row_val[pos] = value;
    row_idx[pos] = index;
    worst_value = row_val[k - 1];
    worst_index = row_idx[k - 1];
}

template <typename T>
__global__ void topk_kernel(TopkParams p) {
    extern __shared__ unsigned char topk_smem[];
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    const unsigned kk = static_cast<unsigned>(p.k);
    const unsigned stride = static_cast<unsigned>(topk_row_stride(p.k));
    const uint64_t cells = static_cast<uint64_t>(threads) * stride;
    float* row_val = reinterpret_cast<float*>(topk_smem);
    uint32_t* row_idx = reinterpret_cast<uint32_t*>(row_val + cells);
    const unsigned warps = threads >> 5;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    float* red_val = reinterpret_cast<float*>(row_idx + cells);
    uint32_t* red_idx = reinterpret_cast<uint32_t*>(red_val + 2u * warps);
    uint32_t* red_owner = red_idx + 2u * warps;
    float* my_val = row_val + static_cast<uint64_t>(tid) * stride;
    uint32_t* my_idx = row_idx + static_cast<uint64_t>(tid) * stride;
    const T* logits = static_cast<const T*>(p.logits);
    constexpr int kVec = (sizeof(T) == 4) ? 4 : 8;
    for (uint64_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
        for (unsigned slot = 0; slot < kk; ++slot) {
            my_val[slot] = -INFINITY;
            my_idx[slot] = 0xFFFFFFFFu;
        }
        float worst_value = -INFINITY;
        uint32_t worst_index = 0xFFFFFFFFu;
        const T* row_logits = logits + row * p.vocab;
        uint64_t tail_start = 0;
        if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u &&
            p.vocab >= kVec) {
            const uint64_t vectors = p.vocab / kVec;
            const uint64_t step = static_cast<uint64_t>(threads) * 2ull;
            uint64_t vec = tid;
            for (; vec + threads < vectors; vec += step) {
                float values0[kVec];
                float values1[kVec];
                load_vec_as_float<T, kVec>(row_logits + vec * kVec, values0);
                load_vec_as_float<T, kVec>(
                    row_logits + (vec + threads) * kVec, values1);
                const uint32_t base0 = static_cast<uint32_t>(vec * kVec);
                const uint32_t base1 =
                    static_cast<uint32_t>((vec + threads) * kVec);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    topk_insert(values0[j], base0 + j, my_val, my_idx, kk,
                                worst_value, worst_index);
                }
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    topk_insert(values1[j], base1 + j, my_val, my_idx, kk,
                                worst_value, worst_index);
                }
            }
            for (; vec < vectors; vec += threads) {
                float values[kVec];
                load_vec_as_float<T, kVec>(row_logits + vec * kVec, values);
                const uint32_t base = static_cast<uint32_t>(vec * kVec);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    topk_insert(values[j], base + j, my_val, my_idx, kk,
                                worst_value, worst_index);
                }
            }
            tail_start = vectors * kVec;
        }
        for (uint64_t index = tail_start + tid; index < p.vocab;
             index += threads) {
            topk_insert(to_float(row_logits[index]),
                        static_cast<uint32_t>(index),
                        my_val, my_idx, kk, worst_value, worst_index);
        }
        uint32_t cursor = 0u;
        for (unsigned rank = 0; rank < kk; ++rank) {
            const unsigned buffer = rank & 1u;
            float cand_value = -INFINITY;
            uint32_t cand_index = 0xFFFFFFFFu;
            unsigned cand_owner = tid;
            if (cursor < kk) {
                cand_value = my_val[cursor];
                cand_index = my_idx[cursor];
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other_value = __shfl_xor_sync(
                    0xFFFFFFFFu, cand_value, offset);
                const uint32_t other_index = __shfl_xor_sync(
                    0xFFFFFFFFu, cand_index, offset);
                const unsigned other_owner = __shfl_xor_sync(
                    0xFFFFFFFFu, cand_owner, offset);
                if (topk_better(other_value, other_index, cand_value,
                                cand_index)) {
                    cand_value = other_value;
                    cand_index = other_index;
                    cand_owner = other_owner;
                }
            }
            if (lane == 0u) {
                red_val[buffer * warps + warp] = cand_value;
                red_idx[buffer * warps + warp] = cand_index;
                red_owner[buffer * warps + warp] = cand_owner;
            }
            __syncthreads();
            float best_value = -INFINITY;
            uint32_t best_index = 0xFFFFFFFFu;
            unsigned best_owner = 0u;
            for (unsigned w = 0; w < warps; ++w) {
                const float value = red_val[buffer * warps + w];
                const uint32_t index = red_idx[buffer * warps + w];
                if (topk_better(value, index, best_value, best_index)) {
                    best_value = value;
                    best_index = index;
                    best_owner = red_owner[buffer * warps + w];
                }
            }
            if (tid == 0u) {
                p.out_indices[row * p.k + rank] = best_index;
                if (p.out_values != nullptr) {
                    p.out_values[row * p.k + rank] = best_value;
                }
            }
            if (tid == best_owner) {
                ++cursor;
            }
        }
        __syncthreads();
    }
}


constexpr unsigned kTopkRegSingleSlots = 1u;
constexpr unsigned kTopkRegMaxK = 16u;
constexpr unsigned kTopkRegWideMaxK = 32u;
constexpr unsigned kTopkRegThreads = 512u;
constexpr unsigned kTopkRegWideThreads = 256u;
constexpr unsigned kTopkRegSlots = 16u;
constexpr unsigned kTopkRegWideSlots = 32u;

inline uint64_t topk_reg_shared_bytes(uint64_t threads, uint64_t slots) {
    if (threads == 0 || slots == 0) {
        return 0;
    }
    return (threads / 32ull) * slots * sizeof(uint64_t);
}

/* Orders non-NaN floats into an unsigned key; -0.0 and +0.0 share a key so
 * tie-breaking falls through to the inverted index (smaller index is
 * larger). Keys are strictly positive for every real value (-INFINITY maps
 * above zero), so 0 is a safe empty-slot sentinel. */
__device__ __forceinline__ uint64_t topk_pack_key(float value, uint32_t index) {
    if (isnan(value)) {
        value = -INFINITY;
    }
    uint32_t bits = __float_as_uint(value);
    if (bits == 0x80000000u) {
        bits = 0u;
    }
    const uint32_t ordered =
        (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) |
           static_cast<uint32_t>(~index);
}

__device__ __forceinline__ uint32_t topk_key_index(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}

__device__ __forceinline__ uint64_t topk_warp_max(uint64_t value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint64_t other =
            __shfl_xor_sync(0xFFFFFFFFu, value, offset);
        if (other > value) {
            value = other;
        }
    }
    return value;
}

/* Fast path for k <= 32: each thread keeps a register-sorted list of SLOTS
 * entries via a branchless compare-exchange chain while scanning the row once;
 * warps then merge their sorted lists with warp shuffles and warp 0 merges the
 * warp lists. The 32-slot instantiation uses 256 threads to stay within the
 * per-block register budget. */
template <typename T, unsigned SLOTS>
__global__ void topk_reg_kernel(TopkParams p) {
    extern __shared__ uint64_t warp_keys[];
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = threads >> 5;
    const unsigned kk = static_cast<unsigned>(p.k);
    const T* logits = static_cast<const T*>(p.logits);
    constexpr int kVec = (sizeof(T) == 4) ? 4 : 8;
    for (uint64_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
        uint64_t slots[SLOTS];
#pragma unroll
        for (unsigned j = 0; j < SLOTS; ++j) {
            slots[j] = 0ull;
        }
        const T* row_logits = logits + row * p.vocab;
        uint64_t tail_start = 0;
        if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u &&
            p.vocab >= kVec) {
            const uint64_t vectors = p.vocab / kVec;
            const uint64_t step = static_cast<uint64_t>(threads) * 2ull;
            uint64_t vec = tid;
            for (; vec + threads < vectors; vec += step) {
                float values0[kVec];
                float values1[kVec];
                load_vec_as_float<T, kVec>(row_logits + vec * kVec, values0);
                load_vec_as_float<T, kVec>(
                    row_logits + (vec + threads) * kVec, values1);
                const uint32_t base0 = static_cast<uint32_t>(vec * kVec);
                const uint32_t base1 =
                    static_cast<uint32_t>((vec + threads) * kVec);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    uint64_t key = topk_pack_key(values0[j], base0 + j);
#pragma unroll
                    for (unsigned slot = 0; slot < SLOTS; ++slot) {
                        const uint64_t old = slots[slot];
                        const bool take = key > old;
                        slots[slot] = take ? key : old;
                        key = take ? old : key;
                    }
                }
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    uint64_t key = topk_pack_key(values1[j], base1 + j);
#pragma unroll
                    for (unsigned slot = 0; slot < SLOTS; ++slot) {
                        const uint64_t old = slots[slot];
                        const bool take = key > old;
                        slots[slot] = take ? key : old;
                        key = take ? old : key;
                    }
                }
            }
            for (; vec < vectors; vec += threads) {
                float values[kVec];
                load_vec_as_float<T, kVec>(row_logits + vec * kVec, values);
                const uint32_t base = static_cast<uint32_t>(vec * kVec);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    uint64_t key = topk_pack_key(values[j], base + j);
#pragma unroll
                    for (unsigned slot = 0; slot < SLOTS; ++slot) {
                        const uint64_t old = slots[slot];
                        const bool take = key > old;
                        slots[slot] = take ? key : old;
                        key = take ? old : key;
                    }
                }
            }
            tail_start = vectors * kVec;
        }
        for (uint64_t index = tail_start + tid; index < p.vocab;
             index += threads) {
            uint64_t key = topk_pack_key(to_float(row_logits[index]),
                                         static_cast<uint32_t>(index));
#pragma unroll
            for (unsigned slot = 0; slot < SLOTS; ++slot) {
                const uint64_t old = slots[slot];
                const bool take = key > old;
                slots[slot] = take ? key : old;
                key = take ? old : key;
            }
        }
        uint64_t* warp_list =
            warp_keys + static_cast<uint64_t>(warp) * SLOTS;
        for (unsigned rank = 0; rank < kk; ++rank) {
            const uint64_t candidate = slots[0];
            const uint64_t best = topk_warp_max(candidate);
            if (lane == rank) {
                warp_list[rank] = best;
            }
            if (candidate == best && best != 0ull) {
#pragma unroll
                for (unsigned slot = 0; slot + 1 < SLOTS; ++slot) {
                    slots[slot] = slots[slot + 1];
                }
                slots[SLOTS - 1] = 0ull;
            }
        }
        __syncthreads();
        if (warp == 0u) {
            unsigned cursor = 0u;
            for (unsigned rank = 0; rank < kk; ++rank) {
                uint64_t candidate = 0ull;
                if (lane < warps && cursor < kk) {
                    candidate = warp_keys[
                        static_cast<uint64_t>(lane) * SLOTS + cursor];
                }
                const uint64_t best = topk_warp_max(candidate);
                if (lane == 0u) {
                    const uint32_t index = topk_key_index(best);
                    p.out_indices[row * p.k + rank] = index;
                    if (p.out_values != nullptr) {
                        float value = to_float(row_logits[index]);
                        if (isnan(value)) {
                            value = -INFINITY;
                        }
                        p.out_values[row * p.k + rank] = value;
                    }
                }
                if (candidate == best && best != 0ull) {
                    ++cursor;
                }
            }
        }
        __syncthreads();
    }
}


/* Vocabulary-split variant of the register top-k for large vocabularies.
 * Each row is scanned by `gridDim.y` blocks over disjoint kVec-aligned
 * ranges; each block emits its sorted top-k keys and a small warp merges the
 * split lists with the same key ordering (NaN, -0.0, tie-by-index). */
template <typename T, unsigned SLOTS>
__global__ void topk_reg_split_kernel(TopkParams p,
                                      uint64_t* __restrict__ partial) {
    extern __shared__ uint64_t warp_keys[];
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = threads >> 5;
    const unsigned kk = static_cast<unsigned>(p.k);
    const uint64_t row = blockIdx.x;
    const uint64_t splits = gridDim.y;
    const uint64_t split = blockIdx.y;
    constexpr uint64_t kVec = (sizeof(T) == 4) ? 4u : 8u;
    const uint64_t per_split =
        (((p.vocab + splits - 1) / splits) + kVec - 1) / kVec * kVec;
    const uint64_t start = split * per_split;
    const uint64_t end = p.vocab < start + per_split ? p.vocab : start + per_split;
    uint64_t* dst = partial + (row * splits + split) * p.k;
    if (start >= end) {
        if (tid < kk) dst[tid] = 0ull;
        return;
    }
    const T* row_logits = static_cast<const T*>(p.logits) + row * p.vocab;
    uint64_t slots[SLOTS];
#pragma unroll
    for (unsigned j = 0; j < SLOTS; ++j) slots[j] = 0ull;
    uint64_t tail_start = start;
    const uint64_t count = end - start;
    const T* range = row_logits + start;
    if ((reinterpret_cast<uintptr_t>(range) & 15u) == 0u &&
        count >= kVec) {
        const uint64_t vectors = count / kVec;
        const uint64_t step = static_cast<uint64_t>(threads) * 2ull;
        uint64_t vec = tid;
        for (; vec + threads < vectors; vec += step) {
            float values0[kVec];
            float values1[kVec];
            load_vec_as_float<T, kVec>(range + vec * kVec, values0);
            load_vec_as_float<T, kVec>(range + (vec + threads) * kVec, values1);
            const uint32_t base0 = static_cast<uint32_t>(start + vec * kVec);
            const uint32_t base1 = static_cast<uint32_t>(start + (vec + threads) * kVec);
#pragma unroll
            for (int j = 0; j < static_cast<int>(kVec); ++j) {
                uint64_t key = topk_pack_key(values0[j], base0 + j);
#pragma unroll
                for (unsigned slot = 0; slot < SLOTS; ++slot) {
                    const uint64_t old = slots[slot];
                    const bool take = key > old;
                    slots[slot] = take ? key : old;
                    key = take ? old : key;
                }
            }
#pragma unroll
            for (int j = 0; j < static_cast<int>(kVec); ++j) {
                uint64_t key = topk_pack_key(values1[j], base1 + j);
#pragma unroll
                for (unsigned slot = 0; slot < SLOTS; ++slot) {
                    const uint64_t old = slots[slot];
                    const bool take = key > old;
                    slots[slot] = take ? key : old;
                    key = take ? old : key;
                }
            }
        }
        for (; vec < vectors; vec += threads) {
            float values[kVec];
            load_vec_as_float<T, kVec>(range + vec * kVec, values);
            const uint32_t base = static_cast<uint32_t>(start + vec * kVec);
#pragma unroll
            for (int j = 0; j < static_cast<int>(kVec); ++j) {
                uint64_t key = topk_pack_key(values[j], base + j);
#pragma unroll
                for (unsigned slot = 0; slot < SLOTS; ++slot) {
                    const uint64_t old = slots[slot];
                    const bool take = key > old;
                    slots[slot] = take ? key : old;
                    key = take ? old : key;
                }
            }
        }
        tail_start = start + vectors * kVec;
    }
    for (uint64_t index = tail_start + tid; index < end; index += threads) {
        uint64_t key = topk_pack_key(to_float(row_logits[index]),
                                     static_cast<uint32_t>(index));
#pragma unroll
        for (unsigned slot = 0; slot < SLOTS; ++slot) {
            const uint64_t old = slots[slot];
            const bool take = key > old;
            slots[slot] = take ? key : old;
            key = take ? old : key;
        }
    }
    uint64_t* warp_list = warp_keys + static_cast<uint64_t>(warp) * SLOTS;
    for (unsigned rank = 0; rank < kk; ++rank) {
        const uint64_t candidate = slots[0];
        const uint64_t best = topk_warp_max(candidate);
        if (lane == rank) warp_list[rank] = best;
        if (candidate == best && best != 0ull) {
#pragma unroll
            for (unsigned slot = 0; slot + 1 < SLOTS; ++slot) {
                slots[slot] = slots[slot + 1];
            }
            slots[SLOTS - 1] = 0ull;
        }
    }
    __syncthreads();
    if (warp == 0u) {
        unsigned cursor = 0u;
        for (unsigned rank = 0; rank < kk; ++rank) {
            uint64_t candidate = 0ull;
            if (lane < warps && cursor < kk) {
                candidate = warp_keys[static_cast<uint64_t>(lane) * SLOTS + cursor];
            }
            const uint64_t best = topk_warp_max(candidate);
            if (lane == 0u) dst[rank] = best;
            if (candidate == best && best != 0ull) ++cursor;
        }
    }
}

template <typename T>
__global__ void topk_reg_merge_kernel(const uint64_t* __restrict__ partial,
                                      const T* __restrict__ logits,
                                      uint32_t* __restrict__ out_indices,
                                      float* __restrict__ out_values,
                                      int has_values, uint64_t rows,
                                      uint64_t vocab, uint64_t k,
                                      uint64_t splits) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) return;
    const unsigned tid = threadIdx.x;
    const uint64_t total = splits * k;
    __shared__ uint64_t candidates[256];
    const uint64_t* src = partial + row * total;
    for (uint64_t i = tid; i < total; i += 32u) candidates[i] = src[i];
    __syncwarp();
    const T* row_logits = logits + row * vocab;
    for (uint64_t rank = 0; rank < k; ++rank) {
        uint64_t local = 0ull;
        for (uint64_t i = tid; i < total; i += 32u) {
            const uint64_t value = candidates[i];
            if (value > local) local = value;
        }
        const uint64_t best = topk_warp_max(local);
        if (tid == 0u) {
            const uint32_t index = topk_key_index(best);
            out_indices[row * k + rank] = index;
            if (has_values != 0) {
                float value = to_float(row_logits[index]);
                if (isnan(value)) value = -INFINITY;
                out_values[row * k + rank] = value;
            }
        }
        if (best != 0ull) {
            for (uint64_t i = tid; i < total; i += 32u) {
                if (candidates[i] == best) candidates[i] = 0ull;
            }
        }
        __syncwarp();
    }
}
struct SelectorParams {
    const void* hidden_proj;
    const uint32_t* candidate_ids;
    const float* unary_logits;
    WeightDesc predecessor_codebook;
    WeightDesc successor_codebook;
    uint32_t* out_proposals;
    float* out_q;
    const float* uniforms;
    uint64_t rows;
    uint64_t topk;
    uint64_t rank;
    uint32_t anchor_id;
    float temperature;
};

template <typename T>
__global__ void dflash2_selector_kernel(SelectorParams p) {
    extern __shared__ unsigned char selector_smem[];
    float* ctx = reinterpret_cast<float*>(selector_smem);
    float* scores = ctx + p.rank;
    float* probs = scores + p.topk;
    uint32_t* shared_prev = reinterpret_cast<uint32_t*>(probs + p.topk);
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = threads >> 5;
    const T* hidden = static_cast<const T*>(p.hidden_proj);
    if (p.successor_codebook.kind == KESTREL_QUANT_PER_CHANNEL ||
        p.successor_codebook.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t row_bytes =
            p.successor_codebook.kind == KESTREL_QUANT_PER_CHANNEL
                ? p.rank
                : (p.rank >> 1);
        const uint64_t total_rows = p.rows * p.topk;
        for (uint64_t idx = tid; idx < total_rows * 2u; idx += threads) {
            const uint64_t slot = idx >> 1u;
            const uint64_t line = idx & 1u;
            const uint32_t candidate = p.candidate_ids[slot];
            if (line * 128u < row_bytes) {
                const uint8_t* ptr =
                    p.successor_codebook.qdata +
                    static_cast<uint64_t>(candidate) * row_bytes + line * 128u;
                asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
            }
        }
    }
    uint64_t previous = 0;
    const bool quant_tail_fallback =
        (p.successor_codebook.kind == KESTREL_QUANT_BLOCK_SCALED &&
         (p.rank & 31u) != 0u) ||
        (p.successor_codebook.kind == KESTREL_QUANT_PER_CHANNEL &&
         (p.rank & 15u) != 0u);
    for (uint64_t row = 0; row < p.rows; ++row) {
        const uint32_t predecessor_id =
            (row == 0)
                ? p.anchor_id
                : p.candidate_ids[(row - 1) * p.topk + previous];
        for (uint64_t r = tid; r < p.rank; r += threads) {
            const float h = to_float(hidden[row * p.rank + r]);
            const float pre = weight_at(p.predecessor_codebook,
                                        static_cast<uint64_t>(predecessor_id),
                                        r, p.rank);
            ctx[r] = pre * h;
        }
        __syncthreads();
        // One warp per candidate slot; each lane reduces a strided slice of
        // the rank dimension, so the successor codebook rows load coalesced
        // and W4/W8 rows use the vectorized dot path.
        for (uint64_t c = warp; c < p.topk; c += warps) {
            const uint32_t candidate = p.candidate_ids[row * p.topk + c];
            float transition;
            if (quant_tail_fallback) {
                float partial = 0.0f;
                for (uint64_t r = lane; r < p.rank; r += 32u) {
                    partial = fmaf(weight_at(p.successor_codebook,
                                             static_cast<uint64_t>(candidate),
                                             r, p.rank),
                                   ctx[r], partial);
                }
                transition = warp_reduce_sum(partial);
            } else {
                transition = warp_dot_weight_row(p.successor_codebook,
                                                 static_cast<uint64_t>(candidate),
                                                 p.rank, ctx, lane);
            }
            if (lane == 0u) {
                scores[c] = p.unary_logits[row * p.topk + c] + transition;
            }
        }
        __syncthreads();
        if (warp == 0u) {
            if (p.temperature <= 0.0f) {
                // Preserve the exact ordered greedy scan (NaN and tie rules)
                // on lane 0; the row's dot products already ran in parallel.
                if (lane == 0u) {
                    uint32_t chosen = 0u;
                    float best = scores[0];
                    for (uint64_t c = 1; c < p.topk; ++c) {
                        if (scores[c] > best) {
                            best = scores[c];
                            chosen = static_cast<uint32_t>(c);
                        }
                    }
                    if (p.out_q != nullptr) {
                        // The argmax pick is the argmax of the scores, but its
                        // selector weight still carries the candidate's share
                        // 1/z = exp(best)/sum(exp(score)) (temperature 1.0),
                        // matching Basalt's candidate_pick confidence. A
                        // one-hot row would erase it and pin every greedy
                        // draft confidence to 1.0. Degenerate rows (non-finite
                        // scores / empty z) keep the one-hot fallback.
                        float z = 0.0f;
                        if (isfinite(best)) {
                            for (uint64_t c = 0; c < p.topk; ++c) {
                                if (scores[c] > -INFINITY) {
                                    z += expf(scores[c] - best);
                                }
                            }
                        }
                        if (z > 0.0f && isfinite(z)) {
                            const float inv_z = 1.0f / z;
                            for (uint64_t c = 0; c < p.topk; ++c) {
                                const float sc = scores[c];
                                p.out_q[row * p.topk + c] =
                                    (isfinite(sc) && sc > -INFINITY)
                                        ? expf(sc - best) * inv_z
                                        : 0.0f;
                            }
                        } else {
                            for (uint64_t c = 0; c < p.topk; ++c) {
                                p.out_q[row * p.topk + c] =
                                    (c == chosen) ? 1.0f : 0.0f;
                            }
                        }
                    }
                    p.out_proposals[row] = p.candidate_ids[row * p.topk + chosen];
                    shared_prev[0] = chosen;
                }
            } else {
                // Parallel max that preserves the canonical first-element
                // behaviour for NaN scores: start from scores[0] and only
                // replace on a strictly greater comparison.
                float local_max = scores[0] / p.temperature;
                for (uint64_t c = lane; c < p.topk; c += 32u) {
                    const float scaled = scores[c] / p.temperature;
                    if (scaled > local_max) {
                        local_max = scaled;
                    }
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    const float other =
                        __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
                    if (other > local_max) {
                        local_max = other;
                    }
                }
                local_max = __shfl_sync(0xFFFFFFFFu, local_max, 0);
                float local_sum = 0.0f;
                for (uint64_t c = lane; c < p.topk; c += 32u) {
                    const float weight =
                        expf(scores[c] / p.temperature - local_max);
                    probs[c] = weight;
                    local_sum += weight;
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    local_sum +=
                        __shfl_down_sync(0xFFFFFFFFu, local_sum, offset);
                }
                const float sum = __shfl_sync(0xFFFFFFFFu, local_sum, 0);
                const bool ok = sum > 0.0f && isfinite(sum);
                const float inv_sum = ok ? (1.0f / sum) : 0.0f;
                const float uniform = 1.0f / static_cast<float>(p.topk);
                for (uint64_t c = lane; c < p.topk; c += 32u) {
                    const float q = ok ? probs[c] * inv_sum : uniform;
                    probs[c] = q;
                    if (p.out_q != nullptr) {
                        p.out_q[row * p.topk + c] = q;
                    }
                }
                __syncwarp();
                if (lane == 0u) {
                    const float sample_uniform = p.uniforms[row];
                    float cumulative = 0.0f;
                    uint32_t chosen = static_cast<uint32_t>(p.topk - 1);
                    for (uint64_t c = 0; c < p.topk; ++c) {
                        cumulative += probs[c];
                        if (sample_uniform < cumulative) {
                            chosen = static_cast<uint32_t>(c);
                            break;
                        }
                    }
                    p.out_proposals[row] = p.candidate_ids[row * p.topk + chosen];
                    shared_prev[0] = chosen;
                }
            }
        }
        __syncthreads();
        previous = static_cast<uint64_t>(shared_prev[0]);
    }
}

/* Shared-KV BF16 tensor-core attention for the draft model geometry
 * (head_dim=128, 8 query heads per KV head, up to 8 contiguous rows).
 * Each block owns one 16-row tile of (token, query-head) pairs, one KV head,
 * and one of 16 round-robin 32-key splits of the union window. K/V are staged
 * in shared memory once per chunk and reused across all 16 query rows via
 * m16n8k16 BF16 MMA, cutting L2 traffic by ~32x versus one block per
 * (token, head slice). Split partials go to a small device scratch and a
 * second kernel merges them deterministically. */

constexpr int kAttnSharedHD = 128;
constexpr int kAttnSharedGroup = 8;
constexpr int kAttnSharedPL = 40;
constexpr int kAttnSharedSplits = 16;

__device__ __forceinline__ unsigned dflash2_att_smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void dflash2_att_ldsm_x2(unsigned& r0, unsigned& r1,
                                                    const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(dflash2_att_smem_u32(ptr)));
}
__device__ __forceinline__ void dflash2_att_ldsm_x4(unsigned& r0, unsigned& r1,
                                                    unsigned& r2, unsigned& r3,
                                                    const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(dflash2_att_smem_u32(ptr)));
}
__device__ __forceinline__ void dflash2_att_ldsm_x2_t(unsigned& r0, unsigned& r1,
                                                      const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(dflash2_att_smem_u32(ptr)));
}
__device__ __forceinline__ void dflash2_att_mma_bf16(
    float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float dflash2_att_warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}
__device__ __forceinline__ float dflash2_att_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

struct Dflash2SharedAttnParams {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k_cache;
    const __nv_bfloat16* v_cache;
    __nv_bfloat16* out;
    float* scratch;
    const uint32_t* positions;
    uint64_t tokens;
    uint64_t ring_size;
    uint64_t q_heads;
    uint64_t kv_heads;
    uint64_t window_left;
    float scale;
};

__global__ __launch_bounds__(128) void dflash2_attention_shared_128_kernel(
    Dflash2SharedAttnParams p) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned kvh = blockIdx.y;
    const unsigned tile = blockIdx.x;
    const unsigned split = blockIdx.z;
    const unsigned gx = gridDim.z;
    const uint64_t G = kAttnSharedGroup;
    const uint64_t M = p.tokens * G;
    __shared__ __align__(16) __nv_bfloat16 qs[16][kAttnSharedHD + 8];
    __shared__ __align__(16) __nv_bfloat16 ks[32][kAttnSharedHD + 8];
    __shared__ __align__(16) __nv_bfloat16 vs[32][kAttnSharedHD + 8];
    __shared__ float ss[16][33];
    __shared__ float rm[16];
    __shared__ float rl[16];
    __shared__ float alpha[16];
    __nv_bfloat16* ps = &ks[0][0];

    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const uint64_t m = static_cast<uint64_t>(tile) * 16u + r;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) {
            const uint64_t t = m / G;
            const uint64_t h = kvh * G + (m % G);
            val = *reinterpret_cast<const uint4*>(
                p.q + (t * p.q_heads + h) * kAttnSharedHD + c * 8);
        }
        *reinterpret_cast<uint4*>(&qs[r][c * 8]) = val;
    }
    if (tid < 16) {
        rm[tid] = -INFINITY;
        rl[tid] = 0.0f;
    }
    float acc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;

    uint64_t min_lo = ~0ull, max_hi = 0;
    for (uint64_t t = 0; t < p.tokens; ++t) {
        const uint64_t pos = p.positions[t];
        const uint64_t lo = pos > p.window_left ? pos - p.window_left : 0;
        if (lo < min_lo) min_lo = lo;
        if (pos > max_hi) max_hi = pos;
    }
    const int base_chunk = static_cast<int>(min_lo >> 5);
    const int end_chunk = static_cast<int>((max_hi >> 5) + 1);
    __syncthreads();

    const unsigned g = lane >> 2;
    const unsigned c = lane & 3u;
    for (int cc = base_chunk + static_cast<int>(split); cc < end_chunk;
         cc += static_cast<int>(gx)) {
        const int64_t c0 = static_cast<int64_t>(cc) * 32;
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int cell = idx >> 4;
            const int c8 = idx & 15;
            const uint64_t pos = static_cast<uint64_t>(c0 + cell);
            const uint64_t slot = pos % p.ring_size;
            const uint64_t base =
                (slot * p.kv_heads + kvh) * kAttnSharedHD + c8 * 8;
            const uint4 kval = *reinterpret_cast<const uint4*>(p.k_cache + base);
            const uint4 vval = *reinterpret_cast<const uint4*>(p.v_cache + base);
            *reinterpret_cast<uint4*>(&ks[cell][c8 * 8]) = kval;
            *reinterpret_cast<uint4*>(&vs[cell][c8 * 8]) = vval;
        }
        __syncthreads();

        float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < kAttnSharedHD; kk += 16) {
            unsigned a0, a1, a2, a3, b0, b1;
            dflash2_att_ldsm_x4(a0, a1, a2, a3,
                                &qs[lane & 15][kk + (lane >> 4) * 8]);
            dflash2_att_ldsm_x2(
                b0, b1,
                &ks[warp * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
            dflash2_att_mma_bf16(s4, a0, a1, a2, a3, b0, b1);
        }
        ss[g][warp * 8 + 2 * c] = s4[0] * p.scale;
        ss[g][warp * 8 + 2 * c + 1] = s4[1] * p.scale;
        ss[g + 8][warp * 8 + 2 * c] = s4[2] * p.scale;
        ss[g + 8][warp * 8 + 2 * c + 1] = s4[3] * p.scale;
        __syncthreads();

        for (int i = warp; i < 16; i += 4) {
            const uint64_t mrow = static_cast<uint64_t>(tile) * 16u + i;
            const bool valid = mrow < M;
            uint64_t lo = 0, hi = ~0ull;
            if (valid) {
                const uint64_t pos = p.positions[mrow / G];
                lo = pos > p.window_left ? pos - p.window_left : 0;
                hi = pos;
            }
            const int64_t pkey = c0 + lane;
            const bool vis =
                valid && static_cast<uint64_t>(pkey) >= lo &&
                static_cast<uint64_t>(pkey) <= hi;
            const float sv = vis ? ss[i][lane] : -INFINITY;
            const float mx = dflash2_att_warp_max(sv);
            const float oldm = rm[i];
            const float mnew = fmaxf(oldm, mx);
            float pv = 0.0f;
            if (vis && mnew != -INFINITY) pv = expf(ss[i][lane] - mnew);
            const float lsum = dflash2_att_warp_sum(pv);
            if (lane == 0) {
                const float a = (oldm == -INFINITY || mnew == -INFINITY)
                                    ? 0.0f
                                    : expf(oldm - mnew);
                alpha[i] = a;
                rl[i] = fmaf(rl[i], a, lsum);
                rm[i] = mnew;
            }
            ps[i * kAttnSharedPL + lane] = __float2bfloat16_rn(pv);
        }
        __syncthreads();

        const float ag0 = alpha[g];
        const float ag1 = alpha[g + 8];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc[n][0] *= ag0;
            acc[n][1] *= ag0;
            acc[n][2] *= ag1;
            acc[n][3] *= ag1;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            unsigned a0, a1, a2, a3;
            dflash2_att_ldsm_x4(
                a0, a1, a2, a3,
                &ps[(lane & 15) * kAttnSharedPL + kk + (lane >> 4) * 8]);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned b0, b1;
                dflash2_att_ldsm_x2_t(b0, b1,
                                      &vs[kk + (lane & 15)][warp * 32 + n * 8]);
                dflash2_att_mma_bf16(acc[n], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (tid < 16) {
        const uint64_t m = static_cast<uint64_t>(tile) * 16u + tid;
        if (m < M) {
            const uint64_t t = m / G;
            const uint64_t h = kvh * G + (m % G);
            const uint64_t row_id = t * p.q_heads + h;
            float* dst =
                p.scratch + (row_id * gx + split) * (kAttnSharedHD + 2);
            dst[0] = rm[tid];
            dst[1] = rl[tid];
        }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int d0 = warp * 32 + n * 8 + 2 * c;
        const uint64_t m0 = static_cast<uint64_t>(tile) * 16u + g;
        const uint64_t m1 = m0 + 8;
        if (m0 < M) {
            const uint64_t t = m0 / G;
            const uint64_t h = kvh * G + (m0 % G);
            const uint64_t row_id = t * p.q_heads + h;
            float* dst =
                p.scratch + (row_id * gx + split) * (kAttnSharedHD + 2);
            dst[2 + d0] = acc[n][0];
            dst[2 + d0 + 1] = acc[n][1];
        }
        if (m1 < M) {
            const uint64_t t = m1 / G;
            const uint64_t h = kvh * G + (m1 % G);
            const uint64_t row_id = t * p.q_heads + h;
            float* dst =
                p.scratch + (row_id * gx + split) * (kAttnSharedHD + 2);
            dst[2 + d0] = acc[n][2];
            dst[2 + d0 + 1] = acc[n][3];
        }
    }
}

__global__ __launch_bounds__(128) void dflash2_attention_merge_128_kernel(
    const float* __restrict__ scratch, __nv_bfloat16* __restrict__ out,
    uint64_t rows, uint64_t gx) {
    const uint64_t row_id = blockIdx.x;
    if (row_id >= rows) return;
    const unsigned tid = threadIdx.x;
    __shared__ float weights[64];
    __shared__ float denom;
    if (tid == 0) {
        float mx = -INFINITY;
        for (uint64_t s = 0; s < gx; ++s) {
            const float m = scratch[(row_id * gx + s) * (kAttnSharedHD + 2)];
            if (m > mx) mx = m;
        }
        float l = 0.0f;
        for (uint64_t s = 0; s < gx; ++s) {
            const float* part =
                scratch + (row_id * gx + s) * (kAttnSharedHD + 2);
            const float m = part[0];
            const float w =
                (m == -INFINITY || mx == -INFINITY) ? 0.0f : expf(m - mx);
            weights[s] = w;
            l = fmaf(part[1], w, l);
        }
        denom = l;
    }
    __syncthreads();
    const float inv =
        (denom > 0.0f && isfinite(denom)) ? 1.0f / denom : 0.0f;
    if (tid < kAttnSharedHD) {
        float acc = 0.0f;
        for (uint64_t s = 0; s < gx; ++s) {
            const float* part =
                scratch + (row_id * gx + s) * (kAttnSharedHD + 2);
            acc = fmaf(part[2 + tid], weights[s], acc);
        }
        out[row_id * kAttnSharedHD + tid] = __float2bfloat16_rn(acc * inv);
    }
}

struct Dflash2ScratchCache {
    int device = -1;
    void* ptr = nullptr;
    size_t bytes = 0;
};

void* dflash2_device_scratch(size_t bytes, cudaStream_t stream,
                             KestrelStatus* status) {
    static thread_local Dflash2ScratchCache cache{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        *status = KESTREL_ERR_DEVICE;
        return nullptr;
    }
    if (cache.device != device || cache.bytes < bytes || cache.ptr == nullptr) {
        if (cache.ptr != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(cache.ptr);
            cache.ptr = nullptr;
            cache.bytes = 0;
        }
        size_t alloc = bytes < (1u << 20) ? (1u << 20) : bytes;
        if (cudaMalloc(&cache.ptr, alloc) != cudaSuccess) {
            cache.device = -1;
            cache.ptr = nullptr;
            cache.bytes = 0;
            *status = KESTREL_ERR_OUT_OF_MEMORY;
            return nullptr;
        }
        cache.device = device;
        cache.bytes = alloc;
    }
    *status = KESTREL_OK;
    return cache.ptr;
}

}  // namespace

KestrelStatus launch_dflash2_conv(const void* input,
                                 const void* delta,
                                 const void* base_kernel,
                                 void* out,
                                 uint32_t dtype,
                                 uint64_t tokens,
                                 uint64_t hidden,
                                 uint64_t group_size,
                                 uint64_t kernel,
                                 uint64_t block_size,
                                 uint64_t side,
                                 uint64_t num_groups,
                                 uint64_t delta_width,
                                 cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    Dflash2ConvParams p{};
    p.input = input;
    p.delta = delta;
    p.base_kernel = base_kernel;
    p.out = out;
    p.tokens = tokens;
    p.hidden = hidden;
    p.group_size = group_size;
    p.kernel = kernel;
    p.block_size = block_size;
    p.side = side;
    p.num_groups = num_groups;
    p.delta_width = delta_width;
    const uint64_t total = tokens * hidden;
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(total));
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            dflash2_conv_kernel<float><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            dflash2_conv_kernel<__half><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            dflash2_conv_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_dflash2_attention(const void* q,
                                      const void* k_cache,
                                      const void* v_cache,
                                      void* out,
                                      const uint32_t* positions,
                                      uint32_t dtype,
                                      uint64_t tokens,
                                      uint64_t ring_size,
                                      uint64_t num_q_heads,
                                      uint64_t num_kv_heads,
                                      uint64_t head_dim,
                                      uint64_t window_left,
                                      float softmax_scale,
                                      cudaStream_t stream) {
    if (tokens == 0 || num_q_heads == 0) {
        return KESTREL_OK;
    }
    Dflash2AttentionParams p{};
    p.q = q;
    p.k_cache = k_cache;
    p.v_cache = v_cache;
    p.out = out;
    p.positions = positions;
    p.tokens = tokens;
    p.ring_size = ring_size;
    p.q_heads = num_q_heads;
    p.kv_heads = num_kv_heads;
    p.head_dim = head_dim;
    p.window_left = window_left;
    p.softmax_scale = softmax_scale;
    const uint64_t group =
        (num_kv_heads != 0 && (num_q_heads % num_kv_heads) == 0)
            ? (num_q_heads / num_kv_heads)
            : 0;
    const uintptr_t align_mask = (dtype == KESTREL_DTYPE_F32) ? 15u : 7u;
    const uintptr_t pointer_bits =
        reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k_cache) |
        reinterpret_cast<uintptr_t>(v_cache);
    const bool fast_path =
        head_dim == 128 && group != 0 && (group % 2) == 0 &&
        (pointer_bits & align_mask) == 0;
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (dtype == KESTREL_DTYPE_BF16 && head_dim == 128 && num_kv_heads >= 1 &&
        num_q_heads == num_kv_heads * 8 && tokens >= 1 && tokens <= 8 &&
        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k_cache) |
          reinterpret_cast<uintptr_t>(v_cache) |
          reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {
        const uint64_t tiles = (tokens * 8u + 15u) / 16u;
        const uint64_t rows = tokens * num_q_heads;
        const uint64_t gx = kAttnSharedSplits;
        const size_t scratch_bytes =
            static_cast<size_t>(rows * gx * (kAttnSharedHD + 2) * sizeof(float));
        KestrelStatus scratch_status = KESTREL_OK;
        void* scratch =
            dflash2_device_scratch(scratch_bytes, stream, &scratch_status);
        if (scratch_status != KESTREL_OK) {
            return scratch_status;
        }
        Dflash2SharedAttnParams sp{};
        sp.q = static_cast<const __nv_bfloat16*>(q);
        sp.k_cache = static_cast<const __nv_bfloat16*>(k_cache);
        sp.v_cache = static_cast<const __nv_bfloat16*>(v_cache);
        sp.out = static_cast<__nv_bfloat16*>(out);
        sp.scratch = static_cast<float*>(scratch);
        sp.positions = positions;
        sp.tokens = tokens;
        sp.ring_size = ring_size;
        sp.q_heads = num_q_heads;
        sp.kv_heads = num_kv_heads;
        sp.window_left = window_left;
        sp.scale = softmax_scale;
        const dim3 grid(static_cast<unsigned>(tiles),
                        static_cast<unsigned>(num_kv_heads),
                        static_cast<unsigned>(gx));
        dflash2_attention_shared_128_kernel<<<grid, 128, 0, stream>>>(sp);
        if (check_kernel_launch() != KESTREL_OK) {
            return KESTREL_ERR_DEVICE;
        }
        dflash2_attention_merge_128_kernel
            <<<static_cast<unsigned>(rows), 128, 0, stream>>>(
                sp.scratch, sp.out, rows, gx);
        return check_kernel_launch();
    }
    if (fast_path) {
        const uint64_t slices = group / 2;
        uint64_t blocks = tokens * num_kv_heads * slices;
        if (blocks == 0) {
            return KESTREL_OK;
        }
        if (blocks > 65535u) {
            blocks = 65535u;
        }
        const unsigned grid = static_cast<unsigned>(blocks);
        const unsigned warps = kDflash2AttentionFastWarps;
        const unsigned threads = warps * 32u;
        const size_t shared_bytes =
            dflash2_attention_fast_shared_bytes(warps);
        if (shared_bytes > max_shared) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                dflash2_attention_fast_128_kernel<float>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
                break;
            case KESTREL_DTYPE_F16:
                dflash2_attention_fast_128_kernel<__half>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
                break;
            case KESTREL_DTYPE_BF16:
                dflash2_attention_fast_128_kernel<__nv_bfloat16>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        return check_kernel_launch();
    }
    if (head_dim > 1024) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t pairs = tokens * num_q_heads;
    uint64_t blocks = pairs;
    if (blocks == 0) {
        blocks = 1;
    }
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    const unsigned grid = static_cast<unsigned>(blocks);
    const unsigned warps = kDflash2AttentionFallbackWarps;
    const unsigned threads = warps * 32u;
    const size_t shared_bytes =
        dflash2_attention_fallback_shared_bytes(warps, head_dim);
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const bool small = head_dim <= 128;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            if (small) {
                dflash2_attention_fallback_kernel<float,
                                                 kDflash2AttentionSmallChunks>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
            } else {
                dflash2_attention_fallback_kernel<float,
                                                 kDflash2AttentionLargeChunks>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
            }
            break;
        case KESTREL_DTYPE_F16:
            if (small) {
                dflash2_attention_fallback_kernel<__half,
                                                 kDflash2AttentionSmallChunks>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
            } else {
                dflash2_attention_fallback_kernel<__half,
                                                 kDflash2AttentionLargeChunks>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
            }
            break;
        case KESTREL_DTYPE_BF16:
            if (small) {
                dflash2_attention_fallback_kernel<
                    __nv_bfloat16, kDflash2AttentionSmallChunks>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
            } else {
                dflash2_attention_fallback_kernel<
                    __nv_bfloat16, kDflash2AttentionLargeChunks>
                    <<<grid, threads, shared_bytes, stream>>>(p, warps);
            }
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_topk(const void* logits,
                         uint32_t dtype,
                         uint32_t* out_indices,
                         float* out_values,
                         int has_values,
                         uint64_t rows,
                         uint64_t vocab,
                         uint64_t k,
                         cudaStream_t stream) {
    if (rows == 0 || k == 0 || vocab == 0) {
        return KESTREL_OK;
    }
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    TopkParams p{};
    p.logits = logits;
    p.out_indices = out_indices;
    p.out_values = has_values != 0 ? out_values : nullptr;
    p.rows = rows;
    p.vocab = vocab;
    p.k = k;
    const unsigned blocks =
        rows > 65535u ? 65535u : static_cast<unsigned>(rows);
    if (k == 1u) {
        const unsigned threads = kTopkRegThreads;
        const size_t shared_bytes = static_cast<size_t>(
            topk_reg_shared_bytes(threads, kTopkRegSingleSlots));
        if (shared_bytes > max_shared) {
            return KESTREL_ERR_UNSUPPORTED;
        }
#define KESTREL_LAUNCH_TOPK_REG_SINGLE(T)                                     \
    topk_reg_kernel<T, kTopkRegSingleSlots>                                   \
        <<<blocks, threads, shared_bytes, stream>>>(p)
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                KESTREL_LAUNCH_TOPK_REG_SINGLE(float);
                break;
            case KESTREL_DTYPE_F16:
                KESTREL_LAUNCH_TOPK_REG_SINGLE(__half);
                break;
            case KESTREL_DTYPE_BF16:
                KESTREL_LAUNCH_TOPK_REG_SINGLE(__nv_bfloat16);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
#undef KESTREL_LAUNCH_TOPK_REG_SINGLE
        return check_kernel_launch();
    }
    if (k <= kTopkRegWideMaxK && vocab >= 16384u && rows <= 65535u) {
        const bool narrow = k <= kTopkRegMaxK;
        uint64_t sm_count = current_device_sm_count();
        if (sm_count == 0) sm_count = 36;
        uint64_t kSplits = sm_count / rows;
        if (kSplits > 8u) kSplits = 8u;
        if (kSplits * k > 256u) kSplits = 256u / (k > 0 ? k : 1u);
        if (kSplits < 1u) kSplits = 1u;
        const unsigned threads =
            narrow ? kTopkRegThreads : kTopkRegWideThreads;
        const unsigned slots =
            narrow ? kTopkRegSlots : kTopkRegWideSlots;
        const size_t shared_bytes =
            static_cast<size_t>(topk_reg_shared_bytes(threads, slots));
        if (shared_bytes > max_shared) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const size_t scratch_bytes = static_cast<size_t>(rows) * kSplits * k *
                                     sizeof(uint64_t);
        KestrelStatus scratch_status = KESTREL_OK;
        void* scratch = dflash2_device_scratch(scratch_bytes, stream,
                                               &scratch_status);
        if (scratch_status != KESTREL_OK) return scratch_status;
        const dim3 grid(static_cast<unsigned>(rows),
                        static_cast<unsigned>(kSplits), 1u);
        if (narrow) {
            switch (dtype) {
                case KESTREL_DTYPE_F32: {
                    topk_reg_split_kernel<float, kTopkRegSlots>
                        <<<grid, threads, shared_bytes, stream>>>(
                            p, static_cast<uint64_t*>(scratch));
                    topk_reg_merge_kernel<float><<<blocks, 32, 0, stream>>>(
                        static_cast<const uint64_t*>(scratch),
                        static_cast<const float*>(p.logits), p.out_indices,
                        p.out_values, has_values, rows, vocab, k, kSplits);
                    break;
                }
                case KESTREL_DTYPE_F16: {
                    topk_reg_split_kernel<__half, kTopkRegSlots>
                        <<<grid, threads, shared_bytes, stream>>>(
                            p, static_cast<uint64_t*>(scratch));
                    topk_reg_merge_kernel<__half><<<blocks, 32, 0, stream>>>(
                        static_cast<const uint64_t*>(scratch),
                        static_cast<const __half*>(p.logits), p.out_indices,
                        p.out_values, has_values, rows, vocab, k, kSplits);
                    break;
                }
                case KESTREL_DTYPE_BF16: {
                    topk_reg_split_kernel<__nv_bfloat16, kTopkRegSlots>
                        <<<grid, threads, shared_bytes, stream>>>(
                            p, static_cast<uint64_t*>(scratch));
                    topk_reg_merge_kernel<__nv_bfloat16>
                        <<<blocks, 32, 0, stream>>>(
                            static_cast<const uint64_t*>(scratch),
                            static_cast<const __nv_bfloat16*>(p.logits),
                            p.out_indices, p.out_values, has_values, rows,
                            vocab, k, kSplits);
                    break;
                }
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
        } else {
            switch (dtype) {
                case KESTREL_DTYPE_F32: {
                    topk_reg_split_kernel<float, kTopkRegWideSlots>
                        <<<grid, threads, shared_bytes, stream>>>(
                            p, static_cast<uint64_t*>(scratch));
                    topk_reg_merge_kernel<float><<<blocks, 32, 0, stream>>>(
                        static_cast<const uint64_t*>(scratch),
                        static_cast<const float*>(p.logits), p.out_indices,
                        p.out_values, has_values, rows, vocab, k, kSplits);
                    break;
                }
                case KESTREL_DTYPE_F16: {
                    topk_reg_split_kernel<__half, kTopkRegWideSlots>
                        <<<grid, threads, shared_bytes, stream>>>(
                            p, static_cast<uint64_t*>(scratch));
                    topk_reg_merge_kernel<__half><<<blocks, 32, 0, stream>>>(
                        static_cast<const uint64_t*>(scratch),
                        static_cast<const __half*>(p.logits), p.out_indices,
                        p.out_values, has_values, rows, vocab, k, kSplits);
                    break;
                }
                case KESTREL_DTYPE_BF16: {
                    topk_reg_split_kernel<__nv_bfloat16, kTopkRegWideSlots>
                        <<<grid, threads, shared_bytes, stream>>>(
                            p, static_cast<uint64_t*>(scratch));
                    topk_reg_merge_kernel<__nv_bfloat16>
                        <<<blocks, 32, 0, stream>>>(
                            static_cast<const uint64_t*>(scratch),
                            static_cast<const __nv_bfloat16*>(p.logits),
                            p.out_indices, p.out_values, has_values, rows,
                            vocab, k, kSplits);
                    break;
                }
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
        }
        return check_kernel_launch();
    }
    if (k <= kTopkRegMaxK) {
        const unsigned threads = kTopkRegThreads;
        const size_t shared_bytes =
            static_cast<size_t>(topk_reg_shared_bytes(threads, kTopkRegSlots));
        if (shared_bytes > max_shared) {
            return KESTREL_ERR_UNSUPPORTED;
        }
#define KESTREL_LAUNCH_TOPK_REG(T)                                            \
    topk_reg_kernel<T, kTopkRegSlots>                                         \
        <<<blocks, threads, shared_bytes, stream>>>(p)
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                KESTREL_LAUNCH_TOPK_REG(float);
                break;
            case KESTREL_DTYPE_F16:
                KESTREL_LAUNCH_TOPK_REG(__half);
                break;
            case KESTREL_DTYPE_BF16:
                KESTREL_LAUNCH_TOPK_REG(__nv_bfloat16);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
#undef KESTREL_LAUNCH_TOPK_REG
        return check_kernel_launch();
    }
    if (k <= kTopkRegWideMaxK) {
        const unsigned threads = kTopkRegWideThreads;
        const size_t shared_bytes =
            static_cast<size_t>(topk_reg_shared_bytes(threads, kTopkRegWideSlots));
        if (shared_bytes > max_shared) {
            return KESTREL_ERR_UNSUPPORTED;
        }
#define KESTREL_LAUNCH_TOPK_REG_WIDE(T)                                       \
    topk_reg_kernel<T, kTopkRegWideSlots>                                     \
        <<<blocks, threads, shared_bytes, stream>>>(p)
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                KESTREL_LAUNCH_TOPK_REG_WIDE(float);
                break;
            case KESTREL_DTYPE_F16:
                KESTREL_LAUNCH_TOPK_REG_WIDE(__half);
                break;
            case KESTREL_DTYPE_BF16:
                KESTREL_LAUNCH_TOPK_REG_WIDE(__nv_bfloat16);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
#undef KESTREL_LAUNCH_TOPK_REG_WIDE
        return check_kernel_launch();
    }
    unsigned threads = kTopkThreads;
    size_t shared_bytes = static_cast<size_t>(topk_shared_bytes(threads, k));
    while (shared_bytes > max_shared && threads > kTopkMinThreads) {
        threads >>= 1;
        shared_bytes = static_cast<size_t>(topk_shared_bytes(threads, k));
    }
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    static thread_local DynamicSharedKernelCache shared_cache{};
#define KESTREL_LAUNCH_TOPK(T)                                                \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(            \
            reinterpret_cast<const void*>(topk_kernel<T>), shared_bytes,      \
            max_shared, &shared_cache);                                      \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        topk_kernel<T><<<blocks, threads, shared_bytes, stream>>>(p);        \
    } while (0)
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            KESTREL_LAUNCH_TOPK(float);
            break;
        case KESTREL_DTYPE_F16:
            KESTREL_LAUNCH_TOPK(__half);
            break;
        case KESTREL_DTYPE_BF16:
            KESTREL_LAUNCH_TOPK(__nv_bfloat16);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
#undef KESTREL_LAUNCH_TOPK
    return check_kernel_launch();
}

KestrelStatus launch_dflash2_selector(const void* hidden_proj,
                                     uint32_t hidden_dtype,
                                     const uint32_t* candidate_ids,
                                     const float* unary_logits,
                                     WeightDesc predecessor_codebook,
                                     WeightDesc successor_codebook,
                                     uint32_t* out_proposals,
                                     float* out_q,
                                     int has_out_q,
                                     const float* uniforms,
                                     uint64_t rows,
                                     uint64_t topk,
                                     uint64_t rank,
                                     uint64_t vocab,
                                     uint32_t anchor_id,
                                     float temperature,
                                     cudaStream_t stream) {
    (void)vocab;
    if (rows == 0) {
        return KESTREL_OK;
    }
    SelectorParams p{};
    p.hidden_proj = hidden_proj;
    p.candidate_ids = candidate_ids;
    p.unary_logits = unary_logits;
    p.predecessor_codebook = predecessor_codebook;
    p.successor_codebook = successor_codebook;
    p.out_proposals = out_proposals;
    p.out_q = has_out_q != 0 ? out_q : nullptr;
    p.uniforms = uniforms;
    p.rows = rows;
    p.topk = topk;
    p.rank = rank;
    p.anchor_id = anchor_id;
    p.temperature = temperature;
    const size_t shared_bytes =
        static_cast<size_t>((rank + 2u * topk) * sizeof(float)) +
        sizeof(uint32_t);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    static thread_local DynamicSharedKernelCache shared_cache{};
#define KESTREL_LAUNCH_SELECTOR(T)                                            \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(            \
            reinterpret_cast<const void*>(dflash2_selector_kernel<T>),        \
            shared_bytes, max_shared, &shared_cache);                        \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        dflash2_selector_kernel<T><<<1, 512, shared_bytes, stream>>>(p);      \
    } while (0)
    switch (hidden_dtype) {
        case KESTREL_DTYPE_F32:
            KESTREL_LAUNCH_SELECTOR(float);
            break;
        case KESTREL_DTYPE_F16:
            KESTREL_LAUNCH_SELECTOR(__half);
            break;
        case KESTREL_DTYPE_BF16:
            KESTREL_LAUNCH_SELECTOR(__nv_bfloat16);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
#undef KESTREL_LAUNCH_SELECTOR
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia