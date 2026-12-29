#include "kernels_kv_int8.h"

#include "kernels.h"
#include "kernels_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace kestrel_nvidia {

namespace {

constexpr uint64_t kKvInt8GroupElements = 64;

__device__ __forceinline__ int8_t kv_int8_quant_code(float value, float scale) {
    if (scale == 0.0f || isnan(value)) {
        return static_cast<int8_t>(0);
    }
    float ratio = value / scale;
    if (ratio > 127.0f) {
        ratio = 127.0f;
    } else if (ratio < -127.0f) {
        ratio = -127.0f;
    }
    return static_cast<int8_t>(static_cast<int>(rintf(ratio)));
}

__device__ __forceinline__ float kv_int8_load_scale(
    const uint8_t* cache, uint64_t token_base, uint64_t scale_offset) {
    const uint8_t* ptr = cache + token_base + scale_offset;
    const uint16_t bits = static_cast<uint16_t>(ptr[0]) |
                          (static_cast<uint16_t>(ptr[1]) << 8);
    return f16_bits_to_f32(bits);
}

/* Loads 8 contiguous signed int8 codes as raw floats (unscaled). */
__device__ __forceinline__ void kv_int8_unpack8(const uint8_t* ptr,
                                                float out[8]) {
    const uint2 packed = *reinterpret_cast<const uint2*>(ptr);
    const uint32_t w0 = packed.x;
    const uint32_t w1 = packed.y;
    out[0] = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
    out[1] = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
    out[2] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
    out[3] = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
    out[4] = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
    out[5] = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
    out[6] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
    out[7] = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu));
}

template <typename T>
__device__ __forceinline__ void kv_int8_load8(const T* ptr, float out[8]) {
    if constexpr (sizeof(T) == 2) {
        alignas(16) T tmp[8];
        *reinterpret_cast<uint4*>(tmp) =
            *reinterpret_cast<const uint4*>(ptr);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = to_float(tmp[i]);
        }
    } else {
        const float4 a = reinterpret_cast<const float4*>(ptr)[0];
        const float4 b = reinterpret_cast<const float4*>(ptr)[1];
        out[0] = a.x;
        out[1] = a.y;
        out[2] = a.z;
        out[3] = a.w;
        out[4] = b.x;
        out[5] = b.y;
        out[6] = b.z;
        out[7] = b.w;
    }
}

template <typename T>
__device__ __forceinline__ void kv_int8_store8(T* ptr, const float in[8]) {
    if constexpr (sizeof(T) == 2) {
        alignas(16) T tmp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            store_float(tmp + i, in[i]);
        }
        *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(tmp);
    } else {
        float4 a;
        float4 b;
        a.x = in[0];
        a.y = in[1];
        a.z = in[2];
        a.w = in[3];
        b.x = in[4];
        b.y = in[5];
        b.z = in[6];
        b.w = in[7];
        reinterpret_cast<float4*>(ptr)[0] = a;
        reinterpret_cast<float4*>(ptr)[1] = b;
    }
}

__device__ __forceinline__ uint64_t kv_int8_token_base(
    const int32_t* block_table,
    uint64_t seq_row,
    uint64_t pos,
    uint64_t block_size,
    bool bs_pow2,
    unsigned bs_shift,
    uint64_t token_bytes) {
    uint64_t block_pos = 0;
    uint64_t offset = 0;
    if (bs_pow2) {
        block_pos = pos >> bs_shift;
        offset = pos & (block_size - 1);
    } else {
        block_pos = pos / block_size;
        offset = pos % block_size;
    }
    const uint64_t block_id =
        static_cast<uint64_t>(block_table[seq_row + block_pos]);
    return (block_id * block_size + offset) * token_bytes;
}

template <typename T>
__device__ __forceinline__ void kv_int8_load_pair(const T* src,
                                                  uint64_t d0,
                                                  float out[2]) {
    if constexpr (sizeof(T) == 2) {
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(src + d0);
        alignas(4) T tmp[2];
        memcpy(tmp, &packed, sizeof(tmp));
        out[0] = to_float(tmp[0]);
        out[1] = to_float(tmp[1]);
    } else {
        const float2 value = *reinterpret_cast<const float2*>(src + d0);
        out[0] = value.x;
        out[1] = value.y;
    }
}

template <typename T>
__device__ __forceinline__ void kv_int8_quantize_head_row(
    const T* src,
    uint8_t* dst_scale,
    uint8_t* dst_code,
    uint64_t head_dim,
    uint64_t groups_per_head,
    unsigned lane) {
    for (uint64_t group = 0; group < groups_per_head; ++group) {
        const uint64_t d0 = group * kKvInt8GroupElements + lane * 2;
        float values[2];
        kv_int8_load_pair(src, d0, values);
        float amax = fmaxf(fabsf(values[0]), fabsf(values[1]));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax,
                         __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
        }
        uint16_t bits = 0;
        float scale = 0.0f;
        if (amax > 0.0f && isfinite(amax)) {
            const __half half_scale = __float2half_rn(amax / 127.0f);
            bits = __half_as_ushort(half_scale);
            scale = __half2float(half_scale);
        }
        if (lane == 0) {
            dst_scale[group * 2] = static_cast<uint8_t>(bits & 0xFFu);
            dst_scale[group * 2 + 1] =
                static_cast<uint8_t>((bits >> 8) & 0xFFu);
        }
        const int8_t c0 = kv_int8_quant_code(values[0], scale);
        const int8_t c1 = kv_int8_quant_code(values[1], scale);
        const uint16_t packed = static_cast<uint16_t>(
            static_cast<uint8_t>(c0) |
            (static_cast<uint16_t>(static_cast<uint8_t>(c1)) << 8));
        *reinterpret_cast<uint16_t*>(dst_code + d0) = packed;
    }
}

template <typename T>
__global__ void kv_cache_write_int8_rows_kernel(
    const T* __restrict__ k,
    const T* __restrict__ v,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ slot_mapping,
    uint64_t total_rows,
    uint64_t num_kv_heads,
    uint64_t head_dim,
    uint64_t groups_per_head,
    uint64_t scale_bytes,
    uint64_t token_bytes) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps_per_block = blockDim.x >> 5;
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * warps_per_block;
    for (uint64_t row =
             static_cast<uint64_t>(blockIdx.x) * warps_per_block + warp;
         row < total_rows; row += stride) {
        const uint64_t token = row / num_kv_heads;
        const uint64_t head = row - token * num_kv_heads;
        const int32_t slot = slot_mapping[token];
        if (slot < 0) {
            continue;
        }
        const uint64_t token_base =
            static_cast<uint64_t>(slot) * token_bytes;
        const uint64_t scale_base =
            token_base + head * groups_per_head * 2;
        const uint64_t code_base = token_base + scale_bytes + head * head_dim;
        const T* k_row = k + row * head_dim;
        const T* v_row = v + row * head_dim;
        kv_int8_quantize_head_row(k_row, k_cache + scale_base,
                                  k_cache + code_base, head_dim,
                                  groups_per_head, lane);
        kv_int8_quantize_head_row(v_row, v_cache + scale_base,
                                  v_cache + code_base, head_dim,
                                  groups_per_head, lane);
    }
}

struct AttnInt8Params {
    const void* q;
    const uint8_t* k_cache;
    const uint8_t* v_cache;
    void* out;
    const int32_t* block_table;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    uint64_t num_tokens;
    uint64_t num_seqs;
    uint64_t max_blocks;
    uint64_t num_blocks;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint64_t block_size;
    float softmax_scale;
    int32_t sliding_window;
    int causal;
    int decode;
    uint64_t groups_per_head;
    uint64_t scale_bytes;
    uint64_t token_bytes;
    bool bs_pow2;
    unsigned bs_shift;
};

__device__ __forceinline__ uint64_t attn_int8_pos_base(
    const AttnInt8Params& p, uint64_t seq_row, uint64_t pos) {
    return kv_int8_token_base(p.block_table, seq_row, pos, p.block_size,
                              p.bs_pow2, p.bs_shift, p.token_bytes);
}

__device__ __forceinline__ bool attn_int8_map_token(const AttnInt8Params& p,
                                                    uint64_t token,
                                                    uint64_t* out_seq,
                                                    uint64_t* out_abs_pos) {
    if (p.decode != 0) {
        if (token >= p.num_tokens) {
            return false;
        }
        *out_seq = token;
        *out_abs_pos = static_cast<uint64_t>(p.seq_lens[token]) - 1;
        return true;
    }
    uint64_t cursor = 0;
    for (uint64_t seq = 0; seq < p.num_seqs; ++seq) {
        const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
        if (token < cursor + qlen) {
            const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
            *out_seq = seq;
            *out_abs_pos = seq_len - qlen + (token - cursor);
            return true;
        }
        cursor += qlen;
    }
    return false;
}

/* Dense paged decode attention over int8 KV for head_dim == 256. */
template <typename T>
__global__ void attention_decode_int8_256_kernel(AttnInt8Params p) {
    constexpr int kWarps = 8;
    constexpr int kHD = 256;
    constexpr int kLaneDims = 8;
    extern __shared__ float smem[];
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    T* out = static_cast<T*>(p.out);
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs;
         pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[token]);
        const uint64_t abs_pos = seq_len - 1;
        const uint64_t upper = p.causal != 0 ? abs_pos + 1 : seq_len;
        uint64_t lower = 0;
        if (p.sliding_window > 0) {
            const uint64_t window = static_cast<uint64_t>(p.sliding_window);
            lower = (abs_pos + 1 > window) ? (abs_pos + 1 - window) : 0;
        }
        const uint64_t out_base = pair * kHD;
        if (upper <= lower) {
            for (uint64_t d = tid; d < kHD; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            __syncthreads();
            continue;
        }
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        const uint64_t seq_row = token * p.max_blocks;
        const unsigned group_index = lane >> 3;
        const uint64_t scale_offset =
            (kvh * p.groups_per_head + group_index) * 2;
        float q_reg[kLaneDims];
        kv_int8_load8(q + out_base + lane * kLaneDims, q_reg);
        float m = -INFINITY;
        float l = 0.0f;
        float acc[kLaneDims];
#pragma unroll
        for (int i = 0; i < kLaneDims; ++i) {
            acc[i] = 0.0f;
        }
        for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
            const uint64_t token_base = attn_int8_pos_base(p, seq_row, pos);
            const float k_scale =
                kv_int8_load_scale(p.k_cache, token_base, scale_offset);
            const uint8_t* k_ptr = p.k_cache + token_base + p.scale_bytes +
                                   kvh * kHD + lane * kLaneDims;
            float k_reg[kLaneDims];
            kv_int8_unpack8(k_ptr, k_reg);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) {
                dot = fmaf(q_reg[i], k_reg[i], dot);
            }
            dot *= k_scale;
            const float score =
                warp_all_reduce_sum_f32(dot) * p.softmax_scale;
            const float new_m = fmaxf(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            const float beta = expf(score - new_m);
            l = l * alpha + beta;
            const float v_scale =
                kv_int8_load_scale(p.v_cache, token_base, scale_offset);
            const uint8_t* v_ptr = p.v_cache + token_base + p.scale_bytes +
                                   kvh * kHD + lane * kLaneDims;
            float v_reg[kLaneDims];
            kv_int8_unpack8(v_ptr, v_reg);
            const float weighted = beta * v_scale;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) {
                acc[i] = fmaf(weighted, v_reg[i], acc[i] * alpha);
            }
            m = new_m;
        }
        if (lane == 0) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
        {
            const uint64_t row = static_cast<uint64_t>(warp) * kHD;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) {
                s_acc[row + lane * kLaneDims + i] = acc[i];
            }
        }
        __syncthreads();
        for (uint64_t d = tid; d < kHD; d += blockDim.x) {
            float max_m = -INFINITY;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                max_m = fmaxf(max_m, s_m[w]);
            }
            float denom = 0.0f;
            float numer = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float mw = s_m[w];
                const float scale = (mw == -INFINITY) ? 0.0f : expf(mw - max_m);
                denom += s_l[w] * scale;
                numer += s_acc[static_cast<uint64_t>(w) * kHD + d] * scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + out_base + d, value);
        }
        __syncthreads();
    }
}

/* Generic dense paged decode attention over int8 KV (head_dim % 64 == 0). */
template <typename T>
__global__ void attention_decode_int8_generic_kernel(AttnInt8Params p) {
    constexpr int kWarps = 8;
    constexpr int kMaxChunks = 32;
    extern __shared__ float smem[];
    const uint64_t hd = p.head_dim;
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    T* out = static_cast<T*>(p.out);
    const uint64_t chunks = (hd + 31) / 32;
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs;
         pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[token]);
        const uint64_t abs_pos = seq_len - 1;
        const uint64_t upper = p.causal != 0 ? abs_pos + 1 : seq_len;
        uint64_t lower = 0;
        if (p.sliding_window > 0) {
            const uint64_t window = static_cast<uint64_t>(p.sliding_window);
            lower = (abs_pos + 1 > window) ? (abs_pos + 1 - window) : 0;
        }
        const uint64_t out_base = pair * hd;
        if (upper <= lower) {
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            __syncthreads();
            continue;
        }
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        const uint64_t seq_row = token * p.max_blocks;
        float q_reg[kMaxChunks];
        float acc[kMaxChunks];
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            q_reg[c] = 0.0f;
            acc[c] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            if (static_cast<uint64_t>(c) < chunks) {
                const uint64_t d = static_cast<uint64_t>(lane) +
                                   static_cast<uint64_t>(c) * 32;
                if (d < hd) {
                    q_reg[c] = to_float(q[out_base + d]);
                }
            }
        }
        float m = -INFINITY;
        float l = 0.0f;
        for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
            const uint64_t token_base = attn_int8_pos_base(p, seq_row, pos);
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                if (static_cast<uint64_t>(c) < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        const uint64_t gi = d / kKvInt8GroupElements;
                        const float scale = kv_int8_load_scale(
                            p.k_cache, token_base,
                            (kvh * p.groups_per_head + gi) * 2);
                        const uint8_t code = p.k_cache[token_base +
                                                       p.scale_bytes +
                                                       kvh * hd + d];
                        const float k_value =
                            static_cast<float>(static_cast<int8_t>(code)) *
                            scale;
                        dot = fmaf(q_reg[c], k_value, dot);
                    }
                }
            }
            const float score =
                warp_all_reduce_sum_f32(dot) * p.softmax_scale;
            const float new_m = fmaxf(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            const float beta = expf(score - new_m);
            l = l * alpha + beta;
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                if (static_cast<uint64_t>(c) < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        const uint64_t gi = d / kKvInt8GroupElements;
                        const float scale = kv_int8_load_scale(
                            p.v_cache, token_base,
                            (kvh * p.groups_per_head + gi) * 2);
                        const uint8_t code = p.v_cache[token_base +
                                                       p.scale_bytes +
                                                       kvh * hd + d];
                        const float v_value =
                            static_cast<float>(static_cast<int8_t>(code)) *
                            scale;
                        acc[c] = fmaf(beta, v_value, acc[c] * alpha);
                    }
                }
            }
            m = new_m;
        }
        if (lane == 0) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            if (static_cast<uint64_t>(c) < chunks) {
                const uint64_t d = static_cast<uint64_t>(lane) +
                                   static_cast<uint64_t>(c) * 32;
                if (d < hd) {
                    s_acc[static_cast<uint64_t>(warp) * hd + d] = acc[c];
                }
            }
        }
        __syncthreads();
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            float max_m = -INFINITY;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                max_m = fmaxf(max_m, s_m[w]);
            }
            float denom = 0.0f;
            float numer = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float mw = s_m[w];
                const float scale = (mw == -INFINITY) ? 0.0f : expf(mw - max_m);
                denom += s_l[w] * scale;
                numer += s_acc[static_cast<uint64_t>(w) * hd + d] * scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + out_base + d, value);
        }
        __syncthreads();
    }
}

/* Dense paged prefill over int8 KV for head_dim == 256. */
template <typename T>
__global__ void attention_prefill_int8_256_kernel(AttnInt8Params p) {
    constexpr int kWarps = 8;
    constexpr int kHD = 256;
    constexpr int kLaneDims = 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + kWarps * kHD);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    T* out = static_cast<T*>(p.out);
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs;
         pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t out_base = pair * kHD;
        uint64_t seq = 0;
        uint64_t abs_pos = 0;
        if (!attn_int8_map_token(p, token, &seq, &abs_pos)) {
            for (uint64_t d = tid; d < kHD; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            continue;
        }
        const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
        const uint64_t upper = p.causal != 0 ? abs_pos + 1 : seq_len;
        uint64_t lower = 0;
        if (p.sliding_window > 0) {
            const uint64_t window = static_cast<uint64_t>(p.sliding_window);
            lower = (abs_pos + 1 > window) ? (abs_pos + 1 - window) : 0;
        }
        if (upper <= lower) {
            for (uint64_t d = tid; d < kHD; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            continue;
        }
        if (tid == 0) {
            *s_nan = 0;
        }
        __syncthreads();
        const uint64_t seq_row = seq * p.max_blocks;
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        const unsigned group_index = lane >> 3;
        const uint64_t scale_offset =
            (kvh * p.groups_per_head + group_index) * 2;
        float q_reg[kLaneDims];
        kv_int8_load8(q + out_base + lane * kLaneDims, q_reg);
        float m = -INFINITY;
        float l = 0.0f;
        bool nan_local = false;
        float acc[kLaneDims];
#pragma unroll
        for (int i = 0; i < kLaneDims; ++i) {
            acc[i] = 0.0f;
        }
        for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
            const uint64_t token_base = attn_int8_pos_base(p, seq_row, pos);
            const float k_scale =
                kv_int8_load_scale(p.k_cache, token_base, scale_offset);
            const uint8_t* k_ptr = p.k_cache + token_base + p.scale_bytes +
                                   kvh * kHD + lane * kLaneDims;
            float k_reg[kLaneDims];
            kv_int8_unpack8(k_ptr, k_reg);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) {
                dot = fmaf(q_reg[i], k_reg[i], dot);
            }
            dot *= k_scale;
            const float score =
                warp_all_reduce_sum_f32(dot) * p.softmax_scale;
            if (isnan(score)) {
                nan_local = true;
                continue;
            }
            float alpha = 1.0f;
            float beta = 0.0f;
            bool need_v = false;
            if (score == INFINITY) {
                if (m != INFINITY) {
                    m = INFINITY;
                    l = 0.0f;
#pragma unroll
                    for (int i = 0; i < kLaneDims; ++i) {
                        acc[i] = 0.0f;
                    }
                }
                l += 1.0f;
                alpha = 1.0f;
                beta = 1.0f;
                need_v = true;
            } else if (score == -INFINITY) {
                if (m == -INFINITY) {
                    l += 1.0f;
                    alpha = 1.0f;
                    beta = 1.0f;
                    need_v = true;
                }
            } else if (m == INFINITY) {
                need_v = false;
            } else {
                const float new_m = fmaxf(m, score);
                alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
                beta = expf(score - new_m);
                l = l * alpha + beta;
                m = new_m;
                need_v = true;
            }
            if (need_v) {
                const float v_scale =
                    kv_int8_load_scale(p.v_cache, token_base, scale_offset);
                const uint8_t* v_ptr = p.v_cache + token_base + p.scale_bytes +
                                       kvh * kHD + lane * kLaneDims;
                float v_reg[kLaneDims];
                kv_int8_unpack8(v_ptr, v_reg);
                const float weighted = beta * v_scale;
#pragma unroll
                for (int i = 0; i < kLaneDims; ++i) {
                    acc[i] = fmaf(weighted, v_reg[i], acc[i] * alpha);
                }
            }
        }
        if (nan_local) {
            atomicExch(s_nan, 1);
        }
        __syncthreads();
        if (*s_nan != 0) {
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) {
                acc[i] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
                const uint64_t token_base = attn_int8_pos_base(p, seq_row, pos);
                const float v_scale =
                    kv_int8_load_scale(p.v_cache, token_base, scale_offset);
                const uint8_t* v_ptr = p.v_cache + token_base + p.scale_bytes +
                                       kvh * kHD + lane * kLaneDims;
                float v_reg[kLaneDims];
                kv_int8_unpack8(v_ptr, v_reg);
#pragma unroll
                for (int i = 0; i < kLaneDims; ++i) {
                    acc[i] += v_reg[i] * v_scale;
                }
                ++count;
            }
            m = -INFINITY;
            l = static_cast<float>(count);
        }
        if (lane == 0) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
        {
            const uint64_t row = static_cast<uint64_t>(warp) * kHD;
#pragma unroll
            for (int i = 0; i < kLaneDims; ++i) {
                s_acc[row + lane * kLaneDims + i] = acc[i];
            }
        }
        __syncthreads();
        for (uint64_t d = tid; d < kHD; d += blockDim.x) {
            float max_m = -INFINITY;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                max_m = fmaxf(max_m, s_m[w]);
            }
            float denom = 0.0f;
            float numer = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float mw = s_m[w];
                float scale = 0.0f;
                if (max_m == -INFINITY) {
                    scale = 1.0f;
                } else if (max_m == INFINITY) {
                    scale = (mw == INFINITY) ? 1.0f : 0.0f;
                } else if (mw != -INFINITY) {
                    scale = expf(mw - max_m);
                }
                denom += s_l[w] * scale;
                numer += s_acc[static_cast<uint64_t>(w) * kHD + d] * scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + out_base + d, value);
        }
        __syncthreads();
    }
}

/* Generic dense paged prefill over int8 KV (head_dim % 64 == 0). */
template <typename T>
__global__ void attention_prefill_int8_generic_kernel(AttnInt8Params p) {
    constexpr int kWarps = 8;
    constexpr int kMaxChunks = 32;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const uint64_t hd = p.head_dim;
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + kWarps * hd);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    T* out = static_cast<T*>(p.out);
    const uint64_t chunks = (hd + 31) / 32;
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs;
         pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t out_base = pair * hd;
        uint64_t seq = 0;
        uint64_t abs_pos = 0;
        if (!attn_int8_map_token(p, token, &seq, &abs_pos)) {
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            continue;
        }
        const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
        const uint64_t upper = p.causal != 0 ? abs_pos + 1 : seq_len;
        uint64_t lower = 0;
        if (p.sliding_window > 0) {
            const uint64_t window = static_cast<uint64_t>(p.sliding_window);
            lower = (abs_pos + 1 > window) ? (abs_pos + 1 - window) : 0;
        }
        if (upper <= lower) {
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            continue;
        }
        if (tid == 0) {
            *s_nan = 0;
        }
        __syncthreads();
        const uint64_t seq_row = seq * p.max_blocks;
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        float q_reg[kMaxChunks];
        float acc[kMaxChunks];
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            q_reg[c] = 0.0f;
            acc[c] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            if (static_cast<uint64_t>(c) < chunks) {
                const uint64_t d = static_cast<uint64_t>(lane) +
                                   static_cast<uint64_t>(c) * 32;
                if (d < hd) {
                    q_reg[c] = to_float(q[out_base + d]);
                }
            }
        }
        float m = -INFINITY;
        float l = 0.0f;
        bool nan_local = false;
        for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
            const uint64_t token_base = attn_int8_pos_base(p, seq_row, pos);
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                if (static_cast<uint64_t>(c) < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        const uint64_t gi = d / kKvInt8GroupElements;
                        const float scale = kv_int8_load_scale(
                            p.k_cache, token_base,
                            (kvh * p.groups_per_head + gi) * 2);
                        const uint8_t code = p.k_cache[token_base +
                                                       p.scale_bytes +
                                                       kvh * hd + d];
                        const float k_value =
                            static_cast<float>(static_cast<int8_t>(code)) *
                            scale;
                        dot = fmaf(q_reg[c], k_value, dot);
                    }
                }
            }
            const float score =
                warp_all_reduce_sum_f32(dot) * p.softmax_scale;
            if (isnan(score)) {
                nan_local = true;
                continue;
            }
            float alpha = 1.0f;
            float beta = 0.0f;
            bool need_v = false;
            if (score == INFINITY) {
                if (m != INFINITY) {
                    m = INFINITY;
                    l = 0.0f;
#pragma unroll
                    for (int c = 0; c < kMaxChunks; ++c) {
                        acc[c] = 0.0f;
                    }
                }
                l += 1.0f;
                alpha = 1.0f;
                beta = 1.0f;
                need_v = true;
            } else if (score == -INFINITY) {
                if (m == -INFINITY) {
                    l += 1.0f;
                    alpha = 1.0f;
                    beta = 1.0f;
                    need_v = true;
                }
            } else if (m == INFINITY) {
                need_v = false;
            } else {
                const float new_m = fmaxf(m, score);
                alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
                beta = expf(score - new_m);
                l = l * alpha + beta;
                m = new_m;
                need_v = true;
            }
            if (need_v) {
#pragma unroll
                for (int c = 0; c < kMaxChunks; ++c) {
                    if (static_cast<uint64_t>(c) < chunks) {
                        const uint64_t d = static_cast<uint64_t>(lane) +
                                           static_cast<uint64_t>(c) * 32;
                        if (d < hd) {
                            const uint64_t gi = d / kKvInt8GroupElements;
                            const float scale = kv_int8_load_scale(
                                p.v_cache, token_base,
                                (kvh * p.groups_per_head + gi) * 2);
                            const uint8_t code =
                                p.v_cache[token_base + p.scale_bytes +
                                          kvh * hd + d];
                            const float v_value =
                                static_cast<float>(
                                    static_cast<int8_t>(code)) *
                                scale;
                            acc[c] = fmaf(beta, v_value, acc[c] * alpha);
                        }
                    }
                }
            }
        }
        if (nan_local) {
            atomicExch(s_nan, 1);
        }
        __syncthreads();
        if (*s_nan != 0) {
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                acc[c] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
                const uint64_t token_base = attn_int8_pos_base(p, seq_row, pos);
#pragma unroll
                for (int c = 0; c < kMaxChunks; ++c) {
                    if (static_cast<uint64_t>(c) < chunks) {
                        const uint64_t d = static_cast<uint64_t>(lane) +
                                           static_cast<uint64_t>(c) * 32;
                        if (d < hd) {
                            const uint64_t gi = d / kKvInt8GroupElements;
                            const float scale = kv_int8_load_scale(
                                p.v_cache, token_base,
                                (kvh * p.groups_per_head + gi) * 2);
                            const uint8_t code =
                                p.v_cache[token_base + p.scale_bytes +
                                          kvh * hd + d];
                            acc[c] += static_cast<float>(
                                          static_cast<int8_t>(code)) *
                                      scale;
                        }
                    }
                }
                ++count;
            }
            m = -INFINITY;
            l = static_cast<float>(count);
        }
        if (lane == 0) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            if (static_cast<uint64_t>(c) < chunks) {
                const uint64_t d = static_cast<uint64_t>(lane) +
                                   static_cast<uint64_t>(c) * 32;
                if (d < hd) {
                    s_acc[static_cast<uint64_t>(warp) * hd + d] = acc[c];
                }
            }
        }
        __syncthreads();
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            float max_m = -INFINITY;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                max_m = fmaxf(max_m, s_m[w]);
            }
            float denom = 0.0f;
            float numer = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float mw = s_m[w];
                float scale = 0.0f;
                if (max_m == -INFINITY) {
                    scale = 1.0f;
                } else if (max_m == INFINITY) {
                    scale = (mw == INFINITY) ? 1.0f : 0.0f;
                } else if (mw != -INFINITY) {
                    scale = expf(mw - max_m);
                }
                denom += s_l[w] * scale;
                numer += s_acc[static_cast<uint64_t>(w) * hd + d] * scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + out_base + d, value);
        }
        __syncthreads();
    }
}

/* ---------------- Sparse QSA int8 attention ---------------- */

struct QsaInt8Params {
    const void* q;
    const uint8_t* k_cache;
    const uint8_t* v_cache;
    void* out;
    const int32_t* block_table;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    const int32_t* selected_indices;
    float* partial;
    uint64_t num_tokens;
    uint64_t num_seqs;
    uint64_t max_blocks;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint64_t block_size;
    uint64_t selected_width;
    uint64_t splits;
    uint64_t head_groups;
    float softmax_scale;
    uint64_t groups_per_head;
    uint64_t scale_bytes;
    uint64_t token_bytes;
};

constexpr int kQsaInt8GqaHeadDim = 256;
constexpr int kQsaInt8GqaWarps = 8;

template <int G>
constexpr size_t qsa_int8_gqa_shared_floats() {
    constexpr size_t kWarps = kQsaInt8GqaWarps;
    constexpr size_t kHD = kQsaInt8GqaHeadDim;
    return 3 * static_cast<size_t>(G) * kWarps +
           static_cast<size_t>(G) +
           static_cast<size_t>(G) * kWarps * kHD +
           kWarps * kHD + kWarps + static_cast<size_t>(G);
}

/* GQA-shared int8 QSA attention (head_dim 256, 4 q heads per block). */
template <typename T, int G, bool SPLIT>
__global__ void qsa_attention_int8_gqa_kernel(QsaInt8Params p) {
    constexpr int kWarps = kQsaInt8GqaWarps;
    constexpr int kHD = kQsaInt8GqaHeadDim;
    constexpr int kLaneDims = 8;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_m = reinterpret_cast<float*>(smem_raw);
    float* s_l = s_m + G * kWarps;
    float* s_scale = s_l + G * kWarps;
    float* s_denom = s_scale + G * kWarps;
    float* s_acc = s_denom + G;
    float* s_vfall = s_acc + static_cast<size_t>(G) * kWarps * kHD;
    float* s_vcount = s_vfall + kWarps * kHD;
    int* s_nan = reinterpret_cast<int*>(s_vcount + kWarps);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t nq = p.num_q_heads;
    const uint64_t nkv = p.num_kv_heads;
    uint64_t token = 0;
    uint64_t kvh = 0;
    uint64_t headgroup = 0;
    uint64_t split = 0;
    if constexpr (SPLIT) {
        const uint64_t blocksplit = blockIdx.x;
        split = blocksplit % p.splits;
        uint64_t rest = blocksplit / p.splits;
        headgroup = rest % p.head_groups;
        rest /= p.head_groups;
        kvh = rest % nkv;
        token = rest / nkv;
    } else {
        const uint64_t block = blockIdx.x;
        headgroup = block % p.head_groups;
        const uint64_t rest = block / p.head_groups;
        kvh = rest % nkv;
        token = rest / nkv;
    }
    if (token >= p.num_tokens) {
        return;
    }
    const uint64_t group_size = nq / nkv;
    const uint64_t first_head = kvh * group_size + headgroup * G;
    const T* q = static_cast<const T*>(p.q);
    T* out = static_cast<T*>(p.out);
    uint64_t cursor = 0;
    uint64_t seq = 0;
    for (; seq < p.num_seqs; ++seq) {
        const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
        if (token < cursor + qlen) {
            break;
        }
        cursor += qlen;
    }
    if (seq >= p.num_seqs) {
        if constexpr (SPLIT) {
            for (int h = 0; h < G; ++h) {
                const uint64_t pair = token * nq + first_head + h;
                float* part = p.partial + (pair * p.splits + split) * (kHD + 4);
                if (tid == 0) {
                    part[0] = -INFINITY;
                    part[1] = 0.0f;
                    part[2] = 0.0f;
                    part[3] = 0.0f;
                }
                for (uint64_t d = tid; d < kHD; d += blockDim.x) {
                    part[4 + d] = 0.0f;
                }
            }
        } else {
            for (int h = 0; h < G; ++h) {
                const uint64_t out_base = (token * nq + first_head + h) * kHD;
                for (uint64_t d = tid; d < kHD; d += blockDim.x) {
                    store_float(out + out_base + d, 0.0f);
                }
            }
        }
        return;
    }
    if (tid < static_cast<unsigned>(G)) {
        s_nan[tid] = 0;
    }
    __syncthreads();
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
    const uint64_t seq_row = seq * p.max_blocks;
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(__ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    const unsigned group_index = lane >> 3;
    const uint64_t scale_offset =
        (kvh * p.groups_per_head + group_index) * 2;
    const uint64_t code_base = p.scale_bytes + kvh * kHD + lane * 8;
    float q_reg[G][kLaneDims];
    for (int h = 0; h < G; ++h) {
        const uint64_t q_base = (token * nq + first_head + h) * kHD;
        float tmp[8];
        kv_int8_load8(q + q_base + lane * kLaneDims, tmp);
#pragma unroll
        for (int di = 0; di < kLaneDims; ++di) {
            q_reg[h][di] = tmp[di];
        }
    }
    const int32_t* sel = p.selected_indices + token * p.selected_width;
    uint64_t begin = 0;
    uint64_t end = p.selected_width;
    if constexpr (SPLIT) {
        const uint64_t range = (p.selected_width + p.splits - 1) / p.splits;
        begin = split * range;
        end = (begin + range < p.selected_width) ? (begin + range)
                                                 : p.selected_width;
        if (begin >= p.selected_width) {
            begin = 0;
            end = 0;
        }
    }
    float my_m = -INFINITY;
    float my_l = 0.0f;
    int my_nan = 0;
    float acc[G][kLaneDims];
#pragma unroll
    for (int h = 0; h < G; ++h) {
#pragma unroll
        for (int di = 0; di < kLaneDims; ++di) {
            acc[h][di] = 0.0f;
        }
    }
    for (uint64_t j = begin + warp; j < end; j += kWarps) {
        const int32_t entry = sel[j];
        if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
            continue;
        }
        const uint64_t pos = static_cast<uint64_t>(entry);
        const uint64_t token_base = kv_int8_token_base(
            p.block_table, seq_row, pos, bs, bs_pow2, bs_shift, p.token_bytes);
        const float k_scale =
            kv_int8_load_scale(p.k_cache, token_base, scale_offset);
        float k_reg[kLaneDims];
        kv_int8_unpack8(p.k_cache + token_base + code_base, k_reg);
        float dot[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                d = fmaf(q_reg[h][di], k_reg[di], d);
            }
            dot[h] = d * k_scale;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                dot[h] += __shfl_xor_sync(0xFFFFFFFFu, dot[h], off);
            }
        }
        float my_score = 0.0f;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if (lane == static_cast<unsigned>(h)) {
                my_score = dot[h] * p.softmax_scale;
            }
        }
        float my_alpha = 1.0f;
        float my_beta = -0.0f;
        if (lane < static_cast<unsigned>(G)) {
            const float score = my_score;
            if (isnan(score)) {
                my_nan = 1;
            } else if (score == INFINITY) {
                if (my_m != INFINITY) {
                    my_m = INFINITY;
                    my_l = 0.0f;
                    my_alpha = 0.0f;
                    my_beta = 1.0f;
                } else {
                    my_alpha = 1.0f;
                    my_beta = 1.0f;
                }
                my_l += 1.0f;
            } else if (score == -INFINITY) {
                if (my_m == -INFINITY) {
                    my_l += 1.0f;
                    my_alpha = 1.0f;
                    my_beta = 1.0f;
                }
            } else if (my_m == INFINITY) {
            } else {
                const float new_m = fmaxf(my_m, score);
                my_alpha = (my_m == -INFINITY) ? 0.0f : __expf(my_m - new_m);
                my_beta = __expf(score - new_m);
                my_l = my_l * my_alpha + my_beta;
                my_m = new_m;
            }
        }
        const float v_scale =
            kv_int8_load_scale(p.v_cache, token_base, scale_offset);
        float v_reg[kLaneDims];
        kv_int8_unpack8(p.v_cache + token_base + code_base, v_reg);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float alpha = __shfl_sync(0xFFFFFFFFu, my_alpha, h);
            const float beta = __shfl_sync(0xFFFFFFFFu, my_beta, h);
            if ((__float_as_uint(beta) & 0x80000000u) != 0u) {
                continue;
            }
            const float weighted = beta * v_scale;
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                acc[h][di] = fmaf(weighted, v_reg[di], acc[h][di] * alpha);
            }
        }
    }
    if (my_nan != 0 && lane < static_cast<unsigned>(G)) {
        atomicExch(&s_nan[lane], 1);
    }
    if (lane < static_cast<unsigned>(G)) {
        s_m[lane * kWarps + warp] = my_m;
        s_l[lane * kWarps + warp] = my_l;
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const uint64_t row = static_cast<uint64_t>(h * kWarps + warp) * kHD;
#pragma unroll
        for (int di = 0; di < kLaneDims; ++di) {
            s_acc[row + lane * kLaneDims + di] = acc[h][di];
        }
    }
    __syncthreads();
    bool any_nan = false;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        if (s_nan[h] != 0) {
            any_nan = true;
        }
    }
    if constexpr (!SPLIT) {
        if (any_nan) {
            float vacc[kLaneDims];
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                vacc[di] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t j = warp; j < p.selected_width; j += kWarps) {
                const int32_t entry = sel[j];
                if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                    continue;
                }
                const uint64_t pos = static_cast<uint64_t>(entry);
                const uint64_t token_base = kv_int8_token_base(
                    p.block_table, seq_row, pos, bs, bs_pow2, bs_shift,
                    p.token_bytes);
                const float v_scale =
                    kv_int8_load_scale(p.v_cache, token_base, scale_offset);
                float v_reg[kLaneDims];
                kv_int8_unpack8(p.v_cache + token_base + code_base, v_reg);
#pragma unroll
                for (int di = 0; di < kLaneDims; ++di) {
                    vacc[di] += v_reg[di] * v_scale;
                }
                ++count;
            }
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                s_vfall[static_cast<uint64_t>(warp) * kHD +
                        lane * kLaneDims + di] = vacc[di];
            }
            if (lane == 0) {
                s_vcount[warp] = static_cast<float>(count);
            }
            __syncthreads();
        }
    }
    if (tid < static_cast<unsigned>(G)) {
        const int h = static_cast<int>(tid);
        float max_m = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            max_m = fmaxf(max_m, s_m[h * kWarps + w]);
        }
        float denom = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float mw = s_m[h * kWarps + w];
            float scale = 0.0f;
            if (max_m == -INFINITY) {
                scale = 1.0f;
            } else if (max_m == INFINITY) {
                scale = (mw == INFINITY) ? 1.0f : 0.0f;
            } else if (mw != -INFINITY) {
                scale = __expf(mw - max_m);
            }
            s_scale[h * kWarps + w] = scale;
            denom += s_l[h * kWarps + w] * scale;
        }
        s_denom[h] = denom;
        if constexpr (SPLIT) {
            const uint64_t pair = token * nq + first_head + h;
            float* part = p.partial + (pair * p.splits + split) * (kHD + 4);
            if (s_nan[h] != 0) {
                part[0] = -INFINITY;
                part[1] = 0.0f;
                part[2] = 1.0f;
                part[3] = 0.0f;
            } else {
                part[0] = max_m;
                part[1] = denom;
                part[2] = 0.0f;
                part[3] = 0.0f;
            }
        }
    }
    __syncthreads();
    /* Output / partial accumulation per head and lane's 8 dims. */
#pragma unroll
    for (int h = 0; h < G; ++h) {
        if (s_nan[h] != 0) {
            if constexpr (SPLIT) {
                const uint64_t pair = token * nq + first_head + h;
                float* part =
                    p.partial + (pair * p.splits + split) * (kHD + 4);
#pragma unroll
                for (int di = 0; di < kLaneDims; ++di) {
                    part[4 + lane * kLaneDims + di] = 0.0f;
                }
            } else {
                float numer[kLaneDims];
#pragma unroll
                for (int di = 0; di < kLaneDims; ++di) {
                    numer[di] = 0.0f;
                }
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    const uint64_t row =
                        static_cast<uint64_t>(w) * kHD + lane * kLaneDims;
#pragma unroll
                    for (int di = 0; di < kLaneDims; ++di) {
                        numer[di] += s_vfall[row + di];
                    }
                }
                float denom = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    denom += s_vcount[w];
                }
                float values[kLaneDims];
#pragma unroll
                for (int di = 0; di < kLaneDims; ++di) {
                    values[di] = denom > 0.0f ? numer[di] / denom : 0.0f;
                }
                const uint64_t out_base = (token * nq + first_head + h) * kHD;
                kv_int8_store8(out + out_base + lane * kLaneDims, values);
            }
            continue;
        }
        float numer[kLaneDims];
#pragma unroll
        for (int di = 0; di < kLaneDims; ++di) {
            numer[di] = 0.0f;
        }
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float scale = s_scale[h * kWarps + w];
            const uint64_t row = static_cast<uint64_t>(h * kWarps + w) * kHD +
                                 lane * kLaneDims;
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                numer[di] += s_acc[row + di] * scale;
            }
        }
        if constexpr (SPLIT) {
            const uint64_t pair = token * nq + first_head + h;
            float* part = p.partial + (pair * p.splits + split) * (kHD + 4);
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                part[4 + lane * kLaneDims + di] = numer[di];
            }
        } else {
            const float denom = s_denom[h];
            float values[kLaneDims];
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                values[di] = denom > 0.0f ? numer[di] / denom : 0.0f;
            }
            const uint64_t out_base = (token * nq + first_head + h) * kHD;
            kv_int8_store8(out + out_base + lane * kLaneDims, values);
        }
    }
}

/* Generic QSA int8 attention for arbitrary head_dim % 64 == 0 geometry.
 * One block per (token, q_head), eight warps splitting selected positions. */
template <typename T>
__global__ void qsa_attention_int8_generic_kernel(QsaInt8Params p) {
    constexpr int kWarps = 8;
    constexpr int kMaxChunks = 32;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const uint64_t hd = p.head_dim;
    float* s_m = reinterpret_cast<float*>(smem_raw);
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + kWarps * hd);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    T* out = static_cast<T*>(p.out);
    const uint64_t chunks = (hd + 31) / 32;
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs;
         pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t out_base = pair * hd;
        uint64_t cursor = 0;
        uint64_t seq = 0;
        for (; seq < p.num_seqs; ++seq) {
            const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
            if (token < cursor + qlen) {
                break;
            }
            cursor += qlen;
        }
        if (seq >= p.num_seqs) {
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            continue;
        }
        if (tid == 0) {
            *s_nan = 0;
        }
        __syncthreads();
        const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
        const uint64_t seq_row = seq * p.max_blocks;
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        const uint64_t bs = p.block_size;
        const bool bs_pow2 = (bs & (bs - 1)) == 0;
        const unsigned bs_shift =
            bs_pow2 ? static_cast<unsigned>(
                          __ffsll(static_cast<long long>(bs)) - 1)
                    : 0u;
        const int32_t* sel = p.selected_indices + token * p.selected_width;
        float q_reg[kMaxChunks];
        float acc[kMaxChunks];
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            q_reg[c] = 0.0f;
            acc[c] = 0.0f;
        }
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            if (static_cast<uint64_t>(c) < chunks) {
                const uint64_t d = static_cast<uint64_t>(lane) +
                                   static_cast<uint64_t>(c) * 32;
                if (d < hd) {
                    q_reg[c] = to_float(q[out_base + d]);
                }
            }
        }
        float m = -INFINITY;
        float l = 0.0f;
        bool nan_local = false;
        for (uint64_t j = warp; j < p.selected_width; j += kWarps) {
            const int32_t entry = sel[j];
            if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                continue;
            }
            const uint64_t pos = static_cast<uint64_t>(entry);
            const uint64_t token_base = kv_int8_token_base(
                p.block_table, seq_row, pos, bs, bs_pow2, bs_shift,
                p.token_bytes);
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                if (static_cast<uint64_t>(c) < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        const uint64_t gi = d / kKvInt8GroupElements;
                        const float scale = kv_int8_load_scale(
                            p.k_cache, token_base,
                            (kvh * p.groups_per_head + gi) * 2);
                        const uint8_t code = p.k_cache[token_base +
                                                       p.scale_bytes +
                                                       kvh * hd + d];
                        dot = fmaf(q_reg[c],
                                   static_cast<float>(
                                       static_cast<int8_t>(code)) *
                                       scale,
                                   dot);
                    }
                }
            }
            const float score =
                warp_all_reduce_sum_f32(dot) * p.softmax_scale;
            if (isnan(score)) {
                nan_local = true;
                continue;
            }
            float alpha = 1.0f;
            float beta = 0.0f;
            bool need_v = false;
            if (score == INFINITY) {
                if (m != INFINITY) {
                    m = INFINITY;
                    l = 0.0f;
#pragma unroll
                    for (int c = 0; c < kMaxChunks; ++c) {
                        acc[c] = 0.0f;
                    }
                }
                l += 1.0f;
                alpha = 1.0f;
                beta = 1.0f;
                need_v = true;
            } else if (score == -INFINITY) {
                if (m == -INFINITY) {
                    l += 1.0f;
                    alpha = 1.0f;
                    beta = 1.0f;
                    need_v = true;
                }
            } else if (m == INFINITY) {
                need_v = false;
            } else {
                const float new_m = fmaxf(m, score);
                alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
                beta = expf(score - new_m);
                l = l * alpha + beta;
                m = new_m;
                need_v = true;
            }
            if (need_v) {
#pragma unroll
                for (int c = 0; c < kMaxChunks; ++c) {
                    if (static_cast<uint64_t>(c) < chunks) {
                        const uint64_t d = static_cast<uint64_t>(lane) +
                                           static_cast<uint64_t>(c) * 32;
                        if (d < hd) {
                            const uint64_t gi = d / kKvInt8GroupElements;
                            const float scale = kv_int8_load_scale(
                                p.v_cache, token_base,
                                (kvh * p.groups_per_head + gi) * 2);
                            const uint8_t code =
                                p.v_cache[token_base + p.scale_bytes +
                                          kvh * hd + d];
                            acc[c] = fmaf(
                                beta,
                                static_cast<float>(
                                    static_cast<int8_t>(code)) *
                                    scale,
                                acc[c] * alpha);
                        }
                    }
                }
            }
        }
        if (nan_local) {
            atomicExch(s_nan, 1);
        }
        if (lane == 0) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            if (static_cast<uint64_t>(c) < chunks) {
                const uint64_t d = static_cast<uint64_t>(lane) +
                                   static_cast<uint64_t>(c) * 32;
                if (d < hd) {
                    s_acc[static_cast<uint64_t>(warp) * hd + d] = acc[c];
                }
            }
        }
        __syncthreads();
        if (*s_nan != 0) {
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                acc[c] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t j = warp; j < p.selected_width; j += kWarps) {
                const int32_t entry = sel[j];
                if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                    continue;
                }
                const uint64_t pos = static_cast<uint64_t>(entry);
                const uint64_t token_base = kv_int8_token_base(
                    p.block_table, seq_row, pos, bs, bs_pow2, bs_shift,
                    p.token_bytes);
#pragma unroll
                for (int c = 0; c < kMaxChunks; ++c) {
                    if (static_cast<uint64_t>(c) < chunks) {
                        const uint64_t d = static_cast<uint64_t>(lane) +
                                           static_cast<uint64_t>(c) * 32;
                        if (d < hd) {
                            const uint64_t gi = d / kKvInt8GroupElements;
                            const float scale = kv_int8_load_scale(
                                p.v_cache, token_base,
                                (kvh * p.groups_per_head + gi) * 2);
                            const uint8_t code =
                                p.v_cache[token_base + p.scale_bytes +
                                          kvh * hd + d];
                            acc[c] += static_cast<float>(
                                          static_cast<int8_t>(code)) *
                                      scale;
                        }
                    }
                }
                ++count;
            }
            if (lane == 0) {
                s_m[warp] = -INFINITY;
                s_l[warp] = static_cast<float>(count);
            }
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                if (static_cast<uint64_t>(c) < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        s_acc[static_cast<uint64_t>(warp) * hd + d] = acc[c];
                    }
                }
            }
            __syncthreads();
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                float denom = 0.0f;
                float numer = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    denom += s_l[w];
                    numer += s_acc[static_cast<uint64_t>(w) * hd + d];
                }
                const float value = denom > 0.0f ? numer / denom : 0.0f;
                store_float(out + out_base + d, value);
            }
            continue;
        }
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            float max_m = -INFINITY;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                max_m = fmaxf(max_m, s_m[w]);
            }
            float denom = 0.0f;
            float numer = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float mw = s_m[w];
                float scale = 0.0f;
                if (max_m == -INFINITY) {
                    scale = 1.0f;
                } else if (max_m == INFINITY) {
                    scale = (mw == INFINITY) ? 1.0f : 0.0f;
                } else if (mw != -INFINITY) {
                    scale = expf(mw - max_m);
                }
                denom += s_l[w] * scale;
                numer += s_acc[static_cast<uint64_t>(w) * hd + d] * scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + out_base + d, value);
        }
        __syncthreads();
    }
}

/* Merges split QSA int8 partials (GQA split path). Partial layout matches the
 * fp16/bf16 QSA kernels: [m, l, nan_flag, pad, acc[head_dim]] per split. */
template <typename T>
__global__ void qsa_attention_int8_merge_kernel(QsaInt8Params p) {
    constexpr int kWarps = kQsaInt8GqaWarps;
    constexpr int kMaxChunks = 32;
    const uint64_t hd = p.head_dim;
    const uint64_t chunks = (hd + 31) / 32;
    __shared__ float split_m[kQsaAttentionMaxSplits];
    __shared__ float split_l[kQsaAttentionMaxSplits];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + kWarps * hd);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    T* out = static_cast<T*>(p.out);
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs;
         pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t out_base = pair * hd;
        uint64_t cursor = 0;
        uint64_t seq = 0;
        for (; seq < p.num_seqs; ++seq) {
            const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
            if (token < cursor + qlen) {
                break;
            }
            cursor += qlen;
        }
        if (seq >= p.num_seqs) {
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            continue;
        }
        if (tid == 0) {
            int any_nan = 0;
            for (uint64_t s = 0; s < p.splits; ++s) {
                const float* part =
                    p.partial + (pair * p.splits + s) * (hd + 4);
                if (part[2] != 0.0f) {
                    any_nan = 1;
                }
            }
            *s_nan = any_nan;
        }
        __syncthreads();
        if (*s_nan != 0) {
            const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
            const uint64_t seq_row = seq * p.max_blocks;
            const uint64_t group = p.num_q_heads / p.num_kv_heads;
            const uint64_t kvh = head / group;
            const uint64_t bs = p.block_size;
            const bool bs_pow2 = (bs & (bs - 1)) == 0;
            const unsigned bs_shift =
                bs_pow2
                    ? static_cast<unsigned>(
                          __ffsll(static_cast<long long>(bs)) - 1)
                    : 0u;
            const int32_t* sel =
                p.selected_indices + token * p.selected_width;
            float acc[kMaxChunks];
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                acc[c] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t j = warp; j < p.selected_width; j += kWarps) {
                const int32_t entry = sel[j];
                if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                    continue;
                }
                const uint64_t pos = static_cast<uint64_t>(entry);
                const uint64_t token_base = kv_int8_token_base(
                    p.block_table, seq_row, pos, bs, bs_pow2, bs_shift,
                    p.token_bytes);
#pragma unroll
                for (int c = 0; c < kMaxChunks; ++c) {
                    if (static_cast<uint64_t>(c) < chunks) {
                        const uint64_t d = static_cast<uint64_t>(lane) +
                                           static_cast<uint64_t>(c) * 32;
                        if (d < hd) {
                            const uint64_t gi = d / kKvInt8GroupElements;
                            const float scale = kv_int8_load_scale(
                                p.v_cache, token_base,
                                (kvh * p.groups_per_head + gi) * 2);
                            const uint8_t code =
                                p.v_cache[token_base + p.scale_bytes +
                                          kvh * hd + d];
                            acc[c] += static_cast<float>(
                                          static_cast<int8_t>(code)) *
                                      scale;
                        }
                    }
                }
                ++count;
            }
            if (lane == 0) {
                s_m[warp] = -INFINITY;
                s_l[warp] = static_cast<float>(count);
            }
#pragma unroll
            for (int c = 0; c < kMaxChunks; ++c) {
                if (static_cast<uint64_t>(c) < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        s_acc[static_cast<uint64_t>(warp) * hd + d] = acc[c];
                    }
                }
            }
            __syncthreads();
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                float denom = 0.0f;
                float numer = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    denom += s_l[w];
                    numer += s_acc[static_cast<uint64_t>(w) * hd + d];
                }
                const float value = denom > 0.0f ? numer / denom : 0.0f;
                store_float(out + out_base + d, value);
            }
            continue;
        }
        if (tid < p.splits) {
            const float* part =
                p.partial + (pair * p.splits + tid) * (hd + 4);
            split_m[tid] = part[0];
            split_l[tid] = part[1];
        }
        __syncthreads();
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            float max_m = -INFINITY;
            for (uint64_t s = 0; s < p.splits; ++s) {
                max_m = fmaxf(max_m, split_m[s]);
            }
            float denom = 0.0f;
            float numer = 0.0f;
            for (uint64_t s = 0; s < p.splits; ++s) {
                const float mw = split_m[s];
                float scale = 0.0f;
                if (max_m == -INFINITY) {
                    scale = 1.0f;
                } else if (max_m == INFINITY) {
                    scale = (mw == INFINITY) ? 1.0f : 0.0f;
                } else if (mw != -INFINITY) {
                    scale = expf(mw - max_m);
                }
                const float* part =
                    p.partial + (pair * p.splits + s) * (hd + 4);
                denom += split_l[s] * scale;
                numer += part[4 + d] * scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + out_base + d, value);
        }
        __syncthreads();
    }
}

AttnInt8Params make_attn_int8_params(const void* q,
                                     const void* k_cache,
                                     const void* v_cache,
                                     void* out,
                                     const int32_t* block_table,
                                     const uint32_t* seq_lens,
                                     const uint32_t* query_lens,
                                     uint64_t num_tokens,
                                     uint64_t num_seqs,
                                     uint64_t max_blocks,
                                     uint64_t num_blocks,
                                     uint64_t num_q_heads,
                                     uint64_t num_kv_heads,
                                     uint64_t head_dim,
                                     uint64_t block_size,
                                     float softmax_scale,
                                     int32_t sliding_window,
                                     int causal,
                                     int decode,
                                     const KvInt8LayoutInfo& layout) {
    AttnInt8Params p{};
    p.q = q;
    p.k_cache = static_cast<const uint8_t*>(k_cache);
    p.v_cache = static_cast<const uint8_t*>(v_cache);
    p.out = out;
    p.block_table = block_table;
    p.seq_lens = seq_lens;
    p.query_lens = query_lens;
    p.num_tokens = num_tokens;
    p.num_seqs = num_seqs;
    p.max_blocks = max_blocks;
    p.num_blocks = num_blocks;
    p.num_q_heads = num_q_heads;
    p.num_kv_heads = num_kv_heads;
    p.head_dim = head_dim;
    p.block_size = block_size;
    p.softmax_scale = softmax_scale;
    p.sliding_window = sliding_window;
    p.causal = causal;
    p.decode = decode;
    p.groups_per_head = layout.groups_per_head;
    p.scale_bytes = layout.scale_bytes;
    p.token_bytes = layout.token_bytes;
    const uint64_t bs = block_size;
    p.bs_pow2 = (bs & (bs - 1)) == 0;
    p.bs_shift = 0;
    if (p.bs_pow2) {
        uint64_t tmp = bs;
        while (tmp > 1) {
            tmp >>= 1;
            p.bs_shift += 1;
        }
    }
    return p;
}

QsaInt8Params make_qsa_int8_params(const void* q,
                                   const void* k_cache,
                                   const void* v_cache,
                                   void* out,
                                   const int32_t* block_table,
                                   const uint32_t* seq_lens,
                                   const uint32_t* query_lens,
                                   const int32_t* selected_indices,
                                   float* partial,
                                   uint64_t num_tokens,
                                   uint64_t num_seqs,
                                   uint64_t max_blocks,
                                   uint64_t num_q_heads,
                                   uint64_t num_kv_heads,
                                   uint64_t head_dim,
                                   uint64_t block_size,
                                   uint64_t selected_width,
                                   uint64_t splits,
                                   uint64_t head_groups,
                                   float softmax_scale,
                                   const KvInt8LayoutInfo& layout) {
    QsaInt8Params p{};
    p.q = q;
    p.k_cache = static_cast<const uint8_t*>(k_cache);
    p.v_cache = static_cast<const uint8_t*>(v_cache);
    p.out = out;
    p.block_table = block_table;
    p.seq_lens = seq_lens;
    p.query_lens = query_lens;
    p.selected_indices = selected_indices;
    p.partial = partial;
    p.num_tokens = num_tokens;
    p.num_seqs = num_seqs;
    p.max_blocks = max_blocks;
    p.num_q_heads = num_q_heads;
    p.num_kv_heads = num_kv_heads;
    p.head_dim = head_dim;
    p.block_size = block_size;
    p.selected_width = selected_width;
    p.splits = splits;
    p.head_groups = head_groups;
    p.softmax_scale = softmax_scale;
    p.groups_per_head = layout.groups_per_head;
    p.scale_bytes = layout.scale_bytes;
    p.token_bytes = layout.token_bytes;
    return p;
}

}  // namespace

bool kv_int8_layout(uint64_t num_kv_heads,
                    uint64_t head_dim,
                    KvInt8LayoutInfo* out) {
    if (out == nullptr || num_kv_heads == 0 || head_dim == 0 ||
        (head_dim % kKvInt8GroupElements) != 0) {
        return false;
    }
    const uint64_t groups_per_head = head_dim / kKvInt8GroupElements;
    if (num_kv_heads > std::numeric_limits<uint64_t>::max() / groups_per_head) {
        return false;
    }
    const uint64_t groups_total = num_kv_heads * groups_per_head;
    if (groups_total > std::numeric_limits<uint64_t>::max() / 2) {
        return false;
    }
    const uint64_t scale_bytes = groups_total * 2;
    if (num_kv_heads > std::numeric_limits<uint64_t>::max() / head_dim) {
        return false;
    }
    const uint64_t code_bytes = num_kv_heads * head_dim;
    if (scale_bytes > std::numeric_limits<uint64_t>::max() - code_bytes) {
        return false;
    }
    out->groups_per_head = groups_per_head;
    out->groups_total = groups_total;
    out->scale_bytes = scale_bytes;
    out->code_bytes = code_bytes;
    out->token_bytes = scale_bytes + code_bytes;
    return true;
}

KestrelStatus launch_kv_cache_write_int8(uint32_t compute_dtype,
                                         const void* k,
                                         const void* v,
                                         void* k_cache,
                                         void* v_cache,
                                         const int32_t* slot_mapping,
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
    KvInt8LayoutInfo layout{};
    if (!kv_int8_layout(num_kv_heads, head_dim, &layout)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (num_tokens >
        std::numeric_limits<uint64_t>::max() / num_kv_heads) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const uint64_t total_rows = num_tokens * num_kv_heads;
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(total_rows));
    switch (compute_dtype) {
        case KESTREL_DTYPE_F32:
            kv_cache_write_int8_rows_kernel<float>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const float*>(k),
                    static_cast<const float*>(v),
                    static_cast<uint8_t*>(k_cache),
                    static_cast<uint8_t*>(v_cache), slot_mapping, total_rows,
                    num_kv_heads, head_dim, layout.groups_per_head,
                    layout.scale_bytes, layout.token_bytes);
            break;
        case KESTREL_DTYPE_F16:
            kv_cache_write_int8_rows_kernel<__half>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const __half*>(k),
                    static_cast<const __half*>(v),
                    static_cast<uint8_t*>(k_cache),
                    static_cast<uint8_t*>(v_cache), slot_mapping, total_rows,
                    num_kv_heads, head_dim, layout.groups_per_head,
                    layout.scale_bytes, layout.token_bytes);
            break;
        case KESTREL_DTYPE_BF16:
            kv_cache_write_int8_rows_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k),
                    static_cast<const __nv_bfloat16*>(v),
                    static_cast<uint8_t*>(k_cache),
                    static_cast<uint8_t*>(v_cache), slot_mapping, total_rows,
                    num_kv_heads, head_dim, layout.groups_per_head,
                    layout.scale_bytes, layout.token_bytes);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_paged_attention_prefill_int8(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    void* out,
    const int32_t* block_table,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    uint32_t compute_dtype,
    uint64_t num_tokens,
    uint64_t num_seqs,
    uint64_t max_blocks,
    uint64_t num_blocks,
    uint64_t num_q_heads,
    uint64_t num_kv_heads,
    uint64_t head_dim,
    uint64_t block_size,
    float softmax_scale,
    int32_t sliding_window,
    int causal,
    cudaStream_t stream) {
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    KvInt8LayoutInfo layout{};
    if (!kv_int8_layout(num_kv_heads, head_dim, &layout)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (head_dim > 1024 || (head_dim % 32) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    AttnInt8Params p = make_attn_int8_params(
        q, k_cache, v_cache, out, block_table, seq_lens, query_lens,
        num_tokens, num_seqs, max_blocks, num_blocks, num_q_heads,
        num_kv_heads, head_dim, block_size, softmax_scale, sliding_window,
        causal, 0, layout);
    const uint64_t pairs = num_tokens * num_q_heads;
    const unsigned blocks =
        pairs > 65535u ? 65535u : static_cast<unsigned>(pairs);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    static thread_local DynamicSharedKernelCache shared_cache{};
    const bool hd256 = head_dim == 256;
    const uint64_t shared_floats =
        hd256 ? (2 * 8 + 8 * 256 + 1) : (2 * 8 + 8 * head_dim + 1);
    const size_t shared_bytes =
        static_cast<size_t>(shared_floats) * sizeof(float);
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
#define KESTREL_LAUNCH_PREFILL_INT8(T)                                    \
    do {                                                                   \
        if (hd256) {                                                       \
            KestrelStatus shared_status = ensure_kernel_dynamic_shared(     \
                reinterpret_cast<const void*>(                             \
                    attention_prefill_int8_256_kernel<T>),                 \
                shared_bytes, max_shared, &shared_cache);                  \
            if (shared_status != KESTREL_OK) {                             \
                return shared_status;                                      \
            }                                                              \
            attention_prefill_int8_256_kernel<T>                           \
                <<<blocks, 256, shared_bytes, stream>>>(p);                \
        } else {                                                           \
            KestrelStatus shared_status = ensure_kernel_dynamic_shared(     \
                reinterpret_cast<const void*>(                             \
                    attention_prefill_int8_generic_kernel<T>),             \
                shared_bytes, max_shared, &shared_cache);                  \
            if (shared_status != KESTREL_OK) {                             \
                return shared_status;                                      \
            }                                                              \
            attention_prefill_int8_generic_kernel<T>                       \
                <<<blocks, 256, shared_bytes, stream>>>(p);                \
        }                                                                  \
    } while (0)
    switch (compute_dtype) {
        case KESTREL_DTYPE_F32:
            KESTREL_LAUNCH_PREFILL_INT8(float);
            break;
        case KESTREL_DTYPE_F16:
            KESTREL_LAUNCH_PREFILL_INT8(__half);
            break;
        case KESTREL_DTYPE_BF16:
            KESTREL_LAUNCH_PREFILL_INT8(__nv_bfloat16);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
#undef KESTREL_LAUNCH_PREFILL_INT8
    return check_kernel_launch();
}

KestrelStatus launch_paged_attention_decode_int8(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    void* out,
    const int32_t* block_table,
    const uint32_t* seq_lens,
    uint32_t compute_dtype,
    uint64_t num_tokens,
    uint64_t max_blocks,
    uint64_t num_blocks,
    uint64_t num_q_heads,
    uint64_t num_kv_heads,
    uint64_t head_dim,
    uint64_t block_size,
    float softmax_scale,
    int32_t sliding_window,
    int causal,
    cudaStream_t stream) {
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    KvInt8LayoutInfo layout{};
    if (!kv_int8_layout(num_kv_heads, head_dim, &layout)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (head_dim > 1024 || (head_dim % 32) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    AttnInt8Params p = make_attn_int8_params(
        q, k_cache, v_cache, out, block_table, seq_lens, nullptr, num_tokens,
        num_tokens, max_blocks, num_blocks, num_q_heads, num_kv_heads,
        head_dim, block_size, softmax_scale, sliding_window, causal, 1,
        layout);
    const uint64_t pairs = num_tokens * num_q_heads;
    const unsigned blocks =
        pairs > 65535u ? 65535u : static_cast<unsigned>(pairs);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    static thread_local DynamicSharedKernelCache shared_cache{};
    const bool hd256 = head_dim == 256;
    const uint64_t shared_floats =
        hd256 ? (2 * 8 + 8 * 256) : (2 * 8 + 8 * head_dim);
    const size_t shared_bytes =
        static_cast<size_t>(shared_floats) * sizeof(float);
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
#define KESTREL_LAUNCH_DECODE_INT8(T)                                     \
    do {                                                                  \
        if (hd256) {                                                      \
            KestrelStatus shared_status = ensure_kernel_dynamic_shared(    \
                reinterpret_cast<const void*>(                            \
                    attention_decode_int8_256_kernel<T>),                 \
                shared_bytes, max_shared, &shared_cache);                 \
            if (shared_status != KESTREL_OK) {                            \
                return shared_status;                                     \
            }                                                             \
            attention_decode_int8_256_kernel<T>                           \
                <<<blocks, 256, shared_bytes, stream>>>(p);               \
        } else {                                                          \
            KestrelStatus shared_status = ensure_kernel_dynamic_shared(    \
                reinterpret_cast<const void*>(                            \
                    attention_decode_int8_generic_kernel<T>),             \
                shared_bytes, max_shared, &shared_cache);                 \
            if (shared_status != KESTREL_OK) {                            \
                return shared_status;                                     \
            }                                                             \
            attention_decode_int8_generic_kernel<T>                       \
                <<<blocks, 256, shared_bytes, stream>>>(p);               \
        }                                                                 \
    } while (0)
    switch (compute_dtype) {
        case KESTREL_DTYPE_F32:
            KESTREL_LAUNCH_DECODE_INT8(float);
            break;
        case KESTREL_DTYPE_F16:
            KESTREL_LAUNCH_DECODE_INT8(__half);
            break;
        case KESTREL_DTYPE_BF16:
            KESTREL_LAUNCH_DECODE_INT8(__nv_bfloat16);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
#undef KESTREL_LAUNCH_DECODE_INT8
    return check_kernel_launch();
}

#include "kernels_qsa_int8_decode.inc"

KestrelStatus launch_qsa_attention_int8(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    void* out,
    const int32_t* block_table,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    const int32_t* selected_indices,
    uint32_t dtype,
    uint64_t num_tokens,
    uint64_t num_seqs,
    uint64_t max_blocks,
    uint64_t num_blocks,
    uint64_t num_q_heads,
    uint64_t num_kv_heads,
    uint64_t head_dim,
    uint64_t block_size,
    uint64_t selected_width,
    float softmax_scale,
    uint64_t split_count,
    float* split_workspace,
    size_t split_workspace_floats,
    cudaStream_t stream) {
    (void)num_blocks;
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    KvInt8LayoutInfo layout{};
    if (!kv_int8_layout(num_kv_heads, head_dim, &layout)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    {
        KestrelStatus fast_status = launch_qsa_int8_decode_fast(
            q, static_cast<const uint8_t*>(k_cache),
            static_cast<const uint8_t*>(v_cache), out, block_table, seq_lens,
            query_lens, selected_indices, dtype, num_tokens, num_seqs,
            max_blocks, num_q_heads, num_kv_heads, head_dim, block_size,
            selected_width, softmax_scale, layout, split_workspace,
            split_workspace_floats, stream);
        if (fast_status != KESTREL_ERR_UNSUPPORTED) {
            return fast_status;
        }
    }
    if (head_dim > 1024 || (head_dim % 32) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t pairs = num_tokens * num_q_heads;
    const uint64_t group_size =
        (num_kv_heads > 0 && (num_q_heads % num_kv_heads) == 0)
            ? (num_q_heads / num_kv_heads)
            : 0;
    const bool gqa_shape =
        head_dim == kQsaInt8GqaHeadDim && group_size >= 4 &&
        (group_size % 4) == 0;
    uint64_t max_kv = 0;
    if (num_tokens >= 8 && num_seqs == 1 && num_q_heads == 16 &&
        num_kv_heads == 2 && head_dim == 256 && split_count == 1 &&
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
        max_blocks <= std::numeric_limits<uint64_t>::max() / block_size &&
        (max_kv = max_blocks * block_size) > 4096ull &&
        max_kv <= 0xFFFFFFFEull) {
        KestrelStatus direct_status = launch_qsa_attention_direct_int8(
            q, k_cache, v_cache, out, block_table, seq_lens, query_lens,
            selected_indices, dtype, num_tokens, num_seqs, max_blocks,
            block_size, num_q_heads, num_kv_heads, head_dim, selected_width,
            softmax_scale, layout.scale_bytes, layout.token_bytes,
            layout.groups_per_head, stream);
        if (direct_status != KESTREL_ERR_UNSUPPORTED) {
            return direct_status;
        }
    }
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    static thread_local DynamicSharedKernelCache shared_cache{};
    if (gqa_shape) {
        constexpr int G = 4;
        const uint64_t head_groups = group_size / G;
        const uint64_t base_blocks = num_tokens * num_kv_heads * head_groups;
        uint64_t blocks64 = base_blocks;
        if (split_count > 1) {
            if (split_count > kQsaAttentionMaxSplits ||
                split_workspace == nullptr ||
                base_blocks > std::numeric_limits<uint64_t>::max() /
                                  split_count) {
                return KESTREL_ERR_INVALID_ARG;
            }
            const uint64_t needed = qsa_attention_split_workspace_floats(
                pairs, split_count, head_dim);
            if (needed == 0 || needed > split_workspace_floats) {
                return KESTREL_ERR_INVALID_ARG;
            }
            blocks64 = base_blocks * split_count;
        }
        if (blocks64 == 0 ||
            blocks64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const size_t gqa_shared_bytes =
            qsa_int8_gqa_shared_floats<G>() * sizeof(float);
        if (gqa_shared_bytes > max_shared) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        QsaInt8Params p = make_qsa_int8_params(
            q, k_cache, v_cache, out, block_table, seq_lens, query_lens,
            selected_indices, split_count > 1 ? split_workspace : nullptr,
            num_tokens, num_seqs, max_blocks, num_q_heads, num_kv_heads,
            head_dim, block_size, selected_width,
            split_count > 1 ? split_count : 1, head_groups, softmax_scale,
            layout);
        const unsigned blocks = static_cast<unsigned>(blocks64);
#define KESTREL_LAUNCH_QSA_INT8_GQA(T, SPLIT)                              \
    do {                                                                   \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(         \
            reinterpret_cast<const void*>(                                 \
                qsa_attention_int8_gqa_kernel<T, G, SPLIT>),               \
            gqa_shared_bytes, max_shared, &shared_cache);                  \
        if (shared_status != KESTREL_OK) {                                 \
            return shared_status;                                          \
        }                                                                  \
        qsa_attention_int8_gqa_kernel<T, G, SPLIT>                         \
            <<<blocks, kQsaInt8GqaWarps * 32, gqa_shared_bytes, stream>>>(p); \
    } while (0)
        if (split_count > 1) {
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    KESTREL_LAUNCH_QSA_INT8_GQA(float, true);
                    break;
                case KESTREL_DTYPE_F16:
                    KESTREL_LAUNCH_QSA_INT8_GQA(__half, true);
                    break;
                case KESTREL_DTYPE_BF16:
                    KESTREL_LAUNCH_QSA_INT8_GQA(__nv_bfloat16, true);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
        } else {
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    KESTREL_LAUNCH_QSA_INT8_GQA(float, false);
                    break;
                case KESTREL_DTYPE_F16:
                    KESTREL_LAUNCH_QSA_INT8_GQA(__half, false);
                    break;
                case KESTREL_DTYPE_BF16:
                    KESTREL_LAUNCH_QSA_INT8_GQA(__nv_bfloat16, false);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
        }
#undef KESTREL_LAUNCH_QSA_INT8_GQA
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        if (split_count > 1) {
            const size_t merge_shared_floats = 2 * 8 + 8 * head_dim + 1;
            const size_t merge_shared_bytes =
                merge_shared_floats * sizeof(float);
            if (merge_shared_bytes > max_shared) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            const unsigned merge_blocks =
                pairs > 65535u ? 65535u : static_cast<unsigned>(pairs);
            switch (dtype) {
                case KESTREL_DTYPE_F32: {
                    KestrelStatus ms = ensure_kernel_dynamic_shared(
                        reinterpret_cast<const void*>(
                            qsa_attention_int8_merge_kernel<float>),
                        merge_shared_bytes, max_shared, &shared_cache);
                    if (ms != KESTREL_OK) return ms;
                    qsa_attention_int8_merge_kernel<float>
                        <<<merge_blocks, 256, merge_shared_bytes, stream>>>(p);
                    break;
                }
                case KESTREL_DTYPE_F16: {
                    KestrelStatus ms = ensure_kernel_dynamic_shared(
                        reinterpret_cast<const void*>(
                            qsa_attention_int8_merge_kernel<__half>),
                        merge_shared_bytes, max_shared, &shared_cache);
                    if (ms != KESTREL_OK) return ms;
                    qsa_attention_int8_merge_kernel<__half>
                        <<<merge_blocks, 256, merge_shared_bytes, stream>>>(p);
                    break;
                }
                case KESTREL_DTYPE_BF16: {
                    KestrelStatus ms = ensure_kernel_dynamic_shared(
                        reinterpret_cast<const void*>(
                            qsa_attention_int8_merge_kernel<__nv_bfloat16>),
                        merge_shared_bytes, max_shared, &shared_cache);
                    if (ms != KESTREL_OK) return ms;
                    qsa_attention_int8_merge_kernel<__nv_bfloat16>
                        <<<merge_blocks, 256, merge_shared_bytes, stream>>>(p);
                    break;
                }
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
        }
        return check_kernel_launch();
    }
    const size_t shared_floats = 2 * 8 + 8 * head_dim + 1;
    const size_t shared_bytes = shared_floats * sizeof(float);
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    QsaInt8Params p = make_qsa_int8_params(
        q, k_cache, v_cache, out, block_table, seq_lens, query_lens,
        selected_indices, nullptr, num_tokens, num_seqs, max_blocks,
        num_q_heads, num_kv_heads, head_dim, block_size, selected_width, 1, 0,
        softmax_scale, layout);
    const unsigned blocks =
        pairs > 65535u ? 65535u : static_cast<unsigned>(pairs);
#define KESTREL_LAUNCH_QSA_INT8_GENERIC(T)                                \
    do {                                                                  \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(        \
            reinterpret_cast<const void*>(                                \
                qsa_attention_int8_generic_kernel<T>),                    \
            shared_bytes, max_shared, &shared_cache);                     \
        if (shared_status != KESTREL_OK) {                                \
            return shared_status;                                         \
        }                                                                 \
        qsa_attention_int8_generic_kernel<T>                              \
            <<<blocks, 256, shared_bytes, stream>>>(p);                   \
    } while (0)
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            KESTREL_LAUNCH_QSA_INT8_GENERIC(float);
            break;
        case KESTREL_DTYPE_F16:
            KESTREL_LAUNCH_QSA_INT8_GENERIC(__half);
            break;
        case KESTREL_DTYPE_BF16:
            KESTREL_LAUNCH_QSA_INT8_GENERIC(__nv_bfloat16);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
#undef KESTREL_LAUNCH_QSA_INT8_GENERIC
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia