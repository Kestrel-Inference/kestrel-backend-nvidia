#include "kernels.h"

#include "kernels_common.cuh"

#include <cstddef>

namespace kestrel_nvidia {

namespace {

struct AttentionParams {
    const void* q;
    const void* k_cache;
    const void* v_cache;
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
};

__device__ __forceinline__ bool map_token(const AttentionParams& p,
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

__device__ __forceinline__ uint64_t kv_base(const AttentionParams& p,
                                            uint64_t seq_row,
                                            uint64_t kvh,
                                            uint64_t position) {
    const uint64_t block_pos = position / p.block_size;
    const uint64_t offset = position % p.block_size;
    const uint64_t block_id =
        static_cast<uint64_t>(p.block_table[seq_row + block_pos]);
    return ((block_id * p.block_size + offset) * p.num_kv_heads + kvh) *
           p.head_dim;
}

template <typename T>
__device__ __forceinline__ double score_at(const T* q,
                                           const T* k_cache,
                                           const AttentionParams& p,
                                           uint64_t token,
                                           uint64_t head,
                                           uint64_t kvh,
                                           uint64_t q_base,
                                           uint64_t seq_row,
                                           uint64_t position) {
    (void)token;
    (void)head;
    const uint64_t base = kv_base(p, seq_row, kvh, position);
    double dot = 0.0;
    for (uint64_t dim = 0; dim < p.head_dim; ++dim) {
        dot += static_cast<double>(to_float(q[q_base + dim])) *
               static_cast<double>(to_float(k_cache[base + dim]));
    }
    return dot * static_cast<double>(p.softmax_scale);
}

template <typename T>
__global__ void attention_stats_kernel(AttentionParams p, double* stats) {
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const size_t total = static_cast<size_t>(p.num_tokens * p.num_q_heads);
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += grid_stride) {
        const uint64_t token = static_cast<uint64_t>(index) / p.num_q_heads;
        const uint64_t head = static_cast<uint64_t>(index) % p.num_q_heads;
        uint64_t seq = 0;
        uint64_t abs_pos = 0;
        double max_score = 0.0;
        double denominator = 1.0;
        double mode = 2.0;
        if (map_token(p, token, &seq, &abs_pos)) {
            const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
            const uint64_t upper = p.causal != 0 ? abs_pos + 1 : seq_len;
            uint64_t lower = 0;
            if (p.sliding_window > 0) {
                const uint64_t window = static_cast<uint64_t>(p.sliding_window);
                lower = (abs_pos + 1 > window) ? (abs_pos + 1 - window) : 0;
            }
            if (upper > lower) {
                const uint64_t group = p.num_q_heads / p.num_kv_heads;
                const uint64_t kvh = head / group;
                const uint64_t q_base =
                    (token * p.num_q_heads + head) * p.head_dim;
                const uint64_t seq_row = seq * p.max_blocks;
                const uint64_t count = upper - lower;
                max_score = -INFINITY;
                for (uint64_t position = lower; position < upper; ++position) {
                    const double score =
                        score_at(q, k_cache, p, token, head, kvh, q_base,
                                 seq_row, position);
                    if (score > max_score) {
                        max_score = score;
                    }
                }
                if (isinf(max_score) && max_score > 0.0) {
                    uint64_t infinite_count = 0;
                    for (uint64_t position = lower; position < upper;
                         ++position) {
                        const double score =
                            score_at(q, k_cache, p, token, head, kvh, q_base,
                                     seq_row, position);
                        if (isinf(score) && score > 0.0) {
                            ++infinite_count;
                        }
                    }
                    mode = 1.0;
                    denominator = static_cast<double>(infinite_count);
                } else if (isinf(max_score) && max_score < 0.0) {
                    mode = 2.0;
                    denominator = static_cast<double>(count);
                } else {
                    double sum = 0.0;
                    for (uint64_t position = lower; position < upper;
                         ++position) {
                        const double score =
                            score_at(q, k_cache, p, token, head, kvh, q_base,
                                     seq_row, position);
                        sum += exp(score - max_score);
                    }
                    if (sum > 0.0 && isfinite(sum)) {
                        mode = 0.0;
                        denominator = sum;
                    } else {
                        mode = 2.0;
                        denominator = static_cast<double>(count);
                    }
                }
            }
        }
        stats[index * 3] = max_score;
        stats[index * 3 + 1] = denominator;
        stats[index * 3 + 2] = mode;
    }
}

template <typename T>
__global__ void attention_output_kernel(AttentionParams p,
                                        const double* stats) {
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    T* out = static_cast<T*>(p.out);
    const size_t total =
        static_cast<size_t>(p.num_tokens * p.num_q_heads * p.head_dim);
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += grid_stride) {
        const uint64_t dim = static_cast<uint64_t>(index) % p.head_dim;
        const uint64_t pair = static_cast<uint64_t>(index) / p.head_dim;
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        uint64_t seq = 0;
        uint64_t abs_pos = 0;
        if (!map_token(p, token, &seq, &abs_pos)) {
            store_float(out + index, 0.0f);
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
            store_float(out + index, 0.0f);
            continue;
        }
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        const uint64_t q_base =
            (token * p.num_q_heads + head) * p.head_dim;
        const uint64_t seq_row = seq * p.max_blocks;
        const double max_score = stats[pair * 3];
        const double denominator = stats[pair * 3 + 1];
        const int mode = static_cast<int>(stats[pair * 3 + 2]);
        double accum = 0.0;
        for (uint64_t position = lower; position < upper; ++position) {
            double weight = 0.0;
            if (mode == 1) {
                const double score =
                    score_at(q, k_cache, p, token, head, kvh, q_base, seq_row,
                             position);
                weight = (isinf(score) && score > 0.0) ? 1.0 : 0.0;
            } else if (mode == 2) {
                weight = 1.0;
            } else {
                const double score =
                    score_at(q, k_cache, p, token, head, kvh, q_base, seq_row,
                             position);
                weight = exp(score - max_score);
            }
            const uint64_t base = kv_base(p, seq_row, kvh, position);
            const double v_value =
                static_cast<double>(to_float(v_cache[base + dim]));
            accum += (weight / denominator) * v_value;
        }
        store_float(out + index, static_cast<float>(accum));
    }
}


__device__ __forceinline__ float warp_all_reduce_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

/* Flash-style paged decode attention: one block per (token, q_head); warps
 * split the KV positions and merge partial online-softmax accumulators. */
template <typename T, int WARPS>
__global__ void attention_decode_kernel(AttentionParams p) {
    extern __shared__ float smem[];
    float* s_m = smem;
    float* s_l = s_m + WARPS;
    float* s_acc = s_l + WARPS;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    T* out = static_cast<T*>(p.out);
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs;
         pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t seq_len =
            static_cast<uint64_t>(p.seq_lens[token]);
        const uint64_t abs_pos = seq_len - 1;
        const uint64_t upper =
            p.causal != 0 ? abs_pos + 1 : seq_len;
        uint64_t lower = 0;
        if (p.sliding_window > 0) {
            const uint64_t window =
                static_cast<uint64_t>(p.sliding_window);
            lower = (abs_pos + 1 > window) ? (abs_pos + 1 - window) : 0;
        }
        const size_t out_base =
            static_cast<size_t>((token * p.num_q_heads + head) * p.head_dim);
        if (upper <= lower) {
            for (uint64_t d = tid; d < p.head_dim; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            __syncthreads();
            continue;
        }
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        const uint64_t q_base =
            (token * p.num_q_heads + head) * p.head_dim;
        const uint64_t seq_row = token * p.max_blocks;
        float m = -INFINITY;
        float l = 0.0f;
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = 0.0f;
        }
        for (uint64_t pos = lower + warp; pos < upper; pos += WARPS) {
            const uint64_t base = kv_base(p, seq_row, kvh, pos);
            float dot = 0.0f;
            for (uint64_t d = lane; d < p.head_dim; d += 32) {
                dot = fmaf(to_float(q[q_base + d]),
                           to_float(k_cache[base + d]), dot);
            }
            const float score =
                warp_all_reduce_sum(dot) * p.softmax_scale;
            const float new_m = fmaxf(m, score);
            const float alpha =
                (m == -INFINITY) ? 0.0f : expf(m - new_m);
            const float beta = expf(score - new_m);
            l = l * alpha + beta;
            int chunk = 0;
            for (uint64_t d = lane; d < p.head_dim; d += 32, ++chunk) {
                const float v = to_float(v_cache[base + d]);
                acc[chunk] = fmaf(acc[chunk], alpha, beta * v);
            }
            m = new_m;
        }
        if (lane == 0) {
            s_m[warp] = m;
            s_l[warp] = l;
        }
        {
            int chunk = 0;
            for (uint64_t d = lane; d < p.head_dim; d += 32, ++chunk) {
                s_acc[static_cast<uint64_t>(warp) * p.head_dim + d] =
                    acc[chunk];
            }
        }
        __syncthreads();
        for (uint64_t d = tid; d < p.head_dim; d += blockDim.x) {
            float max_m = -INFINITY;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                max_m = fmaxf(max_m, s_m[w]);
            }
            float denom = 0.0f;
            float numer = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                const float mw = s_m[w];
                const float scale =
                    (mw == -INFINITY) ? 0.0f : expf(mw - max_m);
                denom += s_l[w] * scale;
                numer += s_acc[static_cast<uint64_t>(w) * p.head_dim + d] *
                         scale;
            }
            const float value = denom > 0.0f ? numer / denom : 0.0f;
            store_float(out + out_base + d, value);
        }
        __syncthreads();
    }
}

constexpr int kPrefillWarps = 8;
constexpr int kPrefillMaxChunks = 32;

/* Single-pass flash-style paged prefill attention: one block per
 * (token, query head), warps split the KV window with online softmax in f32
 * and partials are merged once through shared memory. */
template <typename T, int VEC>
__global__ void attention_prefill_kernel(AttentionParams p) {
    constexpr int kWarps = kPrefillWarps;
    [[maybe_unused]] constexpr int kMaxIters = (VEC == 1) ? kPrefillMaxChunks
                                                          : kPrefillMaxChunks / VEC;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + kWarps * p.head_dim);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    T* out = static_cast<T*>(p.out);
    const uint64_t hd = p.head_dim;
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(__ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    const uint64_t kv_slot_stride = p.num_kv_heads * hd;
    const uint64_t group = p.num_q_heads / p.num_kv_heads;
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs; pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t out_base = (token * p.num_q_heads + head) * hd;
        uint64_t seq = 0;
        uint64_t abs_pos = 0;
        if (!map_token(p, token, &seq, &abs_pos)) {
            for (uint64_t d = tid; d < hd; d += blockDim.x) {
                store_float(out + out_base + d, 0.0f);
            }
            continue;
        }
        const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
        const uint64_t upper = p.causal != 0 ? abs_pos + 1 : seq_len;
        uint64_t lower = 0;
        if (p.sliding_window > 0) {
            const uint64_t window =
                static_cast<uint64_t>(p.sliding_window);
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
        const uint64_t kvh = head / group;
        float q_reg[kPrefillMaxChunks];
        float acc[kPrefillMaxChunks];
#pragma unroll
        for (int i = 0; i < kPrefillMaxChunks; ++i) {
            q_reg[i] = 0.0f;
            acc[i] = 0.0f;
        }
        if constexpr (VEC == 1) {
            const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
            for (int c = 0; c < kPrefillMaxChunks; ++c) {
                if (c < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        q_reg[c] = to_float(q[out_base + d]);
                    }
                }
            }
        } else {
            const int iters = static_cast<int>(hd / (32 * VEC));
#pragma unroll
            for (int it = 0; it < kMaxIters; ++it) {
                if (it < iters) {
                    float tmp[VEC];
                    load_vec_as_float<T, VEC>(
                        q + out_base +
                            (static_cast<uint64_t>(it) * 32 + lane) * VEC,
                        tmp);
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        q_reg[it * VEC + j] = tmp[j];
                    }
                }
            }
        }
        float m = -INFINITY;
        float l = 0.0f;
        bool nan_local = false;
        for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
            uint64_t block_pos = 0;
            uint64_t offset = 0;
            if (bs_pow2) {
                block_pos = pos >> bs_shift;
                offset = pos & (bs - 1);
            } else {
                block_pos = pos / bs;
                offset = pos % bs;
            }
            const uint64_t block_id =
                static_cast<uint64_t>(p.block_table[seq_row + block_pos]);
            const uint64_t base =
                (block_id * bs + offset) * kv_slot_stride + kvh * hd;
            float dot = 0.0f;
            if constexpr (VEC == 1) {
                const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
                for (int c = 0; c < kPrefillMaxChunks; ++c) {
                    if (c < chunks) {
                        const uint64_t d = static_cast<uint64_t>(lane) +
                                           static_cast<uint64_t>(c) * 32;
                        if (d < hd) {
                            dot = fmaf(q_reg[c], to_float(k_cache[base + d]),
                                       dot);
                        }
                    }
                }
            } else {
                const int iters = static_cast<int>(hd / (32 * VEC));
#pragma unroll
                for (int it = 0; it < kMaxIters; ++it) {
                    if (it < iters) {
                        float kv[VEC];
                        load_vec_as_float<T, VEC>(
                            k_cache + base +
                                (static_cast<uint64_t>(it) * 32 + lane) * VEC,
                            kv);
#pragma unroll
                        for (int j = 0; j < VEC; ++j) {
                            dot = fmaf(q_reg[it * VEC + j], kv[j], dot);
                        }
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
                    for (int i = 0; i < kPrefillMaxChunks; ++i) {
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
                if constexpr (VEC == 1) {
                    const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
                    for (int c = 0; c < kPrefillMaxChunks; ++c) {
                        if (c < chunks) {
                            const uint64_t d = static_cast<uint64_t>(lane) +
                                               static_cast<uint64_t>(c) * 32;
                            if (d < hd) {
                                const float v = to_float(v_cache[base + d]);
                                acc[c] = fmaf(beta, v, acc[c] * alpha);
                            }
                        }
                    }
                } else {
                    const int iters = static_cast<int>(hd / (32 * VEC));
#pragma unroll
                    for (int it = 0; it < kMaxIters; ++it) {
                        if (it < iters) {
                            float vv[VEC];
                            load_vec_as_float<T, VEC>(
                                v_cache + base +
                                    (static_cast<uint64_t>(it) * 32 + lane) *
                                        VEC,
                                vv);
#pragma unroll
                            for (int j = 0; j < VEC; ++j) {
                                acc[it * VEC + j] = fmaf(
                                    beta, vv[j], acc[it * VEC + j] * alpha);
                            }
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
            // Non-finite score fallback matches the two-pass semantics: the
            // window averages uniformly.
#pragma unroll
            for (int i = 0; i < kPrefillMaxChunks; ++i) {
                acc[i] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t pos = lower + warp; pos < upper; pos += kWarps) {
                uint64_t block_pos = 0;
                uint64_t offset = 0;
                if (bs_pow2) {
                    block_pos = pos >> bs_shift;
                    offset = pos & (bs - 1);
                } else {
                    block_pos = pos / bs;
                    offset = pos % bs;
                }
                const uint64_t block_id =
                    static_cast<uint64_t>(p.block_table[seq_row + block_pos]);
                const uint64_t base =
                    (block_id * bs + offset) * kv_slot_stride + kvh * hd;
                if constexpr (VEC == 1) {
                    const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
                    for (int c = 0; c < kPrefillMaxChunks; ++c) {
                        if (c < chunks) {
                            const uint64_t d = static_cast<uint64_t>(lane) +
                                               static_cast<uint64_t>(c) * 32;
                            if (d < hd) {
                                acc[c] += to_float(v_cache[base + d]);
                            }
                        }
                    }
                } else {
                    const int iters = static_cast<int>(hd / (32 * VEC));
#pragma unroll
                    for (int it = 0; it < kMaxIters; ++it) {
                        if (it < iters) {
                            float vv[VEC];
                            load_vec_as_float<T, VEC>(
                                v_cache + base +
                                    (static_cast<uint64_t>(it) * 32 + lane) *
                                        VEC,
                                vv);
#pragma unroll
                            for (int j = 0; j < VEC; ++j) {
                                acc[it * VEC + j] += vv[j];
                            }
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
        if constexpr (VEC == 1) {
            const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
            for (int c = 0; c < kPrefillMaxChunks; ++c) {
                if (c < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        s_acc[static_cast<uint64_t>(warp) * hd + d] = acc[c];
                    }
                }
            }
        } else {
            const int iters = static_cast<int>(hd / (32 * VEC));
#pragma unroll
            for (int it = 0; it < kMaxIters; ++it) {
                if (it < iters) {
                    const uint64_t d =
                        (static_cast<uint64_t>(it) * 32 + lane) * VEC;
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        s_acc[static_cast<uint64_t>(warp) * hd + d + j] =
                            acc[it * VEC + j];
                    }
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

template <typename T>
KestrelStatus launch_attention_prefill_fast(const AttentionParams& p,
                                            cudaStream_t stream) {
    const uint64_t hd = p.head_dim;
    const uint64_t pairs = p.num_tokens * p.num_q_heads;
    const uint64_t shared_floats =
        static_cast<uint64_t>(2 * kPrefillWarps) +
        static_cast<uint64_t>(kPrefillWarps) * hd + 1;
    const uint64_t shared_bytes = shared_floats * sizeof(float);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (pairs == 0 || hd == 0 ||
        hd > 1024 || shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const unsigned blocks =
        pairs > 65535u ? 65535u : static_cast<unsigned>(pairs);
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(p.q) |
                               reinterpret_cast<uintptr_t>(p.k_cache) |
                               reinterpret_cast<uintptr_t>(p.v_cache) |
                               reinterpret_cast<uintptr_t>(p.out);
    const bool aligned16 = (ptr_bits & 15u) == 0;
    const bool rows_aligned =
        (hd * sizeof(T)) % 16u == 0;
    int vec = 1;
    if (aligned16 && rows_aligned && (hd % 32u) == 0) {
        const uint64_t chunk = hd / 32u;
        const int max_vec = sizeof(T) == 4 ? 4 : 8;
        if (max_vec == 8 && (chunk % 8u) == 0) {
            vec = 8;
        } else if ((chunk % 4u) == 0) {
            vec = 4;
        } else if ((chunk % 2u) == 0) {
            vec = 2;
        }
    }
    const unsigned threads = kPrefillWarps * 32;
    static thread_local DynamicSharedKernelCache shared_cache{};
#define KESTREL_LAUNCH_ATTN_PREFILL(V)                                      \
    do {                                                                   \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(           \
            reinterpret_cast<const void*>(attention_prefill_kernel<T, V>),   \
            static_cast<size_t>(shared_bytes), max_shared, &shared_cache);   \
        if (shared_status != KESTREL_OK) {                                   \
            return shared_status;                                           \
        }                                                                   \
        attention_prefill_kernel<T, V>                                      \
            <<<blocks, threads, static_cast<size_t>(shared_bytes),          \
               stream>>>(p);                                                \
    } while (0)
    switch (vec) {
        case 8:
            KESTREL_LAUNCH_ATTN_PREFILL(8);
            break;
        case 4:
            KESTREL_LAUNCH_ATTN_PREFILL(4);
            break;
        case 2:
            KESTREL_LAUNCH_ATTN_PREFILL(2);
            break;
        default:
            KESTREL_LAUNCH_ATTN_PREFILL(1);
            break;
    }
#undef KESTREL_LAUNCH_ATTN_PREFILL
    return check_kernel_launch();
}

template <typename T>
KestrelStatus launch_attention_prefill_typed(const AttentionParams& p,
                                            double* stats,
                                            cudaStream_t stream) {
    KestrelStatus fast_status =
        launch_attention_prefill_fast<T>(p, stream);
    if (fast_status != KESTREL_ERR_UNSUPPORTED) {
        return fast_status;
    }
    const size_t pairs =
        static_cast<size_t>(p.num_tokens * p.num_q_heads);
    const unsigned stats_blocks = grid_stride_blocks(pairs);
    attention_stats_kernel<T><<<stats_blocks, 256, 0, stream>>>(p, stats);
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const size_t out_elems = pairs * static_cast<size_t>(p.head_dim);
    const unsigned out_blocks = grid_stride_blocks(out_elems);
    attention_output_kernel<T><<<out_blocks, 256, 0, stream>>>(p, stats);
    return check_kernel_launch();
}

template <typename T>
KestrelStatus launch_attention_decode_typed(const AttentionParams& p,
                                           double* stats,
                                           cudaStream_t stream) {
    constexpr int kWarps = 8;
    const uint64_t pairs = p.num_tokens * p.num_q_heads;
    const uint64_t shared_floats =
        static_cast<uint64_t>(2 * kWarps) +
        static_cast<uint64_t>(kWarps) * p.head_dim;
    const uint64_t shared_bytes = shared_floats * sizeof(float);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (p.head_dim <= 256 && shared_bytes <= max_shared && pairs > 0) {
        const unsigned blocks =
            pairs > 65535u ? 65535u : static_cast<unsigned>(pairs);
        static thread_local DynamicSharedKernelCache shared_cache{};
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(
            reinterpret_cast<const void*>(
                attention_decode_kernel<T, kWarps>),
            static_cast<size_t>(shared_bytes), max_shared, &shared_cache);
        if (shared_status != KESTREL_OK) {
            return shared_status;
        }
        attention_decode_kernel<T, kWarps>
            <<<blocks, kWarps * 32, static_cast<size_t>(shared_bytes),
               stream>>>(p);
        return check_kernel_launch();
    }
    return launch_attention_prefill_typed<T>(p, stats, stream);
}

AttentionParams make_params(const void* q,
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
                            int decode) {
    AttentionParams p{};
    p.q = q;
    p.k_cache = k_cache;
    p.v_cache = v_cache;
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
    return p;
}

}  // namespace

KestrelStatus launch_paged_attention_prefill(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    void* out,
    const int32_t* block_table,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    uint32_t dtype,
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
    double* stats,
    cudaStream_t stream) {
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    if (stats == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    AttentionParams p = make_params(
        q, k_cache, v_cache, out, block_table, seq_lens, query_lens,
        num_tokens, num_seqs, max_blocks, num_blocks, num_q_heads, num_kv_heads,
        head_dim, block_size, softmax_scale, sliding_window, causal, 0);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_attention_prefill_typed<float>(p, stats, stream);
        case KESTREL_DTYPE_F16:
            return launch_attention_prefill_typed<__half>(p, stats, stream);
        case KESTREL_DTYPE_BF16:
            return launch_attention_prefill_typed<__nv_bfloat16>(p, stats,
                                                                 stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_paged_attention_decode(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    void* out,
    const int32_t* block_table,
    const uint32_t* seq_lens,
    uint32_t dtype,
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
    double* stats,
    cudaStream_t stream) {
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    if (stats == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    AttentionParams p = make_params(
        q, k_cache, v_cache, out, block_table, seq_lens, nullptr, num_tokens,
        num_tokens, max_blocks, num_blocks, num_q_heads, num_kv_heads, head_dim,
        block_size, softmax_scale, sliding_window, causal, 1);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_attention_decode_typed<float>(p, stats, stream);
        case KESTREL_DTYPE_F16:
            return launch_attention_decode_typed<__half>(p, stats, stream);
        case KESTREL_DTYPE_BF16:
            return launch_attention_decode_typed<__nv_bfloat16>(p, stats,
                                                                stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

}  // namespace kestrel_nvidia
