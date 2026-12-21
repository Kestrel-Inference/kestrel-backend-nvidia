#include "kernels.h"

#include "kernels_common.cuh"

#include <cstddef>
#include <limits>

namespace kestrel_nvidia {

namespace {

template <typename T>
struct DtypeRound {
    __device__ static float apply(float value) { return value; }
};
template <>
struct DtypeRound<__half> {
    __device__ static float apply(float value) {
        return __half2float(__float2half_rn(value));
    }
};
template <>
struct DtypeRound<__nv_bfloat16> {
    __device__ static float apply(float value) {
        return __bfloat162float(__float2bfloat16_rn(value));
    }
};

__device__ __forceinline__ uint64_t seq_token_start(const uint32_t* query_lens,
                                                    uint64_t seq) {
    uint64_t offset = 0;
    for (uint64_t index = 0; index < seq; ++index) {
        offset += static_cast<uint64_t>(query_lens[index]);
    }
    return offset;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

struct QsaPoolParams {
    const void* k_raw;
    const void* k_norm;
    const uint32_t* positions;
    const float* cache;
    const uint32_t* seq_slots;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    void* pooled_keys;
    const void* tail_keys;
    const uint32_t* tail_pos;
    uint64_t tokens;
    uint64_t num_seqs;
    uint64_t num_slots;
    uint64_t max_groups;
    uint64_t q_heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t ratio;
    uint64_t rotary_dim;
    uint64_t max_positions;
    uint64_t max_new_groups;
    int interleaved;
    float eps;
};

template <typename T>
__global__ void qsa_pool_kernel(QsaPoolParams p) {
    extern __shared__ float smem[];
    const uint64_t group_local = blockIdx.x;
    const uint64_t seq = blockIdx.y;
    const uint64_t kvh = blockIdx.z;
    if (group_local >= p.max_new_groups || seq >= p.num_seqs ||
        kvh >= p.kv_heads) {
        return;
    }
    const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
    const uint64_t slen = static_cast<uint64_t>(p.seq_lens[seq]);
    const uint64_t prior = slen - qlen;
    const uint64_t complete_before = prior / p.ratio;
    const uint64_t complete_after = slen / p.ratio;
    if (complete_before + group_local >= complete_after) {
        return;
    }
    const uint64_t group = complete_before + group_local;
    const uint64_t group_start_rank = group * p.ratio;
    const uint64_t prev_tail = prior % p.ratio;
    const uint64_t old_tail_start = prior - prev_tail;
    const uint64_t slot = static_cast<uint64_t>(p.seq_slots[seq]);
    const uint64_t token_start = seq_token_start(p.query_lens, seq);
    uint64_t group_start_pos = 0;
    if (group_start_rank < prior) {
        group_start_pos = static_cast<uint64_t>(p.tail_pos[slot]);
    } else {
        const uint64_t token = token_start + (group_start_rank - prior);
        group_start_pos = static_cast<uint64_t>(p.positions[token]);
    }
    const T* k_raw = static_cast<const T*>(p.k_raw);
    const T* tail = static_cast<const T*>(p.tail_keys);
    const T* k_norm = static_cast<const T*>(p.k_norm);
    const uint64_t d = p.head_dim;
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    float* normed = smem;
    float* reduce = smem + d;
    float local_sum_sq = 0.0f;
    for (uint64_t dim = tid; dim < d; dim += threads) {
        double sum = 0.0;
        for (uint64_t member = 0; member < p.ratio; ++member) {
            const uint64_t rank = group_start_rank + member;
            float value = 0.0f;
            if (rank < prior) {
                const uint64_t row = rank - old_tail_start;
                const uint64_t index =
                    ((slot * p.ratio + row) * p.kv_heads + kvh) * d + dim;
                value = to_float(tail[index]);
            } else {
                const uint64_t token = token_start + (rank - prior);
                const uint64_t index =
                    (token * p.kv_heads + kvh) * d + dim;
                value = to_float(k_raw[index]);
            }
            sum += static_cast<double>(value);
        }
        const float mean = static_cast<float>(sum / static_cast<double>(p.ratio));
        const float rounded = DtypeRound<T>::apply(mean);
        normed[dim] = rounded;
        local_sum_sq += rounded * rounded;
    }
    const float sum_sq = block_reduce_sum_f32(local_sum_sq, tid, threads, reduce);
    const double inv_scale =
        1.0 / sqrt(static_cast<double>(sum_sq) / static_cast<double>(d) +
                   static_cast<double>(p.eps));
    for (uint64_t dim = tid; dim < d; dim += threads) {
        const double gamma = static_cast<double>(to_float(k_norm[dim]));
        const double value = static_cast<double>(normed[dim]) * inv_scale * gamma;
        normed[dim] = DtypeRound<T>::apply(static_cast<float>(value));
    }
    __syncthreads();
    T* pooled = static_cast<T*>(p.pooled_keys);
    const uint64_t out_base =
        ((slot * p.max_groups + group) * p.kv_heads + kvh) * d;
    const uint64_t half = p.rotary_dim / 2;
    for (uint64_t pair = tid; pair < half; pair += threads) {
        const uint64_t first = p.interleaved ? (pair * 2) : pair;
        const uint64_t second = p.interleaved ? (pair * 2 + 1) : (pair + half);
        const double x1 = static_cast<double>(normed[first]);
        const double x2 = static_cast<double>(normed[second]);
        const uint64_t cache_row = group_start_pos * p.rotary_dim;
        const double cos = static_cast<double>(p.cache[cache_row + pair]);
        const double sin = static_cast<double>(p.cache[cache_row + half + pair]);
        store_float(pooled + out_base + first,
                    static_cast<float>(x1 * cos - x2 * sin));
        store_float(pooled + out_base + second,
                    static_cast<float>(x2 * cos + x1 * sin));
    }
    for (uint64_t dim = tid; dim < d; dim += threads) {
        if (dim >= p.rotary_dim) {
            store_float(pooled + out_base + dim, normed[dim]);
        }
    }
}

struct QsaTailParams {
    const void* k_raw;
    const uint32_t* seq_slots;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    void* tail_keys;
    uint64_t tokens;
    uint64_t num_seqs;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t ratio;
};

template <typename T>
__global__ void qsa_tail_keys_kernel(QsaTailParams p) {
    const uint64_t total =
        p.tokens * p.kv_heads * p.head_dim;
    const uint64_t stride =
        static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const T* k_raw = static_cast<const T*>(p.k_raw);
    T* tail = static_cast<T*>(p.tail_keys);
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t dim = index % p.head_dim;
        const uint64_t tmp = index / p.head_dim;
        const uint64_t kvh = tmp % p.kv_heads;
        const uint64_t token = tmp / p.kv_heads;
        uint64_t cursor = 0;
        uint64_t seq = 0;
        for (; seq < p.num_seqs; ++seq) {
            const uint64_t qlen =
                static_cast<uint64_t>(p.query_lens[seq]);
            if (token < cursor + qlen) {
                break;
            }
            cursor += qlen;
        }
        if (seq >= p.num_seqs) {
            continue;
        }
        const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
        const uint64_t slen = static_cast<uint64_t>(p.seq_lens[seq]);
        const uint64_t new_tail = slen % p.ratio;
        if (new_tail == 0) {
            continue;
        }
        const uint64_t rank = slen - qlen + (token - cursor);
        const uint64_t new_start = slen - new_tail;
        if (rank < new_start) {
            continue;
        }
        const uint64_t slot = static_cast<uint64_t>(p.seq_slots[seq]);
        const uint64_t row = rank % p.ratio;
        const uint64_t dst =
            ((slot * p.ratio + row) * p.kv_heads + kvh) * p.head_dim + dim;
        tail[dst] = k_raw[index];
    }
}

template <typename T>
__global__ void qsa_tail_pos_kernel(const uint32_t* positions,
                                    const uint32_t* seq_slots,
                                    const uint32_t* seq_lens,
                                    const uint32_t* query_lens,
                                    uint32_t* tail_pos,
                                    T* tail,
                                    uint64_t num_seqs,
                                    uint64_t tokens,
                                    uint64_t kv_heads,
                                    uint64_t head_dim,
                                    uint64_t ratio) {
    const uint64_t seq = blockIdx.x;
    if (seq >= num_seqs) {
        return;
    }
    const uint64_t qlen = static_cast<uint64_t>(query_lens[seq]);
    const uint64_t slen = static_cast<uint64_t>(seq_lens[seq]);
    const uint64_t prior = slen - qlen;
    const uint64_t prev_tail = prior % ratio;
    const uint64_t new_tail = slen % ratio;
    const uint64_t slot = static_cast<uint64_t>(seq_slots[seq]);
    if (threadIdx.x == 0) {
        if (new_tail == 0) {
            tail_pos[slot] = 0;
        } else {
            const uint64_t new_start = slen - new_tail;
            const uint64_t old_start = prior - prev_tail;
            if (!(prev_tail > 0 && new_start == old_start)) {
                uint64_t token_start = 0;
                for (uint64_t index = 0; index < seq; ++index) {
                    token_start += static_cast<uint64_t>(query_lens[index]);
                }
                const uint64_t offset = new_start - prior;
                if (offset < qlen && token_start + offset < tokens) {
                    tail_pos[slot] = positions[token_start + offset];
                }
            }
        }
    }
    const uint64_t row_width = kv_heads * head_dim;
    const uint64_t unused_rows = ratio - new_tail;
    const uint64_t total = unused_rows * row_width;
    for (uint64_t index = threadIdx.x; index < total;
         index += blockDim.x) {
        const uint64_t row = new_tail + index / row_width;
        const uint64_t offset = index % row_width;
        const uint64_t dst = ((slot * ratio + row) * kv_heads) * head_dim +
                             offset;
        tail[dst] = static_cast<T>(0);
    }
}

struct QsaSelectParams {
    const void* q;
    const void* pooled_keys;
    const uint32_t* seq_slots;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    int32_t* selected_out;
    float* workspace;
    uint64_t tokens;
    uint64_t token_offset;
    uint64_t num_seqs;
    uint64_t max_groups;
    uint64_t num_heads;
    uint64_t kv_heads;
    uint64_t head_dim;
    uint64_t ratio;
    uint64_t budget;
    uint64_t selected_width;
    uint64_t group_budget;
};

constexpr unsigned kQsaSelectThreads = 256;

template <typename T>
__global__ void qsa_select_kernel(QsaSelectParams p) {
    __shared__ float red_scores[kQsaSelectThreads];
    __shared__ int red_ids[kQsaSelectThreads];
    const uint64_t local_token = blockIdx.x;
    const uint64_t token = p.token_offset + local_token;
    if (token >= p.tokens) {
        return;
    }
    float* scores = p.workspace + local_token * p.max_groups;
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
        return;
    }
    const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
    const uint64_t slen = static_cast<uint64_t>(p.seq_lens[seq]);
    const uint64_t prior = slen - qlen;
    const uint64_t j = token - cursor;
    const uint64_t rank = prior + j;
    const uint64_t slot = static_cast<uint64_t>(p.seq_slots[seq]);
    const uint64_t complete = (rank + 1) / p.ratio;
    const uint64_t groups_used =
        p.group_budget < complete ? p.group_budget : complete;
    const uint64_t d = p.head_dim;
    const uint64_t nh = p.num_heads;
    const uint64_t nkv = p.kv_heads;
    const uint64_t group_size = nh / nkv;
    const T* q = static_cast<const T*>(p.q);
    const T* pooled = static_cast<const T*>(p.pooled_keys);
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    int32_t* row = p.selected_out + token * p.selected_width;
    for (uint64_t index = tid; index < p.selected_width; index += threads) {
        int32_t value = -1;
        if (index >= p.budget && index < p.budget + p.ratio - 1) {
            const uint64_t offset = index - p.budget;
            const uint64_t tail_rank = complete * p.ratio + offset;
            if (tail_rank < rank + 1) {
                value = static_cast<int32_t>(tail_rank);
            }
        }
        row[index] = value;
    }
    const double inv_sqrt_d = 1.0 / sqrt(static_cast<double>(d));
    for (uint64_t g = tid; g < complete; g += threads) {
        double sum = 0.0;
        for (uint64_t head = 0; head < nh; ++head) {
            const uint64_t kvh = head / group_size;
            const uint64_t q_base = (token * nh + head) * d;
            const uint64_t k_base =
                ((slot * p.max_groups + g) * nkv + kvh) * d;
            double dot = 0.0;
            for (uint64_t dim = 0; dim < d; ++dim) {
                dot += static_cast<double>(to_float(q[q_base + dim])) *
                       static_cast<double>(to_float(pooled[k_base + dim]));
            }
            if (dot > 0.0) {
                sum += dot;
            }
        }
        scores[g] = static_cast<float>(sum * inv_sqrt_d);
    }
    __syncthreads();
    for (uint64_t pick_index = 0; pick_index < groups_used; ++pick_index) {
        float best_score = -INFINITY;
        int best_id = -1;
        for (uint64_t g = tid; g < complete; g += threads) {
            const float score = scores[g];
            if (isnan(score) || score == -INFINITY) {
                continue;
            }
            if (best_id < 0 || score > best_score ||
                (score == best_score && static_cast<int>(g) < best_id)) {
                best_score = score;
                best_id = static_cast<int>(g);
            }
        }
        red_scores[tid] = best_score;
        red_ids[tid] = best_id;
        __syncthreads();
        for (unsigned stride = threads / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float left_score = red_scores[tid];
                const int left_id = red_ids[tid];
                const float right_score = red_scores[tid + stride];
                const int right_id = red_ids[tid + stride];
                bool take_right = false;
                if (left_id < 0 && right_id >= 0) {
                    take_right = true;
                } else if (left_id >= 0 && right_id >= 0) {
                    if (right_score > left_score ||
                        (right_score == left_score && right_id < left_id)) {
                        take_right = true;
                    }
                }
                if (take_right) {
                    red_scores[tid] = right_score;
                    red_ids[tid] = right_id;
                }
            }
            __syncthreads();
        }
        const int chosen = red_ids[0];
        if (chosen >= 0) {
            if (tid == 0) {
                scores[chosen] = -INFINITY;
            }
            for (uint64_t offset = tid; offset < p.ratio; offset += threads) {
                const uint64_t index = pick_index * p.ratio + offset;
                if (index < p.budget) {
                    row[index] = static_cast<int32_t>(
                        static_cast<uint64_t>(chosen) * p.ratio + offset);
                }
            }
        }
        __syncthreads();
    }
}

/* Optimized indexer scoring + top-k selection: warp-per-group f32 scoring
 * with pooled key reuse across GQA heads, radix-select threshold on
 * order-preserving float keys, parallel collection, and a shared-memory
 * bitonic sort that preserves descending-score / ascending-group-id ordering. */
__device__ __forceinline__ uint32_t qsa_float_to_ordered_u32(float f) {
    if (isnan(f)) {
        f = -INFINITY;
    } else if (f == 0.0f) {
        f = 0.0f;
    }
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

constexpr int kQsaSelFastThreads = 512;
constexpr int kQsaSelFastMaxGroups = 2048;
constexpr int kQsaSelFastMaxChunks = 32;

template <typename T, int VEC>
__global__ void qsa_select_fast_kernel(QsaSelectParams p) {
    [[maybe_unused]] constexpr int kMaxIters = (VEC == 1) ? kQsaSelFastMaxChunks
                                                          : kQsaSelFastMaxChunks / VEC;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_chunk[kQsaSelFastThreads];
    __shared__ uint32_t s_sel_keys[kQsaSelFastMaxGroups];
    __shared__ uint32_t s_sel_ids[kQsaSelFastMaxGroups];
    __shared__ uint32_t s_counter;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_rem;
    extern __shared__ __align__(16) unsigned char s_dyn_raw[];
    float* s_q = reinterpret_cast<float*>(s_dyn_raw);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t local_token = blockIdx.x;
    const uint64_t token = p.token_offset + local_token;
    if (token >= p.tokens) {
        return;
    }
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
        return;
    }
    const uint64_t qlen = static_cast<uint64_t>(p.query_lens[seq]);
    const uint64_t slen = static_cast<uint64_t>(p.seq_lens[seq]);
    const uint64_t prior = slen - qlen;
    const uint64_t j = token - cursor;
    const uint64_t rank = prior + j;
    const uint64_t slot = static_cast<uint64_t>(p.seq_slots[seq]);
    const uint64_t complete = (rank + 1) / p.ratio;
    const uint64_t group_budget = p.group_budget;
    const uint64_t k =
        group_budget < complete ? group_budget : complete;
    int32_t* row = p.selected_out + token * p.selected_width;
    for (uint64_t index = tid; index < p.selected_width; index += blockDim.x) {
        int32_t value = -1;
        if (index >= p.budget && index < p.budget + p.ratio - 1) {
            const uint64_t offset = index - p.budget;
            const uint64_t tail_rank = complete * p.ratio + offset;
            if (tail_rank < rank + 1) {
                value = static_cast<int32_t>(tail_rank);
            }
        }
        row[index] = value;
    }
    if (k == 0) {
        return;
    }
    float* scores = p.workspace + local_token * p.max_groups;
    const uint64_t d = p.head_dim;
    const uint64_t nh = p.num_heads;
    const uint64_t nkv = p.kv_heads;
    const uint64_t group_size = nh / nkv;
    const T* q = static_cast<const T*>(p.q);
    const T* pooled = static_cast<const T*>(p.pooled_keys);
    const uint64_t q_elems = nh * d;
    const T* q_row = q + token * q_elems;
    for (uint64_t i = tid; i < q_elems; i += blockDim.x) {
        s_q[i] = to_float(q_row[i]);
    }
    __syncthreads();
    const double inv_sqrt_d = 1.0 / sqrt(static_cast<double>(d));
    const uint64_t warps = blockDim.x >> 5;
    for (uint64_t g = warp; g < complete; g += warps) {
        float sum = 0.0f;
        const uint64_t group_base =
            (slot * p.max_groups + g) * nkv * d;
        for (uint64_t kvh = 0; kvh < nkv; ++kvh) {
            const uint64_t k_base = group_base + kvh * d;
            float k_reg[kQsaSelFastMaxChunks];
            if constexpr (VEC == 1) {
                const int chunks = static_cast<int>((d + 31) / 32);
#pragma unroll
                for (int c = 0; c < kQsaSelFastMaxChunks; ++c) {
                    if (c < chunks) {
                        const uint64_t dim =
                            static_cast<uint64_t>(lane) +
                            static_cast<uint64_t>(c) * 32;
                        k_reg[c] = dim < d ? to_float(pooled[k_base + dim])
                                           : 0.0f;
                    }
                }
                for (uint64_t head = kvh * group_size;
                     head < (kvh + 1) * group_size; ++head) {
                    float dot = 0.0f;
                    const uint64_t q_head = head * d;
#pragma unroll
                    for (int c = 0; c < kQsaSelFastMaxChunks; ++c) {
                        if (c < chunks) {
                            const uint64_t dim =
                                static_cast<uint64_t>(lane) +
                                static_cast<uint64_t>(c) * 32;
                            if (dim < d) {
                                dot = fmaf(s_q[q_head + dim], k_reg[c], dot);
                            }
                        }
                    }
                    const float head_dot = warp_sum(dot);
                    if (head_dot > 0.0f) {
                        sum += head_dot;
                    }
                }
            } else {
                const int iters = static_cast<int>(d / (32 * VEC));
#pragma unroll
                for (int it = 0; it < kMaxIters; ++it) {
                    if (it < iters) {
                        float tmp[VEC];
                        load_vec_as_float<T, VEC>(
                            pooled + k_base +
                                (static_cast<uint64_t>(it) * 32 + lane) * VEC,
                            tmp);
#pragma unroll
                        for (int jj = 0; jj < VEC; ++jj) {
                            k_reg[it * VEC + jj] = tmp[jj];
                        }
                    }
                }
                for (uint64_t head = kvh * group_size;
                     head < (kvh + 1) * group_size; ++head) {
                    float dot = 0.0f;
                    const uint64_t q_head = head * d;
#pragma unroll
                    for (int it = 0; it < kMaxIters; ++it) {
                        if (it < iters) {
                            const uint64_t off =
                                (static_cast<uint64_t>(it) * 32 + lane) * VEC;
#pragma unroll
                            for (int jj = 0; jj < VEC; ++jj) {
                                dot = fmaf(s_q[q_head + off + jj],
                                           k_reg[it * VEC + jj], dot);
                            }
                        }
                    }
                    const float head_dot = warp_sum(dot);
                    if (head_dot > 0.0f) {
                        sum += head_dot;
                    }
                }
            }
        }
        if (lane == 0) {
            scores[g] = static_cast<float>(
                static_cast<double>(sum) * inv_sqrt_d);
        }
    }
    __syncthreads();

    const uint64_t k_count = k;
    if (k_count == complete) {
        for (uint64_t idx = tid; idx < k_count; idx += blockDim.x) {
            s_sel_keys[idx] = qsa_float_to_ordered_u32(scores[idx]);
            s_sel_ids[idx] = static_cast<uint32_t>(idx);
        }
        __syncthreads();
    } else {
    uint32_t prefix = 0;
    uint32_t mask = 0;
    uint64_t rem = k_count;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            s_hist[tid] = 0;
        }
        __syncthreads();
        for (uint64_t idx = tid; idx < complete; idx += blockDim.x) {
            const uint32_t key = qsa_float_to_ordered_u32(scores[idx]);
            if ((key & mask) == prefix) {
                const uint32_t digit = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[digit], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t acc = 0;
            uint64_t above = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const uint64_t count = s_hist[b];
                if (acc + count >= rem) {
                    chosen = b;
                    above = acc;
                    break;
                }
                acc += count;
            }
            s_prefix = prefix | (static_cast<uint32_t>(chosen) << shift);
            s_mask = mask | (0xFFu << shift);
            s_rem = static_cast<uint32_t>(rem - above);
        }
        __syncthreads();
        prefix = s_prefix;
        mask = s_mask;
        rem = static_cast<uint64_t>(s_rem);
    }
    const uint32_t threshold = prefix;
    if (tid == 0) {
        s_counter = 0;
    }
    __syncthreads();
    for (uint64_t idx = tid; idx < complete; idx += blockDim.x) {
        const uint32_t key = qsa_float_to_ordered_u32(scores[idx]);
        if (key > threshold) {
            const uint32_t pos = atomicAdd(&s_counter, 1u);
            if (pos < static_cast<uint32_t>(k_count)) {
                s_sel_keys[pos] = key;
                s_sel_ids[pos] = static_cast<uint32_t>(idx);
            }
        }
    }
    __syncthreads();
    const uint64_t collected_gt =
        s_counter < k_count ? static_cast<uint64_t>(s_counter) : k_count;
    const uint64_t need = k_count - collected_gt;
    if (need > 0) {
        const uint64_t per =
            (complete + blockDim.x - 1) / blockDim.x;
        const uint64_t start = static_cast<uint64_t>(tid) * per;
        const uint64_t end = start + per < complete ? start + per : complete;
        uint32_t local_eq = 0;
        for (uint64_t idx = start; idx < end; ++idx) {
            if (qsa_float_to_ordered_u32(scores[idx]) == threshold) {
                ++local_eq;
            }
        }
        s_chunk[tid] = local_eq;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0;
            for (unsigned t = 0; t < blockDim.x; ++t) {
                const uint32_t value = s_chunk[t];
                s_chunk[t] = run;
                run += value;
            }
        }
        __syncthreads();
        const uint32_t base = s_chunk[tid];
        if (base < need) {
            uint32_t out_pos =
                static_cast<uint32_t>(collected_gt) + base;
            for (uint64_t idx = start; idx < end; ++idx) {
                if (qsa_float_to_ordered_u32(scores[idx]) == threshold) {
                    if (out_pos < static_cast<uint32_t>(k_count)) {
                        s_sel_keys[out_pos] = threshold;
                        s_sel_ids[out_pos] = static_cast<uint32_t>(idx);
                        ++out_pos;
                    } else {
                        break;
                    }
                }
            }
        }
        __syncthreads();
    }
    }
    int n = 1;
    while (n < static_cast<int>(k_count)) {
        n <<= 1;
    }
    for (int idx = static_cast<int>(tid); idx < n; idx += blockDim.x) {
        if (idx >= static_cast<int>(k_count)) {
            s_sel_keys[idx] = 0;
            s_sel_ids[idx] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = static_cast<int>(tid); idx < n;
                 idx += blockDim.x) {
                const int partner = idx ^ stride;
                if (partner > idx) {
                    const uint32_t ka = s_sel_keys[idx];
                    const uint32_t kb = s_sel_keys[partner];
                    const uint32_t ia = s_sel_ids[idx];
                    const uint32_t ib = s_sel_ids[partner];
                    const bool better_b =
                        (kb > ka) || (kb == ka && ib < ia);
                    const bool better_a =
                        (ka > kb) || (ka == kb && ia < ib);
                    const bool desc = ((idx & size) == 0);
                    const bool swap = desc ? better_b : better_a;
                    if (swap) {
                        s_sel_keys[idx] = kb;
                        s_sel_keys[partner] = ka;
                        s_sel_ids[idx] = ib;
                        s_sel_ids[partner] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    const uint64_t entries = k_count * p.ratio;
    for (uint64_t idx = tid; idx < entries; idx += blockDim.x) {
        const uint64_t pick = idx / p.ratio;
        const uint64_t off = idx % p.ratio;
        row[idx] = static_cast<int32_t>(
            static_cast<uint64_t>(s_sel_ids[pick]) * p.ratio + off);
    }
}

struct QsaAttentionParams {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    void* out;
    const int32_t* block_table;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    const int32_t* selected_indices;
    uint64_t num_tokens;
    uint64_t num_seqs;
    uint64_t max_blocks;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint64_t block_size;
    uint64_t selected_width;
    float softmax_scale;
};

constexpr int kQsaAttentionWarps = 8;
constexpr int kQsaAttentionMaxChunks = 32;

__device__ __forceinline__ float qsa_warp_all_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

/* Sparse selected attention with vectorized head-dim loads, q held in
 * registers, per-warp online softmax in f32, and block-level merge. */
template <typename T, int VEC>
__global__ void qsa_attention_kernel(QsaAttentionParams p) {
    constexpr int kWarps = kQsaAttentionWarps;
    [[maybe_unused]] constexpr int kMaxIters = (VEC == 1) ? kQsaAttentionMaxChunks
                                                          : kQsaAttentionMaxChunks / VEC;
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
    const uint64_t group = p.num_q_heads / p.num_kv_heads;
    const uint64_t kv_slot_stride = p.num_kv_heads * hd;
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(__ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    const uint64_t total_pairs = p.num_tokens * p.num_q_heads;
    for (uint64_t pair = blockIdx.x; pair < total_pairs; pair += gridDim.x) {
        const uint64_t head = pair % p.num_q_heads;
        const uint64_t token = pair / p.num_q_heads;
        const uint64_t out_base = (token * p.num_q_heads + head) * hd;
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
        const uint64_t kvh = head / group;
        const int32_t* sel =
            p.selected_indices + token * p.selected_width;
        float q_reg[kQsaAttentionMaxChunks];
        float acc[kQsaAttentionMaxChunks];
#pragma unroll
        for (int i = 0; i < kQsaAttentionMaxChunks; ++i) {
            q_reg[i] = 0.0f;
            acc[i] = 0.0f;
        }
        if constexpr (VEC == 1) {
            const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
            for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
        for (uint64_t j = warp; j < p.selected_width; j += kWarps) {
            const int32_t entry = sel[j];
            if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                continue;
            }
            const uint64_t pos = static_cast<uint64_t>(entry);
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
                for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                        for (int kk = 0; kk < VEC; ++kk) {
                            dot = fmaf(q_reg[it * VEC + kk], kv[kk], dot);
                        }
                    }
                }
            }
            const float score = qsa_warp_all_sum(dot) * p.softmax_scale;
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
                    for (int i = 0; i < kQsaAttentionMaxChunks; ++i) {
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
                    for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                            for (int jj = 0; jj < VEC; ++jj) {
                                acc[it * VEC + jj] = fmaf(
                                    beta, vv[jj], acc[it * VEC + jj] * alpha);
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
#pragma unroll
            for (int i = 0; i < kQsaAttentionMaxChunks; ++i) {
                acc[i] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t j = warp; j < p.selected_width; j += kWarps) {
                const int32_t entry = sel[j];
                if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                    continue;
                }
                const uint64_t pos = static_cast<uint64_t>(entry);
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
                    for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                            for (int jj = 0; jj < VEC; ++jj) {
                                acc[it * VEC + jj] += vv[jj];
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
            for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                    for (int jj = 0; jj < VEC; ++jj) {
                        s_acc[static_cast<uint64_t>(warp) * hd + d + jj] =
                            acc[it * VEC + jj];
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

struct QsaAttentionSplitParams {
    QsaAttentionParams p;
    float* partial;
    uint64_t splits;
};

/* Per-split sparse selected attention for low-occupancy decode/small batches.
 * Each block handles one (pair, split) and computes the block-reduced online
 * softmax state (m, l, unnormalized acc) over a disjoint range of selected
 * positions. The f32 partial layout is [m, l, nan_flag, pad, acc[head_dim]].
 * Numerics mirror qsa_attention_kernel: warp-strided j order within the split
 * and the same block-level merge formula over warps. */
template <typename T, int VEC>
__global__ void qsa_attention_split_kernel(QsaAttentionSplitParams sp) {
    const QsaAttentionParams& p = sp.p;
    constexpr int kWarps = kQsaAttentionWarps;
    [[maybe_unused]] constexpr int kMaxIters = (VEC == 1) ? kQsaAttentionMaxChunks
                                                          : kQsaAttentionMaxChunks / VEC;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + kWarps * p.head_dim);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t hd = p.head_dim;
    const uint64_t block = static_cast<uint64_t>(blockIdx.x);
    const uint64_t pair = block / sp.splits;
    const uint64_t split = block - pair * sp.splits;
    if (pair >= p.num_tokens * p.num_q_heads) {
        return;
    }
    float* partial =
        sp.partial + (pair * sp.splits + split) * (hd + 4);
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
        if (tid == 0) {
            partial[0] = -INFINITY;
            partial[1] = 0.0f;
            partial[2] = 0.0f;
            partial[3] = 0.0f;
        }
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            partial[4 + d] = 0.0f;
        }
        return;
    }
    if (tid == 0) {
        *s_nan = 0;
    }
    __syncthreads();
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    const uint64_t group = p.num_q_heads / p.num_kv_heads;
    const uint64_t kv_slot_stride = p.num_kv_heads * hd;
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(__ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
    const uint64_t seq_row = seq * p.max_blocks;
    const uint64_t kvh = head / group;
    const int32_t* sel =
        p.selected_indices + token * p.selected_width;
    const uint64_t range =
        (p.selected_width + sp.splits - 1) / sp.splits;
    const uint64_t begin = split * range;
    const uint64_t end = (begin + range < p.selected_width)
                             ? (begin + range)
                             : p.selected_width;
    float q_reg[kQsaAttentionMaxChunks];
    float acc[kQsaAttentionMaxChunks];
#pragma unroll
    for (int i = 0; i < kQsaAttentionMaxChunks; ++i) {
        q_reg[i] = 0.0f;
        acc[i] = 0.0f;
    }
    if constexpr (VEC == 1) {
        const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
        for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
    for (uint64_t j = begin + warp; j < end; j += kWarps) {
        const int32_t entry = sel[j];
        if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
            continue;
        }
        const uint64_t pos = static_cast<uint64_t>(entry);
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
            for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                    for (int kk = 0; kk < VEC; ++kk) {
                        dot = fmaf(q_reg[it * VEC + kk], kv[kk], dot);
                    }
                }
            }
        }
        const float score = qsa_warp_all_sum(dot) * p.softmax_scale;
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
                for (int i = 0; i < kQsaAttentionMaxChunks; ++i) {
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
                for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                        for (int jj = 0; jj < VEC; ++jj) {
                            acc[it * VEC + jj] = fmaf(
                                beta, vv[jj], acc[it * VEC + jj] * alpha);
                        }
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
    if constexpr (VEC == 1) {
        const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
        for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                for (int jj = 0; jj < VEC; ++jj) {
                    s_acc[static_cast<uint64_t>(warp) * hd + d + jj] =
                        acc[it * VEC + jj];
                }
            }
        }
    }
    __syncthreads();
    if (*s_nan != 0) {
        if (tid == 0) {
            partial[0] = -INFINITY;
            partial[1] = 0.0f;
            partial[2] = 1.0f;
            partial[3] = 0.0f;
        }
        return;
    }
    float max_m = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        max_m = fmaxf(max_m, s_m[w]);
    }
    if (tid == 0) {
        float denom = 0.0f;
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
        }
        partial[0] = max_m;
        partial[1] = denom;
        partial[2] = 0.0f;
        partial[3] = 0.0f;
    }
    for (uint64_t d = tid; d < hd; d += blockDim.x) {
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
            numer += s_acc[static_cast<uint64_t>(w) * hd + d] * scale;
        }
        partial[4 + d] = numer;
    }
}

struct QsaAttentionMergeParams {
    QsaAttentionParams p;
    const float* partial;
    uint64_t splits;
};

/* Deterministically merges split partial states in split order. If any split
 * observed a NaN score, falls back to the original block-level NaN semantics
 * (mean of V over every valid selected position across the full selection). */
template <typename T, int VEC>
__global__ void qsa_attention_merge_kernel(QsaAttentionMergeParams mp) {
    const QsaAttentionParams& p = mp.p;
    constexpr int kWarps = kQsaAttentionWarps;
    [[maybe_unused]] constexpr int kMaxIters = (VEC == 1) ? kQsaAttentionMaxChunks
                                                          : kQsaAttentionMaxChunks / VEC;
    __shared__ float split_m[kQsaAttentionMaxSplits];
    __shared__ float split_l[kQsaAttentionMaxSplits];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* smem = reinterpret_cast<float*>(smem_raw);
    float* s_m = smem;
    float* s_l = s_m + kWarps;
    float* s_acc = s_l + kWarps;
    int* s_nan = reinterpret_cast<int*>(s_acc + kWarps * p.head_dim);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const uint64_t hd = p.head_dim;
    const uint64_t pair = static_cast<uint64_t>(blockIdx.x);
    if (pair >= p.num_tokens * p.num_q_heads) {
        return;
    }
    const uint64_t head = pair % p.num_q_heads;
    const uint64_t token = pair / p.num_q_heads;
    const uint64_t out_base = pair * hd;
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
        for (uint64_t d = tid; d < hd; d += blockDim.x) {
            store_float(out + out_base + d, 0.0f);
        }
        return;
    }
    if (tid == 0) {
        int any_nan = 0;
        for (uint64_t s = 0; s < mp.splits; ++s) {
            const float* part =
                mp.partial + (pair * mp.splits + s) * (hd + 4);
            if (part[2] != 0.0f) {
                any_nan = 1;
            }
        }
        *s_nan = any_nan;
    }
    __syncthreads();
    if (*s_nan != 0) {
        const T* v_cache = static_cast<const T*>(p.v_cache);
        const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
        const uint64_t seq_row = seq * p.max_blocks;
        const uint64_t group = p.num_q_heads / p.num_kv_heads;
        const uint64_t kvh = head / group;
        const uint64_t kv_slot_stride = p.num_kv_heads * hd;
        const uint64_t bs = p.block_size;
        const bool bs_pow2 = (bs & (bs - 1)) == 0;
        const unsigned bs_shift =
            bs_pow2 ? static_cast<unsigned>(
                          __ffsll(static_cast<long long>(bs)) - 1)
                    : 0u;
        const int32_t* sel =
            p.selected_indices + token * p.selected_width;
        float acc[kQsaAttentionMaxChunks];
#pragma unroll
        for (int i = 0; i < kQsaAttentionMaxChunks; ++i) {
            acc[i] = 0.0f;
        }
        uint64_t count = 0;
        for (uint64_t j = warp; j < p.selected_width; j += kWarps) {
            const int32_t entry = sel[j];
            if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                continue;
            }
            const uint64_t pos = static_cast<uint64_t>(entry);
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
                for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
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
                        for (int jj = 0; jj < VEC; ++jj) {
                            acc[it * VEC + jj] += vv[jj];
                        }
                    }
                }
            }
            ++count;
        }
        if (lane == 0) {
            s_m[warp] = -INFINITY;
            s_l[warp] = static_cast<float>(count);
        }
        if constexpr (VEC == 1) {
            const int chunks = static_cast<int>((hd + 31) / 32);
#pragma unroll
            for (int c = 0; c < kQsaAttentionMaxChunks; ++c) {
                if (c < chunks) {
                    const uint64_t d = static_cast<uint64_t>(lane) +
                                       static_cast<uint64_t>(c) * 32;
                    if (d < hd) {
                        s_acc[static_cast<uint64_t>(warp) * hd + d] =
                            acc[c];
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
                    for (int jj = 0; jj < VEC; ++jj) {
                        s_acc[static_cast<uint64_t>(warp) * hd + d + jj] =
                            acc[it * VEC + jj];
                    }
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
        return;
    }
    if (tid < mp.splits) {
        const float* part =
            mp.partial + (pair * mp.splits + tid) * (hd + 4);
        split_m[tid] = part[0];
        split_l[tid] = part[1];
    }
    __syncthreads();
    for (uint64_t d = tid; d < hd; d += blockDim.x) {
        float max_m = -INFINITY;
        for (uint64_t s = 0; s < mp.splits; ++s) {
            max_m = fmaxf(max_m, split_m[s]);
        }
        float denom = 0.0f;
        float numer = 0.0f;
        for (uint64_t s = 0; s < mp.splits; ++s) {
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
                mp.partial + (pair * mp.splits + s) * (hd + 4);
            denom += split_l[s] * scale;
            numer += part[4 + d] * scale;
        }
        const float value = denom > 0.0f ? numer / denom : 0.0f;
        store_float(out + out_base + d, value);
    }
}

}  // namespace

KestrelStatus launch_qsa_indexer_pool(
    const void* k_raw,
    const void* k_norm,
    const uint32_t* positions,
    const float* cos_sin_cache,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    void* pooled_keys,
    const void* tail_keys,
    const uint32_t* tail_group_start_pos,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_seqs,
    uint64_t num_slots,
    uint64_t max_groups,
    uint64_t q_heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    uint64_t compress_ratio,
    uint64_t rotary_dim,
    uint64_t max_positions,
    uint64_t max_new_groups,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    if (max_new_groups == 0 || num_seqs == 0 || kv_heads == 0) {
        return KESTREL_OK;
    }
    QsaPoolParams p{};
    p.k_raw = k_raw;
    p.k_norm = k_norm;
    p.positions = positions;
    p.cache = cos_sin_cache;
    p.seq_slots = seq_slots;
    p.seq_lens = seq_lens;
    p.query_lens = query_lens;
    p.pooled_keys = pooled_keys;
    p.tail_keys = tail_keys;
    p.tail_pos = tail_group_start_pos;
    p.tokens = tokens;
    p.num_seqs = num_seqs;
    p.num_slots = num_slots;
    p.max_groups = max_groups;
    p.q_heads = q_heads;
    p.kv_heads = kv_heads;
    p.head_dim = head_dim;
    p.ratio = compress_ratio;
    p.rotary_dim = rotary_dim;
    p.max_positions = max_positions;
    p.max_new_groups = max_new_groups;
    p.interleaved = interleaved;
    p.eps = eps;
    const dim3 grid(static_cast<unsigned>(max_new_groups),
                    static_cast<unsigned>(num_seqs),
                    static_cast<unsigned>(kv_heads));
    const size_t shared_bytes =
        static_cast<size_t>(head_dim + 32) * sizeof(float);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    static thread_local DynamicSharedKernelCache shared_cache{};
#define KESTREL_LAUNCH_QSA_POOL(T)                                            \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(           \
            reinterpret_cast<const void*>(qsa_pool_kernel<T>), shared_bytes, \
            max_shared, &shared_cache);                                      \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        qsa_pool_kernel<T><<<grid, 256, shared_bytes, stream>>>(p);          \
    } while (0)
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            KESTREL_LAUNCH_QSA_POOL(float);
            break;
        case KESTREL_DTYPE_F16:
            KESTREL_LAUNCH_QSA_POOL(__half);
            break;
        case KESTREL_DTYPE_BF16:
            KESTREL_LAUNCH_QSA_POOL(__nv_bfloat16);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
#undef KESTREL_LAUNCH_QSA_POOL
    return check_kernel_launch();
}

KestrelStatus launch_qsa_indexer_tail_keys(
    const void* k_raw,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    void* tail_keys,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_seqs,
    uint64_t num_slots,
    uint64_t kv_heads,
    uint64_t head_dim,
    uint64_t compress_ratio,
    cudaStream_t stream) {
    (void)num_slots;
    if (tokens == 0) {
        return KESTREL_OK;
    }
    QsaTailParams p{};
    p.k_raw = k_raw;
    p.seq_slots = seq_slots;
    p.seq_lens = seq_lens;
    p.query_lens = query_lens;
    p.tail_keys = tail_keys;
    p.tokens = tokens;
    p.num_seqs = num_seqs;
    p.kv_heads = kv_heads;
    p.head_dim = head_dim;
    p.ratio = compress_ratio;
    const size_t total = static_cast<size_t>(tokens * kv_heads * head_dim);
    const unsigned blocks = grid_stride_blocks(total);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            qsa_tail_keys_kernel<float><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            qsa_tail_keys_kernel<__half><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            qsa_tail_keys_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_qsa_indexer_tail_pos(
    const uint32_t* positions,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    uint32_t* tail_group_start_pos,
    void* tail_keys,
    uint32_t dtype,
    uint64_t num_seqs,
    uint64_t tokens,
    uint64_t kv_heads,
    uint64_t head_dim,
    uint64_t compress_ratio,
    cudaStream_t stream) {
    if (num_seqs == 0) {
        return KESTREL_OK;
    }
    const unsigned blocks = static_cast<unsigned>(num_seqs);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            qsa_tail_pos_kernel<float><<<blocks, 256, 0, stream>>>(
                positions, seq_slots, seq_lens, query_lens,
                tail_group_start_pos, static_cast<float*>(tail_keys), num_seqs,
                tokens, kv_heads, head_dim, compress_ratio);
            break;
        case KESTREL_DTYPE_F16:
            qsa_tail_pos_kernel<__half><<<blocks, 256, 0, stream>>>(
                positions, seq_slots, seq_lens, query_lens,
                tail_group_start_pos, static_cast<__half*>(tail_keys), num_seqs,
                tokens, kv_heads, head_dim, compress_ratio);
            break;
        case KESTREL_DTYPE_BF16:
            qsa_tail_pos_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                positions, seq_slots, seq_lens, query_lens,
                tail_group_start_pos,
                static_cast<__nv_bfloat16*>(tail_keys), num_seqs, tokens,
                kv_heads, head_dim, compress_ratio);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_qsa_indexer_select(
    const void* q,
    const void* pooled_keys,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    int32_t* selected_out,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_seqs,
    uint64_t num_slots,
    uint64_t max_groups,
    uint64_t num_heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    uint64_t compress_ratio,
    uint64_t budget,
    uint64_t selected_width,
    float* workspace,
    size_t workspace_floats,
    cudaStream_t stream) {
    (void)num_slots;
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (max_groups == 0 || num_heads == 0 || kv_heads == 0 || head_dim == 0 ||
        compress_ratio == 0 || workspace == nullptr ||
        static_cast<uint64_t>(workspace_floats) < max_groups) {
        return KESTREL_ERR_INVALID_ARG;
    }
    QsaSelectParams p{};
    p.q = q;
    p.pooled_keys = pooled_keys;
    p.seq_slots = seq_slots;
    p.seq_lens = seq_lens;
    p.query_lens = query_lens;
    p.selected_out = selected_out;
    p.workspace = workspace;
    p.tokens = tokens;
    p.num_seqs = num_seqs;
    p.max_groups = max_groups;
    p.num_heads = num_heads;
    p.kv_heads = kv_heads;
    p.head_dim = head_dim;
    p.ratio = compress_ratio;
    p.budget = budget;
    p.selected_width = selected_width;
    p.group_budget = budget / compress_ratio;
    uint64_t max_batch =
        static_cast<uint64_t>(workspace_floats) / max_groups;
    if (max_batch > kQsaSelectMaxBatchTokens) {
        max_batch = kQsaSelectMaxBatchTokens;
    }
    if (max_batch == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t fast_q_bytes = num_heads * head_dim * sizeof(float);
    const bool fast_ok =
        p.group_budget <= static_cast<uint64_t>(kQsaSelFastMaxGroups) &&
        fast_q_bytes <= 24000u;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(q) |
                               reinterpret_cast<uintptr_t>(pooled_keys);
    const bool aligned16 = (ptr_bits & 15u) == 0;
    auto pick_vec = [&](size_t elem_size) -> int {
        if (!aligned16 || (head_dim % 32u) != 0 ||
            ((head_dim * elem_size) % 16u) != 0) {
            return 1;
        }
        const uint64_t chunk = head_dim / 32u;
        const int max_vec = elem_size == 4 ? 4 : 8;
        if (max_vec == 8 && (chunk % 8u) == 0) {
            return 8;
        }
        if ((chunk % 4u) == 0) {
            return 4;
        }
        if ((chunk % 2u) == 0) {
            return 2;
        }
        return 1;
    };
    for (uint64_t offset = 0; offset < tokens; offset += max_batch) {
        const uint64_t remaining = tokens - offset;
        const uint64_t wave = remaining < max_batch ? remaining : max_batch;
        p.token_offset = offset;
        const unsigned blocks = static_cast<unsigned>(wave);
        if (fast_ok) {
            const size_t shared_bytes = static_cast<size_t>(fast_q_bytes);
#define KESTREL_LAUNCH_QSA_SEL(T, V)                                         \
    qsa_select_fast_kernel<T, V>                                            \
        <<<blocks, kQsaSelFastThreads, shared_bytes, stream>>>(p)
#define KESTREL_LAUNCH_QSA_SEL_VEC(T)                                        \
    do {                                                                    \
        switch (pick_vec(sizeof(T))) {                                      \
            case 8:                                                         \
                KESTREL_LAUNCH_QSA_SEL(T, 8);                                \
                break;                                                      \
            case 4:                                                         \
                KESTREL_LAUNCH_QSA_SEL(T, 4);                                \
                break;                                                      \
            case 2:                                                         \
                KESTREL_LAUNCH_QSA_SEL(T, 2);                                \
                break;                                                      \
            default:                                                        \
                KESTREL_LAUNCH_QSA_SEL(T, 1);                                \
                break;                                                      \
        }                                                                   \
    } while (0)
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    KESTREL_LAUNCH_QSA_SEL_VEC(float);
                    break;
                case KESTREL_DTYPE_F16:
                    KESTREL_LAUNCH_QSA_SEL_VEC(__half);
                    break;
                case KESTREL_DTYPE_BF16:
                    KESTREL_LAUNCH_QSA_SEL_VEC(__nv_bfloat16);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
#undef KESTREL_LAUNCH_QSA_SEL_VEC
#undef KESTREL_LAUNCH_QSA_SEL
        } else {
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    qsa_select_kernel<float>
                        <<<blocks, kQsaSelectThreads, 0, stream>>>(p);
                    break;
                case KESTREL_DTYPE_F16:
                    qsa_select_kernel<__half>
                        <<<blocks, kQsaSelectThreads, 0, stream>>>(p);
                    break;
                case KESTREL_DTYPE_BF16:
                    qsa_select_kernel<__nv_bfloat16>
                        <<<blocks, kQsaSelectThreads, 0, stream>>>(p);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
        }
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
    }
    return KESTREL_OK;
}

KestrelStatus launch_qsa_attention(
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
    QsaAttentionParams p{};
    p.q = q;
    p.k_cache = k_cache;
    p.v_cache = v_cache;
    p.out = out;
    p.block_table = block_table;
    p.seq_lens = seq_lens;
    p.query_lens = query_lens;
    p.selected_indices = selected_indices;
    p.num_tokens = num_tokens;
    p.num_seqs = num_seqs;
    p.max_blocks = max_blocks;
    p.num_q_heads = num_q_heads;
    p.num_kv_heads = num_kv_heads;
    p.head_dim = head_dim;
    p.block_size = block_size;
    p.selected_width = selected_width;
    p.softmax_scale = softmax_scale;
    const uint64_t pairs = num_tokens * num_q_heads;
    const uint64_t shared_floats =
        static_cast<uint64_t>(2 * kQsaAttentionWarps) +
        static_cast<uint64_t>(kQsaAttentionWarps) * head_dim + 1;
    if (shared_floats >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                              sizeof(float))) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t shared_bytes =
        static_cast<size_t>(shared_floats) * sizeof(float);
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (split_count > 1) {
        if (split_count > kQsaAttentionMaxSplits ||
            split_workspace == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t needed_floats =
            qsa_attention_split_workspace_floats(pairs, split_count,
                                                 head_dim);
        if (needed_floats == 0 ||
            needed_floats > static_cast<uint64_t>(split_workspace_floats)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    const unsigned blocks =
        pairs > 65535u ? 65535u : static_cast<unsigned>(pairs);
    const unsigned threads = kQsaAttentionWarps * 32;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(q) |
                               reinterpret_cast<uintptr_t>(k_cache) |
                               reinterpret_cast<uintptr_t>(v_cache) |
                               reinterpret_cast<uintptr_t>(out);
    const bool aligned16 = (ptr_bits & 15u) == 0;
    auto pick_vec = [&](size_t elem_size) -> int {
        if (!aligned16 || (head_dim % 32u) != 0 ||
            ((head_dim * elem_size) % 16u) != 0) {
            return 1;
        }
        const uint64_t chunk = head_dim / 32u;
        const int max_vec = elem_size == 4 ? 4 : 8;
        if (max_vec == 8 && (chunk % 8u) == 0) {
            return 8;
        }
        if ((chunk % 4u) == 0) {
            return 4;
        }
        if ((chunk % 2u) == 0) {
            return 2;
        }
        return 1;
    };
    static thread_local DynamicSharedKernelCache shared_cache{};
    if (split_count > 1) {
        QsaAttentionSplitParams sp{p, split_workspace, split_count};
        QsaAttentionMergeParams mp{p, split_workspace, split_count};
        const uint64_t split_blocks64 = pairs * split_count;
        if (split_blocks64 >
            static_cast<uint64_t>(std::numeric_limits<unsigned>::max())) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const unsigned split_blocks =
            static_cast<unsigned>(split_blocks64);
        const unsigned merge_blocks = static_cast<unsigned>(pairs);
#define KESTREL_LAUNCH_QSA_ATTN_SPLIT(T, V)                                   \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(            \
            reinterpret_cast<const void*>(                                    \
                qsa_attention_split_kernel<T, V>),                            \
            shared_bytes, max_shared, &shared_cache);                         \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        qsa_attention_split_kernel<T, V>                                     \
            <<<split_blocks, threads, shared_bytes, stream>>>(sp);           \
    } while (0)
#define KESTREL_LAUNCH_QSA_ATTN_SPLIT_VEC(T)                                  \
    do {                                                                     \
        switch (pick_vec(sizeof(T))) {                                       \
            case 8:                                                          \
                KESTREL_LAUNCH_QSA_ATTN_SPLIT(T, 8);                          \
                break;                                                       \
            case 4:                                                          \
                KESTREL_LAUNCH_QSA_ATTN_SPLIT(T, 4);                          \
                break;                                                       \
            case 2:                                                          \
                KESTREL_LAUNCH_QSA_ATTN_SPLIT(T, 2);                          \
                break;                                                       \
            default:                                                         \
                KESTREL_LAUNCH_QSA_ATTN_SPLIT(T, 1);                          \
                break;                                                       \
        }                                                                    \
    } while (0)
#define KESTREL_LAUNCH_QSA_ATTN_MERGE(T, V)                                   \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(            \
            reinterpret_cast<const void*>(                                    \
                qsa_attention_merge_kernel<T, V>),                            \
            shared_bytes, max_shared, &shared_cache);                         \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        qsa_attention_merge_kernel<T, V>                                     \
            <<<merge_blocks, threads, shared_bytes, stream>>>(mp);           \
    } while (0)
#define KESTREL_LAUNCH_QSA_ATTN_MERGE_VEC(T)                                  \
    do {                                                                     \
        switch (pick_vec(sizeof(T))) {                                       \
            case 8:                                                          \
                KESTREL_LAUNCH_QSA_ATTN_MERGE(T, 8);                          \
                break;                                                       \
            case 4:                                                          \
                KESTREL_LAUNCH_QSA_ATTN_MERGE(T, 4);                          \
                break;                                                       \
            case 2:                                                          \
                KESTREL_LAUNCH_QSA_ATTN_MERGE(T, 2);                          \
                break;                                                       \
            default:                                                         \
                KESTREL_LAUNCH_QSA_ATTN_MERGE(T, 1);                          \
                break;                                                       \
        }                                                                    \
    } while (0)
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                KESTREL_LAUNCH_QSA_ATTN_SPLIT_VEC(float);
                break;
            case KESTREL_DTYPE_F16:
                KESTREL_LAUNCH_QSA_ATTN_SPLIT_VEC(__half);
                break;
            case KESTREL_DTYPE_BF16:
                KESTREL_LAUNCH_QSA_ATTN_SPLIT_VEC(__nv_bfloat16);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                KESTREL_LAUNCH_QSA_ATTN_MERGE_VEC(float);
                break;
            case KESTREL_DTYPE_F16:
                KESTREL_LAUNCH_QSA_ATTN_MERGE_VEC(__half);
                break;
            case KESTREL_DTYPE_BF16:
                KESTREL_LAUNCH_QSA_ATTN_MERGE_VEC(__nv_bfloat16);
                break;
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
#undef KESTREL_LAUNCH_QSA_ATTN_MERGE_VEC
#undef KESTREL_LAUNCH_QSA_ATTN_MERGE
#undef KESTREL_LAUNCH_QSA_ATTN_SPLIT_VEC
#undef KESTREL_LAUNCH_QSA_ATTN_SPLIT
        return check_kernel_launch();
    }
#define KESTREL_LAUNCH_QSA_ATTN(T, V)                                         \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(            \
            reinterpret_cast<const void*>(qsa_attention_kernel<T, V>),        \
            shared_bytes, max_shared, &shared_cache);                         \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        qsa_attention_kernel<T, V>                                           \
            <<<blocks, threads, shared_bytes, stream>>>(p);                  \
    } while (0)
#define KESTREL_LAUNCH_QSA_ATTN_VEC(T)                                        \
    do {                                                                     \
        switch (pick_vec(sizeof(T))) {                                       \
            case 8:                                                          \
                KESTREL_LAUNCH_QSA_ATTN(T, 8);                                \
                break;                                                       \
            case 4:                                                          \
                KESTREL_LAUNCH_QSA_ATTN(T, 4);                                \
                break;                                                       \
            case 2:                                                          \
                KESTREL_LAUNCH_QSA_ATTN(T, 2);                                \
                break;                                                       \
            default:                                                         \
                KESTREL_LAUNCH_QSA_ATTN(T, 1);                                \
                break;                                                       \
        }                                                                    \
    } while (0)
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            KESTREL_LAUNCH_QSA_ATTN_VEC(float);
            break;
        case KESTREL_DTYPE_F16:
            KESTREL_LAUNCH_QSA_ATTN_VEC(__half);
            break;
        case KESTREL_DTYPE_BF16:
            KESTREL_LAUNCH_QSA_ATTN_VEC(__nv_bfloat16);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
#undef KESTREL_LAUNCH_QSA_ATTN_VEC
#undef KESTREL_LAUNCH_QSA_ATTN
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia