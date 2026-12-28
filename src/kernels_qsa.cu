#include "kernels.h"

#include "kernels_common.cuh"
#include "kernels_kv_int8.h"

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

/* Single-block decode prep: pooled groups, tail keys, tail position and
 * unused-tail zeroing in one launch.  Restricted to one sequence, one kv head
 * and head_dim 128; every arithmetic step matches the standalone pool /
 * tail_keys / tail_pos kernels bitwise, and the tail updates run after a
 * barrier so the pool still reads the previous tail. */
struct QsaDecodePrepParams {
    const void* k_raw;
    const void* k_norm;
    const uint32_t* positions;
    const float* cache;
    const uint32_t* seq_slots;
    const uint32_t* seq_lens;
    const uint32_t* query_lens;
    void* pooled_keys;
    void* tail_keys;
    uint32_t* tail_pos;
    uint64_t tokens;
    uint64_t max_groups;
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
__global__ void qsa_decode_prep_kernel(QsaDecodePrepParams p) {
    __shared__ float normed[128];
    __shared__ float reduce[32];
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    const uint64_t d = p.head_dim;
    const uint64_t qlen = static_cast<uint64_t>(p.query_lens[0]);
    const uint64_t slen = static_cast<uint64_t>(p.seq_lens[0]);
    const uint64_t prior = slen - qlen;
    const uint64_t complete_before = prior / p.ratio;
    const uint64_t complete_after = slen / p.ratio;
    uint64_t active_groups = p.max_new_groups;
    if (complete_after <= complete_before) {
        active_groups = 0;
    } else if (active_groups > complete_after - complete_before) {
        active_groups = complete_after - complete_before;
    }
    const uint64_t slot = static_cast<uint64_t>(p.seq_slots[0]);
    const T* k_raw = static_cast<const T*>(p.k_raw);
    T* tail = static_cast<T*>(p.tail_keys);
    const T* k_norm = static_cast<const T*>(p.k_norm);
    T* pooled = static_cast<T*>(p.pooled_keys);
    const uint64_t prev_tail = prior % p.ratio;
    const uint64_t old_tail_start = prior - prev_tail;
    for (uint64_t group_local = 0; group_local < active_groups; ++group_local) {
        const uint64_t group = complete_before + group_local;
        const uint64_t group_start_rank = group * p.ratio;
        uint64_t group_start_pos = 0;
        if (group_start_rank < prior) {
            group_start_pos = static_cast<uint64_t>(p.tail_pos[slot]);
        } else {
            group_start_pos =
                static_cast<uint64_t>(p.positions[group_start_rank - prior]);
        }
        float local_sum_sq = 0.0f;
        for (uint64_t dim = tid; dim < d; dim += threads) {
            double sum = 0.0;
            for (uint64_t member = 0; member < p.ratio; ++member) {
                const uint64_t rank = group_start_rank + member;
                float value = 0.0f;
                if (rank < prior) {
                    const uint64_t row = rank - old_tail_start;
                    const uint64_t index =
                        ((slot * p.ratio + row) * p.kv_heads) * d + dim;
                    value = to_float(tail[index]);
                } else {
                    const uint64_t index =
                        ((rank - prior) * p.kv_heads) * d + dim;
                    value = to_float(k_raw[index]);
                }
                sum += static_cast<double>(value);
            }
            const float mean =
                static_cast<float>(sum / static_cast<double>(p.ratio));
            const float rounded = DtypeRound<T>::apply(mean);
            normed[dim] = rounded;
            local_sum_sq += rounded * rounded;
        }
        const float sum_sq =
            block_reduce_sum_f32(local_sum_sq, tid, threads, reduce);
        const double inv_scale =
            1.0 / sqrt(static_cast<double>(sum_sq) / static_cast<double>(d) +
                       static_cast<double>(p.eps));
        for (uint64_t dim = tid; dim < d; dim += threads) {
            const double gamma =
                static_cast<double>(to_float(k_norm[dim]));
            const double value =
                static_cast<double>(normed[dim]) * inv_scale * gamma;
            normed[dim] = DtypeRound<T>::apply(static_cast<float>(value));
        }
        __syncthreads();
        const uint64_t out_base =
            ((slot * p.max_groups + group) * p.kv_heads) * d;
        const uint64_t half = p.rotary_dim / 2;
        for (uint64_t pair = tid; pair < half; pair += threads) {
            const uint64_t first = p.interleaved ? (pair * 2) : pair;
            const uint64_t second =
                p.interleaved ? (pair * 2 + 1) : (pair + half);
            const double x1 = static_cast<double>(normed[first]);
            const double x2 = static_cast<double>(normed[second]);
            const uint64_t cache_row = group_start_pos * p.rotary_dim;
            const double cos =
                static_cast<double>(p.cache[cache_row + pair]);
            const double sin =
                static_cast<double>(p.cache[cache_row + half + pair]);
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
        __syncthreads();
    }
    const uint64_t new_tail = slen % p.ratio;
    if (tid == 0) {
        if (new_tail == 0) {
            p.tail_pos[slot] = 0;
        } else {
            const uint64_t new_start = slen - new_tail;
            if (!(prev_tail > 0 && new_start == old_tail_start)) {
                const uint64_t offset = new_start - prior;
                if (offset < qlen && offset < p.tokens) {
                    p.tail_pos[slot] = p.positions[offset];
                }
            }
        }
    }
    const uint64_t row_width = p.kv_heads * d;
    const uint64_t unused_rows = p.ratio - new_tail;
    const uint64_t zero_total = unused_rows * row_width;
    for (uint64_t index = tid; index < zero_total; index += threads) {
        const uint64_t row = new_tail + index / row_width;
        const uint64_t offset = index % row_width;
        const uint64_t dst =
            ((slot * p.ratio + row) * p.kv_heads) * d + offset;
        tail[dst] = static_cast<T>(0);
    }
    const uint64_t total = p.tokens * p.kv_heads * d;
    const uint64_t new_start = new_tail == 0 ? slen : slen - new_tail;
    for (uint64_t index = tid; index < total; index += threads) {
        const uint64_t dim = index % d;
        const uint64_t tmp = index / d;
        const uint64_t kvh = tmp % p.kv_heads;
        const uint64_t token = tmp / p.kv_heads;
        if (new_tail == 0) {
            continue;
        }
        const uint64_t rank = prior + token;
        if (rank < new_start) {
            continue;
        }
        const uint64_t row = rank % p.ratio;
        const uint64_t dst =
            ((slot * p.ratio + row) * p.kv_heads + kvh) * d + dim;
        tail[dst] = k_raw[index];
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
    int cache_scores;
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

/* Split indexer scoring + selection path. Scoring is distributed across
 * (group-block, token) blocks so token=1 decode can use the whole device and
 * prefill blocks stay small; selection runs one block per token with
 * parallel histogram scans and a warp-shuffle bitonic sort. */
template <typename T, int VEC, int NH>
__global__ void qsa_select_score_kernel(QsaSelectParams p) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t local_token = blockIdx.y;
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
    const uint64_t complete = (rank + 1) / p.ratio;
    if (complete == 0) {
        return;
    }
    if (static_cast<uint64_t>(blockIdx.x) * warps >= complete) {
        return;
    }
    const uint64_t slot = static_cast<uint64_t>(p.seq_slots[seq]);
    const uint64_t d = p.head_dim;
    const T* q = static_cast<const T*>(p.q);
    const T* pooled = static_cast<const T*>(p.pooled_keys);
    const T* q_row = q + token * (static_cast<uint64_t>(NH) * d);
    float q_reg[NH * VEC];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
        float tmp[VEC];
        load_vec_as_float<T, VEC>(q_row + h * d + lane * VEC, tmp);
#pragma unroll
        for (int jj = 0; jj < VEC; ++jj) {
            q_reg[h * VEC + jj] = tmp[jj];
        }
    }
    float* scores = p.workspace + local_token * p.max_groups;
    const double inv_sqrt_d = 1.0 / sqrt(static_cast<double>(d));
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * warps;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         g < complete; g += stride) {
        const uint64_t k_base = (slot * p.max_groups + g) * d;
        float ktmp[VEC];
        load_vec_as_float<T, VEC>(pooled + k_base + lane * VEC, ktmp);
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int jj = 0; jj < VEC; ++jj) {
                dot = fmaf(q_reg[h * VEC + jj], ktmp[jj], dot);
            }
            const float head_dot = warp_sum(dot);
            if (head_dot > 0.0f) {
                sum += head_dot;
            }
        }
        if (lane == 0) {
            scores[g] = static_cast<float>(static_cast<double>(sum) * inv_sqrt_d);
        }
    }
}

template <typename T>
__device__ __forceinline__ void qsa_sel_mma_m16n8k16(float d[4], uint32_t a0,
                                                     uint32_t a1, uint32_t a2,
                                                     uint32_t a3, uint32_t b0,
                                                     uint32_t b1) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

/* Tensor-core indexer scoring for the Qwen4 geometry (4 q heads, 1 kv head,
 * head_dim 128).  One CTA holds 32 query tokens (8 warps x 4 tokens x 4
 * heads, one m16n8k16 query tile per warp) and walks a stripe of 64-group
 * key stages staged once in shared memory (double-buffered through
 * registers).  Each m16n8k16 result for a (token, group) sums the four head
 * relus in the same order as the 4-token kernel, so the scores are bitwise
 * identical while key reads drop by 8x. */
constexpr int kQsaSelTcKeyStage = 64;
constexpr int kQsaSelTcKeyStride = 136; /* halves per staged key row (128+8) */

template <typename T>
__global__ __launch_bounds__(256, 2) void qsa_select_score_tc_kernel(
    QsaSelectParams p) {
    constexpr int kHD = 128;
    constexpr int kNh = 4;
    constexpr int kQT = 32;   /* tokens per CTA */
    constexpr int kNB = kQsaSelTcKeyStage;
    constexpr int kKS = kQsaSelTcKeyStride;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned gid = lane >> 2;
    const unsigned tig = lane & 3u;
    const uint64_t local_base = static_cast<uint64_t>(blockIdx.y) * kQT;
    const uint64_t wave_tokens = p.tokens - p.token_offset;
    if (local_base >= wave_tokens) {
        return;
    }
    const uint64_t token_base = p.token_offset + local_base;
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[0]);
    const uint64_t qlen = static_cast<uint64_t>(p.query_lens[0]);
    if (token_base >= qlen) {
        return;
    }
    const uint64_t prior = seq_len - qlen;
    uint64_t last_tok = token_base + (kQT - 1u);
    if (last_tok >= p.tokens) last_tok = p.tokens - 1u;
    if (last_tok >= qlen) last_tok = qlen - 1u;
    if (last_tok < token_base) last_tok = token_base;
    const uint64_t hi = (prior + last_tok + 1u) / p.ratio;
    if (hi == 0) {
        return;
    }
    const uint64_t first =
        static_cast<uint64_t>(blockIdx.x) * kNB;
    if (first >= hi) {
        return;
    }
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * kNB;
    const uint64_t slot = static_cast<uint64_t>(p.seq_slots[0]);
    const uint64_t slot_base = slot * p.max_groups;
    const T* q = static_cast<const T*>(p.q);
    const T* pooled = static_cast<const T*>(p.pooled_keys);
    /* A fragments: rows r = head*4 + token_local, matching the old 4-token
     * kernel so the per-score head relu sum order is unchanged. */
    uint32_t qa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint32_t koff = static_cast<uint32_t>(ks * 16);
        const uint32_t col0 = koff + 2u * tig;
        const uint32_t col1 = col0 + 8u;
        const uint32_t row0 = gid;
        const uint32_t row1 = gid + 8u;
        const uint64_t tok0 = token_base + warp * 4u + (row0 & 3u);
        const uint64_t tok1 = token_base + warp * 4u + (row1 & 3u);
        const bool ok0 = (warp * 4u + (row0 & 3u)) < wave_tokens &&
                         tok0 < p.tokens && tok0 < qlen;
        const bool ok1 = (warp * 4u + (row1 & 3u)) < wave_tokens &&
                         tok1 < p.tokens && tok1 < qlen;
        const uint64_t idx0 =
            (tok0 * kNh + (row0 >> 2)) * kHD;
        const uint64_t idx1 =
            (tok1 * kNh + (row1 >> 2)) * kHD;
        qa[ks][0] = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(
                           q + idx0 + col0)) : 0u;
        qa[ks][1] = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(
                           q + idx1 + col0)) : 0u;
        qa[ks][2] = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(
                           q + idx0 + col1)) : 0u;
        qa[ks][3] = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(
                           q + idx1 + col1)) : 0u;
    }
    __shared__ __align__(16) uint16_t
        s_keys[2][kNB * kKS];
    constexpr int kVecsPerRow = kHD / 8;
    constexpr int kStageVecs = kNB * kVecsPerRow;
    constexpr int kPf = kStageVecs / 256;
    uint4 pf[kPf];
    auto load_stage = [&](uint64_t b0) {
#pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + static_cast<int>(tid);
            const int row = e / kVecsPerRow;
            const int vec = e % kVecsPerRow;
            const uint64_t g = b0 + static_cast<uint64_t>(row);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < hi && g < p.max_groups) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    pooled + (slot_base + g) * kHD + vec * 8));
            }
            pf[i] = v;
        }
    };
    auto store_stage = [&](int buf) {
#pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + static_cast<int>(tid);
            const int row = e / kVecsPerRow;
            const int vec = e % kVecsPerRow;
            *reinterpret_cast<uint4*>(
                s_keys[buf] + row * kKS + vec * 8) = pf[i];
        }
    };
    load_stage(first);
    store_stage(0);
    __syncthreads();
    const float scale_hi = __uint_as_float(0x3DB504F3u);
    const float scale_lo = __uint_as_float(0x30CFE77Au);
    int buf = 0;
    for (uint64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) {
            load_stage(b0 + stride);
        }
        const uint16_t* keys = s_keys[buf];
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f;
            acc[n][1] = 0.0f;
            acc[n][2] = 0.0f;
            acc[n][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint16_t* kr =
                    keys + (n * 8u + gid) * kKS + ks * 16u + 2u * tig;
                const uint32_t b0r =
                    *reinterpret_cast<const uint32_t*>(kr);
                const uint32_t b1r =
                    *reinterpret_cast<const uint32_t*>(kr + 8);
                qsa_sel_mma_m16n8k16<T>(acc[n], qa[ks][0], qa[ks][1],
                                        qa[ks][2], qa[ks][3], b0r, b1r);
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, acc[n][0], 16);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, acc[n][1], 16);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, acc[n][2], 16);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, acc[n][3], 16);
            const bool hi = (lane >= 16u);
            const float h0 = hi ? p1 : acc[n][0];
            const float h1 = hi ? acc[n][1] : p0;
            const float h2 = hi ? p3 : acc[n][2];
            const float h3 = hi ? acc[n][3] : p2;
            float s = (h0 > 0.0f ? h0 : 0.0f);
            s += (h1 > 0.0f ? h1 : 0.0f);
            s += (h2 > 0.0f ? h2 : 0.0f);
            s += (h3 > 0.0f ? h3 : 0.0f);
            const uint64_t tok_l = warp * 4u + ((lane >> 2) & 3u);
            const uint64_t tok = token_base + tok_l;
            if (tok < p.tokens && tok < qlen) {
                const uint64_t g0 =
                    b0 + n * 8u + 2u * tig + (lane >> 4);
                if (g0 < p.max_groups) {
                    p.workspace[(local_base + tok_l) * p.max_groups + g0] =
                        fmaf(s, scale_hi, s * scale_lo);
                }
            }
        }
        if (more) {
            store_stage(1 - buf);
        }
        __syncthreads();
        buf = 1 - buf;
    }
}

/* Decode-verify tensor-core scorer for small token waves (1..8 tokens).
 * The 32-token kernel assigns one warp to each four-token tile, so with m<=8
 * six of eight warps compute zero rows and only payload-inefficient stripes
 * run.  Here all eight warps split the 64-group key stage (one m16n8k16 group
 * tile per warp) for the one or two four-token tiles, reading the stage keys
 * once.  The MMA inputs, accumulation order and head-relu sum order match the
 * 32-token kernel so scores are bitwise identical. */
template <typename T, int kTiles>
__global__ __launch_bounds__(256, 2) void qsa_select_score_tc_small_kernel(
    QsaSelectParams p) {
    constexpr int kHD = 128;
    constexpr int kNh = 4;
    constexpr int kNB = kQsaSelTcKeyStage;
    constexpr int kKS = kQsaSelTcKeyStride;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned gid = lane >> 2;
    const unsigned tig = lane & 3u;
    const uint64_t token_base = p.token_offset;
    const uint64_t wave_tokens = p.tokens - p.token_offset;
    if (wave_tokens == 0 || token_base >= p.tokens) {
        return;
    }
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[0]);
    const uint64_t qlen = static_cast<uint64_t>(p.query_lens[0]);
    if (token_base >= qlen) {
        return;
    }
    const uint64_t prior = seq_len - qlen;
    uint64_t last_tok = token_base + wave_tokens - 1u;
    if (last_tok >= p.tokens) last_tok = p.tokens - 1u;
    if (last_tok >= qlen) last_tok = qlen - 1u;
    if (last_tok < token_base) last_tok = token_base;
    const uint64_t hi = (prior + last_tok + 1u) / p.ratio;
    if (hi == 0) {
        return;
    }
    const uint64_t first = static_cast<uint64_t>(blockIdx.x) * kNB;
    if (first >= hi) {
        return;
    }
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kNB;
    const uint64_t slot = static_cast<uint64_t>(p.seq_slots[0]);
    const uint64_t slot_base = slot * p.max_groups;
    const T* q = static_cast<const T*>(p.q);
    const T* pooled = static_cast<const T*>(p.pooled_keys);
    uint32_t qa[kTiles][8][4];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        const uint64_t tok_off = static_cast<uint64_t>(t) * 4u;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t koff = static_cast<uint32_t>(ks * 16);
            const uint32_t col0 = koff + 2u * tig;
            const uint32_t col1 = col0 + 8u;
            const uint32_t row0 = gid;
            const uint32_t row1 = gid + 8u;
            const uint64_t tl0 = tok_off + (row0 & 3u);
            const uint64_t tl1 = tok_off + (row1 & 3u);
            const uint64_t tok0 = token_base + tl0;
            const uint64_t tok1 = token_base + tl1;
            const bool ok0 = tl0 < wave_tokens && tok0 < p.tokens && tok0 < qlen;
            const bool ok1 = tl1 < wave_tokens && tok1 < p.tokens && tok1 < qlen;
            const uint64_t idx0 = (tok0 * kNh + (row0 >> 2)) * kHD;
            const uint64_t idx1 = (tok1 * kNh + (row1 >> 2)) * kHD;
            qa[t][ks][0] = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(
                               q + idx0 + col0)) : 0u;
            qa[t][ks][1] = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(
                               q + idx1 + col0)) : 0u;
            qa[t][ks][2] = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(
                               q + idx0 + col1)) : 0u;
            qa[t][ks][3] = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(
                               q + idx1 + col1)) : 0u;
        }
    }
    __shared__ __align__(16) uint16_t s_keys[2][kNB * kKS];
    constexpr int kVecsPerRow = kHD / 8;
    constexpr int kStageVecs = kNB * kVecsPerRow;
    constexpr int kPf = kStageVecs / 256;
    uint4 pf[kPf];
    auto load_stage = [&](uint64_t b0) {
#pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + static_cast<int>(tid);
            const int row = e / kVecsPerRow;
            const int vec = e % kVecsPerRow;
            const uint64_t g = b0 + static_cast<uint64_t>(row);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < hi && g < p.max_groups) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    pooled + (slot_base + g) * kHD + vec * 8));
            }
            pf[i] = v;
        }
    };
    auto store_stage = [&](int buf) {
#pragma unroll
        for (int i = 0; i < kPf; ++i) {
            const int e = i * 256 + static_cast<int>(tid);
            const int row = e / kVecsPerRow;
            const int vec = e % kVecsPerRow;
            *reinterpret_cast<uint4*>(
                s_keys[buf] + row * kKS + vec * 8) = pf[i];
        }
    };
    load_stage(first);
    store_stage(0);
    __syncthreads();
    const float scale_hi = __uint_as_float(0x3DB504F3u);
    const float scale_lo = __uint_as_float(0x30CFE77Au);
    int buf = 0;
    for (uint64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) {
            load_stage(b0 + stride);
        }
        const uint16_t* keys = s_keys[buf];
        float acc[kTiles][4];
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            acc[t][0] = 0.0f;
            acc[t][1] = 0.0f;
            acc[t][2] = 0.0f;
            acc[t][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint16_t* kr =
                keys + (warp * 8u + gid) * kKS + ks * 16u + 2u * tig;
            const uint32_t b0r = *reinterpret_cast<const uint32_t*>(kr);
            const uint32_t b1r = *reinterpret_cast<const uint32_t*>(kr + 8);
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                qsa_sel_mma_m16n8k16<T>(acc[t], qa[t][ks][0], qa[t][ks][1],
                                        qa[t][ks][2], qa[t][ks][3], b0r, b1r);
            }
        }
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, acc[t][0], 16);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, acc[t][1], 16);
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, acc[t][2], 16);
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, acc[t][3], 16);
            const bool hi_lane = (lane >= 16u);
            const float h0 = hi_lane ? p1 : acc[t][0];
            const float h1 = hi_lane ? acc[t][1] : p0;
            const float h2 = hi_lane ? p3 : acc[t][2];
            const float h3 = hi_lane ? acc[t][3] : p2;
            float sc = (h0 > 0.0f ? h0 : 0.0f);
            sc += (h1 > 0.0f ? h1 : 0.0f);
            sc += (h2 > 0.0f ? h2 : 0.0f);
            sc += (h3 > 0.0f ? h3 : 0.0f);
            const uint64_t tok_l =
                static_cast<uint64_t>(t) * 4u + ((lane >> 2) & 3u);
            const uint64_t tok = token_base + tok_l;
            if (tok < p.tokens && tok < qlen) {
                const uint64_t g0 =
                    b0 + warp * 8u + 2u * tig + (lane >> 4);
                if (g0 < p.max_groups) {
                    p.workspace[tok_l * p.max_groups + g0] =
                        fmaf(sc, scale_hi, sc * scale_lo);
                }
            }
        }
        if (more) {
            store_stage(1 - buf);
        }
        __syncthreads();
        buf = 1 - buf;
    }
}

/* Bitonic sort of `n` (power of two, 32 <= n <= 512) key/id pairs held in
 * shared memory; first 5 stages run in warp registers via shuffles and only
 * cross-warp strides use shared memory. Matches the ordering (descending key,
 * ascending id) of the reference network. */
__device__ __forceinline__ void qsa_bitonic_sort_warp_512(
    uint32_t* keys, uint32_t* ids, int n, unsigned tid, unsigned blockDim_x) {
    const unsigned lane = tid & 31u;
    uint32_t key = 0u;
    uint32_t id = 0xFFFFFFFFu;
    if (tid < static_cast<unsigned>(n)) {
        key = keys[tid];
        id = ids[tid];
        for (int size = 2; size <= 32; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const uint32_t okey =
                    __shfl_xor_sync(0xFFFFFFFFu, key, stride);
                const uint32_t oid =
                    __shfl_xor_sync(0xFFFFFFFFu, id, stride);
                const bool is_lower = (lane & static_cast<unsigned>(stride)) == 0;
                const bool desc = (tid & static_cast<unsigned>(size)) == 0;
                const bool self_better = (key > okey) || (key == okey && id < oid);
                const bool want_better = (is_lower == desc);
                if (self_better != want_better) {
                    key = okey;
                    id = oid;
                }
            }
        }
        keys[tid] = key;
        ids[tid] = id;
    }
    __syncthreads();
    for (int size = 64; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            for (unsigned idx = tid; idx < static_cast<unsigned>(n);
                 idx += blockDim_x) {
                const unsigned partner = idx ^ static_cast<unsigned>(stride);
                if (partner > idx) {
                    const uint32_t ka = keys[idx];
                    const uint32_t kb = keys[partner];
                    const uint32_t ia = ids[idx];
                    const uint32_t ib = ids[partner];
                    const bool better_b =
                        (kb > ka) || (kb == ka && ib < ia);
                    const bool better_a =
                        (ka > kb) || (ka == kb && ia < ib);
                    const bool desc = (idx & static_cast<unsigned>(size)) == 0;
                    const bool swap = desc ? better_b : better_a;
                    if (swap) {
                        keys[idx] = kb;
                        keys[partner] = ka;
                        ids[idx] = ib;
                        ids[partner] = ia;
                    }
                }
            }
            __syncthreads();
        }
        if (tid < static_cast<unsigned>(n)) {
            key = keys[tid];
            id = ids[tid];
            const bool desc = (tid & static_cast<unsigned>(size)) == 0;
            for (int stride = 16; stride > 0; stride >>= 1) {
                const uint32_t okey =
                    __shfl_xor_sync(0xFFFFFFFFu, key, stride);
                const uint32_t oid =
                    __shfl_xor_sync(0xFFFFFFFFu, id, stride);
                const bool is_lower =
                    (lane & static_cast<unsigned>(stride)) == 0;
                const bool self_better = (key > okey) || (key == okey && id < oid);
                const bool want_better = (is_lower == desc);
                if (self_better != want_better) {
                    key = okey;
                    id = oid;
                }
            }
            keys[tid] = key;
            ids[tid] = id;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void qsa_bitonic_sort_shared(
    uint32_t* keys, uint32_t* ids, int n, unsigned tid, unsigned blockDim_x) {
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = static_cast<int>(tid); idx < n;
                 idx += static_cast<int>(blockDim_x)) {
                const int partner = idx ^ stride;
                if (partner > idx) {
                    const uint32_t ka = keys[idx];
                    const uint32_t kb = keys[partner];
                    const uint32_t ia = ids[idx];
                    const uint32_t ib = ids[partner];
                    const bool better_b = (kb > ka) || (kb == ka && ib < ia);
                    const bool better_a = (ka > kb) || (ka == kb && ia < ib);
                    const bool desc = ((idx & size) == 0);
                    const bool swap = desc ? better_b : better_a;
                    if (swap) {
                        keys[idx] = kb;
                        keys[partner] = ka;
                        ids[idx] = ib;
                        ids[partner] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int kMaxSel, bool kUnsorted = false>
__global__ __launch_bounds__(kQsaSelFastThreads, 3) void qsa_select_finish_kernel(QsaSelectParams p) {
    constexpr int kSelStore = kUnsorted ? 1 : kMaxSel;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_sel_keys[kSelStore];
    __shared__ uint32_t s_sel_ids[kSelStore];
    __shared__ uint32_t s_warp_tot[32];
    __shared__ uint32_t s_warp_base[32];
    __shared__ uint32_t s_counter;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_tie_min;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = blockDim.x >> 5;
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
    int32_t* row = p.selected_out + token * p.selected_width;
    for (uint64_t index = tid; index < p.selected_width;
         index += blockDim.x) {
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
    const uint64_t group_budget = p.group_budget;
    const uint64_t k =
        group_budget < complete ? group_budget : complete;
    if (k == 0) {
        return;
    }
    (void)slot;
    float* scores = p.workspace + local_token * p.max_groups;
    if (p.cache_scores != 0) {
        extern __shared__ __align__(16) unsigned char s_dyn_raw[];
        float* s_scores = reinterpret_cast<float*>(s_dyn_raw);
        for (uint64_t idx = tid; idx < complete; idx += blockDim.x) {
            s_scores[idx] = scores[idx];
        }
        __syncthreads();
        scores = s_scores;
    }
    const uint64_t k_count = k;
    if (k_count == complete) {
        if constexpr (kUnsorted) {
            const uint64_t entries_direct = k_count * p.ratio;
            for (uint64_t idx = tid; idx < entries_direct;
                 idx += blockDim.x) {
                const uint64_t pick = idx / p.ratio;
                const uint64_t off = idx % p.ratio;
                row[idx] = static_cast<int32_t>(pick * p.ratio + off);
            }
            return;
        } else {
            for (uint64_t idx = tid; idx < k_count; idx += blockDim.x) {
                s_sel_keys[idx] = qsa_float_to_ordered_u32(scores[idx]);
                s_sel_ids[idx] = static_cast<uint32_t>(idx);
            }
            __syncthreads();
        }
    } else {
        uint32_t prefix = 0;
        uint32_t mask = 0;
        uint64_t rem = k_count;
        const int shifts[3] = {21, 10, 0};
        const uint32_t widths[3] = {0x7FFu, 0x7FFu, 0x3FFu};
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = shifts[pass];
            const uint32_t width = widths[pass];
            for (int b = tid; b < 2048; b += blockDim.x) {
                s_hist[b] = 0u;
            }
            __syncthreads();
            for (uint64_t idx = tid; idx < complete; idx += blockDim.x) {
                const uint32_t key = qsa_float_to_ordered_u32(scores[idx]);
                if ((key & mask) == prefix) {
                    const uint32_t digit = (key >> shift) & width;
                    atomicAdd(&s_hist[digit], 1u);
                }
            }
            __syncthreads();
            const int digit_base = static_cast<int>(tid) * 4;
            const uint32_t c0 = s_hist[2047 - digit_base];
            const uint32_t c1 = s_hist[2046 - digit_base];
            const uint32_t c2 = s_hist[2045 - digit_base];
            const uint32_t c3 = s_hist[2044 - digit_base];
            const uint32_t l0 = c0;
            const uint32_t l1 = l0 + c1;
            const uint32_t l2 = l1 + c2;
            const uint32_t l3 = l2 + c3;
            const uint32_t tot = l3;
            uint32_t v = tot;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
                if (lane >= static_cast<unsigned>(off)) {
                    v += n;
                }
            }
            if (lane == 31) {
                s_warp_tot[warp] = v;
            }
            __syncthreads();
            if (tid < 32) {
                const uint32_t wt = (tid < warps) ? s_warp_tot[tid] : 0u;
                uint32_t w = wt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w, off);
                    if (lane >= static_cast<unsigned>(off)) {
                        w += n;
                    }
                }
                if (tid < warps) {
                    s_warp_base[tid] = w - wt;
                }
            }
            __syncthreads();
            const uint32_t thread_base = (v - tot) + s_warp_base[warp];
            const uint32_t p0 = thread_base + l0;
            const uint32_t p1 = thread_base + l1;
            const uint32_t p2 = thread_base + l2;
            const uint32_t p3 = thread_base + l3;
            uint32_t chosen = 0u;
            bool have = false;
            uint32_t above = 0u;
            if (thread_base < rem && p0 >= rem) {
                chosen = 2047u - static_cast<uint32_t>(digit_base);
                above = thread_base;
                have = true;
            } else if (p0 < rem && p1 >= rem) {
                chosen = 2046u - static_cast<uint32_t>(digit_base);
                above = p0;
                have = true;
            } else if (p1 < rem && p2 >= rem) {
                chosen = 2045u - static_cast<uint32_t>(digit_base);
                above = p1;
                have = true;
            } else if (p2 < rem && p3 >= rem) {
                chosen = 2044u - static_cast<uint32_t>(digit_base);
                above = p2;
                have = true;
            }
            if (have) {
                s_prefix = prefix | (chosen << shift);
                s_mask = mask | (width << shift);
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
            s_tie_min = 0xFFFFFFFFu;
        }
        __syncthreads();
        const uint32_t k32 = static_cast<uint32_t>(k_count);
        for (uint64_t base_idx = 0; base_idx < complete;
             base_idx += blockDim.x) {
            const uint64_t idx = base_idx + tid;
            const bool active = idx < complete;
            const uint32_t key =
                active ? qsa_float_to_ordered_u32(scores[idx]) : 0u;
            if (active && key == threshold) {
                atomicMin(&s_tie_min, static_cast<uint32_t>(idx));
            }
            const bool pred = active && (key > threshold);
            const unsigned ballot = __ballot_sync(0xFFFFFFFFu, pred);
            if (ballot != 0u) {
                const unsigned leader = __ffs(ballot) - 1;
                uint32_t base_pos = 0;
                if (lane == leader) {
                    base_pos = atomicAdd(&s_counter, __popc(ballot));
                }
                base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, leader);
                if (pred) {
                    const uint32_t pos =
                        base_pos +
                        __popc(ballot & ((1u << lane) - 1u));
                    if (pos < k32) {
                        if constexpr (kUnsorted) {
                            for (uint64_t off = 0; off < p.ratio; ++off) {
                                row[pos * p.ratio + off] =
                                    static_cast<int32_t>(idx * p.ratio + off);
                            }
                        } else {
                            s_sel_keys[pos] = key;
                            s_sel_ids[pos] = static_cast<uint32_t>(idx);
                        }
                    }
                }
            }
        }
        __syncthreads();
        const uint64_t collected_gt =
            s_counter < k_count ? static_cast<uint64_t>(s_counter) : k_count;
        const uint64_t need = k_count - collected_gt;
        if (need > 0) {
            if (kUnsorted && need == 1) {
                const uint64_t idx = static_cast<uint64_t>(s_tie_min);
                if (tid < p.ratio) {
                    const uint32_t pos =
                        static_cast<uint32_t>(collected_gt);
                    row[pos * p.ratio + tid] =
                        static_cast<int32_t>(idx * p.ratio + tid);
                }
            } else {
                uint32_t written = 0;
                for (uint64_t base_idx = 0;
                     base_idx < complete &&
                     static_cast<uint64_t>(written) < need;
                     base_idx += blockDim.x) {
                    const uint64_t idx = base_idx + tid;
                    const bool active = idx < complete;
                    const uint32_t key = active
                        ? qsa_float_to_ordered_u32(scores[idx]) : 0u;
                    const bool eq = active && (key == threshold);
                    const unsigned ballot =
                        __ballot_sync(0xFFFFFFFFu, eq);
                    if (lane == 0) {
                        s_warp_tot[warp] = __popc(ballot);
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t run = 0;
                        for (unsigned w = 0; w < warps; ++w) {
                            const uint32_t c = s_warp_tot[w];
                            s_warp_base[w] = run;
                            run += c;
                        }
                        s_rem = run;
                    }
                    __syncthreads();
                    if (eq) {
                        const uint32_t pos =
                            static_cast<uint32_t>(collected_gt) + written +
                            s_warp_base[warp] +
                            __popc(ballot & ((1u << lane) - 1u));
                        if (pos < k32) {
                            if constexpr (kUnsorted) {
                                for (uint64_t off = 0; off < p.ratio;
                                     ++off) {
                                    row[pos * p.ratio + off] =
                                        static_cast<int32_t>(
                                            idx * p.ratio + off);
                                }
                            } else {
                                s_sel_keys[pos] = threshold;
                                s_sel_ids[pos] =
                                    static_cast<uint32_t>(idx);
                            }
                        }
                    }
                    written += s_rem;
                    __syncthreads();
                }
            }
        }
    }
    if constexpr (!kUnsorted) {
        int n = 1;
        while (n < static_cast<int>(k_count)) {
            n <<= 1;
        }
        const int sort_n = n < 32 ? 32 : n;
        for (int idx = static_cast<int>(tid); idx < sort_n;
             idx += static_cast<int>(blockDim.x)) {
            if (idx >= static_cast<int>(k_count)) {
                s_sel_keys[idx] = 0u;
                s_sel_ids[idx] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
        if (sort_n <= 512) {
            qsa_bitonic_sort_warp_512(s_sel_keys, s_sel_ids, sort_n, tid,
                                      blockDim.x);
        } else {
            qsa_bitonic_sort_shared(s_sel_keys, s_sel_ids, sort_n, tid,
                                    blockDim.x);
        }
        const uint64_t entries = k_count * p.ratio;
        for (uint64_t idx = tid; idx < entries; idx += blockDim.x) {
            const uint64_t pick = idx / p.ratio;
            const uint64_t off = idx % p.ratio;
            row[idx] = static_cast<int32_t>(
                static_cast<uint64_t>(s_sel_ids[pick]) * p.ratio + off);
        }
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

struct QsaAttentionGqaParams {
    const void* q;
    const void* k_cache;
    const void* v_cache;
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
    uint64_t block_size;
    uint64_t selected_width;
    uint64_t splits;
    uint64_t head_groups;
    uint64_t mask_cap;
    float softmax_scale;
};

constexpr int kQsaGqaHeadDim = 256;
constexpr int kQsaGqaWarps = 8;

template <int G, bool SPLIT = false>
constexpr size_t qsa_gqa_shared_floats() {
    constexpr size_t kWarps = kQsaGqaWarps;
    constexpr size_t kHD = kQsaGqaHeadDim;
    /* s_m, s_l, s_scale: 3*G*warps; s_denom: G; s_acc: G*warps*hd;
     * s_nan: G ints. Non-split also stages s_vfall/s_vcount for the NaN
     * fallback; split defers that replay to the merge kernel so the smaller
     * block fits three residents per SM on the decode path. */
    constexpr size_t base = 3 * static_cast<size_t>(G) * kWarps +
                            static_cast<size_t>(G) +
                            static_cast<size_t>(G) * kWarps * kHD +
                            static_cast<size_t>(G);
    if constexpr (SPLIT) {
        return base;
    } else {
        return base + kWarps * kHD + kWarps;
    }
}

/* GQA-shared sparse selected attention: one block covers G q-heads of a kv
 * head subgroup, loads each selected K/V vector once per warp entry and
 * updates all G heads in registers. Numerics mirror qsa_attention_kernel /
 * qsa_attention_split_kernel (same dot product and warp reduction order,
 * IEEE special-case softmax branches, per-head NaN fallback). */
template <typename T, int G, int VEC, bool SPLIT>
__global__ __launch_bounds__(256, 2) void qsa_attention_gqa_kernel(
    QsaAttentionGqaParams p) {
    constexpr int kWarps = kQsaGqaWarps;
    constexpr int kHD = kQsaGqaHeadDim;
    constexpr int kLaneDims = 8;
    constexpr int kIters = kLaneDims / VEC;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_m = reinterpret_cast<float*>(smem_raw);
    float* s_l = s_m + G * kWarps;
    float* s_scale = s_l + G * kWarps;
    float* s_denom = s_scale + G * kWarps;
    float* s_acc = s_denom + G;
    float* s_vfall = s_acc + static_cast<size_t>(G) * kWarps * kHD;
    float* s_vcount = s_vfall + kWarps * kHD;
    int* s_nan = SPLIT
                    ? reinterpret_cast<int*>(
                          s_acc + static_cast<size_t>(G) * kWarps * kHD)
                    : reinterpret_cast<int*>(s_vcount + kWarps);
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
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    T* out = static_cast<T*>(p.out);
    /* Locate the sequence owning this token. */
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
                float* part = p.partial +
                              (pair * p.splits + split) * (kHD + 4);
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
                const uint64_t out_base =
                    (token * nq + first_head + h) * kHD;
                for (uint64_t d = tid; d < kHD; d += blockDim.x) {
                    store_float(out + out_base + d, 0.0f);
                }
            }
        }
        return;
    }
    if (tid < G) {
        s_nan[tid] = 0;
    }
    __syncthreads();
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[seq]);
    const uint64_t seq_row = seq * p.max_blocks;
    const uint64_t kv_slot_stride = nkv * kHD;
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(
                      __ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    float q_reg[G][kLaneDims];
    const uint64_t q_token_base = token * nq * kHD;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const uint64_t q_base = q_token_base + (first_head + h) * kHD;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            float tmp[VEC];
            load_vec_as_float<T, VEC>(
                q + q_base +
                    (static_cast<uint64_t>(it) * 32 + lane) * VEC,
                tmp);
#pragma unroll
            for (int jj = 0; jj < VEC; ++jj) {
                q_reg[h][it * VEC + jj] = tmp[jj];
            }
        }
    }
    const int32_t* sel = p.selected_indices + token * p.selected_width;
    uint64_t begin = 0;
    uint64_t end = p.selected_width;
    if constexpr (SPLIT) {
        const uint64_t range =
            (p.selected_width + p.splits - 1) / p.splits;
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
            (block_id * bs + offset) * kv_slot_stride + kvh * kHD;
        float k_reg[kLaneDims];
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            float tmp[VEC];
            load_vec_as_float<T, VEC>(
                k_cache + base +
                    (static_cast<uint64_t>(it) * 32 + lane) * VEC,
                tmp);
#pragma unroll
            for (int jj = 0; jj < VEC; ++jj) {
                k_reg[it * VEC + jj] = tmp[jj];
            }
        }
        /* Issue the V fetch alongside K so both global loads overlap the
         * dot/reduction/softmax instead of paying two serial latencies. */
        float v_reg[kLaneDims];
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            float tmp[VEC];
            load_vec_as_float<T, VEC>(
                v_cache + base +
                    (static_cast<uint64_t>(it) * 32 + lane) * VEC,
                tmp);
#pragma unroll
            for (int jj = 0; jj < VEC; ++jj) {
                v_reg[it * VEC + jj] = tmp[jj];
            }
        }
        float dot[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                d = fmaf(q_reg[h][di], k_reg[di], d);
            }
            dot[h] = d;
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
        /* Encode "skip V accumulation" with beta = -0.0f (negative zero) so
         * no extra warp broadcast is needed; real betas are +0/+finite. */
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
                /* keep beta = -0.0f: skip V */
            } else {
                const float new_m = fmaxf(my_m, score);
                my_alpha =
                    (my_m == -INFINITY) ? 0.0f : __expf(my_m - new_m);
                my_beta = __expf(score - new_m);
                my_l = my_l * my_alpha + my_beta;
                my_m = new_m;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float alpha = __shfl_sync(0xFFFFFFFFu, my_alpha, h);
            const float beta = __shfl_sync(0xFFFFFFFFu, my_beta, h);
            if ((__float_as_uint(beta) & 0x80000000u) != 0u) {
                continue;
            }
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                acc[h][di] = fmaf(beta, v_reg[di], acc[h][di] * alpha);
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
            const uint64_t d =
                static_cast<uint64_t>(di / VEC) * (32 * VEC) +
                lane * VEC + (di % VEC);
            s_acc[row + d] = acc[h][di];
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
                uint64_t block_pos = 0;
                uint64_t offset = 0;
                if (bs_pow2) {
                    block_pos = pos >> bs_shift;
                    offset = pos & (bs - 1);
                } else {
                    block_pos = pos / bs;
                    offset = pos % bs;
                }
                const uint64_t block_id = static_cast<uint64_t>(
                    p.block_table[seq_row + block_pos]);
                const uint64_t base =
                    (block_id * bs + offset) * kv_slot_stride + kvh * kHD;
                float v_reg[kLaneDims];
#pragma unroll
                for (int it = 0; it < kIters; ++it) {
                    float tmp[VEC];
                    load_vec_as_float<T, VEC>(
                        v_cache + base +
                            (static_cast<uint64_t>(it) * 32 + lane) * VEC,
                        tmp);
#pragma unroll
                    for (int jj = 0; jj < VEC; ++jj) {
                        v_reg[it * VEC + jj] = tmp[jj];
                    }
                }
#pragma unroll
                for (int di = 0; di < kLaneDims; ++di) {
                    vacc[di] += v_reg[di];
                }
                ++count;
            }
#pragma unroll
            for (int di = 0; di < kLaneDims; ++di) {
                const uint64_t d =
                    static_cast<uint64_t>(di / VEC) * (32 * VEC) +
                    lane * VEC + (di % VEC);
                s_vfall[static_cast<uint64_t>(warp) * kHD + d] = vacc[di];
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
            float* part =
                p.partial + (pair * p.splits + split) * (kHD + 4);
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
    const uint64_t total = static_cast<uint64_t>(G) * kHD;
    for (uint64_t idx = tid; idx < total; idx += blockDim.x) {
        const uint64_t h = idx / kHD;
        const uint64_t d = idx % kHD;
        float* part = nullptr;
        if constexpr (SPLIT) {
            const uint64_t pair = token * nq + first_head + h;
            part = p.partial + (pair * p.splits + split) * (kHD + 4);
        }
        if (s_nan[h] != 0) {
            if constexpr (SPLIT) {
                part[4 + d] = 0.0f;
            } else {
                float numer = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    numer += s_vfall[static_cast<uint64_t>(w) * kHD + d];
                }
                float denom = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    denom += s_vcount[w];
                }
                const float value = denom > 0.0f ? numer / denom : 0.0f;
                store_float(
                    out + (token * nq + first_head + h) * kHD + d, value);
            }
            continue;
        }
        float numer = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            numer += s_acc[(h * kWarps + w) * kHD + d] *
                     s_scale[h * kWarps + w];
        }
        if constexpr (SPLIT) {
            part[4 + d] = numer;
        } else {
            const float value =
                s_denom[h] > 0.0f ? numer / s_denom[h] : 0.0f;
            store_float(
                out + (token * nq + first_head + h) * kHD + d, value);
        }
    }
}

/* Grouped-query tensor-core QSA attention for long-context prefill:
 * processes 8 adjacent queries of one sequence together over the union of
 * their selected positions, with BF16/FP16 mma.m16n8k16 (FP32 accumulate)
 * and exact IEEE special-case fallback per row. Requires the Qwen4 35B
 * geometry (head_dim 256, 16 q heads, 2 kv heads), 16-bit compute dtype,
 * one sequence, tokens >= 8 * sm_count (launcher gate) and max_kv <=
 * kQsaMmaMaxKv. */
constexpr uint64_t kQsaMmaMaxKv = 32768;
constexpr int kQsaMmaKStride = 520;
constexpr int kQsaMmaVStride = 24;

inline size_t qsa_mma_shared_bytes(uint64_t mask_cap) {
    const size_t mask_words =
        static_cast<size_t>((mask_cap + 3) >> 2);
    const size_t mask_bytes = (mask_words * 4 + 15) & ~static_cast<size_t>(15);
    return mask_bytes + static_cast<size_t>(16 * kQsaMmaKStride) * 2 +
           static_cast<size_t>(2 * 256 * kQsaMmaVStride) * 2 +
           static_cast<size_t>(16 * kQsaMmaKStride) * 2 +
           static_cast<size_t>(176) * 4;
}

__device__ __forceinline__ void qsa_cp_async_16(void* smem_dst,
                                               const void* global_src) {
    const unsigned saddr =
        static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr),
                 "l"(global_src));
}

__device__ __forceinline__ void qsa_cp_async_wait_all() {
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ uint64_t qsa_mma_pos_base(
    const int32_t* block_table,
    uint64_t pos,
    uint64_t bs,
    bool bs_pow2,
    unsigned bs_shift,
    uint64_t kv_slot_stride) {
    uint64_t block_pos = 0;
    uint64_t offset = 0;
    if (bs_pow2) {
        block_pos = pos >> bs_shift;
        offset = pos & (bs - 1);
    } else {
        block_pos = pos / bs;
        offset = pos % bs;
    }
    const uint64_t block_id = static_cast<uint64_t>(block_table[block_pos]);
    return (block_id * bs + offset) * kv_slot_stride;
}

__device__ __forceinline__ uint32_t qsa_pack_bf16_pair(float a, float b) {
    union {
        __nv_bfloat162 v;
        uint32_t u;
    } cvt;
    cvt.v = __floats2bfloat162_rn(a, b);
    return cvt.u;
}

__device__ __forceinline__ uint32_t qsa_pack_f16_pair(float a, float b) {
    union {
        __half2 v;
        uint32_t u;
    } cvt;
    cvt.v = __floats2half2_rn(a, b);
    return cvt.u;
}

template <typename T>
__device__ __forceinline__ bool qsa_pair_nonfinite(uint32_t w) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return ((w & 0x7F80u) == 0x7F80u) ||
               (((w >> 16) & 0x7F80u) == 0x7F80u);
    } else {
        return ((w & 0x7C00u) == 0x7C00u) ||
               (((w >> 16) & 0x7C00u) == 0x7C00u);
    }
}

template <typename T>
__device__ __forceinline__ uint32_t qsa_pack_pair(float a, float b) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return qsa_pack_bf16_pair(a, b);
    } else {
        return qsa_pack_f16_pair(a, b);
    }
}

template <typename T>
__device__ __forceinline__ void qsa_mma_m16n8k16(float d[4], uint32_t a0,
                                                 uint32_t a1, uint32_t a2,
                                                 uint32_t a3, uint32_t b0,
                                                 uint32_t b1) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

template <typename T>
__global__ __launch_bounds__(256, 1) void qsa_attention_mma_kernel(
    QsaAttentionGqaParams p) {
    constexpr int kHD = 256;
    constexpr int kNq = 16;
    constexpr int kNkv = 2;
    constexpr int kTokensPerBlock = 8;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned group = lane >> 2;
    const unsigned lane_pair = lane & 3u;
    const uint64_t t0 =
        static_cast<uint64_t>(blockIdx.x) * kTokensPerBlock;
    if (t0 >= p.num_tokens) {
        return;
    }
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const size_t mask_words = static_cast<size_t>((p.mask_cap + 3) >> 2);
    const size_t mask_bytes_aligned =
        (mask_words * 4 + 15) & ~static_cast<size_t>(15);
    uint32_t* s_mask_words = reinterpret_cast<uint32_t*>(smem_raw);
    unsigned char* after_mask = smem_raw + mask_bytes_aligned;
    uint16_t* s_k = reinterpret_cast<uint16_t*>(after_mask);
    uint16_t* s_v = s_k + 16 * kQsaMmaKStride;
    uint16_t* s_vsrc = s_v + kNkv * kHD * kQsaMmaVStride;
    uint32_t* s_tile_pos =
        reinterpret_cast<uint32_t*>(s_vsrc + 16 * kQsaMmaKStride);
    uint32_t* s_tile_mask = s_tile_pos + 16;
    uint32_t* s_pending_pos = s_tile_mask + 16;
    uint32_t* s_pending_mask = s_pending_pos + 64;
    uint32_t* s_state = s_pending_mask + 64;
    uint32_t* s_nan_rows = s_state + 8;
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[0]);
    const T* q_vals = static_cast<const T*>(p.q);
    const T* k_vals = static_cast<const T*>(p.k_cache);
    const T* v_vals = static_cast<const T*>(p.v_cache);
    T* out_vals = static_cast<T*>(p.out);
    for (size_t w = tid; w < mask_words; w += blockDim.x) {
        s_mask_words[w] = 0u;
    }
    if (tid < 8) {
        s_state[tid] = 0u;
        s_nan_rows[tid] = 0u;
    }
    __syncthreads();
    /* Each warp marks one token slot's selected positions in the shared
     * bitmap: byte per position, bit q = token slot q. */
    {
        const uint64_t tok = t0 + warp;
        if (tok < p.num_tokens) {
            const int32_t* row = p.selected_indices + tok * p.selected_width;
            for (uint64_t j = lane; j < p.selected_width; j += 32) {
                const int32_t entry = row[j];
                if (entry >= 0 &&
                    static_cast<uint64_t>(entry) < seq_len) {
                    const uint32_t pos = static_cast<uint32_t>(entry);
                    const uint32_t bit = (pos & 3u) * 8u + warp;
                    const uint32_t prev =
                        atomicOr(&s_mask_words[pos >> 2], 1u << bit);
                    if ((prev & (1u << bit)) != 0u) {
                        atomicOr(&s_state[4], 1u);
                    }
                }
            }
        }
    }
    __syncthreads();
    const unsigned token_pair = warp & 3u;
    const unsigned kvh = warp >> 2;
    const uint64_t tok_a = t0 + 2u * token_pair;
    const uint64_t tok_b = tok_a + 1u;
    const uint32_t head = kvh * 8u + group;
    uint32_t q_reg[16][4];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        const uint64_t dim0 =
            static_cast<uint64_t>(ks) * 16u + 2u * lane_pair;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint64_t d = dim0 + (half ? 8u : 0u);
            if (tok_a < p.num_tokens) {
                q_reg[ks][half ? 2 : 0] = *reinterpret_cast<const uint32_t*>(
                    q_vals + (tok_a * kNq + head) * kHD + d);
            } else {
                q_reg[ks][half ? 2 : 0] = 0u;
            }
            if (tok_b < p.num_tokens) {
                q_reg[ks][half ? 3 : 1] = *reinterpret_cast<const uint32_t*>(
                    q_vals + (tok_b * kNq + head) * kHD + d);
            } else {
                q_reg[ks][half ? 3 : 1] = 0u;
            }
        }
    }
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift =
        bs_pow2 ? static_cast<unsigned>(
                      __ffsll(static_cast<long long>(bs)) - 1)
                : 0u;
    const uint64_t kv_slot_stride = kNkv * kHD;
    const float scale = p.softmax_scale;
    const uint32_t bit_a = 1u << (2u * token_pair);
    const uint32_t bit_b = 1u << (2u * token_pair + 1u);
    float m_row0 = -INFINITY;
    float m_row1 = -INFINITY;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;
    int nan_row0 = 0;
    int nan_row1 = 0;
    float acc[32][4];
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[nt][j] = 0.0f;
        }
    }
    uint32_t scan_cursor = 0;
    uint32_t scan_pending = 0;
    while (true) {
        if (warp == 0) {
            while (scan_pending < 16 &&
                   scan_cursor < static_cast<uint32_t>(seq_len)) {
                const uint32_t base_pos = scan_cursor;
                const uint32_t pos = base_pos + lane;
                uint32_t mbytes = 0u;
                if (pos < static_cast<uint32_t>(seq_len)) {
                    const uint32_t word = s_mask_words[pos >> 2];
                    mbytes = (word >> ((pos & 3u) * 8u)) & 0xFFu;
                }
                const bool nz = mbytes != 0u;
                const unsigned ballot = __ballot_sync(0xFFFFFFFFu, nz);
                const unsigned cnt = __popc(ballot);
                if (nz) {
                    const unsigned rank =
                        __popc(ballot & ((1u << lane) - 1u));
                    s_pending_pos[scan_pending + rank] = pos;
                    s_pending_mask[scan_pending + rank] = mbytes;
                }
                scan_pending += cnt;
                scan_cursor = base_pos + 32u;
                if (scan_cursor > static_cast<uint32_t>(seq_len)) {
                    scan_cursor = static_cast<uint32_t>(seq_len);
                }
                __syncwarp();
            }
            if (scan_pending >= 16u) {
                if (lane < 16u) {
                    s_tile_pos[lane] = s_pending_pos[lane];
                    s_tile_mask[lane] = s_pending_mask[lane];
                }
                const uint32_t rem = scan_pending - 16u;
                __syncwarp();
                if (lane < rem) {
                    s_pending_pos[lane] = s_pending_pos[lane + 16u];
                    s_pending_mask[lane] = s_pending_mask[lane + 16u];
                }
                scan_pending = rem;
                if (lane == 0) {
                    s_state[2] = 1u;
                }
            } else if (scan_pending > 0u) {
                if (lane < 16u) {
                    if (lane < scan_pending) {
                        s_tile_pos[lane] = s_pending_pos[lane];
                        s_tile_mask[lane] = s_pending_mask[lane];
                    } else {
                        s_tile_pos[lane] = 0u;
                        s_tile_mask[lane] = 0u;
                    }
                }
                scan_pending = 0u;
                if (lane == 0) {
                    s_state[2] = 1u;
                }
            } else {
                if (lane == 0) {
                    s_state[2] = 0u;
                }
            }
            __syncwarp();
        }
        __syncthreads();
        if (s_state[2] == 0u) {
            break;
        }
        /* Async stage K and raw V for 16 union positions. */
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const uint32_t idx = static_cast<uint32_t>(it * 256) + tid;
            const uint32_t pidx = idx >> 6;
            const uint32_t rem = idx & 63u;
            const uint32_t kvi = rem >> 5;
            const uint32_t dim = (rem & 31u) * 8u;
            const uint32_t m = s_tile_mask[pidx];
            uint16_t* kdst =
                s_k + static_cast<size_t>(pidx) * kQsaMmaKStride +
                kvi * kHD + dim;
            uint16_t* vsrc =
                s_vsrc + static_cast<size_t>(pidx) * kQsaMmaKStride +
                kvi * kHD + dim;
            if (m != 0u) {
                uint64_t base = 0;
                if (lane == 0u) {
                    base = qsa_mma_pos_base(
                        p.block_table, s_tile_pos[pidx], bs, bs_pow2,
                        bs_shift, kv_slot_stride);
                }
                const uint32_t base_lo =
                    __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(base), 0);
                const uint32_t base_hi = __shfl_sync(
                    0xFFFFFFFFu, static_cast<uint32_t>(base >> 32), 0);
                base = (static_cast<uint64_t>(base_hi) << 32) | base_lo;
                qsa_cp_async_16(kdst, k_vals + base + kvi * kHD + dim);
                qsa_cp_async_16(vsrc, v_vals + base + kvi * kHD + dim);
            } else {
                *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(vsrc) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        qsa_cp_async_wait_all();
        __syncthreads();
        /* Transpose raw V into the permuted bank-conflict-free layout. */
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const uint32_t idx = static_cast<uint32_t>(it * 256) + tid;
            const uint32_t pp = idx & 7u;
            const uint32_t chunk =
                ((idx >> 3) & 3u) | (((idx >> 5) & 7u) << 2);
            const uint32_t kvi = (idx >> 8) & 1u;
            const uint32_t p0 = pp * 2u;
            const uint32_t dim = chunk * 8u;
            const uint4 v0 = *reinterpret_cast<const uint4*>(
                s_vsrc + static_cast<size_t>(p0) * kQsaMmaKStride +
                kvi * kHD + dim);
            const uint4 v1 = *reinterpret_cast<const uint4*>(
                s_vsrc + static_cast<size_t>(p0 + 1u) * kQsaMmaKStride +
                kvi * kHD + dim);
            if (qsa_pair_nonfinite<T>(v0.x) ||
                qsa_pair_nonfinite<T>(v0.y) ||
                qsa_pair_nonfinite<T>(v0.z) ||
                qsa_pair_nonfinite<T>(v0.w) ||
                qsa_pair_nonfinite<T>(v1.x) ||
                qsa_pair_nonfinite<T>(v1.y) ||
                qsa_pair_nonfinite<T>(v1.z) ||
                qsa_pair_nonfinite<T>(v1.w)) {
                atomicOr(&s_state[5], 1u);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t w0 =
                    (j < 2) ? v0.x : (j < 4) ? v0.y : (j < 6) ? v0.z : v0.w;
                const uint32_t w1 =
                    (j < 2) ? v1.x : (j < 4) ? v1.y : (j < 6) ? v1.z : v1.w;
                const uint32_t e0 = (w0 >> ((j & 1) * 16)) & 0xFFFFu;
                const uint32_t e1 = (w1 >> ((j & 1) * 16)) & 0xFFFFu;
                const uint32_t rrow =
                    ((2u * chunk + static_cast<uint32_t>(j)) & 7u) +
                    8u * chunk;
                *reinterpret_cast<uint32_t*>(
                    s_v + static_cast<size_t>(kvi * kHD + rrow) *
                              kQsaMmaVStride +
                    p0) = e0 | (e1 << 16);
            }
        }
        __syncthreads();
        /* Skip MMA/softmax updates for this warp's token pair when none of
         * the 16 union positions in this tile were selected by either token. */
        uint32_t pair_hit = 0u;
        if (lane < 16u) {
            pair_hit = s_tile_mask[lane] & (bit_a | bit_b);
        }
        if (__any_sync(0xFFFFFFFFu, pair_hit != 0u)) {
        /* QK^T: 16 rows (2 tokens x 8 heads) x 16 union positions. */
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t pos_row =
                    static_cast<uint32_t>(nt * 8) + group;
                const uint32_t* kptr = reinterpret_cast<const uint32_t*>(
                    s_k + static_cast<size_t>(pos_row) * kQsaMmaKStride +
                    kvh * kHD + ks * 16 + 2u * lane_pair);
                const uint32_t b0 = kptr[0];
                const uint32_t b1 = kptr[4];
                if (nt == 0) {
                    qsa_mma_m16n8k16<T>(s0, q_reg[ks][0], q_reg[ks][1],
                                        q_reg[ks][2], q_reg[ks][3], b0, b1);
                } else {
                    qsa_mma_m16n8k16<T>(s1, q_reg[ks][0], q_reg[ks][1],
                                        q_reg[ks][2], q_reg[ks][3], b0, b1);
                }
            }
        }
        /* Mask, softmax update and PV weight fragments. */
        const uint32_t col0 = 2u * lane_pair;
        uint32_t tm[4];
        tm[0] = s_tile_mask[col0];
        tm[1] = s_tile_mask[col0 + 1u];
        tm[2] = s_tile_mask[col0 + 8u];
        tm[3] = s_tile_mask[col0 + 9u];
        float raw_a[4] = {s0[0], s0[1], s1[0], s1[1]};
        float raw_b[4] = {s0[2], s0[3], s1[2], s1[3]};
        float sa[4];
        float sb[4];
        bool aa[4];
        bool ab[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool allow_a = (tm[j] & bit_a) != 0u;
            const bool allow_b = (tm[j] & bit_b) != 0u;
            const float va = raw_a[j] * scale;
            const float vb = raw_b[j] * scale;
            if (allow_a && !isfinite(va)) {
                nan_row0 = 1;
            }
            if (allow_b && !isfinite(vb)) {
                nan_row1 = 1;
            }
            aa[j] = allow_a && isfinite(va);
            ab[j] = allow_b && isfinite(vb);
            sa[j] = aa[j] ? va : -INFINITY;
            sb[j] = ab[j] ? vb : -INFINITY;
        }
        float ta = fmaxf(fmaxf(sa[0], sa[1]), fmaxf(sa[2], sa[3]));
        ta = fmaxf(ta, __shfl_xor_sync(0xFFFFFFFFu, ta, 1));
        ta = fmaxf(ta, __shfl_xor_sync(0xFFFFFFFFu, ta, 2));
        float tb = fmaxf(fmaxf(sb[0], sb[1]), fmaxf(sb[2], sb[3]));
        tb = fmaxf(tb, __shfl_xor_sync(0xFFFFFFFFu, tb, 1));
        tb = fmaxf(tb, __shfl_xor_sync(0xFFFFFFFFu, tb, 2));
        const bool has_a = ta != -INFINITY;
        const bool has_b = tb != -INFINITY;
        const float new_m_a = fmaxf(m_row0, ta);
        const float new_m_b = fmaxf(m_row1, tb);
        float alpha_a = 1.0f;
        float alpha_b = 1.0f;
        if (has_a) {
            alpha_a = (m_row0 == -INFINITY) ? 0.0f : __expf(m_row0 - new_m_a);
        }
        if (has_b) {
            alpha_b = (m_row1 == -INFINITY) ? 0.0f : __expf(m_row1 - new_m_b);
        }
        float wa[4];
        float wb[4];
        float sum_a = 0.0f;
        float sum_b = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wa[j] = (has_a && aa[j]) ? __expf(sa[j] - new_m_a) : 0.0f;
            wb[j] = (has_b && ab[j]) ? __expf(sb[j] - new_m_b) : 0.0f;
            sum_a += wa[j];
            sum_b += wb[j];
        }
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, 1);
        sum_a += __shfl_xor_sync(0xFFFFFFFFu, sum_a, 2);
        sum_b += __shfl_xor_sync(0xFFFFFFFFu, sum_b, 1);
        sum_b += __shfl_xor_sync(0xFFFFFFFFu, sum_b, 2);
        if (has_a) {
            l_row0 = l_row0 * alpha_a + sum_a;
            m_row0 = new_m_a;
        }
        if (has_b) {
            l_row1 = l_row1 * alpha_b + sum_b;
            m_row1 = new_m_b;
        }
        if (alpha_a != 1.0f) {
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                acc[nt][0] *= alpha_a;
                acc[nt][1] *= alpha_a;
            }
        }
        if (alpha_b != 1.0f) {
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                acc[nt][2] *= alpha_b;
                acc[nt][3] *= alpha_b;
            }
        }
        const uint32_t a0 = qsa_pack_pair<T>(wa[0], wa[1]);
        const uint32_t a1 = qsa_pack_pair<T>(wb[0], wb[1]);
        const uint32_t a2 = qsa_pack_pair<T>(wa[2], wa[3]);
        const uint32_t a3 = qsa_pack_pair<T>(wb[2], wb[3]);
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            const uint32_t nt_u = static_cast<uint32_t>(nt);
            const uint32_t dim_out = nt_u * 8u + group;
            const uint32_t vrow = ((2u * nt_u + group) & 7u) + 8u * nt_u;
            const uint16_t* vbase =
                s_v + (static_cast<size_t>(kvh * kHD + vrow) *
                           kQsaMmaVStride +
                       2u * lane_pair);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vbase);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(vbase + 8);
            (void)dim_out;
            qsa_mma_m16n8k16<T>(acc[nt], a0, a1, a2, a3, b0, b1);
        }
        }
        __syncthreads();
    }
    if (s_state[4] != 0u || s_state[5] != 0u) {
        nan_row0 = 1;
        nan_row1 = 1;
    }
    /* Combine NaN flags across the 4 pair lanes sharing a row. */
    nan_row0 |= __shfl_xor_sync(0xFFFFFFFFu, nan_row0, 1);
    nan_row0 |= __shfl_xor_sync(0xFFFFFFFFu, nan_row0, 2);
    nan_row1 |= __shfl_xor_sync(0xFFFFFFFFu, nan_row1, 1);
    nan_row1 |= __shfl_xor_sync(0xFFFFFFFFu, nan_row1, 2);
    const float inv_a = l_row0 > 0.0f ? 1.0f / l_row0 : 0.0f;
    const float inv_b = l_row1 > 0.0f ? 1.0f / l_row1 : 0.0f;
    const uint64_t head_a_off = (tok_a * kNq + head) * kHD;
    const uint64_t head_b_off = (tok_b * kNq + head) * kHD;
#pragma unroll
    for (int nt = 0; nt < 32; ++nt) {
        const uint32_t dim_out =
            static_cast<uint32_t>(nt * 8) + 2u * lane_pair;
        if (tok_a < p.num_tokens && nan_row0 == 0) {
            *reinterpret_cast<uint32_t*>(out_vals + head_a_off + dim_out) =
                qsa_pack_pair<T>(acc[nt][0] * inv_a, acc[nt][1] * inv_a);
        }
        if (tok_b < p.num_tokens && nan_row1 == 0) {
            *reinterpret_cast<uint32_t*>(out_vals + head_b_off + dim_out) =
                qsa_pack_pair<T>(acc[nt][2] * inv_b, acc[nt][3] * inv_b);
        }
    }
    if (lane_pair == 0u) {
        uint32_t bits = 0u;
        if (nan_row0 != 0) {
            bits |= 1u << group;
        }
        if (nan_row1 != 0) {
            bits |= 1u << (group + 8u);
        }
        if (bits != 0u) {
            atomicOr(&s_nan_rows[warp], bits);
        }
    }
    __syncwarp();
    uint32_t nanmask = s_nan_rows[warp];
    /* IEEE special-case / NaN fallback (rare): scalar per-row replay matching
     * the reference online softmax semantics. */
    while (nanmask != 0u) {
        const int r = __ffs(nanmask) - 1;
        nanmask &= nanmask - 1u;
        const bool is_b = r >= 8;
        const int g = r & 7;
        const uint64_t tok = is_b ? tok_b : tok_a;
        if (tok >= p.num_tokens) {
            continue;
        }
        const uint32_t fhead = kvh * 8u + static_cast<uint32_t>(g);
        const uint64_t q_base_off = (tok * kNq + fhead) * kHD;
        const uint64_t dim_lane = static_cast<uint64_t>(lane) * 8u;
        float qf[8];
        load_vec_as_float<T, 8>(q_vals + q_base_off + dim_lane, qf);
        const int32_t* row = p.selected_indices + tok * p.selected_width;
        float facc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            facc[t] = 0.0f;
        }
        float fm = -INFINITY;
        float fl = 0.0f;
        bool seen_nan = false;
        for (uint64_t j = 0; j < p.selected_width; ++j) {
            const int32_t entry = row[j];
            if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                continue;
            }
            const uint64_t base = qsa_mma_pos_base(
                p.block_table, static_cast<uint64_t>(entry), bs, bs_pow2,
                bs_shift, kv_slot_stride) +
                kvh * kHD;
            float kf[8];
            load_vec_as_float<T, 8>(k_vals + base + dim_lane, kf);
            float dot = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                dot = fmaf(qf[t], kf[t], dot);
            }
            const float score = qsa_warp_all_sum(dot) * scale;
            if (isnan(score)) {
                seen_nan = true;
                continue;
            }
            float alpha = 1.0f;
            float beta = 0.0f;
            bool need_v = false;
            if (score == INFINITY) {
                if (fm != INFINITY) {
                    fm = INFINITY;
                    fl = 0.0f;
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        facc[t] = 0.0f;
                    }
                }
                fl += 1.0f;
                alpha = 1.0f;
                beta = 1.0f;
                need_v = true;
            } else if (score == -INFINITY) {
                if (fm == -INFINITY) {
                    fl += 1.0f;
                    alpha = 1.0f;
                    beta = 1.0f;
                    need_v = true;
                }
            } else if (fm == INFINITY) {
                need_v = false;
            } else {
                const float new_m = fmaxf(fm, score);
                alpha = (fm == -INFINITY) ? 0.0f : __expf(fm - new_m);
                beta = __expf(score - new_m);
                fl = fl * alpha + beta;
                fm = new_m;
                need_v = true;
            }
            if (need_v) {
                float vf[8];
                load_vec_as_float<T, 8>(v_vals + base + dim_lane, vf);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    facc[t] = fmaf(beta, vf[t], facc[t] * alpha);
                }
            }
        }
        if (seen_nan) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                facc[t] = 0.0f;
            }
            uint64_t count = 0;
            for (uint64_t j = 0; j < p.selected_width; ++j) {
                const int32_t entry = row[j];
                if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                    continue;
                }
                const uint64_t base = qsa_mma_pos_base(
                    p.block_table, static_cast<uint64_t>(entry), bs, bs_pow2,
                    bs_shift, kv_slot_stride) +
                    kvh * kHD;
                float vf[8];
                load_vec_as_float<T, 8>(v_vals + base + dim_lane, vf);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    facc[t] += vf[t];
                }
                ++count;
            }
            fl = static_cast<float>(count);
        }
        const float inv = fl > 0.0f ? 1.0f / fl : 0.0f;
        const uint64_t out_off = q_base_off + dim_lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<uint32_t*>(out_vals + out_off + 2 * j) =
                qsa_pack_pair<T>(facc[2 * j] * inv, facc[2 * j + 1] * inv);
        }
    }
}

/* Direct-selected per-query tensor-core QSA attention for Qwen4 geometry.
 * One block handles one query token with 8 warps (4 per kv head).  Selected
 * entries are consumed directly in 64-entry tiles without a context bitmap:
 * QK uses a K-major m16n8k16 formulation (16 selected positions x 8 q-heads)
 * and PV a transposed m16n8k16 formulation (16 dims x 8 q-heads) fed by
 * ldmatrix.trans.  K and V rows are gathered from the paged cache via
 * coalesced uint4 loads into a small per-warp shared staging buffer (K and V
 * share it across phases); Q lives in shared.  Shared memory is independent
 * of selected width/context length, all-invalid tiles are skipped, duplicate
 * selected entries are attended in order, and nonfinite scores/outputs fall
 * back to an exact scalar replay of the reference softmax semantics. */
constexpr int kQsaDirectWarps = 8;
constexpr int kQsaDirectTilePos = 64;
constexpr int kQsaDirectVStride = 72;
constexpr int kQsaDirectLogitStride = 68;
constexpr int kQsaDirectWeightStride = 36;
constexpr int kQsaDirectQStride = 264;

struct QsaAttentionDirectParams {
    const void* q;
    const void* k_cache;
    const void* v_cache;
    void* out;
    const int32_t* block_table;
    const uint32_t* seq_lens;
    const int32_t* selected_indices;
    uint64_t num_tokens;
    uint64_t block_size;
    uint64_t selected_width;
    uint64_t int8_scale_bytes;
    uint64_t int8_token_bytes;
    uint64_t int8_groups_per_head;
    float softmax_scale;
};

constexpr size_t qsa_direct_shared_bytes() {
    constexpr size_t logit_bytes =
        static_cast<size_t>(16) * kQsaDirectLogitStride * sizeof(float);
    constexpr size_t weight_bytes =
        static_cast<size_t>(16) * kQsaDirectWeightStride * sizeof(uint32_t);
    constexpr size_t alpha_bytes = 16 * sizeof(float);
    constexpr size_t l_bytes = 16 * sizeof(float);
    constexpr size_t ctrl_bytes = 32;
    constexpr size_t v_bytes = static_cast<size_t>(kQsaDirectWarps) * 16 *
                               kQsaDirectVStride * sizeof(uint16_t);
    constexpr size_t q_bytes =
        static_cast<size_t>(16) * kQsaDirectQStride * sizeof(uint16_t);
    return logit_bytes + weight_bytes + alpha_bytes + l_bytes + ctrl_bytes +
           v_bytes + q_bytes;
}

template <typename T>
__device__ __forceinline__ uint32_t qsa_direct_row_index(
    const int32_t* block_table,
    const int32_t* sel_row,
    uint64_t j,
    uint64_t selected_width,
    uint64_t seq_len,
    uint64_t bs,
    bool bs_pow2,
    unsigned bs_shift) {
    if (j >= selected_width) {
        return 0xFFFFFFFFu;
    }
    const int32_t entry = __ldg(sel_row + j);
    if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
        return 0xFFFFFFFFu;
    }
    const uint64_t pos = static_cast<uint64_t>(entry);
    const uint64_t block_pos = bs_pow2 ? (pos >> bs_shift) : (pos / bs);
    const uint64_t off = bs_pow2 ? (pos & (bs - 1)) : (pos % bs);
    const uint64_t bid = static_cast<uint64_t>(__ldg(block_table + block_pos));
    const uint64_t r = bid * bs + off;
    return r <= 0xFFFFFFFEull ? static_cast<uint32_t>(r) : 0xFFFFFFFFu;
}

template <typename T>
__device__ __forceinline__ uint4 qsa_direct_i8_u4_unscaled(const uint8_t* ptr) {
    const uint2 w = *reinterpret_cast<const uint2*>(ptr);
    uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
    asm("prmt.b32 %0, %4, 0, 0x8880;\n\t"
        "prmt.b32 %1, %4, 0, 0x9991;\n\t"
        "prmt.b32 %2, %4, 0, 0xaaa2;\n\t"
        "prmt.b32 %3, %4, 0, 0xbbb3;"
        : "=r"(lo0), "=r"(lo1), "=r"(lo2), "=r"(lo3)
        : "r"(w.x));
    asm("prmt.b32 %0, %4, 0, 0x8880;\n\t"
        "prmt.b32 %1, %4, 0, 0x9991;\n\t"
        "prmt.b32 %2, %4, 0, 0xaaa2;\n\t"
        "prmt.b32 %3, %4, 0, 0xbbb3;"
        : "=r"(hi0), "=r"(hi1), "=r"(hi2), "=r"(hi3)
        : "r"(w.y));
    return make_uint4(
        qsa_pack_pair<T>(static_cast<float>(static_cast<int32_t>(lo0)),
                         static_cast<float>(static_cast<int32_t>(lo1))),
        qsa_pack_pair<T>(static_cast<float>(static_cast<int32_t>(lo2)),
                         static_cast<float>(static_cast<int32_t>(lo3))),
        qsa_pack_pair<T>(static_cast<float>(static_cast<int32_t>(hi0)),
                         static_cast<float>(static_cast<int32_t>(hi1))),
        qsa_pack_pair<T>(static_cast<float>(static_cast<int32_t>(hi2)),
                         static_cast<float>(static_cast<int32_t>(hi3))));
}

template <typename T>
__device__ __forceinline__ void qsa_direct_unpack_pair(uint32_t word,
                                                       float& a, float& b) {
    union {
        T t[2];
        uint32_t u;
    } cv;
    cv.u = word;
    a = to_float(cv.t[0]);
    b = to_float(cv.t[1]);
}

__device__ __forceinline__ void qsa_direct_int8_load8(
    const uint8_t* cache,
    uint64_t row,
    uint64_t kvh,
    uint64_t dim_lane,
    uint64_t scale_bytes,
    uint64_t groups_per_head,
    uint64_t token_bytes,
    float out[8]) {
    const uint8_t* rowp = cache + row * token_bytes;
    const uint64_t group = dim_lane >> 6;
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(
        rowp + (kvh * groups_per_head + group) * 2u);
    const float sc = f16_bits_to_f32(bits);
    const uint8_t* cp = rowp + scale_bytes + kvh * 256u + dim_lane;
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(cp));
    out[0] = static_cast<float>(static_cast<int8_t>(w.x & 0xFFu)) * sc;
    out[1] = static_cast<float>(static_cast<int8_t>((w.x >> 8) & 0xFFu)) * sc;
    out[2] = static_cast<float>(static_cast<int8_t>((w.x >> 16) & 0xFFu)) * sc;
    out[3] = static_cast<float>(static_cast<int8_t>((w.x >> 24) & 0xFFu)) * sc;
    out[4] = static_cast<float>(static_cast<int8_t>(w.y & 0xFFu)) * sc;
    out[5] = static_cast<float>(static_cast<int8_t>((w.y >> 8) & 0xFFu)) * sc;
    out[6] = static_cast<float>(static_cast<int8_t>((w.y >> 16) & 0xFFu)) * sc;
    out[7] = static_cast<float>(static_cast<int8_t>((w.y >> 24) & 0xFFu)) * sc;
}

template <typename T, bool kInt8 = false, bool kSingleKvh = false>
__global__ __launch_bounds__(256, 1) void qsa_attention_direct_kernel(
    QsaAttentionDirectParams p) {
    constexpr int kHD = 256;
    constexpr int kNq = 16;
    constexpr int kNkv = 2;
    constexpr uint32_t kInvalidRow = 0xFFFFFFFFu;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned group = lane >> 2;
    const unsigned lane_pair = lane & 3u;
    /* kSingleKvh launches one 4-warp (128-thread) block per (token, kv head)
     * so the 8-token decode verify round occupies twice as many SMs with the
     * same per-head arithmetic and accumulation order. */
    const uint64_t token = kSingleKvh ? (blockIdx.x >> 1) : blockIdx.x;
    const unsigned kvh_single = kSingleKvh ? (blockIdx.x & 1u) : 0u;
    if (token >= p.num_tokens) {
        return;
    }
    if constexpr (kSingleKvh) {
        if (blockDim.x != 128u) return;
    }
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_logits = reinterpret_cast<float*>(smem_raw);
    uint32_t* s_weights = reinterpret_cast<uint32_t*>(smem_raw + 4352);
    float* s_alpha = reinterpret_cast<float*>(smem_raw + 6656);
    float* s_l = reinterpret_cast<float*>(smem_raw + 6720);
    uint32_t* s_ctrl = reinterpret_cast<uint32_t*>(smem_raw + 6784);
    uint16_t* s_vbuf = reinterpret_cast<uint16_t*>(smem_raw + 6816);
    uint16_t* s_q = reinterpret_cast<uint16_t*>(smem_raw + 25248);
    const unsigned kvh = kSingleKvh ? kvh_single : (warp >> 2);
    const unsigned wsub = kSingleKvh ? warp : (warp & 3u);
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[0]);
    const T* __restrict__ q_vals = static_cast<const T*>(p.q);
    const T* __restrict__ k_vals = static_cast<const T*>(p.k_cache);
    const T* __restrict__ v_vals = static_cast<const T*>(p.v_cache);
    T* __restrict__ out_vals = static_cast<T*>(p.out);
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift = bs_pow2
        ? static_cast<unsigned>(__ffsll(static_cast<long long>(bs)) - 1)
        : 0u;
    const float scale = p.softmax_scale;
    if (tid == 0) {
        s_ctrl[0] = 0u;
    }
    /* Stage Q [16 heads, 256 dims] into shared (coalesced, padded). */
    {
        const uint4* q_src = reinterpret_cast<const uint4*>(
            q_vals + token * kNq * kHD);
        constexpr uint32_t kChunks = 512u;
        const uint32_t per_thread = kChunks / blockDim.x;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            if (j >= per_thread) break;
            const uint32_t chunk = tid * per_thread + j;
            const uint32_t head = chunk >> 5;
            const uint32_t dim = (chunk & 31u) * 8u;
            const uint4 v = __ldg(q_src + chunk);
            *reinterpret_cast<uint4*>(
                s_q + head * kQsaDirectQStride + dim) = v;
        }
    }
    __syncthreads();
    float acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[m][j] = 0.0f;
        }
    }
    bool bad = false;
    float rm0 = -INFINITY;
    float rl0 = 0.0f;
    float rm1 = -INFINITY;
    float rl1 = 0.0f;
    const uint32_t dim_base = wsub * 64u;
    const uint32_t pos_row_l = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_dim_off = ((lane >> 4) & 1u) * 8u;
    const uint32_t qk_dim_base = kvh * kHD;
    const uint32_t v_dim_base = kvh * kHD + dim_base;
    uint16_t* vb = s_vbuf + warp * (16 * kQsaDirectVStride);
    const int32_t* sel_row =
        p.selected_indices + token * p.selected_width;
    for (uint64_t tile_base = 0; tile_base < p.selected_width;
         tile_base += kQsaDirectTilePos) {
        /* Resolve all 64 selected row indices for this tile once per warp
         * (two per lane); QK and PV stages fetch rows via warp shuffles. */
        const uint32_t row_l = qsa_direct_row_index<T>(
            p.block_table, sel_row, tile_base + lane, p.selected_width,
            seq_len, bs, bs_pow2, bs_shift);
        const uint32_t row_h = qsa_direct_row_index<T>(
            p.block_table, sel_row, tile_base + lane + 32u, p.selected_width,
            seq_len, bs, bs_pow2, bs_shift);
        if (!__any_sync(0xFFFFFFFFu, row_l != kInvalidRow ||
                                           row_h != kInvalidRow)) {
            continue;
        }
        uint32_t chunk_bits = 0xFu;
        if constexpr (kInt8) {
            const uint32_t valid_lo =
                __ballot_sync(0xFFFFFFFFu, row_l != kInvalidRow);
            const uint32_t valid_hi =
                __ballot_sync(0xFFFFFFFFu, row_h != kInvalidRow);
            chunk_bits = (((valid_lo & 0xFFFFu) != 0u) ? 1u : 0u) |
                         (((valid_lo >> 16) != 0u) ? 2u : 0u) |
                         (((valid_hi & 0xFFFFu) != 0u) ? 4u : 0u) |
                         (((valid_hi >> 16) != 0u) ? 8u : 0u);
        }
        /* QK^T: 16 selected positions x 8 q-heads for this warp. */
        bool run_qk = true;
        if constexpr (kInt8) {
            run_qk = (chunk_bits & (1u << wsub)) != 0u;
        }
        if (run_qk) {
            const uint32_t my_row = (wsub < 2u) ? row_l : row_h;
            const uint32_t qk_src_base = (wsub & 1u) * 16u;
            const uint32_t row_g = __shfl_sync(
                0xFFFFFFFFu, my_row, qk_src_base + group);
            const uint32_t row_g8 = __shfl_sync(
                0xFFFFFFFFu, my_row, qk_src_base + group + 8u);
            const bool ok_g = row_g != kInvalidRow;
            const bool ok_g8 = row_g8 != kInvalidRow;
            const uint32_t vchunk_q = lane & 7u;
            const uint32_t vrow0_q = lane >> 3;
            [[maybe_unused]] const T* k_slice =
                k_vals + qk_dim_base + vchunk_q * 8u;
            auto load_k_slice = [&](int slice, uint4 out[4]) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0_q;
                    const uint32_t row = __shfl_sync(
                        0xFFFFFFFFu, my_row, qk_src_base + p_local);
                    const uint64_t r =
                        (row != kInvalidRow) ? row : 0ull;
                    if constexpr (kInt8) {
                        const uint8_t* base =
                            static_cast<const uint8_t*>(p.k_cache) +
                            r * p.int8_token_bytes;
                        const uint8_t* codes =
                            base + p.int8_scale_bytes + kvh * kHD +
                            static_cast<uint32_t>(slice * 64) +
                            vchunk_q * 8u;
                        out[it] = qsa_direct_i8_u4_unscaled<T>(codes);
                    } else {
                        const T* src = k_slice +
                            r * (kNkv * kHD) +
                            static_cast<uint32_t>(slice * 64);
                        out[it] =
                            __ldg(reinterpret_cast<const uint4*>(src));
                    }
                }
            };
            auto store_k_slice = [&](const uint4 in[4]) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0_q;
                    *reinterpret_cast<uint4*>(
                        vb + p_local * kQsaDirectVStride +
                        vchunk_q * 8u) = in[it];
                }
            };
            float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t* k_int8_cache =
                static_cast<const uint8_t*>(p.k_cache);
            /* Issue all four K slices before consuming any of them so the
             * warp has 8 KiB of loads in flight instead of one slice. */
            uint4 kbuf[4][4];
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                load_k_slice(slice, kbuf[slice]);
            }
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                if (slice > 0) {
                    __syncwarp();
                }
                store_k_slice(kbuf[slice]);
                __syncwarp();
                float slice_logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint32_t ks = static_cast<uint32_t>(slice * 4 + kk);
                    const uint16_t* src =
                        vb + pos_row_l * kQsaDirectVStride +
                        static_cast<uint32_t>(kk * 16) + ldm_dim_off;
                    const uint32_t addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(src));
                    uint32_t r0, r1, r2, r3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                        "{%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(addr));
                    const uint32_t qoff =
                        (kvh * 8u + group) * kQsaDirectQStride +
                        ks * 16u + 2u * lane_pair;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                        s_q + qoff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                        s_q + qoff + 8u);
                    if constexpr (kInt8) {
                        qsa_mma_m16n8k16<T>(slice_logit, r0, r1, r2, r3, b0,
                                            b1);
                    } else {
                        qsa_mma_m16n8k16<T>(logit, r0, r1, r2, r3, b0, b1);
                    }
                }
                if constexpr (kInt8) {
                    const uint64_t r_g = ok_g ? row_g : 0ull;
                    const uint64_t r_g8 = ok_g8 ? row_g8 : 0ull;
                    const uint64_t scale_idx =
                        kvh * p.int8_groups_per_head +
                        static_cast<uint64_t>(slice);
                    const uint16_t bits_g =
                        *reinterpret_cast<const uint16_t*>(
                            k_int8_cache + r_g * p.int8_token_bytes +
                            scale_idx * 2u);
                    const uint16_t bits_g8 =
                        *reinterpret_cast<const uint16_t*>(
                            k_int8_cache + r_g8 * p.int8_token_bytes +
                            scale_idx * 2u);
                    const float sg = f16_bits_to_f32(bits_g);
                    const float sg8 = f16_bits_to_f32(bits_g8);
                    logit[0] += slice_logit[0] * sg;
                    logit[1] += slice_logit[1] * sg;
                    logit[2] += slice_logit[2] * sg8;
                    logit[3] += slice_logit[3] * sg8;
                }
            }
            __syncwarp();
            const float v0 = logit[0] * scale;
            const float v1 = logit[1] * scale;
            const float v2 = logit[2] * scale;
            const float v3 = logit[3] * scale;
            if (ok_g && (!isfinite(v0) || !isfinite(v1))) {
                bad = true;
            }
            if (ok_g8 && (!isfinite(v2) || !isfinite(v3))) {
                bad = true;
            }
            const uint32_t head0 = kvh * 8u + 2u * lane_pair;
            const uint32_t p0 = wsub * 16u + group;
            s_logits[head0 * kQsaDirectLogitStride + p0] = v0;
            s_logits[(head0 + 1u) * kQsaDirectLogitStride + p0] = v1;
            s_logits[head0 * kQsaDirectLogitStride + p0 + 8u] = v2;
            s_logits[(head0 + 1u) * kQsaDirectLogitStride + p0 + 8u] = v3;
        }
        __syncthreads();
        /* Online softmax update: 2 heads per warp, running state in regs. */
        {
            const uint32_t pidx0 = 2u * lane;
            const uint32_t pidx1 = pidx0 + 1u;
            const uint64_t j0 = tile_base + pidx0;
            const uint64_t j1 = tile_base + pidx1;
            int32_t e0 = -1;
            int32_t e1 = -1;
            if (j0 < p.selected_width) e0 = __ldg(sel_row + j0);
            if (j1 < p.selected_width) e1 = __ldg(sel_row + j1);
            const bool ok0 = e0 >= 0 && static_cast<uint64_t>(e0) < seq_len;
            const bool ok1 = e1 >= 0 && static_cast<uint64_t>(e1) < seq_len;
            const uint32_t head_a = kSingleKvh ? (kvh * 8u + warp * 2u)
                                                : (warp * 2u);
            const uint32_t head_b = head_a + 1u;
            const float sa0 = s_logits[head_a * kQsaDirectLogitStride + pidx0];
            const float sa1 = s_logits[head_a * kQsaDirectLogitStride + pidx1];
            const float sb0 = s_logits[head_b * kQsaDirectLogitStride + pidx0];
            const float sb1 = s_logits[head_b * kQsaDirectLogitStride + pidx1];
            float tmaxa = fmaxf(ok0 ? sa0 : -INFINITY,
                                ok1 ? sa1 : -INFINITY);
            float tmaxb = fmaxf(ok0 ? sb0 : -INFINITY,
                                ok1 ? sb1 : -INFINITY);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tmaxa = fmaxf(tmaxa,
                              __shfl_xor_sync(0xFFFFFFFFu, tmaxa, off));
                tmaxb = fmaxf(tmaxb,
                              __shfl_xor_sync(0xFFFFFFFFu, tmaxb, off));
            }
            const float new_ma = fmaxf(rm0, tmaxa);
            const float new_mb = fmaxf(rm1, tmaxb);
            const float alpha_a =
                (rm0 == -INFINITY) ? 0.0f : __expf(rm0 - new_ma);
            const float alpha_b =
                (rm1 == -INFINITY) ? 0.0f : __expf(rm1 - new_mb);
            const float wa0 = ok0 ? __expf(sa0 - new_ma) : 0.0f;
            const float wa1 = ok1 ? __expf(sa1 - new_ma) : 0.0f;
            const float wb0 = ok0 ? __expf(sb0 - new_mb) : 0.0f;
            const float wb1 = ok1 ? __expf(sb1 - new_mb) : 0.0f;
            float suma = wa0 + wa1;
            float sumb = wb0 + wb1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                suma += __shfl_xor_sync(0xFFFFFFFFu, suma, off);
                sumb += __shfl_xor_sync(0xFFFFFFFFu, sumb, off);
            }
            rl0 = rl0 * alpha_a + suma;
            rm0 = new_ma;
            rl1 = rl1 * alpha_b + sumb;
            rm1 = new_mb;
            if (lane == 0) {
                s_alpha[head_a] = alpha_a;
                s_alpha[head_b] = alpha_b;
                s_l[head_a] = rl0;
                s_l[head_b] = rl1;
            }
            s_weights[head_a * kQsaDirectWeightStride + lane] =
                qsa_pack_pair<T>(wa0, wa1);
            s_weights[head_b * kQsaDirectWeightStride + lane] =
                qsa_pack_pair<T>(wb0, wb1);
        }
        __syncthreads();
        /* PV: 64 output dims x 8 heads for this warp. */
        {
            const float alpha0 = s_alpha[kvh * 8u + 2u * lane_pair];
            const float alpha1 = s_alpha[kvh * 8u + 2u * lane_pair + 1u];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m][0] *= alpha0;
                acc[m][1] *= alpha1;
                acc[m][2] *= alpha0;
                acc[m][3] *= alpha1;
            }
            const uint32_t vchunk = lane & 7u;
            const uint32_t vrow0 = lane >> 3;
            [[maybe_unused]] const T* v_slice =
                v_vals + v_dim_base + vchunk * 8u;
            auto load_v_chunk = [&](int ck, uint4 out[4]) {
                const uint32_t pv_row = (ck < 2) ? row_l : row_h;
                const uint32_t pv_src_base =
                    static_cast<uint32_t>((ck & 1) * 16);
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0;
                    uint32_t row = __shfl_sync(
                        0xFFFFFFFFu, pv_row, pv_src_base + p_local);
                    if (row == kInvalidRow) row = 0u;
                    if constexpr (kInt8) {
                        const uint8_t* base =
                            static_cast<const uint8_t*>(p.v_cache) +
                            static_cast<uint64_t>(row) * p.int8_token_bytes;
                        const uint8_t* codes =
                            base + p.int8_scale_bytes + kvh * kHD + dim_base +
                            vchunk * 8u;
                        out[it] = qsa_direct_i8_u4_unscaled<T>(codes);
                    } else {
                        const T* vp =
                            v_slice +
                            static_cast<uint64_t>(row) * (kNkv * kHD);
                        out[it] =
                            __ldg(reinterpret_cast<const uint4*>(vp));
                    }
                }
            };
            auto store_v_chunk = [&](const uint4 in[4]) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0;
                    *reinterpret_cast<uint4*>(
                        vb + p_local * kQsaDirectVStride + vchunk * 8u) =
                        in[it];
                }
            };
            auto compute_v_chunk = [&](int ck) {
                uint32_t b0, b1;
                if constexpr (kInt8) {
                    const uint32_t wbase =
                        (kvh * 8u + group) * kQsaDirectWeightStride +
                        static_cast<uint32_t>(ck * 8) + lane_pair;
                    const uint32_t raw0 = s_weights[wbase];
                    const uint32_t raw1 = s_weights[wbase + 4u];
                    float w00, w01, w10, w11;
                    qsa_direct_unpack_pair<T>(raw0, w00, w01);
                    qsa_direct_unpack_pair<T>(raw1, w10, w11);
                    const uint32_t pv_row = (ck < 2) ? row_l : row_h;
                    const uint32_t pv_src_base =
                        static_cast<uint32_t>((ck & 1) * 16);
                    const uint32_t row = __shfl_sync(
                        0xFFFFFFFFu, pv_row,
                        pv_src_base + (lane & 15u));
                    float sc_lane = 1.0f;
                    if (lane < 16u) {
                        const uint64_t r_ok = (row != kInvalidRow) ? row : 0ull;
                        const uint64_t scale_idx =
                            kvh * p.int8_groups_per_head +
                            static_cast<uint64_t>(wsub);
                        const uint16_t bits =
                            *reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(p.v_cache) +
                                r_ok * p.int8_token_bytes +
                                scale_idx * 2u);
                        sc_lane = f16_bits_to_f32(bits);
                    }
                    const uint32_t t2 = 2u * lane_pair;
                    const float s0v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2);
                    const float s1v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2 + 1u);
                    const float s2v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2 + 8u);
                    const float s3v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2 + 9u);
                    b0 = qsa_pack_pair<T>(w00 * s0v, w01 * s1v);
                    b1 = qsa_pack_pair<T>(w10 * s2v, w11 * s3v);
                } else {
                    const uint32_t wbase =
                        (kvh * 8u + group) * kQsaDirectWeightStride +
                        static_cast<uint32_t>(ck * 8) + lane_pair;
                    b0 = s_weights[wbase];
                    b1 = s_weights[wbase + 4u];
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint16_t* src =
                        vb + pos_row_l * kQsaDirectVStride +
                        static_cast<uint32_t>(m) * 16u + ldm_dim_off;
                    const uint32_t addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(src));
                    uint32_t r0, r1, r2, r3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                        "{%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(addr));
                    qsa_mma_m16n8k16<T>(acc[m], r0, r2, r1, r3, b0, b1);
                }
            };
            if (kInt8 && chunk_bits != 0xFu) {
#pragma unroll
                for (int ck = 0; ck < 4; ++ck) {
                    if ((chunk_bits & (1u << ck)) == 0u) {
                        continue;
                    }
                    uint4 tmp[4];
                    load_v_chunk(ck, tmp);
                    store_v_chunk(tmp);
                    __syncwarp();
                    compute_v_chunk(ck);
                    __syncwarp();
                }
            } else {
                uint4 vbuf[4][4];
#pragma unroll
                for (int ck = 0; ck < 4; ++ck) {
                    load_v_chunk(ck, vbuf[ck]);
                }
#pragma unroll
                for (int ck = 0; ck < 4; ++ck) {
                    if (ck > 0) {
                        __syncwarp();
                    }
                    store_v_chunk(vbuf[ck]);
                    __syncwarp();
                    compute_v_chunk(ck);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
    /* Final normalization + nonfinite output guard.  Any nonfinite score or
     * output falls back to an exact scalar replay of the reference softmax. */
    float out_vals_reg[4][4];
    const uint32_t head0 = kvh * 8u + 2u * lane_pair;
    const float l0 = s_l[head0];
    const float l1 = s_l[head0 + 1u];
    const float il0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float il1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    bool bad_out = bad;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        out_vals_reg[m][0] = acc[m][0] * il0;
        out_vals_reg[m][1] = acc[m][1] * il1;
        out_vals_reg[m][2] = acc[m][2] * il0;
        out_vals_reg[m][3] = acc[m][3] * il1;
        if (!isfinite(out_vals_reg[m][0]) || !isfinite(out_vals_reg[m][1]) ||
            !isfinite(out_vals_reg[m][2]) || !isfinite(out_vals_reg[m][3])) {
            bad_out = true;
        }
    }
    if (bad_out) {
        atomicOr(&s_ctrl[0], 1u);
    }
    __syncthreads();
    if (s_ctrl[0] != 0u) {
        /* Rare IEEE special-case / nonfinite replay matching the scalar
         * reference online-softmax semantics (same as union MMA fallback). */
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t head =
                (kSingleKvh ? (kvh * 8u + warp * 2u) : (warp * 2u)) +
                static_cast<uint32_t>(hh);
            const uint32_t kvh_f = kSingleKvh ? kvh : (head >> 3);
            const uint64_t q_base_off = (token * kNq + head) * kHD;
            const uint64_t dim_lane = static_cast<uint64_t>(lane) * 8u;
            float qf[8];
            load_vec_as_float<T, 8>(q_vals + q_base_off + dim_lane, qf);
            float facc[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                facc[t] = 0.0f;
            }
            float fm = -INFINITY;
            float fl = 0.0f;
            bool seen_nan = false;
            for (uint64_t j = 0; j < p.selected_width; ++j) {
                const int32_t entry = sel_row[j];
                if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                    continue;
                }
                const uint64_t base = qsa_mma_pos_base(
                    p.block_table, static_cast<uint64_t>(entry), bs, bs_pow2,
                    bs_shift, kNkv * kHD) + kvh_f * kHD;
                float kf[8];
                if constexpr (kInt8) {
                    const uint64_t row_fb = base / (kNkv * kHD);
                    qsa_direct_int8_load8(
                        static_cast<const uint8_t*>(p.k_cache), row_fb,
                        kvh_f, dim_lane, p.int8_scale_bytes,
                        p.int8_groups_per_head, p.int8_token_bytes, kf);
                } else {
                    load_vec_as_float<T, 8>(k_vals + base + dim_lane, kf);
                }
                float dot = 0.0f;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    dot = fmaf(qf[t], kf[t], dot);
                }
                const float score = qsa_warp_all_sum(dot) * scale;
                if (isnan(score)) {
                    seen_nan = true;
                    continue;
                }
                float alpha = 1.0f;
                float beta = 0.0f;
                bool need_v = false;
                if (score == INFINITY) {
                    if (fm != INFINITY) {
                        fm = INFINITY;
                        fl = 0.0f;
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            facc[t] = 0.0f;
                        }
                    }
                    fl += 1.0f;
                    alpha = 1.0f;
                    beta = 1.0f;
                    need_v = true;
                } else if (score == -INFINITY) {
                    if (fm == -INFINITY) {
                        fl += 1.0f;
                        alpha = 1.0f;
                        beta = 1.0f;
                        need_v = true;
                    }
                } else if (fm == INFINITY) {
                    need_v = false;
                } else {
                    const float new_m = fmaxf(fm, score);
                    alpha = (fm == -INFINITY) ? 0.0f : __expf(fm - new_m);
                    beta = __expf(score - new_m);
                    fl = fl * alpha + beta;
                    fm = new_m;
                    need_v = true;
                }
                if (need_v) {
                    float vf[8];
                    if constexpr (kInt8) {
                        const uint64_t row_fb = base / (kNkv * kHD);
                        qsa_direct_int8_load8(
                            static_cast<const uint8_t*>(p.v_cache), row_fb,
                            kvh_f, dim_lane, p.int8_scale_bytes,
                            p.int8_groups_per_head, p.int8_token_bytes, vf);
                    } else {
                        load_vec_as_float<T, 8>(v_vals + base + dim_lane, vf);
                    }
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        facc[t] = fmaf(beta, vf[t], facc[t] * alpha);
                    }
                }
            }
            if (seen_nan) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    facc[t] = 0.0f;
                }
                uint64_t count = 0;
                for (uint64_t j = 0; j < p.selected_width; ++j) {
                    const int32_t entry = sel_row[j];
                    if (entry < 0 ||
                        static_cast<uint64_t>(entry) >= seq_len) {
                        continue;
                    }
                    const uint64_t base = qsa_mma_pos_base(
                        p.block_table, static_cast<uint64_t>(entry), bs,
                        bs_pow2, bs_shift, kNkv * kHD) + kvh_f * kHD;
                    float vf[8];
                    if constexpr (kInt8) {
                        const uint64_t row_fb = base / (kNkv * kHD);
                        qsa_direct_int8_load8(
                            static_cast<const uint8_t*>(p.v_cache), row_fb,
                            kvh_f, dim_lane, p.int8_scale_bytes,
                            p.int8_groups_per_head, p.int8_token_bytes, vf);
                    } else {
                        load_vec_as_float<T, 8>(v_vals + base + dim_lane, vf);
                    }
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        facc[t] += vf[t];
                    }
                    ++count;
                }
                fl = static_cast<float>(count);
            }
            const float inv = fl > 0.0f ? 1.0f / fl : 0.0f;
            const uint64_t out_off = q_base_off + dim_lane;
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                *reinterpret_cast<uint32_t*>(out_vals + out_off + 2 * jj) =
                    qsa_pack_pair<T>(facc[2 * jj] * inv,
                                     facc[2 * jj + 1] * inv);
            }
        }
        return;
    }
    {
        const uint64_t off0 = (token * kNq + head0) * kHD;
        const uint64_t off1 = (token * kNq + head0 + 1u) * kHD;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t dim_lo =
                dim_base + static_cast<uint32_t>(m) * 16u + group;
            const uint32_t dim_hi = dim_lo + 8u;
            store_float(out_vals + off0 + dim_lo, out_vals_reg[m][0]);
            store_float(out_vals + off1 + dim_lo, out_vals_reg[m][1]);
            store_float(out_vals + off0 + dim_hi, out_vals_reg[m][2]);
            store_float(out_vals + off1 + dim_hi, out_vals_reg[m][3]);
        }
    }
}

/* Prefill direct-selected tensor-core kernel: 256 threads (8 warps, two kv
 * heads per block), launch_bounds(256, 3), sequential double-buffered slice
 * loading.  Keeps the high-occupancy prefill path for large token counts
 * (e.g. 64K context) while decode verify batches <= 16 use the single-kvh
 * register-preload kernel above. */
template <typename T, bool kInt8 = false>
__global__ __launch_bounds__(256, 3) void qsa_attention_direct_prefill_kernel(
    QsaAttentionDirectParams p) {
    constexpr int kHD = 256;
    constexpr int kNq = 16;
    constexpr int kNkv = 2;
    constexpr uint32_t kInvalidRow = 0xFFFFFFFFu;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned group = lane >> 2;
    const unsigned lane_pair = lane & 3u;
    const uint64_t token = blockIdx.x;
    if (token >= p.num_tokens) {
        return;
    }
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_logits = reinterpret_cast<float*>(smem_raw);
    uint32_t* s_weights = reinterpret_cast<uint32_t*>(smem_raw + 4352);
    float* s_alpha = reinterpret_cast<float*>(smem_raw + 6656);
    float* s_l = reinterpret_cast<float*>(smem_raw + 6720);
    uint32_t* s_ctrl = reinterpret_cast<uint32_t*>(smem_raw + 6784);
    uint16_t* s_vbuf = reinterpret_cast<uint16_t*>(smem_raw + 6816);
    uint16_t* s_q = reinterpret_cast<uint16_t*>(smem_raw + 25248);
    const unsigned kvh = warp >> 2;
    const unsigned wsub = warp & 3u;
    const uint64_t seq_len = static_cast<uint64_t>(p.seq_lens[0]);
    const T* __restrict__ q_vals = static_cast<const T*>(p.q);
    const T* __restrict__ k_vals = static_cast<const T*>(p.k_cache);
    const T* __restrict__ v_vals = static_cast<const T*>(p.v_cache);
    T* __restrict__ out_vals = static_cast<T*>(p.out);
    const uint64_t bs = p.block_size;
    const bool bs_pow2 = (bs & (bs - 1)) == 0;
    const unsigned bs_shift = bs_pow2
        ? static_cast<unsigned>(__ffsll(static_cast<long long>(bs)) - 1)
        : 0u;
    const float scale = p.softmax_scale;
    if (tid == 0) {
        s_ctrl[0] = 0u;
    }
    /* Stage Q [16 heads, 256 dims] into shared (coalesced, padded). */
    {
        const uint4* q_src = reinterpret_cast<const uint4*>(
            q_vals + token * kNq * kHD);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t chunk = tid * 2u + static_cast<uint32_t>(j);
            const uint32_t head = chunk >> 5;
            const uint32_t dim = (chunk & 31u) * 8u;
            const uint4 v = __ldg(q_src + chunk);
            *reinterpret_cast<uint4*>(
                s_q + head * kQsaDirectQStride + dim) = v;
        }
    }
    __syncthreads();
    float acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[m][j] = 0.0f;
        }
    }
    bool bad = false;
    float rm0 = -INFINITY;
    float rl0 = 0.0f;
    float rm1 = -INFINITY;
    float rl1 = 0.0f;
    const uint32_t dim_base = wsub * 64u;
    const uint32_t pos_row_l = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_dim_off = ((lane >> 4) & 1u) * 8u;
    const uint32_t qk_dim_base = kvh * kHD;
    const uint32_t v_dim_base = kvh * kHD + dim_base;
    uint16_t* vb = s_vbuf + warp * (16 * kQsaDirectVStride);
    const int32_t* sel_row =
        p.selected_indices + token * p.selected_width;
    for (uint64_t tile_base = 0; tile_base < p.selected_width;
         tile_base += kQsaDirectTilePos) {
        /* Resolve all 64 selected row indices for this tile once per warp
         * (two per lane); QK and PV stages fetch rows via warp shuffles. */
        const uint32_t row_l = qsa_direct_row_index<T>(
            p.block_table, sel_row, tile_base + lane, p.selected_width,
            seq_len, bs, bs_pow2, bs_shift);
        const uint32_t row_h = qsa_direct_row_index<T>(
            p.block_table, sel_row, tile_base + lane + 32u, p.selected_width,
            seq_len, bs, bs_pow2, bs_shift);
        if (!__any_sync(0xFFFFFFFFu, row_l != kInvalidRow ||
                                           row_h != kInvalidRow)) {
            continue;
        }
        uint32_t chunk_bits = 0xFu;
        if constexpr (kInt8) {
            const uint32_t valid_lo =
                __ballot_sync(0xFFFFFFFFu, row_l != kInvalidRow);
            const uint32_t valid_hi =
                __ballot_sync(0xFFFFFFFFu, row_h != kInvalidRow);
            chunk_bits = (((valid_lo & 0xFFFFu) != 0u) ? 1u : 0u) |
                         (((valid_lo >> 16) != 0u) ? 2u : 0u) |
                         (((valid_hi & 0xFFFFu) != 0u) ? 4u : 0u) |
                         (((valid_hi >> 16) != 0u) ? 8u : 0u);
        }
        /* QK^T: 16 selected positions x 8 q-heads for this warp. */
        bool run_qk = true;
        if constexpr (kInt8) {
            run_qk = (chunk_bits & (1u << wsub)) != 0u;
        }
        if (run_qk) {
            const uint32_t my_row = (wsub < 2u) ? row_l : row_h;
            const uint32_t qk_src_base = (wsub & 1u) * 16u;
            const uint32_t row_g = __shfl_sync(
                0xFFFFFFFFu, my_row, qk_src_base + group);
            const uint32_t row_g8 = __shfl_sync(
                0xFFFFFFFFu, my_row, qk_src_base + group + 8u);
            const bool ok_g = row_g != kInvalidRow;
            const bool ok_g8 = row_g8 != kInvalidRow;
            const uint32_t vchunk_q = lane & 7u;
            const uint32_t vrow0_q = lane >> 3;
            [[maybe_unused]] const T* k_slice =
                k_vals + qk_dim_base + vchunk_q * 8u;
            auto load_k_slice = [&](int slice, uint4 out[4]) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0_q;
                    const uint32_t row = __shfl_sync(
                        0xFFFFFFFFu, my_row, qk_src_base + p_local);
                    const uint64_t r =
                        (row != kInvalidRow) ? row : 0ull;
                    if constexpr (kInt8) {
                        const uint8_t* base =
                            static_cast<const uint8_t*>(p.k_cache) +
                            r * p.int8_token_bytes;
                        const uint8_t* codes =
                            base + p.int8_scale_bytes + kvh * kHD +
                            static_cast<uint32_t>(slice * 64) +
                            vchunk_q * 8u;
                        out[it] = qsa_direct_i8_u4_unscaled<T>(codes);
                    } else {
                        const T* src = k_slice +
                            r * (kNkv * kHD) +
                            static_cast<uint32_t>(slice * 64);
                        out[it] =
                            __ldg(reinterpret_cast<const uint4*>(src));
                    }
                }
            };
            auto store_k_slice = [&](const uint4 in[4]) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0_q;
                    *reinterpret_cast<uint4*>(
                        vb + p_local * kQsaDirectVStride +
                        vchunk_q * 8u) = in[it];
                }
            };
            float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t* k_int8_cache =
                static_cast<const uint8_t*>(p.k_cache);
            {
                uint4 tmp[4];
                load_k_slice(0, tmp);
                store_k_slice(tmp);
                __syncwarp();
            }
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                uint4 nxt[4];
                const bool has_next = slice + 1 < 4;
                if (has_next) {
                    load_k_slice(slice + 1, nxt);
                }
                float slice_logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint32_t ks = static_cast<uint32_t>(slice * 4 + kk);
                    const uint16_t* src =
                        vb + pos_row_l * kQsaDirectVStride +
                        static_cast<uint32_t>(kk * 16) + ldm_dim_off;
                    const uint32_t addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(src));
                    uint32_t r0, r1, r2, r3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                        "{%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(addr));
                    const uint32_t qoff =
                        (kvh * 8u + group) * kQsaDirectQStride +
                        ks * 16u + 2u * lane_pair;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                        s_q + qoff);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
                        s_q + qoff + 8u);
                    if constexpr (kInt8) {
                        qsa_mma_m16n8k16<T>(slice_logit, r0, r1, r2, r3, b0,
                                            b1);
                    } else {
                        qsa_mma_m16n8k16<T>(logit, r0, r1, r2, r3, b0, b1);
                    }
                }
                if constexpr (kInt8) {
                    const uint64_t r_g = ok_g ? row_g : 0ull;
                    const uint64_t r_g8 = ok_g8 ? row_g8 : 0ull;
                    const uint64_t scale_idx =
                        kvh * p.int8_groups_per_head +
                        static_cast<uint64_t>(slice);
                    const uint16_t bits_g =
                        *reinterpret_cast<const uint16_t*>(
                            k_int8_cache + r_g * p.int8_token_bytes +
                            scale_idx * 2u);
                    const uint16_t bits_g8 =
                        *reinterpret_cast<const uint16_t*>(
                            k_int8_cache + r_g8 * p.int8_token_bytes +
                            scale_idx * 2u);
                    const float sg = f16_bits_to_f32(bits_g);
                    const float sg8 = f16_bits_to_f32(bits_g8);
                    logit[0] += slice_logit[0] * sg;
                    logit[1] += slice_logit[1] * sg;
                    logit[2] += slice_logit[2] * sg8;
                    logit[3] += slice_logit[3] * sg8;
                }
                if (has_next) {
                    __syncwarp();
                    store_k_slice(nxt);
                    __syncwarp();
                }
            }            const float v0 = logit[0] * scale;
            const float v1 = logit[1] * scale;
            const float v2 = logit[2] * scale;
            const float v3 = logit[3] * scale;
            if (ok_g && (!isfinite(v0) || !isfinite(v1))) {
                bad = true;
            }
            if (ok_g8 && (!isfinite(v2) || !isfinite(v3))) {
                bad = true;
            }
            const uint32_t head0 = kvh * 8u + 2u * lane_pair;
            const uint32_t p0 = wsub * 16u + group;
            s_logits[head0 * kQsaDirectLogitStride + p0] = v0;
            s_logits[(head0 + 1u) * kQsaDirectLogitStride + p0] = v1;
            s_logits[head0 * kQsaDirectLogitStride + p0 + 8u] = v2;
            s_logits[(head0 + 1u) * kQsaDirectLogitStride + p0 + 8u] = v3;
        }
        __syncthreads();
        /* Online softmax update: 2 heads per warp, running state in regs. */
        {
            const uint32_t pidx0 = 2u * lane;
            const uint32_t pidx1 = pidx0 + 1u;
            const uint64_t j0 = tile_base + pidx0;
            const uint64_t j1 = tile_base + pidx1;
            int32_t e0 = -1;
            int32_t e1 = -1;
            if (j0 < p.selected_width) e0 = __ldg(sel_row + j0);
            if (j1 < p.selected_width) e1 = __ldg(sel_row + j1);
            const bool ok0 = e0 >= 0 && static_cast<uint64_t>(e0) < seq_len;
            const bool ok1 = e1 >= 0 && static_cast<uint64_t>(e1) < seq_len;
            const uint32_t head_a = warp * 2u;
            const uint32_t head_b = head_a + 1u;
            const float sa0 = s_logits[head_a * kQsaDirectLogitStride + pidx0];
            const float sa1 = s_logits[head_a * kQsaDirectLogitStride + pidx1];
            const float sb0 = s_logits[head_b * kQsaDirectLogitStride + pidx0];
            const float sb1 = s_logits[head_b * kQsaDirectLogitStride + pidx1];
            float tmaxa = fmaxf(ok0 ? sa0 : -INFINITY,
                                ok1 ? sa1 : -INFINITY);
            float tmaxb = fmaxf(ok0 ? sb0 : -INFINITY,
                                ok1 ? sb1 : -INFINITY);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tmaxa = fmaxf(tmaxa,
                              __shfl_xor_sync(0xFFFFFFFFu, tmaxa, off));
                tmaxb = fmaxf(tmaxb,
                              __shfl_xor_sync(0xFFFFFFFFu, tmaxb, off));
            }
            const float new_ma = fmaxf(rm0, tmaxa);
            const float new_mb = fmaxf(rm1, tmaxb);
            const float alpha_a =
                (rm0 == -INFINITY) ? 0.0f : __expf(rm0 - new_ma);
            const float alpha_b =
                (rm1 == -INFINITY) ? 0.0f : __expf(rm1 - new_mb);
            const float wa0 = ok0 ? __expf(sa0 - new_ma) : 0.0f;
            const float wa1 = ok1 ? __expf(sa1 - new_ma) : 0.0f;
            const float wb0 = ok0 ? __expf(sb0 - new_mb) : 0.0f;
            const float wb1 = ok1 ? __expf(sb1 - new_mb) : 0.0f;
            float suma = wa0 + wa1;
            float sumb = wb0 + wb1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                suma += __shfl_xor_sync(0xFFFFFFFFu, suma, off);
                sumb += __shfl_xor_sync(0xFFFFFFFFu, sumb, off);
            }
            rl0 = rl0 * alpha_a + suma;
            rm0 = new_ma;
            rl1 = rl1 * alpha_b + sumb;
            rm1 = new_mb;
            if (lane == 0) {
                s_alpha[head_a] = alpha_a;
                s_alpha[head_b] = alpha_b;
                s_l[head_a] = rl0;
                s_l[head_b] = rl1;
            }
            s_weights[head_a * kQsaDirectWeightStride + lane] =
                qsa_pack_pair<T>(wa0, wa1);
            s_weights[head_b * kQsaDirectWeightStride + lane] =
                qsa_pack_pair<T>(wb0, wb1);
        }
        __syncthreads();
        /* PV: 64 output dims x 8 heads for this warp. */
        {
            const float alpha0 = s_alpha[kvh * 8u + 2u * lane_pair];
            const float alpha1 = s_alpha[kvh * 8u + 2u * lane_pair + 1u];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m][0] *= alpha0;
                acc[m][1] *= alpha1;
                acc[m][2] *= alpha0;
                acc[m][3] *= alpha1;
            }
            const uint32_t vchunk = lane & 7u;
            const uint32_t vrow0 = lane >> 3;
            [[maybe_unused]] const T* v_slice =
                v_vals + v_dim_base + vchunk * 8u;
            auto load_v_chunk = [&](int ck, uint4 out[4]) {
                const uint32_t pv_row = (ck < 2) ? row_l : row_h;
                const uint32_t pv_src_base =
                    static_cast<uint32_t>((ck & 1) * 16);
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0;
                    uint32_t row = __shfl_sync(
                        0xFFFFFFFFu, pv_row, pv_src_base + p_local);
                    if (row == kInvalidRow) row = 0u;
                    if constexpr (kInt8) {
                        const uint8_t* base =
                            static_cast<const uint8_t*>(p.v_cache) +
                            static_cast<uint64_t>(row) * p.int8_token_bytes;
                        const uint8_t* codes =
                            base + p.int8_scale_bytes + kvh * kHD + dim_base +
                            vchunk * 8u;
                        out[it] = qsa_direct_i8_u4_unscaled<T>(codes);
                    } else {
                        const T* vp =
                            v_slice +
                            static_cast<uint64_t>(row) * (kNkv * kHD);
                        out[it] =
                            __ldg(reinterpret_cast<const uint4*>(vp));
                    }
                }
            };
            auto store_v_chunk = [&](const uint4 in[4]) {
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const uint32_t p_local =
                        static_cast<uint32_t>(it * 4) + vrow0;
                    *reinterpret_cast<uint4*>(
                        vb + p_local * kQsaDirectVStride + vchunk * 8u) =
                        in[it];
                }
            };
            auto compute_v_chunk = [&](int ck) {
                uint32_t b0, b1;
                if constexpr (kInt8) {
                    const uint32_t wbase =
                        (kvh * 8u + group) * kQsaDirectWeightStride +
                        static_cast<uint32_t>(ck * 8) + lane_pair;
                    const uint32_t raw0 = s_weights[wbase];
                    const uint32_t raw1 = s_weights[wbase + 4u];
                    float w00, w01, w10, w11;
                    qsa_direct_unpack_pair<T>(raw0, w00, w01);
                    qsa_direct_unpack_pair<T>(raw1, w10, w11);
                    const uint32_t pv_row = (ck < 2) ? row_l : row_h;
                    const uint32_t pv_src_base =
                        static_cast<uint32_t>((ck & 1) * 16);
                    const uint32_t row = __shfl_sync(
                        0xFFFFFFFFu, pv_row,
                        pv_src_base + (lane & 15u));
                    float sc_lane = 1.0f;
                    if (lane < 16u) {
                        const uint64_t r_ok = (row != kInvalidRow) ? row : 0ull;
                        const uint64_t scale_idx =
                            kvh * p.int8_groups_per_head +
                            static_cast<uint64_t>(wsub);
                        const uint16_t bits =
                            *reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(p.v_cache) +
                                r_ok * p.int8_token_bytes +
                                scale_idx * 2u);
                        sc_lane = f16_bits_to_f32(bits);
                    }
                    const uint32_t t2 = 2u * lane_pair;
                    const float s0v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2);
                    const float s1v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2 + 1u);
                    const float s2v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2 + 8u);
                    const float s3v = __shfl_sync(0xFFFFFFFFu, sc_lane, t2 + 9u);
                    b0 = qsa_pack_pair<T>(w00 * s0v, w01 * s1v);
                    b1 = qsa_pack_pair<T>(w10 * s2v, w11 * s3v);
                } else {
                    const uint32_t wbase =
                        (kvh * 8u + group) * kQsaDirectWeightStride +
                        static_cast<uint32_t>(ck * 8) + lane_pair;
                    b0 = s_weights[wbase];
                    b1 = s_weights[wbase + 4u];
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint16_t* src =
                        vb + pos_row_l * kQsaDirectVStride +
                        static_cast<uint32_t>(m) * 16u + ldm_dim_off;
                    const uint32_t addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(src));
                    uint32_t r0, r1, r2, r3;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                        "{%0,%1,%2,%3}, [%4];"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "r"(addr));
                    qsa_mma_m16n8k16<T>(acc[m], r0, r2, r1, r3, b0, b1);
                }
            };
            if (kInt8 && chunk_bits != 0xFu) {
#pragma unroll
                for (int ck = 0; ck < 4; ++ck) {
                    if ((chunk_bits & (1u << ck)) == 0u) {
                        continue;
                    }
                    uint4 tmp[4];
                    load_v_chunk(ck, tmp);
                    store_v_chunk(tmp);
                    __syncwarp();
                    compute_v_chunk(ck);
                    __syncwarp();
                }
            } else {
                {
                    uint4 tmp[4];
                    load_v_chunk(0, tmp);
                    store_v_chunk(tmp);
                    __syncwarp();
                }
#pragma unroll
                for (int ck = 0; ck < 4; ++ck) {
                    uint4 nxt[4];
                    const bool has_next = ck + 1 < 4;
                    if (has_next) {
                        load_v_chunk(ck + 1, nxt);
                    }
                    compute_v_chunk(ck);
                    if (has_next) {
                        __syncwarp();
                        store_v_chunk(nxt);
                        __syncwarp();
                    }
                }
            }
        }
        __syncthreads();
    }
    /* Final normalization + nonfinite output guard.  Any nonfinite score or
     * output falls back to an exact scalar replay of the reference softmax. */
    float out_vals_reg[4][4];
    const uint32_t head0 = kvh * 8u + 2u * lane_pair;
    const float l0 = s_l[head0];
    const float l1 = s_l[head0 + 1u];
    const float il0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float il1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    bool bad_out = bad;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        out_vals_reg[m][0] = acc[m][0] * il0;
        out_vals_reg[m][1] = acc[m][1] * il1;
        out_vals_reg[m][2] = acc[m][2] * il0;
        out_vals_reg[m][3] = acc[m][3] * il1;
        if (!isfinite(out_vals_reg[m][0]) || !isfinite(out_vals_reg[m][1]) ||
            !isfinite(out_vals_reg[m][2]) || !isfinite(out_vals_reg[m][3])) {
            bad_out = true;
        }
    }
    if (bad_out) {
        atomicOr(&s_ctrl[0], 1u);
    }
    __syncthreads();
    if (s_ctrl[0] != 0u) {
        /* Rare IEEE special-case / nonfinite replay matching the scalar
         * reference online-softmax semantics (same as union MMA fallback). */
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t head = warp * 2u + static_cast<uint32_t>(hh);
            const uint32_t kvh_f = head >> 3;
            const uint64_t q_base_off = (token * kNq + head) * kHD;
            const uint64_t dim_lane = static_cast<uint64_t>(lane) * 8u;
            float qf[8];
            load_vec_as_float<T, 8>(q_vals + q_base_off + dim_lane, qf);
            float facc[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                facc[t] = 0.0f;
            }
            float fm = -INFINITY;
            float fl = 0.0f;
            bool seen_nan = false;
            for (uint64_t j = 0; j < p.selected_width; ++j) {
                const int32_t entry = sel_row[j];
                if (entry < 0 || static_cast<uint64_t>(entry) >= seq_len) {
                    continue;
                }
                const uint64_t base = qsa_mma_pos_base(
                    p.block_table, static_cast<uint64_t>(entry), bs, bs_pow2,
                    bs_shift, kNkv * kHD) + kvh_f * kHD;
                float kf[8];
                if constexpr (kInt8) {
                    const uint64_t row_fb = base / (kNkv * kHD);
                    qsa_direct_int8_load8(
                        static_cast<const uint8_t*>(p.k_cache), row_fb,
                        kvh_f, dim_lane, p.int8_scale_bytes,
                        p.int8_groups_per_head, p.int8_token_bytes, kf);
                } else {
                    load_vec_as_float<T, 8>(k_vals + base + dim_lane, kf);
                }
                float dot = 0.0f;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    dot = fmaf(qf[t], kf[t], dot);
                }
                const float score = qsa_warp_all_sum(dot) * scale;
                if (isnan(score)) {
                    seen_nan = true;
                    continue;
                }
                float alpha = 1.0f;
                float beta = 0.0f;
                bool need_v = false;
                if (score == INFINITY) {
                    if (fm != INFINITY) {
                        fm = INFINITY;
                        fl = 0.0f;
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            facc[t] = 0.0f;
                        }
                    }
                    fl += 1.0f;
                    alpha = 1.0f;
                    beta = 1.0f;
                    need_v = true;
                } else if (score == -INFINITY) {
                    if (fm == -INFINITY) {
                        fl += 1.0f;
                        alpha = 1.0f;
                        beta = 1.0f;
                        need_v = true;
                    }
                } else if (fm == INFINITY) {
                    need_v = false;
                } else {
                    const float new_m = fmaxf(fm, score);
                    alpha = (fm == -INFINITY) ? 0.0f : __expf(fm - new_m);
                    beta = __expf(score - new_m);
                    fl = fl * alpha + beta;
                    fm = new_m;
                    need_v = true;
                }
                if (need_v) {
                    float vf[8];
                    if constexpr (kInt8) {
                        const uint64_t row_fb = base / (kNkv * kHD);
                        qsa_direct_int8_load8(
                            static_cast<const uint8_t*>(p.v_cache), row_fb,
                            kvh_f, dim_lane, p.int8_scale_bytes,
                            p.int8_groups_per_head, p.int8_token_bytes, vf);
                    } else {
                        load_vec_as_float<T, 8>(v_vals + base + dim_lane, vf);
                    }
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        facc[t] = fmaf(beta, vf[t], facc[t] * alpha);
                    }
                }
            }
            if (seen_nan) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    facc[t] = 0.0f;
                }
                uint64_t count = 0;
                for (uint64_t j = 0; j < p.selected_width; ++j) {
                    const int32_t entry = sel_row[j];
                    if (entry < 0 ||
                        static_cast<uint64_t>(entry) >= seq_len) {
                        continue;
                    }
                    const uint64_t base = qsa_mma_pos_base(
                        p.block_table, static_cast<uint64_t>(entry), bs,
                        bs_pow2, bs_shift, kNkv * kHD) + kvh_f * kHD;
                    float vf[8];
                    if constexpr (kInt8) {
                        const uint64_t row_fb = base / (kNkv * kHD);
                        qsa_direct_int8_load8(
                            static_cast<const uint8_t*>(p.v_cache), row_fb,
                            kvh_f, dim_lane, p.int8_scale_bytes,
                            p.int8_groups_per_head, p.int8_token_bytes, vf);
                    } else {
                        load_vec_as_float<T, 8>(v_vals + base + dim_lane, vf);
                    }
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        facc[t] += vf[t];
                    }
                    ++count;
                }
                fl = static_cast<float>(count);
            }
            const float inv = fl > 0.0f ? 1.0f / fl : 0.0f;
            const uint64_t out_off = q_base_off + dim_lane;
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                *reinterpret_cast<uint32_t*>(out_vals + out_off + 2 * jj) =
                    qsa_pack_pair<T>(facc[2 * jj] * inv,
                                     facc[2 * jj + 1] * inv);
            }
        }
        return;
    }
    {
        const uint64_t off0 = (token * kNq + head0) * kHD;
        const uint64_t off1 = (token * kNq + head0 + 1u) * kHD;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t dim_lo =
                dim_base + static_cast<uint32_t>(m) * 16u + group;
            const uint32_t dim_hi = dim_lo + 8u;
            store_float(out_vals + off0 + dim_lo, out_vals_reg[m][0]);
            store_float(out_vals + off1 + dim_lo, out_vals_reg[m][1]);
            store_float(out_vals + off0 + dim_hi, out_vals_reg[m][2]);
            store_float(out_vals + off1 + dim_hi, out_vals_reg[m][3]);
        }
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

KestrelStatus launch_qsa_indexer_prep_decode(
    const void* k_raw,
    const void* k_norm,
    const uint32_t* positions,
    const float* cos_sin_cache,
    const uint32_t* seq_slots,
    const uint32_t* seq_lens,
    const uint32_t* query_lens,
    void* pooled_keys,
    void* tail_keys,
    uint32_t* tail_group_start_pos,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t max_groups,
    uint64_t kv_heads,
    uint64_t head_dim,
    uint64_t compress_ratio,
    uint64_t rotary_dim,
    uint64_t max_positions,
    uint64_t max_new_groups,
    int interleaved,
    float eps,
    cudaStream_t stream) {
    QsaDecodePrepParams p{};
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
    p.max_groups = max_groups;
    p.kv_heads = kv_heads;
    p.head_dim = head_dim;
    p.ratio = compress_ratio;
    p.rotary_dim = rotary_dim;
    p.max_positions = max_positions;
    p.max_new_groups = max_new_groups;
    p.interleaved = interleaved;
    p.eps = eps;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            qsa_decode_prep_kernel<float><<<1, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            qsa_decode_prep_kernel<__half><<<1, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            qsa_decode_prep_kernel<__nv_bfloat16><<<1, 256, 0, stream>>>(p);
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
    const uint64_t sm_count = current_device_sm_count();
    const uint64_t target_blocks = sm_count > 0 ? sm_count * 4 : 144;
    static thread_local DynamicSharedKernelCache select_shared_cache{};
    const size_t select_max_shared =
        current_device_max_dynamic_shared_bytes();
    auto launch_select_finish = [&](unsigned finish_blocks,
                                    cudaStream_t launch_stream)
        -> KestrelStatus {
        const bool small = p.group_budget <= 512u;
        // Unordered selection uses atomic ballot positions for ties and
        // non-prefix sums; different warp schedules can permute top-k ties
        // and change the exact selected row order. Keep deterministic sorted
        // output so greedy token hashes stay reproducible across runs.
        const bool unsorted = false;
        uint64_t cache_bytes =
            static_cast<uint64_t>(p.max_groups) * sizeof(float);
        const size_t reserve = small ? 13u * 1024u : 25u * 1024u;
        /* Keep at least three resident finish blocks per SM so the shared
         * score cache cannot cost more occupancy than it saves memory. */
        const size_t occupancy_budget = select_max_shared / 3u;
        if (cache_bytes > 0 && occupancy_budget > reserve &&
            cache_bytes <= occupancy_budget - reserve) {
            p.cache_scores = 1;
        } else {
            p.cache_scores = 0;
            cache_bytes = 0;
        }
        const size_t dyn_bytes = static_cast<size_t>(cache_bytes);
        KestrelStatus shared_status = KESTREL_OK;
        if (unsorted) {
            shared_status = ensure_kernel_dynamic_shared(
                reinterpret_cast<const void*>(
                    qsa_select_finish_kernel<512, true>),
                dyn_bytes, select_max_shared, &select_shared_cache);
            if (shared_status != KESTREL_OK) return shared_status;
            qsa_select_finish_kernel<512, true>
                <<<finish_blocks, kQsaSelFastThreads, dyn_bytes,
                   launch_stream>>>(p);
        } else if (small) {
            shared_status = ensure_kernel_dynamic_shared(
                reinterpret_cast<const void*>(
                    qsa_select_finish_kernel<512>),
                dyn_bytes, select_max_shared, &select_shared_cache);
            if (shared_status != KESTREL_OK) return shared_status;
            qsa_select_finish_kernel<512>
                <<<finish_blocks, kQsaSelFastThreads, dyn_bytes,
                   launch_stream>>>(p);
        } else {
            shared_status = ensure_kernel_dynamic_shared(
                reinterpret_cast<const void*>(
                    qsa_select_finish_kernel<2048>),
                dyn_bytes, select_max_shared, &select_shared_cache);
            if (shared_status != KESTREL_OK) return shared_status;
            qsa_select_finish_kernel<2048>
                <<<finish_blocks, kQsaSelFastThreads, dyn_bytes,
                   launch_stream>>>(p);
        }
        return check_kernel_launch();
    };
    const bool tc_score_ok =
        aligned16 &&
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
        num_heads == 4 && kv_heads == 1 && head_dim == 128 &&
        num_seqs == 1 && tokens >= 1 && fast_ok;
    auto new_path_vec = [&](size_t elem_size) -> int {
        if (kv_heads != 1) {
            return 0;
        }
        const int vec = pick_vec(elem_size);
        if (vec <= 1) {
            return 0;
        }
        if (head_dim != static_cast<uint64_t>(32) * static_cast<uint64_t>(vec)) {
            return 0;
        }
        if (!(num_heads == 1 || num_heads == 2 || num_heads == 4 ||
              num_heads == 8)) {
            return 0;
        }
        if (num_heads * static_cast<uint64_t>(vec) > 32) {
            return 0;
        }
        return vec;
    };
    for (uint64_t offset = 0; offset < tokens; offset += max_batch) {
        const uint64_t remaining = tokens - offset;
        const uint64_t wave = remaining < max_batch ? remaining : max_batch;
        p.token_offset = offset;
        const unsigned blocks = static_cast<unsigned>(wave);
        if (tc_score_ok && wave <= 8u) {
            const uint64_t small_stage_cap = (p.max_groups + 63u) / 64u;
            const uint64_t small_target =
                (sm_count > 0 ? sm_count * 4 : 144);
            uint64_t stripes = small_stage_cap;
            if (stripes > small_target) {
                stripes = small_target;
            }
            if (stripes < 1) {
                stripes = 1;
            }
            if (stripes > 2147483647u) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            const dim3 small_grid(static_cast<unsigned>(stripes), 1u);
            if (wave <= 4u) {
                switch (dtype) {
                    case KESTREL_DTYPE_F16:
                        qsa_select_score_tc_small_kernel<__half, 1>
                            <<<small_grid, 256, 0, stream>>>(p);
                        break;
                    case KESTREL_DTYPE_BF16:
                        qsa_select_score_tc_small_kernel<__nv_bfloat16, 1>
                            <<<small_grid, 256, 0, stream>>>(p);
                        break;
                    default:
                        return KESTREL_ERR_UNSUPPORTED;
                }
            } else {
                switch (dtype) {
                    case KESTREL_DTYPE_F16:
                        qsa_select_score_tc_small_kernel<__half, 2>
                            <<<small_grid, 256, 0, stream>>>(p);
                        break;
                    case KESTREL_DTYPE_BF16:
                        qsa_select_score_tc_small_kernel<__nv_bfloat16, 2>
                            <<<small_grid, 256, 0, stream>>>(p);
                        break;
                    default:
                        return KESTREL_ERR_UNSUPPORTED;
                }
            }
            KestrelStatus small_status = check_kernel_launch();
            if (small_status != KESTREL_OK) {
                return small_status;
            }
            KestrelStatus small_fin =
                launch_select_finish(blocks, stream);
            if (small_fin != KESTREL_OK) {
                return small_fin;
            }
            continue;
        }
        if (tc_score_ok) {
            const uint64_t tc_token_tiles = (wave + 31u) / 32u;
            const uint64_t tc_stage_cap =
                (p.max_groups + 63u) / 64u;
            const uint64_t tc_target_blocks =
                (sm_count > 0 ? sm_count * 4 : 144);
            uint64_t tc_stripes = 1;
            if (tc_token_tiles > 0 && tc_target_blocks > 0) {
                tc_stripes =
                    (tc_target_blocks + tc_token_tiles - 1) / tc_token_tiles;
                const uint64_t stripe_cap = tc_stage_cap / 8u;
                if (tc_stripes > stripe_cap) {
                    tc_stripes = stripe_cap;
                }
                if (tc_stripes < 1) {
                    tc_stripes = 1;
                }
            }
            if (tc_token_tiles > 65535u || tc_stripes > 65535u) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            const unsigned tc_tiles = static_cast<unsigned>(tc_token_tiles);
            const unsigned tc_gy = static_cast<unsigned>(tc_stripes);
            const dim3 tc_grid(tc_gy, tc_tiles);
            switch (dtype) {
                case KESTREL_DTYPE_F16:
                    qsa_select_score_tc_kernel<__half>
                        <<<tc_grid, 256, 0, stream>>>(p);
                    break;
                case KESTREL_DTYPE_BF16:
                    qsa_select_score_tc_kernel<__nv_bfloat16>
                        <<<tc_grid, 256, 0, stream>>>(p);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            KestrelStatus tc_status = check_kernel_launch();
            if (tc_status != KESTREL_OK) {
                return tc_status;
            }
            KestrelStatus fin_status =
                launch_select_finish(blocks, stream);
            if (fin_status != KESTREL_OK) {
                return fin_status;
            }
            continue;
        }
        if (fast_ok) {
            const size_t shared_bytes = static_cast<size_t>(fast_q_bytes);
            uint64_t bpt = (target_blocks + wave - 1) / wave;
            uint64_t cap = (max_groups + 7) / 8;
            if (cap < 1) {
                cap = 1;
            }
            if (bpt < 1) {
                bpt = 1;
            }
            if (bpt > cap) {
                bpt = cap;
            }
            if (bpt > 65535) {
                bpt = 65535;
            }
            const dim3 score_grid(static_cast<unsigned>(bpt), blocks);
            bool launched_new = false;
#define KESTREL_LAUNCH_QSA_NEW_SCORE(T, V)                                    \
    do {                                                                      \
        switch (num_heads) {                                                  \
            case 1:                                                           \
                qsa_select_score_kernel<T, V, 1>                              \
                    <<<score_grid, 256, 0, stream>>>(p);                      \
                break;                                                        \
            case 2:                                                           \
                qsa_select_score_kernel<T, V, 2>                              \
                    <<<score_grid, 256, 0, stream>>>(p);                      \
                break;                                                        \
            case 4:                                                           \
                qsa_select_score_kernel<T, V, 4>                              \
                    <<<score_grid, 256, 0, stream>>>(p);                      \
                break;                                                        \
            default:                                                          \
                qsa_select_score_kernel<T, V, 8>                              \
                    <<<score_grid, 256, 0, stream>>>(p);                      \
                break;                                                        \
        }                                                                     \
        KestrelStatus score_status = check_kernel_launch();                   \
        if (score_status != KESTREL_OK) {                                     \
            return score_status;                                              \
        }                                                                     \
        KestrelStatus fin_status = launch_select_finish(blocks, stream);   \
        if (fin_status != KESTREL_OK) {                                   \
            return fin_status;                                            \
        }                                                                 \
    } while (0)
#define KESTREL_LAUNCH_QSA_NEW_VEC(T)                                         \
    do {                                                                      \
        const int new_vec = new_path_vec(sizeof(T));                          \
        if (new_vec > 0) {                                                    \
            launched_new = true;                                              \
            switch (new_vec) {                                                \
                case 8:                                                       \
                    KESTREL_LAUNCH_QSA_NEW_SCORE(T, 8);                       \
                    break;                                                    \
                case 4:                                                       \
                    KESTREL_LAUNCH_QSA_NEW_SCORE(T, 4);                       \
                    break;                                                    \
                default:                                                      \
                    KESTREL_LAUNCH_QSA_NEW_SCORE(T, 2);                       \
                    break;                                                    \
            }                                                                 \
        }                                                                     \
    } while (0)
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    KESTREL_LAUNCH_QSA_NEW_VEC(float);
                    break;
                case KESTREL_DTYPE_F16:
                    KESTREL_LAUNCH_QSA_NEW_VEC(__half);
                    break;
                case KESTREL_DTYPE_BF16:
                    KESTREL_LAUNCH_QSA_NEW_VEC(__nv_bfloat16);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
#undef KESTREL_LAUNCH_QSA_NEW_VEC
#undef KESTREL_LAUNCH_QSA_NEW_SCORE
            if (!launched_new) {
#define KESTREL_LAUNCH_QSA_SEL(T, V)                                     \
    qsa_select_fast_kernel<T, V>                                         \
        <<<blocks, kQsaSelFastThreads, shared_bytes, stream>>>(p)
#define KESTREL_LAUNCH_QSA_SEL_VEC(T)                                    \
    do {                                                                 \
        switch (pick_vec(sizeof(T))) {                                   \
            case 8:                                                      \
                KESTREL_LAUNCH_QSA_SEL(T, 8);                            \
                break;                                                   \
            case 4:                                                      \
                KESTREL_LAUNCH_QSA_SEL(T, 4);                            \
                break;                                                   \
            case 2:                                                      \
                KESTREL_LAUNCH_QSA_SEL(T, 2);                            \
                break;                                                   \
            default:                                                     \
                KESTREL_LAUNCH_QSA_SEL(T, 1);                            \
                break;                                                   \
        }                                                                \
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
            }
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

KestrelStatus launch_qsa_attention_direct_int8(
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
    uint64_t block_size,
    uint64_t num_q_heads,
    uint64_t num_kv_heads,
    uint64_t head_dim,
    uint64_t selected_width,
    float softmax_scale,
    uint64_t scale_bytes,
    uint64_t token_bytes,
    uint64_t groups_per_head,
    cudaStream_t stream) {
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    if ((dtype != KESTREL_DTYPE_F16 && dtype != KESTREL_DTYPE_BF16) ||
        head_dim != 256 || num_q_heads != 16 || num_kv_heads != 2 ||
        num_seqs != 1 || block_size == 0 || num_tokens < 8 ||
        num_tokens > 0x7FFFFFFFull ||
        max_blocks > std::numeric_limits<uint64_t>::max() / block_size) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t max_kv = max_blocks * block_size;
    if (max_kv <= 4096ull || max_kv > 0xFFFFFFFEull) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uintptr_t bits = reinterpret_cast<uintptr_t>(q) |
                           reinterpret_cast<uintptr_t>(out) |
                           reinterpret_cast<uintptr_t>(k_cache) |
                           reinterpret_cast<uintptr_t>(v_cache) |
                           reinterpret_cast<uintptr_t>(block_table);
    if ((bits & 15u) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const size_t direct_shared = qsa_direct_shared_bytes();
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (direct_shared > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    QsaAttentionDirectParams dp{};
    dp.q = q;
    dp.k_cache = k_cache;
    dp.v_cache = v_cache;
    dp.out = out;
    dp.block_table = block_table;
    dp.seq_lens = seq_lens;
    dp.selected_indices = selected_indices;
    dp.num_tokens = num_tokens;
    dp.block_size = block_size;
    dp.selected_width = selected_width;
    dp.int8_scale_bytes = scale_bytes;
    dp.int8_token_bytes = token_bytes;
    dp.int8_groups_per_head = groups_per_head;
    dp.softmax_scale = softmax_scale;
    static thread_local DynamicSharedKernelCache shared_cache{};
    const unsigned blocks = static_cast<unsigned>(num_tokens);
    switch (dtype) {
        case KESTREL_DTYPE_F16: {
            KestrelStatus st = ensure_kernel_dynamic_shared(
                reinterpret_cast<const void*>(
                    qsa_attention_direct_prefill_kernel<__half, true>),
                direct_shared, max_shared, &shared_cache);
            if (st != KESTREL_OK) return st;
            qsa_attention_direct_prefill_kernel<__half, true>
                <<<blocks, 256, direct_shared, stream>>>(dp);
            return check_kernel_launch();
        }
        case KESTREL_DTYPE_BF16: {
            KestrelStatus st = ensure_kernel_dynamic_shared(
                reinterpret_cast<const void*>(
                    qsa_attention_direct_prefill_kernel<__nv_bfloat16, true>),
                direct_shared, max_shared, &shared_cache);
            if (st != KESTREL_OK) return st;
            qsa_attention_direct_prefill_kernel<__nv_bfloat16, true>
                <<<blocks, 256, direct_shared, stream>>>(dp);
            return check_kernel_launch();
        }
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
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
    const uint64_t mma_sm_count = current_device_sm_count();
    const uint64_t mma_min_tokens =
        8ull * (mma_sm_count > 0 ? mma_sm_count : 36ull);
    /* Direct-selected per-query tensor-core path: no bitmap, shared memory
     * independent of context length, and selected entries processed directly
     * (duplicates/value semantics preserved).  The 8-query union MMA path
     * remains preferable for dense small contexts (max_kv <= 4K with enough
     * tokens to fill the GPU); otherwise the direct path wins, and it is the
     * only tensor-core path above the union kernel's 32K bitmap cap.  Small
     * decode/verify batches below 8 tokens keep the split GQA kernel. */
    if (aligned16 &&
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
        head_dim == 256 && num_q_heads == 16 && num_kv_heads == 2 &&
        num_seqs == 1 && block_size != 0 &&
        num_tokens >= 8 && num_tokens <= 0x7FFFFFFFull &&
        max_blocks <=
            std::numeric_limits<uint64_t>::max() / block_size) {
        const uint64_t direct_max_kv = max_blocks * block_size;
        const size_t direct_shared_bytes = qsa_direct_shared_bytes();
        const uint64_t direct_sm =
            mma_sm_count > 0 ? mma_sm_count : 36ull;
        const bool direct_union_eligible =
            num_tokens >= 8ull * direct_sm && direct_max_kv <= kQsaMmaMaxKv;
        const bool direct_gate =
            !direct_union_eligible || direct_max_kv > 4096ull;
        if (direct_gate && direct_max_kv > 0 &&
            direct_max_kv <= 0xFFFFFFFEull &&
            direct_shared_bytes <= max_shared) {
            QsaAttentionDirectParams dp{};
            dp.q = q;
            dp.k_cache = k_cache;
            dp.v_cache = v_cache;
            dp.out = out;
            dp.block_table = block_table;
            dp.seq_lens = seq_lens;
            dp.selected_indices = selected_indices;
            dp.num_tokens = num_tokens;
            dp.block_size = block_size;
            dp.selected_width = selected_width;
            dp.softmax_scale = softmax_scale;
            const bool decode_fast = num_tokens <= 16u;
            const unsigned direct_blocks = static_cast<unsigned>(num_tokens);
            const unsigned split_blocks =
                static_cast<unsigned>(num_tokens * 2u);
            switch (dtype) {
                case KESTREL_DTYPE_F16:
                    if (decode_fast) {
                        KestrelStatus ss = ensure_kernel_dynamic_shared(
                            reinterpret_cast<const void*>(
                                qsa_attention_direct_kernel<__half, false,
                                                            true>),
                            direct_shared_bytes, max_shared, &shared_cache);
                        if (ss != KESTREL_OK) return ss;
                        qsa_attention_direct_kernel<__half, false, true>
                            <<<split_blocks, 128, direct_shared_bytes,
                               stream>>>(dp);
                    } else {
                        KestrelStatus ss = ensure_kernel_dynamic_shared(
                            reinterpret_cast<const void*>(
                                qsa_attention_direct_prefill_kernel<__half>),
                            direct_shared_bytes, max_shared, &shared_cache);
                        if (ss != KESTREL_OK) return ss;
                        qsa_attention_direct_prefill_kernel<__half>
                            <<<direct_blocks, 256, direct_shared_bytes,
                               stream>>>(dp);
                    }
                    return check_kernel_launch();
                case KESTREL_DTYPE_BF16:
                    if (decode_fast) {
                        KestrelStatus ss = ensure_kernel_dynamic_shared(
                            reinterpret_cast<const void*>(
                                qsa_attention_direct_kernel<__nv_bfloat16,
                                                            false, true>),
                            direct_shared_bytes, max_shared, &shared_cache);
                        if (ss != KESTREL_OK) return ss;
                        qsa_attention_direct_kernel<__nv_bfloat16, false, true>
                            <<<split_blocks, 128, direct_shared_bytes,
                               stream>>>(dp);
                    } else {
                        KestrelStatus ss = ensure_kernel_dynamic_shared(
                            reinterpret_cast<const void*>(
                                qsa_attention_direct_prefill_kernel<
                                    __nv_bfloat16>),
                            direct_shared_bytes, max_shared, &shared_cache);
                        if (ss != KESTREL_OK) return ss;
                        qsa_attention_direct_prefill_kernel<__nv_bfloat16>
                            <<<direct_blocks, 256, direct_shared_bytes,
                               stream>>>(dp);
                    }
                    return check_kernel_launch();
                default:
                    break;
            }
        }
    }
    if (aligned16 &&
        (dtype == KESTREL_DTYPE_F16 || dtype == KESTREL_DTYPE_BF16) &&
        head_dim == 256 && num_q_heads == 16 && num_kv_heads == 2 &&
        num_seqs == 1 && num_tokens >= mma_min_tokens && block_size != 0 &&
        num_tokens <= std::numeric_limits<uint64_t>::max() - 7 &&
        max_blocks <=
            std::numeric_limits<uint64_t>::max() / block_size) {
        const uint64_t max_kv64 = max_blocks * block_size;
        if (max_kv64 > 0 && max_kv64 <= kQsaMmaMaxKv) {
            const size_t mma_shared_bytes = qsa_mma_shared_bytes(max_kv64);
            const uint64_t mma_blocks64 = (num_tokens + 7) / 8;
            if (mma_shared_bytes <= max_shared &&
                mma_blocks64 <= 0x7FFFFFFFull) {
                QsaAttentionGqaParams gp{};
                gp.q = q;
                gp.k_cache = k_cache;
                gp.v_cache = v_cache;
                gp.out = out;
                gp.block_table = block_table;
                gp.seq_lens = seq_lens;
                gp.query_lens = query_lens;
                gp.selected_indices = selected_indices;
                gp.partial = nullptr;
                gp.num_tokens = num_tokens;
                gp.num_seqs = num_seqs;
                gp.max_blocks = max_blocks;
                gp.num_q_heads = num_q_heads;
                gp.num_kv_heads = num_kv_heads;
                gp.block_size = block_size;
                gp.selected_width = selected_width;
                gp.splits = 1;
                gp.head_groups = 0;
                gp.mask_cap = max_kv64;
                gp.softmax_scale = softmax_scale;
                const unsigned mma_blocks = static_cast<unsigned>(mma_blocks64);
                switch (dtype) {
                    case KESTREL_DTYPE_F16: {
                        KestrelStatus shared_status =
                            ensure_kernel_dynamic_shared(
                                reinterpret_cast<const void*>(
                                    qsa_attention_mma_kernel<__half>),
                                mma_shared_bytes, max_shared, &shared_cache);
                        if (shared_status != KESTREL_OK) {
                            return shared_status;
                        }
                        qsa_attention_mma_kernel<__half>
                            <<<mma_blocks, 256, mma_shared_bytes, stream>>>(gp);
                        break;
                    }
                    case KESTREL_DTYPE_BF16: {
                        KestrelStatus shared_status =
                            ensure_kernel_dynamic_shared(
                                reinterpret_cast<const void*>(
                                    qsa_attention_mma_kernel<__nv_bfloat16>),
                                mma_shared_bytes, max_shared, &shared_cache);
                        if (shared_status != KESTREL_OK) {
                            return shared_status;
                        }
                        qsa_attention_mma_kernel<__nv_bfloat16>
                            <<<mma_blocks, 256, mma_shared_bytes, stream>>>(gp);
                        break;
                    }
                    default:
                        break;
                }
                return check_kernel_launch();
            }
        }
    }
    const uint64_t group_size =
        (num_kv_heads > 0 && (num_q_heads % num_kv_heads) == 0)
            ? (num_q_heads / num_kv_heads)
            : 0;
    const bool gqa_shape_ok = head_dim == kQsaGqaHeadDim &&
                              group_size >= 4 && (group_size % 4) == 0;
    if (gqa_shape_ok) {
        const size_t gqa_shared_bytes =
            (split_count > 1 ? qsa_gqa_shared_floats<4, true>()
                             : qsa_gqa_shared_floats<4, false>()) *
            sizeof(float);
        if (gqa_shared_bytes > max_shared) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const uint64_t head_groups = group_size / 4;
        const uint64_t base_blocks =
            num_tokens * num_kv_heads * head_groups;
        uint64_t gqa_blocks64 = base_blocks;
        if (split_count > 1) {
            if (base_blocks >
                std::numeric_limits<uint64_t>::max() / split_count) {
                return KESTREL_ERR_UNSUPPORTED;
            }
            gqa_blocks64 = base_blocks * split_count;
        }
        const bool gqa_blocks_ok =
            gqa_blocks64 <= 0x7FFFFFFFull &&
            static_cast<uint64_t>(split_count) <= kQsaAttentionMaxSplits;
        if (gqa_blocks_ok) {
            QsaAttentionGqaParams gp{};
            gp.q = q;
            gp.k_cache = k_cache;
            gp.v_cache = v_cache;
            gp.out = out;
            gp.block_table = block_table;
            gp.seq_lens = seq_lens;
            gp.query_lens = query_lens;
            gp.selected_indices = selected_indices;
            gp.partial = split_count > 1 ? split_workspace : nullptr;
            gp.num_tokens = num_tokens;
            gp.num_seqs = num_seqs;
            gp.max_blocks = max_blocks;
            gp.num_q_heads = num_q_heads;
            gp.num_kv_heads = num_kv_heads;
            gp.block_size = block_size;
            gp.selected_width = selected_width;
            gp.splits = split_count > 1 ? split_count : 1;
            gp.head_groups = head_groups;
            gp.softmax_scale = softmax_scale;
            const unsigned gqa_blocks = static_cast<unsigned>(gqa_blocks64);
            const unsigned gqa_threads = kQsaGqaWarps * 32;
            bool gqa_launched = false;
#define KESTREL_LAUNCH_QSA_GQA(T, V, SPLIT)                                   \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(            \
            reinterpret_cast<const void*>(                                    \
                qsa_attention_gqa_kernel<T, 4, V, SPLIT>),                    \
            gqa_shared_bytes, max_shared, &shared_cache);                     \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        qsa_attention_gqa_kernel<T, 4, V, SPLIT>                              \
            <<<gqa_blocks, gqa_threads, gqa_shared_bytes, stream>>>(gp);      \
        gqa_launched = true;                                                 \
    } while (0)
#define KESTREL_LAUNCH_QSA_GQA_DTYPE(T, V)                                    \
    do {                                                                     \
        if (pick_vec(sizeof(T)) == V) {                                       \
            if (split_count > 1) {                                            \
                KESTREL_LAUNCH_QSA_GQA(T, V, true);                           \
            } else {                                                          \
                KESTREL_LAUNCH_QSA_GQA(T, V, false);                          \
            }                                                                 \
        }                                                                     \
    } while (0)
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    KESTREL_LAUNCH_QSA_GQA_DTYPE(float, 4);
                    break;
                case KESTREL_DTYPE_F16:
                    KESTREL_LAUNCH_QSA_GQA_DTYPE(__half, 8);
                    break;
                case KESTREL_DTYPE_BF16:
                    KESTREL_LAUNCH_QSA_GQA_DTYPE(__nv_bfloat16, 8);
                    break;
                default:
                    break;
            }
            if (gqa_launched) {
                KestrelStatus status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                if (split_count > 1) {
                    if (pairs > 0x7FFFFFFFull) {
                        return KESTREL_ERR_UNSUPPORTED;
                    }
                    QsaAttentionMergeParams mp{p, split_workspace, split_count};
                    const unsigned merge_blocks = static_cast<unsigned>(pairs);
                    switch (dtype) {
                        case KESTREL_DTYPE_F32: {
                            KestrelStatus ms = ensure_kernel_dynamic_shared(
                                reinterpret_cast<const void*>(
                                    qsa_attention_merge_kernel<float, 4>),
                                shared_bytes, max_shared, &shared_cache);
                            if (ms != KESTREL_OK) return ms;
                            qsa_attention_merge_kernel<float, 4>
                                <<<merge_blocks, threads, shared_bytes,
                                   stream>>>(mp);
                            break;
                        }
                        case KESTREL_DTYPE_F16: {
                            KestrelStatus ms = ensure_kernel_dynamic_shared(
                                reinterpret_cast<const void*>(
                                    qsa_attention_merge_kernel<__half, 8>),
                                shared_bytes, max_shared, &shared_cache);
                            if (ms != KESTREL_OK) return ms;
                            qsa_attention_merge_kernel<__half, 8>
                                <<<merge_blocks, threads, shared_bytes,
                                   stream>>>(mp);
                            break;
                        }
                        case KESTREL_DTYPE_BF16: {
                            KestrelStatus ms = ensure_kernel_dynamic_shared(
                                reinterpret_cast<const void*>(
                                    qsa_attention_merge_kernel<__nv_bfloat16, 8>),
                                shared_bytes, max_shared, &shared_cache);
                            if (ms != KESTREL_OK) return ms;
                            qsa_attention_merge_kernel<__nv_bfloat16, 8>
                                <<<merge_blocks, threads, shared_bytes,
                                   stream>>>(mp);
                            break;
                        }
                        default:
                            return KESTREL_ERR_UNSUPPORTED;
                    }
#undef KESTREL_LAUNCH_QSA_GQA_MERGE
                }
                return check_kernel_launch();
            }
#undef KESTREL_LAUNCH_QSA_GQA_DTYPE
#undef KESTREL_LAUNCH_QSA_GQA
        }
    }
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