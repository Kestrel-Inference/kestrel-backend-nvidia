#include "kernels.h"

#include "kernels_common.cuh"

#include <cstddef>

namespace kestrel_nvidia {

namespace {

constexpr unsigned kSampleBlockThreads = 1024;
constexpr unsigned kSampleWarps = kSampleBlockThreads / 32;
constexpr uint32_t kInvalidToken = 0xFFFFFFFFu;

struct SampleShared {
    uint32_t hist[256];
    float warp_hist[kSampleWarps][256];
    float whist[256];
    union {
        struct {
            double seg_end[kSampleBlockThreads];
            uint32_t seg_last[kSampleBlockThreads];
        } seg;
        struct {
            float best_val[kSampleBlockThreads];
            uint32_t best_idx[kSampleBlockThreads];
        } greedy;
    } u;
    float reduce_f[32];
    uint32_t chosen_bucket;
    uint32_t chosen_count;
    uint64_t bucket_before;
    float whist_before;
    double threshold;
    uint32_t chosen;
    int target_seg;
};

__device__ __forceinline__ uint64_t splitmix64(uint64_t seed) {
    uint64_t value = seed + 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

/* Maps a finite float into an unsigned key with the same ascending order.
 * All sampler weights are non-negative finite values. */
__device__ __forceinline__ uint32_t float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float warp_reduce_max_f32(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xFFFFFFFFu, value, offset));
    }
    return value;
}

/* Block-wide max valid on every thread. `shared` holds at least 32 floats. */
__device__ __forceinline__ float block_reduce_max_f32(float value,
                                                      unsigned tid,
                                                      unsigned block_threads,
                                                      float* shared) {
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = (block_threads + 31u) >> 5;
    value = warp_reduce_max_f32(value);
    if (lane == 0u) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0u) {
        float total = (lane < warps) ? shared[lane] : -INFINITY;
        total = warp_reduce_max_f32(total);
        if (lane == 0u) {
            shared[0] = total;
        }
    }
    __syncthreads();
    return shared[0];
}

/* Adds `weight` to this warp's histogram bin `bucket` when `valid`.
 * The lanes sharing a bucket are summed in ascending lane order and each
 * round is separated by __syncwarp(), so each warp's histogram is
 * deterministic. All 32 lanes must call this on every iteration. */
__device__ __forceinline__ void warp_hist_add(float* bins,
                                              uint32_t bucket,
                                              float weight,
                                              bool valid,
                                              unsigned lane) {
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, valid);
    if (valid) {
        const uint32_t peers = __match_any_sync(active, bucket);
        const int first = __ffs(static_cast<int>(peers)) - 1;
        const int last = 31 - __clz(peers);
        float total = 0.0f;
        for (int source = first; source <= last; ++source) {
            if ((peers & (1u << source)) != 0u) {
                total += __shfl_sync(peers, weight, source);
            }
        }
        if (static_cast<unsigned>(first) == lane) {
            bins[bucket] += total;
        }
    }
    __syncwarp();
}

__device__ __forceinline__ bool topk_keeps(uint64_t index,
                                           float weight,
                                           int topk_active,
                                           uint32_t topk_pivot_key,
                                           uint32_t topk_cutoff_id) {
    if (!topk_active) {
        return true;
    }
    const uint32_t key = float_to_ordered(weight);
    return key > topk_pivot_key ||
           (key == topk_pivot_key &&
            static_cast<uint32_t>(index) <= topk_cutoff_id);
}

__device__ __forceinline__ bool final_keeps(uint64_t index,
                                            float weight,
                                            int topk_active,
                                            uint32_t topk_pivot_key,
                                            uint32_t topk_cutoff_id,
                                            int top_p_keep_all,
                                            uint32_t top_p_pivot_key) {
    if (!topk_keeps(index, weight, topk_active, topk_pivot_key,
                    topk_cutoff_id)) {
        return false;
    }
    if (top_p_keep_all) {
        return true;
    }
    return float_to_ordered(weight) >= top_p_pivot_key;
}

template <typename T>
__device__ __forceinline__ uint32_t greedy_row_block(const T* row,
                                                     uint64_t vocab,
                                                     SampleShared* s) {
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    uint32_t best_index = kInvalidToken;
    float best_value = -INFINITY;
    for (uint64_t base = 0; base < vocab; base += threads) {
        const uint64_t i = base + tid;
        if (i < vocab) {
            const float value = to_float(row[i]);
            if (!isnan(value) &&
                (best_index == kInvalidToken || value > best_value)) {
                best_value = value;
                best_index = static_cast<uint32_t>(i);
            }
        }
    }
    s->u.greedy.best_val[tid] = best_value;
    s->u.greedy.best_idx[tid] = best_index;
    __syncthreads();
    for (unsigned stride = threads >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const uint32_t left_index = s->u.greedy.best_idx[tid];
            const float left_value = s->u.greedy.best_val[tid];
            const uint32_t right_index = s->u.greedy.best_idx[tid + stride];
            const float right_value = s->u.greedy.best_val[tid + stride];
            if (right_index != kInvalidToken &&
                (left_index == kInvalidToken || right_value > left_value ||
                 (right_value == left_value && right_index < left_index))) {
                s->u.greedy.best_idx[tid] = right_index;
                s->u.greedy.best_val[tid] = right_value;
            }
        }
        __syncthreads();
    }
    const uint32_t top_index = s->u.greedy.best_idx[0];
    return top_index == kInvalidToken ? 0u : top_index;
}

template <typename T>
__device__ __forceinline__ uint32_t sample_row_block(
    const T* row,
    uint64_t vocab,
    float temperature,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed,
    float* weights,
    SampleShared* s) {
    if (temperature == 0.0f) {
        return greedy_row_block<T>(row, vocab, s);
    }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned threads = blockDim.x;

    /* Pass 1: cache raw logits in workspace weights and find the maximum
     * logit. Caching raw logits lets pass 2 avoid re-reading the logits row
     * while preserving NaN handling. */
    float local_max = -INFINITY;
    for (uint64_t base = 0; base < vocab; base += threads) {
        const uint64_t i = base + tid;
        if (i < vocab) {
            const float logit = to_float(row[i]);
            weights[i] = logit;
            if (!isnan(logit)) {
                local_max = fmaxf(local_max, logit);
            }
        }
    }
    const float max_logit =
        block_reduce_max_f32(local_max, tid, threads, s->reduce_f);

    /* Pass 2: weight = exp((logit - max_logit) / T); max ties stay eligible
     * and other non-NaN tokens with weight >= min_p survive. */
    if (isinf(max_logit) && max_logit > 0.0f) {
        for (uint64_t base = 0; base < vocab; base += threads) {
            const uint64_t i = base + tid;
            if (i < vocab) {
                const float raw_logit = weights[i];
                weights[i] =
                    (!isnan(raw_logit) && raw_logit == INFINITY) ? 1.0f : 0.0f;
            }
        }
    } else if (isinf(max_logit) && max_logit < 0.0f) {
        for (uint64_t base = 0; base < vocab; base += threads) {
            const uint64_t i = base + tid;
            if (i < vocab) {
                const float raw_logit = weights[i];
                weights[i] = isnan(raw_logit) ? 0.0f : 1.0f;
            }
        }
    } else {
        float local_sum = 0.0f;
        for (uint64_t base = 0; base < vocab; base += threads) {
            const uint64_t i = base + tid;
            if (i < vocab) {
                const float raw_logit = weights[i];
                const float logit = isnan(raw_logit) ? -INFINITY : raw_logit;
                const bool is_max = (logit == max_logit);
                const float weight = is_max
                    ? 1.0f
                    : expf((logit - max_logit) / temperature);
                const bool keep =
                    is_max || (!isnan(raw_logit) && weight >= min_p);
                weights[i] = keep ? weight : 0.0f;
                local_sum += weights[i];
            }
        }
        const float row_sum =
            block_reduce_sum_f32(local_sum, tid, threads, s->reduce_f);
        if (!(row_sum > 0.0f && isfinite(row_sum))) {
            for (uint64_t base = 0; base < vocab; base += threads) {
                const uint64_t i = base + tid;
                if (i < vocab) {
                    weights[i] = 0.0f;
                }
            }
        }
    }

    /* Top-k stage: select the kth (weight desc, token id asc) candidate by
     * radix selecting the ordered f32 weight key, then resolve ties by
     * selecting the need-th lowest token id among the tied key. */
    int topk_active = 0;
    uint32_t topk_pivot_key = 0u;
    uint32_t topk_cutoff_id = 0u;
    if (top_k != 0u && static_cast<uint64_t>(top_k) < vocab) {
        topk_active = 1;
        uint64_t remaining = static_cast<uint64_t>(top_k);
        uint32_t key_prefix = 0u;
        uint32_t chosen_count = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const unsigned shift =
                24u - static_cast<unsigned>(pass) * 8u;
            uint32_t match_mask = 0u;
            if (pass > 0) {
                match_mask = 0xFFFFFFFFu << (shift + 8u);
            }
            for (unsigned bucket = tid; bucket < 256u; bucket += threads) {
                s->hist[bucket] = 0u;
            }
            __syncthreads();
            for (uint64_t base = 0; base < vocab; base += threads) {
                const uint64_t i = base + tid;
                if (i < vocab) {
                    const uint32_t key = float_to_ordered(weights[i]);
                    if (pass == 0 || (key & match_mask) == key_prefix) {
                        const uint32_t bucket = (key >> shift) & 0xFFu;
                        atomicAdd(&s->hist[bucket], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint64_t running = 0;
                uint64_t before = 0;
                int found = -1;
                uint32_t count = 0;
                for (int bucket = 255; bucket >= 0; --bucket) {
                    before = running;
                    running += static_cast<uint64_t>(s->hist[bucket]);
                    if (running >= remaining) {
                        found = bucket;
                        count = s->hist[bucket];
                        break;
                    }
                }
                if (found < 0) {
                    found = 0;
                    before = 0;
                    count = s->hist[0];
                }
                s->chosen_bucket = static_cast<uint32_t>(found);
                s->bucket_before = before;
                s->chosen_count = count;
            }
            __syncthreads();
            const uint32_t bucket = s->chosen_bucket;
            const uint64_t before = s->bucket_before;
            chosen_count = s->chosen_count;
            key_prefix |= bucket << shift;
            remaining -= before;
        }
        topk_pivot_key = key_prefix;
        if (remaining >= static_cast<uint64_t>(chosen_count)) {
            topk_cutoff_id = static_cast<uint32_t>(vocab - 1u);
        } else {
            uint64_t kth = remaining;
            uint32_t id_prefix = 0u;
            for (int pass = 0; pass < 4; ++pass) {
                const unsigned shift =
                    24u - static_cast<unsigned>(pass) * 8u;
                uint32_t match_mask = 0u;
                if (pass > 0) {
                    match_mask = 0xFFFFFFFFu << (shift + 8u);
                }
                for (unsigned bucket = tid; bucket < 256u;
                     bucket += threads) {
                    s->hist[bucket] = 0u;
                }
                __syncthreads();
                for (uint64_t base = 0; base < vocab; base += threads) {
                    const uint64_t i = base + tid;
                    if (i < vocab &&
                        float_to_ordered(weights[i]) == topk_pivot_key) {
                        const uint32_t id = static_cast<uint32_t>(i);
                        if (pass == 0 || (id & match_mask) == id_prefix) {
                            const uint32_t bucket = (id >> shift) & 0xFFu;
                            atomicAdd(&s->hist[bucket], 1u);
                        }
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    uint64_t running = 0;
                    uint64_t before = 0;
                    int found = -1;
                    for (int bucket = 0; bucket < 256; ++bucket) {
                        before = running;
                        running += static_cast<uint64_t>(s->hist[bucket]);
                        if (running >= kth) {
                            found = bucket;
                            break;
                        }
                    }
                    if (found < 0) {
                        found = 0;
                        before = 0;
                    }
                    s->chosen_bucket = static_cast<uint32_t>(found);
                    s->bucket_before = before;
                }
                __syncthreads();
                id_prefix |= s->chosen_bucket << shift;
                kth -= s->bucket_before;
            }
            topk_cutoff_id = id_prefix;
        }
    }

    /* Top-p stage: weighted radix select of the boundary weight key over the
     * top-k eligible set. Keeping key >= pivot retains all boundary ties. */
    int top_p_keep_all = 1;
    uint32_t top_p_pivot_key = 0u;
    if (top_p < 1.0f) {
        float local_eligible = 0.0f;
        for (uint64_t base = 0; base < vocab; base += threads) {
            const uint64_t i = base + tid;
            if (i < vocab) {
                const float weight = weights[i];
                if (topk_keeps(i, weight, topk_active, topk_pivot_key,
                               topk_cutoff_id)) {
                    local_eligible += weight;
                }
            }
        }
        const float eligible_sum = block_reduce_sum_f32(
            local_eligible, tid, threads, s->reduce_f);
        const float target = top_p * eligible_sum;
        if (!(eligible_sum > 0.0f && isfinite(eligible_sum))) {
            top_p_keep_all = 1;
        } else if (!(target > 0.0f)) {
            top_p_keep_all = 0;
            float local_best = -INFINITY;
            for (uint64_t base = 0; base < vocab; base += threads) {
                const uint64_t i = base + tid;
                if (i < vocab) {
                    const float weight = weights[i];
                    if (topk_keeps(i, weight, topk_active, topk_pivot_key,
                                   topk_cutoff_id)) {
                        local_best = fmaxf(local_best, weight);
                    }
                }
            }
            const float best_weight = block_reduce_max_f32(
                local_best, tid, threads, s->reduce_f);
            top_p_pivot_key = float_to_ordered(best_weight);
        } else if (target >= eligible_sum) {
            top_p_keep_all = 1;
        } else {
            top_p_keep_all = 0;
            float remaining_target = target;
            uint32_t key_prefix = 0u;
            for (int pass = 0; pass < 4; ++pass) {
                const unsigned shift =
                    24u - static_cast<unsigned>(pass) * 8u;
                uint32_t match_mask = 0u;
                if (pass > 0) {
                    match_mask = 0xFFFFFFFFu << (shift + 8u);
                }
                float* warp_flat = &s->warp_hist[0][0];
                for (unsigned index = tid; index < kSampleWarps * 256u;
                     index += threads) {
                    warp_flat[index] = 0.0f;
                }
                __syncthreads();
                for (uint64_t base = 0; base < vocab; base += threads) {
                    const uint64_t i = base + tid;
                    bool valid = false;
                    uint32_t bucket = 0u;
                    float weight = 0.0f;
                    if (i < vocab) {
                        weight = weights[i];
                        if (topk_keeps(i, weight, topk_active, topk_pivot_key,
                                       topk_cutoff_id)) {
                            const uint32_t key = float_to_ordered(weight);
                            if (pass == 0 ||
                                (key & match_mask) == key_prefix) {
                                bucket = (key >> shift) & 0xFFu;
                                valid = true;
                            }
                        }
                    }
                    warp_hist_add(&s->warp_hist[warp][0], bucket, weight,
                                  valid, lane);
                }
                __syncthreads();
                for (unsigned bucket = tid; bucket < 256u;
                     bucket += threads) {
                    float total = 0.0f;
                    for (unsigned source_warp = 0;
                         source_warp < kSampleWarps; ++source_warp) {
                        total += s->warp_hist[source_warp][bucket];
                    }
                    s->whist[bucket] = total;
                }
                __syncthreads();
                if (tid == 0u) {
                    float running = 0.0f;
                    float before = 0.0f;
                    int found = -1;
                    for (int bucket = 255; bucket >= 0; --bucket) {
                        before = running;
                        running += s->whist[bucket];
                        if (running >= remaining_target) {
                            found = bucket;
                            break;
                        }
                    }
                    if (found < 0) {
                        found = 0;
                    }
                    s->chosen_bucket = static_cast<uint32_t>(found);
                    s->whist_before = before;
                }
                __syncthreads();
                const uint32_t bucket = s->chosen_bucket;
                remaining_target -= s->whist_before;
                key_prefix |= bucket << shift;
            }
            top_p_pivot_key = key_prefix;
        }
    }

    /* Inverse-CDF draw over kept tokens in ascending token-ID order. Each
     * thread sums one contiguous segment; thread 0 prefixes the segments and
     * scans only the segment containing the threshold. */
    const uint64_t threads_u = static_cast<uint64_t>(threads);
    const uint64_t segment_start =
        (vocab * static_cast<uint64_t>(tid)) / threads_u;
    const uint64_t segment_end =
        (vocab * static_cast<uint64_t>(tid + 1u)) / threads_u;
    double local_kept = 0.0;
    uint32_t local_last = kInvalidToken;
    for (uint64_t i = segment_start; i < segment_end; ++i) {
        const float weight = weights[i];
        if (final_keeps(i, weight, topk_active, topk_pivot_key,
                        topk_cutoff_id, top_p_keep_all, top_p_pivot_key)) {
            local_kept += static_cast<double>(weight);
            local_last = static_cast<uint32_t>(i);
        }
    }
    s->u.seg.seg_end[tid] = local_kept;
    s->u.seg.seg_last[tid] = local_last;
    /* Store per-segment end offsets in a second reduction pass by thread 0
     * after exchanging the local sums through the workspace-free array. */
    __syncthreads();
    if (tid == 0u) {
        double running = 0.0;
        uint32_t fallback = 0u;
        bool any_kept = false;
        for (unsigned segment = 0; segment < threads; ++segment) {
            running += s->u.seg.seg_end[segment];
            s->u.seg.seg_end[segment] = running;
            if (s->u.seg.seg_last[segment] != kInvalidToken) {
                fallback = s->u.seg.seg_last[segment];
                any_kept = true;
            }
        }
        const uint64_t random_bits = splitmix64(seed);
        const double uniform =
            static_cast<double>(random_bits >> 11) / 9007199254740992.0;
        const double threshold = uniform * running;
        s->threshold = threshold;
        int target_segment = -1;
        if (running > 0.0 && isfinite(running)) {
            for (unsigned segment = 0; segment < threads; ++segment) {
                if (s->u.seg.seg_end[segment] > threshold) {
                    target_segment = static_cast<int>(segment);
                    break;
                }
            }
        }
        s->target_seg = target_segment;
        s->chosen = (any_kept && running > 0.0 && isfinite(running))
                        ? fallback
                        : 0u;
    }
    __syncthreads();
    if (tid == 0u) {
        const int target_segment = s->target_seg;
        if (target_segment >= 0) {
            const unsigned segment = static_cast<unsigned>(target_segment);
            const uint64_t start =
                (vocab * static_cast<uint64_t>(segment)) / threads_u;
            const uint64_t end =
                (vocab * static_cast<uint64_t>(segment + 1u)) / threads_u;
            double prefix = segment == 0u
                                ? 0.0
                                : s->u.seg.seg_end[segment - 1u];
            const double threshold = s->threshold;
            uint32_t chosen = s->chosen;
            for (uint64_t i = start; i < end; ++i) {
                const float weight = weights[i];
                if (!final_keeps(i, weight, topk_active, topk_pivot_key,
                                 topk_cutoff_id, top_p_keep_all,
                                 top_p_pivot_key)) {
                    continue;
                }
                prefix += static_cast<double>(weight);
                if (prefix > threshold) {
                    chosen = static_cast<uint32_t>(i);
                    break;
                }
            }
            s->chosen = chosen;
        }
    }
    return s->chosen;
}

template <typename T>
__global__ void sample_kernel(const T* __restrict__ logits,
                              uint32_t* __restrict__ out_tokens,
                              uint64_t rows,
                              uint64_t vocab,
                              const float* __restrict__ temperatures,
                              const float* __restrict__ top_p,
                              const uint32_t* __restrict__ top_k,
                              const uint64_t* __restrict__ seeds,
                              const float* __restrict__ min_p,
                              float* __restrict__ weights) {
    __shared__ SampleShared shared;
    const unsigned tid = threadIdx.x;
    const uint64_t row_stride = static_cast<uint64_t>(gridDim.x);
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x); row < rows;
         row += row_stride) {
        const size_t offset =
            static_cast<size_t>(row) * static_cast<size_t>(vocab);
        const uint32_t token = sample_row_block<T>(
            logits + offset, vocab, temperatures[row], top_p[row],
            top_k[row], min_p[row], seeds[row], weights + offset, &shared);
        if (tid == 0u) {
            out_tokens[row] = token;
        }
        __syncthreads();
    }
}

}  // namespace

KestrelStatus launch_sample(const void* logits,
                           uint32_t* out_tokens,
                           uint32_t dtype,
                           uint64_t rows,
                           uint64_t vocab,
                           const float* d_temperatures,
                           const float* d_top_p,
                           const uint32_t* d_top_k,
                           const uint64_t* d_seeds,
                           const float* d_min_p,
                           float* d_weights,
                           cudaStream_t stream) {
    if (rows == 0) {
        return KESTREL_OK;
    }
    if (d_temperatures == nullptr || d_top_p == nullptr ||
        d_top_k == nullptr || d_seeds == nullptr || d_min_p == nullptr ||
        d_weights == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    const unsigned blocks =
        rows > 65535 ? 65535u : static_cast<unsigned>(rows);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            sample_kernel<float><<<blocks, kSampleBlockThreads, 0, stream>>>(
                static_cast<const float*>(logits), out_tokens, rows, vocab,
                d_temperatures, d_top_p, d_top_k, d_seeds, d_min_p,
                d_weights);
            break;
        case KESTREL_DTYPE_F16:
            sample_kernel<__half><<<blocks, kSampleBlockThreads, 0, stream>>>(
                static_cast<const __half*>(logits), out_tokens, rows, vocab,
                d_temperatures, d_top_p, d_top_k, d_seeds, d_min_p,
                d_weights);
            break;
        case KESTREL_DTYPE_BF16:
            sample_kernel<__nv_bfloat16>
                <<<blocks, kSampleBlockThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(logits), out_tokens,
                    rows, vocab, d_temperatures, d_top_p, d_top_k, d_seeds,
                    d_min_p, d_weights);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia