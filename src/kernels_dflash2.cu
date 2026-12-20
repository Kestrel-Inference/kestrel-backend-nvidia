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

constexpr int kDflash2AttentionWarps = 8;
constexpr int kDflash2AttentionAccChunks = 32;

__device__ __forceinline__ float attention_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

template <typename T>
__global__ void dflash2_attention_kernel(Dflash2AttentionParams p) {
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const T* q = static_cast<const T*>(p.q);
    const T* k_cache = static_cast<const T*>(p.k_cache);
    const T* v_cache = static_cast<const T*>(p.v_cache);
    T* out = static_cast<T*>(p.out);
    const uint64_t total_pairs = p.tokens * p.q_heads;
    const uint64_t grid_warps =
        static_cast<uint64_t>(gridDim.x) * kDflash2AttentionWarps;
    for (uint64_t pair =
             static_cast<uint64_t>(blockIdx.x) * kDflash2AttentionWarps + warp;
         pair < total_pairs; pair += grid_warps) {
        const uint64_t row = pair / p.q_heads;
        const uint64_t head = pair % p.q_heads;
        const uint64_t group = p.q_heads / p.kv_heads;
        const uint64_t kvh = head / group;
        const uint64_t d = p.head_dim;
        const uint64_t out_base = pair * d;
        const uint64_t position = static_cast<uint64_t>(p.positions[row]);
        const uint64_t start =
            position > p.window_left ? position - p.window_left : 0;
        const uint64_t count = position - start + 1;
        float max_score = -INFINITY;
        float sum = 0.0f;
        float acc[kDflash2AttentionAccChunks];
#pragma unroll
        for (int chunk = 0; chunk < kDflash2AttentionAccChunks; ++chunk) {
            acc[chunk] = 0.0f;
        }
        for (uint64_t offset = 0; offset < count; ++offset) {
            const uint64_t kpos = start + offset;
            const uint64_t slot = kpos % p.ring_size;
            const uint64_t kv_base = (slot * p.kv_heads + kvh) * d;
            float dot = 0.0f;
            for (uint64_t dim = lane; dim < d; dim += 32) {
                dot = fmaf(to_float(q[out_base + dim]),
                           to_float(k_cache[kv_base + dim]), dot);
            }
            const float score = attention_warp_sum(dot) * p.softmax_scale;
            const float new_max = fmaxf(max_score, score);
            const float alpha =
                (max_score == -INFINITY) ? 0.0f : expf(max_score - new_max);
            const float beta = expf(score - new_max);
            sum = sum * alpha + beta;
            int chunk = 0;
            for (uint64_t dim = lane; dim < d; dim += 32, ++chunk) {
                if (chunk < kDflash2AttentionAccChunks) {
                    const float v = to_float(v_cache[kv_base + dim]);
                    acc[chunk] = fmaf(acc[chunk], alpha, beta * v);
                }
            }
            max_score = new_max;
        }
        int chunk = 0;
        for (uint64_t dim = lane; dim < d; dim += 32, ++chunk) {
            if (chunk < kDflash2AttentionAccChunks) {
                const float value = (sum > 0.0f) ? (acc[chunk] / sum) : 0.0f;
                store_float(out + out_base + dim, value);
            }
        }
    }
}

struct TopkParams {
    const void* logits;
    uint32_t* out_indices;
    float* out_values;
    uint64_t rows;
    uint64_t vocab;
    uint64_t k;
};

template <typename T>
__global__ void topk_kernel(TopkParams p) {
    extern __shared__ unsigned char topk_smem[];
    const uint64_t words = (p.vocab + 31u) / 32u;
    uint32_t* bits = reinterpret_cast<uint32_t*>(topk_smem);
    float* red_val = reinterpret_cast<float*>(bits + words);
    uint32_t* red_idx = reinterpret_cast<uint32_t*>(red_val + blockDim.x);
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    const T* logits = static_cast<const T*>(p.logits);
    for (uint64_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
        for (uint64_t word = tid; word < words; word += threads) {
            bits[word] = 0u;
        }
        __syncthreads();
        const T* row_logits = logits + row * p.vocab;
        for (uint64_t pass = 0; pass < p.k; ++pass) {
            bool found = false;
            float best_value = -INFINITY;
            uint32_t best_index = 0u;
            for (uint64_t index = tid; index < p.vocab; index += threads) {
                if (((bits[index >> 5] >> (index & 31u)) & 1u) != 0u) {
                    continue;
                }
                float value = to_float(row_logits[index]);
                if (isnan(value)) {
                    value = -INFINITY;
                }
                if (!found || value > best_value ||
                    (value == best_value &&
                     static_cast<uint32_t>(index) < best_index)) {
                    found = true;
                    best_value = value;
                    best_index = static_cast<uint32_t>(index);
                }
            }
            red_val[tid] = found ? best_value : -INFINITY;
            red_idx[tid] = found ? best_index : 0xFFFFFFFFu;
            __syncthreads();
            for (unsigned stride = threads / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const float left_value = red_val[tid];
                    const uint32_t left_index = red_idx[tid];
                    const float right_value = red_val[tid + stride];
                    const uint32_t right_index = red_idx[tid + stride];
                    bool take_right = false;
                    if (left_index == 0xFFFFFFFFu &&
                        right_index != 0xFFFFFFFFu) {
                        take_right = true;
                    } else if (left_index != 0xFFFFFFFFu &&
                               right_index != 0xFFFFFFFFu) {
                        if (right_value > left_value ||
                            (right_value == left_value &&
                             right_index < left_index)) {
                            take_right = true;
                        }
                    }
                    if (take_right) {
                        red_val[tid] = right_value;
                        red_idx[tid] = right_index;
                    }
                }
                __syncthreads();
            }
            const uint32_t chosen = red_idx[0];
            const float chosen_value = red_val[0];
            if (tid == 0 && chosen != 0xFFFFFFFFu) {
                p.out_indices[row * p.k + pass] = chosen;
                if (p.out_values != nullptr) {
                    p.out_values[row * p.k + pass] = chosen_value;
                }
                bits[chosen >> 5] |= (1u << (chosen & 31u));
            }
            __syncthreads();
        }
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
    const T* hidden = static_cast<const T*>(p.hidden_proj);
    uint64_t previous = 0;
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
        for (uint64_t c = tid; c < p.topk; c += threads) {
            const uint32_t candidate = p.candidate_ids[row * p.topk + c];
            float sum = 0.0f;
            for (uint64_t r = 0; r < p.rank; ++r) {
                const float succ = weight_at(
                    p.successor_codebook, static_cast<uint64_t>(candidate), r,
                    p.rank);
                sum = fmaf(ctx[r], succ, sum);
            }
            scores[c] = p.unary_logits[row * p.topk + c] + sum;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t chosen = 0u;
            if (p.temperature <= 0.0f) {
                float best = scores[0];
                for (uint64_t c = 1; c < p.topk; ++c) {
                    if (scores[c] > best) {
                        best = scores[c];
                        chosen = static_cast<uint32_t>(c);
                    }
                }
                if (p.out_q != nullptr) {
                    for (uint64_t c = 0; c < p.topk; ++c) {
                        p.out_q[row * p.topk + c] =
                            (c == chosen) ? 1.0f : 0.0f;
                    }
                }
            } else {
                float max_scaled = scores[0] / p.temperature;
                for (uint64_t c = 1; c < p.topk; ++c) {
                    const float scaled = scores[c] / p.temperature;
                    if (scaled > max_scaled) {
                        max_scaled = scaled;
                    }
                }
                float sum = 0.0f;
                for (uint64_t c = 0; c < p.topk; ++c) {
                    const float weight =
                        expf(scores[c] / p.temperature - max_scaled);
                    probs[c] = weight;
                    sum += weight;
                }
                if (sum > 0.0f && isfinite(sum)) {
                    const float inv_sum = 1.0f / sum;
                    for (uint64_t c = 0; c < p.topk; ++c) {
                        probs[c] *= inv_sum;
                    }
                } else {
                    const float uniform = 1.0f / static_cast<float>(p.topk);
                    for (uint64_t c = 0; c < p.topk; ++c) {
                        probs[c] = uniform;
                    }
                }
                if (p.out_q != nullptr) {
                    for (uint64_t c = 0; c < p.topk; ++c) {
                        p.out_q[row * p.topk + c] = probs[c];
                    }
                }
                const float uniform = p.uniforms[row];
                float cumulative = 0.0f;
                chosen = static_cast<uint32_t>(p.topk - 1);
                for (uint64_t c = 0; c < p.topk; ++c) {
                    cumulative += probs[c];
                    if (uniform < cumulative) {
                        chosen = static_cast<uint32_t>(c);
                        break;
                    }
                }
            }
            p.out_proposals[row] = p.candidate_ids[row * p.topk + chosen];
            shared_prev[0] = chosen;
        }
        __syncthreads();
        previous = static_cast<uint64_t>(shared_prev[0]);
    }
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
    const uint64_t pairs = tokens * num_q_heads;
    uint64_t blocks = (pairs + kDflash2AttentionWarps - 1) / kDflash2AttentionWarps;
    if (blocks == 0) {
        blocks = 1;
    }
    if (blocks > 65535u) {
        blocks = 65535u;
    }
    const unsigned grid = static_cast<unsigned>(blocks);
    const unsigned threads =
        static_cast<unsigned>(kDflash2AttentionWarps * 32);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            dflash2_attention_kernel<float><<<grid, threads, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            dflash2_attention_kernel<__half><<<grid, threads, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            dflash2_attention_kernel<__nv_bfloat16>
                <<<grid, threads, 0, stream>>>(p);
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
    if (rows == 0) {
        return KESTREL_OK;
    }
    TopkParams p{};
    p.logits = logits;
    p.out_indices = out_indices;
    p.out_values = has_values != 0 ? out_values : nullptr;
    p.rows = rows;
    p.vocab = vocab;
    p.k = k;
    const uint64_t words = (vocab + 31u) / 32u;
    const size_t shared_bytes =
        static_cast<size_t>(words * sizeof(uint32_t)) +
        static_cast<size_t>(2u * 256u * sizeof(uint32_t));
    const size_t max_shared = current_device_max_dynamic_shared_bytes();
    if (shared_bytes > max_shared) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const unsigned blocks =
        rows > 65535u ? 65535u : static_cast<unsigned>(rows);
    static thread_local DynamicSharedKernelCache shared_cache{};
#define KESTREL_LAUNCH_TOPK(T)                                                \
    do {                                                                     \
        KestrelStatus shared_status = ensure_kernel_dynamic_shared(            \
            reinterpret_cast<const void*>(topk_kernel<T>), shared_bytes,      \
            max_shared, &shared_cache);                                      \
        if (shared_status != KESTREL_OK) {                                    \
            return shared_status;                                            \
        }                                                                    \
        topk_kernel<T><<<blocks, 256, shared_bytes, stream>>>(p);            \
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
        dflash2_selector_kernel<T><<<1, 256, shared_bytes, stream>>>(p);      \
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