#include "kernels_vision.h"

#include "kernels.h"
#include "kernels_common.cuh"

#include <cmath>
#include <cstdint>

namespace kestrel_nvidia {

namespace {

struct VisionPatchifyParams {
    const uint8_t* src;
    void* dst;
    uint64_t num_patches;
    uint64_t patch_dim;
    uint64_t patch_size;
    uint64_t temporal;
    uint64_t pixels_per_patch;
    uint64_t pp;
    float mean[3];
    float std[3];
    uint32_t flags;
};

template <typename T>
__global__ void vision_patchify_kernel(VisionPatchifyParams p) {
    const uint64_t total = p.num_patches * p.pixels_per_patch;
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    const bool channel_first =
        (p.flags & KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST) != 0u;
    const bool temporal_inner =
        (p.flags & KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER) != 0u;
    T* dst = static_cast<T*>(p.dst);
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t patch = index / p.pixels_per_patch;
        const uint64_t pixel = index - patch * p.pixels_per_patch;
        const uint64_t t = pixel / p.pp;
        const uint64_t spatial = pixel - t * p.pp;
        const uint8_t* src_pixel = p.src + patch * p.patch_dim + pixel * 3;
        const uint64_t pixel_slot =
            temporal_inner ? (spatial * p.temporal + t) : pixel;
        const uint64_t base = patch * p.patch_dim;
        for (uint64_t c = 0; c < 3; ++c) {
            const float value =
                (static_cast<float>(src_pixel[c]) / 255.0f - p.mean[c]) /
                p.std[c];
            const uint64_t offset =
                channel_first ? (c * p.pixels_per_patch + pixel_slot)
                              : (pixel_slot * 3 + c);
            store_float(dst + base + offset, value);
        }
    }
}

template <typename T>
__global__ void vision_layernorm_kernel(const T* __restrict__ input,
                                        const T* __restrict__ weight,
                                        const T* __restrict__ bias,
                                        T* __restrict__ out,
                                        uint64_t rows,
                                        uint64_t cols,
                                        float eps) {
    __shared__ float shared[32];
    const unsigned tid = threadIdx.x;
    const float cols_f = static_cast<float>(cols);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t base = row * cols;
        float local = 0.0f;
        for (uint64_t col = tid; col < cols; col += blockDim.x) {
            local += to_float(input[base + col]);
        }
        const float sum = block_reduce_sum_f32(local, tid, blockDim.x, shared);
        const float mean = sum / cols_f;
        local = 0.0f;
        for (uint64_t col = tid; col < cols; col += blockDim.x) {
            const float diff = to_float(input[base + col]) - mean;
            local = fmaf(diff, diff, local);
        }
        const float var_sum =
            block_reduce_sum_f32(local, tid, blockDim.x, shared);
        const float inv = 1.0f / sqrtf(var_sum / cols_f + eps);
        for (uint64_t col = tid; col < cols; col += blockDim.x) {
            const float x = to_float(input[base + col]);
            const float g = to_float(weight[col]);
            const float b = bias != nullptr ? to_float(bias[col]) : 0.0f;
            store_float(out + base + col, fmaf((x - mean) * inv, g, b));
        }
    }
}

template <typename T>
__global__ void vision_gelu_kernel(const T* __restrict__ input,
                                   T* __restrict__ out,
                                   uint64_t count,
                                   uint32_t flags) {
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    const bool tanh_approx = (flags & KESTREL_VISION_GELU_FLAG_TANH) != 0u;
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        const float x = to_float(input[index]);
        float y;
        if (tanh_approx) {
            const float inner = 0.7978845608028654f *
                                (x + 0.044715f * x * x * x);
            y = 0.5f * x * (1.0f + tanhf(inner));
        } else {
            y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
        }
        store_float(out + index, y);
    }
}

struct VisionRopeParams {
    void* q;
    void* k;
    const float* cos_table;
    const float* sin_table;
    uint64_t tokens;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t half_dim;
    uint64_t head_dim;
    uint32_t flags;
};

template <typename T>
__global__ void vision_rope_2d_kernel(VisionRopeParams p) {
    const uint64_t q_pairs = p.tokens * p.num_q_heads * p.half_dim;
    const uint64_t k_pairs = p.tokens * p.num_kv_heads * p.half_dim;
    const uint64_t total = q_pairs + k_pairs;
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    const bool neox = (p.flags & KESTREL_VISION_ROPE_FLAG_NEOX) != 0u;
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const bool is_q = index < q_pairs;
        const uint64_t local = is_q ? index : (index - q_pairs);
        const uint64_t heads = is_q ? p.num_q_heads : p.num_kv_heads;
        const uint64_t per_token = heads * p.half_dim;
        const uint64_t token = local / per_token;
        const uint64_t rem = local - token * per_token;
        const uint64_t head = rem / p.half_dim;
        const uint64_t pair = rem - head * p.half_dim;
        const float c = p.cos_table[token * p.half_dim + pair];
        const float s = p.sin_table[token * p.half_dim + pair];
        T* data = static_cast<T*>(is_q ? p.q : p.k);
        const uint64_t base = (token * heads + head) * p.head_dim;
        const uint64_t off0 = base + (neox ? pair : pair * 2);
        const uint64_t off1 = base + (neox ? pair + p.half_dim : pair * 2 + 1);
        const float x0 = to_float(data[off0]);
        const float x1 = to_float(data[off1]);
        store_float(data + off0, fmaf(x0, c, -x1 * s));
        store_float(data + off1, fmaf(x1, c, x0 * s));
    }
}

struct VisionSdpaParams {
    const void* q;
    const void* k;
    const void* v;
    void* out;
    const int32_t* cu_seqlens;
    uint64_t total_tokens;
    uint64_t num_seqs;
    uint64_t num_q_heads;
    uint64_t num_kv_heads;
    uint64_t group;
    uint64_t head_dim;
    float softmax_scale;
    uint32_t causal;
};

__device__ uint64_t vision_find_sequence(const int32_t* cu_seqlens,
                                         uint64_t num_seqs,
                                         uint64_t token) {
    uint64_t lo = 0;
    uint64_t hi = num_seqs;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1);
        if (static_cast<uint64_t>(cu_seqlens[mid + 1]) <= token) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <typename T>
__global__ void vision_varlen_sdpa_kernel(VisionSdpaParams p) {
    extern __shared__ float smem[];
    float* reduce = smem;
    float* q_cache = smem + 32;
    float* acc = q_cache + p.head_dim;
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    const uint64_t total_tasks = p.total_tokens * p.num_q_heads;
    for (uint64_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const uint64_t token = task / p.num_q_heads;
        const uint64_t head = task - token * p.num_q_heads;
        const uint64_t seq = vision_find_sequence(p.cu_seqlens, p.num_seqs, token);
        const uint64_t seq_start = static_cast<uint64_t>(p.cu_seqlens[seq]);
        const uint64_t seq_end = static_cast<uint64_t>(p.cu_seqlens[seq + 1]);
        const uint64_t visible_end = p.causal != 0u ? token + 1 : seq_end;
        const uint64_t kv_head = head / p.group;
        const T* q_row = static_cast<const T*>(p.q) +
                         (token * p.num_q_heads + head) * p.head_dim;
        for (uint64_t d = tid; d < p.head_dim; d += threads) {
            q_cache[d] = to_float(q_row[d]);
            acc[d] = 0.0f;
        }
        __syncthreads();
        float max_score = -INFINITY;
        float sum = 0.0f;
        for (uint64_t key = seq_start; key < visible_end; ++key) {
            const T* k_row = static_cast<const T*>(p.k) +
                             (key * p.num_kv_heads + kv_head) * p.head_dim;
            float dot = 0.0f;
            for (uint64_t d = tid; d < p.head_dim; d += threads) {
                dot = fmaf(q_cache[d], to_float(k_row[d]), dot);
            }
            const float score =
                block_reduce_sum_f32(dot, tid, threads, reduce) *
                p.softmax_scale;
            const float new_max = fmaxf(max_score, score);
            const float alpha =
                (max_score == -INFINITY) ? 0.0f : expf(max_score - new_max);
            const float beta = expf(score - new_max);
            sum = sum * alpha + beta;
            max_score = new_max;
            const T* v_row = static_cast<const T*>(p.v) +
                             (key * p.num_kv_heads + kv_head) * p.head_dim;
            for (uint64_t d = tid; d < p.head_dim; d += threads) {
                acc[d] = fmaf(acc[d], alpha, beta * to_float(v_row[d]));
            }
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        T* out_row = static_cast<T*>(p.out) +
                     (token * p.num_q_heads + head) * p.head_dim;
        for (uint64_t d = tid; d < p.head_dim; d += threads) {
            store_float(out_row + d, acc[d] * inv_sum);
        }
        __syncthreads();
    }
}

struct VisionSpatialMergeParams {
    const void* input;
    void* output;
    const int32_t* grid_hw;
    const int32_t* cu_seqlens;
    uint64_t num_images;
    uint64_t total_merged;
    uint64_t hidden;
    uint64_t merge;
    uint32_t pixel_shuffle;
};

template <typename T>
__global__ void vision_spatial_merge_kernel(VisionSpatialMergeParams p) {
    __shared__ uint64_t s_img_start;
    __shared__ uint64_t s_grid_w;
    __shared__ uint64_t s_bh;
    __shared__ uint64_t s_bw;
    const unsigned tid = threadIdx.x;
    const uint64_t m = p.merge;
    const uint64_t m2 = m * m;
    const uint64_t out_width = p.hidden * m2;
    const T* src = static_cast<const T*>(p.input);
    for (uint64_t merged_row = blockIdx.x; merged_row < p.total_merged;
         merged_row += gridDim.x) {
        if (tid == 0) {
            uint64_t remaining = merged_row;
            for (uint64_t img = 0; img < p.num_images; ++img) {
                const uint64_t gh =
                    static_cast<uint64_t>(p.grid_hw[img * 2]);
                const uint64_t gw =
                    static_cast<uint64_t>(p.grid_hw[img * 2 + 1]);
                const uint64_t merged_w = gw / m;
                const uint64_t image_merged = (gh / m) * merged_w;
                if (remaining < image_merged) {
                    const uint64_t bh = remaining / merged_w;
                    const uint64_t bw = remaining - bh * merged_w;
                    s_img_start = static_cast<uint64_t>(p.cu_seqlens[img]);
                    s_grid_w = gw;
                    s_bh = bh;
                    s_bw = bw;
                    break;
                }
                remaining -= image_merged;
            }
        }
        __syncthreads();
        const uint64_t img_start = s_img_start;
        const uint64_t grid_w = s_grid_w;
        const uint64_t bh = s_bh;
        const uint64_t bw = s_bw;
        T* dst = static_cast<T*>(p.output) + merged_row * out_width;
        for (uint64_t index = tid; index < out_width; index += blockDim.x) {
            uint64_t sub = 0;
            uint64_t channel = 0;
            if (p.pixel_shuffle != 0u) {
                channel = index / m2;
                sub = index - channel * m2;
            } else {
                sub = index / p.hidden;
                channel = index - sub * p.hidden;
            }
            const uint64_t mh = sub / m;
            const uint64_t mw = sub - mh * m;
            const uint64_t src_patch =
                img_start + (bh * m + mh) * grid_w + (bw * m + mw);
            dst[index] = src[src_patch * p.hidden + channel];
        }
        __syncthreads();
    }
}

struct VisionGatherParams {
    const void* src;
    const int32_t* indices;
    void* dst;
    uint64_t out_rows;
    uint64_t cols;
    uint32_t zero_negative;
};

template <typename T>
__global__ void vision_row_gather_kernel(VisionGatherParams p) {
    const uint64_t total = p.out_rows * p.cols;
    const uint64_t stride =
        static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    const T* src = static_cast<const T*>(p.src);
    T* dst = static_cast<T*>(p.dst);
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t row = index / p.cols;
        const uint64_t col = index - row * p.cols;
        const int32_t source_row = p.indices[row];
        if (source_row < 0) {
            if (p.zero_negative != 0u) {
                store_float(dst + index, 0.0f);
            }
        } else {
            dst[index] = src[static_cast<uint64_t>(source_row) * p.cols + col];
        }
    }
}

template <typename T>
__global__ void vision_scatter_embed_kernel(const T* __restrict__ src,
                                            const int32_t* __restrict__ positions,
                                            T* __restrict__ dst,
                                            uint64_t count,
                                            uint64_t tokens,
                                            uint64_t hidden) {
    __shared__ long long best_rows[256];
    const unsigned tid = threadIdx.x;
    const unsigned threads = blockDim.x;
    for (uint64_t token = blockIdx.x; token < tokens; token += gridDim.x) {
        long long local_best = -1;
        for (uint64_t row = tid; row < count; row += threads) {
            const int32_t position = positions[row];
            if (position >= 0 &&
                static_cast<uint64_t>(position) == token &&
                static_cast<long long>(row) > local_best) {
                local_best = static_cast<long long>(row);
            }
        }
        best_rows[tid] = local_best;
        __syncthreads();
        if (tid == 0) {
            long long best = -1;
            for (unsigned index = 0; index < threads; ++index) {
                if (best_rows[index] > best) {
                    best = best_rows[index];
                }
            }
            best_rows[0] = best;
        }
        __syncthreads();
        const long long best = best_rows[0];
        if (best >= 0) {
            const T* source =
                src + static_cast<uint64_t>(best) * hidden;
            T* target = dst + token * hidden;
            for (uint64_t col = tid; col < hidden; col += threads) {
                target[col] = source[col];
            }
        }
        __syncthreads();
    }
}

}  // namespace

KestrelStatus launch_vision_normalize_patchify(uint32_t dtype,
                                              const uint8_t* src,
                                              void* dst,
                                              uint64_t num_patches,
                                              uint64_t patch_dim,
                                              uint64_t patch_size,
                                              uint64_t temporal_patch_size,
                                              float mean0,
                                              float mean1,
                                              float mean2,
                                              float std0,
                                              float std1,
                                              float std2,
                                              uint32_t flags,
                                              cudaStream_t stream) {
    if (num_patches == 0) {
        return KESTREL_OK;
    }
    VisionPatchifyParams p{};
    p.src = src;
    p.dst = dst;
    p.num_patches = num_patches;
    p.patch_dim = patch_dim;
    p.patch_size = patch_size;
    p.temporal = temporal_patch_size;
    p.pp = patch_size * patch_size;
    p.pixels_per_patch = p.pp * temporal_patch_size;
    p.mean[0] = mean0;
    p.mean[1] = mean1;
    p.mean[2] = mean2;
    p.std[0] = std0;
    p.std[1] = std1;
    p.std[2] = std2;
    p.flags = flags;
    const uint64_t total = num_patches * p.pixels_per_patch;
    const unsigned blocks =
        grid_stride_blocks(static_cast<size_t>(total));
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_patchify_kernel<float><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            vision_patchify_kernel<__half><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            vision_patchify_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_vision_layernorm(uint32_t dtype,
                                     const void* input,
                                     const void* weight,
                                     const void* bias,
                                     void* out,
                                     uint64_t rows,
                                     uint64_t cols,
                                     float eps,
                                     cudaStream_t stream) {
    if (rows == 0) {
        return KESTREL_OK;
    }
    const unsigned blocks =
        rows > 65535ull ? 65535u : static_cast<unsigned>(rows);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_layernorm_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(input),
                static_cast<const float*>(weight),
                static_cast<const float*>(bias),
                static_cast<float*>(out), rows, cols, eps);
            break;
        case KESTREL_DTYPE_F16:
            vision_layernorm_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(input),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<__half*>(out), rows, cols, eps);
            break;
        case KESTREL_DTYPE_BF16:
            vision_layernorm_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(input),
                    static_cast<const __nv_bfloat16*>(weight),
                    static_cast<const __nv_bfloat16*>(bias),
                    static_cast<__nv_bfloat16*>(out), rows, cols, eps);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_vision_gelu(uint32_t dtype,
                                const void* input,
                                void* out,
                                uint64_t count,
                                uint32_t flags,
                                cudaStream_t stream) {
    if (count == 0) {
        return KESTREL_OK;
    }
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(count));
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_gelu_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(input), static_cast<float*>(out),
                count, flags);
            break;
        case KESTREL_DTYPE_F16:
            vision_gelu_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(input), static_cast<__half*>(out),
                count, flags);
            break;
        case KESTREL_DTYPE_BF16:
            vision_gelu_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(input),
                static_cast<__nv_bfloat16*>(out), count, flags);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_vision_rope_2d(uint32_t dtype,
                                   void* q,
                                   void* k,
                                   const float* cos_table,
                                   const float* sin_table,
                                   uint64_t tokens,
                                   uint64_t num_q_heads,
                                   uint64_t num_kv_heads,
                                   uint64_t head_dim,
                                   uint32_t flags,
                                   cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    VisionRopeParams p{};
    p.q = q;
    p.k = k;
    p.cos_table = cos_table;
    p.sin_table = sin_table;
    p.tokens = tokens;
    p.num_q_heads = num_q_heads;
    p.num_kv_heads = num_kv_heads;
    p.half_dim = head_dim / 2;
    p.head_dim = head_dim;
    p.flags = flags;
    const uint64_t pairs =
        tokens * (num_q_heads + num_kv_heads) * p.half_dim;
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(pairs));
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_rope_2d_kernel<float><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            vision_rope_2d_kernel<__half><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            vision_rope_2d_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_vision_varlen_sdpa(uint32_t dtype,
                                       const void* q,
                                       const void* k,
                                       const void* v,
                                       void* out,
                                       const int32_t* cu_seqlens,
                                       uint64_t total_tokens,
                                       uint64_t num_seqs,
                                       uint64_t num_q_heads,
                                       uint64_t num_kv_heads,
                                       uint64_t head_dim,
                                       float softmax_scale,
                                       uint32_t flags,
                                       cudaStream_t stream) {
    if (total_tokens == 0) {
        return KESTREL_OK;
    }
    VisionSdpaParams p{};
    p.q = q;
    p.k = k;
    p.v = v;
    p.out = out;
    p.cu_seqlens = cu_seqlens;
    p.total_tokens = total_tokens;
    p.num_seqs = num_seqs;
    p.num_q_heads = num_q_heads;
    p.num_kv_heads = num_kv_heads;
    p.group = num_q_heads / num_kv_heads;
    p.head_dim = head_dim;
    p.softmax_scale = softmax_scale;
    p.causal = (flags & KESTREL_VISION_SDPA_FLAG_CAUSAL) != 0u ? 1u : 0u;
    const size_t shared_bytes =
        static_cast<size_t>(32u + 2u * head_dim) * sizeof(float);
    const uint64_t tasks = total_tokens * num_q_heads;
    const unsigned blocks =
        tasks > 65535ull ? 65535u : static_cast<unsigned>(tasks);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_varlen_sdpa_kernel<float>
                <<<blocks, 128, shared_bytes, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            vision_varlen_sdpa_kernel<__half>
                <<<blocks, 128, shared_bytes, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            vision_varlen_sdpa_kernel<__nv_bfloat16>
                <<<blocks, 128, shared_bytes, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_vision_spatial_merge(uint32_t dtype,
                                         const void* input,
                                         void* output,
                                         const int32_t* grid_hw,
                                         const int32_t* cu_seqlens,
                                         uint64_t num_images,
                                         uint64_t total_merged,
                                         uint64_t hidden_size,
                                         uint64_t merge_size,
                                         uint32_t flags,
                                         cudaStream_t stream) {
    if (total_merged == 0) {
        return KESTREL_OK;
    }
    VisionSpatialMergeParams p{};
    p.input = input;
    p.output = output;
    p.grid_hw = grid_hw;
    p.cu_seqlens = cu_seqlens;
    p.num_images = num_images;
    p.total_merged = total_merged;
    p.hidden = hidden_size;
    p.merge = merge_size;
    p.pixel_shuffle =
        (flags & KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE) != 0u ? 1u
                                                                      : 0u;
    const unsigned blocks = total_merged > 65535ull
                                ? 65535u
                                : static_cast<unsigned>(total_merged);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_spatial_merge_kernel<float><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            vision_spatial_merge_kernel<__half><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            vision_spatial_merge_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_vision_row_gather(uint32_t dtype,
                                      const void* src,
                                      const int32_t* indices,
                                      void* dst,
                                      uint64_t out_rows,
                                      uint64_t cols,
                                      uint32_t flags,
                                      cudaStream_t stream) {
    if (out_rows == 0) {
        return KESTREL_OK;
    }
    VisionGatherParams p{};
    p.src = src;
    p.indices = indices;
    p.dst = dst;
    p.out_rows = out_rows;
    p.cols = cols;
    p.zero_negative =
        (flags & KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE) != 0u ? 1u : 0u;
    const uint64_t total = out_rows * cols;
    const unsigned blocks = grid_stride_blocks(static_cast<size_t>(total));
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_row_gather_kernel<float><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_F16:
            vision_row_gather_kernel<__half><<<blocks, 256, 0, stream>>>(p);
            break;
        case KESTREL_DTYPE_BF16:
            vision_row_gather_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(p);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

KestrelStatus launch_vision_scatter_embed(uint32_t dtype,
                                         const void* src,
                                         const int32_t* positions,
                                         void* dst,
                                         uint64_t count,
                                         uint64_t tokens,
                                         uint64_t hidden_size,
                                         cudaStream_t stream) {
    if (count == 0 || tokens == 0) {
        return KESTREL_OK;
    }
    const unsigned blocks =
        tokens > 65535ull ? 65535u : static_cast<unsigned>(tokens);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            vision_scatter_embed_kernel<float><<<blocks, 256, 0, stream>>>(
                static_cast<const float*>(src), positions,
                static_cast<float*>(dst), count, tokens, hidden_size);
            break;
        case KESTREL_DTYPE_F16:
            vision_scatter_embed_kernel<__half><<<blocks, 256, 0, stream>>>(
                static_cast<const __half*>(src), positions,
                static_cast<__half*>(dst), count, tokens, hidden_size);
            break;
        case KESTREL_DTYPE_BF16:
            vision_scatter_embed_kernel<__nv_bfloat16>
                <<<blocks, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(src), positions,
                    static_cast<__nv_bfloat16*>(dst), count, tokens,
                    hidden_size);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia