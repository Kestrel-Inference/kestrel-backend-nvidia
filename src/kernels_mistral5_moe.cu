#include "mistral5_kernels.h"

#include "kernels_mistral5_common.cuh"

#include <cuda_runtime.h>

namespace kestrel_nvidia {

namespace {

__device__ __forceinline__ uint64_t m5_element_size(uint32_t dtype) {
    return dtype == KESTREL_DTYPE_F32 ? 4ull : 2ull;
}

__global__ void m5_latent_moe_kernel(uint32_t dtype,
                                     const void* ffn_input,
                                     const void* shortcut,
                                     WeightDesc gate_weight,
                                     const void* router_bias,
                                     bool has_router_bias,
                                     WeightDesc routed_down,
                                     const void* routed_norm_weight,
                                     WeightDesc routed_up,
                                     const WeightDesc* expert_w1,
                                     const WeightDesc* expert_w2,
                                     WeightDesc shared_w1,
                                     WeightDesc shared_w2,
                                     void* out,
                                     M5MoeScratch layout,
                                     float* scratch_workspace,
                                     uint64_t token_start,
                                     uint64_t chunk_tokens,
                                     uint64_t experts,
                                     uint64_t top_k,
                                     uint64_t hidden,
                                     uint64_t latent,
                                     uint64_t expert_hidden,
                                     uint64_t shared_hidden,
                                     float routed_scale,
                                     float clamp_scale,
                                     float eps,
                                     bool bias_on_logits) {
    const uint64_t local_token = blockIdx.x;
    if (local_token >= chunk_tokens) {
        return;
    }
    const uint64_t token = token_start + local_token;
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    float* s = scratch_workspace + local_token * layout.total;
    float* logits = s + layout.logits;
    float* keys = s + layout.keys;
    float* scores = s + layout.scores;
    float* heap_values = s + layout.heap_values;
    int32_t* heap_ids = reinterpret_cast<int32_t*>(s + layout.heap_ids);
    int32_t* selected = reinterpret_cast<int32_t*>(s + layout.selected);
    float* route_weights = s + layout.weights;
    float* latent_buf = s + layout.latent;
    float* acc = s + layout.acc;
    float* mid = s + layout.mid;
    float* normed = s + layout.normed;
    float* routed_out = s + layout.routed_out;
    __shared__ double reduce_shared[32];

    const uint64_t element_size = m5_element_size(dtype);
    const uint64_t token_row_bytes = token * hidden * element_size;
    const void* shortcut_row =
        static_cast<const uint8_t*>(shortcut) + token_row_bytes;
    const void* ffn_row =
        static_cast<const uint8_t*>(ffn_input) + token_row_bytes;

    /* Router logits, sigmoid scores and biased selection keys. */
    for (uint64_t expert = tid; expert < experts; expert += block_threads) {
        logits[expert] = m5_dot_weight_row_view(
            gate_weight, expert, hidden, shortcut_row, dtype);
    }
    __syncthreads();
    for (uint64_t expert = tid; expert < experts; expert += block_threads) {
        const float logit = logits[expert];
        const float score = m5_sigmoid_f32(logit);
        scores[expert] = score;
        float key = bias_on_logits ? logit : score;
        if (has_router_bias) {
            key += m5_load_f32(KESTREL_DTYPE_F32, router_bias, expert);
        }
        keys[expert] = key;
    }
    __syncthreads();

    if (tid == 0) {
        M5TopKHeap heap{heap_values, heap_ids, 0u,
                        static_cast<uint32_t>(top_k)};
        for (uint64_t expert = 0; expert < experts; ++expert) {
            m5_heap_push(&heap, keys[expert], static_cast<int32_t>(expert));
        }
        const uint32_t count = heap.size;
        for (uint32_t rank = count; rank > 0u; --rank) {
            selected[rank - 1u] = m5_heap_pop_worst(&heap);
        }
        double score_sum = 0.0;
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            score_sum += static_cast<double>(scores[selected[rank]]);
        }
        if (score_sum > 0.0) {
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                route_weights[rank] = static_cast<float>(
                    (static_cast<double>(scores[selected[rank]]) / score_sum) *
                    static_cast<double>(routed_scale));
            }
        } else {
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                route_weights[rank] = 0.0f;
            }
        }
    }
    __syncthreads();

    /* Latent down projection. */
    for (uint64_t l = tid; l < latent; l += block_threads) {
        latent_buf[l] = m5_dot_weight_row_view(
            routed_down, l, hidden, shortcut_row, dtype);
        acc[l] = 0.0f;
    }
    __syncthreads();

    /* Routed experts in selection order. */
    for (uint64_t rank = 0; rank < top_k; ++rank) {
        const int32_t expert = selected[rank];
        const WeightDesc w1 = expert_w1[expert];
        const WeightDesc w2 = expert_w2[expert];
        for (uint64_t i = tid; i < expert_hidden; i += block_threads) {
            const float h = m5_dot_weight_row_view(
                w1, i, latent, latent_buf, KESTREL_DTYPE_F32);
            mid[i] = m5_clamped_relu2_f32(h, clamp_scale);
        }
        __syncthreads();
        const float weight = route_weights[rank];
        for (uint64_t l = tid; l < latent; l += block_threads) {
            const float expert_out = m5_dot_weight_row_view(
                w2, l, expert_hidden, mid, KESTREL_DTYPE_F32);
            acc[l] = static_cast<float>(
                static_cast<double>(acc[l]) +
                static_cast<double>(weight) *
                    static_cast<double>(expert_out));
        }
        __syncthreads();
    }

    /* Routed latent RMSNorm + up projection. */
    double sq_local = 0.0;
    for (uint64_t l = tid; l < latent; l += block_threads) {
        sq_local += static_cast<double>(acc[l]) *
                    static_cast<double>(acc[l]);
    }
    const double sum_sq = m5_block_reduce_sum_f64(
        sq_local, tid, block_threads, reduce_shared);
    const double rstd =
        1.0 / sqrt(sum_sq / static_cast<double>(latent) +
                   static_cast<double>(eps));
    for (uint64_t l = tid; l < latent; l += block_threads) {
        const float norm_value =
            m5_load_f32(dtype, routed_norm_weight, l);
        normed[l] = static_cast<float>(
            (static_cast<double>(acc[l]) * rstd) *
            static_cast<double>(norm_value));
    }
    __syncthreads();
    for (uint64_t h = tid; h < hidden; h += block_threads) {
        routed_out[h] = m5_dot_weight_row_view(
            routed_up, h, latent, normed, KESTREL_DTYPE_F32);
    }
    __syncthreads();

    /* Shared expert. */
    for (uint64_t i = tid; i < shared_hidden; i += block_threads) {
        const float h = m5_dot_weight_row_view(
            shared_w1, i, hidden, ffn_row, dtype);
        mid[i] = m5_clamped_relu2_f32(h, clamp_scale);
    }
    __syncthreads();
    for (uint64_t h = tid; h < hidden; h += block_threads) {
        const float shared_out = m5_dot_weight_row_view(
            shared_w2, h, shared_hidden, mid, KESTREL_DTYPE_F32);
        const float value = static_cast<float>(
            static_cast<double>(routed_out[h]) +
            static_cast<double>(shared_out));
        m5_store_f32(dtype, out, token * hidden + h, value);
    }
}

__device__ __forceinline__ WeightDesc m5_pool_weight_desc(
    const ExpertPoolKernelDesc& pool,
    uint32_t slot,
    bool gate_up) {
    WeightDesc desc{};
    desc.values = nullptr;
    desc.kind = pool.quant_kind;
    desc.group_size = pool.group_size;
    desc.global_scale = 1.0f;
    const uint64_t slot_offset = static_cast<uint64_t>(slot);
    const bool native = native_device_is_quant_kind(pool.quant_kind);
    if (gate_up) {
        desc.qdata = pool.gate_up_data + slot_offset * pool.gate_up_data_bytes;
        desc.scales = native ? nullptr
                             : reinterpret_cast<const uint16_t*>(
                                   pool.gate_up_scales +
                                   slot_offset * pool.gate_up_scale_bytes);
        if (pool.quant_kind == KESTREL_QUANT_NVFP4) {
            desc.global_scale = pool.gate_up_global_scales[slot_offset];
        }
    } else {
        desc.qdata = pool.down_data + slot_offset * pool.down_data_bytes;
        desc.scales = native ? nullptr
                             : reinterpret_cast<const uint16_t*>(
                                   pool.down_scales +
                                   slot_offset * pool.down_scale_bytes);
        if (pool.quant_kind == KESTREL_QUANT_NVFP4) {
            desc.global_scale = pool.down_global_scales[slot_offset];
        }
    }
    return desc;
}

__global__ void m5_latent_moe_route_kernel(uint32_t dtype,
                                           const void* shortcut,
                                           WeightDesc gate_weight,
                                           const void* router_bias,
                                           bool has_router_bias,
                                           uint32_t* selected_idx,
                                           float* selected_weight,
                                           M5MoeRouteScratch layout,
                                           float* scratch_workspace,
                                           uint64_t token_start,
                                           uint64_t chunk_tokens,
                                           uint64_t experts,
                                           uint64_t top_k,
                                           uint64_t hidden,
                                           float routed_scale,
                                           bool bias_on_logits) {
    const uint64_t local_token = blockIdx.x;
    if (local_token >= chunk_tokens) {
        return;
    }
    const uint64_t token = token_start + local_token;
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    float* s = scratch_workspace + local_token * layout.total;
    float* logits = s + layout.logits;
    float* keys = s + layout.keys;
    float* scores = s + layout.scores;
    float* heap_values = s + layout.heap_values;
    int32_t* heap_ids = reinterpret_cast<int32_t*>(s + layout.heap_ids);
    int32_t* selected = reinterpret_cast<int32_t*>(s + layout.selected);
    const uint64_t element_size = m5_element_size(dtype);
    const void* shortcut_row =
        static_cast<const uint8_t*>(shortcut) + token * hidden * element_size;
    for (uint64_t expert = tid; expert < experts; expert += block_threads) {
        logits[expert] = m5_dot_weight_row_view(
            gate_weight, expert, hidden, shortcut_row, dtype);
    }
    __syncthreads();
    for (uint64_t expert = tid; expert < experts; expert += block_threads) {
        const float logit = logits[expert];
        const float score = m5_sigmoid_f32(logit);
        scores[expert] = score;
        float key = bias_on_logits ? logit : score;
        if (has_router_bias) {
            key += m5_load_f32(KESTREL_DTYPE_F32, router_bias, expert);
        }
        keys[expert] = key;
    }
    __syncthreads();
    if (tid == 0) {
        M5TopKHeap heap{heap_values, heap_ids, 0u,
                        static_cast<uint32_t>(top_k)};
        for (uint64_t expert = 0; expert < experts; ++expert) {
            m5_heap_push(&heap, keys[expert], static_cast<int32_t>(expert));
        }
        const uint32_t count = heap.size;
        for (uint32_t rank = count; rank > 0u; --rank) {
            selected[rank - 1u] = m5_heap_pop_worst(&heap);
        }
        double score_sum = 0.0;
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            score_sum += static_cast<double>(scores[selected[rank]]);
        }
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            const uint64_t index = token * top_k + rank;
            selected_idx[index] = static_cast<uint32_t>(selected[rank]);
            selected_weight[index] =
                score_sum > 0.0
                    ? static_cast<float>(
                          (static_cast<double>(scores[selected[rank]]) /
                           score_sum) *
                          static_cast<double>(routed_scale))
                    : 0.0f;
        }
    }
}

__global__ void m5_latent_moe_cached_kernel(
    uint32_t dtype,
    const void* ffn_input,
    const void* shortcut,
    WeightDesc routed_down,
    const void* routed_norm_weight,
    WeightDesc routed_up,
    WeightDesc shared_w1,
    WeightDesc shared_w2,
    ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots,
    const uint32_t* selected_idx,
    const float* selected_weight,
    void* out,
    M5MoeCachedScratch layout,
    float* scratch_workspace,
    uint64_t token_start,
    uint64_t chunk_tokens,
    uint64_t experts,
    uint64_t top_k,
    uint64_t hidden,
    uint64_t latent,
    uint64_t expert_hidden,
    uint64_t shared_hidden,
    float clamp_scale,
    float eps) {
    const uint64_t local_token = blockIdx.x;
    // Cached experts have quantized storage only, with no dense values array.
    if (local_token >= chunk_tokens || pool.quant_kind == KESTREL_QUANT_NONE) {
        return;
    }
    const uint64_t token = token_start + local_token;
    const unsigned tid = threadIdx.x;
    const unsigned block_threads = blockDim.x;
    float* s = scratch_workspace + local_token * layout.total;
    float* latent_buf = s + layout.latent;
    float* acc = s + layout.acc;
    float* mid = s + layout.mid;
    float* normed = s + layout.normed;
    float* routed_out = s + layout.routed_out;
    __shared__ double reduce_shared[32];
    const uint64_t element_size = m5_element_size(dtype);
    const void* shortcut_row =
        static_cast<const uint8_t*>(shortcut) + token * hidden * element_size;
    const void* ffn_row =
        static_cast<const uint8_t*>(ffn_input) + token * hidden * element_size;
    for (uint64_t l = tid; l < latent; l += block_threads) {
        latent_buf[l] = m5_dot_weight_row_view(
            routed_down, l, hidden, shortcut_row, dtype);
        acc[l] = 0.0f;
    }
    __syncthreads();
    for (uint64_t rank = 0; rank < top_k; ++rank) {
        const uint64_t index = token * top_k + rank;
        const uint32_t expert = selected_idx[index];
        if (static_cast<uint64_t>(expert) >= experts) {
            continue;
        }
        const uint32_t slot = expert_slots[expert];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            continue;
        }
        const WeightDesc w1 = m5_pool_weight_desc(pool, slot, true);
        const WeightDesc w2 = m5_pool_weight_desc(pool, slot, false);
        for (uint64_t i = tid; i < expert_hidden; i += block_threads) {
            const float h = m5_dot_weight_row_view(
                w1, i, latent, latent_buf, KESTREL_DTYPE_F32);
            mid[i] = m5_clamped_relu2_f32(h, clamp_scale);
        }
        __syncthreads();
        const float weight = selected_weight[index];
        for (uint64_t l = tid; l < latent; l += block_threads) {
            const float expert_out = m5_dot_weight_row_view(
                w2, l, expert_hidden, mid, KESTREL_DTYPE_F32);
            acc[l] = static_cast<float>(
                static_cast<double>(acc[l]) +
                static_cast<double>(weight) * static_cast<double>(expert_out));
        }
        __syncthreads();
    }
    double sq_local = 0.0;
    for (uint64_t l = tid; l < latent; l += block_threads) {
        sq_local +=
            static_cast<double>(acc[l]) * static_cast<double>(acc[l]);
    }
    const double sum_sq =
        m5_block_reduce_sum_f64(sq_local, tid, block_threads, reduce_shared);
    const double rstd =
        1.0 / sqrt(sum_sq / static_cast<double>(latent) +
                   static_cast<double>(eps));
    for (uint64_t l = tid; l < latent; l += block_threads) {
        const float norm_value = m5_load_f32(dtype, routed_norm_weight, l);
        normed[l] = static_cast<float>(
            (static_cast<double>(acc[l]) * rstd) *
            static_cast<double>(norm_value));
    }
    __syncthreads();
    for (uint64_t h = tid; h < hidden; h += block_threads) {
        routed_out[h] = m5_dot_weight_row_view(
            routed_up, h, latent, normed, KESTREL_DTYPE_F32);
    }
    __syncthreads();
    for (uint64_t i = tid; i < shared_hidden; i += block_threads) {
        const float h = m5_dot_weight_row_view(
            shared_w1, i, hidden, ffn_row, dtype);
        mid[i] = m5_clamped_relu2_f32(h, clamp_scale);
    }
    __syncthreads();
    for (uint64_t h = tid; h < hidden; h += block_threads) {
        const float shared_out = m5_dot_weight_row_view(
            shared_w2, h, shared_hidden, mid, KESTREL_DTYPE_F32);
        const float value = static_cast<float>(
            static_cast<double>(routed_out[h]) +
            static_cast<double>(shared_out));
        m5_store_f32(dtype, out, token * hidden + h, value);
    }
}

}  // namespace

KestrelStatus launch_m5_latent_moe(uint32_t dtype,
                                  const void* ffn_input,
                                  const void* shortcut,
                                  const WeightDesc& gate_weight,
                                  const void* router_bias,
                                  bool has_router_bias,
                                  const WeightDesc& routed_down,
                                  const void* routed_norm_weight,
                                  const WeightDesc& routed_up,
                                  const WeightDesc* expert_w1,
                                  const WeightDesc* expert_w2,
                                  const WeightDesc& shared_w1,
                                  const WeightDesc& shared_w2,
                                  void* out,
                                  const M5MoeScratch& scratch_layout,
                                  float* scratch_workspace,
                                  uint64_t token_start,
                                  uint64_t chunk_tokens,
                                  uint64_t experts,
                                  uint64_t top_k,
                                  uint64_t hidden,
                                  uint64_t latent,
                                  uint64_t expert_hidden,
                                  uint64_t shared_hidden,
                                  float routed_scale,
                                  float clamp_scale,
                                  float eps,
                                  bool bias_on_logits,
                                  cudaStream_t stream) {
    if (chunk_tokens == 0) {
        return KESTREL_OK;
    }
    if (chunk_tokens > 0x7FFFFFFFull || scratch_workspace == nullptr ||
        expert_w1 == nullptr || expert_w2 == nullptr) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    m5_latent_moe_kernel<<<static_cast<unsigned>(chunk_tokens), 256, 0,
                           stream>>>(
        dtype, ffn_input, shortcut, gate_weight, router_bias,
        has_router_bias, routed_down, routed_norm_weight, routed_up,
        expert_w1, expert_w2, shared_w1, shared_w2, out, scratch_layout,
        scratch_workspace, token_start, chunk_tokens, experts, top_k, hidden,
        latent, expert_hidden, shared_hidden, routed_scale, clamp_scale, eps,
        bias_on_logits);
    return check_kernel_launch();
}

KestrelStatus launch_m5_latent_moe_route(uint32_t dtype,
                                        const void* shortcut,
                                        const WeightDesc& gate_weight,
                                        const void* router_bias,
                                        bool has_router_bias,
                                        void* selected_idx,
                                        void* selected_weight,
                                        const M5MoeRouteScratch& scratch_layout,
                                        float* scratch_workspace,
                                        uint64_t token_start,
                                        uint64_t chunk_tokens,
                                        uint64_t experts,
                                        uint64_t top_k,
                                        uint64_t hidden,
                                        float routed_scale,
                                        bool bias_on_logits,
                                        cudaStream_t stream) {
    if (chunk_tokens == 0) {
        return KESTREL_OK;
    }
    if (chunk_tokens > 0x7FFFFFFFull || scratch_workspace == nullptr) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    m5_latent_moe_route_kernel<<<static_cast<unsigned>(chunk_tokens), 256, 0,
                                 stream>>>(
        dtype, shortcut, gate_weight, router_bias, has_router_bias,
        static_cast<uint32_t*>(selected_idx),
        static_cast<float*>(selected_weight), scratch_layout,
        scratch_workspace, token_start, chunk_tokens, experts, top_k, hidden,
        routed_scale, bias_on_logits);
    return check_kernel_launch();
}

KestrelStatus launch_m5_latent_moe_cached(uint32_t dtype,
                                         const void* ffn_input,
                                         const void* shortcut,
                                         const WeightDesc& routed_down,
                                         const void* routed_norm_weight,
                                         const WeightDesc& routed_up,
                                         const WeightDesc& shared_w1,
                                         const WeightDesc& shared_w2,
                                         const ExpertPoolKernelDesc& pool,
                                         const void* expert_slots,
                                         const void* selected_idx,
                                         const void* selected_weight,
                                         void* out,
                                         const M5MoeCachedScratch& scratch_layout,
                                         float* scratch_workspace,
                                         uint64_t token_start,
                                         uint64_t chunk_tokens,
                                         uint64_t experts,
                                         uint64_t top_k,
                                         uint64_t hidden,
                                         uint64_t latent,
                                         uint64_t expert_hidden,
                                         uint64_t shared_hidden,
                                         float clamp_scale,
                                         float eps,
                                         cudaStream_t stream) {
    if (chunk_tokens == 0) {
        return KESTREL_OK;
    }
    if (chunk_tokens > 0x7FFFFFFFull || scratch_workspace == nullptr) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (pool.quant_kind == KESTREL_QUANT_NVFP4 &&
        (pool.group_size != 16 || pool.gate_up_scales == nullptr ||
         pool.down_scales == nullptr ||
         (pool.max_slots > 0 &&
          (pool.gate_up_global_scales == nullptr ||
           pool.down_global_scales == nullptr)))) {
        return KESTREL_ERR_INTERNAL;
    }
    m5_latent_moe_cached_kernel<<<static_cast<unsigned>(chunk_tokens), 256, 0,
                                  stream>>>(
        dtype, ffn_input, shortcut, routed_down, routed_norm_weight,
        routed_up, shared_w1, shared_w2, pool,
        static_cast<const uint32_t*>(expert_slots),
        static_cast<const uint32_t*>(selected_idx),
        static_cast<const float*>(selected_weight), out, scratch_layout,
        scratch_workspace, token_start, chunk_tokens, experts, top_k, hidden,
        latent, expert_hidden, shared_hidden, clamp_scale, eps);
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia
