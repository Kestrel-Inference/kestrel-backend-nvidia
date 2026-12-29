#ifndef KESTREL_NVIDIA_KERNELS_H
#define KESTREL_NVIDIA_KERNELS_H

#include "types.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace kestrel_nvidia {

/* Quantized MoE uses the SM-parallel staged kernels up to this token count;
 * larger (prefill) batches use the expert-grouped kernel path when it fits
 * the workspace budget, or fall back to the lower-workspace single-block-per-
 * token kernel. */
constexpr uint64_t kMoeQuantParallelMaxTokens = 64;
constexpr uint64_t kMoeQuantGroupWorkspaceBudgetBytes = 64ull * 1024 * 1024;
/* Budget for the fused-mid FP4 grouped prefill layout. Eliminating the FP32
 * routed mid workspace cuts per-token workspace from ~92 KB to ~81 KB so a
 * 320 MiB budget fits full 4096-token chunks (Qwen4 geometry uses ~315 MiB);
 * larger models compute their chunk from their own per-token size. */
constexpr uint64_t kMoeQuantGroupFusedWorkspaceBudgetBytes =
    336ull * 1024 * 1024;
constexpr uint64_t kMoeQuantGroupMinChunkTokens = 32;

/* Device-derived dynamic shared-memory opt-in helpers shared by host ops
 * (validation) and kernel launchers (cudaFuncSetAttribute). 48 KiB is the
 * CUDA default per-block dynamic shared limit when no opt-in attribute has
 * been set and is used only as a conservative fallback if the runtime query
 * fails. */
constexpr size_t kDefaultDynamicSharedBytes = 48u * 1024u;

inline size_t device_max_dynamic_shared_bytes(int device_index) {
    static thread_local int cached_device = -1;
    static thread_local size_t cached_bytes = 0;
    if (device_index == cached_device && cached_bytes != 0) {
        return cached_bytes;
    }
    int value = 0;
    cudaError_t error = cudaDeviceGetAttribute(
        &value, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_index);
    if (error == cudaSuccess && value > 0) {
        cached_device = device_index;
        cached_bytes = static_cast<size_t>(value);
        return cached_bytes;
    }
    (void)cudaGetLastError();
    return kDefaultDynamicSharedBytes;
}

inline size_t current_device_max_dynamic_shared_bytes() {
    int device = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        return kDefaultDynamicSharedBytes;
    }
    return device_max_dynamic_shared_bytes(device);
}

/* Cached multiprocessor count for shape-driven tile heuristics. Returns 0
 * when the query fails so callers fall back to pure shape thresholds. */
inline uint64_t current_device_sm_count() {
    static thread_local int cached_device = -1;
    static thread_local uint64_t cached_count = 0;
    int device = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    if (device == cached_device && cached_count != 0) {
        return cached_count;
    }
    int value = 0;
    error = cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount,
                                   device);
    if (error == cudaSuccess && value > 0) {
        cached_device = device;
        cached_count = static_cast<uint64_t>(value);
        return cached_count;
    }
    (void)cudaGetLastError();
    return 0;
}

struct SeqLaunchMetadata {
    uint64_t token_offset;
    uint64_t seq_len;
    uint64_t slot;
    const uint32_t* query_lens_device;
    const uint32_t* seq_slots_device;
    uint64_t seq_index;
    int use_device;
};

/* Dense and quantized GEMM block-tile shapes; see choose_*_gemm_tile in the
 * kernel translation units for shape-driven dispatch. */
enum GemmTileShape {
    kGemmTile16x64 = 0,
    kGemmTile32x64,
    kGemmTile64x64,
    kGemmTile64x128,
    kGemmTile128x64,
    kGemmTile128x128,
};

inline uint64_t gemm_tile_blocks(uint64_t m,
                                 uint64_t n,
                                 uint64_t tile_m,
                                 uint64_t tile_n) {
    return ((m + tile_m - 1) / tile_m) * ((n + tile_n - 1) / tile_n);
}

/* Large tiles need enough blocks to keep the device busy; require roughly
 * 1.5 resident blocks per SM (sm_count == 0 means unknown, always allow). */
inline bool gemm_tile_fits_device(uint64_t blocks, uint64_t sm_count) {
    if (sm_count == 0) {
        return true;
    }
    return blocks * 2 >= sm_count * 3;
}

struct DynamicSharedKernelCache {
    const void* kernel = nullptr;
    int device = -1;
    size_t configured_bytes = 0;
};

/* Opts `kernel` into >48 KiB dynamic shared memory on the current device.
 * Caches the configured size per (kernel, device) so repeated launches do not
 * reissue cudaFuncSetAttribute. Returns KESTREL_ERR_UNSUPPORTED when the
 * requested dynamic shared memory exceeds the device opt-in limit. */
inline KestrelStatus ensure_kernel_dynamic_shared(
    const void* kernel,
    size_t shared_bytes,
    size_t max_bytes,
    DynamicSharedKernelCache* cache) {
    if (kernel == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (shared_bytes > max_bytes) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (shared_bytes <= kDefaultDynamicSharedBytes) {
        return KESTREL_OK;
    }
    int device = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    if (cache != nullptr && cache->kernel == kernel &&
        cache->device == device &&
        cache->configured_bytes >= shared_bytes) {
        return KESTREL_OK;
    }
    error = cudaFuncSetAttribute(kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(shared_bytes));
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    if (cache != nullptr) {
        cache->kernel = kernel;
        cache->device = device;
        cache->configured_bytes = shared_bytes;
    }
    return KESTREL_OK;
}

/* QSA attention split-KV planning for low-occupancy decode/small batches.
 * Partials use stride head_dim + 4 floats: [m, l, nan_flag, pad, acc...]. */
constexpr uint64_t kQsaAttentionMaxSplits = 16;
constexpr uint64_t kQsaAttentionMinEntriesPerSplit = 32;
constexpr uint64_t kQsaAttentionTargetBlocksPerSm = 2;
constexpr uint64_t kQsaAttentionSplitWorkspaceBudgetBytes =
    16ull * 1024 * 1024;

inline uint64_t qsa_attention_split_workspace_floats(uint64_t pairs,
                                                     uint64_t splits,
                                                     uint64_t head_dim) {
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (pairs == 0 || splits == 0 || head_dim > max_u64 - 4) {
        return 0;
    }
    if (pairs > max_u64 / splits) {
        return 0;
    }
    const uint64_t partials = pairs * splits;
    const uint64_t stride = head_dim + 4;
    if (partials > max_u64 / stride) {
        return 0;
    }
    return partials * stride;
}

inline uint64_t qsa_attention_choose_splits(uint64_t pairs,
                                            uint64_t selected_width,
                                            uint64_t head_dim,
                                            uint64_t multiprocessor_count) {
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (pairs == 0 || multiprocessor_count == 0 || pairs > 65535ull) {
        return 1;
    }
    if (multiprocessor_count >
        max_u64 / kQsaAttentionTargetBlocksPerSm) {
        return 1;
    }
    const uint64_t target_blocks =
        multiprocessor_count * kQsaAttentionTargetBlocksPerSm;
    if (pairs >= target_blocks) {
        return 1;
    }
    uint64_t splits = (target_blocks + pairs - 1) / pairs;
    if (splits > kQsaAttentionMaxSplits) {
        splits = kQsaAttentionMaxSplits;
    }
    const uint64_t width_cap =
        selected_width / kQsaAttentionMinEntriesPerSplit;
    if (splits > width_cap) {
        splits = width_cap;
    }
    while (splits > 1) {
        const uint64_t cells =
            qsa_attention_split_workspace_floats(pairs, splits, head_dim);
        if (cells != 0 && cells <= max_u64 / sizeof(float) &&
            cells * sizeof(float) <=
                kQsaAttentionSplitWorkspaceBudgetBytes) {
            return splits;
        }
        --splits;
    }
    return 1;
}

struct MoeQuantGroupPlan {
    uint64_t groups = 0;
    uint64_t chunk_tokens = 0;
    uint64_t mid_cells = 0;
    uint64_t partial_cells = 0;
    uint64_t shared_scale_cells = 0;
    uint64_t meta_cells = 0;
};

/* Plans the expert-grouped quantized prefill path (tokens > 64). Returns
 * false when the grouped workspace would exceed the budget or a token chunk
 * would be too small to benefit, so callers fall back to the sequential
 * per-token kernel. Meta layout (uint32 cells): counts[groups],
 * cursor[groups], offsets[groups+1], assignments[chunk*slots]. */
inline bool plan_moe_quant_group(uint64_t tokens,
                                 uint64_t num_experts,
                                 uint64_t top_k,
                                 uint64_t intermediate,
                                 uint64_t shared_intermediate,
                                 uint64_t hidden_size,
                                 bool has_shared,
                                 bool has_shared_gate_weight,
                                 MoeQuantGroupPlan* out) {
    if (out == nullptr) {
        return false;
    }
    *out = MoeQuantGroupPlan{};
    if (tokens <= kMoeQuantParallelMaxTokens || num_experts == 0 ||
        top_k == 0 || hidden_size == 0) {
        return false;
    }
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const bool shared_gate = has_shared && has_shared_gate_weight;
    const uint64_t groups = num_experts + (has_shared ? 1ull : 0ull);
    const uint64_t slots = top_k + (has_shared ? 1ull : 0ull);
    if (groups < num_experts || slots < top_k || slots > 0xFFFFFFFFull ||
        groups > 0x7FFFFFFFull) {
        return false;
    }
    const uint64_t max_intermediate =
        (has_shared && shared_intermediate > intermediate)
            ? shared_intermediate
            : intermediate;
    if (max_intermediate == 0) {
        return false;
    }
    if (slots > max_u64 / max_intermediate ||
        slots > max_u64 / hidden_size) {
        return false;
    }
    const uint64_t mid_per_token = slots * max_intermediate;
    const uint64_t partial_per_token = slots * hidden_size;
    if (mid_per_token > max_u64 - partial_per_token) {
        return false;
    }
    uint64_t cells_per_token = mid_per_token + partial_per_token;
    if (shared_gate) {
        if (cells_per_token == max_u64) {
            return false;
        }
        cells_per_token += 1;
    }
    if (cells_per_token > max_u64 / sizeof(float) ||
        slots > max_u64 / sizeof(uint32_t)) {
        return false;
    }
    uint64_t bytes_per_token = cells_per_token * sizeof(float);
    const uint64_t meta_per_token = slots * sizeof(uint32_t);
    if (bytes_per_token > max_u64 - meta_per_token) {
        return false;
    }
    bytes_per_token += meta_per_token;
    if (groups > (max_u64 - 1) / 3) {
        return false;
    }
    const uint64_t fixed_meta_cells = 3 * groups + 1;
    if (fixed_meta_cells > max_u64 / sizeof(uint32_t)) {
        return false;
    }
    const uint64_t fixed_meta_bytes = fixed_meta_cells * sizeof(uint32_t);
    if (fixed_meta_bytes >= kMoeQuantGroupWorkspaceBudgetBytes ||
        bytes_per_token == 0) {
        return false;
    }
    const uint64_t available =
        kMoeQuantGroupWorkspaceBudgetBytes - fixed_meta_bytes;
    const uint64_t max_chunk = available / bytes_per_token;
    if (max_chunk == 0) {
        return false;
    }
    const uint64_t chunk = tokens < max_chunk ? tokens : max_chunk;
    if (chunk < kMoeQuantGroupMinChunkTokens) {
        return false;
    }
    if (slots > max_u64 / chunk || mid_per_token > max_u64 / chunk ||
        partial_per_token > max_u64 / chunk) {
        return false;
    }
    const uint64_t chunk_slots = chunk * slots;
    /* Assignment keys are packed as uint32 token*slots + slot. */
    if (chunk_slots > 0xFFFFFFFFull) {
        return false;
    }
    out->groups = groups;
    out->chunk_tokens = chunk;
    out->mid_cells = chunk * mid_per_token;
    out->partial_cells = chunk * partial_per_token;
    out->shared_scale_cells = shared_gate ? chunk : 0;
    out->meta_cells = fixed_meta_cells + chunk_slots;
    return true;
}

/* Number of hidden-column segments used to reuse one partial workspace
 * buffer across the fused FP4 down+reduce phase. Larger chunks amortise
 * weight loads; segments keep each down segment a multiple of the 128-column
 * full-A kernel tile. */
inline uint64_t moe_fused_hidden_segments(uint64_t hidden_size) {
    if (hidden_size != 0 && (hidden_size % 512ull) == 0) {
        return 4;
    }
    if (hidden_size != 0 && (hidden_size % 256ull) == 0) {
        return 2;
    }
    return 1;
}

/* Plans the fused-mid FP4 grouped prefill layout. Routed mid rows and, when
 * `shared_fp4` is true, shared-expert mid rows are stored as quantized FP4
 * buffers (codes/scales/globals plus transient group maxima) instead of FP32
 * rows. A non-NVFP4 shared expert (shared_fp4 false) keeps a small
 * [chunk, max_intermediate] FP32 mid buffer, so `mid_cells` is chunk *
 * max_intermediate only in that mixed case and zero otherwise. Uses
 * kMoeQuantGroupFusedWorkspaceBudgetBytes and the same meta layout as
 * plan_moe_quant_group. */
inline bool plan_moe_quant_fused_group(uint64_t tokens,
                                       uint64_t num_experts,
                                       uint64_t top_k,
                                       uint64_t intermediate,
                                       uint64_t shared_intermediate,
                                       uint64_t hidden_size,
                                       bool has_shared,
                                       bool has_shared_gate_weight,
                                       bool shared_fp4,
                                       MoeQuantGroupPlan* out) {
    if (out == nullptr) {
        return false;
    }
    *out = MoeQuantGroupPlan{};
    if (tokens <= kMoeQuantParallelMaxTokens || num_experts == 0 ||
        top_k == 0 || hidden_size == 0 || intermediate == 0) {
        return false;
    }
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const bool shared_gate = has_shared && has_shared_gate_weight;
    const uint64_t groups = num_experts + (has_shared ? 1ull : 0ull);
    const uint64_t slots = top_k + (has_shared ? 1ull : 0ull);
    if (groups < num_experts || slots < top_k || slots > 0xFFFFFFFFull ||
        groups > 0x7FFFFFFFull) {
        return false;
    }
    const uint64_t max_intermediate =
        (has_shared && shared_intermediate > intermediate)
            ? shared_intermediate
            : intermediate;
    if (max_intermediate == 0 || (hidden_size % 16) != 0 ||
        (max_intermediate % 16) != 0) {
        return false;
    }
    /* The fused FP4 layout stores routed/shared down partials as IEEE half,
     * so it requires the shared expert to be NVFP4 as well. A non-NVFP4
     * shared expert falls back to the exact non-fused grouped path. */
    if (has_shared && !shared_fp4) {
        return false;
    }
    const uint64_t mid_per_token = 0ull;
    const uint64_t hidden_segments = moe_fused_hidden_segments(hidden_size);
    if (hidden_segments == 0 || (hidden_size % hidden_segments) != 0) {
        return false;
    }
    const uint64_t segment_hidden = hidden_size / hidden_segments;
    if ((segment_hidden % 128ull) != 0 ||
        slots > max_u64 / segment_hidden ||
        slots > max_u64 / max_intermediate) {
        return false;
    }
    const uint64_t partial_per_token = slots * segment_hidden;
    if (partial_per_token > max_u64 / sizeof(uint16_t)) {
        return false;
    }
    uint64_t bytes_per_token = partial_per_token * sizeof(uint16_t);
    if (shared_gate) {
        if (bytes_per_token > max_u64 - sizeof(float)) {
            return false;
        }
        bytes_per_token += sizeof(float);
    }
    /* Fused FP4 hidden + routed mid + group-max bytes per token. */
    const uint64_t hidden_fp4_per_token =
        hidden_size / 2 + hidden_size / 16 + sizeof(float);
    const uint64_t mid_row_fp4 =
        max_intermediate / 2 + max_intermediate / 16 + sizeof(float) +
        (max_intermediate / 16) * sizeof(float);
    if (slots > max_u64 / mid_row_fp4) {
        return false;
    }
    const uint64_t mid_fp4_per_token = slots * mid_row_fp4;
    if (hidden_fp4_per_token > max_u64 - mid_fp4_per_token) {
        return false;
    }
    const uint64_t fp4_per_token = hidden_fp4_per_token + mid_fp4_per_token;
    if (bytes_per_token > max_u64 - fp4_per_token) {
        return false;
    }
    bytes_per_token += fp4_per_token;
    if (slots > max_u64 / sizeof(uint32_t)) {
        return false;
    }
    const uint64_t meta_per_token = slots * sizeof(uint32_t);
    if (bytes_per_token > max_u64 - meta_per_token) {
        return false;
    }
    bytes_per_token += meta_per_token;
    if (groups > (max_u64 - 1) / 3) {
        return false;
    }
    const uint64_t fixed_meta_cells = 3 * groups + 1;
    if (fixed_meta_cells > max_u64 / sizeof(uint32_t)) {
        return false;
    }
    /* Reserve alignment slack for the per-region padding in the workspace. */
    const uint64_t fixed_meta_bytes = fixed_meta_cells * sizeof(uint32_t) + 512;
    if (fixed_meta_bytes >= kMoeQuantGroupFusedWorkspaceBudgetBytes ||
        bytes_per_token == 0) {
        return false;
    }
    const uint64_t available =
        kMoeQuantGroupFusedWorkspaceBudgetBytes - fixed_meta_bytes;
    const uint64_t max_chunk = available / bytes_per_token;
    if (max_chunk == 0) {
        return false;
    }
    uint64_t chunk = tokens < max_chunk ? tokens : max_chunk;
    if (tokens > max_chunk) {
        /* Balance the last chunks so a tiny tail does not pay another full
         * pass over all expert weights. */
        const uint64_t chunks = (tokens + max_chunk - 1) / max_chunk;
        const uint64_t balanced = (tokens + chunks - 1) / chunks;
        if (balanced < chunk) {
            chunk = balanced;
        }
    }
    if (chunk < kMoeQuantGroupMinChunkTokens) {
        return false;
    }
    if (slots > max_u64 / chunk || mid_per_token > max_u64 / chunk ||
        partial_per_token > max_u64 / chunk) {
        return false;
    }
    const uint64_t chunk_slots = chunk * slots;
    if (chunk_slots > 0xFFFFFFFFull) {
        return false;
    }
    out->groups = groups;
    out->chunk_tokens = chunk;
    out->mid_cells = chunk * mid_per_token;
    out->partial_cells = chunk * partial_per_token;
    out->shared_scale_cells = shared_gate ? chunk : 0;
    out->meta_cells = fixed_meta_cells + chunk_slots;
    return true;
}

KestrelStatus launch_convert_to_f32(const void* src,
                                   uint32_t src_dtype,
                                   float* dst,
                                   uint64_t count,
                                   cudaStream_t stream);
KestrelStatus launch_convert_from_f32(const float* src,
                                     uint32_t dst_dtype,
                                     void* dst,
                                     uint64_t count,
                                     cudaStream_t stream);

KestrelStatus launch_embedding_lookup(const uint32_t* token_ids,
                                     const float* weight,
                                     void* out,
                                     uint32_t dtype,
                                     uint64_t tokens,
                                     uint64_t hidden,
                                     uint64_t vocab,
                                     cudaStream_t stream);
KestrelStatus launch_rms_norm(const void* input,
                             const void* weight,
                             void* out,
                             uint32_t dtype,
                             uint64_t rows,
                             uint64_t hidden,
                             float eps,
                             cudaStream_t stream);
KestrelStatus launch_add(const void* a,
                        const void* b,
                        void* out,
                        uint32_t dtype,
                        uint64_t numel,
                        cudaStream_t stream);
KestrelStatus launch_silu_and_mul(const void* input,
                                 void* out,
                                 uint32_t dtype,
                                 uint64_t rows,
                                 uint64_t width,
                                 cudaStream_t stream);
KestrelStatus launch_sigmoid_mul(const void* value,
                                const void* gate,
                                void* out,
                                uint32_t dtype,
                                uint64_t numel,
                                cudaStream_t stream);
KestrelStatus launch_rope(void* q,
                         uint64_t q_heads,
                         void* k,
                         uint64_t k_heads,
                         int has_k,
                         const uint32_t* positions,
                         const float* cache,
                         uint32_t dtype,
                         uint64_t tokens,
                         uint64_t head_dim,
                         uint64_t rotary_dim,
                         int interleaved,
                         cudaStream_t stream);
KestrelStatus launch_kv_cache_write(const void* k,
                                   const void* v,
                                   void* k_cache,
                                   void* v_cache,
                                   const int32_t* slot_mapping,
                                   uint32_t dtype,
                                   uint64_t num_tokens,
                                   uint64_t num_blocks,
                                   uint64_t block_size,
                                   uint64_t num_kv_heads,
                                   uint64_t head_dim,
                                   cudaStream_t stream);
KestrelStatus launch_gemm(const void* a,
                         const float* weight,
                         void* c,
                         const void* bias,
                         int has_bias,
                         uint32_t dtype,
                         uint64_t m,
                         uint64_t n,
                         uint64_t k,
                         float alpha,
                         float beta,
                         cudaStream_t stream);
KestrelStatus launch_gemm_quantized_gemv_post(
    const WeightDesc& weight, const void* a, void* c, uint32_t dtype,
    uint64_t n, uint64_t k, int epilogue, float divisor,
    cudaStream_t stream);

KestrelStatus launch_gemm_quantized(const WeightDesc& weight,
                                   const void* a,
                                   void* c,
                                   const void* bias,
                                   int has_bias,
                                   uint32_t dtype,
                                   uint64_t m,
                                   uint64_t n,
                                   uint64_t k,
                                   float alpha,
                                   float beta,
                                   cudaStream_t stream);
KestrelStatus launch_embedding_lookup_quantized(const WeightDesc& weight,
                                               const uint32_t* token_ids,
                                               void* out,
                                               uint32_t out_dtype,
                                               uint64_t tokens,
                                               uint64_t hidden,
                                               cudaStream_t stream);
KestrelStatus launch_argmax(const void* logits,
                           uint32_t dtype,
                           uint32_t* out_indices,
                           float* out_values,
                           int has_values,
                           uint64_t rows,
                           uint64_t vocab,
                           cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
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
                           cudaStream_t stream);

/* Qwen4 kernels (implemented in the corresponding .cu files). */
KestrelStatus launch_hc_pre(const void* input,
                           const void* norm_weight,
                           WeightDesc down_weight,
                           WeightDesc up_weight,
                           WeightDesc inject_weight,
                           int has_inject,
                           void* mixed_out,
                           void* inject_out,
                           uint32_t dtype,
                           uint64_t tokens,
                           uint64_t hc,
                           uint64_t hidden,
                           uint64_t lowrank,
                           float eps,
                           float* workspace,
                           size_t workspace_floats,
                           int stats_cached,
                           cudaStream_t stream);
KestrelStatus launch_hc_post(const void* residual,
                            const void* block_out,
                            const void* inject_w,
                            void* out,
                            uint32_t dtype,
                            uint64_t tokens,
                            uint64_t hc,
                            uint64_t hidden,
                            cudaStream_t stream,
                            double* stats_out);
KestrelStatus launch_moe_forward(const void* hidden,
                                void* out,
                                const float* router,
                                const uint64_t* gate_up_ptrs,
                                const uint64_t* down_ptrs,
                                const float* shared_gate_up,
                                const float* shared_down,
                                const float* shared_gate_weight,
                                uint32_t dtype,
                                uint64_t tokens,
                                uint64_t num_experts,
                                uint64_t top_k,
                                uint64_t intermediate,
                                uint64_t shared_intermediate,
                                uint64_t hidden_size,
                                int norm_topk,
                                float* probs,
                                uint32_t* selected_idx,
                                float* selected_prob,
                                float* mid,
                                float* acc,
                                float* partial,
                                float* shared_scale,
                                cudaStream_t stream);
KestrelStatus launch_moe_forward_quant(
    const void* hidden,
    void* out,
    WeightDesc router_weight,
    const WeightDesc* gate_up_descs,
    const WeightDesc* down_descs,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    int norm_topk,
    float* probs,
    uint32_t* selected_idx,
    float* selected_prob,
    float* mid,
    float* acc,
    float* partial,
    float* shared_scale,
    uint64_t group_chunk_tokens,
    uint32_t* group_meta,
    cudaStream_t stream);
KestrelStatus launch_moe_route(const void* hidden,
                              WeightDesc router_weight,
                              uint32_t* selected_idx,
                              float* selected_prob,
                              float* probs,
                              uint32_t dtype,
                              uint64_t tokens,
                              uint64_t num_experts,
                              uint64_t top_k,
                              uint64_t hidden_size,
                              int norm_topk,
                              cudaStream_t stream);
/* Device-side MoE routing ring ("qwen4.moe.ring"): publish the selection into
 * one mapped flight lane, wait on that lane's answer word with a host-pulse
 * liveness check, and answer a step from the device. The launch step is read
 * from the lane's SLOT_LAUNCH word by each kernel. */
KestrelStatus launch_moe_ring_publish(
    const uint32_t* selected_idx,
    const float* selected_prob,
    int32_t* ids,
    float* prob,
    const unsigned long long* launch,
    unsigned long long* request,
    uint32_t* violated,
    uint32_t entries,
    cudaStream_t stream);
KestrelStatus launch_moe_ring_wait(const unsigned long long* launch,
                                   const unsigned long long* request,
                                   const unsigned long long* answer,
                                   const uint32_t* pulse,
                                   unsigned long long* expired,
                                   uint32_t* violated,
                                   cudaStream_t stream);
KestrelStatus launch_moe_ring_raise(unsigned long long* answer,
                                    const unsigned long long* launch,
                                    uint32_t failed,
                                    cudaStream_t stream);
KestrelStatus launch_moe_forward_cached(
    const void* hidden,
    void* out,
    const uint32_t* selected_idx,
    const float* selected_prob,
    const uint32_t* expert_slots,
    ExpertPoolKernelDesc pool,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate,
    uint64_t blocks,
    float* mid,
    float* acc,
    uint32_t* group_meta,
    void* fp4_scratch,
    int fp4_fused_mid,
    uint8_t* missing_mask,
    cudaStream_t stream);
/* Recomputes the routed-expert partials that were missing (UINT32_MAX or
 * out-of-range expert slot) during the immediately preceding cached forward
 * on the same stream, using the now-updated expert_slots, and re-runs the
 * combine. missing_mask is the per-assignment mask written by that forward
 * (1 = skipped then); mid/acc/shared_scale must point at the same workspace
 * regions. Supports the small-batch BF16 MMA path used by decode. */
KestrelStatus launch_moe_forward_resume(
    const void* hidden,
    void* out,
    const uint32_t* selected_idx,
    const float* selected_prob,
    const uint32_t* expert_slots,
    ExpertPoolKernelDesc pool,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate,
    float* mid,
    float* acc,
    const uint8_t* missing_mask,
    cudaStream_t stream);
/* True when this build/device can run the FP4 block-scaled MMA path and the
 * BF16 MMA shared-expert path used by the fused-mid grouped layout. */
bool moe_fused_fp4_available();
/* Multi-token GDN prefill keeps conv_out for every token of the batch in
 * stream workspace. Larger batches fall back to the per-token launch path so
 * the dynamic workspace stays bounded. */
constexpr uint64_t kGdnMultiTokenWorkspaceBudgetBytes = 64ull * 1024 * 1024;

/* Computes the float count for the multi-token GDN workspace layout
 * [tokens * conv_dim conv_out][extra fallback norm/output buffers]. Returns
 * false when the size overflows or exceeds the workspace budget so callers
 * can allocate (and launch) the single-token fallback layout instead. */
inline bool gdn_multi_token_workspace_floats(uint64_t tokens,
                                             uint64_t conv_dim,
                                             uint64_t extra_floats,
                                             uint64_t* out_floats) {
    if (out_floats == nullptr) {
        return false;
    }
    *out_floats = 0;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (tokens == 0 || conv_dim == 0) {
        return false;
    }
    if (tokens > max_u64 / conv_dim) {
        return false;
    }
    const uint64_t conv_out_floats = tokens * conv_dim;
    if (conv_out_floats > max_u64 - extra_floats) {
        return false;
    }
    const uint64_t total = conv_out_floats + extra_floats;
    if (total > max_u64 / sizeof(float)) {
        return false;
    }
    if (total * sizeof(float) > kGdnMultiTokenWorkspaceBudgetBytes) {
        return false;
    }
    *out_floats = total;
    return true;
}

KestrelStatus launch_gdn_core(
    const void* qkv,
    const void* z,
    const void* b,
    const void* a,
    const void* conv_weight,
    const float* dt_bias,
    const float* a_log,
    const void* norm_weight,
    void* out,
    void* conv_state,
    float* ssm_state,
    const uint32_t* seq_slots,
    const uint32_t* query_lens,
    int metadata_on_device,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_slots,
    uint64_t num_k_heads,
    uint64_t num_v_heads,
    uint64_t key_head_dim,
    uint64_t value_head_dim,
    uint64_t conv_kernel,
    uint64_t num_seqs,
    float rms_eps,
    float l2norm_eps,
    int sigmoid_gate,
    float* workspace,
    size_t workspace_floats,
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);

/* Whether the compact embedded fast path (19460 floats per token workspace)
 * applies for these shapes and prepared weight kinds. */
bool ple_fast_embedded_eligible(uint32_t dtype,
                                uint64_t tokens,
                                uint64_t hc,
                                uint64_t hidden,
                                uint64_t embed_dim,
                                uint64_t ple_conv_kernel,
                                uint64_t conv_dilation,
                                WeightDesc key_weight,
                                WeightDesc value_weight);

/* QSA kernels (kernels_qsa.cu). QSA selection keeps per-query scores in
 * stream workspace and processes tokens in waves, so context length is not
 * bounded by dynamic shared memory (supports 1M-token contexts). */
constexpr size_t kQsaSelectWorkspaceBudgetBytes = 16u * 1024u * 1024u;
constexpr uint64_t kQsaSelectMaxBatchTokens = 65535;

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
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);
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
    cudaStream_t stream);

/* DFlash2 and top-k kernels (kernels_dflash2.cu). */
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
                                 cudaStream_t stream);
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
                                      cudaStream_t stream);
KestrelStatus launch_topk(const void* logits,
                         uint32_t dtype,
                         uint32_t* out_indices,
                         float* out_values,
                         int has_values,
                         uint64_t rows,
                         uint64_t vocab,
                         uint64_t k,
                         cudaStream_t stream);
KestrelStatus launch_dflash2_table_gemm(const WeightDesc& weight,
                                       const uint32_t* row_ids,
                                       const void* input,
                                       void* out,
                                       uint32_t dtype,
                                       uint64_t rows,
                                       uint64_t columns,
                                       uint64_t hidden,
                                       cudaStream_t stream);
KestrelStatus launch_dflash2_topk_merge(const uint32_t* base_ids,
                                       const float* base_values,
                                       const uint32_t* context_ids,
                                       const float* context_values,
                                       const uint32_t* base_tokens,
                                       const uint32_t* context_tokens,
                                       uint32_t* out_ids,
                                       float* out_values,
                                       uint64_t rows,
                                       uint64_t base_k,
                                       uint64_t context_k,
                                       uint64_t top_k,
                                       cudaStream_t stream);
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
                                     cudaStream_t stream);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_KERNELS_H */
