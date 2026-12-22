#ifndef KESTREL_NVIDIA_KERNELS_KV_INT8_H
#define KESTREL_NVIDIA_KERNELS_KV_INT8_H

#include "types.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace kestrel_nvidia {

/*
 * Device-only int8 Qwen4 KV cache layout (must match
 * kestrel-model-qwen4/src/qwen4/kv_tier/device.rs):
 *
 * Per token slot (both KV heads, one K or V tensor):
 *   [scales: num_kv_heads * (head_dim / 64) x little-endian f16]
 *   [codes:  num_kv_heads * head_dim signed int8 two's-complement bytes]
 * Scale index for (head, group) is head * groups_per_head + group; code
 * offset is scale_bytes + head * head_dim + dim. A group covers 64 contiguous
 * elements of one head. Scale is f16(max_abs / 127) (nearest-even, 0 for a
 * zero group) and codes are clamp(round_ties_even(x / scale), -127, 127).
 *
 * The cached K/V views keep their historical shape
 * [num_blocks, block_size, num_kv_heads, head_dim] with dtype UINT8; the
 * interleaved packing means the backing buffer must hold
 * num_blocks * block_size * token_bytes bytes (>= the view byte size).
 */
struct KvInt8LayoutInfo {
    uint64_t groups_per_head = 0;
    uint64_t groups_total = 0;
    uint64_t scale_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t token_bytes = 0;
};

/* Deterministic per-span partial scratch for the tensor-core int8 decode
 * kernel (VSPAN=128 selected entries per span). Returns floats per token:
 *   [nkv][n_chunks][G][HD] acc + [nkv][n_chunks][G] m + l + [nkv][n_chunks]
 *   nan flags, padded to a multiple of 4 floats. */
constexpr uint64_t kQsaInt8DecodeSpan = 128;
inline uint64_t qsa_int8_decode_scratch_floats(uint64_t num_tokens,
                                               uint64_t selected_width) {
    if (num_tokens == 0 || selected_width == 0 || selected_width > 0x3FFFFFFFull) {
        return 0;
    }
    const uint64_t chunks = (selected_width + kQsaInt8DecodeSpan - 1) /
                            kQsaInt8DecodeSpan;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    if (chunks > max_u64 / (2ull * 8ull * 256ull)) {
        return 0;
    }
    const uint64_t acc = chunks * 2ull * 8ull * 256ull;
    const uint64_t ml = chunks * 2ull * 8ull;
    const uint64_t flags = chunks * 2ull;
    if (acc > max_u64 - 2ull * ml - flags) {
        return 0;
    }
    uint64_t stride = acc + 2ull * ml + flags;
    stride = (stride + 3ull) & ~3ull;
    if (num_tokens > max_u64 / stride) {
        return 0;
    }
    return num_tokens * stride;
}

/* Computes the packed layout; returns false when geometry is unsupported
 * (head_dim must be positive and divisible by 64). */
bool kv_int8_layout(uint64_t num_kv_heads,
                    uint64_t head_dim,
                    KvInt8LayoutInfo* out);

/* Quantizing KV cache write: k/v are compute dtype [tokens, nkv, head_dim];
 * k_cache/v_cache are raw uint8 packed caches. */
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
                                         cudaStream_t stream);

/* Dense paged attention reading int8 KV caches. q/out are compute dtype. */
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
    cudaStream_t stream);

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
    cudaStream_t stream);

/* Sparse QSA paged attention reading int8 KV caches (same argument contract
 * as launch_qsa_attention in kernels.h, except k_cache/v_cache are packed
 * uint8 buffers and dtype is the compute dtype of q/out). */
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
    cudaStream_t stream);

/* Direct-selected tensor-core QSA attention reading packed int8 KV caches for
 * the Qwen4 geometry (d=256, 16 q heads, 2 kv heads, BF16/F16 q/out, single
 * sequence, prefill token counts).  Returns KESTREL_ERR_UNSUPPORTED when the
 * shape/gate is not eligible so the caller can fall back to the generic int8
 * GQA/split path. */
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
    cudaStream_t stream);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_KERNELS_KV_INT8_H */