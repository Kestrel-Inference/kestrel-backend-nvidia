#ifndef KESTREL_NVIDIA_OPS_QSA_INT8_H
#define KESTREL_NVIDIA_OPS_QSA_INT8_H

/*
 * Additive device-int8 dispatch for Qwen4 QSA sparse paged attention.
 *
 * This header is included by ops_qsa.cpp through a small patch (see
 * /tmp/agent_kv2b/qsa_int8_hook.patch and the project handoff notes) so the
 * int8 path stays isolated from the prefill-optimization work in ops_qsa.cpp /
 * kernels_qsa.cu. Both caches must be UINT8 views over packed buffers sized by
 * kv_int8_layout (see kernels_kv_int8.h and qwen4/src/qwen4/kv_tier/device.rs).
 */

#include "kernels.h"
#include "kernels_kv_int8.h"
#include "types.h"
#include "validation.h"
#include "kestrel_qwen4_ext_v1.h"

#include <cstdint>
#include <limits>
#include <mutex>

namespace kestrel_nvidia {

inline bool qsa_attention_int8_cache(const ViewRef& k_cache,
                                     const ViewRef& v_cache) {
    return k_cache.dtype == KESTREL_DTYPE_UINT8 ||
           v_cache.dtype == KESTREL_DTYPE_UINT8;
}

/* Validates an int8 QSA call and launches launch_qsa_attention_int8 with
 * split-KV planning matching the dense/QSA float paths. Requires the caller
 * to have validated views, dtypes, geometry and (unless capturing/prevalidated)
 * device metadata. */
inline KestrelStatus dispatch_qsa_attention_int8(
    const KestrelContext* context,
    KestrelStream* stream,
    const KestrelQsaAttentionArgs* args,
    const ViewRef& q,
    const ViewRef& k_cache,
    const ViewRef& v_cache,
    const ViewRef& out,
    const ViewRef& block_table,
    const ViewRef& seq_lens_view,
    const ViewRef& query_lens_view,
    const ViewRef& selected,
    uint64_t num_tokens,
    uint64_t num_seqs,
    uint64_t max_blocks,
    uint64_t num_blocks,
    uint64_t nq,
    uint64_t nkv,
    uint64_t d,
    uint64_t block_size,
    uint64_t selected_width,
    float softmax_scale,
    int sm_count) {
    KvInt8LayoutInfo layout{};
    if (!kv_int8_layout(nkv, d, &layout)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t cache_rows = 0;
    KestrelStatus status = checked_mul_u64(num_blocks, block_size, &cache_rows);
    if (status != KESTREL_OK) {
        return status;
    }
    uint64_t cache_bytes = 0;
    status = checked_mul_u64(cache_rows, layout.token_bytes, &cache_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    if (args->k_cache.buffer == nullptr || args->v_cache.buffer == nullptr ||
        args->k_cache.byte_offset > args->k_cache.buffer->bytes ||
        cache_bytes >
            args->k_cache.buffer->bytes - args->k_cache.byte_offset ||
        args->v_cache.byte_offset > args->v_cache.buffer->bytes ||
        cache_bytes >
            args->v_cache.buffer->bytes - args->v_cache.byte_offset) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t pairs = 0;
    status = checked_mul_u64(num_tokens, nq, &pairs);
    if (status != KESTREL_OK) {
        return status;
    }
    uint64_t split_units = pairs;
    if (d == 256 && nkv > 0 && (nq % nkv) == 0) {
        const uint64_t group_size = nq / nkv;
        if (group_size >= 4 && (group_size % 4) == 0) {
            uint64_t blocks = 0;
            if (checked_mul_u64(num_tokens, nkv, &blocks) == KESTREL_OK &&
                checked_mul_u64(blocks, group_size / 4, &blocks) ==
                    KESTREL_OK) {
                split_units = blocks;
            }
        }
    }
    uint64_t split_count = qsa_attention_choose_splits(
        split_units, selected_width, d,
        sm_count > 0 ? static_cast<uint64_t>(sm_count) : 0);
    uint64_t workspace_needed = 0;
    if (split_count > 1) {
        const uint64_t split_workspace_floats_needed =
            qsa_attention_split_workspace_floats(pairs, split_count, d);
        if (split_workspace_floats_needed == 0) {
            split_count = 1;
        } else {
            workspace_needed = split_workspace_floats_needed;
        }
    }
    /* The tensor-core int8 decode kernel needs its per-span partial scratch
     * even when the legacy split planner keeps split_count at 1. */
    const bool decode_fast_shape =
        num_seqs >= 1 && num_seqs <= num_tokens && nq == 16 && nkv == 2 &&
        d == 256 &&
        num_tokens >= 1 && num_tokens <= 16 && block_size > 0 &&
        max_blocks > 0 &&
        max_blocks <= std::numeric_limits<uint64_t>::max() / block_size &&
        max_blocks * block_size <= 0xFFFFFFFEull &&
        (q.dtype == KESTREL_DTYPE_F16 || q.dtype == KESTREL_DTYPE_BF16) &&
        selected_width <= 0x3FFFFFFFull;
    if (decode_fast_shape) {
        const uint64_t fast_floats =
            qsa_int8_decode_scratch_floats(num_tokens, selected_width);
        if (fast_floats > 0 &&
            fast_floats <=
                kQsaAttentionSplitWorkspaceBudgetBytes / sizeof(float) &&
            fast_floats > workspace_needed) {
            workspace_needed = fast_floats;
        }
    }
    void* split_workspace = nullptr;
    size_t split_workspace_floats = 0;
    std::unique_lock<std::mutex> lock(stream->mutex, std::defer_lock);
    if (workspace_needed > 0) {
        if (workspace_needed >
            static_cast<uint64_t>(
                std::numeric_limits<size_t>::max() / sizeof(float))) {
            split_count = 1;
        } else {
            lock.lock();
            status = ensure_workspace_locked(
                stream, static_cast<size_t>(workspace_needed) * sizeof(float),
                &split_workspace);
            if (status == KESTREL_ERR_OUT_OF_MEMORY) {
                split_count = 1;
                split_workspace = nullptr;
                split_workspace_floats = 0;
            } else if (status != KESTREL_OK) {
                return status;
            } else {
                split_workspace_floats =
                    static_cast<size_t>(workspace_needed);
            }
        }
    }
    status = activate_context(context);
    if (status != KESTREL_OK) {
        return status;
    }
    (void)seq_lens_view;
    (void)query_lens_view;
    return launch_qsa_attention_int8(
        q.data, k_cache.data, v_cache.data, out.data,
        reinterpret_cast<const int32_t*>(block_table.data),
        reinterpret_cast<const uint32_t*>(seq_lens_view.data),
        reinterpret_cast<const uint32_t*>(query_lens_view.data),
        reinterpret_cast<const int32_t*>(selected.data), q.dtype, num_tokens,
        num_seqs, max_blocks, num_blocks, nq, nkv, d, block_size,
        selected_width, softmax_scale, split_count,
        static_cast<float*>(split_workspace), split_workspace_floats,
        stream->cuda_stream);
}

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_OPS_QSA_INT8_H */
