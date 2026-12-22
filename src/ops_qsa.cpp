#include "api_functions.h"

#include "kernels.h"
#include "ops_qsa_int8.h"
#include "kestrel_qwen4_ext_v1.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

namespace {

constexpr uint32_t kQsaIndexerFlagMask =
    KESTREL_QSA_INDEXER_FLAG_SUPPORTED_MASK;

KestrelStatus validate_common_views(const KestrelContext* context,
                                   const KestrelQsaIndexerArgs* args,
                                   ViewRef* q,
                                   ViewRef* k_raw,
                                   ViewRef* k_norm,
                                   ViewRef* positions,
                                   ViewRef* cache,
                                   ViewRef* seq_slots,
                                   ViewRef* seq_lens,
                                   ViewRef* query_lens,
                                   ViewRef* pooled,
                                   ViewRef* tail,
                                   ViewRef* tail_pos,
                                   ViewRef* selected) {
    KestrelStatus status = parse_required_view(context, args->q, q);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_raw, k_raw);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_norm, k_norm);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->positions, positions);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->cos_sin_cache, cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->seq_slots, seq_slots);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->seq_lens, seq_lens);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->query_lens, query_lens);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->pooled_keys, pooled);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->tail_keys, tail);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->tail_group_start_pos, tail_pos);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->selected_out, selected);
    if (status != KESTREL_OK) return status;
    return KESTREL_OK;
}

KestrelStatus validate_indexer_views(const KestrelQsaIndexerArgs* args,
                                    const ViewRef& q,
                                    const ViewRef& k_raw,
                                    const ViewRef& k_norm,
                                    const ViewRef& positions,
                                    const ViewRef& cache,
                                    const ViewRef& seq_slots,
                                    const ViewRef& seq_lens,
                                    const ViewRef& query_lens,
                                    const ViewRef& pooled,
                                    const ViewRef& tail,
                                    const ViewRef& tail_pos,
                                    const ViewRef& selected,
                                    uint64_t* tokens_out,
                                    uint64_t* num_seqs_out,
                                    uint64_t* selected_width_out) {
    const uint64_t nh = args->num_heads;
    const uint64_t nkv = args->kv_heads;
    const uint64_t d = args->head_dim;
    const uint64_t ratio = args->compress_ratio;
    const uint64_t budget = args->budget;
    const uint64_t rotary = args->rotary_dim;
    if (nh == 0 || nkv == 0 || d == 0 || ratio == 0 || budget == 0 ||
        (nh % nkv) != 0 || rotary == 0 || (rotary % 2) != 0 || rotary > d ||
        !std::isfinite(args->eps) || args->eps < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t width = 0;
    if (budget > std::numeric_limits<uint64_t>::max() - (ratio - 1)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    width = budget + ratio - 1;
    for (const ViewRef* view : {&q, &k_raw, &k_norm, &pooled, &tail}) {
        KestrelStatus status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
        if (view->dtype != q.dtype) return KESTREL_ERR_INVALID_ARG;
    }
    for (const ViewRef* view : {&positions, &seq_slots, &seq_lens,
                                &query_lens, &tail_pos}) {
        KestrelStatus status = require_dtype(*view, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) return status;
    }
    KestrelStatus status = require_dtype(cache, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(selected, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    if (q.rank != 3 || k_raw.rank != 3 || k_norm.rank != 1 ||
        positions.rank != 1 || cache.rank != 2 || seq_slots.rank != 1 ||
        seq_lens.rank != 1 || query_lens.rank != 1 || pooled.rank != 4 ||
        tail.rank != 4 || tail_pos.rank != 1 || selected.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens = q.shape[0];
    const uint64_t num_seqs = seq_slots.shape[0];
    const uint64_t num_slots = pooled.shape[0];
    const uint64_t max_groups = pooled.shape[1];
    if (q.shape[1] != nh || q.shape[2] != d || k_raw.shape[0] != tokens ||
        k_raw.shape[1] != nkv || k_raw.shape[2] != d || k_norm.shape[0] != d ||
        positions.shape[0] != tokens || cache.shape[1] != rotary ||
        cache.shape[0] == 0 || seq_lens.shape[0] != num_seqs ||
        query_lens.shape[0] != num_seqs || num_slots == 0 ||
        max_groups == 0 || tail_pos.shape[0] != num_slots ||
        tail.shape[0] != num_slots || tail.shape[1] != ratio ||
        tail.shape[2] != nkv || tail.shape[3] != d ||
        pooled.shape[2] != nkv || pooled.shape[3] != d ||
        selected.shape[0] != tokens || selected.shape[1] != width) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *tokens_out = tokens;
    *num_seqs_out = num_seqs;
    *selected_width_out = width;
    return KESTREL_OK;
}

KestrelStatus run_qsa_indexer(const KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelQsaIndexerArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelQsaIndexerArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((args->flags & ~kQsaIndexerFlagMask) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const bool inputs_prevalidated =
        (args->flags & KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED) != 0;
    const bool state_only =
        (args->flags & KESTREL_QSA_INDEXER_FLAG_STATE_ONLY) != 0;
    ViewRef q, k_raw, k_norm, positions, cache, seq_slots, seq_lens,
        query_lens, pooled, tail, tail_pos, selected;
    status = validate_common_views(context, args, &q, &k_raw, &k_norm,
                                   &positions, &cache, &seq_slots, &seq_lens,
                                   &query_lens, &pooled, &tail, &tail_pos,
                                   &selected);
    if (status != KESTREL_OK) return status;
    uint64_t tokens = 0;
    uint64_t num_seqs = 0;
    uint64_t selected_width = 0;
    status = validate_indexer_views(args, q, k_raw, k_norm, positions, cache,
                                    seq_slots, seq_lens, query_lens, pooled,
                                    tail, tail_pos, selected, &tokens,
                                    &num_seqs, &selected_width);
    if (status != KESTREL_OK) return status;
    const uint64_t num_slots = pooled.shape[0];
    const uint64_t max_groups = pooled.shape[1];
    const uint64_t max_positions = cache.shape[0];
    if (num_seqs > 65535 || args->kv_heads > 65535) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (tokens > static_cast<uint64_t>(std::numeric_limits<unsigned>::max())) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (num_seqs > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t pool_shared =
        static_cast<size_t>(args->head_dim + 32) * sizeof(float);
    if (pool_shared >
        device_max_dynamic_shared_bytes(context->device_index)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (tokens > 0 && num_seqs == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t max_new_groups = 0;
    if (is_stream_capturing(stream) || inputs_prevalidated || tokens <= 1) {
        if (tokens == 0) return KESTREL_OK;
        const uint64_t upper_groups =
            (tokens + args->compress_ratio - 1) / args->compress_ratio;
        max_new_groups = std::min(max_groups, upper_groups);
    } else {
        std::vector<uint32_t> positions_host(static_cast<size_t>(tokens));
        std::vector<uint32_t> seq_slots_host(static_cast<size_t>(num_seqs));
        std::vector<uint32_t> seq_lens_host(static_cast<size_t>(num_seqs));
        std::vector<uint32_t> query_lens_host(static_cast<size_t>(num_seqs));
        std::vector<uint32_t> tail_pos_host(static_cast<size_t>(num_slots));
        if (tokens > 0) {
            status =
                download_async(stream, positions_host.data(), positions.data,
                               static_cast<size_t>(tokens) * sizeof(uint32_t));
            if (status != KESTREL_OK) return status;
        }
        status =
            download_async(stream, seq_slots_host.data(), seq_slots.data,
                           static_cast<size_t>(num_seqs) * sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        status = download_async(stream, seq_lens_host.data(), seq_lens.data,
                                static_cast<size_t>(num_seqs) *
                                    sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        status =
            download_async(stream, query_lens_host.data(), query_lens.data,
                           static_cast<size_t>(num_seqs) * sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        status = download_async(stream, tail_pos_host.data(), tail_pos.data,
                                static_cast<size_t>(num_slots) *
                                    sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        /* Batch all metadata downloads into one stream synchronization. */
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) return status;
        for (uint32_t value : positions_host) {
            if (value >= max_positions) return KESTREL_ERR_INVALID_ARG;
        }
        std::vector<bool> seen_slots(static_cast<size_t>(num_slots), false);
        uint64_t total_queries = 0;
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const uint64_t slot = seq_slots_host[seq];
            if (slot >= num_slots || seen_slots[slot]) {
                return KESTREL_ERR_INVALID_ARG;
            }
            seen_slots[slot] = true;
            const uint64_t seq_len = seq_lens_host[seq];
            const uint64_t query_len = query_lens_host[seq];
            if (query_len > seq_len) return KESTREL_ERR_INVALID_ARG;
            const uint64_t prior = seq_len - query_len;
            const uint64_t complete_before = prior / args->compress_ratio;
            const uint64_t complete_after = seq_len / args->compress_ratio;
            if (complete_after > max_groups) return KESTREL_ERR_INVALID_ARG;
            const uint64_t prev_tail = prior % args->compress_ratio;
            if (prev_tail > 0 && tail_pos_host[slot] >= max_positions) {
                return KESTREL_ERR_INVALID_ARG;
            }
            const uint64_t new_groups = complete_after - complete_before;
            max_new_groups = std::max(max_new_groups, new_groups);
            total_queries += query_len;
            if (total_queries > tokens) return KESTREL_ERR_INVALID_ARG;
        }
        if (total_queries != tokens) return KESTREL_ERR_INVALID_ARG;
        if (tokens == 0) return KESTREL_OK;
    }
    uint64_t per_token_bytes = 0;
    status = checked_mul_u64(max_groups, sizeof(float), &per_token_bytes);
    if (status != KESTREL_OK) return status;
    uint64_t max_batch_tokens = 1;
    if (per_token_bytes <=
        static_cast<uint64_t>(kQsaSelectWorkspaceBudgetBytes)) {
        max_batch_tokens = static_cast<uint64_t>(
            kQsaSelectWorkspaceBudgetBytes / per_token_bytes);
    }
    if (max_batch_tokens > kQsaSelectMaxBatchTokens) {
        max_batch_tokens = kQsaSelectMaxBatchTokens;
    }
    const uint64_t batch_tokens = std::min(tokens, max_batch_tokens);
    uint64_t workspace_bytes_u64 = 0;
    status = checked_mul_u64(batch_tokens, per_token_bytes,
                             &workspace_bytes_u64);
    if (status != KESTREL_OK) return status;
    if (workspace_bytes_u64 >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t workspace_bytes =
        static_cast<size_t>(workspace_bytes_u64);
    std::unique_lock<std::mutex> lock;
    void* workspace = nullptr;
    if (!state_only) {
        lock = std::unique_lock<std::mutex>(stream->mutex);
        status = ensure_workspace_locked(stream, workspace_bytes, &workspace);
        if (status != KESTREL_OK) return status;
    }
    const int interleaved =
        (args->flags & KESTREL_QSA_INDEXER_FLAG_INTERLEAVED) != 0 ? 1 : 0;
    const bool fused_decode_prep =
        num_seqs == 1 && tokens > 0 && tokens <= 16 && num_slots >= 1 &&
        args->kv_heads == 1 && args->head_dim == 128 &&
        max_new_groups <= 32;
    if (fused_decode_prep) {
        status = launch_qsa_indexer_prep_decode(
            k_raw.data, k_norm.data,
            reinterpret_cast<const uint32_t*>(positions.data),
            reinterpret_cast<const float*>(cache.data),
            reinterpret_cast<const uint32_t*>(seq_slots.data),
            reinterpret_cast<const uint32_t*>(seq_lens.data),
            reinterpret_cast<const uint32_t*>(query_lens.data),
            pooled.data, tail.data,
            reinterpret_cast<uint32_t*>(tail_pos.data), q.dtype, tokens,
            max_groups, args->kv_heads, args->head_dim, args->compress_ratio,
            args->rotary_dim, max_positions, max_new_groups, interleaved,
            args->eps, stream->cuda_stream);
    } else {
        status = launch_qsa_indexer_pool(
            k_raw.data, k_norm.data,
            reinterpret_cast<const uint32_t*>(positions.data),
            reinterpret_cast<const float*>(cache.data),
            reinterpret_cast<const uint32_t*>(seq_slots.data),
            reinterpret_cast<const uint32_t*>(seq_lens.data),
            reinterpret_cast<const uint32_t*>(query_lens.data),
            pooled.data, tail.data,
            reinterpret_cast<const uint32_t*>(tail_pos.data), q.dtype, tokens,
            num_seqs, num_slots, max_groups, args->num_heads, args->kv_heads,
            args->head_dim, args->compress_ratio, args->rotary_dim,
            max_positions, max_new_groups, interleaved, args->eps,
            stream->cuda_stream);
        if (status != KESTREL_OK) return status;
        status = launch_qsa_indexer_tail_keys(
            k_raw.data, reinterpret_cast<const uint32_t*>(seq_slots.data),
            reinterpret_cast<const uint32_t*>(seq_lens.data),
            reinterpret_cast<const uint32_t*>(query_lens.data), tail.data,
            q.dtype, tokens, num_seqs, num_slots, args->kv_heads,
            args->head_dim, args->compress_ratio, stream->cuda_stream);
        if (status != KESTREL_OK) return status;
        status = launch_qsa_indexer_tail_pos(
            reinterpret_cast<const uint32_t*>(positions.data),
            reinterpret_cast<const uint32_t*>(seq_slots.data),
            reinterpret_cast<const uint32_t*>(seq_lens.data),
            reinterpret_cast<const uint32_t*>(query_lens.data),
            reinterpret_cast<uint32_t*>(tail_pos.data), tail.data, q.dtype,
            num_seqs, tokens, args->kv_heads, args->head_dim,
            args->compress_ratio, stream->cuda_stream);
    }
    if (status != KESTREL_OK) return status;
    if (state_only) return KESTREL_OK;
    return launch_qsa_indexer_select(
        q.data, pooled.data, reinterpret_cast<const uint32_t*>(seq_slots.data),
        reinterpret_cast<const uint32_t*>(seq_lens.data),
        reinterpret_cast<const uint32_t*>(query_lens.data),
        reinterpret_cast<int32_t*>(selected.data), q.dtype, tokens, num_seqs,
        num_slots, max_groups, args->num_heads, args->kv_heads, args->head_dim,
        args->compress_ratio, args->budget, selected_width,
        static_cast<float*>(workspace),
        workspace_bytes / sizeof(float), stream->cuda_stream);
}

KestrelStatus run_qsa_attention(const KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelQsaAttentionArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelQsaAttentionArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((args->flags & ~KESTREL_QSA_ATTENTION_FLAG_SUPPORTED_MASK) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const bool inputs_prevalidated =
        (args->flags & KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED) != 0;
    ViewRef q, k_cache, v_cache, out, block_table, seq_lens_view,
        query_lens_view, selected;
    status = parse_required_view(context, args->q, &q);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_cache, &k_cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->v_cache, &v_cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->block_table, &block_table);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->seq_lens, &seq_lens_view);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->query_lens, &query_lens_view);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->selected_indices, &selected);
    if (status != KESTREL_OK) return status;
    if (args->q.buffer == args->out.buffer) return KESTREL_ERR_INVALID_ARG;
    const bool quantized_cache =
        qsa_attention_int8_cache(k_cache, v_cache);
    status = require_float_dtype(q);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(out);
    if (status != KESTREL_OK) return status;
    if (out.dtype != q.dtype) return KESTREL_ERR_INVALID_ARG;
    if (quantized_cache) {
        if (k_cache.dtype != KESTREL_DTYPE_UINT8 ||
            v_cache.dtype != KESTREL_DTYPE_UINT8) {
            return KESTREL_ERR_INVALID_ARG;
        }
    } else {
        status = require_float_dtype(k_cache);
        if (status != KESTREL_OK) return status;
        status = require_float_dtype(v_cache);
        if (status != KESTREL_OK) return status;
        if (k_cache.dtype != q.dtype || v_cache.dtype != q.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    status = require_dtype(block_table, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(seq_lens_view, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(query_lens_view, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(selected, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    if (q.rank != 3 || out.rank != 3 || k_cache.rank != 4 ||
        v_cache.rank != 4 || block_table.rank != 2 ||
        seq_lens_view.rank != 1 || query_lens_view.rank != 1 ||
        selected.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t nq = args->num_q_heads;
    const uint64_t nkv = args->num_kv_heads;
    const uint64_t d = args->head_dim;
    const uint64_t block_size = args->block_size;
    if (nq == 0 || nkv == 0 || (nq % nkv) != 0 || d == 0 || block_size == 0 ||
        !std::isfinite(args->softmax_scale)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t num_tokens = q.shape[0];
    const uint64_t num_seqs = seq_lens_view.shape[0];
    const uint64_t num_blocks = k_cache.shape[0];
    const uint64_t max_blocks = block_table.shape[1];
    if (q.shape[1] != nq || q.shape[2] != d || out.shape[0] != num_tokens ||
        out.shape[1] != nq || out.shape[2] != d ||
        k_cache.shape[0] != v_cache.shape[0] ||
        k_cache.shape[1] != block_size || k_cache.shape[1] != v_cache.shape[1] ||
        k_cache.shape[2] != nkv || k_cache.shape[2] != v_cache.shape[2] ||
        k_cache.shape[3] != d || k_cache.shape[3] != v_cache.shape[3] ||
        block_table.shape[0] != num_seqs ||
        query_lens_view.shape[0] != num_seqs ||
        selected.shape[0] != num_tokens || selected.shape[1] == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t selected_width = selected.shape[1];
    if (d > 1024) return KESTREL_ERR_UNSUPPORTED;
    const uint64_t attention_shared_floats = 16 + 8 * d;
    if (attention_shared_floats * sizeof(float) >
        device_max_dynamic_shared_bytes(context->device_index)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (num_tokens > static_cast<uint64_t>(std::numeric_limits<unsigned>::max())) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (num_tokens > 0 && num_seqs == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!is_stream_capturing(stream) && !inputs_prevalidated &&
        num_tokens > 1) {
        std::vector<uint32_t> seq_lens(static_cast<size_t>(num_seqs));
        std::vector<uint32_t> query_lens(static_cast<size_t>(num_seqs));
        if (num_seqs > 0) {
            status =
                download_async(stream, seq_lens.data(), seq_lens_view.data,
                               static_cast<size_t>(num_seqs) *
                                   sizeof(uint32_t));
            if (status != KESTREL_OK) return status;
            status =
                download_async(stream, query_lens.data(),
                               query_lens_view.data,
                               static_cast<size_t>(num_seqs) *
                                   sizeof(uint32_t));
            if (status != KESTREL_OK) return status;
        }
        uint64_t table_len = 0;
        status = checked_mul_u64(num_seqs, max_blocks, &table_len);
        if (status != KESTREL_OK) return status;
        if (table_len >
            std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        std::vector<int32_t> block_table_values(
            static_cast<size_t>(table_len));
        if (table_len > 0) {
            status = download_async(
                stream, block_table_values.data(), block_table.data,
                static_cast<size_t>(table_len) * sizeof(int32_t));
            if (status != KESTREL_OK) return status;
        }
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) return status;
        uint64_t max_kv = 0;
        status = checked_mul_u64(max_blocks, block_size, &max_kv);
        if (status != KESTREL_OK) return status;
        uint64_t total_queries = 0;
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const uint64_t seq_len = seq_lens[seq];
            const uint64_t query_len = query_lens[seq];
            if (query_len > seq_len || seq_len > max_kv) {
                return KESTREL_ERR_INVALID_ARG;
            }
            total_queries += query_len;
            if (total_queries > num_tokens) return KESTREL_ERR_INVALID_ARG;
            const uint64_t needed =
                seq_len == 0 ? 0 : ((seq_len - 1) / block_size + 1);
            const uint64_t row = seq * max_blocks;
            for (uint64_t block = 0; block < needed; ++block) {
                const int32_t block_id = block_table_values[row + block];
                if (block_id < 0 ||
                    static_cast<uint64_t>(block_id) >= num_blocks) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        if (total_queries != num_tokens) return KESTREL_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) return KESTREL_OK;
    uint64_t pairs = 0;
    status = checked_mul_u64(num_tokens, nq, &pairs);
    if (status != KESTREL_OK) return status;
    int sm_count = 0;
    cudaError_t attribute_error = cudaDeviceGetAttribute(
        &sm_count, cudaDevAttrMultiProcessorCount, context->device_index);
    if (attribute_error != cudaSuccess) {
        return cuda_to_status(attribute_error);
    }
    if (quantized_cache) {
        return dispatch_qsa_attention_int8(
            context, stream, args, q, k_cache, v_cache, out, block_table,
            seq_lens_view, query_lens_view, selected, num_tokens, num_seqs,
            max_blocks, num_blocks, nq, nkv, d, block_size, selected_width,
            args->softmax_scale, sm_count);
    }
    /* Tensor-core prefill paths (8-query union MMA for dense small contexts,
     * direct-selected per-query MMA otherwise) handle the Qwen4 35B geometry
     * (d=256, 16 q heads, 2 kv heads) for 16-bit dtypes, one sequence,
     * tokens >= 8, and any 32-bit cache row count (including 64K contexts).
     * Both are non-split kernels; keep split planning for the GQA fallback
     * used by smaller decode batches. */
    uint64_t mma_max_kv = 0;
    const bool mma_prefill =
        (q.dtype == KESTREL_DTYPE_F16 || q.dtype == KESTREL_DTYPE_BF16) &&
        d == 256 && nq == 16 && nkv == 2 && num_seqs == 1 &&
        num_tokens >= 8 &&
        checked_mul_u64(max_blocks, block_size, &mma_max_kv) == KESTREL_OK &&
        mma_max_kv > 0 && mma_max_kv <= 0xFFFFFFFEull;
    uint64_t split_count = 1;
    if (!mma_prefill) {
        /* The GQA attention kernel groups 4 q-heads per block and kv-head
         * subgroup, so its natural parallel unit count is smaller than
         * num_tokens * num_q_heads; plan splits against those block units
         * so decode / verify keep the device busy. */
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
        split_count = qsa_attention_choose_splits(
            split_units, selected_width, d,
            sm_count > 0 ? static_cast<uint64_t>(sm_count) : 0);
    }
    void* split_workspace = nullptr;
    size_t split_workspace_floats = 0;
    std::unique_lock<std::mutex> lock(stream->mutex, std::defer_lock);
    if (split_count > 1) {
        const uint64_t workspace_floats =
            qsa_attention_split_workspace_floats(pairs, split_count, d);
        if (workspace_floats == 0 ||
            workspace_floats >
                static_cast<uint64_t>(
                    std::numeric_limits<size_t>::max() / sizeof(float))) {
            split_count = 1;
        } else {
            lock.lock();
            status = ensure_workspace_locked(
                stream, static_cast<size_t>(workspace_floats) * sizeof(float),
                &split_workspace);
            if (status == KESTREL_ERR_OUT_OF_MEMORY) {
                /* Fall back to the unsplit kernel if partials cannot fit. */
                split_count = 1;
                split_workspace = nullptr;
                split_workspace_floats = 0;
            } else if (status != KESTREL_OK) {
                return status;
            } else {
                split_workspace_floats =
                    static_cast<size_t>(workspace_floats);
            }
        }
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_qsa_attention(
        q.data, k_cache.data, v_cache.data, out.data,
        reinterpret_cast<const int32_t*>(block_table.data),
        reinterpret_cast<const uint32_t*>(seq_lens_view.data),
        reinterpret_cast<const uint32_t*>(query_lens_view.data),
        reinterpret_cast<const int32_t*>(selected.data), q.dtype, num_tokens,
        num_seqs, max_blocks, num_blocks, nq, nkv, d, block_size,
        selected_width, args->softmax_scale, split_count,
        split_count > 1 ? static_cast<float*>(split_workspace) : nullptr,
        split_workspace_floats, stream->cuda_stream);
}

}  // namespace

KestrelStatus api_qsa_indexer(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelQsaIndexerArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_qsa_indexer(context, stream, args);
    });
}

KestrelStatus api_qsa_attention(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelQsaAttentionArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_qsa_attention(context, stream, args);
    });
}

}  // namespace kestrel_nvidia