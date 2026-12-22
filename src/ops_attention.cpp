#include "api_functions.h"

#include "kernels.h"
#include "kernels_kv_int8.h"
#include "validation.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

namespace {

KestrelStatus run_attention(const KestrelContext* context,
                           KestrelStream* stream,
                           const KestrelAttentionArgs* args,
                           bool decode) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    if (args == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->struct_size < sizeof(KestrelAttentionArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((args->flags & ~KESTREL_ATTENTION_FLAG_SUPPORTED_MASK) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const bool causal = (args->flags & KESTREL_ATTENTION_FLAG_CAUSAL) != 0;
    const bool inputs_prevalidated =
        (args->flags & KESTREL_ATTENTION_FLAG_INPUTS_PREVALIDATED) != 0;
    ViewRef q;
    ViewRef k_cache;
    ViewRef v_cache;
    ViewRef out;
    ViewRef block_table;
    ViewRef seq_lens_view;
    status = parse_required_view(context, args->q, &q);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, args->k_cache, &k_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, args->v_cache, &v_cache);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, args->block_table, &block_table);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, args->seq_lens, &seq_lens_view);
    if (status != KESTREL_OK) {
        return status;
    }
    if (args->q.buffer == args->out.buffer) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const bool quantized_cache =
        k_cache.dtype == KESTREL_DTYPE_UINT8 ||
        v_cache.dtype == KESTREL_DTYPE_UINT8;
    status = require_float_dtype(q);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_float_dtype(out);
    if (status != KESTREL_OK) {
        return status;
    }
    if (out.dtype != q.dtype) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (quantized_cache) {
        if (k_cache.dtype != KESTREL_DTYPE_UINT8 ||
            v_cache.dtype != KESTREL_DTYPE_UINT8) {
            return KESTREL_ERR_INVALID_ARG;
        }
    } else {
        status = require_float_dtype(k_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(v_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        if (k_cache.dtype != q.dtype || v_cache.dtype != q.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (q.rank != 3 || out.rank != 3 || k_cache.rank != 4 ||
        v_cache.rank != 4 || block_table.rank != 2 || seq_lens_view.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (q.shape[i] != out.shape[i]) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    for (size_t i = 0; i < 4; ++i) {
        if (k_cache.shape[i] != v_cache.shape[i]) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    status = require_dtype(block_table, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_dtype(seq_lens_view, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t nq = args->num_q_heads;
    const uint64_t nkv = args->num_kv_heads;
    const uint64_t hd = args->head_dim;
    const uint64_t block_size = args->block_size;
    if (nq == 0 || nkv == 0 || (nq % nkv) != 0 || hd == 0 ||
        block_size == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!std::isfinite(args->softmax_scale)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (q.shape[1] != nq || q.shape[2] != hd ||
        k_cache.shape[1] != block_size || k_cache.shape[2] != nkv ||
        k_cache.shape[3] != hd) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t num_tokens = q.shape[0];
    const uint64_t num_seqs = seq_lens_view.shape[0];
    if (block_table.shape[0] != num_seqs) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t max_blocks = block_table.shape[1];
    const uint64_t num_blocks = k_cache.shape[0];
    KvInt8LayoutInfo int8_layout{};
    if (quantized_cache) {
        if (!kv_int8_layout(nkv, hd, &int8_layout)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t cache_rows = 0;
        status = checked_mul_u64(num_blocks, block_size, &cache_rows);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t cache_bytes = 0;
        status = checked_mul_u64(cache_rows, int8_layout.token_bytes,
                                 &cache_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args->k_cache.buffer == nullptr ||
            args->v_cache.buffer == nullptr ||
            args->k_cache.byte_offset > args->k_cache.buffer->bytes ||
            cache_bytes >
                args->k_cache.buffer->bytes - args->k_cache.byte_offset ||
            args->v_cache.byte_offset > args->v_cache.buffer->bytes ||
            cache_bytes >
                args->v_cache.buffer->bytes - args->v_cache.byte_offset) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (num_seqs > static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                         sizeof(uint32_t))) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    if (decode && num_tokens != num_seqs) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!decode && num_tokens > 0 && num_seqs == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    ViewRef query_view;
    if (!decode) {
        status = parse_required_view(context, args->query_lens, &query_view);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(query_view, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) {
            return status;
        }
        if (query_view.rank != 1 || query_view.shape[0] != num_seqs) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!is_stream_capturing(stream) && !inputs_prevalidated) {
        std::vector<uint32_t> seq_lens(static_cast<size_t>(num_seqs));
        status = download_async(stream, seq_lens.data(), seq_lens_view.data,
                                static_cast<size_t>(num_seqs) *
                                    sizeof(uint32_t));
        if (status != KESTREL_OK) {
            return status;
        }
        std::vector<uint32_t> query_lens;
        if (!decode) {
            query_lens.resize(static_cast<size_t>(num_seqs));
            status =
                download_async(stream, query_lens.data(), query_view.data,
                               static_cast<size_t>(num_seqs) *
                                   sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
        }
        uint64_t table_len = 0;
        status = checked_mul_u64(num_seqs, max_blocks, &table_len);
        if (status != KESTREL_OK) {
            return status;
        }
        if (table_len >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                  sizeof(int32_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        std::vector<int32_t> block_table_values(
            static_cast<size_t>(table_len));
        status =
            download_async(stream, block_table_values.data(),
                           block_table.data,
                           static_cast<size_t>(table_len) * sizeof(int32_t));
        if (status != KESTREL_OK) {
            return status;
        }
        /* Validate metadata after a single stream synchronization. */
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t max_kv = 0;
        status = checked_mul_u64(max_blocks, block_size, &max_kv);
        if (status != KESTREL_OK) {
            return status;
        }
        if (!decode) {
            uint64_t total_query = 0;
            for (uint64_t seq = 0; seq < num_seqs; ++seq) {
                const uint64_t seq_len = seq_lens[seq];
                const uint64_t query_len = query_lens[seq];
                if (seq_len < query_len || seq_len > max_kv) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                if (total_query >
                    std::numeric_limits<uint64_t>::max() - query_len) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                total_query += query_len;
            }
            if (total_query != num_tokens) {
                return KESTREL_ERR_INVALID_ARG;
            }
        } else {
            for (uint64_t seq = 0; seq < num_seqs; ++seq) {
                const uint64_t seq_len = seq_lens[seq];
                if (seq_len == 0 || seq_len > max_kv) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const uint64_t seq_len = seq_lens[seq];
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
    }
    const uint8_t* query_data = decode ? nullptr : query_view.data;
    if (num_tokens == 0) {
        return KESTREL_OK;
    }
    if (quantized_cache) {
        if (decode) {
            return launch_paged_attention_decode_int8(
                q.data, k_cache.data, v_cache.data, out.data,
                reinterpret_cast<const int32_t*>(block_table.data),
                reinterpret_cast<const uint32_t*>(seq_lens_view.data), q.dtype,
                num_tokens, max_blocks, num_blocks, nq, nkv, hd, block_size,
                args->softmax_scale, args->sliding_window, causal ? 1 : 0,
                stream->cuda_stream);
        }
        return launch_paged_attention_prefill_int8(
            q.data, k_cache.data, v_cache.data, out.data,
            reinterpret_cast<const int32_t*>(block_table.data),
            reinterpret_cast<const uint32_t*>(seq_lens_view.data),
            reinterpret_cast<const uint32_t*>(query_data), q.dtype, num_tokens,
            num_seqs, max_blocks, num_blocks, nq, nkv, hd, block_size,
            args->softmax_scale, args->sliding_window, causal ? 1 : 0,
            stream->cuda_stream);
    }
    uint64_t pairs = 0;
    status = checked_mul_u64(num_tokens, nq, &pairs);
    if (status != KESTREL_OK) {
        return status;
    }
    if (pairs > std::numeric_limits<size_t>::max() / (3 * sizeof(double))) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t workspace_bytes =
        static_cast<size_t>(pairs) * 3 * sizeof(double);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream, workspace_bytes, &workspace);
    if (status != KESTREL_OK) {
        return status;
    }
    if (decode) {
        return launch_paged_attention_decode(
            q.data, k_cache.data, v_cache.data, out.data,
            reinterpret_cast<const int32_t*>(block_table.data),
            reinterpret_cast<const uint32_t*>(seq_lens_view.data), q.dtype,
            num_tokens, max_blocks, num_blocks, nq, nkv, hd, block_size,
            args->softmax_scale, args->sliding_window, causal ? 1 : 0,
            static_cast<double*>(workspace), stream->cuda_stream);
    }
    return launch_paged_attention_prefill(
        q.data, k_cache.data, v_cache.data, out.data,
        reinterpret_cast<const int32_t*>(block_table.data),
        reinterpret_cast<const uint32_t*>(seq_lens_view.data),
        reinterpret_cast<const uint32_t*>(query_data), q.dtype, num_tokens,
        num_seqs, max_blocks, num_blocks, nq, nkv, hd, block_size,
        args->softmax_scale, args->sliding_window, causal ? 1 : 0,
        static_cast<double*>(workspace), stream->cuda_stream);
}

}  // namespace

KestrelStatus api_paged_attention_prefill(KestrelContext* context,
                                         KestrelStream* stream,
                                         const KestrelAttentionArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_attention(context, stream, args, false);
    });
}

KestrelStatus api_paged_attention_decode(KestrelContext* context,
                                        KestrelStream* stream,
                                        const KestrelAttentionArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_attention(context, stream, args, true);
    });
}

}  // namespace kestrel_nvidia
