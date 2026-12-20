#include "api_functions.h"

#include "glimmer_kernels.h"
#include "kestrel_glimmer_ext_v1.h"
#include "validation.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace kestrel_nvidia {

namespace {

struct GlimmerQuantLayout {
    uint64_t groups = 0;
    uint64_t data_bytes_per_group = 0;
    uint64_t row_bytes = 0;
};

KestrelStatus glimmer_quant_layout(uint32_t head_dim,
                                  uint32_t quant_kind,
                                  GlimmerQuantLayout* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (head_dim == 0 || (head_dim % 32u) != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t data_bytes_per_group = 0;
    if (quant_kind == KESTREL_GLIMMER_KV_QUANT_INT8 ||
        quant_kind == KESTREL_GLIMMER_KV_QUANT_FP8) {
        data_bytes_per_group = 32;
    } else if (quant_kind == KESTREL_GLIMMER_KV_QUANT_W4) {
        data_bytes_per_group = 16;
    } else {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t groups = static_cast<uint64_t>(head_dim) / 32ull;
    uint64_t scale_bytes = 0;
    uint64_t data_bytes = 0;
    KestrelStatus status = checked_mul_u64(groups, 2, &scale_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    status = checked_mul_u64(groups, data_bytes_per_group, &data_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    out->groups = groups;
    out->data_bytes_per_group = data_bytes_per_group;
    out->row_bytes = scale_bytes + data_bytes;
    return KESTREL_OK;
}

KestrelStatus glimmer_cache_bytes(uint64_t num_blocks,
                                 uint64_t block_size,
                                 uint64_t num_kv_heads,
                                 const GlimmerQuantLayout& layout,
                                 uint64_t* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t value = 0;
    KestrelStatus status = checked_mul_u64(num_blocks, block_size, &value);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    status = checked_mul_u64(value, num_kv_heads, &value);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    status = checked_mul_u64(value, layout.row_bytes, &value);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    *out = value;
    return KESTREL_OK;
}

KestrelStatus check_args_header(const void* args,
                               uint32_t struct_size,
                               uint32_t flags,
                               uint32_t allowed_flags,
                               uint64_t required_size) {
    if (args == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (struct_size < required_size) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((flags & ~allowed_flags) != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus expect_shape1(const ViewRef& view, uint64_t d0) {
    if (view.rank != 1 || view.shape[0] != d0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus expect_shape2(const ViewRef& view, uint64_t d0, uint64_t d1) {
    if (view.rank != 2 || view.shape[0] != d0 || view.shape[1] != d1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus expect_shape3(const ViewRef& view,
                           uint64_t d0,
                           uint64_t d1,
                           uint64_t d2) {
    if (view.rank != 3 || view.shape[0] != d0 || view.shape[1] != d1 ||
        view.shape[2] != d2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus run_logit_softcap(const KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelGlimmerLogitSoftcapArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    if (args == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = check_args_header(args, args->struct_size, args->flags, 0u,
                               sizeof(KestrelGlimmerLogitSoftcapArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef input;
    ViewRef out;
    status = parse_required_view(context, args->input, &input);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_float_dtype(input);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_float_dtype(out);
    if (status != KESTREL_OK) {
        return status;
    }
    if (out.dtype != input.dtype) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (input.rank != 2 || out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t rows = input.shape[0];
    const uint64_t vocab = input.shape[1];
    if (vocab == 0 || out.shape[0] != rows || out.shape[1] != vocab) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!std::isfinite(args->cap) || args->cap <= 0.0f ||
        !std::isfinite(args->multiplier)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(out, input)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return KESTREL_OK;
    }
    uint64_t count = 0;
    status = checked_mul_u64(rows, vocab, &count);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) {
        return status;
    }
    return launch_glimmer_logit_softcap(input.dtype, input.data, out.data,
                                        count, args->cap, args->multiplier,
                                        stream->cuda_stream);
}

KestrelStatus run_kv_write_quant(const KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelGlimmerKvWriteQuantArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    if (args == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = check_args_header(args, args->struct_size, args->flags, 0u,
                               sizeof(KestrelGlimmerKvWriteQuantArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef k;
    ViewRef v;
    ViewRef k_cache;
    ViewRef v_cache;
    ViewRef slot_mapping;
    status = parse_required_view(context, args->k, &k);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, args->v, &v);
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
    status = parse_required_view(context, args->slot_mapping, &slot_mapping);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_float_dtype(k);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_float_dtype(v);
    if (status != KESTREL_OK) {
        return status;
    }
    if (v.dtype != k.dtype) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(k_cache, KESTREL_DTYPE_UINT8);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(v_cache, KESTREL_DTYPE_UINT8);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(slot_mapping, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) {
        return status;
    }
    if (k.rank != 3 || v.rank != 3 || k_cache.rank != 1 ||
        v_cache.rank != 1 || slot_mapping.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->num_blocks == 0 || args->block_size == 0 ||
        args->num_kv_heads == 0 || args->head_dim == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    GlimmerQuantLayout layout;
    status = glimmer_quant_layout(args->head_dim, args->quant_kind, &layout);
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t tokens_u = k.shape[0];
    if (tokens_u != static_cast<uint64_t>(args->num_tokens)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = expect_shape3(k, tokens_u, args->num_kv_heads, args->head_dim);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape3(v, tokens_u, args->num_kv_heads, args->head_dim);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape1(slot_mapping, tokens_u);
    if (status != KESTREL_OK) {
        return status;
    }
    uint64_t expected_cache_bytes = 0;
    status = glimmer_cache_bytes(args->num_blocks, args->block_size,
                                 args->num_kv_heads, layout,
                                 &expected_cache_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape1(k_cache, expected_cache_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape1(v_cache, expected_cache_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    if (overlaps(k_cache, v_cache) || overlaps(k_cache, k) ||
        overlaps(k_cache, v) || overlaps(k_cache, slot_mapping) ||
        overlaps(v_cache, k) || overlaps(v_cache, v) ||
        overlaps(v_cache, slot_mapping)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t total_slots = static_cast<uint64_t>(args->num_blocks) *
                                 static_cast<uint64_t>(args->block_size);
    if (tokens_u > 0) {
        if (tokens_u >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                  sizeof(int32_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        if (!is_stream_capturing(stream)) {
            std::vector<int32_t> slots(static_cast<size_t>(tokens_u));
            status = download_sync(stream, slots.data(), slot_mapping.data,
                                   static_cast<size_t>(tokens_u) * sizeof(int32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            for (uint64_t index = 0; index < tokens_u; ++index) {
                const int32_t slot = slots[static_cast<size_t>(index)];
                if (slot < 0 || static_cast<uint64_t>(slot) >= total_slots) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        /* During stream capture the host validation read above is skipped
         * because it requires a D2H copy and synchronization. Capture callers
         * (Muse-Glimmer prepare_forward_step) validate slot_mapping on the
         * host before capture and the kernel bounds-checks slots defensively. */
    }
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) {
        return status;
    }
    return launch_glimmer_kv_write_quant(
        k.dtype, k.data, v.data, k_cache.data, v_cache.data,
        slot_mapping.data, tokens_u, args->num_blocks, args->block_size,
        args->num_kv_heads, args->head_dim, args->quant_kind,
        stream->cuda_stream);
}

KestrelStatus run_paged_attention_quant(
    const KestrelContext* context,
    KestrelStream* stream,
    const KestrelGlimmerPagedAttentionQuantArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    if (args == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = check_args_header(
        args, args->struct_size, args->flags,
        KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL,
        sizeof(KestrelGlimmerPagedAttentionQuantArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    if (args->flags != KESTREL_GLIMMER_ATTENTION_FLAG_CAUSAL) {
        return KESTREL_ERR_INVALID_ARG;
    }
    ViewRef q;
    ViewRef k_cache;
    ViewRef v_cache;
    ViewRef out;
    ViewRef block_table;
    ViewRef seq_lens_view;
    OptionalView query;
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
    status = parse_optional_view(context, args->query_lens, &query);
    if (status != KESTREL_OK) {
        return status;
    }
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
    status = require_dtype(k_cache, KESTREL_DTYPE_UINT8);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(v_cache, KESTREL_DTYPE_UINT8);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(block_table, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_dtype(seq_lens_view, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) {
        return status;
    }
    if (query.has_value) {
        status = require_dtype(query.view, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    if (args->num_q_heads == 0 || args->num_kv_heads == 0 ||
        (args->num_q_heads % args->num_kv_heads) != 0u ||
        args->head_dim == 0 || args->block_size == 0 ||
        args->num_blocks == 0 || !std::isfinite(args->softmax_scale)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (q.rank != 3 || out.rank != 3 || k_cache.rank != 1 ||
        v_cache.rank != 1 || block_table.rank != 2 ||
        seq_lens_view.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    GlimmerQuantLayout layout;
    status = glimmer_quant_layout(args->head_dim, args->quant_kind, &layout);
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t tokens_u = q.shape[0];
    const uint64_t max_blocks = block_table.shape[1];
    const uint64_t num_seqs = seq_lens_view.shape[0];
    status = expect_shape3(q, tokens_u, args->num_q_heads, args->head_dim);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape3(out, tokens_u, args->num_q_heads, args->head_dim);
    if (status != KESTREL_OK) {
        return status;
    }
    uint64_t expected_cache_bytes = 0;
    status = glimmer_cache_bytes(args->num_blocks, args->block_size,
                                 args->num_kv_heads, layout,
                                 &expected_cache_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape1(k_cache, expected_cache_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape1(v_cache, expected_cache_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    status = expect_shape1(seq_lens_view, num_seqs);
    if (status != KESTREL_OK) {
        return status;
    }
    if (block_table.shape[0] != num_seqs || max_blocks == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (query.has_value) {
        status = expect_shape1(query.view, num_seqs);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    if (overlaps(k_cache, v_cache) || overlaps(out, q) ||
        overlaps(out, k_cache) || overlaps(out, v_cache) ||
        overlaps(out, block_table) || overlaps(out, seq_lens_view) ||
        (query.has_value && overlaps(out, query.view))) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const bool decode = !query.has_value;
    if (decode && tokens_u != num_seqs) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t table_len = 0;
    status = checked_mul_u64(num_seqs, max_blocks, &table_len);
    if (status != KESTREL_OK) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    if (table_len >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                  sizeof(int32_t)) ||
        num_seqs >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                  sizeof(uint32_t))) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    if (!is_stream_capturing(stream)) {
        std::vector<uint32_t> seq_lens(static_cast<size_t>(num_seqs));
        if (num_seqs > 0) {
            status =
                download_async(stream, seq_lens.data(), seq_lens_view.data,
                               static_cast<size_t>(num_seqs) * sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
        }
        std::vector<uint32_t> query_lens;
        if (query.has_value && num_seqs > 0) {
            query_lens.resize(static_cast<size_t>(num_seqs));
            status = download_async(
                stream, query_lens.data(), query.view.data,
                static_cast<size_t>(num_seqs) * sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
        }
        std::vector<int32_t> block_table_values(static_cast<size_t>(table_len));
        if (table_len > 0) {
            status = download_async(
                stream, block_table_values.data(), block_table.data,
                static_cast<size_t>(table_len) * sizeof(int32_t));
            if (status != KESTREL_OK) {
                return status;
            }
        }
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t max_kv = 0;
        status = checked_mul_u64(max_blocks, args->block_size, &max_kv);
        if (status != KESTREL_OK) {
            return status;
        }
        if (decode) {
            for (uint64_t seq = 0; seq < num_seqs; ++seq) {
                const uint64_t seq_len = seq_lens[static_cast<size_t>(seq)];
                if (seq_len == 0 || seq_len > max_kv) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        } else {
            uint64_t total_query = 0;
            for (uint64_t seq = 0; seq < num_seqs; ++seq) {
                const uint64_t seq_len = seq_lens[static_cast<size_t>(seq)];
                const uint64_t query_len =
                    query_lens[static_cast<size_t>(seq)];
                if (seq_len < query_len || seq_len > max_kv) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                if (total_query >
                    std::numeric_limits<uint64_t>::max() - query_len) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                total_query += query_len;
            }
            if (total_query != tokens_u) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        for (uint64_t seq = 0; seq < num_seqs; ++seq) {
            const uint64_t seq_len = seq_lens[static_cast<size_t>(seq)];
            const uint64_t needed =
                seq_len == 0
                    ? 0
                    : ((seq_len - 1) / args->block_size + 1);
            const uint64_t row = seq * max_blocks;
            for (uint64_t block = 0; block < needed; ++block) {
                const int32_t block_id =
                    block_table_values[static_cast<size_t>(row + block)];
                if (block_id < 0 ||
                    static_cast<uint64_t>(block_id) >= args->num_blocks) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
    }
    /* During stream capture the metadata D2H validation above is skipped
     * because it requires host copies and synchronization. Capture callers
     * (Muse-Glimmer prepare_forward_step) validate seq_lens/block_table on the
     * host before capture, and the kernel reads those device buffers directly. */
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    GlimmerAttentionParams p{};
    p.q = q.data;
    p.k_cache = k_cache.data;
    p.v_cache = v_cache.data;
    p.out = out.data;
    p.block_table = reinterpret_cast<const int32_t*>(block_table.data);
    p.seq_lens = reinterpret_cast<const uint32_t*>(seq_lens_view.data);
    p.query_lens = query.has_value
                       ? reinterpret_cast<const uint32_t*>(query.view.data)
                       : nullptr;
    p.num_tokens = tokens_u;
    p.num_seqs = num_seqs;
    p.max_blocks = max_blocks;
    p.num_blocks = args->num_blocks;
    p.num_q_heads = args->num_q_heads;
    p.num_kv_heads = args->num_kv_heads;
    p.head_dim = args->head_dim;
    p.block_size = args->block_size;
    p.groups = layout.groups;
    p.data_bytes_per_group = layout.data_bytes_per_group;
    p.row_bytes = layout.row_bytes;
    p.dtype = q.dtype;
    p.quant_kind = args->quant_kind;
    p.softmax_scale = args->softmax_scale;
    p.sliding_window = args->sliding_window;
    p.decode = decode ? 1 : 0;
    status = activate_context(context);
    if (status != KESTREL_OK) {
        return status;
    }
    return launch_glimmer_paged_attention_quant(p, stream->cuda_stream);
}

}  // namespace

KestrelStatus api_logit_softcap(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelGlimmerLogitSoftcapArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_logit_softcap(context, stream, args);
    });
}

KestrelStatus api_kv_write_quant(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelGlimmerKvWriteQuantArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_kv_write_quant(context, stream, args);
    });
}

KestrelStatus api_paged_attention_quant(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelGlimmerPagedAttentionQuantArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_paged_attention_quant(context, stream, args);
    });
}

}  // namespace kestrel_nvidia