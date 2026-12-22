#include "api_functions.h"

#include "kernels.h"
#include "kestrel_qwen4_ext_v1.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

KestrelStatus api_ple_forward(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelPleForwardArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelPleForwardArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_PLE_FLAG_SUPPORTED_MASK) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool inputs_prevalidated =
            (args->flags & KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED) != 0;
        ViewRef hyper;
        ViewRef ngram_rows;
        ViewRef norm_key;
        ViewRef norm_query;
        ViewRef norm_conv;
        ViewRef conv_weight;
        ViewRef out;
        ViewRef conv_state;
        ViewRef seq_slots;
        ViewRef query_lens_view;
#define KESTREL_PARSE_REQ(field, var)                                      \
    do {                                                                  \
        status = parse_required_view(context, args->field, &var);         \
        if (status != KESTREL_OK) {                                        \
            return status;                                                \
        }                                                                 \
    } while (0)
        KESTREL_PARSE_REQ(hyper, hyper);
        KESTREL_PARSE_REQ(ngram_rows, ngram_rows);
        KESTREL_PARSE_REQ(norm_key, norm_key);
        KESTREL_PARSE_REQ(norm_query, norm_query);
        KESTREL_PARSE_REQ(norm_conv, norm_conv);
        KESTREL_PARSE_REQ(conv_weight, conv_weight);
        KESTREL_PARSE_REQ(out, out);
        KESTREL_PARSE_REQ(conv_state, conv_state);
        KESTREL_PARSE_REQ(seq_slots, seq_slots);
        KESTREL_PARSE_REQ(query_lens, query_lens_view);
#undef KESTREL_PARSE_REQ
        status = require_float_dtype(hyper);
        if (status != KESTREL_OK) {
            return status;
        }
        const ViewRef* same_dtype_views[] = {
            &norm_key, &norm_query, &norm_conv, &conv_weight, &out,
            &conv_state};
        for (const ViewRef* view : same_dtype_views) {
            status = require_float_dtype(*view);
            if (status != KESTREL_OK) {
                return status;
            }
            if (view->dtype != hyper.dtype) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (ngram_rows.dtype != KESTREL_DTYPE_UINT32 ||
            seq_slots.dtype != KESTREL_DTYPE_UINT32 ||
            query_lens_view.dtype != KESTREL_DTYPE_UINT32) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightRef key_weight;
        WeightRef value_weight;
        WeightRef table_weight;
        status = parse_weight_ref(context, args->key_weight, &key_weight);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_weight_ref(context, args->value_weight, &value_weight);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_weight_ref(context, args->table_weight, &table_weight);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t hc = args->hc_count;
        const uint64_t hidden = args->hidden_size;
        const uint64_t ngram_heads = args->ngram_heads;
        const uint64_t head_dim = args->head_dim_per_ngram;
        const uint64_t kernel = args->ple_conv_kernel;
        const uint64_t dilation = args->conv_dilation;
        if (hc == 0 || hidden == 0 || ngram_heads == 0 || head_dim == 0 ||
            kernel == 0 || dilation == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (!std::isfinite(args->eps) || args->eps < 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t channel = 0;
        uint64_t embed_dim = 0;
        uint64_t history = 0;
        status = checked_mul_u64(hc, hidden, &channel);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(ngram_heads, head_dim, &embed_dim);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(kernel - 1, dilation, &history);
        if (status != KESTREL_OK) {
            return status;
        }
        if (hyper.rank != 2 || conv_state.rank != 3) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = hyper.shape[0];
        const uint64_t num_slots = conv_state.shape[0];
        if (expect_shape(hyper, {tokens, channel}) != KESTREL_OK ||
            expect_shape(conv_state, {num_slots, channel, history}) !=
                KESTREL_OK ||
            expect_weight_shape(key_weight, channel, embed_dim) != KESTREL_OK ||
            expect_weight_shape(value_weight, hidden, embed_dim) !=
                KESTREL_OK ||
            table_weight.cols != head_dim) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (ngram_rows.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (expect_shape(ngram_rows, {tokens, ngram_heads}) != KESTREL_OK ||
            expect_shape(out, {tokens, channel}) != KESTREL_OK ||
            expect_shape(norm_key, {channel}) != KESTREL_OK ||
            expect_shape(norm_query, {channel}) != KESTREL_OK ||
            expect_shape(norm_conv, {channel}) != KESTREL_OK ||
            expect_shape(conv_weight, {channel, kernel}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (seq_slots.rank != 1 || query_lens_view.rank != 1) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t num_seqs = seq_slots.shape[0];
        if (expect_shape(query_lens_view, {num_seqs}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens > 0 && num_seqs == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (num_seqs >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                  sizeof(uint32_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const bool capturing = is_stream_capturing(stream);
        const bool skip_metadata =
            capturing || inputs_prevalidated || tokens <= 1;
        std::vector<uint32_t> slot_values;
        std::vector<uint32_t> lens_values;
        if (!skip_metadata) {
            uint64_t ngram_count = 0;
            status = checked_mul_u64(tokens, ngram_heads, &ngram_count);
            if (status != KESTREL_OK) {
                return status;
            }
            if (ngram_count >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                      sizeof(uint32_t))) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            std::vector<uint32_t> ngram_values(
                static_cast<size_t>(ngram_count));
            slot_values.resize(static_cast<size_t>(num_seqs));
            lens_values.resize(static_cast<size_t>(num_seqs));
            status = download_async(stream, slot_values.data(), seq_slots.data,
                                    static_cast<size_t>(num_seqs) *
                                        sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            status = download_async(stream, lens_values.data(),
                                    query_lens_view.data,
                                    static_cast<size_t>(num_seqs) *
                                        sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            if (ngram_count > 0) {
                status = download_async(stream, ngram_values.data(),
                                        ngram_rows.data,
                                        static_cast<size_t>(ngram_count) *
                                            sizeof(uint32_t));
                if (status != KESTREL_OK) {
                    return status;
                }
            }
            if (num_seqs > 0 || ngram_count > 0) {
                status = stream_synchronize(stream);
                if (status != KESTREL_OK) {
                    return status;
                }
            }
            for (uint32_t slot : slot_values) {
                if (static_cast<uint64_t>(slot) >= num_slots) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
            std::vector<uint32_t> sorted_slots = slot_values;
            std::sort(sorted_slots.begin(), sorted_slots.end());
            for (size_t i = 1; i < sorted_slots.size(); ++i) {
                if (sorted_slots[i] == sorted_slots[i - 1]) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
            uint64_t total_tokens = 0;
            for (uint32_t length : lens_values) {
                if (total_tokens >
                    std::numeric_limits<uint64_t>::max() - length) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                total_tokens += length;
            }
            if (total_tokens != tokens) {
                return KESTREL_ERR_INVALID_ARG;
            }
            if (tokens == 0) {
                return KESTREL_OK;
            }
            for (uint32_t row : ngram_values) {
                if (static_cast<uint64_t>(row) >= table_weight.rows) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        } else if (tokens == 0) {
            return KESTREL_OK;
        }
        uint64_t t_channel = 0;
        uint64_t emb_count = 0;
        uint64_t value_count = 0;
        uint64_t conv_state_count = 0;
        status = checked_mul_u64(tokens, channel, &t_channel);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, embed_dim, &emb_count);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, hidden, &value_count);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(num_slots, channel, &conv_state_count);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(conv_state_count, history,
                                 &conv_state_count);
        if (status != KESTREL_OK) {
            return status;
        }
        const auto checked_add = [](uint64_t a, uint64_t b,
                                    uint64_t* out) -> KestrelStatus {
            if (a > std::numeric_limits<uint64_t>::max() - b) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            *out = a + b;
            return KESTREL_OK;
        };
        uint64_t seven_t_channel = 0;
        uint64_t gamma_count = 0;
        status = checked_mul_u64(t_channel, 7, &seven_t_channel);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(channel, 3, &gamma_count);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t total_floats = seven_t_channel;
        status = checked_add(total_floats, gamma_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_add(total_floats, emb_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_add(total_floats, value_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_add(total_floats, conv_state_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        if (total_floats >
            std::numeric_limits<size_t>::max() / sizeof(float)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const size_t workspace_bytes =
            static_cast<size_t>(total_floats) * sizeof(float);
        std::unique_lock<std::mutex> lock(stream->mutex);
        void* workspace = nullptr;
        status = ensure_workspace_locked(stream, workspace_bytes, &workspace);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint32_t* seq_slots_arg =
            skip_metadata ? reinterpret_cast<const uint32_t*>(seq_slots.data)
                      : slot_values.data();
        const uint32_t* query_lens_arg =
            skip_metadata ? reinterpret_cast<const uint32_t*>(query_lens_view.data)
                      : lens_values.data();
        return launch_ple_forward(
            hyper.data, ngram_rows.data, weight_desc_from_ref(key_weight),
            weight_desc_from_ref(value_weight),
            weight_desc_from_ref(table_weight), norm_key.data,
            norm_query.data, norm_conv.data, conv_weight.data, out.data,
            conv_state.data, seq_slots_arg, query_lens_arg,
            skip_metadata ? 1 : 0, hyper.dtype, tokens, num_slots, hc, hidden,
            ngram_heads, head_dim, kernel, dilation, num_seqs, args->eps,
            static_cast<float*>(workspace), static_cast<size_t>(total_floats),
            stream->cuda_stream);
    });
}

KestrelStatus api_ple_forward_embedded(KestrelContext* context,
                                      KestrelStream* stream,
                                      const KestrelPleEmbeddedArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelPleEmbeddedArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_PLE_FLAG_SUPPORTED_MASK) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool inputs_prevalidated =
            (args->flags & KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED) != 0;
        ViewRef hyper;
        ViewRef embeddings;
        ViewRef norm_key;
        ViewRef norm_query;
        ViewRef norm_conv;
        ViewRef conv_weight;
        ViewRef out;
        ViewRef conv_state;
        ViewRef seq_slots;
        ViewRef query_lens_view;
#define KESTREL_PARSE_EMB_REQ(field, var)                                   \
    do {                                                                   \
        status = parse_required_view(context, args->field, &var);          \
        if (status != KESTREL_OK) {                                         \
            return status;                                                 \
        }                                                                  \
    } while (0)
        KESTREL_PARSE_EMB_REQ(hyper, hyper);
        KESTREL_PARSE_EMB_REQ(embeddings, embeddings);
        KESTREL_PARSE_EMB_REQ(norm_key, norm_key);
        KESTREL_PARSE_EMB_REQ(norm_query, norm_query);
        KESTREL_PARSE_EMB_REQ(norm_conv, norm_conv);
        KESTREL_PARSE_EMB_REQ(conv_weight, conv_weight);
        KESTREL_PARSE_EMB_REQ(out, out);
        KESTREL_PARSE_EMB_REQ(conv_state, conv_state);
        KESTREL_PARSE_EMB_REQ(seq_slots, seq_slots);
        KESTREL_PARSE_EMB_REQ(query_lens, query_lens_view);
#undef KESTREL_PARSE_EMB_REQ
        status = require_float_dtype(hyper);
        if (status != KESTREL_OK) {
            return status;
        }
        const ViewRef* same_dtype_views[] = {
            &embeddings, &norm_key, &norm_query, &norm_conv, &conv_weight,
            &out, &conv_state};
        for (const ViewRef* view : same_dtype_views) {
            status = require_float_dtype(*view);
            if (status != KESTREL_OK) {
                return status;
            }
            if (view->dtype != hyper.dtype) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (seq_slots.dtype != KESTREL_DTYPE_UINT32 ||
            query_lens_view.dtype != KESTREL_DTYPE_UINT32) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightRef key_weight;
        WeightRef value_weight;
        status = parse_weight_ref(context, args->key_weight, &key_weight);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_weight_ref(context, args->value_weight, &value_weight);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t hc = args->hc_count;
        const uint64_t hidden = args->hidden_size;
        const uint64_t embed_dim = args->ple_embed_dim;
        const uint64_t kernel = args->ple_conv_kernel;
        const uint64_t dilation = args->conv_dilation;
        if (hc == 0 || hidden == 0 || embed_dim == 0 || kernel == 0 ||
            dilation == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (!std::isfinite(args->eps) || args->eps < 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t channel = 0;
        uint64_t history = 0;
        status = checked_mul_u64(hc, hidden, &channel);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(kernel - 1, dilation, &history);
        if (status != KESTREL_OK) {
            return status;
        }
        if (hyper.rank != 2 || embeddings.rank != 2 ||
            conv_state.rank != 3) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = hyper.shape[0];
        const uint64_t num_slots = conv_state.shape[0];
        if (expect_shape(hyper, {tokens, channel}) != KESTREL_OK ||
            expect_shape(embeddings, {tokens, embed_dim}) != KESTREL_OK ||
            expect_shape(conv_state, {num_slots, channel, history}) !=
                KESTREL_OK ||
            expect_shape(out, {tokens, channel}) != KESTREL_OK ||
            expect_shape(norm_key, {channel}) != KESTREL_OK ||
            expect_shape(norm_query, {channel}) != KESTREL_OK ||
            expect_shape(norm_conv, {channel}) != KESTREL_OK ||
            expect_shape(conv_weight, {channel, kernel}) != KESTREL_OK ||
            expect_weight_shape(key_weight, channel, embed_dim) !=
                KESTREL_OK ||
            expect_weight_shape(value_weight, hidden, embed_dim) !=
                KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (seq_slots.rank != 1 || query_lens_view.rank != 1) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t num_seqs = seq_slots.shape[0];
        if (expect_shape(query_lens_view, {num_seqs}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens > 0 && num_seqs == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (num_seqs >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                  sizeof(uint32_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const bool capturing = is_stream_capturing(stream);
        const bool skip_metadata =
            capturing || inputs_prevalidated || tokens <= 1;
        std::vector<uint32_t> slot_values;
        std::vector<uint32_t> lens_values;
        if (!skip_metadata) {
            slot_values.resize(static_cast<size_t>(num_seqs));
            lens_values.resize(static_cast<size_t>(num_seqs));
            status = download_async(stream, slot_values.data(), seq_slots.data,
                                    static_cast<size_t>(num_seqs) *
                                        sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            status = download_async(stream, lens_values.data(),
                                    query_lens_view.data,
                                    static_cast<size_t>(num_seqs) *
                                        sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            if (num_seqs > 0) {
                status = stream_synchronize(stream);
                if (status != KESTREL_OK) {
                    return status;
                }
            }
            for (uint32_t slot : slot_values) {
                if (static_cast<uint64_t>(slot) >= num_slots) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
            std::vector<uint32_t> sorted_slots = slot_values;
            std::sort(sorted_slots.begin(), sorted_slots.end());
            for (size_t i = 1; i < sorted_slots.size(); ++i) {
                if (sorted_slots[i] == sorted_slots[i - 1]) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
            uint64_t total_tokens = 0;
            for (uint32_t length : lens_values) {
                if (total_tokens >
                    std::numeric_limits<uint64_t>::max() - length) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                total_tokens += length;
            }
            if (total_tokens != tokens) {
                return KESTREL_ERR_INVALID_ARG;
            }
            if (tokens == 0) {
                return KESTREL_OK;
            }
        } else if (tokens == 0) {
            return KESTREL_OK;
        }
        const WeightDesc key_desc = weight_desc_from_ref(key_weight);
        const WeightDesc value_desc = weight_desc_from_ref(value_weight);
        const bool fast_embedded_workspace = ple_fast_embedded_eligible(
            hyper.dtype, tokens, hc, hidden, embed_dim, kernel, dilation,
            key_desc, value_desc);
        uint64_t t_channel = 0;
        uint64_t emb_count = 0;
        uint64_t value_count = 0;
        uint64_t conv_state_count = 0;
        uint64_t gamma_count = 0;
        status = checked_mul_u64(tokens, channel, &t_channel);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, embed_dim, &emb_count);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, hidden, &value_count);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(num_slots, channel, &conv_state_count);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(conv_state_count, history,
                                 &conv_state_count);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(channel, 3, &gamma_count);
        if (status != KESTREL_OK) {
            return status;
        }
        const auto checked_add = [](uint64_t a, uint64_t b,
                                    uint64_t* out) -> KestrelStatus {
            if (a > std::numeric_limits<uint64_t>::max() - b) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            *out = a + b;
            return KESTREL_OK;
        };
        uint64_t seven_t_channel = 0;
        status = checked_mul_u64(t_channel, 7, &seven_t_channel);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t total_floats = seven_t_channel;
        status = checked_add(total_floats, gamma_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_add(total_floats, emb_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_add(total_floats, value_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_add(total_floats, conv_state_count, &total_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        if (fast_embedded_workspace) {
            status = checked_mul_u64(tokens, 19460ull, &total_floats);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        if (total_floats >
            std::numeric_limits<size_t>::max() / sizeof(float)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const size_t workspace_bytes =
            static_cast<size_t>(total_floats) * sizeof(float);
        std::unique_lock<std::mutex> lock(stream->mutex);
        void* workspace = nullptr;
        status = ensure_workspace_locked(stream, workspace_bytes, &workspace);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint32_t* seq_slots_arg =
            skip_metadata ? reinterpret_cast<const uint32_t*>(seq_slots.data)
                      : slot_values.data();
        const uint32_t* query_lens_arg =
            skip_metadata ? reinterpret_cast<const uint32_t*>(query_lens_view.data)
                      : lens_values.data();
        return launch_ple_forward_embedded(
            hyper.data, embeddings.data, key_desc, value_desc, norm_key.data,
            norm_query.data, norm_conv.data, conv_weight.data, out.data,
            conv_state.data, seq_slots_arg, query_lens_arg,
            skip_metadata ? 1 : 0, hyper.dtype, tokens, num_slots, hc, hidden,
            embed_dim, kernel, dilation, num_seqs, args->eps,
            static_cast<float*>(workspace), static_cast<size_t>(total_floats),
            stream->cuda_stream);
    });
}

}  // namespace kestrel_nvidia
