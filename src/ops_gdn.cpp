#include "api_functions.h"

#include "kernels.h"
#include "kernels_gdn_fast.h"
#include "kestrel_qwen4_ext_v1.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

KestrelStatus api_gdn_core(KestrelContext* context,
                          KestrelStream* stream,
                          const KestrelGdnCoreArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelGdnCoreArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_GDN_FLAG_SUPPORTED_MASK) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool sigmoid_gate =
            (args->flags & KESTREL_GDN_FLAG_SIGMOID_GATE) != 0;
        const bool inputs_prevalidated =
            (args->flags & KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED) != 0;
        ViewRef qkv;
        ViewRef z;
        ViewRef b;
        ViewRef a;
        ViewRef conv_weight;
        ViewRef dt_bias;
        ViewRef a_log;
        ViewRef norm_weight;
        ViewRef out;
        ViewRef conv_state;
        ViewRef ssm_state;
        ViewRef seq_slots;
        ViewRef query_lens_view;
#define KESTREL_PARSE_REQ(field, var)                                      \
    do {                                                                  \
        status = parse_required_view(context, args->field, &var);         \
        if (status != KESTREL_OK) {                                        \
            return status;                                                \
        }                                                                 \
    } while (0)
        KESTREL_PARSE_REQ(qkv, qkv);
        KESTREL_PARSE_REQ(z, z);
        KESTREL_PARSE_REQ(b, b);
        KESTREL_PARSE_REQ(a, a);
        KESTREL_PARSE_REQ(conv_weight, conv_weight);
        KESTREL_PARSE_REQ(dt_bias, dt_bias);
        KESTREL_PARSE_REQ(a_log, a_log);
        KESTREL_PARSE_REQ(norm_weight, norm_weight);
        KESTREL_PARSE_REQ(out, out);
        KESTREL_PARSE_REQ(conv_state, conv_state);
        KESTREL_PARSE_REQ(ssm_state, ssm_state);
        KESTREL_PARSE_REQ(seq_slots, seq_slots);
        KESTREL_PARSE_REQ(query_lens, query_lens_view);
#undef KESTREL_PARSE_REQ
        status = require_float_dtype(qkv);
        if (status != KESTREL_OK) {
            return status;
        }
        const ViewRef* same_dtype_views[] = {
            &z, &b, &a, &conv_weight, &norm_weight, &out, &conv_state};
        for (const ViewRef* view : same_dtype_views) {
            status = require_float_dtype(*view);
            if (status != KESTREL_OK) {
                return status;
            }
            if (view->dtype != qkv.dtype) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        status = require_dtype(dt_bias, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(a_log, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(ssm_state, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t k_heads = args->num_k_heads;
        const uint64_t v_heads = args->num_v_heads;
        const uint64_t k_dim = args->key_head_dim;
        const uint64_t v_dim = args->value_head_dim;
        const uint64_t kernel = args->conv_kernel;
        if (k_heads == 0 || v_heads == 0 || k_dim == 0 || v_dim == 0 ||
            kernel == 0 || (v_heads % k_heads) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (!std::isfinite(args->rms_eps) || args->rms_eps < 0.0f ||
            !std::isfinite(args->l2norm_eps) || args->l2norm_eps < 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t k_total = 0;
        uint64_t v_total = 0;
        uint64_t conv_dim = 0;
        status = checked_mul_u64(k_heads, k_dim, &k_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(v_heads, v_dim, &v_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(k_total, 2, &conv_dim);
        if (status != KESTREL_OK) {
            return status;
        }
        if (conv_dim > std::numeric_limits<uint64_t>::max() - v_total) {
            return KESTREL_ERR_INVALID_ARG;
        }
        conv_dim += v_total;
        const uint64_t history = kernel - 1;
        if (qkv.rank != 2 || conv_state.rank != 3) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = qkv.shape[0];
        const uint64_t num_slots = conv_state.shape[0];
        if (expect_shape_n<2>(qkv, {tokens, conv_dim}) != KESTREL_OK ||
            expect_shape_n<3>(conv_state,
                              {num_slots, conv_dim, history}) !=
                KESTREL_OK ||
            expect_shape_n<2>(z, {tokens, v_total}) != KESTREL_OK ||
            expect_shape_n<2>(b, {tokens, v_heads}) != KESTREL_OK ||
            expect_shape_n<2>(a, {tokens, v_heads}) != KESTREL_OK ||
            expect_shape_n<2>(conv_weight, {conv_dim, kernel}) != KESTREL_OK ||
            expect_shape_n<1>(dt_bias, {v_heads}) != KESTREL_OK ||
            expect_shape_n<1>(a_log, {v_heads}) != KESTREL_OK ||
            expect_shape_n<1>(norm_weight, {v_dim}) != KESTREL_OK ||
            expect_shape_n<2>(out, {tokens, v_total}) != KESTREL_OK ||
            ssm_state.rank != 4 ||
            expect_shape_n<4>(ssm_state,
                              {num_slots, v_heads, k_dim, v_dim}) !=
                KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (seq_slots.rank != 1 || query_lens_view.rank != 1) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (seq_slots.dtype != KESTREL_DTYPE_UINT32 ||
            query_lens_view.dtype != KESTREL_DTYPE_UINT32) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t num_seqs = seq_slots.shape[0];
        if (expect_shape_n<1>(query_lens_view, {num_seqs}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const ViewRef* non_overlap_views[] = {
            &qkv, &z, &b, &a, &conv_weight, &dt_bias, &a_log, &norm_weight,
            &conv_state, &ssm_state};
        for (const ViewRef* view : non_overlap_views) {
            if (overlaps(out, *view)) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (tokens > 0 && num_seqs == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (num_seqs >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                      sizeof(uint32_t)) ||
            num_seqs * sizeof(uint32_t) >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const bool capturing = is_stream_capturing(stream);
        const bool fast_fused_device_ok =
            k_dim == 128 && v_dim == 128 && kernel == 4 && k_heads > 0 &&
            v_heads > 0 && v_heads <= 0x7FFFFFFFull &&
            num_seqs <= 65535u;
        bool prevalidated_device_metadata = false;
        if (inputs_prevalidated && !capturing && tokens > 1) {
            uint64_t probe_two_k = 0;
            uint64_t probe_two_v = 0;
            uint64_t probe_multi = 0;
            if (checked_mul_u64(k_total, 2, &probe_two_k) == KESTREL_OK &&
                checked_mul_u64(v_total, 2, &probe_two_v) == KESTREL_OK &&
                probe_two_k <=
                    std::numeric_limits<uint64_t>::max() - probe_two_v) {
                prevalidated_device_metadata =
                    fast_fused_device_ok ||
                    gdn_multi_token_workspace_floats(
                        tokens, conv_dim, probe_two_k + probe_two_v,
                        &probe_multi);
            }
        }
        const bool skip_metadata = capturing || tokens <= 1 ||
                                   prevalidated_device_metadata;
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
        uint64_t two_k_total = 0;
        uint64_t two_v_total = 0;
        status = checked_mul_u64(k_total, 2, &two_k_total);
        if (status == KESTREL_OK) {
            status = checked_mul_u64(v_total, 2, &two_v_total);
        }
        if (status != KESTREL_OK) {
            return status;
        }
        if (two_k_total >
            std::numeric_limits<uint64_t>::max() - two_v_total) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const uint64_t extra_floats = two_k_total + two_v_total;
        if (conv_dim > std::numeric_limits<uint64_t>::max() - extra_floats) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        uint64_t workspace_floats = conv_dim + extra_floats;
        uint64_t multi_floats = 0;
        if (gdn_multi_token_workspace_floats(tokens, conv_dim, extra_floats,
                                             &multi_floats) &&
            multi_floats > workspace_floats) {
            workspace_floats = multi_floats;
        }
        if (k_dim == 128 && v_dim == 128 && kernel == 4 &&
            tokens > 0 && v_heads > 0 &&
            !(k_heads > 0 && v_heads <= 0x7FFFFFFFull &&
              num_seqs <= 65535u)) {
            uint64_t chunk = tokens;
            if (chunk > kGdnFastChunkTokens) {
                chunk = kGdnFastChunkTokens;
            }
            uint64_t tail_extra = 0;
            status = checked_mul_u64(v_heads, 3, &tail_extra);
            if (status != KESTREL_OK) {
                return status;
            }
            if (v_total >
                std::numeric_limits<uint64_t>::max() - tail_extra) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            tail_extra += v_total;
            if (conv_dim >
                std::numeric_limits<uint64_t>::max() - tail_extra) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            uint64_t fast_floats = 0;
            status = checked_mul_u64(chunk, conv_dim + tail_extra,
                                     &fast_floats);
            if (status != KESTREL_OK) {
                return status;
            }
            if (fast_floats > workspace_floats) {
                workspace_floats = fast_floats;
            }
        }
        if (workspace_floats >
            std::numeric_limits<size_t>::max() / sizeof(float)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const size_t workspace_bytes =
            static_cast<size_t>(workspace_floats) * sizeof(float);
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
        return launch_gdn_core(
            qkv.data, z.data, b.data, a.data, conv_weight.data,
            reinterpret_cast<const float*>(dt_bias.data),
            reinterpret_cast<const float*>(a_log.data), norm_weight.data,
            out.data, conv_state.data,
            reinterpret_cast<float*>(ssm_state.data), seq_slots_arg,
            query_lens_arg, skip_metadata ? 1 : 0, qkv.dtype, tokens, num_slots,
            k_heads, v_heads, k_dim, v_dim, kernel, num_seqs, args->rms_eps,
            args->l2norm_eps, sigmoid_gate ? 1 : 0,
            static_cast<float*>(workspace),
            static_cast<size_t>(workspace_floats), stream->cuda_stream);
    });
}

KestrelStatus api_gdn_core_state_out(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelGdnCoreStateOutArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelGdnCoreStateOutArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_GDN_FLAG_SUPPORTED_MASK) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool sigmoid_gate =
            (args->flags & KESTREL_GDN_FLAG_SIGMOID_GATE) != 0;
        const bool inputs_prevalidated =
            (args->flags & KESTREL_QWEN4_FLAG_INPUTS_PREVALIDATED) != 0;
        ViewRef qkv;
        ViewRef z;
        ViewRef b;
        ViewRef a;
        ViewRef conv_weight;
        ViewRef dt_bias;
        ViewRef a_log;
        ViewRef norm_weight;
        ViewRef out;
        ViewRef conv_in;
        ViewRef ssm_in;
        ViewRef conv_out;
        ViewRef ssm_out;
        ViewRef seq_slots;
        ViewRef query_lens_view;
#define KESTREL_PARSE_REQ(field, var)                                      \
    do {                                                                  \
        status = parse_required_view(context, args->field, &var);         \
        if (status != KESTREL_OK) {                                        \
            return status;                                                \
        }                                                                 \
    } while (0)
        KESTREL_PARSE_REQ(qkv, qkv);
        KESTREL_PARSE_REQ(z, z);
        KESTREL_PARSE_REQ(b, b);
        KESTREL_PARSE_REQ(a, a);
        KESTREL_PARSE_REQ(conv_weight, conv_weight);
        KESTREL_PARSE_REQ(dt_bias, dt_bias);
        KESTREL_PARSE_REQ(a_log, a_log);
        KESTREL_PARSE_REQ(norm_weight, norm_weight);
        KESTREL_PARSE_REQ(out, out);
        KESTREL_PARSE_REQ(conv_state_in, conv_in);
        KESTREL_PARSE_REQ(ssm_state_in, ssm_in);
        KESTREL_PARSE_REQ(conv_state_out, conv_out);
        KESTREL_PARSE_REQ(ssm_state_out, ssm_out);
        KESTREL_PARSE_REQ(seq_slots, seq_slots);
        KESTREL_PARSE_REQ(query_lens, query_lens_view);
#undef KESTREL_PARSE_REQ
        status = require_float_dtype(qkv);
        if (status != KESTREL_OK) {
            return status;
        }
        const ViewRef* same_dtype_views[] = {
            &z, &b, &a, &conv_weight, &norm_weight, &out, &conv_in, &conv_out};
        for (const ViewRef* view : same_dtype_views) {
            status = require_float_dtype(*view);
            if (status != KESTREL_OK) {
                return status;
            }
            if (view->dtype != qkv.dtype) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        status = require_dtype(dt_bias, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(a_log, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(ssm_in, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(ssm_out, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t k_heads = args->num_k_heads;
        const uint64_t v_heads = args->num_v_heads;
        const uint64_t k_dim = args->key_head_dim;
        const uint64_t v_dim = args->value_head_dim;
        const uint64_t kernel = args->conv_kernel;
        if (k_heads == 0 || v_heads == 0 || k_dim == 0 || v_dim == 0 ||
            kernel == 0 || (v_heads % k_heads) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (!std::isfinite(args->rms_eps) || args->rms_eps < 0.0f ||
            !std::isfinite(args->l2norm_eps) || args->l2norm_eps < 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (k_dim != 128 || v_dim != 128 || kernel != 4 ||
            v_heads > 0x7FFFFFFFull) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        uint64_t k_total = 0;
        uint64_t v_total = 0;
        uint64_t conv_dim = 0;
        status = checked_mul_u64(k_heads, k_dim, &k_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(v_heads, v_dim, &v_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(k_total, 2, &conv_dim);
        if (status != KESTREL_OK) {
            return status;
        }
        if (conv_dim > std::numeric_limits<uint64_t>::max() - v_total) {
            return KESTREL_ERR_INVALID_ARG;
        }
        conv_dim += v_total;
        const uint64_t history = kernel - 1;
        if (qkv.rank != 2 || conv_in.rank != 3 || conv_out.rank != 3) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = qkv.shape[0];
        const uint64_t num_slots = conv_in.shape[0];
        if (expect_shape_n<2>(qkv, {tokens, conv_dim}) != KESTREL_OK ||
            expect_shape_n<3>(conv_in, {num_slots, conv_dim, history}) !=
                KESTREL_OK ||
            expect_shape_n<3>(conv_out, {num_slots, conv_dim, history}) !=
                KESTREL_OK ||
            expect_shape_n<2>(z, {tokens, v_total}) != KESTREL_OK ||
            expect_shape_n<2>(b, {tokens, v_heads}) != KESTREL_OK ||
            expect_shape_n<2>(a, {tokens, v_heads}) != KESTREL_OK ||
            expect_shape_n<2>(conv_weight, {conv_dim, kernel}) != KESTREL_OK ||
            expect_shape_n<1>(dt_bias, {v_heads}) != KESTREL_OK ||
            expect_shape_n<1>(a_log, {v_heads}) != KESTREL_OK ||
            expect_shape_n<1>(norm_weight, {v_dim}) != KESTREL_OK ||
            expect_shape_n<2>(out, {tokens, v_total}) != KESTREL_OK ||
            ssm_in.rank != 4 || ssm_out.rank != 4 ||
            expect_shape_n<4>(ssm_in,
                              {num_slots, v_heads, k_dim, v_dim}) !=
                KESTREL_OK ||
            expect_shape_n<4>(ssm_out,
                              {num_slots, v_heads, k_dim, v_dim}) !=
                KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens > 16 || num_slots == 0) {
            return tokens > 16 ? KESTREL_ERR_UNSUPPORTED
                               : KESTREL_ERR_INVALID_ARG;
        }
        if (seq_slots.rank != 1 || query_lens_view.rank != 1) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (seq_slots.dtype != KESTREL_DTYPE_UINT32 ||
            query_lens_view.dtype != KESTREL_DTYPE_UINT32) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t num_seqs = seq_slots.shape[0];
        if (expect_shape_n<1>(query_lens_view, {num_seqs}) != KESTREL_OK ||
            num_seqs > 65535u) {
            return num_seqs > 65535u ? KESTREL_ERR_UNSUPPORTED
                                     : KESTREL_ERR_INVALID_ARG;
        }
        const ViewRef* read_views[] = {
            &qkv, &z, &b, &a, &conv_weight, &dt_bias,
            &a_log, &norm_weight, &conv_in, &ssm_in};
        for (const ViewRef* view : read_views) {
            if (overlaps(out, *view) || overlaps(conv_out, *view) ||
                overlaps(ssm_out, *view)) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (overlaps(out, conv_out) || overlaps(out, ssm_out) ||
            overlaps(conv_out, ssm_out)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        if (num_seqs == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool capturing = is_stream_capturing(stream);
        const bool skip_metadata = capturing || tokens <= 1 ||
                                   inputs_prevalidated;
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
            status = stream_synchronize(stream);
            if (status != KESTREL_OK) {
                return status;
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
        }
        const uint32_t* seq_slots_arg =
            skip_metadata ? reinterpret_cast<const uint32_t*>(seq_slots.data)
                      : slot_values.data();
        const uint32_t* query_lens_arg =
            skip_metadata
                ? reinterpret_cast<const uint32_t*>(query_lens_view.data)
                : lens_values.data();
        return launch_gdn_fast_state_out(
            qkv.data, z.data, b.data, a.data, conv_weight.data,
            reinterpret_cast<const float*>(dt_bias.data),
            reinterpret_cast<const float*>(a_log.data), norm_weight.data,
            out.data, conv_in.data,
            reinterpret_cast<const float*>(ssm_in.data), conv_out.data,
            reinterpret_cast<float*>(ssm_out.data), seq_slots_arg,
            query_lens_arg, skip_metadata ? 1 : 0, qkv.dtype, tokens, k_heads,
            v_heads, k_dim, v_dim, kernel, num_seqs, args->rms_eps,
            args->l2norm_eps, sigmoid_gate ? 1 : 0, stream->cuda_stream);
    });
}

}  // namespace kestrel_nvidia
