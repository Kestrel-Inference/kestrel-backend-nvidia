#include "api_functions.h"

#include "kernels.h"
#include "kestrel_qwen4_ext_v1.h"
#include "validation.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

KestrelStatus api_hyper_connection_pre(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelHyperConnectionPreArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelHyperConnectionPreArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->hc_count == 0 || args->hidden_size == 0 ||
            args->lowrank == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (!std::isfinite(args->eps) || args->eps <= 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool has_inject_weight = args->inject_weight != nullptr;
        WeightRef inject_weight;
        if (has_inject_weight) {
            status = parse_weight_ref(context, args->inject_weight,
                                      &inject_weight);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        OptionalView inject_out_opt;
        status = parse_optional_view(context, args->inject_out, &inject_out_opt);
        if (status != KESTREL_OK) {
            return status;
        }
        if (has_inject_weight != inject_out_opt.has_value) {
            return KESTREL_ERR_INVALID_ARG;
        }
        ViewRef input;
        ViewRef norm_weight;
        ViewRef mixed_out;
        status = parse_required_view(context, args->input, &input);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->norm_weight, &norm_weight);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->mixed_out, &mixed_out);
        if (status != KESTREL_OK) {
            return status;
        }
        WeightRef down;
        WeightRef up;
        status = parse_weight_ref(context, args->down_weight, &down);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_weight_ref(context, args->up_weight, &up);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(input);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(norm_weight);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(mixed_out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (inject_out_opt.has_value) {
            status = require_float_dtype(inject_out_opt.view);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        if (norm_weight.dtype != input.dtype ||
            mixed_out.dtype != input.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (inject_out_opt.has_value &&
            inject_out_opt.view.dtype != input.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t hc = args->hc_count;
        const uint64_t hidden = args->hidden_size;
        const uint64_t lowrank = args->lowrank;
        uint64_t channel = 0;
        status = checked_mul_u64(hc, hidden, &channel);
        if (status != KESTREL_OK) {
            return status;
        }
        if (input.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = input.shape[0];
        if (expect_shape(input, {tokens, channel}) != KESTREL_OK ||
            expect_shape(norm_weight, {channel}) != KESTREL_OK ||
            expect_shape(mixed_out, {tokens, hidden}) != KESTREL_OK ||
            (inject_out_opt.has_value &&
             expect_shape(inject_out_opt.view, {tokens, hc}) != KESTREL_OK) ||
            expect_weight_shape(down, lowrank, channel) != KESTREL_OK ||
            expect_weight_shape(up, channel, lowrank) != KESTREL_OK ||
            (has_inject_weight &&
             expect_weight_shape(inject_weight, hc, channel) != KESTREL_OK)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        uint64_t hn_floats = 0;
        uint64_t low_floats = 0;
        status = checked_mul_u64(tokens, channel, &hn_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, lowrank, &low_floats);
        if (status != KESTREL_OK) {
            return status;
        }
        if (hn_floats > (std::numeric_limits<uint64_t>::max() - low_floats) / 2) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const uint64_t workspace_floats = hn_floats * 2 + low_floats;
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
        return launch_hc_pre(
            input.data, norm_weight.data, weight_desc_from_ref(down),
            weight_desc_from_ref(up),
            has_inject_weight ? weight_desc_from_ref(inject_weight)
                              : WeightDesc{},
            has_inject_weight ? 1 : 0, mixed_out.data,
            inject_out_opt.has_value ? inject_out_opt.view.data : nullptr,
            input.dtype, tokens, hc, hidden, lowrank, args->eps,
            static_cast<float*>(workspace),
            static_cast<size_t>(workspace_floats), stream->cuda_stream);
    });
}

KestrelStatus api_hyper_connection_post(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelHyperConnectionPostArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelHyperConnectionPostArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->hc_count == 0 || args->hidden_size == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        ViewRef residual;
        ViewRef block_out;
        ViewRef inject_w;
        ViewRef out;
        status = parse_required_view(context, args->residual, &residual);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->block_out, &block_out);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->inject_w, &inject_w);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out, &out);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(residual);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(block_out);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(inject_w);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (block_out.dtype != residual.dtype ||
            inject_w.dtype != residual.dtype || out.dtype != residual.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t hc = args->hc_count;
        const uint64_t hidden = args->hidden_size;
        uint64_t channel = 0;
        status = checked_mul_u64(hc, hidden, &channel);
        if (status != KESTREL_OK) {
            return status;
        }
        if (residual.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = residual.shape[0];
        if (expect_shape(residual, {tokens, channel}) != KESTREL_OK ||
            expect_shape(block_out, {tokens, hidden}) != KESTREL_OK ||
            expect_shape(inject_w, {tokens, hc}) != KESTREL_OK ||
            expect_shape(out, {tokens, channel}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        return launch_hc_post(residual.data, block_out.data, inject_w.data,
                              out.data, residual.dtype, tokens, hc, hidden,
                              stream->cuda_stream);
    });
}

}  // namespace kestrel_nvidia
