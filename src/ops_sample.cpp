#include "api_functions.h"

#include "kernels.h"
#include "validation.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

namespace {

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace

KestrelStatus api_argmax(KestrelContext* context,
                        KestrelStream* stream,
                        const KestrelArgmaxArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelArgmaxArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        ViewRef logits;
        ViewRef out_indices;
        OptionalView out_values_opt;
        status = parse_required_view(context, args->logits, &logits);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out_indices, &out_indices);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_optional_view(context, args->out_values, &out_values_opt);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(logits);
        if (status != KESTREL_OK) {
            return status;
        }
        if (logits.rank != 2 || out_indices.rank != 1) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = require_dtype(out_indices, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t rows = logits.shape[0];
        const uint64_t vocab = logits.shape[1];
        if (vocab == 0 ||
            vocab > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out_indices.shape[0] != rows) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out_values_opt.has_value) {
            const ViewRef& values = out_values_opt.view;
            if (values.dtype != KESTREL_DTYPE_F32 || values.rank != 1 ||
                values.shape[0] != rows) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (rows == 0) {
            return KESTREL_OK;
        }
        return launch_argmax(
            logits.data, logits.dtype,
            reinterpret_cast<uint32_t*>(out_indices.data),
            out_values_opt.has_value
                ? reinterpret_cast<float*>(out_values_opt.view.data)
                : nullptr,
            out_values_opt.has_value ? 1 : 0, rows, vocab,
            stream->cuda_stream);
    });
}

KestrelStatus api_sample(KestrelContext* context,
                        KestrelStream* stream,
                        const KestrelSampleArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelSampleArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        ViewRef logits;
        ViewRef out_tokens;
        status = parse_required_view(context, args->logits, &logits);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out_tokens, &out_tokens);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(logits);
        if (status != KESTREL_OK) {
            return status;
        }
        if (logits.rank != 2 || out_tokens.rank != 1) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = require_dtype(out_tokens, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t rows = logits.shape[0];
        const uint64_t vocab = logits.shape[1];
        if (vocab == 0 ||
            vocab > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out_tokens.shape[0] != rows) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (static_cast<uint64_t>(args->num_rows) != rows) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->temperatures == nullptr || args->top_p == nullptr ||
            args->top_k == nullptr || args->seeds == nullptr ||
            args->min_p == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (rows == 0) {
            return KESTREL_OK;
        }
        if (rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                         sizeof(uint64_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const size_t row_count = static_cast<size_t>(rows);
        for (size_t row = 0; row < row_count; ++row) {
            const float temperature = args->temperatures[row];
            const float top_p_value = args->top_p[row];
            const float min_p_value = args->min_p[row];
            if (!std::isfinite(temperature) || temperature < 0.0f) {
                return KESTREL_ERR_INVALID_ARG;
            }
            if (!std::isfinite(top_p_value) || top_p_value <= 0.0f ||
                top_p_value > 1.0f) {
                return KESTREL_ERR_INVALID_ARG;
            }
            if (!std::isfinite(min_p_value) || min_p_value < 0.0f ||
                min_p_value > 1.0f) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        uint64_t cells = 0;
        status = checked_mul_u64(rows, vocab, &cells);
        if (status != KESTREL_OK) {
            return status;
        }
        if (cells > static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                          sizeof(float))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const size_t cell_count = static_cast<size_t>(cells);
        size_t offset = 0;
        const size_t temps_off = offset;
        offset += row_count * sizeof(float);
        offset = align_up(offset, alignof(float));
        const size_t top_p_off = offset;
        offset += row_count * sizeof(float);
        offset = align_up(offset, alignof(uint32_t));
        const size_t top_k_off = offset;
        offset += row_count * sizeof(uint32_t);
        offset = align_up(offset, alignof(uint64_t));
        const size_t seeds_off = offset;
        offset += row_count * sizeof(uint64_t);
        offset = align_up(offset, alignof(float));
        const size_t min_p_off = offset;
        offset += row_count * sizeof(float);
        offset = align_up(offset, alignof(float));
        const size_t weights_off = offset;
        offset += cell_count * sizeof(float);
        const size_t workspace_bytes = offset;
        /* Host sampler parameters stay outside graphs; reject cleanly during capture. */
        if (is_stream_capturing(stream)) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        std::vector<uint8_t> params_host(weights_off, 0);
        std::memcpy(params_host.data() + temps_off, args->temperatures,
                    row_count * sizeof(float));
        std::memcpy(params_host.data() + top_p_off, args->top_p,
                    row_count * sizeof(float));
        std::memcpy(params_host.data() + top_k_off, args->top_k,
                    row_count * sizeof(uint32_t));
        std::memcpy(params_host.data() + seeds_off, args->seeds,
                    row_count * sizeof(uint64_t));
        std::memcpy(params_host.data() + min_p_off, args->min_p,
                    row_count * sizeof(float));
        std::unique_lock<std::mutex> lock(stream->mutex);
        void* workspace = nullptr;
        status = ensure_workspace_locked(stream, workspace_bytes, &workspace);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* base = static_cast<uint8_t*>(workspace);
        /* Host pointer arguments are valid only during this call; one packed
         * upload and one stream sync publishes every per-row parameter. */
        status = upload_sync(stream, base, params_host.data(), weights_off);
        if (status != KESTREL_OK) {
            return status;
        }
        return launch_sample(
            logits.data, reinterpret_cast<uint32_t*>(out_tokens.data),
            logits.dtype, rows, vocab,
            reinterpret_cast<const float*>(base + temps_off),
            reinterpret_cast<const float*>(base + top_p_off),
            reinterpret_cast<const uint32_t*>(base + top_k_off),
            reinterpret_cast<const uint64_t*>(base + seeds_off),
            reinterpret_cast<const float*>(base + min_p_off),
            reinterpret_cast<float*>(base + weights_off),
            stream->cuda_stream);
    });
}

}  // namespace kestrel_nvidia
