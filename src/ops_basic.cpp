#include "api_functions.h"

#include "kernels.h"
#include "validation.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace kestrel_nvidia {

KestrelStatus api_embedding_lookup(KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelEmbeddingArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelEmbeddingArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_EMBEDDING_FLAG_SUPPORTED_MASK) != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const bool inputs_prevalidated =
            (args->flags & KESTREL_EMBEDDING_FLAG_INPUTS_PREVALIDATED) != 0;
        if (args->weight == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightRef weight;
        status = parse_weight_ref(context, args->weight, &weight);
        if (status != KESTREL_OK) {
            return status;
        }
        ViewRef token_ids;
        ViewRef out;
        status = parse_required_view(context, args->token_ids, &token_ids);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out, &out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (token_ids.dtype != KESTREL_DTYPE_UINT32) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (token_ids.rank != 1 || out.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (weight.kind == KESTREL_QUANT_NONE) {
            if (out.dtype != args->weight->dtype) {
                return KESTREL_ERR_INVALID_ARG;
            }
        } else {
            status = require_float_dtype(out);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        const uint64_t tokens = token_ids.shape[0];
        const uint64_t vocab = weight.rows;
        const uint64_t hidden = weight.cols;
        if (out.shape[0] != tokens || out.shape[1] != hidden) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        if (tokens > static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                           sizeof(uint32_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        if (!is_stream_capturing(stream) && !inputs_prevalidated) {
            std::vector<uint32_t> token_values(static_cast<size_t>(tokens));
            status = download_sync(stream, token_values.data(), token_ids.data,
                                   static_cast<size_t>(tokens) *
                                       sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            for (uint32_t token : token_values) {
                if (static_cast<uint64_t>(token) >= vocab) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        if (weight.kind == KESTREL_QUANT_NONE) {
            return launch_embedding_lookup(
                reinterpret_cast<const uint32_t*>(token_ids.data),
                weight.values, out.data, out.dtype, tokens, hidden, vocab,
                stream->cuda_stream);
        }
        return launch_embedding_lookup_quantized(
            weight_desc_from_ref(weight),
            reinterpret_cast<const uint32_t*>(token_ids.data), out.data,
            out.dtype, tokens, hidden, stream->cuda_stream);
    });
}

KestrelStatus api_rms_norm(KestrelContext* context,
                          KestrelStream* stream,
                          const KestrelRmsNormArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelRmsNormArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        ViewRef input;
        ViewRef weight;
        ViewRef out;
        status = parse_required_view(context, args->input, &input);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->weight, &weight);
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
        status = require_float_dtype(weight);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (input.dtype != weight.dtype || input.dtype != out.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (input.rank != 2 || weight.rank != 1 || out.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (input.shape[0] != out.shape[0] || input.shape[1] != out.shape[1]) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t rows = input.shape[0];
        const uint64_t hidden = input.shape[1];
        if (hidden == 0 || weight.shape[0] != hidden) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (!std::isfinite(args->eps) || args->eps < 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (rows == 0) {
            return KESTREL_OK;
        }
        return launch_rms_norm(input.data, weight.data, out.data, input.dtype,
                               rows, hidden, args->eps, stream->cuda_stream);
    });
}

KestrelStatus api_add(KestrelContext* context,
                     KestrelStream* stream,
                     const KestrelAddArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelAddArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        ViewRef a;
        ViewRef b;
        ViewRef out;
        status = parse_required_view(context, args->a, &a);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->b, &b);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out, &out);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(a);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(b);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (a.dtype != b.dtype || a.dtype != out.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (a.rank != b.rank || a.rank != out.rank) {
            return KESTREL_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < a.rank; ++i) {
            if (a.shape[i] != b.shape[i] || a.shape[i] != out.shape[i]) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (a.numel == 0) {
            return KESTREL_OK;
        }
        return launch_add(a.data, b.data, out.data, a.dtype, a.numel,
                          stream->cuda_stream);
    });
}

KestrelStatus api_silu_and_mul(KestrelContext* context,
                              KestrelStream* stream,
                              const KestrelSiluMulArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelSiluMulArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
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
        if (input.dtype != out.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (input.rank != 2 || out.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t rows = out.shape[0];
        const uint64_t width = out.shape[1];
        uint64_t expected_input_width = 0;
        status = checked_mul_u64(width, 2, &expected_input_width);
        if (status != KESTREL_OK) {
            return status;
        }
        if (input.shape[0] != rows || input.shape[1] != expected_input_width) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (rows == 0 || width == 0) {
            return KESTREL_OK;
        }
        return launch_silu_and_mul(input.data, out.data, input.dtype, rows,
                                   width, stream->cuda_stream);
    });
}

KestrelStatus api_sigmoid_mul(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelSigmoidMulArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelSigmoidMulArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        ViewRef value;
        ViewRef gate;
        ViewRef out;
        status = parse_required_view(context, args->value, &value);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->gate, &gate);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out, &out);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(value);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(gate);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (value.dtype != gate.dtype || value.dtype != out.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (value.rank != gate.rank || value.rank != out.rank) {
            return KESTREL_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < value.rank; ++i) {
            if (value.shape[i] != gate.shape[i] ||
                value.shape[i] != out.shape[i]) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (value.numel == 0) {
            return KESTREL_OK;
        }
        return launch_sigmoid_mul(value.data, gate.data, out.data, value.dtype,
                                  value.numel, stream->cuda_stream);
    });
}

}  // namespace kestrel_nvidia
