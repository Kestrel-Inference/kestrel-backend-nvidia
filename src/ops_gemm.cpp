#include "api_functions.h"

#include "kernels.h"
#include "validation.h"

#include <cmath>

namespace kestrel_nvidia {

KestrelStatus api_gemm(KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelGemmArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelGemmArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (args->weight == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightRef weight;
        status = parse_weight_ref(context, args->weight, &weight);
        if (status != KESTREL_OK) {
            return status;
        }
        ViewRef a;
        ViewRef c;
        OptionalView bias_opt;
        status = parse_required_view(context, args->a, &a);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->c, &c);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_optional_view(context, args->bias, &bias_opt);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(a);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(c);
        if (status != KESTREL_OK) {
            return status;
        }
        if (bias_opt.has_value) {
            status = require_float_dtype(bias_opt.view);
            if (status != KESTREL_OK) {
                return status;
            }
        }
        if (a.dtype != c.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (bias_opt.has_value && bias_opt.view.dtype != a.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (a.rank != 2 || c.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t m = a.shape[0];
        const uint64_t k = a.shape[1];
        const uint64_t n = weight.rows;
        if (weight.cols != k) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (c.shape[0] != m || c.shape[1] != n) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (bias_opt.has_value) {
            const ViewRef& bias = bias_opt.view;
            if (bias.rank != 1 || bias.shape[0] != n) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (!std::isfinite(args->alpha) || !std::isfinite(args->beta)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (m == 0 || n == 0) {
            return KESTREL_OK;
        }
        if (weight.kind == KESTREL_QUANT_NONE) {
            return launch_gemm(
                a.data, weight.values, c.data,
                bias_opt.has_value ? bias_opt.view.data : nullptr,
                bias_opt.has_value ? 1 : 0, a.dtype, m, n, k, args->alpha,
                args->beta, stream->cuda_stream);
        }
        return launch_gemm_quantized(
            weight_desc_from_ref(weight), a.data, c.data,
            bias_opt.has_value ? bias_opt.view.data : nullptr,
            bias_opt.has_value ? 1 : 0, a.dtype, m, n, k, args->alpha,
            args->beta, stream->cuda_stream);
    });
}

}  // namespace kestrel_nvidia
