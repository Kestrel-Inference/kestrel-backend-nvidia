#include "api_functions.h"

#include "kernels.h"
#include "validation.h"

#include <cstdint>
#include <limits>
#include <vector>

namespace kestrel_nvidia {

namespace {

constexpr uint32_t kFastFlagSupportedMask =
    KESTREL_DFLASH2_FAST_FLAG_SUPPORTED_MASK;
constexpr uint64_t kFastTableGemmMaxRows = 16;

bool fast_flags_supported(uint32_t flags) {
    return (flags & ~kFastFlagSupportedMask) == 0u;
}

bool fast_inputs_prevalidated(uint32_t flags) {
    return (flags & KESTREL_DFLASH2_FAST_FLAG_INPUTS_PREVALIDATED) != 0u;
}

KestrelStatus run_dflash2_table_gemm(const KestrelContext* context,
                                     KestrelStream* stream,
                                     const KestrelDflash2TableGemmArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelDflash2TableGemmArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!fast_flags_supported(args->flags)) return KESTREL_ERR_INVALID_ARG;
    const bool prevalidated = fast_inputs_prevalidated(args->flags);
    if (args->table == nullptr) return KESTREL_ERR_INVALID_ARG;
    WeightRef table;
    status = parse_weight_ref(context, args->table, &table);
    if (status != KESTREL_OK) return status;
    ViewRef row_ids, input, out;
    status = parse_required_view(context, args->row_ids, &row_ids);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->input, &input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = require_dtype(row_ids, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(input);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(out);
    if (status != KESTREL_OK) return status;
    if (out.dtype != input.dtype) return KESTREL_ERR_INVALID_ARG;
    if (row_ids.rank != 1 || input.rank != 2 || out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t rows = args->rows;
    const uint64_t columns = args->columns;
    if (rows == 0 || rows > kFastTableGemmMaxRows || columns == 0 ||
        table.rows == 0 || table.cols == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (table.kind == KESTREL_QUANT_BLOCK_SCALED &&
        (table.cols % 32u) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (table.kind == KESTREL_QUANT_NVFP4 && (table.cols % 16u) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (row_ids.shape[0] != columns || input.shape[0] != rows ||
        input.shape[1] != table.cols || out.shape[0] != rows ||
        out.shape[1] != columns) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(out, input) || overlaps(out, row_ids)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!prevalidated && !is_stream_capturing(stream)) {
        if (columns > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        std::vector<uint32_t> ids_host(static_cast<size_t>(columns));
        status = download_sync(stream, ids_host.data(), row_ids.data,
                               static_cast<size_t>(columns) * sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        for (uint32_t id : ids_host) {
            if (static_cast<uint64_t>(id) >= table.rows) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
    } else if (!prevalidated) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (table.kind == KESTREL_QUANT_BLOCK_SCALED &&
        (reinterpret_cast<uintptr_t>(table.qdata) & 1u) != 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_dflash2_table_gemm(
        weight_desc_from_ref(table), reinterpret_cast<const uint32_t*>(row_ids.data),
        input.data, out.data, input.dtype, rows, columns, table.cols,
        stream->cuda_stream);
}

KestrelStatus run_dflash2_topk_merge(const KestrelContext* context,
                                     KestrelStream* stream,
                                     const KestrelDflash2TopkMergeArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelDflash2TopkMergeArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!fast_flags_supported(args->flags)) return KESTREL_ERR_INVALID_ARG;
    const bool prevalidated = fast_inputs_prevalidated(args->flags);
    ViewRef base_ids, base_values, context_ids, context_values;
    ViewRef base_tokens, context_tokens, out_ids, out_values;
    status = parse_required_view(context, args->base_ids, &base_ids);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->base_values, &base_values);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->context_ids, &context_ids);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->context_values, &context_values);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->base_tokens, &base_tokens);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->context_tokens, &context_tokens);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out_ids, &out_ids);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out_values, &out_values);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view : {&base_ids, &context_ids, &base_tokens,
                                &context_tokens, &out_ids}) {
        status = require_dtype(*view, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) return status;
    }
    for (const ViewRef* view : {&base_values, &context_values, &out_values}) {
        status = require_dtype(*view, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) return status;
    }
    if (base_ids.rank != 2 || base_values.rank != 2 ||
        context_ids.rank != 2 || context_values.rank != 2 ||
        base_tokens.rank != 1 || context_tokens.rank != 1 ||
        out_ids.rank != 2 || out_values.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t rows = args->rows;
    const uint64_t base_k = args->base_k;
    const uint64_t context_k = args->context_k;
    const uint64_t top_k = args->top_k;
    if (rows == 0 || base_k == 0 || top_k == 0 ||
        base_k > 32u || context_k > 32u || base_k + context_k > 32u ||
        top_k > base_k + context_k) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (base_tokens.shape[0] == 0 || context_tokens.shape[0] == 0 ||
        base_ids.shape[0] != rows || base_ids.shape[1] != base_k ||
        base_values.shape[0] != rows || base_values.shape[1] != base_k ||
        context_ids.shape[0] != rows || context_ids.shape[1] != context_k ||
        context_values.shape[0] != rows ||
        context_values.shape[1] != context_k || out_ids.shape[0] != rows ||
        out_ids.shape[1] != top_k || out_values.shape[0] != rows ||
        out_values.shape[1] != top_k) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(out_ids, out_values) || overlaps(out_ids, base_ids) ||
        overlaps(out_ids, base_values) || overlaps(out_ids, context_ids) ||
        overlaps(out_ids, context_values) || overlaps(out_ids, base_tokens) ||
        overlaps(out_ids, context_tokens) || overlaps(out_values, base_ids) ||
        overlaps(out_values, base_values) ||
        overlaps(out_values, context_ids) ||
        overlaps(out_values, context_values) ||
        overlaps(out_values, base_tokens) ||
        overlaps(out_values, context_tokens)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!prevalidated && !is_stream_capturing(stream)) {
        const uint64_t base_count = rows * base_k;
        const uint64_t context_count = rows * context_k;
        if (base_count > std::numeric_limits<size_t>::max() / sizeof(uint32_t) ||
            context_count >
                std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        std::vector<uint32_t> base_host(static_cast<size_t>(base_count));
        std::vector<uint32_t> context_host(static_cast<size_t>(context_count));
        status = download_async(
            stream, base_host.data(), base_ids.data,
            static_cast<size_t>(base_count) * sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        if (context_count > 0) {
            status = download_async(
                stream, context_host.data(), context_ids.data,
                static_cast<size_t>(context_count) * sizeof(uint32_t));
            if (status != KESTREL_OK) return status;
        }
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) return status;
        for (uint32_t id : base_host) {
            if (static_cast<uint64_t>(id) >= base_tokens.shape[0]) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        for (uint32_t id : context_host) {
            if (static_cast<uint64_t>(id) >= context_tokens.shape[0]) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
    } else if (!prevalidated) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_dflash2_topk_merge(
        reinterpret_cast<const uint32_t*>(base_ids.data),
        reinterpret_cast<const float*>(base_values.data),
        reinterpret_cast<const uint32_t*>(context_ids.data),
        reinterpret_cast<const float*>(context_values.data),
        reinterpret_cast<const uint32_t*>(base_tokens.data),
        reinterpret_cast<const uint32_t*>(context_tokens.data),
        reinterpret_cast<uint32_t*>(out_ids.data),
        reinterpret_cast<float*>(out_values.data), rows, base_k, context_k,
        top_k, stream->cuda_stream);
}

}  // namespace

KestrelStatus api_dflash2_table_gemm(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelDflash2TableGemmArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_dflash2_table_gemm(context, stream, args);
    });
}

KestrelStatus api_dflash2_topk_merge(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelDflash2TopkMergeArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_dflash2_topk_merge(context, stream, args);
    });
}

}  // namespace kestrel_nvidia