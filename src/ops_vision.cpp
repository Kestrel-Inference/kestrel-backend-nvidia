#include "api_functions.h"

#include "kernels.h"
#include "kernels_vision.h"
#include "kestrel_vision_ext_v1.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <unordered_set>
#include <vector>

namespace kestrel_nvidia {

namespace {

KestrelStatus check_vision_header(const void* args,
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

KestrelStatus require_compute_views(
    std::initializer_list<const ViewRef*> views,
    uint32_t* out_dtype) {
    bool seen = false;
    uint32_t dtype = 0;
    for (const ViewRef* view : views) {
        KestrelStatus status = require_float_dtype(*view);
        if (status != KESTREL_OK) {
            return status;
        }
        if (!seen) {
            dtype = view->dtype;
            seen = true;
        } else if (view->dtype != dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!seen) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out_dtype != nullptr) {
        *out_dtype = dtype;
    }
    return KESTREL_OK;
}

bool raw_exact_alias(const KestrelTensorView& a, const KestrelTensorView& b) {
    if (a.buffer == nullptr || b.buffer == nullptr) {
        return false;
    }
    if (a.buffer != b.buffer || a.byte_offset != b.byte_offset ||
        a.dtype != b.dtype || a.rank != b.rank) {
        return false;
    }
    const uint32_t rank = a.rank;
    if (rank == 0 || rank > KESTREL_MAX_TENSOR_RANK) {
        return false;
    }
    for (uint32_t index = 0; index < rank; ++index) {
        if (a.shape[index] != b.shape[index] ||
            a.strides[index] != b.strides[index]) {
            return false;
        }
    }
    return true;
}

bool same_shape(const ViewRef& a, const ViewRef& b) {
    if (a.rank != b.rank) {
        return false;
    }
    for (size_t index = 0; index < a.rank; ++index) {
        if (a.shape[index] != b.shape[index]) {
            return false;
        }
    }
    return true;
}

KestrelStatus to_size(uint64_t value, size_t* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    *out = static_cast<size_t>(value);
    return KESTREL_OK;
}

KestrelStatus download_i32_vector(KestrelStream* stream,
                                 const ViewRef& view,
                                 size_t count,
                                 std::vector<int32_t>* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (count > std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    out->resize(count);
    if (count == 0) {
        return KESTREL_OK;
    }
    return download_sync(stream, out->data(), view.data,
                         count * sizeof(int32_t));
}

KestrelStatus run_normalize_patchify(
    const KestrelContext* context,
    KestrelStream* stream,
    const KestrelVisionNormalizePatchifyArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags,
        KESTREL_VISION_PATCHIFY_FLAG_CHANNEL_FIRST |
            KESTREL_VISION_PATCHIFY_FLAG_TEMPORAL_INNER,
        sizeof(KestrelVisionNormalizePatchifyArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef src, dst;
    status = parse_required_view(context, args->src, &src);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->dst, &dst);
    if (status != KESTREL_OK) return status;
    status = require_dtype(src, KESTREL_DTYPE_UINT8);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(dst);
    if (status != KESTREL_OK) return status;
    const uint64_t num_patches = args->num_patches;
    const uint64_t patch_size = args->patch_size;
    const uint64_t temporal = args->temporal_patch_size;
    const uint64_t patch_dim = args->patch_dim;
    if (patch_size == 0 || temporal == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t expected_dim = 0;
    status = checked_mul_u64(temporal, patch_size, &expected_dim);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(expected_dim, patch_size, &expected_dim);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(expected_dim, 3, &expected_dim);
    if (status != KESTREL_OK) return status;
    if (patch_dim != expected_dim || patch_dim == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    for (uint32_t channel = 0; channel < 3; ++channel) {
        if (!std::isfinite(args->mean[channel]) ||
            !std::isfinite(args->std[channel]) ||
            args->std[channel] <= 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    status = expect_shape_n<2>(src, {num_patches, patch_dim});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(dst, {num_patches, patch_dim});
    if (status != KESTREL_OK) return status;
    if (overlaps(dst, src)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (num_patches == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_normalize_patchify(
        dst.dtype, static_cast<const uint8_t*>(src.data), dst.data, num_patches,
        patch_dim, patch_size, temporal, args->mean[0], args->mean[1],
        args->mean[2], args->std[0], args->std[1], args->std[2], args->flags,
        stream->cuda_stream);
}

KestrelStatus run_layernorm(const KestrelContext* context,
                           KestrelStream* stream,
                           const KestrelVisionLayernormArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags, 0u,
        sizeof(KestrelVisionLayernormArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef input, weight, out;
    OptionalView bias;
    status = parse_required_view(context, args->input, &input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->weight, &weight);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = parse_optional_view(context, args->bias, &bias);
    if (status != KESTREL_OK) return status;
    uint32_t dtype = 0;
    status = require_compute_views({&input, &weight, &out}, &dtype);
    if (status != KESTREL_OK) return status;
    if (bias.has_value) {
        status = require_float_dtype(bias.view);
        if (status != KESTREL_OK) return status;
        if (bias.view.dtype != dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    const uint64_t rows = args->rows;
    const uint64_t cols = args->cols;
    if (cols == 0 || !std::isfinite(args->eps) || args->eps < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = expect_shape_n<2>(input, {rows, cols});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<1>(weight, {cols});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(out, {rows, cols});
    if (status != KESTREL_OK) return status;
    if (bias.has_value) {
        status = expect_shape_n<1>(bias.view, {cols});
        if (status != KESTREL_OK) return status;
    }
    if (overlaps(out, weight) ||
        (bias.has_value && overlaps(out, bias.view))) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(out, input) &&
        !raw_exact_alias(args->input, args->out)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_layernorm(
        dtype, input.data, weight.data,
        bias.has_value ? bias.view.data : nullptr, out.data, rows, cols,
        args->eps, stream->cuda_stream);
}

KestrelStatus run_gelu(const KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelVisionGeluArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags, KESTREL_VISION_GELU_FLAG_TANH,
        sizeof(KestrelVisionGeluArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef input, out;
    status = parse_required_view(context, args->input, &input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    uint32_t dtype = 0;
    status = require_compute_views({&input, &out}, &dtype);
    if (status != KESTREL_OK) return status;
    if (!same_shape(input, out) || input.numel != args->count) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(out, input) && !raw_exact_alias(args->input, args->out)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->count == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_gelu(dtype, input.data, out.data, args->count,
                              args->flags, stream->cuda_stream);
}

KestrelStatus run_rope_2d(const KestrelContext* context,
                         KestrelStream* stream,
                         const KestrelVisionRope2dArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags, KESTREL_VISION_ROPE_FLAG_NEOX,
        sizeof(KestrelVisionRope2dArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef q, k, cos_table, sin_table;
    status = parse_required_view(context, args->q, &q);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k, &k);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->cos, &cos_table);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->sin, &sin_table);
    if (status != KESTREL_OK) return status;
    uint32_t dtype = 0;
    status = require_compute_views({&q, &k}, &dtype);
    if (status != KESTREL_OK) return status;
    status = require_dtype(cos_table, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(sin_table, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    const uint64_t tokens = args->tokens;
    const uint64_t num_q_heads = args->num_q_heads;
    const uint64_t num_kv_heads = args->num_kv_heads;
    const uint64_t head_dim = args->head_dim;
    if (num_q_heads == 0 || num_kv_heads == 0 || head_dim < 4 ||
        (head_dim % 4) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t q_width = 0, k_width = 0;
    status = checked_mul_u64(num_q_heads, head_dim, &q_width);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(num_kv_heads, head_dim, &k_width);
    if (status != KESTREL_OK) return status;
    const uint64_t half_dim = head_dim / 2;
    status = expect_shape_n<2>(q, {tokens, q_width});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(k, {tokens, k_width});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(cos_table, {tokens, half_dim});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(sin_table, {tokens, half_dim});
    if (status != KESTREL_OK) return status;
    if (overlaps(q, k) || overlaps(cos_table, q) || overlaps(sin_table, q) ||
        overlaps(cos_table, k) || overlaps(sin_table, k)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (tokens == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_rope_2d(
        dtype, q.data, k.data,
        reinterpret_cast<const float*>(cos_table.data),
        reinterpret_cast<const float*>(sin_table.data), tokens, num_q_heads,
        num_kv_heads, head_dim, args->flags, stream->cuda_stream);
}

KestrelStatus run_varlen_sdpa(const KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelVisionVarlenSdpaArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags, KESTREL_VISION_SDPA_FLAG_CAUSAL,
        sizeof(KestrelVisionVarlenSdpaArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef q, k, v, out, cu_seqlens;
    status = parse_required_view(context, args->q, &q);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k, &k);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->v, &v);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->cu_seqlens, &cu_seqlens);
    if (status != KESTREL_OK) return status;
    uint32_t dtype = 0;
    status = require_compute_views({&q, &k, &v, &out}, &dtype);
    if (status != KESTREL_OK) return status;
    status = require_dtype(cu_seqlens, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    const uint64_t num_seqs = args->num_seqs;
    const uint64_t num_q_heads = args->num_q_heads;
    const uint64_t num_kv_heads = args->num_kv_heads;
    const uint64_t head_dim = args->head_dim;
    if (num_q_heads == 0 || num_kv_heads == 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim == 0 ||
        !std::isfinite(args->softmax_scale)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (head_dim > 1024) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    uint64_t q_width = 0, kv_width = 0;
    status = checked_mul_u64(num_q_heads, head_dim, &q_width);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(num_kv_heads, head_dim, &kv_width);
    if (status != KESTREL_OK) return status;
    if (q.rank != 2 || k.rank != 2 || v.rank != 2 || out.rank != 2 ||
        cu_seqlens.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t total_tokens = q.shape[0];
    status = expect_shape_n<2>(q, {total_tokens, q_width});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(out, {total_tokens, q_width});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(k, {total_tokens, kv_width});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(v, {total_tokens, kv_width});
    if (status != KESTREL_OK) return status;
    uint64_t cu_len = 0;
    status = checked_mul_u64(num_seqs, 1, &cu_len);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(num_seqs, 1, &cu_len);
    if (status != KESTREL_OK) return status;
    if (cu_len == std::numeric_limits<uint64_t>::max()) {
        return KESTREL_ERR_INVALID_ARG;
    }
    ++cu_len;
    status = expect_shape_n<1>(cu_seqlens, {cu_len});
    if (status != KESTREL_OK) return status;
    if (overlaps(out, q) || overlaps(out, k) || overlaps(out, v) ||
        overlaps(out, cu_seqlens)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    size_t cu_count = 0;
    status = to_size(cu_len, &cu_count);
    if (status != KESTREL_OK) return status;
    std::vector<int32_t> cu_values;
    status = download_i32_vector(stream, cu_seqlens, cu_count, &cu_values);
    if (status != KESTREL_OK) return status;
    if (cu_values.empty() || cu_values[0] != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const int64_t total_tokens_i64 = static_cast<int64_t>(total_tokens);
    if (total_tokens > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        static_cast<int64_t>(cu_values.back()) != total_tokens_i64) {
        return KESTREL_ERR_INVALID_ARG;
    }
    for (size_t index = 1; index < cu_values.size(); ++index) {
        if (cu_values[index] < 0 ||
            cu_values[index] < cu_values[index - 1]) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    for (int32_t value : cu_values) {
        if (value < 0 ||
            static_cast<int64_t>(value) > total_tokens_i64) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (total_tokens == 0) {
        return KESTREL_OK;
    }
    const size_t shared_bytes =
        static_cast<size_t>(32u + 2u * head_dim) * sizeof(float);
    if (shared_bytes >
        device_max_dynamic_shared_bytes(context->device_index)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_varlen_sdpa(
        dtype, q.data, k.data, v.data, out.data,
        reinterpret_cast<const int32_t*>(cu_seqlens.data), total_tokens,
        num_seqs, num_q_heads, num_kv_heads, head_dim, args->softmax_scale,
        args->flags, stream->cuda_stream);
}

KestrelStatus run_spatial_merge(const KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelVisionSpatialMergeArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags,
        KESTREL_VISION_SPATIAL_MERGE_FLAG_PIXEL_SHUFFLE,
        sizeof(KestrelVisionSpatialMergeArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef input, output, grid_hw, cu_seqlens;
    status = parse_required_view(context, args->input, &input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->output, &output);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->grid_hw, &grid_hw);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->cu_seqlens, &cu_seqlens);
    if (status != KESTREL_OK) return status;
    uint32_t dtype = 0;
    status = require_compute_views({&input, &output}, &dtype);
    if (status != KESTREL_OK) return status;
    status = require_dtype(grid_hw, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(cu_seqlens, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    const uint64_t num_images = args->num_images;
    const uint64_t num_patches = args->num_patches;
    const uint64_t hidden = args->hidden_size;
    const uint64_t merge = args->merge_size;
    if (hidden == 0 || merge == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t merge_squared = 0, out_width = 0;
    status = checked_mul_u64(merge, merge, &merge_squared);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(hidden, merge_squared, &out_width);
    if (status != KESTREL_OK) return status;
    if (merge_squared == 0 || (num_patches % merge_squared) != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t total_merged = num_patches / merge_squared;
    uint64_t grid_rows = 0, cu_entries = 0;
    status = checked_mul_u64(num_images, 2, &grid_rows);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(num_images, 1, &cu_entries);
    if (status != KESTREL_OK) return status;
    if (cu_entries == std::numeric_limits<uint64_t>::max()) {
        return KESTREL_ERR_INVALID_ARG;
    }
    ++cu_entries;
    status = expect_shape_n<2>(input, {num_patches, hidden});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(output, {total_merged, out_width});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(grid_hw, {num_images, 2});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<1>(cu_seqlens, {cu_entries});
    if (status != KESTREL_OK) return status;
    if (overlaps(output, input) || overlaps(output, grid_hw) ||
        overlaps(output, cu_seqlens)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    size_t grid_count = 0, cu_count = 0;
    status = to_size(grid_rows, &grid_count);
    if (status != KESTREL_OK) return status;
    status = to_size(cu_entries, &cu_count);
    if (status != KESTREL_OK) return status;
    std::vector<int32_t> grids, cu_values;
    status = download_i32_vector(stream, grid_hw, grid_count, &grids);
    if (status != KESTREL_OK) return status;
    status = download_i32_vector(stream, cu_seqlens, cu_count, &cu_values);
    if (status != KESTREL_OK) return status;
    if (cu_values.empty() || cu_values[0] != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const int64_t num_patches_i64 = static_cast<int64_t>(num_patches);
    if (num_patches > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        static_cast<int64_t>(cu_values.back()) != num_patches_i64) {
        return KESTREL_ERR_INVALID_ARG;
    }
    for (size_t image = 0; image < static_cast<size_t>(num_images); ++image) {
        const int32_t start = cu_values[image];
        const int32_t end = cu_values[image + 1];
        if (start < 0 || end < start ||
            static_cast<int64_t>(end) > num_patches_i64) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const int64_t height = grids[image * 2];
        const int64_t width = grids[image * 2 + 1];
        if (height <= 0 || width <= 0 ||
            (height % static_cast<int64_t>(merge)) != 0 ||
            (width % static_cast<int64_t>(merge)) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t patch_count = 0;
        status = checked_mul_u64(static_cast<uint64_t>(height),
                                 static_cast<uint64_t>(width), &patch_count);
        if (status != KESTREL_OK) return status;
        if (patch_count !=
            static_cast<uint64_t>(static_cast<int64_t>(end - start))) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (total_merged == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_spatial_merge(
        dtype, input.data, output.data,
        reinterpret_cast<const int32_t*>(grid_hw.data),
        reinterpret_cast<const int32_t*>(cu_seqlens.data), num_images,
        total_merged, hidden, merge, args->flags, stream->cuda_stream);
}

KestrelStatus run_row_gather(const KestrelContext* context,
                            KestrelStream* stream,
                            const KestrelVisionRowGatherArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags,
        KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE,
        sizeof(KestrelVisionRowGatherArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef src, indices, dst;
    status = parse_required_view(context, args->src, &src);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->indices, &indices);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->dst, &dst);
    if (status != KESTREL_OK) return status;
    uint32_t dtype = 0;
    status = require_compute_views({&src, &dst}, &dtype);
    if (status != KESTREL_OK) return status;
    status = require_dtype(indices, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    if (src.rank != 2 || indices.rank != 1 || dst.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t rows = src.shape[0];
    const uint64_t cols = src.shape[1];
    const uint64_t out_rows = indices.shape[0];
    if (cols == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = expect_shape_n<2>(dst, {out_rows, cols});
    if (status != KESTREL_OK) return status;
    if (overlaps(dst, src) || overlaps(dst, indices)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out_rows == 0) {
        return KESTREL_OK;
    }
    size_t index_count = 0;
    status = to_size(out_rows, &index_count);
    if (status != KESTREL_OK) return status;
    std::vector<int32_t> index_values;
    status = download_i32_vector(stream, indices, index_count, &index_values);
    if (status != KESTREL_OK) return status;
    const bool zero_negative =
        (args->flags & KESTREL_VISION_GATHER_FLAG_ZERO_NEGATIVE) != 0u;
    for (int32_t index : index_values) {
        if (index < 0) {
            if (!zero_negative) {
                return KESTREL_ERR_INVALID_ARG;
            }
            continue;
        }
        if (static_cast<uint64_t>(index) >= rows) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_row_gather(
        dtype, src.data,
        reinterpret_cast<const int32_t*>(indices.data), dst.data, out_rows,
        cols, args->flags, stream->cuda_stream);
}

KestrelStatus run_scatter_embed(const KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelVisionScatterEmbedArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) {
        return status;
    }
    status = check_vision_header(
        args, args == nullptr ? 0u : args->struct_size,
        args == nullptr ? 0u : args->flags,
        KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES,
        sizeof(KestrelVisionScatterEmbedArgs));
    if (status != KESTREL_OK) {
        return status;
    }
    ViewRef src, positions, dst;
    status = parse_required_view(context, args->src, &src);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->positions, &positions);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->dst, &dst);
    if (status != KESTREL_OK) return status;
    uint32_t dtype = 0;
    status = require_compute_views({&src, &dst}, &dtype);
    if (status != KESTREL_OK) return status;
    status = require_dtype(positions, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    const uint64_t count = args->count;
    const uint64_t tokens = args->tokens;
    const uint64_t hidden = args->hidden_size;
    if (hidden == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = expect_shape_n<2>(src, {count, hidden});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<1>(positions, {count});
    if (status != KESTREL_OK) return status;
    status = expect_shape_n<2>(dst, {tokens, hidden});
    if (status != KESTREL_OK) return status;
    if (overlaps(dst, src) || overlaps(dst, positions)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return KESTREL_OK;
    }
    size_t position_count = 0;
    status = to_size(count, &position_count);
    if (status != KESTREL_OK) return status;
    std::vector<int32_t> position_values;
    status =
        download_i32_vector(stream, positions, position_count, &position_values);
    if (status != KESTREL_OK) return status;
    const bool allow_duplicates =
        (args->flags & KESTREL_VISION_SCATTER_FLAG_ALLOW_DUPLICATES) != 0u;
    std::unordered_set<uint64_t> seen;
    if (!allow_duplicates) {
        seen.reserve(position_count);
    }
    bool has_valid_write = false;
    for (int32_t position : position_values) {
        if (position < 0) {
            continue;
        }
        if (static_cast<uint64_t>(position) >= tokens) {
            return KESTREL_ERR_INVALID_ARG;
        }
        has_valid_write = true;
        if (!allow_duplicates &&
            !seen.insert(static_cast<uint64_t>(position)).second) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!has_valid_write || tokens == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_vision_scatter_embed(
        dtype, src.data,
        reinterpret_cast<const int32_t*>(positions.data), dst.data, count,
        tokens, hidden, stream->cuda_stream);
}

}  // namespace

KestrelStatus api_vision_normalize_patchify(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelVisionNormalizePatchifyArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_normalize_patchify(context, stream, args);
    });
}

KestrelStatus api_vision_layernorm(KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelVisionLayernormArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_layernorm(context, stream, args);
    });
}

KestrelStatus api_vision_gelu(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelVisionGeluArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_gelu(context, stream, args);
    });
}

KestrelStatus api_vision_rope_2d(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelVisionRope2dArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_rope_2d(context, stream, args);
    });
}

KestrelStatus api_vision_varlen_sdpa(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelVisionVarlenSdpaArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_varlen_sdpa(context, stream, args);
    });
}

KestrelStatus api_vision_spatial_merge(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelVisionSpatialMergeArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_spatial_merge(context, stream, args);
    });
}

KestrelStatus api_vision_row_gather(KestrelContext* context,
                                   KestrelStream* stream,
                                   const KestrelVisionRowGatherArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_row_gather(context, stream, args);
    });
}

KestrelStatus api_vision_scatter_embed(KestrelContext* context,
                                      KestrelStream* stream,
                                      const KestrelVisionScatterEmbedArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_scatter_embed(context, stream, args);
    });
}

}  // namespace kestrel_nvidia