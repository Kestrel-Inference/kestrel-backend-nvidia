#include "api_functions.h"

#include "mistral5_kernels.h"
#include "native_quant.h"
#include "kestrel_mistral5_ext_v1.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

namespace {

constexpr uint32_t kWideReadAllowedFlags = 0u;
constexpr uint32_t kWideWriteAllowedFlags = 0u;
constexpr uint32_t kClampedRelu2AllowedFlags = 0u;
constexpr uint32_t kGdpAllowedFlags = KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND;
constexpr uint32_t kIndexerAllowedFlags =
    KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER;
constexpr uint32_t kAttentionAllowedFlags =
    KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE;
constexpr uint32_t kMoeAllowedFlags = KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS;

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

KestrelStatus expect_shape4(const ViewRef& view,
                           uint64_t d0,
                           uint64_t d1,
                           uint64_t d2,
                           uint64_t d3) {
    if (view.rank != 4 || view.shape[0] != d0 || view.shape[1] != d1 ||
        view.shape[2] != d2 || view.shape[3] != d3) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus parse_optional_view_checked(const KestrelContext* context,
                                         const KestrelTensorView& raw,
                                         OptionalView* out) {
    return parse_view(context, raw, out);
}

KestrelStatus m5_weight_ref(const KestrelContext* context,
                           KestrelPreparedWeight* weight,
                           WeightRef* out) {
    if (weight == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!validate_magic(weight, kMagicWeight)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (weight->context != context) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (weight->rows == 0 || weight->cols == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return parse_weight_ref(context, weight, out);
}

KestrelStatus expect_weight_shape_match(const WeightRef& weight,
                                       uint64_t rows,
                                       uint64_t cols) {
    return expect_weight_shape(weight, rows, cols);
}

uint64_t align_up_checked(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1ull) & ~(alignment - 1ull);
}

KestrelStatus download_u32_array(KestrelStream* stream,
                                const ViewRef& view,
                                uint64_t count,
                                std::vector<uint32_t>* out) {
    if (count >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                              sizeof(uint32_t))) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    out->assign(static_cast<size_t>(count), 0u);
    if (count == 0) {
        return KESTREL_OK;
    }
    return download_async(stream, out->data(), view.data,
                          static_cast<size_t>(count) * sizeof(uint32_t));
}

/* Validates seq_slots/query_lens exactly like the CPU reference
 * parse_sequences and returns token start offsets for each sequence. */
KestrelStatus parse_sequences_host(const KestrelContext* context,
                                  KestrelStream* stream,
                                  const ViewRef& seq_slots,
                                  const ViewRef& query_lens,
                                  uint64_t tokens,
                                  uint64_t slots,
                                  bool* has_any,
                                  std::vector<M5SeqInfo>* out_infos) {
    (void)context;
    if (seq_slots.rank != 1 || query_lens.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t num_seqs = seq_slots.shape[0];
    if (query_lens.shape[0] != num_seqs) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (seq_slots.dtype != KESTREL_DTYPE_UINT32 ||
        query_lens.dtype != KESTREL_DTYPE_UINT32) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (num_seqs >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    std::vector<uint32_t> slot_values;
    std::vector<uint32_t> lens;
    KestrelStatus status =
        download_u32_array(stream, seq_slots, num_seqs, &slot_values);
    if (status != KESTREL_OK) {
        return status;
    }
    status = download_u32_array(stream, query_lens, num_seqs, &lens);
    if (status != KESTREL_OK) {
        return status;
    }
    if (num_seqs > 0) {
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    if (slots >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    std::vector<uint8_t> seen(static_cast<size_t>(slots), 0u);
    std::vector<M5SeqInfo> infos;
    infos.resize(static_cast<size_t>(num_seqs));
    uint64_t offset = 0;
    for (uint64_t index = 0; index < num_seqs; ++index) {
        const uint64_t slot = slot_values[static_cast<size_t>(index)];
        if (slot >= slots || seen[static_cast<size_t>(slot)] != 0u) {
            return KESTREL_ERR_INVALID_ARG;
        }
        seen[static_cast<size_t>(slot)] = 1u;
        const uint64_t len = lens[static_cast<size_t>(index)];
        if (len > std::numeric_limits<uint64_t>::max() - offset) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t end = offset + len;
        if (end > tokens) {
            return KESTREL_ERR_INVALID_ARG;
        }
        infos[static_cast<size_t>(index)] = M5SeqInfo{slot, offset, len};
        offset = end;
    }
    if (offset != tokens) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *has_any = !infos.empty();
    *out_infos = std::move(infos);
    return KESTREL_OK;
}

KestrelStatus parse_positions_host(KestrelStream* stream,
                                  const ViewRef& positions,
                                  uint64_t tokens,
                                  uint64_t max_context,
                                  std::vector<uint32_t>* out) {
    if (positions.rank != 1 || positions.shape[0] != tokens) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (positions.dtype != KESTREL_DTYPE_UINT32) {
        return KESTREL_ERR_INVALID_ARG;
    }
    KestrelStatus status =
        download_u32_array(stream, positions, tokens, out);
    if (status != KESTREL_OK) {
        return status;
    }
    if (tokens > 0) {
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    for (uint64_t index = 0; index < tokens; ++index) {
        if (static_cast<uint64_t>((*out)[static_cast<size_t>(index)]) >=
            max_context) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    return KESTREL_OK;
}

KestrelStatus validate_positions_order(const std::vector<M5SeqInfo>& infos,
                                      const std::vector<uint32_t>& positions) {
    for (const M5SeqInfo& info : infos) {
        bool has_previous = false;
        uint32_t previous = 0;
        for (uint64_t offset = 0; offset < info.len; ++offset) {
            const uint32_t position =
                positions[static_cast<size_t>(info.start + offset)];
            if (has_previous && position <= previous) {
                return KESTREL_ERR_INVALID_ARG;
            }
            previous = position;
            has_previous = true;
        }
    }
    return KESTREL_OK;
}

/* Shape/dtype checks that are safe during stream capture (no device reads).
 * Sequence/position values are interpreted device-side by the kernels. */
KestrelStatus check_sequence_views_capture(const ViewRef& seq_slots,
                                          const ViewRef& query_lens,
                                          uint64_t tokens,
                                          uint64_t slots) {
    if (seq_slots.rank != 1 || query_lens.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (seq_slots.shape[0] != query_lens.shape[0]) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (seq_slots.dtype != KESTREL_DTYPE_UINT32 ||
        query_lens.dtype != KESTREL_DTYPE_UINT32) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (seq_slots.shape[0] >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    if (tokens > 0 && seq_slots.shape[0] == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (seq_slots.shape[0] > slots) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus check_positions_view_capture(const ViewRef& positions,
                                          uint64_t tokens) {
    if (positions.rank != 1 || positions.shape[0] != tokens) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (positions.dtype != KESTREL_DTYPE_UINT32) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

/* Caches uploaded Mistral 5 latent-MoE WeightDesc tables per stream so warm-up
 * uploads once and graph capture/replay reuses fixed device addresses. */
KestrelStatus ensure_m5_desc_table_locked(
    KestrelStream* stream,
    const std::vector<WeightDesc>& descriptors,
    const WeightDesc** out_device) {
    if (stream == nullptr || out_device == nullptr || descriptors.empty()) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t bytes64 = descriptors.size() * sizeof(WeightDesc);
    if (bytes64 == 0 ||
        bytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t bytes = static_cast<size_t>(bytes64);
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(descriptors.data());
    uint64_t hash = 1469598103934665603ull;
    for (size_t index = 0; index < bytes; ++index) {
        hash ^= static_cast<uint64_t>(raw[index]);
        hash *= 1099511628211ull;
    }
    for (const KestrelMistral5MoeTableCacheEntry& entry :
         stream->mistral5_moe_tables) {
        if (entry.bytes == bytes && entry.key_hash == hash &&
            entry.key.size() == bytes &&
            std::memcmp(entry.key.data(), raw, bytes) == 0) {
            *out_device = reinterpret_cast<const WeightDesc*>(entry.device);
            return KESTREL_OK;
        }
    }
    if (is_stream_capturing(stream)) {
        /* Capture requires a warm-up hit; reject cleanly on an uncached table. */
        return KESTREL_ERR_UNSUPPORTED;
    }
    KestrelStatus status = activate_context(stream->context);
    if (status != KESTREL_OK) {
        return status;
    }
    void* device = nullptr;
    cudaError_t error = cudaMalloc(&device, bytes);
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    error = cudaMemcpyAsync(device, raw, bytes, cudaMemcpyHostToDevice,
                            stream->cuda_stream);
    if (error == cudaSuccess) {
        error = cudaStreamSynchronize(stream->cuda_stream);
    }
    if (error != cudaSuccess) {
        (void)cudaFree(device);
        return cuda_to_status(error);
    }
    KestrelMistral5MoeTableCacheEntry entry;
    entry.device = device;
    entry.bytes = bytes;
    entry.key_hash = hash;
    try {
        entry.key.assign(raw, raw + bytes);
        stream->mistral5_moe_tables.push_back(std::move(entry));
    } catch (...) {
        (void)cudaFree(device);
        throw;
    }
    *out_device = reinterpret_cast<const WeightDesc*>(device);
    return KESTREL_OK;
}

KestrelStatus wide_read_run(const KestrelContext* context,
                           KestrelStream* stream,
                           const KestrelMistral5WideReadArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kWideReadAllowedFlags,
                               sizeof(KestrelMistral5WideReadArgs));
    if (status != KESTREL_OK) return status;
    ViewRef streams;
    ViewRef read_logit;
    ViewRef norm_weight;
    ViewRef out;
    status = parse_required_view(context, args->streams, &streams);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->read_logit, &read_logit);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->norm_weight, &norm_weight);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(streams);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(norm_weight);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(out);
    if (status != KESTREL_OK) return status;
    status = require_dtype(read_logit, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    if (norm_weight.dtype != streams.dtype || out.dtype != streams.dtype) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->num_streams == 0 || args->hidden_size == 0 ||
        !std::isfinite(args->eps) || args->eps < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t stream_count_u = args->num_streams;
    const uint64_t hidden_u = args->hidden_size;
    const uint64_t width = stream_count_u * hidden_u;
    if (streams.rank != 2 || out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = streams.shape[0];
    status = expect_shape2(streams, tokens_u, width);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(out, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(read_logit, stream_count_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(norm_weight, hidden_u);
    if (status != KESTREL_OK) return status;
    if (overlaps(out, streams) || overlaps(out, read_logit) ||
        overlaps(out, norm_weight)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const uint64_t factor_bytes = stream_count_u * sizeof(float);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream, static_cast<size_t>(factor_bytes),
                                     &workspace);
    if (status != KESTREL_OK) return status;
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_m5_wide_read(
        streams.dtype, streams.data, read_logit.data, norm_weight.data,
        out.data, tokens_u, args->num_streams, args->hidden_size, args->eps,
        static_cast<float*>(workspace), stream->cuda_stream);
}

KestrelStatus wide_write_run(const KestrelContext* context,
                            KestrelStream* stream,
                            const KestrelMistral5WideWriteArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kWideWriteAllowedFlags,
                               sizeof(KestrelMistral5WideWriteArgs));
    if (status != KESTREL_OK) return status;
    ViewRef streams;
    ViewRef update;
    OptionalView extra;
    ViewRef write_logit;
    ViewRef retention_logit;
    ViewRef out;
    status = parse_required_view(context, args->streams, &streams);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->update, &update);
    if (status != KESTREL_OK) return status;
    status = parse_optional_view_checked(context, args->extra_update, &extra);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->write_logit, &write_logit);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->retention_logit,
                                 &retention_logit);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(streams);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(update);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(out);
    if (status != KESTREL_OK) return status;
    if (update.dtype != streams.dtype || out.dtype != streams.dtype) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(write_logit, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(retention_logit, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    if (!std::isfinite(args->max_forget)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->num_streams == 0 || args->hidden_size == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t stream_count_u = args->num_streams;
    const uint64_t hidden_u = args->hidden_size;
    const uint64_t width = stream_count_u * hidden_u;
    if (streams.rank != 2 || update.rank != 2 || out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = streams.shape[0];
    status = expect_shape2(streams, tokens_u, width);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(out, tokens_u, width);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(update, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    if (extra.has_value) {
        status = require_float_dtype(extra.view);
        if (status != KESTREL_OK) return status;
        if (extra.view.dtype != streams.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (extra.view.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = expect_shape2(extra.view, tokens_u, hidden_u);
        if (status != KESTREL_OK) return status;
        if (overlaps(out, extra.view)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    status = expect_shape1(write_logit, stream_count_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(retention_logit, stream_count_u);
    if (status != KESTREL_OK) return status;
    if (overlaps(out, streams) || overlaps(out, update) ||
        overlaps(out, write_logit) || overlaps(out, retention_logit)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const uint64_t scratch_bytes =
        stream_count_u * 2ull * sizeof(float);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream,
                                     static_cast<size_t>(scratch_bytes),
                                     &workspace);
    if (status != KESTREL_OK) return status;
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_m5_wide_write(
        streams.dtype, streams.data, update.data,
        extra.has_value ? extra.view.data : nullptr, extra.has_value,
        write_logit.data, retention_logit.data, out.data, tokens_u,
        args->num_streams, args->hidden_size, args->max_forget,
        static_cast<float*>(workspace), stream->cuda_stream);
}

KestrelStatus clamped_relu2_run(const KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelMistral5ClampedRelu2Args* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kClampedRelu2AllowedFlags,
                               sizeof(KestrelMistral5ClampedRelu2Args));
    if (status != KESTREL_OK) return status;
    ViewRef input;
    ViewRef out;
    status = parse_required_view(context, args->input, &input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(input);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(out);
    if (status != KESTREL_OK) return status;
    if (input.dtype != out.dtype) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!std::isfinite(args->clamp_scale) || args->clamp_scale <= 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (input.rank != 2 || out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t rows = input.shape[0];
    const uint64_t cols = input.shape[1];
    status = expect_shape2(out, rows, cols);
    if (status != KESTREL_OK) return status;
    if (overlaps(out, input)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (rows == 0 || cols == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_m5_clamped_relu2(
        input.dtype, input.data, out.data, rows * cols, args->clamp_scale,
        stream->cuda_stream);
}

KestrelStatus gdp_run(const KestrelContext* context,
                     KestrelStream* stream,
                     const KestrelMistral5GdpArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kGdpAllowedFlags, sizeof(KestrelMistral5GdpArgs));
    if (status != KESTREL_OK) return status;
    const bool has_lower_bound =
        (args->flags & KESTREL_MISTRAL5_GDP_FLAG_DECAY_LOWER_BOUND) != 0;
    ViewRef q, k, v, gate, decay, beta, conv_weight, dt_bias, a_log,
        norm_weight, out, conv_state, ssm_state, seq_slots, query_lens;
    status = parse_required_view(context, args->q, &q);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k, &k);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->v, &v);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->gate, &gate);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->decay, &decay);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->beta, &beta);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->conv_weight, &conv_weight);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->dt_bias, &dt_bias);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->a_log, &a_log);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->norm_weight, &norm_weight);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->conv_state, &conv_state);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->ssm_state, &ssm_state);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->seq_slots, &seq_slots);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->query_lens, &query_lens);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view :
         {&q, &k, &v, &gate, &decay, &beta, &conv_weight, &norm_weight, &out,
          &conv_state}) {
        status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
    }
    status = require_dtype(dt_bias, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(a_log, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(ssm_state, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    const uint32_t dtype = q.dtype;
    for (const ViewRef* view :
         {&k, &v, &gate, &decay, &beta, &conv_weight, &norm_weight, &out,
          &conv_state}) {
        if (view->dtype != dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (has_lower_bound && !std::isfinite(args->decay_lower_bound)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->num_k_heads == 0 || args->num_v_heads == 0 ||
        args->num_k_heads != args->num_v_heads ||
        args->num_householder == 0 || args->key_head_dim == 0 ||
        args->value_head_dim == 0 || args->conv_kernel == 0 ||
        !std::isfinite(args->rms_eps) || args->rms_eps < 0.0f ||
        !std::isfinite(args->l2norm_eps) || args->l2norm_eps < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t heads_u = args->num_k_heads;
    const uint64_t householder_u = args->num_householder;
    const uint64_t key_dim_u = args->key_head_dim;
    const uint64_t value_dim_u = args->value_head_dim;
    const uint64_t kernel_u = args->conv_kernel;
    uint64_t q_dim_u = 0;
    uint64_t k_dim_u = 0;
    uint64_t v_dim_u = 0;
    uint64_t out_dim_u = 0;
    status = checked_mul_u64(heads_u, key_dim_u, &q_dim_u);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(heads_u, householder_u, &k_dim_u);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(k_dim_u, key_dim_u, &k_dim_u);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(heads_u, householder_u, &v_dim_u);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(v_dim_u, value_dim_u, &v_dim_u);
    if (status != KESTREL_OK) return status;
    status = checked_mul_u64(heads_u, value_dim_u, &out_dim_u);
    if (status != KESTREL_OK) return status;
    uint64_t conv_total = q_dim_u;
    if (k_dim_u > std::numeric_limits<uint64_t>::max() - conv_total) {
        return KESTREL_ERR_INVALID_ARG;
    }
    conv_total += k_dim_u;
    if (v_dim_u > std::numeric_limits<uint64_t>::max() - conv_total) {
        return KESTREL_ERR_INVALID_ARG;
    }
    conv_total += v_dim_u;
    const uint64_t history_u = kernel_u - 1ull;
    if (q.rank != 2 || k.rank != 2 || v.rank != 2 || gate.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (decay.rank != 2 || beta.rank != 2 || out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = q.shape[0];
    status = expect_shape2(q, tokens_u, q_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(k, tokens_u, k_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(v, tokens_u, v_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(gate, tokens_u, out_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(decay, tokens_u, heads_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(beta, tokens_u, heads_u * householder_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(conv_weight, conv_total, kernel_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(dt_bias, heads_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(a_log, heads_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(norm_weight, out_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(out, tokens_u, out_dim_u);
    if (status != KESTREL_OK) return status;
    if (conv_state.rank != 3 || ssm_state.rank != 4) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t slots_u = conv_state.shape[0];
    if (ssm_state.shape[0] != slots_u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = expect_shape3(conv_state, slots_u, conv_total, history_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape4(ssm_state, slots_u, heads_u, value_dim_u,
                           key_dim_u);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* input :
         {&q, &k, &v, &gate, &decay, &beta, &conv_weight, &dt_bias, &a_log,
          &norm_weight, &conv_state, &ssm_state, &seq_slots, &query_lens}) {
        if (overlaps(out, *input)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!is_stream_capturing(stream)) {
        bool has_any = false;
        std::vector<M5SeqInfo> infos;
        status = parse_sequences_host(context, stream, seq_slots, query_lens,
                                      tokens_u, slots_u, &has_any, &infos);
        if (status != KESTREL_OK) return status;
    } else {
        status = check_sequence_views_capture(seq_slots, query_lens, tokens_u,
                                              slots_u);
        if (status != KESTREL_OK) return status;
    }
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const uint64_t num_seqs = seq_slots.shape[0];
    uint64_t per_seq_floats = 0;
    if (conv_total > std::numeric_limits<uint64_t>::max() - q_dim_u) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    per_seq_floats = conv_total + q_dim_u;
    if (k_dim_u > std::numeric_limits<uint64_t>::max() - per_seq_floats) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    per_seq_floats += k_dim_u;
    if (out_dim_u > std::numeric_limits<uint64_t>::max() - per_seq_floats) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    per_seq_floats += out_dim_u;
    uint64_t float_count = 0;
    status = checked_mul_u64(num_seqs, per_seq_floats, &float_count);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    const bool fast_gdp_workspace =
        num_seqs > 0 &&
        (dtype == KESTREL_DTYPE_F32 || dtype == KESTREL_DTYPE_F16 ||
         dtype == KESTREL_DTYPE_BF16) &&
        args->num_householder == 3 && args->key_head_dim == 128 &&
        args->value_head_dim == 64 && args->conv_kernel == 4;
    if (fast_gdp_workspace) {
        if (conv_total > std::numeric_limits<uint64_t>::max() - out_dim_u) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const uint64_t fast_per_token = conv_total + out_dim_u;
        uint64_t fast_floats = 0;
        status = checked_mul_u64(tokens_u, fast_per_token, &fast_floats);
        if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
        if (fast_floats > float_count) {
            float_count = fast_floats;
        }
    }
    uint64_t float_bytes = 0;
    status = checked_mul_u64(float_count, sizeof(float), &float_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    if (float_bytes >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t total_bytes = static_cast<size_t>(float_bytes);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream, total_bytes, &workspace);
    if (status != KESTREL_OK) return status;
    if (total_bytes == 0) {
        return KESTREL_OK;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_m5_gdp(
        dtype, q.data, k.data, v.data, gate.data, decay.data, beta.data,
        conv_weight.data, dt_bias.data, a_log.data, norm_weight.data,
        out.data, conv_state.data, ssm_state.data, seq_slots.data,
        query_lens.data, tokens_u, num_seqs, slots_u, args->num_k_heads,
        args->num_householder, args->key_head_dim, args->value_head_dim,
        args->conv_kernel, args->decay_lower_bound, has_lower_bound,
        args->rms_eps, args->l2norm_eps, static_cast<float*>(workspace),
        stream->cuda_stream);
}

KestrelStatus dsa_indexer_run(const KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelMistral5DsaIndexerArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kIndexerAllowedFlags,
                               sizeof(KestrelMistral5DsaIndexerArgs));
    if (status != KESTREL_OK) return status;
    const bool fp8_indexer =
        (args->flags & KESTREL_MISTRAL5_DSA_INDEXER_FLAG_FP8_INDEXER) != 0;
    ViewRef hidden, q_norm_w, q_norm_b, k_norm_w, k_norm_b, k_cache,
        positions, seq_slots, query_lens, selected_out;
    status = parse_required_view(context, args->hidden, &hidden);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->q_input_norm_weight,
                                 &q_norm_w);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->q_input_norm_bias, &q_norm_b);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_norm_weight, &k_norm_w);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_norm_bias, &k_norm_b);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_cache, &k_cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->positions, &positions);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->seq_slots, &seq_slots);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->query_lens, &query_lens);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->selected_out, &selected_out);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view :
         {&hidden, &q_norm_w, &q_norm_b, &k_norm_w, &k_norm_b, &k_cache}) {
        status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
    }
    status = require_dtype(selected_out, KESTREL_DTYPE_INT32);
    if (status != KESTREL_OK) return status;
    const uint32_t dtype = hidden.dtype;
    for (const ViewRef* view :
         {&q_norm_w, &q_norm_b, &k_norm_w, &k_norm_b, &k_cache}) {
        if (view->dtype != dtype) return KESTREL_ERR_INVALID_ARG;
    }
    if (args->num_heads == 0 || args->index_head_dim == 0 ||
        args->topk == 0 || !std::isfinite(args->norm_eps) ||
        args->norm_eps <= 0.0f || !std::isfinite(args->q_amax_floor) ||
        args->q_amax_floor < 0.0f || !std::isfinite(args->k_amax_floor) ||
        args->k_amax_floor < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t heads_u = args->num_heads;
    const uint64_t head_dim_u = args->index_head_dim;
    const uint64_t topk_u = args->topk;
    uint64_t q_width_u = 0;
    status = checked_mul_u64(heads_u, head_dim_u, &q_width_u);
    if (status != KESTREL_OK) return status;
    if (hidden.rank != 2 || k_cache.rank != 3 || selected_out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = hidden.shape[0];
    const uint64_t hidden_size_u = hidden.shape[1];
    const uint64_t slots_u = k_cache.shape[0];
    const uint64_t max_context_u = k_cache.shape[1];
    if (hidden_size_u == 0 || slots_u == 0 || max_context_u == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (max_context_u > 0x80000000ull) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    status = expect_shape2(hidden, tokens_u, hidden_size_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(q_norm_w, hidden_size_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(q_norm_b, hidden_size_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(k_norm_w, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(k_norm_b, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape3(k_cache, slots_u, max_context_u, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(selected_out, tokens_u, topk_u);
    if (status != KESTREL_OK) return status;
    WeightRef wq_b;
    WeightRef wk;
    WeightRef weights_proj;
    status = m5_weight_ref(context, args->wq_b_weight, &wq_b);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->wk_weight, &wk);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->weights_proj_weight,
                           &weights_proj);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(wq_b, q_width_u, hidden_size_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(wk, head_dim_u, hidden_size_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(weights_proj, heads_u, hidden_size_u);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* input :
         {&hidden, &q_norm_w, &q_norm_b, &k_norm_w, &k_norm_b, &k_cache,
          &positions, &seq_slots, &query_lens}) {
        if (overlaps(selected_out, *input)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (!is_stream_capturing(stream)) {
        bool has_any = false;
        std::vector<M5SeqInfo> infos;
        status = parse_sequences_host(context, stream, seq_slots, query_lens,
                                      tokens_u, slots_u, &has_any, &infos);
        if (status != KESTREL_OK) return status;
        std::vector<uint32_t> token_positions;
        status = parse_positions_host(stream, positions, tokens_u,
                                      max_context_u, &token_positions);
        if (status != KESTREL_OK) return status;
        status = validate_positions_order(infos, token_positions);
        if (status != KESTREL_OK) return status;
    } else {
        status = check_sequence_views_capture(seq_slots, query_lens, tokens_u,
                                              slots_u);
        if (status != KESTREL_OK) return status;
        status = check_positions_view_capture(positions, tokens_u);
        if (status != KESTREL_OK) return status;
    }
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const uint64_t num_seqs = seq_slots.shape[0];
    M5IndexerScratch layout =
        m5_indexer_scratch_layout(hidden_size_u, heads_u, head_dim_u, topk_u);
    uint64_t float_count = 0;
    status = checked_mul_u64(num_seqs, layout.per_seq_floats, &float_count);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    uint64_t float_bytes = 0;
    status = checked_mul_u64(float_count, sizeof(float), &float_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    uint64_t id_count = 0;
    status = checked_mul_u64(num_seqs, topk_u, &id_count);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    uint64_t id_bytes = 0;
    status = checked_mul_u64(id_count, sizeof(int32_t), &id_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    if (float_bytes >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max() - 15)) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    uint64_t ids_offset = align_up_checked(float_bytes, 4ull);
    if (ids_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        id_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) -
                        ids_offset) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t total_bytes = static_cast<size_t>(ids_offset + id_bytes);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream, total_bytes, &workspace);
    if (status != KESTREL_OK) return status;
    uint8_t* base = static_cast<uint8_t*>(workspace);
    float* float_ws = reinterpret_cast<float*>(base);
    int32_t* heap_ids = reinterpret_cast<int32_t*>(base + ids_offset);
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_m5_dsa_indexer(
        dtype, hidden.data, q_norm_w.data, q_norm_b.data,
        weight_desc_from_ref(wq_b), weight_desc_from_ref(wk),
        weight_desc_from_ref(weights_proj), k_norm_w.data, k_norm_b.data,
        k_cache.data, positions.data, seq_slots.data, query_lens.data,
        reinterpret_cast<int32_t*>(selected_out.data), layout, float_ws,
        heap_ids, tokens_u, num_seqs, slots_u, max_context_u, hidden_size_u,
        args->num_heads, args->index_head_dim, args->topk, args->norm_eps,
        args->q_amax_floor, args->k_amax_floor, fp8_indexer,
        stream->cuda_stream);
}

KestrelStatus dsa_attention_run(const KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelMistral5DsaAttentionArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kAttentionAllowedFlags,
                               sizeof(KestrelMistral5DsaAttentionArgs));
    if (status != KESTREL_OK) return status;
    const bool fp8_kv =
        (args->flags & KESTREL_MISTRAL5_DSA_ATTENTION_FLAG_FP8_KV_CACHE) != 0;
    ViewRef q, k, v, k_cache, v_cache, positions, seq_slots, query_lens, out;
    OptionalView selected;
    status = parse_required_view(context, args->q, &q);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k, &k);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->v, &v);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_cache, &k_cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->v_cache, &v_cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->positions, &positions);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->seq_slots, &seq_slots);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->query_lens, &query_lens);
    if (status != KESTREL_OK) return status;
    status = parse_optional_view_checked(context, args->selected_indices,
                                         &selected);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view :
         {&q, &k, &v, &k_cache, &v_cache, &out}) {
        status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
    }
    const uint32_t dtype = q.dtype;
    for (const ViewRef* view : {&k, &v, &k_cache, &v_cache, &out}) {
        if (view->dtype != dtype) return KESTREL_ERR_INVALID_ARG;
    }
    if (selected.has_value) {
        status = require_dtype(selected.view, KESTREL_DTYPE_INT32);
        if (status != KESTREL_OK) return status;
    }
    status = require_dtype(positions, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(seq_slots, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(query_lens, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    if (args->num_q_heads == 0 || args->num_kv_heads != 1 ||
        args->head_dim == 0 || !std::isfinite(args->softmax_scale) ||
        !std::isfinite(args->kv_cache_scale_floor) ||
        args->kv_cache_scale_floor < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (fp8_kv && (args->head_dim % 128u) != 0u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t q_heads_u = args->num_q_heads;
    const uint64_t head_dim_u = args->head_dim;
    if (q.rank != 3 || k.rank != 3 || v.rank != 3 || out.rank != 3) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (k_cache.rank != 3 || v_cache.rank != 3) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = q.shape[0];
    const uint64_t slots_u = k_cache.shape[0];
    const uint64_t max_context_u = k_cache.shape[1];
    if (slots_u == 0 || max_context_u == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = expect_shape3(q, tokens_u, q_heads_u, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape3(k, tokens_u, 1ull, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape3(v, tokens_u, 1ull, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape3(k_cache, slots_u, max_context_u, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape3(v_cache, slots_u, max_context_u, head_dim_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape3(out, tokens_u, q_heads_u, head_dim_u);
    if (status != KESTREL_OK) return status;
    uint64_t selected_width_u = 0;
    if (selected.has_value) {
        if (selected.view.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (selected.view.shape[0] != tokens_u ||
            selected.view.shape[1] == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        selected_width_u = selected.view.shape[1];
        if (selected_width_u >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return KESTREL_ERR_UNSUPPORTED;
        }
    }
    for (const ViewRef* input :
         {&q, &k, &v, &k_cache, &v_cache, &positions, &seq_slots,
          &query_lens}) {
        if (overlaps(out, *input)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (selected.has_value && overlaps(out, selected.view)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!is_stream_capturing(stream)) {
        bool has_any = false;
        std::vector<M5SeqInfo> infos;
        status = parse_sequences_host(context, stream, seq_slots, query_lens,
                                      tokens_u, slots_u, &has_any, &infos);
        if (status != KESTREL_OK) return status;
        std::vector<uint32_t> token_positions;
        status = parse_positions_host(stream, positions, tokens_u,
                                      max_context_u, &token_positions);
        if (status != KESTREL_OK) return status;
        status = validate_positions_order(infos, token_positions);
        if (status != KESTREL_OK) return status;
    } else {
        status = check_sequence_views_capture(seq_slots, query_lens, tokens_u,
                                              slots_u);
        if (status != KESTREL_OK) return status;
        status = check_positions_view_capture(positions, tokens_u);
        if (status != KESTREL_OK) return status;
    }
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const uint64_t num_seqs = seq_slots.shape[0];
    uint64_t acc_float_count = 0;
    status = checked_mul_u64(num_seqs, q_heads_u, &acc_float_count);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    status = checked_mul_u64(acc_float_count, head_dim_u, &acc_float_count);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    uint64_t acc_bytes = 0;
    status = checked_mul_u64(acc_float_count, sizeof(float), &acc_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    uint64_t candidate_count = 0;
    if (selected.has_value) {
        status = checked_mul_u64(num_seqs, selected_width_u,
                                 &candidate_count);
        if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    }
    uint64_t candidate_bytes = 0;
    status = checked_mul_u64(candidate_count, sizeof(int32_t),
                             &candidate_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    if (acc_bytes >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max() - 15)) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    uint64_t cand_offset = align_up_checked(acc_bytes, 4ull);
    if (cand_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        candidate_bytes >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max()) -
                cand_offset) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t total_bytes =
        static_cast<size_t>(cand_offset + candidate_bytes);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream, total_bytes, &workspace);
    if (status != KESTREL_OK) return status;
    uint8_t* base = static_cast<uint8_t*>(workspace);
    float* acc_ws = reinterpret_cast<float*>(base);
    int32_t* candidate_ws =
        selected.has_value
            ? reinterpret_cast<int32_t*>(base + cand_offset)
            : nullptr;
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_m5_dsa_attention(
        dtype, q.data, k.data, v.data, k_cache.data, v_cache.data,
        positions.data, selected.has_value ? selected.view.data : nullptr,
        selected.has_value, seq_slots.data, query_lens.data, out.data,
        tokens_u, num_seqs, slots_u, max_context_u, args->num_q_heads,
        args->head_dim, static_cast<uint32_t>(selected_width_u),
        args->softmax_scale, args->kv_cache_scale_floor, fp8_kv, acc_ws,
        candidate_ws, stream->cuda_stream);
}

KestrelStatus moe_load_optional_bias(const KestrelContext* context,
                                    const KestrelMistral5LatentMoeArgs* args,
                                    OptionalView* bias) {
    KestrelStatus status = parse_optional_view_checked(context, args->router_bias,
                                                       bias);
    if (status != KESTREL_OK) return status;
    if (!bias->has_value) {
        return KESTREL_OK;
    }
    status = require_dtype(bias->view, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    if (bias->view.rank != 1) return KESTREL_ERR_INVALID_ARG;
    if (bias->view.shape[0] != static_cast<uint64_t>(args->num_experts)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus latent_moe_run(const KestrelContext* context,
                            KestrelStream* stream,
                            const KestrelMistral5LatentMoeArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kMoeAllowedFlags,
                               sizeof(KestrelMistral5LatentMoeArgs));
    if (status != KESTREL_OK) return status;
    const bool bias_on_logits =
        (args->flags & KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS) != 0;
    ViewRef ffn_input;
    ViewRef shortcut;
    ViewRef routed_norm;
    ViewRef out;
    status = parse_required_view(context, args->ffn_input, &ffn_input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->shortcut, &shortcut);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->routed_norm_weight,
                                 &routed_norm);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view :
         {&ffn_input, &shortcut, &routed_norm, &out}) {
        status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
    }
    const uint32_t dtype = ffn_input.dtype;
    for (const ViewRef* view : {&shortcut, &routed_norm, &out}) {
        if (view->dtype != dtype) return KESTREL_ERR_INVALID_ARG;
    }
    if (args->num_experts == 0 || args->top_k == 0 ||
        args->top_k > args->num_experts || args->hidden_size == 0 ||
        args->latent_size == 0 || args->expert_hidden_size == 0 ||
        args->shared_hidden_size == 0 || !std::isfinite(args->routed_scale) ||
        !std::isfinite(args->clamp_scale) ||
        args->clamp_scale <= 0.0f || !std::isfinite(args->eps) ||
        args->eps < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t hidden_u = args->hidden_size;
    const uint64_t latent_u = args->latent_size;
    if (ffn_input.rank != 2 || shortcut.rank != 2 || out.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = ffn_input.shape[0];
    status = expect_shape2(ffn_input, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(shortcut, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(routed_norm, latent_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(out, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    OptionalView bias;
    status = moe_load_optional_bias(context, args, &bias);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* input : {&ffn_input, &shortcut, &routed_norm}) {
        if (overlaps(out, *input)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    const uint64_t experts_u = args->num_experts;
    const uint64_t top_k_u = args->top_k;
    const uint64_t expert_hidden_u = args->expert_hidden_size;
    const uint64_t shared_hidden_u = args->shared_hidden_size;
    WeightRef gate;
    WeightRef routed_down;
    WeightRef routed_up;
    WeightRef shared_w1;
    WeightRef shared_w2;
    status = m5_weight_ref(context, args->gate_weight, &gate);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->routed_down_weight, &routed_down);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->routed_up_weight, &routed_up);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->shared_w1, &shared_w1);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->shared_w2, &shared_w2);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(gate, experts_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(routed_down, latent_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(routed_up, hidden_u, latent_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(shared_w1, shared_hidden_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(shared_w2, hidden_u, shared_hidden_u);
    if (status != KESTREL_OK) return status;
    if (args->expert_w1 == nullptr || args->expert_w2 == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (experts_u >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                              sizeof(KestrelPreparedWeight*))) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    std::vector<KestrelPreparedWeight*> w1_ptrs(static_cast<size_t>(experts_u));
    std::vector<KestrelPreparedWeight*> w2_ptrs(static_cast<size_t>(experts_u));
    std::memcpy(w1_ptrs.data(), args->expert_w1,
                static_cast<size_t>(experts_u) *
                    sizeof(KestrelPreparedWeight*));
    std::memcpy(w2_ptrs.data(), args->expert_w2,
                static_cast<size_t>(experts_u) *
                    sizeof(KestrelPreparedWeight*));
    std::vector<WeightDesc> descriptors;
    if (experts_u >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                              (2ull * sizeof(WeightDesc)))) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    descriptors.resize(static_cast<size_t>(experts_u * 2ull));
    for (uint64_t expert = 0; expert < experts_u; ++expert) {
        WeightRef w1;
        status = m5_weight_ref(context, w1_ptrs[static_cast<size_t>(expert)],
                               &w1);
        if (status != KESTREL_OK) return status;
        status = expect_weight_shape_match(w1, expert_hidden_u, latent_u);
        if (status != KESTREL_OK) return status;
        descriptors[static_cast<size_t>(expert)] = weight_desc_from_ref(w1);
    }
    for (uint64_t expert = 0; expert < experts_u; ++expert) {
        WeightRef w2;
        status = m5_weight_ref(context, w2_ptrs[static_cast<size_t>(expert)],
                               &w2);
        if (status != KESTREL_OK) return status;
        status = expect_weight_shape_match(w2, latent_u, expert_hidden_u);
        if (status != KESTREL_OK) return status;
        descriptors[static_cast<size_t>(experts_u + expert)] =
            weight_desc_from_ref(w2);
    }
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const uint64_t num_experts = experts_u;
    const uint64_t top_k = top_k_u;
    M5MoeScratch layout = m5_moe_scratch_layout(
        num_experts, top_k, latent_u, expert_hidden_u, shared_hidden_u,
        hidden_u);
    uint64_t per_token_bytes = 0;
    status = checked_mul_u64(layout.total, sizeof(float), &per_token_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    constexpr uint64_t kScratchBudgetBytes = 64ull * 1024 * 1024;
    uint64_t chunk_tokens = tokens_u;
    if (chunk_tokens > 0x7FFFFFFFull) {
        chunk_tokens = 0x7FFFFFFFull;
    }
    if (per_token_bytes > 0) {
        uint64_t budget_tokens = kScratchBudgetBytes / per_token_bytes;
        if (budget_tokens == 0) budget_tokens = 1;
        if (chunk_tokens > budget_tokens) {
            chunk_tokens = budget_tokens;
        }
    }
    if (chunk_tokens > 0x7FFFFFFFull) chunk_tokens = 0x7FFFFFFFull;
    uint64_t scratch_bytes = 0;
    status = checked_mul_u64(chunk_tokens, per_token_bytes, &scratch_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    if (scratch_bytes >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const size_t total_bytes = static_cast<size_t>(scratch_bytes);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream, total_bytes, &workspace);
    if (status != KESTREL_OK) return status;
    uint8_t* base = static_cast<uint8_t*>(workspace);
    float* scratch_ws = reinterpret_cast<float*>(base);
    const WeightDesc* desc_device = nullptr;
    status = ensure_m5_desc_table_locked(stream, descriptors, &desc_device);
    if (status != KESTREL_OK) return status;
    const WeightDesc* device_w1 = desc_device;
    const WeightDesc* device_w2 = desc_device + experts_u;
    const WeightDesc gate_desc = weight_desc_from_ref(gate);
    const WeightDesc routed_down_desc = weight_desc_from_ref(routed_down);
    const WeightDesc routed_up_desc = weight_desc_from_ref(routed_up);
    const WeightDesc shared_w1_desc = weight_desc_from_ref(shared_w1);
    const WeightDesc shared_w2_desc = weight_desc_from_ref(shared_w2);
    for (uint64_t token_start = 0; token_start < tokens_u;
         token_start += chunk_tokens) {
        const uint64_t remaining = tokens_u - token_start;
        const uint64_t current_chunk =
            remaining < chunk_tokens ? remaining : chunk_tokens;
        status = activate_context(context);
        if (status != KESTREL_OK) return status;
        status = launch_m5_latent_moe(
            dtype, ffn_input.data, shortcut.data, gate_desc,
            bias.has_value ? bias.view.data : nullptr, bias.has_value,
            routed_down_desc, routed_norm.data, routed_up_desc, device_w1,
            device_w2, shared_w1_desc, shared_w2_desc, out.data, layout,
            scratch_ws, token_start, current_chunk, num_experts, top_k,
            hidden_u, latent_u, expert_hidden_u, shared_hidden_u,
            args->routed_scale, args->clamp_scale, args->eps, bias_on_logits,
            stream->cuda_stream);
        if (status != KESTREL_OK) return status;
    }
    return KESTREL_OK;
}

KestrelStatus latent_moe_route_run(const KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelMistral5LatentMoeRouteArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags,
                               kMoeAllowedFlags,
                               sizeof(KestrelMistral5LatentMoeRouteArgs));
    if (status != KESTREL_OK) return status;
    const bool bias_on_logits =
        (args->flags & KESTREL_MISTRAL5_MOE_FLAG_BIAS_ON_LOGITS) != 0;
    ViewRef shortcut;
    ViewRef selected_idx;
    ViewRef selected_weight;
    status = parse_required_view(context, args->shortcut, &shortcut);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->selected_idx, &selected_idx);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->selected_weight,
                                 &selected_weight);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(shortcut);
    if (status != KESTREL_OK) return status;
    status = require_dtype(selected_idx, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(selected_weight, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    OptionalView bias;
    status = parse_optional_view_checked(context, args->router_bias, &bias);
    if (status != KESTREL_OK) return status;
    if (bias.has_value) {
        status = require_dtype(bias.view, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) return status;
        if (bias.view.rank != 1 ||
            bias.view.shape[0] !=
                static_cast<uint64_t>(args->num_experts)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (args->num_experts == 0 || args->top_k == 0 ||
        args->top_k > args->num_experts || args->hidden_size == 0 ||
        !std::isfinite(args->routed_scale)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t hidden_u = args->hidden_size;
    const uint64_t top_k_u = args->top_k;
    const uint64_t experts_u = args->num_experts;
    if (shortcut.rank != 2 || selected_idx.rank != 2 ||
        selected_weight.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = shortcut.shape[0];
    status = expect_shape2(shortcut, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(selected_idx, tokens_u, top_k_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(selected_weight, tokens_u, top_k_u);
    if (status != KESTREL_OK) return status;
    const ViewRef* route_views[] = {&shortcut, &selected_idx, &selected_weight};
    for (size_t left = 0; left < 3; ++left) {
        for (size_t right = left + 1; right < 3; ++right) {
            if (overlaps(*route_views[left], *route_views[right])) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
    }
    if (bias.has_value) {
        for (size_t index = 0; index < 3; ++index) {
            if (overlaps(*route_views[index], bias.view)) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
    }
    WeightRef gate;
    status = m5_weight_ref(context, args->gate_weight, &gate);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(gate, experts_u, hidden_u);
    if (status != KESTREL_OK) return status;
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const M5MoeRouteScratch layout =
        m5_moe_route_scratch_layout(experts_u, top_k_u);
    uint64_t per_token_bytes = 0;
    status = checked_mul_u64(layout.total, sizeof(float), &per_token_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    constexpr uint64_t kRouteScratchBudgetBytes = 64ull * 1024 * 1024;
    uint64_t chunk_tokens = tokens_u;
    if (per_token_bytes > 0) {
        uint64_t budget_tokens = kRouteScratchBudgetBytes / per_token_bytes;
        if (budget_tokens == 0) budget_tokens = 1;
        if (chunk_tokens > budget_tokens) chunk_tokens = budget_tokens;
    }
    if (chunk_tokens > 0x7FFFFFFFull) chunk_tokens = 0x7FFFFFFFull;
    uint64_t scratch_bytes = 0;
    status = checked_mul_u64(chunk_tokens, per_token_bytes, &scratch_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    if (scratch_bytes >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    const WeightDesc gate_desc = weight_desc_from_ref(gate);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream,
                                     static_cast<size_t>(scratch_bytes),
                                     &workspace);
    if (status != KESTREL_OK) return status;
    float* scratch_ws = static_cast<float*>(workspace);
    for (uint64_t token_start = 0; token_start < tokens_u;
         token_start += chunk_tokens) {
        const uint64_t remaining = tokens_u - token_start;
        const uint64_t current_chunk =
            remaining < chunk_tokens ? remaining : chunk_tokens;
        status = activate_context(context);
        if (status != KESTREL_OK) return status;
        status = launch_m5_latent_moe_route(
            shortcut.dtype, shortcut.data, gate_desc,
            bias.has_value ? bias.view.data : nullptr, bias.has_value,
            selected_idx.data, selected_weight.data, layout, scratch_ws,
            token_start, current_chunk, experts_u, top_k_u, hidden_u,
            args->routed_scale, bias_on_logits, stream->cuda_stream);
        if (status != KESTREL_OK) return status;
    }
    return KESTREL_OK;
}

KestrelStatus check_cached_pool_layout(const KestrelContext* context,
                                      const KestrelExpertPool* pool,
                                      uint64_t hidden_u,
                                      uint64_t latent_u,
                                      uint64_t expert_hidden_u,
                                      uint64_t shared_hidden_u) {
    (void)shared_hidden_u;
    (void)hidden_u;
    if (pool == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    KestrelStatus status = validate_context_expert_pool(context, pool);
    if (status != KESTREL_OK) return status;
    uint64_t two_expert_hidden = 0;
    status = checked_mul_u64(expert_hidden_u, 2, &two_expert_hidden);
    if (status != KESTREL_OK) return KESTREL_ERR_INVALID_ARG;
    if (pool->gate_up_rows != two_expert_hidden ||
        pool->gate_up_cols != latent_u || pool->down_rows != latent_u ||
        pool->down_cols != expert_hidden_u) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint32_t block_elements = 0;
    const bool native = native_quant_block_info(pool->quant_kind,
                                                &block_elements, nullptr);
    if (native) {
        if (pool->group_size != block_elements) {
            return KESTREL_ERR_INVALID_ARG;
        }
    } else if (pool->quant_kind == KESTREL_QUANT_BLOCK_SCALED) {
        if (pool->group_size != 32) {
            return KESTREL_ERR_INVALID_ARG;
        }
    } else if (pool->quant_kind == KESTREL_QUANT_PER_CHANNEL) {
        if (pool->group_size != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
    } else if (pool->quant_kind == KESTREL_QUANT_NVFP4) {
        if (pool->group_size != 16) {
            return KESTREL_ERR_INVALID_ARG;
        }
    } else {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (pool->max_slots > 0 &&
        (pool->gate_up_data == nullptr || pool->down_data == nullptr ||
         (pool->gate_up_scale_bytes > 0 && pool->gate_up_scales == nullptr) ||
         (pool->down_scale_bytes > 0 && pool->down_scales == nullptr) ||
         (pool->quant_kind == KESTREL_QUANT_NVFP4 &&
          (pool->gate_up_global_scales == nullptr ||
           pool->down_global_scales == nullptr)))) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus latent_moe_cached_run(const KestrelContext* context,
                                   KestrelStream* stream,
                                   const KestrelMistral5LatentMoeCachedArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    status = check_args_header(args, args->struct_size, args->flags, 0u,
                               sizeof(KestrelMistral5LatentMoeCachedArgs));
    if (status != KESTREL_OK) return status;
    if (args->num_experts == 0 || args->top_k == 0 ||
        args->top_k > args->num_experts || args->hidden_size == 0 ||
        args->latent_size == 0 || args->expert_hidden_size == 0 ||
        args->shared_hidden_size == 0 || !std::isfinite(args->clamp_scale) ||
        args->clamp_scale <= 0.0f || !std::isfinite(args->eps) ||
        args->eps < 0.0f) {
        return KESTREL_ERR_INVALID_ARG;
    }
    ViewRef ffn_input;
    ViewRef shortcut;
    ViewRef routed_norm;
    ViewRef out;
    ViewRef expert_slots;
    ViewRef selected_idx;
    ViewRef selected_weight;
    status = parse_required_view(context, args->ffn_input, &ffn_input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->shortcut, &shortcut);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->routed_norm_weight,
                                 &routed_norm);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->expert_slots, &expert_slots);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->selected_idx, &selected_idx);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->selected_weight,
                                 &selected_weight);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view :
         {&ffn_input, &shortcut, &routed_norm, &out}) {
        status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
    }
    const uint32_t dtype = ffn_input.dtype;
    for (const ViewRef* view : {&shortcut, &routed_norm, &out}) {
        if (view->dtype != dtype) return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(expert_slots, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(selected_idx, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(selected_weight, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    const uint64_t hidden_u = args->hidden_size;
    const uint64_t latent_u = args->latent_size;
    const uint64_t expert_hidden_u = args->expert_hidden_size;
    const uint64_t shared_hidden_u = args->shared_hidden_size;
    const uint64_t experts_u = args->num_experts;
    const uint64_t top_k_u = args->top_k;
    if (ffn_input.rank != 2 || shortcut.rank != 2 || out.rank != 2 ||
        selected_idx.rank != 2 || selected_weight.rank != 2 ||
        routed_norm.rank != 1 || expert_slots.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t tokens_u = ffn_input.shape[0];
    status = expect_shape2(ffn_input, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(shortcut, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(out, tokens_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(routed_norm, latent_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape1(expert_slots, experts_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(selected_idx, tokens_u, top_k_u);
    if (status != KESTREL_OK) return status;
    status = expect_shape2(selected_weight, tokens_u, top_k_u);
    if (status != KESTREL_OK) return status;
    const ViewRef* views[] = {&ffn_input,       &shortcut,
                              &routed_norm,     &out,
                              &expert_slots,    &selected_idx,
                              &selected_weight};
    for (size_t left = 0; left < 7; ++left) {
        for (size_t right = left + 1; right < 7; ++right) {
            if (overlaps(*views[left], *views[right])) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
    }
    WeightRef routed_down;
    WeightRef routed_up;
    WeightRef shared_w1;
    WeightRef shared_w2;
    status = m5_weight_ref(context, args->routed_down_weight, &routed_down);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->routed_up_weight, &routed_up);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->shared_w1, &shared_w1);
    if (status != KESTREL_OK) return status;
    status = m5_weight_ref(context, args->shared_w2, &shared_w2);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(routed_down, latent_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(routed_up, hidden_u, latent_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(shared_w1, shared_hidden_u, hidden_u);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape_match(shared_w2, hidden_u, shared_hidden_u);
    if (status != KESTREL_OK) return status;
    const KestrelExpertPool* pool = args->expert_pool;
    status = check_cached_pool_layout(context, pool, hidden_u, latent_u,
                                      expert_hidden_u, shared_hidden_u);
    if (status != KESTREL_OK) return status;
    if (tokens_u == 0) {
        return KESTREL_OK;
    }
    const M5MoeCachedScratch layout = m5_moe_cached_scratch_layout(
        latent_u, expert_hidden_u, shared_hidden_u, hidden_u);
    uint64_t per_token_bytes = 0;
    status = checked_mul_u64(layout.total, sizeof(float), &per_token_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    constexpr uint64_t kCachedScratchBudgetBytes = 64ull * 1024 * 1024;
    uint64_t chunk_tokens = tokens_u;
    if (per_token_bytes > 0) {
        uint64_t budget_tokens = kCachedScratchBudgetBytes / per_token_bytes;
        if (budget_tokens == 0) budget_tokens = 1;
        if (chunk_tokens > budget_tokens) chunk_tokens = budget_tokens;
    }
    if (chunk_tokens > 0x7FFFFFFFull) chunk_tokens = 0x7FFFFFFFull;
    uint64_t scratch_bytes = 0;
    status = checked_mul_u64(chunk_tokens, per_token_bytes, &scratch_bytes);
    if (status != KESTREL_OK) return KESTREL_ERR_OUT_OF_MEMORY;
    if (scratch_bytes >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    ExpertPoolKernelDesc pool_desc{};
    pool_desc.gate_up_data = static_cast<const uint8_t*>(pool->gate_up_data);
    pool_desc.gate_up_scales =
        static_cast<const uint8_t*>(pool->gate_up_scales);
    pool_desc.down_data = static_cast<const uint8_t*>(pool->down_data);
    pool_desc.down_scales = static_cast<const uint8_t*>(pool->down_scales);
    pool_desc.gate_up_data_bytes = pool->gate_up_data_bytes;
    pool_desc.gate_up_scale_bytes = pool->gate_up_scale_bytes;
    pool_desc.down_data_bytes = pool->down_data_bytes;
    pool_desc.down_scale_bytes = pool->down_scale_bytes;
    pool_desc.max_slots = pool->max_slots;
    pool_desc.quant_kind = pool->quant_kind;
    pool_desc.group_size = pool->group_size;
    pool_desc.gate_up_global_scales = pool->gate_up_global_scales;
    pool_desc.down_global_scales = pool->down_global_scales;
    const WeightDesc routed_down_desc = weight_desc_from_ref(routed_down);
    const WeightDesc routed_up_desc = weight_desc_from_ref(routed_up);
    const WeightDesc shared_w1_desc = weight_desc_from_ref(shared_w1);
    const WeightDesc shared_w2_desc = weight_desc_from_ref(shared_w2);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream,
                                     static_cast<size_t>(scratch_bytes),
                                     &workspace);
    if (status != KESTREL_OK) return status;
    float* scratch_ws = static_cast<float*>(workspace);
    for (uint64_t token_start = 0; token_start < tokens_u;
         token_start += chunk_tokens) {
        const uint64_t remaining = tokens_u - token_start;
        const uint64_t current_chunk =
            remaining < chunk_tokens ? remaining : chunk_tokens;
        status = activate_context(context);
        if (status != KESTREL_OK) return status;
        status = launch_m5_latent_moe_cached(
            dtype, ffn_input.data, shortcut.data, routed_down_desc,
            routed_norm.data, routed_up_desc, shared_w1_desc, shared_w2_desc,
            pool_desc, expert_slots.data, selected_idx.data,
            selected_weight.data, out.data, layout, scratch_ws, token_start,
            current_chunk, experts_u, top_k_u, hidden_u, latent_u,
            expert_hidden_u, shared_hidden_u, args->clamp_scale, args->eps,
            stream->cuda_stream);
        if (status != KESTREL_OK) return status;
    }
    return KESTREL_OK;
}

}  // namespace

KestrelStatus api_wide_read(KestrelContext* context,
                           KestrelStream* stream,
                           const KestrelMistral5WideReadArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return wide_read_run(context, stream, args);
    });
}

KestrelStatus api_wide_write(KestrelContext* context,
                            KestrelStream* stream,
                            const KestrelMistral5WideWriteArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return wide_write_run(context, stream, args);
    });
}

KestrelStatus api_clamped_relu2(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelMistral5ClampedRelu2Args* args) {
    return guarded([&]() -> KestrelStatus {
        return clamped_relu2_run(context, stream, args);
    });
}

KestrelStatus api_gdp(KestrelContext* context,
                     KestrelStream* stream,
                     const KestrelMistral5GdpArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return gdp_run(context, stream, args);
    });
}

KestrelStatus api_dsa_indexer(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelMistral5DsaIndexerArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return dsa_indexer_run(context, stream, args);
    });
}

KestrelStatus api_dsa_attention(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelMistral5DsaAttentionArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return dsa_attention_run(context, stream, args);
    });
}

KestrelStatus api_latent_moe(KestrelContext* context,
                            KestrelStream* stream,
                            const KestrelMistral5LatentMoeArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return latent_moe_run(context, stream, args);
    });
}

KestrelStatus api_latent_moe_route(KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelMistral5LatentMoeRouteArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return latent_moe_route_run(context, stream, args);
    });
}

KestrelStatus api_latent_moe_cached(KestrelContext* context,
                                   KestrelStream* stream,
                                   const KestrelMistral5LatentMoeCachedArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return latent_moe_cached_run(context, stream, args);
    });
}

}  // namespace kestrel_nvidia