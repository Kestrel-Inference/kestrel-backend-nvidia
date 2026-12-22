#include "api_functions.h"

#include "kernels.h"
#include "kestrel_dflash2_ext_v1.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace kestrel_nvidia {

namespace {

constexpr uint32_t kDflash2SupportedFlags =
    KESTREL_DFLASH2_FLAG_SUPPORTED_MASK;
constexpr uint64_t kTopkRegMaxK = 16;
constexpr uint64_t kTopkRegWideMaxK = 32;
constexpr uint64_t kTopkRegThreads = 512;
constexpr uint64_t kTopkRegWideThreads = 256;
constexpr uint64_t kTopkMaxThreads = 512;

uint64_t topk_shared_requirement(uint64_t threads, uint64_t stride) {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    if (stride > max / 8u) return max;
    const uint64_t row_bytes = stride * 8u;
    const uint64_t merge_bytes = (threads / 32u) * 24u;
    if (threads > (max - merge_bytes) / row_bytes) return max;
    return threads * row_bytes + merge_bytes;
}

bool dflash2_flags_supported(uint32_t flags) {
    return (flags & ~kDflash2SupportedFlags) == 0u;
}

bool dflash2_inputs_prevalidated(uint32_t flags) {
    return (flags & KESTREL_DFLASH2_FLAG_INPUTS_PREVALIDATED) != 0u;
}

KestrelStatus run_dflash2_conv(const KestrelContext* context,
                              KestrelStream* stream,
                              const KestrelDflash2ConvArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelDflash2ConvArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->flags != 0) return KESTREL_ERR_INVALID_ARG;
    ViewRef input, delta, base_kernel, out;
    status = parse_required_view(context, args->input, &input);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->delta, &delta);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->base_kernel, &base_kernel);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view : {&input, &delta, &base_kernel, &out}) {
        status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
        if (view->dtype != input.dtype) return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t hidden = args->hidden_size;
    const uint64_t group_size = args->group_size;
    const uint64_t kernel = args->kernel_size;
    const uint64_t block_size = args->block_size;
    const uint64_t side = args->side;
    if (hidden == 0 || group_size == 0 || (hidden % group_size) != 0 ||
        block_size == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (kernel != 2) return KESTREL_ERR_UNSUPPORTED;
    if (side >= 2) return KESTREL_ERR_INVALID_ARG;
    if (input.rank != 2 || delta.rank != 2 || out.rank != 2 ||
        (base_kernel.rank != 3 && base_kernel.rank != 1)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t num_groups = hidden / group_size;
    const uint64_t delta_width = 2u * kernel * num_groups;
    const uint64_t base_len = 2u * kernel * hidden;
    const uint64_t tokens = input.shape[0];
    const bool base_shape_ok =
        (base_kernel.rank == 3 && base_kernel.shape[0] == 2 &&
         base_kernel.shape[1] == kernel && base_kernel.shape[2] == hidden) ||
        (base_kernel.rank == 1 && base_kernel.shape[0] == base_len);
    if (input.shape[1] != hidden || out.shape[0] != tokens ||
        out.shape[1] != hidden || delta.shape[0] != tokens ||
        delta.shape[1] != delta_width || !base_shape_ok) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if ((tokens % block_size) != 0) return KESTREL_ERR_INVALID_ARG;
    if (overlaps(out, input) || overlaps(out, delta) ||
        overlaps(out, base_kernel)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (tokens == 0) return KESTREL_OK;
    return launch_dflash2_conv(
        input.data, delta.data, base_kernel.data, out.data, input.dtype, tokens,
        hidden, group_size, kernel, block_size, side, num_groups, delta_width,
        stream->cuda_stream);
}

KestrelStatus run_dflash2_attention(const KestrelContext* context,
                                   KestrelStream* stream,
                                   const KestrelDflash2AttentionArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelDflash2AttentionArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!dflash2_flags_supported(args->flags)) return KESTREL_ERR_INVALID_ARG;
    const bool inputs_prevalidated = dflash2_inputs_prevalidated(args->flags);
    ViewRef q, k_cache, v_cache, out, positions;
    status = parse_required_view(context, args->q, &q);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->k_cache, &k_cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->v_cache, &v_cache);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out, &out);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->positions, &positions);
    if (status != KESTREL_OK) return status;
    for (const ViewRef* view : {&q, &k_cache, &v_cache, &out}) {
        status = require_float_dtype(*view);
        if (status != KESTREL_OK) return status;
        if (view->dtype != q.dtype) return KESTREL_ERR_INVALID_ARG;
    }
    status = require_dtype(positions, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    if (q.rank != 3 || out.rank != 3 || k_cache.rank != 3 ||
        v_cache.rank != 3 || positions.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t nq = args->num_q_heads;
    const uint64_t nkv = args->num_kv_heads;
    const uint64_t d = args->head_dim;
    const uint64_t ring = args->ring_size;
    const uint64_t block_size = args->block_size;
    if (nq == 0 || nkv == 0 || (nq % nkv) != 0 || d == 0 || ring == 0 ||
        block_size == 0 || !std::isfinite(args->softmax_scale)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (d > 1024) return KESTREL_ERR_UNSUPPORTED;
    const uint64_t tokens = q.shape[0];
    if (tokens != block_size || q.shape[1] != nq || q.shape[2] != d ||
        out.shape[0] != tokens || out.shape[1] != nq || out.shape[2] != d ||
        k_cache.shape[0] != ring || k_cache.shape[1] != nkv ||
        k_cache.shape[2] != d || v_cache.shape[0] != ring ||
        v_cache.shape[1] != nkv || v_cache.shape[2] != d ||
        positions.shape[0] != tokens) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(out, q) || overlaps(out, k_cache) || overlaps(out, v_cache)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (tokens > 1 && !inputs_prevalidated) {
        if (tokens > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        std::vector<uint32_t> positions_host(static_cast<size_t>(tokens));
        status = download_sync(stream, positions_host.data(), positions.data,
                               static_cast<size_t>(tokens) * sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        const uint64_t first = positions_host[0];
        for (uint64_t index = 0; index < tokens; ++index) {
            if (static_cast<uint64_t>(positions_host[index]) !=
                first + index) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
    }
    if (tokens == 0) return KESTREL_OK;
    return launch_dflash2_attention(
        q.data, k_cache.data, v_cache.data, out.data,
        reinterpret_cast<const uint32_t*>(positions.data), q.dtype, tokens,
        ring, nq, nkv, d, args->window_left, args->softmax_scale,
        stream->cuda_stream);
}

KestrelStatus run_topk(const KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelTopkArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelTopkArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->flags != 0) return KESTREL_ERR_INVALID_ARG;
    ViewRef logits, out_indices;
    OptionalView out_values_opt;
    status = parse_required_view(context, args->logits, &logits);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out_indices, &out_indices);
    if (status != KESTREL_OK) return status;
    status = parse_optional_view(context, args->out_values, &out_values_opt);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(logits);
    if (status != KESTREL_OK) return status;
    status = require_dtype(out_indices, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    if (logits.rank != 2 || out_indices.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t rows = args->rows;
    const uint64_t vocab = args->vocab;
    const uint64_t k = args->k;
    if (vocab == 0 || k == 0 || k > vocab) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (logits.shape[0] != rows || logits.shape[1] != vocab ||
        out_indices.shape[0] != rows || out_indices.shape[1] != k) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(logits, out_indices)) return KESTREL_ERR_INVALID_ARG;
    if (out_values_opt.has_value) {
        const ViewRef& values = out_values_opt.view;
        status = require_dtype(values, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) return status;
        if (values.rank != 2 || values.shape[0] != rows ||
            values.shape[1] != k) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (overlaps(values, logits) || overlaps(values, out_indices)) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (k <= kTopkRegWideMaxK) {
        const uint64_t max_shared =
            device_max_dynamic_shared_bytes(context->device_index);
        const uint64_t slots =
            (k == 1u) ? 1u : ((k <= kTopkRegMaxK) ? 16u : 32u);
        const uint64_t threads =
            (k <= kTopkRegMaxK) ? kTopkRegThreads : kTopkRegWideThreads;
        const uint64_t shared_bytes =
            (threads / 32u) * slots * sizeof(uint64_t);
        if (shared_bytes > max_shared) return KESTREL_ERR_UNSUPPORTED;
    } else {
        const uint64_t max_shared =
            device_max_dynamic_shared_bytes(context->device_index);
        const uint64_t stride = k + (((k & 1u) == 0u) ? 1u : 0u);
        uint64_t threads = kTopkMaxThreads;
        uint64_t shared_bytes = topk_shared_requirement(threads, stride);
        while (shared_bytes > max_shared && threads > 32u) {
            threads >>= 1;
            shared_bytes = topk_shared_requirement(threads, stride);
        }
        if (shared_bytes > max_shared) return KESTREL_ERR_UNSUPPORTED;
    }
    if (rows == 0) return KESTREL_OK;
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_topk(
        logits.data, logits.dtype,
        reinterpret_cast<uint32_t*>(out_indices.data),
        out_values_opt.has_value
            ? reinterpret_cast<float*>(out_values_opt.view.data)
            : nullptr,
        out_values_opt.has_value ? 1 : 0, rows, vocab, k,
        stream->cuda_stream);
}

KestrelStatus run_dflash2_selector(const KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelDflash2SelectorArgs* args) {
    KestrelStatus status = validate_context_stream(context, stream);
    if (status != KESTREL_OK) return status;
    if (args == nullptr) return KESTREL_ERR_INVALID_ARG;
    if (args->struct_size < sizeof(KestrelDflash2SelectorArgs)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!dflash2_flags_supported(args->flags)) return KESTREL_ERR_INVALID_ARG;
    const bool inputs_prevalidated = dflash2_inputs_prevalidated(args->flags);
    ViewRef hidden_proj, candidate_ids, unary_logits, out_proposals;
    OptionalView out_q_opt, uniforms_opt;
    status = parse_required_view(context, args->hidden_proj, &hidden_proj);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->candidate_ids, &candidate_ids);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->unary_logits, &unary_logits);
    if (status != KESTREL_OK) return status;
    status = parse_required_view(context, args->out_proposals, &out_proposals);
    if (status != KESTREL_OK) return status;
    status = parse_optional_view(context, args->out_q, &out_q_opt);
    if (status != KESTREL_OK) return status;
    status = parse_optional_view(context, args->uniforms, &uniforms_opt);
    if (status != KESTREL_OK) return status;
    status = require_float_dtype(hidden_proj);
    if (status != KESTREL_OK) return status;
    status = require_dtype(candidate_ids, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(unary_logits, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) return status;
    status = require_dtype(out_proposals, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) return status;
    const uint64_t rows = args->rows;
    const uint64_t topk = args->topk;
    const uint64_t rank = args->rank;
    const uint64_t vocab = args->vocab;
    if (rows == 0 || topk == 0 || rank == 0 || vocab == 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!std::isfinite(args->temperature)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (static_cast<uint64_t>(args->anchor_id) >= vocab) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (args->temperature > 0.0f && !uniforms_opt.has_value) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (hidden_proj.rank != 2 || candidate_ids.rank != 2 ||
        unary_logits.rank != 2 || out_proposals.rank != 1) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (hidden_proj.shape[0] != rows || hidden_proj.shape[1] != rank ||
        candidate_ids.shape[0] != rows || candidate_ids.shape[1] != topk ||
        unary_logits.shape[0] != rows || unary_logits.shape[1] != topk ||
        out_proposals.shape[0] != rows) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out_q_opt.has_value) {
        const ViewRef& out_q = out_q_opt.view;
        status = require_dtype(out_q, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) return status;
        if (out_q.rank != 2 || out_q.shape[0] != rows ||
            out_q.shape[1] != topk) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    if (uniforms_opt.has_value) {
        const ViewRef& uniforms = uniforms_opt.view;
        status = require_dtype(uniforms, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) return status;
        if (uniforms.rank != 1 || uniforms.shape[0] != rows) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    bool outputs_overlap = overlaps(out_proposals, hidden_proj) ||
                           overlaps(out_proposals, candidate_ids) ||
                           overlaps(out_proposals, unary_logits);
    if (uniforms_opt.has_value) {
        outputs_overlap =
            outputs_overlap || overlaps(out_proposals, uniforms_opt.view);
    }
    if (out_q_opt.has_value) {
        const ViewRef& out_q = out_q_opt.view;
        outputs_overlap = outputs_overlap || overlaps(out_q, hidden_proj) ||
                          overlaps(out_q, candidate_ids) ||
                          overlaps(out_q, unary_logits) ||
                          overlaps(out_q, out_proposals);
        if (uniforms_opt.has_value) {
            outputs_overlap =
                outputs_overlap || overlaps(out_q, uniforms_opt.view);
        }
    }
    if (outputs_overlap) return KESTREL_ERR_INVALID_ARG;
    WeightRef predecessor, successor;
    status = parse_weight_ref(context, args->predecessor_codebook,
                              &predecessor);
    if (status != KESTREL_OK) return status;
    status = parse_weight_ref(context, args->successor_codebook, &successor);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape(predecessor, vocab, rank);
    if (status != KESTREL_OK) return status;
    status = expect_weight_shape(successor, vocab, rank);
    if (status != KESTREL_OK) return status;
    uint64_t candidate_count = 0;
    status = checked_mul_u64(rows, topk, &candidate_count);
    if (status != KESTREL_OK) return status;
    if (candidate_count >
        std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    if (rows > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    if (!inputs_prevalidated) {
        std::vector<uint32_t> candidates_host(
            static_cast<size_t>(candidate_count));
        status = download_async(stream, candidates_host.data(),
                                candidate_ids.data,
                                static_cast<size_t>(candidate_count) *
                                    sizeof(uint32_t));
        if (status != KESTREL_OK) return status;
        const bool read_uniforms =
            uniforms_opt.has_value && args->temperature > 0.0f;
        std::vector<float> uniforms_host;
        if (read_uniforms) {
            uniforms_host.resize(static_cast<size_t>(rows));
            status = download_async(stream, uniforms_host.data(),
                                    uniforms_opt.view.data,
                                    static_cast<size_t>(rows) * sizeof(float));
            if (status != KESTREL_OK) return status;
        }
        status = stream_synchronize(stream);
        if (status != KESTREL_OK) return status;
        for (uint32_t candidate : candidates_host) {
            if (static_cast<uint64_t>(candidate) >= vocab) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (read_uniforms) {
            for (float uniform : uniforms_host) {
                if (!std::isfinite(uniform) || uniform < 0.0f ||
                    uniform >= 1.0f) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
    }
    const size_t shared_bytes =
        static_cast<size_t>((rank + 2u * topk) * sizeof(float)) +
        sizeof(uint32_t);
    if (shared_bytes >
        device_max_dynamic_shared_bytes(context->device_index)) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    status = activate_context(context);
    if (status != KESTREL_OK) return status;
    return launch_dflash2_selector(
        hidden_proj.data, hidden_proj.dtype,
        reinterpret_cast<const uint32_t*>(candidate_ids.data),
        reinterpret_cast<const float*>(unary_logits.data),
        weight_desc_from_ref(predecessor), weight_desc_from_ref(successor),
        reinterpret_cast<uint32_t*>(out_proposals.data),
        out_q_opt.has_value ? reinterpret_cast<float*>(out_q_opt.view.data)
                            : nullptr,
        out_q_opt.has_value ? 1 : 0,
        uniforms_opt.has_value
            ? reinterpret_cast<const float*>(uniforms_opt.view.data)
            : nullptr,
        rows, topk, rank, vocab, args->anchor_id, args->temperature,
        stream->cuda_stream);
}

}  // namespace

KestrelStatus api_dflash2_conv(KestrelContext* context,
                              KestrelStream* stream,
                              const KestrelDflash2ConvArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_dflash2_conv(context, stream, args);
    });
}

KestrelStatus api_dflash2_attention(KestrelContext* context,
                                   KestrelStream* stream,
                                   const KestrelDflash2AttentionArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_dflash2_attention(context, stream, args);
    });
}

KestrelStatus api_topk(KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelTopkArgs* args) {
    return guarded([&]() -> KestrelStatus { return run_topk(context, stream, args); });
}

KestrelStatus api_dflash2_selector(KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelDflash2SelectorArgs* args) {
    return guarded([&]() -> KestrelStatus {
        return run_dflash2_selector(context, stream, args);
    });
}

}  // namespace kestrel_nvidia