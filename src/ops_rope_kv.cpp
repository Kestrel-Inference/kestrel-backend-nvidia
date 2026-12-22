#include "api_functions.h"

#include "kernels.h"
#include "kernels_kv_int8.h"
#include "validation.h"

#include <cstdint>
#include <limits>
#include <vector>

namespace kestrel_nvidia {

KestrelStatus api_rope(KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelRopeArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelRopeArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_ROPE_FLAG_SUPPORTED_MASK) != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const bool interleaved =
            (args->flags & KESTREL_ROPE_FLAG_INTERLEAVED) != 0;
        const bool inputs_prevalidated =
            (args->flags & KESTREL_ROPE_FLAG_INPUTS_PREVALIDATED) != 0;
        ViewRef q;
        OptionalView k_view;
        ViewRef positions;
        ViewRef cache;
        status = parse_required_view(context, args->q, &q);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_optional_view(context, args->k, &k_view);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->positions, &positions);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->cos_sin_cache, &cache);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(q);
        if (status != KESTREL_OK) {
            return status;
        }
        if (q.rank != 3) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = q.shape[0];
        const uint64_t q_heads = q.shape[1];
        const uint64_t head_dim = q.shape[2];
        if (positions.dtype != KESTREL_DTYPE_UINT32 || positions.rank != 1 ||
            positions.shape[0] != tokens) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (cache.dtype != KESTREL_DTYPE_F32 || cache.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t rotary_dim = args->rotary_dim;
        if (rotary_dim == 0 || (rotary_dim % 2) != 0 ||
            rotary_dim > head_dim) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (cache.shape[1] != rotary_dim) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t max_position = cache.shape[0];
        if (k_view.has_value) {
            if (k_view.view.dtype != q.dtype) {
                return KESTREL_ERR_INVALID_ARG;
            }
            if (k_view.view.rank != 3 || k_view.view.shape[0] != tokens ||
                k_view.view.shape[2] != head_dim) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        if (tokens > static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                           sizeof(uint32_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        if (!is_stream_capturing(stream) && tokens > 1 &&
            !inputs_prevalidated) {
            std::vector<uint32_t> position_values(static_cast<size_t>(tokens));
            status =
                download_sync(stream, position_values.data(), positions.data,
                              static_cast<size_t>(tokens) * sizeof(uint32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            for (uint32_t position : position_values) {
                if (static_cast<uint64_t>(position) >= max_position) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        return launch_rope(
            q.data, q_heads, k_view.has_value ? k_view.view.data : nullptr,
            k_view.has_value ? k_view.view.shape[1] : 0,
            k_view.has_value ? 1 : 0,
            reinterpret_cast<const uint32_t*>(positions.data),
            reinterpret_cast<const float*>(cache.data), q.dtype, tokens,
            head_dim, rotary_dim, interleaved ? 1 : 0, stream->cuda_stream);
    });
}

KestrelStatus api_kv_cache_write(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelKvWriteArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelKvWriteArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_KV_WRITE_FLAG_SUPPORTED_MASK) != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const bool inputs_prevalidated =
            (args->flags & KESTREL_KV_WRITE_FLAG_INPUTS_PREVALIDATED) != 0;
        ViewRef k_cache;
        ViewRef v_cache;
        ViewRef k;
        ViewRef v;
        ViewRef slot_mapping;
        status = parse_required_view(context, args->k_cache, &k_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->v_cache, &v_cache);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->k, &k);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->v, &v);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->slot_mapping, &slot_mapping);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(k);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(v);
        if (status != KESTREL_OK) {
            return status;
        }
        const bool quantized_cache =
            k_cache.dtype == KESTREL_DTYPE_UINT8 ||
            v_cache.dtype == KESTREL_DTYPE_UINT8;
        if (quantized_cache) {
            if (k_cache.dtype != KESTREL_DTYPE_UINT8 ||
                v_cache.dtype != KESTREL_DTYPE_UINT8) {
                return KESTREL_ERR_INVALID_ARG;
            }
        } else {
            status = require_float_dtype(k_cache);
            if (status != KESTREL_OK) {
                return status;
            }
            status = require_float_dtype(v_cache);
            if (status != KESTREL_OK) {
                return status;
            }
            if (k_cache.dtype != k.dtype || v_cache.dtype != k.dtype) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (v.dtype != k.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (k_cache.rank != 4 || v_cache.rank != 4 || k.rank != 3 ||
            v.rank != 3 || slot_mapping.rank != 1) {
            return KESTREL_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < 4; ++i) {
            if (k_cache.shape[i] != v_cache.shape[i]) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        for (size_t i = 0; i < 3; ++i) {
            if (k.shape[i] != v.shape[i]) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        status = require_dtype(slot_mapping, KESTREL_DTYPE_INT32);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t num_blocks = k_cache.shape[0];
        const uint64_t block_size = k_cache.shape[1];
        const uint64_t num_kv_heads = k_cache.shape[2];
        const uint64_t head_dim = k_cache.shape[3];
        if (num_blocks == 0 || block_size == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t num_tokens = slot_mapping.shape[0];
        if (k.shape[0] != num_tokens || k.shape[1] != num_kv_heads ||
            k.shape[2] != head_dim) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KvInt8LayoutInfo int8_layout{};
        if (quantized_cache) {
            if (!kv_int8_layout(num_kv_heads, head_dim, &int8_layout)) {
                return KESTREL_ERR_INVALID_ARG;
            }
            uint64_t total_rows = 0;
            status = checked_mul_u64(num_blocks, block_size, &total_rows);
            if (status != KESTREL_OK) {
                return status;
            }
            uint64_t cache_bytes = 0;
            status = checked_mul_u64(total_rows, int8_layout.token_bytes,
                                     &cache_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
            if (args->k_cache.buffer == nullptr ||
                args->v_cache.buffer == nullptr ||
                args->k_cache.byte_offset >
                    args->k_cache.buffer->bytes ||
                cache_bytes >
                    args->k_cache.buffer->bytes - args->k_cache.byte_offset ||
                args->v_cache.byte_offset >
                    args->v_cache.buffer->bytes ||
                cache_bytes >
                    args->v_cache.buffer->bytes - args->v_cache.byte_offset) {
                return KESTREL_ERR_INVALID_ARG;
            }
        }
        if (num_tokens == 0) {
            return KESTREL_OK;
        }
        uint64_t total_slots = 0;
        status = checked_mul_u64(num_blocks, block_size, &total_slots);
        if (status != KESTREL_OK) {
            return status;
        }
        if (num_tokens > static_cast<uint64_t>(std::numeric_limits<size_t>::max() /
                                               sizeof(int32_t))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        if (!is_stream_capturing(stream) && !inputs_prevalidated) {
            std::vector<int32_t> slots(static_cast<size_t>(num_tokens));
            status =
                download_sync(stream, slots.data(), slot_mapping.data,
                              static_cast<size_t>(num_tokens) * sizeof(int32_t));
            if (status != KESTREL_OK) {
                return status;
            }
            for (int32_t slot : slots) {
                if (slot < 0) {
                    continue;
                }
                if (static_cast<uint64_t>(slot) >= total_slots) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        if (quantized_cache) {
            return launch_kv_cache_write_int8(
                k.dtype, k.data, v.data, k_cache.data, v_cache.data,
                reinterpret_cast<const int32_t*>(slot_mapping.data),
                num_tokens, num_blocks, block_size, num_kv_heads, head_dim,
                stream->cuda_stream);
        }
        return launch_kv_cache_write(
            k.data, v.data, k_cache.data, v_cache.data,
            reinterpret_cast<const int32_t*>(slot_mapping.data), k.dtype,
            num_tokens, num_blocks, block_size, num_kv_heads, head_dim,
            stream->cuda_stream);
    });
}

}  // namespace kestrel_nvidia
