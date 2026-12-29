#include "api_functions.h"

#include "kernels.h"
#include "kernels_fp4.h"
#include "native_quant.h"
#include "validation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace kestrel_nvidia {

namespace {

constexpr uint64_t kCachedMoeWorkspaceBudgetBytes = 64ull * 1024 * 1024;

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

KestrelStatus canonical_quant_layout(uint32_t quant_kind,
                                    uint32_t group_size,
                                    uint64_t rows,
                                    uint64_t cols,
                                    uint64_t* out_data_bytes,
                                    uint64_t* out_scale_bytes) {
    if (out_data_bytes == nullptr || out_scale_bytes == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (is_native_quant_kind(quant_kind)) {
        uint32_t block_elements = 0;
        native_quant_block_info(quant_kind, &block_elements, nullptr);
        if (group_size != block_elements) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (rows == 0 || cols == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelStatus status =
            native_quant_matrix_bytes(quant_kind, rows, cols, out_data_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        *out_scale_bytes = 0;
        return KESTREL_OK;
    }
    if (quant_kind == KESTREL_QUANT_BLOCK_SCALED) {
        if (group_size != 32) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (rows == 0 || cols == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((cols % 32) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t numel = 0;
        KestrelStatus status = checked_mul_u64(rows, cols, &numel);
        if (status != KESTREL_OK) {
            return status;
        }
        if ((numel % 2) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t scale_count = 0;
        status = checked_mul_u64(rows, cols / 32, &scale_count);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t scale_bytes = 0;
        status = checked_mul_u64(scale_count, 2, &scale_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        *out_data_bytes = numel / 2;
        *out_scale_bytes = scale_bytes;
        return KESTREL_OK;
    }
    if (quant_kind == KESTREL_QUANT_PER_CHANNEL) {
        if (group_size != 0) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (rows == 0 || cols == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint64_t data_bytes = 0;
        KestrelStatus status = checked_mul_u64(rows, cols, &data_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t scale_bytes = 0;
        status = checked_mul_u64(rows, 2, &scale_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        *out_data_bytes = data_bytes;
        *out_scale_bytes = scale_bytes;
        return KESTREL_OK;
    }
    if (quant_kind == KESTREL_QUANT_NVFP4) {
        if (group_size != 16) {
            return KESTREL_ERR_INVALID_ARG;
        }
        return nvfp4_quant_matrix_bytes(rows, cols, out_data_bytes,
                                        out_scale_bytes);
    }
    return KESTREL_ERR_UNSUPPORTED;
}

uint64_t host_scale_bytes_for_pool(const KestrelExpertPool* pool,
                                   uint64_t payload_scale_bytes) {
    return pool->quant_kind == KESTREL_QUANT_NVFP4
               ? payload_scale_bytes + 4u
               : payload_scale_bytes;
}

// Pageable NVFP4 sources need a CPU staging copy before PCIe transfer.
// Start DMA on the first chunk while the driver stages subsequent chunks.
// Pinned buffers can go straight to DMA in one submission.
struct ExpertCopies {
    cudaStream_t stream;
    bool nvfp4;
    bool pageable = false;
    cudaError_t error = cudaSuccess;
    /* Caller marks every source buffer as persistent/full-lifetime pinned and
     * opts out of the staging ring and final drain; each segment is a single
     * direct DMA from the caller's pinned pointer. */
    bool direct = false;

    void operator()(void* dst, const void* src, uint64_t bytes) {
        if (error != cudaSuccess || bytes == 0) {
            return;
        }
        constexpr size_t chunk = 128 * 1024;
        size_t remaining = static_cast<size_t>(bytes);
        size_t limit = remaining;
        if (!direct && nvfp4 && remaining > chunk) {
            if (!pageable) {
                cudaPointerAttributes attrs{};
                error = cudaPointerGetAttributes(&attrs, src);
                if (error != cudaSuccess) {
                    return;
                }
                if (attrs.type != cudaMemoryTypeUnregistered) {
                    limit = remaining;
                } else {
                    limit = chunk;
                }
            } else {
                limit = chunk;
            }
        }
        auto* out = static_cast<uint8_t*>(dst);
        const auto* in = static_cast<const uint8_t*>(src);
        while (remaining > 0 && error == cudaSuccess) {
            const size_t count = std::min(remaining, limit);
            error = cudaMemcpyAsync(out, in, count, cudaMemcpyHostToDevice,
                                    stream);
            remaining -= count;
            out += count;
            in += count;
        }
    }

    KestrelStatus finish() const {
        // The caller owns the host buffers only until this ABI call returns.
        // Drain earlier submissions on failure and preserve the first error.
        const cudaError_t sync = cudaStreamSynchronize(stream);
        return cuda_to_status(error == cudaSuccess ? sync : error);
    }
};

bool host_pointer_pageable(const void* ptr) {
    if (ptr == nullptr) {
        return true;
    }
    cudaPointerAttributes attrs{};
    cudaError_t error = cudaPointerGetAttributes(&attrs, ptr);
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attrs.type == cudaMemoryTypeUnregistered;
}

size_t align_stage_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

KestrelStatus validate_host_quant_matrix(
    const KestrelHostQuantMatrix* matrix,
    const KestrelExpertPool* pool,
    uint64_t expected_rows,
    uint64_t expected_cols,
    uint64_t expected_data_bytes,
    uint64_t expected_scale_bytes) {
    if (matrix == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (matrix->struct_size < sizeof(KestrelHostQuantMatrix)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (matrix->reserved0 != 0) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (matrix->quant_kind != pool->quant_kind ||
        matrix->group_size != pool->group_size ||
        static_cast<uint64_t>(matrix->rows) != expected_rows ||
        static_cast<uint64_t>(matrix->cols) != expected_cols) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (matrix->data_bytes != expected_data_bytes ||
        matrix->scales_bytes != expected_scale_bytes) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (expected_data_bytes > 0 && matrix->data == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (expected_scale_bytes > 0 && matrix->scales == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (pool->quant_kind == KESTREL_QUANT_NVFP4) {
        if (expected_scale_bytes < 4) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const auto* tail = static_cast<const uint8_t*>(matrix->scales) +
                           (expected_scale_bytes - 4u);
        const uint32_t bits =
            static_cast<uint32_t>(tail[0]) |
            (static_cast<uint32_t>(tail[1]) << 8) |
            (static_cast<uint32_t>(tail[2]) << 16) |
            (static_cast<uint32_t>(tail[3]) << 24);
        float global_scale = 0.0f;
        std::memcpy(&global_scale, &bits, sizeof(global_scale));
        if (!std::isfinite(global_scale) || global_scale <= 0.0f) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    return KESTREL_OK;
}

cudaError_t release_pool_buffers(KestrelExpertPool* pool) {
    cudaError_t first_error = cudaSuccess;
    auto free_one = [&](auto& pointer) {
        if (pointer == nullptr) {
            return;
        }
        cudaError_t error = cudaFree(static_cast<void*>(pointer));
        if (first_error == cudaSuccess && error != cudaSuccess) {
            first_error = error;
        }
        pointer = nullptr;
    };
    free_one(pool->gate_up_data);
    free_one(pool->gate_up_scales);
    free_one(pool->down_data);
    free_one(pool->down_scales);
    free_one(pool->gate_up_global_scales);
    free_one(pool->down_global_scales);
    return first_error;
}

KestrelStatus allocate_pool_buffer(uint64_t bytes, void** out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (bytes == 0) {
        return KESTREL_OK;
    }
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    void* pointer = nullptr;
    cudaError_t error = cudaMalloc(&pointer, static_cast<size_t>(bytes));
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    *out = pointer;
    return KESTREL_OK;
}

KestrelStatus pool_region_bytes(uint32_t max_slots,
                               uint64_t per_slot_bytes,
                               uint64_t* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (max_slots == 0) {
        *out = 0;
        return KESTREL_OK;
    }
    KestrelStatus status =
        checked_mul_u64(static_cast<uint64_t>(max_slots), per_slot_bytes, out);
    if (status != KESTREL_OK) {
        return status;
    }
    if (*out > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    return KESTREL_OK;
}

uint64_t hash_table_bytes(uint32_t mode,
                          const void* gate_src,
                          size_t gate_bytes,
                          const void* down_src,
                          size_t down_bytes) {
    uint64_t hash = 1469598103934665603ull;
    auto mix_bytes = [&hash](const void* data, size_t bytes) {
        const auto* cursor = static_cast<const uint8_t*>(data);
        for (size_t index = 0; index < bytes; ++index) {
            hash ^= cursor[index];
            hash *= 1099511628211ull;
        }
    };
    mix_bytes(&mode, sizeof(mode));
    mix_bytes(&gate_bytes, sizeof(gate_bytes));
    mix_bytes(gate_src, gate_bytes);
    mix_bytes(&down_bytes, sizeof(down_bytes));
    mix_bytes(down_src, down_bytes);
    return hash;
}

/* Caches uploaded MoE guest weight pointer/descriptor tables per stream so
 * warm-up uploads happen once and graph capture replays with zero host syncs.
 * Buffers live until stream destruction; graphs must not outlive the stream. */
KestrelStatus ensure_moe_table_pair_locked(
    KestrelStream* stream,
    uint32_t mode,
    const void* gate_src,
    size_t gate_bytes,
    const void* down_src,
    size_t down_bytes,
    const void** out_gate,
    const void** out_down) {
    if (stream == nullptr || gate_src == nullptr || down_src == nullptr ||
        gate_bytes == 0 || down_bytes == 0 || out_gate == nullptr ||
        out_down == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    const uint64_t hash =
        hash_table_bytes(mode, gate_src, gate_bytes, down_src, down_bytes);
    for (const KestrelMoeTableCacheEntry& entry : stream->moe_tables) {
        if (entry.mode == mode && entry.gate_bytes == gate_bytes &&
            entry.down_bytes == down_bytes && entry.key_hash == hash &&
            entry.gate_key.size() == gate_bytes &&
            entry.down_key.size() == down_bytes &&
            std::memcmp(entry.gate_key.data(), gate_src, gate_bytes) == 0 &&
            std::memcmp(entry.down_key.data(), down_src, down_bytes) == 0) {
            *out_gate = entry.gate_device;
            *out_down = entry.down_device;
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
    void* gate_device = nullptr;
    void* down_device = nullptr;
    cudaError_t error = cudaMalloc(&gate_device, gate_bytes);
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    error = cudaMalloc(&down_device, down_bytes);
    if (error != cudaSuccess) {
        (void)cudaFree(gate_device);
        return cuda_to_status(error);
    }
    error = cudaMemcpyAsync(gate_device, gate_src, gate_bytes,
                            cudaMemcpyHostToDevice, stream->cuda_stream);
    if (error == cudaSuccess) {
        error = cudaMemcpyAsync(down_device, down_src, down_bytes,
                                cudaMemcpyHostToDevice, stream->cuda_stream);
    }
    if (error == cudaSuccess) {
        error = cudaStreamSynchronize(stream->cuda_stream);
    }
    if (error != cudaSuccess) {
        (void)cudaFree(gate_device);
        (void)cudaFree(down_device);
        return cuda_to_status(error);
    }
    KestrelMoeTableCacheEntry entry;
    entry.gate_device = gate_device;
    entry.down_device = down_device;
    entry.gate_bytes = gate_bytes;
    entry.down_bytes = down_bytes;
    entry.mode = mode;
    entry.key_hash = hash;
    try {
        const auto* gate_bytes_ptr = static_cast<const uint8_t*>(gate_src);
        const auto* down_bytes_ptr = static_cast<const uint8_t*>(down_src);
        entry.gate_key.assign(gate_bytes_ptr, gate_bytes_ptr + gate_bytes);
        entry.down_key.assign(down_bytes_ptr, down_bytes_ptr + down_bytes);
        stream->moe_tables.push_back(std::move(entry));
    } catch (...) {
        (void)cudaFree(gate_device);
        (void)cudaFree(down_device);
        throw;
    }
    *out_gate = gate_device;
    *out_down = down_device;
    return KESTREL_OK;
}

}  // namespace

KestrelStatus api_moe_forward(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelMoeForwardArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelMoeForwardArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_MOE_FLAG_NORM_TOPK_PROB) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool norm_topk =
            (args->flags & KESTREL_MOE_FLAG_NORM_TOPK_PROB) != 0;
        ViewRef hidden;
        ViewRef out;
        status = parse_required_view(context, args->hidden, &hidden);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out, &out);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(hidden);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out.dtype != hidden.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->num_experts == 0 || args->top_k == 0 ||
            args->top_k > args->num_experts ||
            args->moe_intermediate_size == 0 || args->hidden_size == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (hidden.rank != 2 || out.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = hidden.shape[0];
        const uint64_t hidden_size = args->hidden_size;
        if (expect_shape(hidden, {tokens, hidden_size}) != KESTREL_OK ||
            expect_shape(out, {tokens, hidden_size}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (overlaps(out, hidden)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightRef router;
        status = parse_weight_ref(context, args->router_weight, &router);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t num_experts = args->num_experts;
        if (expect_weight_shape(router, num_experts, hidden_size) !=
            KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const WeightDesc router_desc = weight_desc_from_ref(router);
        bool any_quant = router_desc.kind != KESTREL_QUANT_NONE;
        if (args->expert_gate_up == nullptr || args->expert_down == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t intermediate = args->moe_intermediate_size;
        uint64_t two_intermediate = 0;
        status = checked_mul_u64(intermediate, 2, &two_intermediate);
        if (status != KESTREL_OK) {
            return status;
        }
        if (num_experts >
            std::numeric_limits<size_t>::max() / sizeof(KestrelPreparedWeight*)) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        std::vector<uint64_t> gate_up_ptrs(static_cast<size_t>(num_experts));
        std::vector<uint64_t> down_ptrs(static_cast<size_t>(num_experts));
        std::vector<WeightDesc> gate_up_descs(static_cast<size_t>(num_experts));
        std::vector<WeightDesc> down_descs(static_cast<size_t>(num_experts));
        for (uint64_t expert = 0; expert < num_experts; ++expert) {
            KestrelPreparedWeight* gate_weight =
                args->expert_gate_up[expert];
            KestrelPreparedWeight* down_weight = args->expert_down[expert];
            WeightRef gate_ref;
            status = parse_weight_ref(context, gate_weight, &gate_ref);
            if (status != KESTREL_OK) {
                return status;
            }
            if (expect_weight_shape(gate_ref, two_intermediate,
                                    hidden_size) != KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            WeightRef down_ref;
            status = parse_weight_ref(context, down_weight, &down_ref);
            if (status != KESTREL_OK) {
                return status;
            }
            if (expect_weight_shape(down_ref, hidden_size, intermediate) !=
                KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            gate_up_ptrs[expert] =
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
                    gate_ref.values));
            down_ptrs[expert] =
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
                    down_ref.values));
            gate_up_descs[expert] = weight_desc_from_ref(gate_ref);
            down_descs[expert] = weight_desc_from_ref(down_ref);
            any_quant = any_quant ||
                        gate_up_descs[expert].kind != KESTREL_QUANT_NONE ||
                        down_descs[expert].kind != KESTREL_QUANT_NONE;
        }
        const bool shared_present =
            args->shared_gate_up != nullptr || args->shared_down != nullptr;
        if ((args->shared_gate_up != nullptr) !=
            (args->shared_down != nullptr)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->shared_gate_weight != nullptr && !shared_present) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightRef shared_gate_up;
        WeightRef shared_down;
        WeightRef shared_gate_weight;
        WeightDesc shared_gate_up_desc{};
        WeightDesc shared_down_desc{};
        WeightDesc shared_gate_weight_desc{};
        const bool has_shared_gate_weight =
            args->shared_gate_weight != nullptr;
        uint64_t shared_intermediate = 0;
        if (shared_present) {
            if (args->shared_intermediate_size == 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
            shared_intermediate = args->shared_intermediate_size;
            uint64_t two_shared = 0;
            status = checked_mul_u64(shared_intermediate, 2, &two_shared);
            if (status != KESTREL_OK) {
                return status;
            }
            status = parse_weight_ref(context, args->shared_gate_up,
                                      &shared_gate_up);
            if (status != KESTREL_OK) {
                return status;
            }
            if (expect_weight_shape(shared_gate_up, two_shared, hidden_size) !=
                KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            status = parse_weight_ref(context, args->shared_down,
                                      &shared_down);
            if (status != KESTREL_OK) {
                return status;
            }
            if (expect_weight_shape(shared_down, hidden_size,
                                    shared_intermediate) != KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            shared_gate_up_desc = weight_desc_from_ref(shared_gate_up);
            shared_down_desc = weight_desc_from_ref(shared_down);
            any_quant = any_quant ||
                        shared_gate_up_desc.kind != KESTREL_QUANT_NONE ||
                        shared_down_desc.kind != KESTREL_QUANT_NONE;
            if (has_shared_gate_weight) {
                status = parse_weight_ref(context, args->shared_gate_weight,
                                          &shared_gate_weight);
                if (status != KESTREL_OK) {
                    return status;
                }
                if (expect_weight_shape(shared_gate_weight, 1, hidden_size) !=
                    KESTREL_OK) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                shared_gate_weight_desc =
                    weight_desc_from_ref(shared_gate_weight);
                any_quant = any_quant ||
                            shared_gate_weight_desc.kind !=
                                KESTREL_QUANT_NONE;
            }
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        const uint64_t max_intermediate =
            shared_present && shared_intermediate > intermediate
                ? shared_intermediate
                : intermediate;
        const uint64_t slots = args->top_k + (shared_present ? 1 : 0);
        uint64_t probs_cells = 0;
        uint64_t sel_cells = 0;
        uint64_t mid_cells = 0;
        uint64_t acc_cells = 0;
        uint64_t partial_cells = 0;
        uint64_t shared_scale_cells = 0;
        status = checked_mul_u64(tokens, num_experts, &probs_cells);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, args->top_k, &sel_cells);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, max_intermediate, &mid_cells);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(tokens, hidden_size, &acc_cells);
        if (status != KESTREL_OK) {
            return status;
        }
        if (tokens <= kMoeQuantParallelMaxTokens) {
            uint64_t slot_mid_cells = 0;
            uint64_t token_slots = 0;
            status = checked_mul_u64(slots, max_intermediate,
                                     &slot_mid_cells);
            if (status != KESTREL_OK) {
                return status;
            }
            uint64_t parallel_mid_cells = 0;
            status = checked_mul_u64(tokens, slot_mid_cells,
                                     &parallel_mid_cells);
            if (status != KESTREL_OK) {
                return status;
            }
            if (parallel_mid_cells > mid_cells) {
                mid_cells = parallel_mid_cells;
            }
            status = checked_mul_u64(tokens, slots, &token_slots);
            if (status != KESTREL_OK) {
                return status;
            }
            status = checked_mul_u64(token_slots, hidden_size,
                                     &partial_cells);
            if (status != KESTREL_OK) {
                return status;
            }
            shared_scale_cells = tokens;
        }
        MoeQuantGroupPlan group_plan{};
        const bool use_grouped =
            tokens > kMoeQuantParallelMaxTokens &&
            plan_moe_quant_group(
                tokens, num_experts, args->top_k, intermediate,
                shared_present ? shared_intermediate : 0, hidden_size,
                shared_present, has_shared_gate_weight, &group_plan);
        if (use_grouped) {
            mid_cells = group_plan.mid_cells;
            partial_cells = group_plan.partial_cells;
            shared_scale_cells = group_plan.shared_scale_cells;
            acc_cells = 0;
        }
        auto add_region = [](size_t& offset,
                             uint64_t count,
                             size_t element_size,
                             size_t alignment,
                             size_t* out_offset) -> bool {
            if (count >
                std::numeric_limits<size_t>::max() / element_size) {
                return false;
            }
            offset = align_up(offset, alignment);
            *out_offset = offset;
            const size_t bytes =
                static_cast<size_t>(count) * element_size;
            if (bytes > std::numeric_limits<size_t>::max() - offset) {
                return false;
            }
            offset += bytes;
            return true;
        };
        size_t offset = 0;
        size_t probs_off = 0;
        size_t sel_prob_off = 0;
        size_t mid_off = 0;
        size_t acc_off = 0;
        size_t partial_off = 0;
        size_t shared_scale_off = 0;
        size_t sel_idx_off = 0;
        size_t group_meta_off = 0;
        if (!add_region(offset, probs_cells, sizeof(float), alignof(float),
                        &probs_off) ||
            !add_region(offset, sel_cells, sizeof(float), alignof(float),
                        &sel_prob_off) ||
            !add_region(offset, mid_cells, sizeof(float), alignof(float),
                        &mid_off) ||
            !add_region(offset, acc_cells, sizeof(float), alignof(float),
                        &acc_off) ||
            !add_region(offset, partial_cells, sizeof(float),
                        alignof(float), &partial_off) ||
            !add_region(offset, shared_scale_cells, sizeof(float),
                        alignof(float), &shared_scale_off) ||
            !add_region(offset, sel_cells, sizeof(uint32_t),
                        alignof(uint32_t), &sel_idx_off) ||
            (use_grouped &&
             !add_region(offset, group_plan.meta_cells, sizeof(uint32_t),
                         alignof(uint32_t), &group_meta_off))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        std::unique_lock<std::mutex> lock(stream->mutex);
        void* workspace = nullptr;
        status = ensure_workspace_locked(stream, offset, &workspace);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* base = static_cast<uint8_t*>(workspace);
        if (!any_quant) {
            const size_t ptr_bytes =
                static_cast<size_t>(num_experts) * sizeof(uint64_t);
            const void* gate_ptr_device = nullptr;
            const void* down_ptr_device = nullptr;
            status = ensure_moe_table_pair_locked(
                stream, 0, gate_up_ptrs.data(), ptr_bytes, down_ptrs.data(),
                ptr_bytes, &gate_ptr_device, &down_ptr_device);
            if (status != KESTREL_OK) {
                return status;
            }
            return launch_moe_forward(
                hidden.data, out.data, router.values,
                reinterpret_cast<const uint64_t*>(gate_ptr_device),
                reinterpret_cast<const uint64_t*>(down_ptr_device),
                shared_present ? shared_gate_up.values : nullptr,
                shared_present ? shared_down.values : nullptr,
                has_shared_gate_weight ? shared_gate_weight.values : nullptr,
                hidden.dtype, tokens, num_experts, args->top_k, intermediate,
                shared_present ? shared_intermediate : 0, hidden_size,
                norm_topk ? 1 : 0,
                reinterpret_cast<float*>(base + probs_off),
                reinterpret_cast<uint32_t*>(base + sel_idx_off),
                reinterpret_cast<float*>(base + sel_prob_off),
                reinterpret_cast<float*>(base + mid_off),
                reinterpret_cast<float*>(base + acc_off),
                reinterpret_cast<float*>(base + partial_off),
                reinterpret_cast<float*>(base + shared_scale_off),
                stream->cuda_stream);
        }
        const size_t desc_bytes =
            static_cast<size_t>(num_experts) * sizeof(WeightDesc);
        const void* gate_desc_device = nullptr;
        const void* down_desc_device = nullptr;
        status = ensure_moe_table_pair_locked(
            stream, 1, gate_up_descs.data(), desc_bytes, down_descs.data(),
            desc_bytes, &gate_desc_device, &down_desc_device);
        if (status != KESTREL_OK) {
            return status;
        }
        return launch_moe_forward_quant(
            hidden.data, out.data, router_desc,
            reinterpret_cast<const WeightDesc*>(gate_desc_device),
            reinterpret_cast<const WeightDesc*>(down_desc_device),
            shared_gate_up_desc, shared_down_desc,
            shared_gate_weight_desc, shared_present ? 1 : 0,
            has_shared_gate_weight ? 1 : 0, hidden.dtype, tokens,
            num_experts, args->top_k, intermediate,
            shared_present ? shared_intermediate : 0, hidden_size,
            norm_topk ? 1 : 0,
            reinterpret_cast<float*>(base + probs_off),
            reinterpret_cast<uint32_t*>(base + sel_idx_off),
            reinterpret_cast<float*>(base + sel_prob_off),
            reinterpret_cast<float*>(base + mid_off),
            use_grouped ? nullptr : reinterpret_cast<float*>(base + acc_off),
            reinterpret_cast<float*>(base + partial_off),
            (use_grouped && !has_shared_gate_weight)
                ? nullptr
                : reinterpret_cast<float*>(base + shared_scale_off),
            use_grouped ? group_plan.chunk_tokens : 0,
            use_grouped ? reinterpret_cast<uint32_t*>(base + group_meta_off)
                        : nullptr,
            stream->cuda_stream);
    });
}

KestrelStatus api_expert_pool_create(KestrelContext* context,
                                    uint32_t max_slots,
                                    uint32_t gate_up_rows,
                                    uint32_t gate_up_cols,
                                    uint32_t down_rows,
                                    uint32_t down_cols,
                                    uint32_t quant_kind,
                                    uint32_t group_size,
                                    KestrelExpertPool** out) {
    return guarded([&]() -> KestrelStatus {
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        *out = nullptr;
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t gate_up_data_bytes = 0;
        uint64_t gate_up_scale_bytes = 0;
        status = canonical_quant_layout(quant_kind, group_size, gate_up_rows,
                                        gate_up_cols, &gate_up_data_bytes,
                                        &gate_up_scale_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t down_data_bytes = 0;
        uint64_t down_scale_bytes = 0;
        status = canonical_quant_layout(quant_kind, group_size, down_rows,
                                        down_cols, &down_data_bytes,
                                        &down_scale_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        uint64_t gate_up_data_total = 0;
        uint64_t gate_up_scale_total = 0;
        uint64_t down_data_total = 0;
        uint64_t down_scale_total = 0;
        status = pool_region_bytes(max_slots, gate_up_data_bytes,
                                   &gate_up_data_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = pool_region_bytes(max_slots, gate_up_scale_bytes,
                                   &gate_up_scale_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = pool_region_bytes(max_slots, down_data_bytes,
                                   &down_data_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = pool_region_bytes(max_slots, down_scale_bytes,
                                   &down_scale_total);
        if (status != KESTREL_OK) {
            return status;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        KestrelExpertPool* pool = new KestrelExpertPool();
        pool->magic = kMagicExpertPool;
        pool->context = context;
        pool->max_slots = max_slots;
        pool->quant_kind = quant_kind;
        pool->group_size = group_size;
        pool->reserved0 = 0;
        pool->gate_up_rows = gate_up_rows;
        pool->gate_up_cols = gate_up_cols;
        pool->down_rows = down_rows;
        pool->down_cols = down_cols;
        pool->gate_up_data_bytes = gate_up_data_bytes;
        pool->gate_up_scale_bytes = gate_up_scale_bytes;
        pool->down_data_bytes = down_data_bytes;
        pool->down_scale_bytes = down_scale_bytes;
        auto fail = [&](KestrelStatus failure) -> KestrelStatus {
            (void)release_pool_buffers(pool);
            delete pool;
            return failure;
        };
        status = allocate_pool_buffer(gate_up_data_total, &pool->gate_up_data);
        if (status != KESTREL_OK) {
            return fail(status);
        }
        status = allocate_pool_buffer(gate_up_scale_total,
                                      &pool->gate_up_scales);
        if (status != KESTREL_OK) {
            return fail(status);
        }
        status = allocate_pool_buffer(down_data_total, &pool->down_data);
        if (status != KESTREL_OK) {
            return fail(status);
        }
        status = allocate_pool_buffer(down_scale_total, &pool->down_scales);
        if (status != KESTREL_OK) {
            return fail(status);
        }
        if (quant_kind == KESTREL_QUANT_NVFP4) {
            uint64_t global_scale_total = 0;
            status = pool_region_bytes(max_slots, sizeof(float),
                                       &global_scale_total);
            if (status != KESTREL_OK) {
                return fail(status);
            }
            void* gate_global = nullptr;
            status = allocate_pool_buffer(global_scale_total, &gate_global);
            if (status != KESTREL_OK) {
                return fail(status);
            }
            pool->gate_up_global_scales = static_cast<float*>(gate_global);
            void* down_global = nullptr;
            status = allocate_pool_buffer(global_scale_total, &down_global);
            if (status != KESTREL_OK) {
                return fail(status);
            }
            pool->down_global_scales = static_cast<float*>(down_global);
        }
        *out = pool;
        return KESTREL_OK;
    });
}

KestrelStatus api_expert_pool_destroy(KestrelExpertPool* pool) {
    return guarded([&]() -> KestrelStatus {
        if (!validate_magic(pool, kMagicExpertPool)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (pool->context != nullptr) {
            cudaSetDevice(pool->context->device_index);
        }
        cudaError_t error = release_pool_buffers(pool);
        pool->magic = 0;
        pool->context = nullptr;
        delete pool;
        return cuda_to_status(error);
    });
}

KestrelStatus api_expert_pool_upload(KestrelContext* context,
                                    KestrelStream* stream,
                                    KestrelExpertPool* pool,
                                    uint32_t slot,
                                    const KestrelHostQuantMatrix* gate_up,
                                    const KestrelHostQuantMatrix* down) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        status = validate_context_expert_pool(context, pool);
        if (status != KESTREL_OK) {
            return status;
        }
        if (slot >= pool->max_slots) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t host_gate_scale_bytes =
            host_scale_bytes_for_pool(pool, pool->gate_up_scale_bytes);
        const uint64_t host_down_scale_bytes =
            host_scale_bytes_for_pool(pool, pool->down_scale_bytes);
        status = validate_host_quant_matrix(
            gate_up, pool, pool->gate_up_rows, pool->gate_up_cols,
            pool->gate_up_data_bytes, host_gate_scale_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        status = validate_host_quant_matrix(
            down, pool, pool->down_rows, pool->down_cols,
            pool->down_data_bytes, host_down_scale_bytes);
        if (status != KESTREL_OK) {
            return status;
        }
        if (pool->gate_up_data == nullptr || pool->down_data == nullptr ||
            (pool->gate_up_scale_bytes > 0 &&
             pool->gate_up_scales == nullptr) ||
            (pool->down_scale_bytes > 0 &&
             pool->down_scales == nullptr) ||
            (pool->quant_kind == KESTREL_QUANT_NVFP4 &&
             (pool->gate_up_global_scales == nullptr ||
              pool->down_global_scales == nullptr))) {
            return KESTREL_ERR_INTERNAL;
        }
        if (is_stream_capturing(stream)) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        const uint64_t slot_index = static_cast<uint64_t>(slot);
        uint64_t gate_up_data_offset = 0;
        uint64_t gate_up_scale_offset = 0;
        uint64_t down_data_offset = 0;
        uint64_t down_scale_offset = 0;
        status = checked_mul_u64(slot_index, pool->gate_up_data_bytes,
                                 &gate_up_data_offset);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(slot_index, pool->gate_up_scale_bytes,
                                 &gate_up_scale_offset);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(slot_index, pool->down_data_bytes,
                                 &down_data_offset);
        if (status != KESTREL_OK) {
            return status;
        }
        status = checked_mul_u64(slot_index, pool->down_scale_bytes,
                                 &down_scale_offset);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* gate_up_data_dst = static_cast<uint8_t*>(pool->gate_up_data) +
                                 static_cast<size_t>(gate_up_data_offset);
        auto* gate_up_scales_dst =
            pool->gate_up_scale_bytes == 0
                ? nullptr
                : static_cast<uint8_t*>(pool->gate_up_scales) +
                      static_cast<size_t>(gate_up_scale_offset);
        auto* down_data_dst = static_cast<uint8_t*>(pool->down_data) +
                              static_cast<size_t>(down_data_offset);
        auto* down_scales_dst =
            pool->down_scale_bytes == 0
                ? nullptr
                : static_cast<uint8_t*>(pool->down_scales) +
                      static_cast<size_t>(down_scale_offset);
        ExpertCopies issue_copy{stream->cuda_stream, pool->quant_kind == KESTREL_QUANT_NVFP4};
        issue_copy(gate_up_data_dst, gate_up->data,
                   pool->gate_up_data_bytes);
        issue_copy(gate_up_scales_dst, gate_up->scales,
                   pool->gate_up_scale_bytes);
        issue_copy(down_data_dst, down->data, pool->down_data_bytes);
        issue_copy(down_scales_dst, down->scales, pool->down_scale_bytes);
        if (pool->quant_kind == KESTREL_QUANT_NVFP4) {
            issue_copy(pool->gate_up_global_scales + slot_index,
                       static_cast<const uint8_t*>(gate_up->scales) +
                           pool->gate_up_scale_bytes,
                       4u);
            issue_copy(pool->down_global_scales + slot_index,
                       static_cast<const uint8_t*>(down->scales) +
                           pool->down_scale_bytes,
                       4u);
        }
        return issue_copy.finish();
    });
}

KestrelStatus api_expert_pool_upload_batch(
    KestrelContext* context,
    KestrelStream* stream,
    KestrelExpertPool* pool,
    const KestrelExpertUpload* uploads,
    uint64_t count) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        status = validate_context_expert_pool(context, pool);
        if (status != KESTREL_OK) {
            return status;
        }
        if (count == 0) {
            return KESTREL_OK;
        }
        if (uploads == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (count > static_cast<uint64_t>(
                        std::numeric_limits<size_t>::max() /
                        sizeof(KestrelExpertUpload)) ||
            (reinterpret_cast<uintptr_t>(uploads) %
             alignof(KestrelExpertUpload)) != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (pool->gate_up_data == nullptr || pool->down_data == nullptr ||
            (pool->gate_up_scale_bytes > 0 &&
             pool->gate_up_scales == nullptr) ||
            (pool->down_scale_bytes > 0 &&
             pool->down_scales == nullptr) ||
            (pool->quant_kind == KESTREL_QUANT_NVFP4 &&
             (pool->gate_up_global_scales == nullptr ||
              pool->down_global_scales == nullptr))) {
            return KESTREL_ERR_INTERNAL;
        }
        struct UploadPlan {
            uint64_t gate_up_data_offset;
            uint64_t gate_up_scale_offset;
            uint64_t down_data_offset;
            uint64_t down_scale_offset;
        };
        std::vector<uint8_t> seen(static_cast<size_t>(pool->max_slots), 0);
        std::vector<UploadPlan> plans;
        plans.reserve(static_cast<size_t>(count));
        for (uint64_t index = 0; index < count; ++index) {
            const KestrelExpertUpload& entry = uploads[index];
            if (entry.struct_size < sizeof(KestrelExpertUpload) ||
                entry.slot >= pool->max_slots || seen[entry.slot] != 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
            seen[entry.slot] = 1;
            status = validate_host_quant_matrix(
                &entry.gate_up, pool, pool->gate_up_rows,
                pool->gate_up_cols, pool->gate_up_data_bytes,
                host_scale_bytes_for_pool(pool, pool->gate_up_scale_bytes));
            if (status != KESTREL_OK) {
                return status;
            }
            status = validate_host_quant_matrix(
                &entry.down, pool, pool->down_rows, pool->down_cols,
                pool->down_data_bytes,
                host_scale_bytes_for_pool(pool, pool->down_scale_bytes));
            if (status != KESTREL_OK) {
                return status;
            }
            const uint64_t slot_index = static_cast<uint64_t>(entry.slot);
            UploadPlan plan{};
            status = checked_mul_u64(slot_index, pool->gate_up_data_bytes,
                                     &plan.gate_up_data_offset);
            if (status != KESTREL_OK) {
                return status;
            }
            status = checked_mul_u64(slot_index, pool->gate_up_scale_bytes,
                                     &plan.gate_up_scale_offset);
            if (status != KESTREL_OK) {
                return status;
            }
            status = checked_mul_u64(slot_index, pool->down_data_bytes,
                                     &plan.down_data_offset);
            if (status != KESTREL_OK) {
                return status;
            }
            status = checked_mul_u64(slot_index, pool->down_scale_bytes,
                                     &plan.down_scale_offset);
            if (status != KESTREL_OK) {
                return status;
            }
            plans.push_back(plan);
        }
        if (is_stream_capturing(stream)) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        const bool nvfp4 = pool->quant_kind == KESTREL_QUANT_NVFP4;
        /* Optional caller marker bit in HostQuantMatrix.cache_key (layer<<32 |
         * expert today, bit 63 unused). When set on both matrices of every
         * upload and every source pointer is pinned, the caller guarantees the
         * pinned buffers outlive the stream's copies, so the backend issues
         * direct asynchronous DMAs and returns without staging or draining. */
        constexpr uint64_t kPinnedUploadMarker = 1ull << 63;
        bool all_pinned_marked = true;
        bool all_pageable = true;
        for (uint64_t index = 0; index < count; ++index) {
            const KestrelExpertUpload& entry = uploads[index];
            if (all_pinned_marked &&
                (((entry.gate_up.cache_key & kPinnedUploadMarker) == 0) ||
                 ((entry.down.cache_key & kPinnedUploadMarker) == 0))) {
                all_pinned_marked = false;
            }
            if (all_pageable) {
                bool entry_pageable = true;
                if (pool->gate_up_data_bytes > 0 &&
                    !host_pointer_pageable(entry.gate_up.data)) {
                    entry_pageable = false;
                }
                if (pool->gate_up_scale_bytes > 0 &&
                    !host_pointer_pageable(entry.gate_up.scales)) {
                    entry_pageable = false;
                }
                if (pool->down_data_bytes > 0 &&
                    !host_pointer_pageable(entry.down.data)) {
                    entry_pageable = false;
                }
                if (pool->down_scale_bytes > 0 &&
                    !host_pointer_pageable(entry.down.scales)) {
                    entry_pageable = false;
                }
                if (nvfp4) {
                    const auto* gate_tail =
                        static_cast<const uint8_t*>(entry.gate_up.scales) +
                        pool->gate_up_scale_bytes;
                    const auto* down_tail =
                        static_cast<const uint8_t*>(entry.down.scales) +
                        pool->down_scale_bytes;
                    if (!host_pointer_pageable(gate_tail) ||
                        !host_pointer_pageable(down_tail)) {
                        entry_pageable = false;
                    }
                }
                if (!entry_pageable) {
                    all_pageable = false;
                }
            }
            if (all_pinned_marked) {
                bool entry_pinned = true;
                if (pool->gate_up_data_bytes > 0 &&
                    host_pointer_pageable(entry.gate_up.data)) {
                    entry_pinned = false;
                }
                if (pool->gate_up_scale_bytes > 0 &&
                    host_pointer_pageable(entry.gate_up.scales)) {
                    entry_pinned = false;
                }
                if (pool->down_data_bytes > 0 &&
                    host_pointer_pageable(entry.down.data)) {
                    entry_pinned = false;
                }
                if (pool->down_scale_bytes > 0 &&
                    host_pointer_pageable(entry.down.scales)) {
                    entry_pinned = false;
                }
                if (nvfp4) {
                    const auto* gate_tail =
                        static_cast<const uint8_t*>(entry.gate_up.scales) +
                        pool->gate_up_scale_bytes;
                    const auto* down_tail =
                        static_cast<const uint8_t*>(entry.down.scales) +
                        pool->down_scale_bytes;
                    if (host_pointer_pageable(gate_tail) ||
                        host_pointer_pageable(down_tail)) {
                        entry_pinned = false;
                    }
                }
                if (!entry_pinned) {
                    all_pinned_marked = false;
                }
            }
        }
        auto emit_batch = [&](auto&& copy_segment) -> KestrelStatus {
            for (uint64_t index = 0; index < count; ++index) {
                const KestrelExpertUpload& entry = uploads[index];
                const UploadPlan& plan = plans[static_cast<size_t>(index)];
                auto* gate_up_data_dst =
                    static_cast<uint8_t*>(pool->gate_up_data) +
                    static_cast<size_t>(plan.gate_up_data_offset);
                auto* gate_up_scales_dst =
                    pool->gate_up_scale_bytes == 0
                        ? nullptr
                        : static_cast<uint8_t*>(pool->gate_up_scales) +
                              static_cast<size_t>(plan.gate_up_scale_offset);
                auto* down_data_dst =
                    static_cast<uint8_t*>(pool->down_data) +
                    static_cast<size_t>(plan.down_data_offset);
                auto* down_scales_dst =
                    pool->down_scale_bytes == 0
                        ? nullptr
                        : static_cast<uint8_t*>(pool->down_scales) +
                              static_cast<size_t>(plan.down_scale_offset);
                if (pool->gate_up_data_bytes > 0) {
                    status = copy_segment(gate_up_data_dst, entry.gate_up.data,
                                          pool->gate_up_data_bytes);
                    if (status != KESTREL_OK) return status;
                }
                if (pool->gate_up_scale_bytes > 0) {
                    status = copy_segment(gate_up_scales_dst,
                                          entry.gate_up.scales,
                                          pool->gate_up_scale_bytes);
                    if (status != KESTREL_OK) return status;
                }
                if (pool->down_data_bytes > 0) {
                    status = copy_segment(down_data_dst, entry.down.data,
                                          pool->down_data_bytes);
                    if (status != KESTREL_OK) return status;
                }
                if (pool->down_scale_bytes > 0) {
                    status = copy_segment(down_scales_dst, entry.down.scales,
                                          pool->down_scale_bytes);
                    if (status != KESTREL_OK) return status;
                }
                if (nvfp4) {
                    const uint64_t slot_index =
                        static_cast<uint64_t>(entry.slot);
                    status = copy_segment(
                        pool->gate_up_global_scales + slot_index,
                        static_cast<const uint8_t*>(entry.gate_up.scales) +
                            pool->gate_up_scale_bytes,
                        4u);
                    if (status != KESTREL_OK) return status;
                    status = copy_segment(
                        pool->down_global_scales + slot_index,
                        static_cast<const uint8_t*>(entry.down.scales) +
                            pool->down_scale_bytes,
                        4u);
                    if (status != KESTREL_OK) return status;
                }
            }
            return KESTREL_OK;
        };
        if (all_pinned_marked) {
            ExpertCopies issue_copy{stream->cuda_stream, nvfp4, false};
            issue_copy.direct = true;
            status = emit_batch([&](void* dst, const void* src,
                                    uint64_t bytes) -> KestrelStatus {
                issue_copy(dst, src, bytes);
                return issue_copy.error == cudaSuccess
                           ? KESTREL_OK
                           : cuda_to_status(issue_copy.error);
            });
            if (status != KESTREL_OK) {
                (void)cudaStreamSynchronize(stream->cuda_stream);
                return status;
            }
            if (issue_copy.error != cudaSuccess) {
                (void)cudaStreamSynchronize(stream->cuda_stream);
                return cuda_to_status(issue_copy.error);
            }
            return KESTREL_OK;
        }
        if (all_pageable) {
            ExpertCopies issue_copy{stream->cuda_stream, nvfp4, true};
            status = emit_batch([&](void* dst, const void* src,
                                    uint64_t bytes) -> KestrelStatus {
                issue_copy(dst, src, bytes);
                return issue_copy.error == cudaSuccess
                           ? KESTREL_OK
                           : cuda_to_status(issue_copy.error);
            });
            if (status != KESTREL_OK) {
                (void)cudaStreamSynchronize(stream->cuda_stream);
            }
            return status;
        }
        size_t staged_total = 0;
        auto add_staged = [&](uint64_t bytes) -> bool {
            if (bytes == 0) return true;
            size_t aligned = align_stage_up(staged_total, 256u);
            if (bytes > static_cast<uint64_t>(
                            std::numeric_limits<size_t>::max() - aligned)) {
                return false;
            }
            staged_total = aligned + static_cast<size_t>(bytes);
            return true;
        };
        for (uint64_t index = 0; index < count; ++index) {
            if (!add_staged(pool->gate_up_data_bytes) ||
                !add_staged(pool->gate_up_scale_bytes) ||
                !add_staged(pool->down_data_bytes) ||
                !add_staged(pool->down_scale_bytes) ||
                (nvfp4 && (!add_staged(4u) || !add_staged(4u)))) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
        }
        void* staged = nullptr;
        void* token = nullptr;
        if (pinned_stage_acquire(staged_total, &staged, &token)) {
            size_t cursor = 0;
            status = emit_batch([&](void* dst, const void* src,
                                    uint64_t bytes) -> KestrelStatus {
                size_t offset = align_stage_up(cursor, 256u);
                if (bytes > static_cast<uint64_t>(
                                std::numeric_limits<size_t>::max() - offset)) {
                    return KESTREL_ERR_OUT_OF_MEMORY;
                }
                std::memcpy(static_cast<uint8_t*>(staged) + offset, src,
                            static_cast<size_t>(bytes));
                cudaError_t error = cudaMemcpyAsync(
                    dst, static_cast<const uint8_t*>(staged) + offset,
                    static_cast<size_t>(bytes), cudaMemcpyHostToDevice,
                    stream->cuda_stream);
                if (error != cudaSuccess) {
                    return cuda_to_status(error);
                }
                cursor = offset + static_cast<size_t>(bytes);
                return KESTREL_OK;
            });
            if (status != KESTREL_OK) {
                (void)cudaStreamSynchronize(stream->cuda_stream);
                pinned_stage_abort(token);
                return status;
            }
            status = pinned_stage_commit(token, stream->cuda_stream);
            if (status != KESTREL_OK) {
                (void)cudaStreamSynchronize(stream->cuda_stream);
                pinned_stage_abort(token);
            }
            return status;
        }
        ExpertCopies issue_copy{stream->cuda_stream, nvfp4, false};
        status = emit_batch([&](void* dst, const void* src,
                                uint64_t bytes) -> KestrelStatus {
            issue_copy(dst, src, bytes);
            return issue_copy.error == cudaSuccess
                       ? KESTREL_OK
                       : cuda_to_status(issue_copy.error);
        });
        if (status != KESTREL_OK) {
            (void)cudaStreamSynchronize(stream->cuda_stream);
            return status;
        }
        return issue_copy.finish();
    });
}

struct MoeRouteSpec {
    KestrelTensorView hidden;
    KestrelTensorView selected_idx;
    KestrelTensorView selected_prob;
    KestrelPreparedWeight* router_weight = nullptr;
    uint32_t num_experts = 0;
    uint32_t top_k = 0;
    uint32_t hidden_size = 0;
};

struct MoeRouteInputs {
    ViewRef hidden;
    ViewRef selected_idx;
    ViewRef selected_prob;
    WeightRef router;
    uint64_t tokens = 0;
    uint64_t hidden_size = 0;
    uint64_t top_k = 0;
    uint64_t num_experts = 0;
};

KestrelStatus validate_moe_route(const KestrelContext* context,
                                 const MoeRouteSpec& spec,
                                 MoeRouteInputs* out) {
    KestrelStatus status = parse_required_view(context, spec.hidden,
                                               &out->hidden);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, spec.selected_idx,
                                 &out->selected_idx);
    if (status != KESTREL_OK) {
        return status;
    }
    status = parse_required_view(context, spec.selected_prob,
                                 &out->selected_prob);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_float_dtype(out->hidden);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_dtype(out->selected_idx, KESTREL_DTYPE_UINT32);
    if (status != KESTREL_OK) {
        return status;
    }
    status = require_dtype(out->selected_prob, KESTREL_DTYPE_F32);
    if (status != KESTREL_OK) {
        return status;
    }
    if (out->hidden.rank != 2) {
        return KESTREL_ERR_INVALID_ARG;
    }
    out->tokens = out->hidden.shape[0];
    out->hidden_size = spec.hidden_size;
    out->top_k = spec.top_k;
    out->num_experts = spec.num_experts;
    if (expect_shape(out->hidden, {out->tokens, out->hidden_size}) !=
            KESTREL_OK ||
        expect_shape(out->selected_idx, {out->tokens, out->top_k}) !=
            KESTREL_OK ||
        expect_shape(out->selected_prob, {out->tokens, out->top_k}) !=
            KESTREL_OK) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (overlaps(out->hidden, out->selected_idx) ||
        overlaps(out->hidden, out->selected_prob) ||
        overlaps(out->selected_idx, out->selected_prob)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    status = parse_weight_ref(context, spec.router_weight, &out->router);
    if (status != KESTREL_OK) {
        return status;
    }
    if (expect_weight_shape(out->router, out->num_experts,
                            out->hidden_size) != KESTREL_OK) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (out->tokens > static_cast<uint64_t>(UINT32_MAX) ||
        out->num_experts > static_cast<uint64_t>(UINT32_MAX) ||
        out->top_k > static_cast<uint64_t>(UINT32_MAX)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return KESTREL_OK;
}

KestrelStatus route_workspace_size(const MoeRouteInputs& inputs,
                                   size_t* out_bytes) {
    uint64_t probs_cells = 0;
    KestrelStatus status = checked_mul_u64(
        inputs.tokens, inputs.num_experts, &probs_cells);
    if (status != KESTREL_OK) {
        return status;
    }
    uint64_t probs_bytes = 0;
    status = checked_mul_u64(probs_cells, sizeof(float), &probs_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    if (probs_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_OUT_OF_MEMORY;
    }
    *out_bytes = static_cast<size_t>(probs_bytes);
    return KESTREL_OK;
}

KestrelStatus launch_selected_route(const MoeRouteInputs& inputs,
                                    KestrelStream* stream,
                                    int norm_topk) {
    size_t probs_bytes = 0;
    KestrelStatus status = route_workspace_size(inputs, &probs_bytes);
    if (status != KESTREL_OK) {
        return status;
    }
    const WeightDesc router_desc = weight_desc_from_ref(inputs.router);
    std::unique_lock<std::mutex> lock(stream->mutex);
    void* workspace = nullptr;
    status = ensure_workspace_locked(stream, probs_bytes, &workspace);
    if (status != KESTREL_OK) {
        return status;
    }
    return launch_moe_route(
        inputs.hidden.data, router_desc,
        reinterpret_cast<uint32_t*>(inputs.selected_idx.data),
        reinterpret_cast<float*>(inputs.selected_prob.data),
        static_cast<float*>(workspace), inputs.hidden.dtype, inputs.tokens,
        inputs.num_experts, inputs.top_k, inputs.hidden_size, norm_topk,
        stream->cuda_stream);
}

KestrelStatus api_moe_route(KestrelContext* context,
                           KestrelStream* stream,
                           const KestrelMoeRouteArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelMoeRouteArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_MOE_FLAG_NORM_TOPK_PROB) != 0 ||
            args->reserved0 != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->num_experts == 0 || args->top_k == 0 ||
            args->top_k > args->num_experts || args->hidden_size == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool norm_topk =
            (args->flags & KESTREL_MOE_FLAG_NORM_TOPK_PROB) != 0;
        MoeRouteInputs inputs;
        status = validate_moe_route(
            context,
            MoeRouteSpec{args->hidden, args->selected_idx, args->selected_prob,
                         args->router_weight, args->num_experts, args->top_k,
                         args->hidden_size},
            &inputs);
        if (status != KESTREL_OK) {
            return status;
        }
        if (inputs.tokens == 0) {
            return KESTREL_OK;
        }
        return launch_selected_route(inputs, stream, norm_topk ? 1 : 0);
    });
}

KestrelStatus api_moe_forward_cached(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelMoeForwardCachedArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelMoeForwardCachedArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0 || args->reserved0 != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->num_experts == 0 || args->top_k == 0 ||
            args->top_k > args->num_experts ||
            args->moe_intermediate_size == 0 || args->hidden_size == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        ViewRef hidden;
        ViewRef out;
        ViewRef selected_idx;
        ViewRef selected_prob;
        ViewRef expert_slots;
        status = parse_required_view(context, args->hidden, &hidden);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->out, &out);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->selected_idx,
                                     &selected_idx);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->selected_prob,
                                     &selected_prob);
        if (status != KESTREL_OK) {
            return status;
        }
        status = parse_required_view(context, args->expert_slots,
                                     &expert_slots);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(hidden);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_float_dtype(out);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out.dtype != hidden.dtype) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = require_dtype(selected_idx, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(selected_prob, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) {
            return status;
        }
        status = require_dtype(expert_slots, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) {
            return status;
        }
        if (hidden.rank != 2 || out.rank != 2) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const uint64_t tokens = hidden.shape[0];
        const uint64_t hidden_size = args->hidden_size;
        const uint64_t top_k = args->top_k;
        const uint64_t num_experts = args->num_experts;
        const uint64_t intermediate = args->moe_intermediate_size;
        if (expect_shape(hidden, {tokens, hidden_size}) != KESTREL_OK ||
            expect_shape(out, {tokens, hidden_size}) != KESTREL_OK ||
            expect_shape(selected_idx, {tokens, top_k}) != KESTREL_OK ||
            expect_shape(selected_prob, {tokens, top_k}) != KESTREL_OK ||
            expect_shape(expert_slots, {num_experts}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        ViewRef* views[] = {&hidden, &out, &selected_idx, &selected_prob,
                            &expert_slots};
        for (size_t left = 0; left < 5; ++left) {
            for (size_t right = left + 1; right < 5; ++right) {
                if (overlaps(*views[left], *views[right])) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        const bool shared_present =
            args->shared_gate_up != nullptr || args->shared_down != nullptr;
        if ((args->shared_gate_up != nullptr) !=
            (args->shared_down != nullptr)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->shared_gate_weight != nullptr && !shared_present) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightDesc shared_gate_up_desc{};
        WeightDesc shared_down_desc{};
        WeightDesc shared_gate_weight_desc{};
        const bool has_shared_gate_weight =
            args->shared_gate_weight != nullptr;
        uint64_t shared_intermediate = 0;
        if (shared_present) {
            if (args->shared_intermediate_size == 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
            shared_intermediate = args->shared_intermediate_size;
            uint64_t two_shared = 0;
            status = checked_mul_u64(shared_intermediate, 2, &two_shared);
            if (status != KESTREL_OK) {
                return status;
            }
            WeightRef shared_gate_up;
            status = parse_weight_ref(context, args->shared_gate_up,
                                      &shared_gate_up);
            if (status != KESTREL_OK) {
                return status;
            }
            if (expect_weight_shape(shared_gate_up, two_shared, hidden_size) !=
                KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            WeightRef shared_down;
            status = parse_weight_ref(context, args->shared_down,
                                      &shared_down);
            if (status != KESTREL_OK) {
                return status;
            }
            if (expect_weight_shape(shared_down, hidden_size,
                                    shared_intermediate) != KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            shared_gate_up_desc = weight_desc_from_ref(shared_gate_up);
            shared_down_desc = weight_desc_from_ref(shared_down);
            if (has_shared_gate_weight) {
                WeightRef shared_gate_weight;
                status = parse_weight_ref(context, args->shared_gate_weight,
                                          &shared_gate_weight);
                if (status != KESTREL_OK) {
                    return status;
                }
                if (expect_weight_shape(shared_gate_weight, 1, hidden_size) !=
                    KESTREL_OK) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                shared_gate_weight_desc =
                    weight_desc_from_ref(shared_gate_weight);
            }
        }
        if (args->pool == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = validate_context_expert_pool(context, args->pool);
        if (status != KESTREL_OK) {
            return status;
        }
        const KestrelExpertPool* pool = args->pool;
        uint64_t two_intermediate = 0;
        status = checked_mul_u64(intermediate, 2, &two_intermediate);
        if (status != KESTREL_OK) {
            return status;
        }
        if (pool->gate_up_rows != two_intermediate ||
            pool->gate_up_cols != hidden_size ||
            pool->down_rows != hidden_size ||
            pool->down_cols != intermediate) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (pool->quant_kind == KESTREL_QUANT_NVFP4 &&
            (pool->group_size != 16 ||
             (pool->max_slots > 0 &&
              (pool->gate_up_global_scales == nullptr ||
               pool->down_global_scales == nullptr)))) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        if (pool->max_slots == 0 && !shared_present) {
            const uint64_t element_size = dtype_size_or_zero(out.dtype);
            uint64_t out_bytes = 0;
            status = checked_mul_u64(out.numel, element_size, &out_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
            if (out_bytes >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            status = activate_context(context);
            if (status != KESTREL_OK) {
                return status;
            }
            cudaError_t error =
                cudaMemsetAsync(out.data, 0, static_cast<size_t>(out_bytes),
                                stream->cuda_stream);
            return cuda_to_status(error);
        }
        const uint64_t max_intermediate =
            shared_present && shared_intermediate > intermediate
                ? shared_intermediate
                : intermediate;
        const uint64_t slots = top_k + (shared_present ? 1 : 0);
        const bool shared_kind_ok =
            !shared_present ||
            ((shared_gate_up_desc.kind == KESTREL_QUANT_NVFP4 ||
              shared_gate_up_desc.kind == KESTREL_QUANT_BLOCK_SCALED) &&
             (shared_down_desc.kind == KESTREL_QUANT_NVFP4 ||
              shared_down_desc.kind == KESTREL_QUANT_BLOCK_SCALED) &&
             shared_gate_up_desc.kind == shared_down_desc.kind &&
             (shared_intermediate % 64) == 0 &&
             (shared_intermediate % 16) == 0 &&
             (shared_intermediate / 16) <= 65535u);
        const bool shared_nvfp4 =
            shared_present && shared_gate_up_desc.kind == KESTREL_QUANT_NVFP4;
        /* The fused FP4 down kernel requires a 128-column shared K stage. */
        const bool shared_nvfp4_fused_ok =
            !shared_nvfp4 || (shared_intermediate % 128) == 0;
        const bool fp4_fused_ok =
            tokens > 128 && moe_fused_fp4_available() &&
            pool->quant_kind == KESTREL_QUANT_NVFP4 &&
            hidden.dtype == KESTREL_DTYPE_BF16 &&
            (hidden_size % 128) == 0 && (intermediate % 128) == 0 &&
            (max_intermediate % 128) == 0 &&
            intermediate == max_intermediate &&
            num_experts <= 65535u && (intermediate / 16) <= 65535u &&
            (hidden_size / 64) <= 65535u && shared_kind_ok &&
            shared_nvfp4_fused_ok;
        MoeQuantGroupPlan group_plan{};
        bool use_grouped = false;
        bool use_fused = false;
        if (fp4_fused_ok &&
            plan_moe_quant_fused_group(
                tokens, num_experts, top_k, intermediate,
                shared_present ? shared_intermediate : 0, hidden_size,
                shared_present, has_shared_gate_weight, shared_nvfp4,
                &group_plan) &&
            group_plan.chunk_tokens > 128) {
            use_grouped = true;
            use_fused = true;
        }
        if (!use_grouped) {
            use_grouped = plan_moe_quant_group(
                tokens, num_experts, top_k, intermediate,
                shared_present ? shared_intermediate : 0, hidden_size,
                shared_present, has_shared_gate_weight, &group_plan);
        }
        uint64_t blocks = 0;
        uint64_t mid_cells = 0;
        uint64_t partial_cells = 0;
        uint64_t acc_cells = 0;
        if (use_grouped) {
            blocks = group_plan.chunk_tokens;
            mid_cells = group_plan.mid_cells;
            partial_cells = group_plan.partial_cells;
            if (use_fused) {
                /* Fused FP4 down stores per-key partials as IEEE half; the
                 * shared-scale floats follow the half buffer. */
                if ((partial_cells & 1ull) != 0) {
                    return KESTREL_ERR_INTERNAL;
                }
                const uint64_t half_cells = partial_cells / 2;
                if (half_cells >
                    std::numeric_limits<uint64_t>::max() -
                        group_plan.shared_scale_cells) {
                    return KESTREL_ERR_OUT_OF_MEMORY;
                }
                acc_cells = half_cells + group_plan.shared_scale_cells;
            } else {
                if (partial_cells >
                    std::numeric_limits<uint64_t>::max() -
                        group_plan.shared_scale_cells) {
                    return KESTREL_ERR_OUT_OF_MEMORY;
                }
                acc_cells = partial_cells + group_plan.shared_scale_cells;
            }
        } else {
            uint64_t mid_per_token = 0;
            uint64_t partial_per_token = 0;
            status = checked_mul_u64(slots, max_intermediate, &mid_per_token);
            if (status != KESTREL_OK) {
                return status;
            }
            status = checked_mul_u64(slots, hidden_size, &partial_per_token);
            if (status != KESTREL_OK) {
                return status;
            }
            if (partial_per_token >=
                    std::numeric_limits<uint64_t>::max() ||
                mid_per_token >
                    std::numeric_limits<uint64_t>::max() -
                        partial_per_token - 1) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            const uint64_t per_token_cells =
                mid_per_token + partial_per_token + 1;
            uint64_t per_token_bytes = 0;
            status = checked_mul_u64(per_token_cells, sizeof(float),
                                     &per_token_bytes);
            if (status != KESTREL_OK) {
                return status;
            }
            uint64_t max_chunk_tokens =
                kCachedMoeWorkspaceBudgetBytes / per_token_bytes;
            if (max_chunk_tokens == 0) {
                max_chunk_tokens = 1;
            }
            blocks = tokens < max_chunk_tokens ? tokens : max_chunk_tokens;
            status = checked_mul_u64(blocks, mid_per_token, &mid_cells);
            if (status != KESTREL_OK) {
                return status;
            }
            status = checked_mul_u64(blocks, partial_per_token,
                                     &partial_cells);
            if (status != KESTREL_OK) {
                return status;
            }
            if (partial_cells >
                std::numeric_limits<uint64_t>::max() - blocks) {
                return KESTREL_ERR_OUT_OF_MEMORY;
            }
            acc_cells = partial_cells + blocks;
        }
        auto add_region = [](size_t& region_offset,
                             uint64_t count,
                             size_t element_size,
                             size_t alignment,
                             size_t* out_offset) -> bool {
            if (count >
                std::numeric_limits<size_t>::max() / element_size) {
                return false;
            }
            region_offset = align_up(region_offset, alignment);
            *out_offset = region_offset;
            const size_t bytes =
                static_cast<size_t>(count) * element_size;
            if (bytes > std::numeric_limits<size_t>::max() - region_offset) {
                return false;
            }
            region_offset += bytes;
            return true;
        };
        const bool use_fp4 = use_fused;
        const bool track_missing =
            !use_grouped && tokens <= kMoeQuantParallelMaxTokens &&
            hidden_size >= top_k;
        const uint64_t missing_mask_bytes = track_missing ? tokens * top_k : 0;
        size_t offset = 0;
        size_t mid_offset = 0;
        size_t acc_offset = 0;
        size_t meta_offset = 0;
        size_t fp4_offset = 0;
        size_t missing_mask_offset = 0;
        const uint64_t fp4_bytes = use_fused
            ? fp4_moe_fused_scratch_bytes(blocks, slots, hidden_size,
                                          max_intermediate)
            : 0;
        if (!add_region(offset, mid_cells, sizeof(float), 16, &mid_offset) ||
            !add_region(offset, acc_cells, sizeof(float), 16, &acc_offset) ||
            (use_grouped &&
             !add_region(offset, group_plan.meta_cells, sizeof(uint32_t),
                         alignof(uint32_t), &meta_offset)) ||
            (use_fp4 &&
             !add_region(offset, fp4_bytes, 1, 16, &fp4_offset)) ||
            (track_missing &&
             !add_region(offset, missing_mask_bytes, 1, 16,
                         &missing_mask_offset))) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        ExpertPoolKernelDesc pool_desc{};
        pool_desc.gate_up_data =
            static_cast<const uint8_t*>(pool->gate_up_data);
        pool_desc.gate_up_scales =
            static_cast<const uint8_t*>(pool->gate_up_scales);
        pool_desc.down_data = static_cast<const uint8_t*>(pool->down_data);
        pool_desc.down_scales =
            static_cast<const uint8_t*>(pool->down_scales);
        pool_desc.gate_up_data_bytes = pool->gate_up_data_bytes;
        pool_desc.gate_up_scale_bytes = pool->gate_up_scale_bytes;
        pool_desc.down_data_bytes = pool->down_data_bytes;
        pool_desc.down_scale_bytes = pool->down_scale_bytes;
        pool_desc.max_slots = pool->max_slots;
        pool_desc.quant_kind = pool->quant_kind;
        pool_desc.group_size = pool->group_size;
        pool_desc.gate_up_global_scales = pool->gate_up_global_scales;
        pool_desc.down_global_scales = pool->down_global_scales;
        std::unique_lock<std::mutex> lock(stream->mutex);
        void* workspace = nullptr;
        status = ensure_workspace_locked(stream, offset, &workspace);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* base = static_cast<uint8_t*>(workspace);
        return launch_moe_forward_cached(
            hidden.data, out.data,
            reinterpret_cast<const uint32_t*>(selected_idx.data),
            reinterpret_cast<const float*>(selected_prob.data),
            reinterpret_cast<const uint32_t*>(expert_slots.data), pool_desc,
            shared_gate_up_desc, shared_down_desc, shared_gate_weight_desc,
            shared_present ? 1 : 0, has_shared_gate_weight ? 1 : 0,
            hidden.dtype, tokens, num_experts, top_k, intermediate,
            shared_intermediate, hidden_size, max_intermediate, blocks,
            reinterpret_cast<float*>(base + mid_offset),
            reinterpret_cast<float*>(base + acc_offset),
            use_grouped
                ? reinterpret_cast<uint32_t*>(base + meta_offset)
                : nullptr,
            use_fp4 ? reinterpret_cast<void*>(base + fp4_offset) : nullptr,
            use_fused ? 1 : 0,
            track_missing
                ? reinterpret_cast<uint8_t*>(base + missing_mask_offset)
                : nullptr,
            stream->cuda_stream);
    });
}


KestrelStatus api_moe_forward_cached_resume(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelMoeForwardCachedArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelMoeForwardCachedArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0 || args->reserved0 != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->num_experts == 0 || args->top_k == 0 ||
            args->top_k > args->num_experts ||
            args->moe_intermediate_size == 0 || args->hidden_size == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        ViewRef hidden;
        ViewRef out;
        ViewRef selected_idx;
        ViewRef selected_prob;
        ViewRef expert_slots;
        status = parse_required_view(context, args->hidden, &hidden);
        if (status != KESTREL_OK) return status;
        status = parse_required_view(context, args->out, &out);
        if (status != KESTREL_OK) return status;
        status = parse_required_view(context, args->selected_idx, &selected_idx);
        if (status != KESTREL_OK) return status;
        status = parse_required_view(context, args->selected_prob, &selected_prob);
        if (status != KESTREL_OK) return status;
        status = parse_required_view(context, args->expert_slots, &expert_slots);
        if (status != KESTREL_OK) return status;
        status = require_float_dtype(hidden);
        if (status != KESTREL_OK) return status;
        status = require_float_dtype(out);
        if (status != KESTREL_OK) return status;
        if (out.dtype != hidden.dtype) return KESTREL_ERR_INVALID_ARG;
        status = require_dtype(selected_idx, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) return status;
        status = require_dtype(selected_prob, KESTREL_DTYPE_F32);
        if (status != KESTREL_OK) return status;
        status = require_dtype(expert_slots, KESTREL_DTYPE_UINT32);
        if (status != KESTREL_OK) return status;
        if (hidden.rank != 2 || out.rank != 2) return KESTREL_ERR_INVALID_ARG;
        const uint64_t tokens = hidden.shape[0];
        const uint64_t hidden_size = args->hidden_size;
        const uint64_t top_k = args->top_k;
        const uint64_t num_experts = args->num_experts;
        const uint64_t intermediate = args->moe_intermediate_size;
        if (expect_shape(hidden, {tokens, hidden_size}) != KESTREL_OK ||
            expect_shape(out, {tokens, hidden_size}) != KESTREL_OK ||
            expect_shape(selected_idx, {tokens, top_k}) != KESTREL_OK ||
            expect_shape(selected_prob, {tokens, top_k}) != KESTREL_OK ||
            expect_shape(expert_slots, {num_experts}) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        ViewRef* views[] = {&hidden, &out, &selected_idx, &selected_prob,
                            &expert_slots};
        for (size_t left = 0; left < 5; ++left) {
            for (size_t right = left + 1; right < 5; ++right) {
                if (overlaps(*views[left], *views[right])) {
                    return KESTREL_ERR_INVALID_ARG;
                }
            }
        }
        const bool shared_present =
            args->shared_gate_up != nullptr || args->shared_down != nullptr;
        if ((args->shared_gate_up != nullptr) !=
            (args->shared_down != nullptr)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->shared_gate_weight != nullptr && !shared_present) {
            return KESTREL_ERR_INVALID_ARG;
        }
        WeightDesc shared_gate_up_desc{};
        WeightDesc shared_down_desc{};
        WeightDesc shared_gate_weight_desc{};
        const bool has_shared_gate_weight =
            args->shared_gate_weight != nullptr;
        uint64_t shared_intermediate = 0;
        if (shared_present) {
            if (args->shared_intermediate_size == 0) {
                return KESTREL_ERR_INVALID_ARG;
            }
            shared_intermediate = args->shared_intermediate_size;
            uint64_t two_shared = 0;
            status = checked_mul_u64(shared_intermediate, 2, &two_shared);
            if (status != KESTREL_OK) return status;
            WeightRef shared_gate_up;
            status = parse_weight_ref(context, args->shared_gate_up,
                                      &shared_gate_up);
            if (status != KESTREL_OK) return status;
            if (expect_weight_shape(shared_gate_up, two_shared, hidden_size) !=
                KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            WeightRef shared_down;
            status = parse_weight_ref(context, args->shared_down,
                                      &shared_down);
            if (status != KESTREL_OK) return status;
            if (expect_weight_shape(shared_down, hidden_size,
                                    shared_intermediate) != KESTREL_OK) {
                return KESTREL_ERR_INVALID_ARG;
            }
            shared_gate_up_desc = weight_desc_from_ref(shared_gate_up);
            shared_down_desc = weight_desc_from_ref(shared_down);
            if (has_shared_gate_weight) {
                WeightRef shared_gate_weight;
                status = parse_weight_ref(context, args->shared_gate_weight,
                                          &shared_gate_weight);
                if (status != KESTREL_OK) return status;
                if (expect_weight_shape(shared_gate_weight, 1, hidden_size) !=
                    KESTREL_OK) {
                    return KESTREL_ERR_INVALID_ARG;
                }
                shared_gate_weight_desc =
                    weight_desc_from_ref(shared_gate_weight);
            }
        }
        if (args->pool == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = validate_context_expert_pool(context, args->pool);
        if (status != KESTREL_OK) return status;
        const KestrelExpertPool* pool = args->pool;
        uint64_t two_intermediate = 0;
        status = checked_mul_u64(intermediate, 2, &two_intermediate);
        if (status != KESTREL_OK) return status;
        if (pool->gate_up_rows != two_intermediate ||
            pool->gate_up_cols != hidden_size ||
            pool->down_rows != hidden_size ||
            pool->down_cols != intermediate) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (pool->quant_kind == KESTREL_QUANT_NVFP4 &&
            (pool->group_size != 16 ||
             (pool->max_slots > 0 &&
              (pool->gate_up_global_scales == nullptr ||
               pool->down_global_scales == nullptr)))) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (tokens == 0) {
            return KESTREL_OK;
        }
        if (pool->max_slots == 0 && !shared_present) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (hidden.dtype != KESTREL_DTYPE_BF16 ||
            tokens > kMoeQuantParallelMaxTokens || hidden_size < top_k) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const uint64_t max_intermediate =
            shared_present && shared_intermediate > intermediate
                ? shared_intermediate
                : intermediate;
        const uint64_t slots = top_k + (shared_present ? 1 : 0);
        uint64_t mid_per_token = 0;
        uint64_t partial_per_token = 0;
        status = checked_mul_u64(slots, max_intermediate, &mid_per_token);
        if (status != KESTREL_OK) return status;
        status = checked_mul_u64(slots, hidden_size, &partial_per_token);
        if (status != KESTREL_OK) return status;
        if (partial_per_token >= std::numeric_limits<uint64_t>::max() ||
            mid_per_token >
                std::numeric_limits<uint64_t>::max() - partial_per_token - 1) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const uint64_t per_token_cells =
            mid_per_token + partial_per_token + 1;
        uint64_t per_token_bytes = 0;
        status = checked_mul_u64(per_token_cells, sizeof(float),
                                 &per_token_bytes);
        if (status != KESTREL_OK) return status;
        uint64_t max_chunk_tokens =
            kCachedMoeWorkspaceBudgetBytes / per_token_bytes;
        if (max_chunk_tokens == 0) max_chunk_tokens = 1;
        if (max_chunk_tokens < tokens) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        uint64_t mid_cells = 0;
        uint64_t partial_cells = 0;
        uint64_t acc_cells = 0;
        status = checked_mul_u64(tokens, mid_per_token, &mid_cells);
        if (status != KESTREL_OK) return status;
        status = checked_mul_u64(tokens, partial_per_token, &partial_cells);
        if (status != KESTREL_OK) return status;
        acc_cells = partial_cells + tokens;
        uint64_t mid_bytes_u64 = 0;
        uint64_t acc_bytes_u64 = 0;
        status = checked_mul_u64(mid_cells, sizeof(float), &mid_bytes_u64);
        if (status != KESTREL_OK) return status;
        status = checked_mul_u64(acc_cells, sizeof(float), &acc_bytes_u64);
        if (status != KESTREL_OK) return status;
        if (mid_bytes_u64 >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
            acc_bytes_u64 >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const size_t mid_offset = 0;
        const size_t acc_offset =
            align_up(static_cast<size_t>(mid_bytes_u64), 16);
        const size_t mask_offset =
            align_up(acc_offset + static_cast<size_t>(acc_bytes_u64), 16);
        const uint64_t missing_mask_bytes = tokens * top_k;
        if (missing_mask_bytes >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max()) -
                mask_offset) {
            return KESTREL_ERR_OUT_OF_MEMORY;
        }
        const size_t total_bytes =
            mask_offset + static_cast<size_t>(missing_mask_bytes);
        ExpertPoolKernelDesc pool_desc{};
        pool_desc.gate_up_data =
            static_cast<const uint8_t*>(pool->gate_up_data);
        pool_desc.gate_up_scales =
            static_cast<const uint8_t*>(pool->gate_up_scales);
        pool_desc.down_data = static_cast<const uint8_t*>(pool->down_data);
        pool_desc.down_scales =
            static_cast<const uint8_t*>(pool->down_scales);
        pool_desc.gate_up_data_bytes = pool->gate_up_data_bytes;
        pool_desc.gate_up_scale_bytes = pool->gate_up_scale_bytes;
        pool_desc.down_data_bytes = pool->down_data_bytes;
        pool_desc.down_scale_bytes = pool->down_scale_bytes;
        pool_desc.max_slots = pool->max_slots;
        pool_desc.quant_kind = pool->quant_kind;
        pool_desc.group_size = pool->group_size;
        pool_desc.gate_up_global_scales = pool->gate_up_global_scales;
        pool_desc.down_global_scales = pool->down_global_scales;
        std::unique_lock<std::mutex> lock(stream->mutex);
        void* workspace = nullptr;
        status = ensure_workspace_locked(stream, total_bytes, &workspace);
        if (status != KESTREL_OK) {
            return status;
        }
        auto* base = static_cast<uint8_t*>(workspace);
        return launch_moe_forward_resume(
            hidden.data, out.data,
            reinterpret_cast<const uint32_t*>(selected_idx.data),
            reinterpret_cast<const float*>(selected_prob.data),
            reinterpret_cast<const uint32_t*>(expert_slots.data), pool_desc,
            shared_gate_up_desc, shared_down_desc, shared_gate_weight_desc,
            shared_present ? 1 : 0, has_shared_gate_weight ? 1 : 0,
            hidden.dtype, tokens, num_experts, top_k, intermediate,
            shared_intermediate, hidden_size, max_intermediate,
            reinterpret_cast<float*>(base + mid_offset),
            reinterpret_cast<float*>(base + acc_offset),
            reinterpret_cast<const uint8_t*>(base + mask_offset),
            stream->cuda_stream);
    });
}

/* --------------------------------------------------------------------------
 * Device-side MoE routing ring ("qwen4.moe.ring"): a FLIGHT lane table in
 * mapped host memory. A lane holds monotonic SLOT_REQUEST / SLOT_ANSWER u64
 * steps, a host heartbeat, a violation word and an expiry word.
 * ------------------------------------------------------------------------ */

KestrelStatus api_moe_route_publish(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelMoeRoutePublishArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelMoeRoutePublishArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if ((args->flags & ~KESTREL_MOE_RING_FLAG_NORM_TOPK_PROB) != 0 ||
            args->reserved0 != 0 || args->reserved1 != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->num_experts == 0 || args->top_k == 0 ||
            args->top_k > args->num_experts || args->hidden_size == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->ring_ids == 0 || args->ring_prob == 0 ||
            args->ring_launch == 0 || args->ring_request == 0 ||
            args->ring_violated == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        const bool norm_topk =
            (args->flags & KESTREL_MOE_RING_FLAG_NORM_TOPK_PROB) != 0;
        MoeRouteInputs inputs;
        status = validate_moe_route(
            context,
            MoeRouteSpec{args->hidden, args->selected_idx, args->selected_prob,
                         args->router_weight, args->num_experts, args->top_k,
                         args->hidden_size},
            &inputs);
        if (status != KESTREL_OK) {
            return status;
        }
        if (inputs.tokens == 0) {
            return KESTREL_OK;
        }
        uint64_t entries = 0;
        status = checked_mul_u64(inputs.tokens, inputs.top_k, &entries);
        if (status != KESTREL_OK) {
            return status;
        }
        if (entries > static_cast<uint64_t>(args->entries) ||
            entries > static_cast<uint64_t>(UINT32_MAX)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = launch_selected_route(inputs, stream, norm_topk ? 1 : 0);
        if (status != KESTREL_OK) {
            return status;
        }
        return launch_moe_ring_publish(
            reinterpret_cast<const uint32_t*>(inputs.selected_idx.data),
            reinterpret_cast<const float*>(inputs.selected_prob.data),
            reinterpret_cast<int32_t*>(args->ring_ids),
            reinterpret_cast<float*>(args->ring_prob),
            reinterpret_cast<const unsigned long long*>(args->ring_launch),
            reinterpret_cast<unsigned long long*>(args->ring_request),
            reinterpret_cast<uint32_t*>(args->ring_violated),
            static_cast<uint32_t>(entries),
            stream->cuda_stream);
    });
}

KestrelStatus api_moe_ring_wait(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelMoeRingWaitArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelMoeRingWaitArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0 || args->reserved0 != 0 ||
            args->reserved1 != 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->launch == 0 || args->request == 0 || args->answer == 0 ||
            args->pulse == 0 || args->expired == 0 || args->violated == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        return launch_moe_ring_wait(
            reinterpret_cast<const unsigned long long*>(args->launch),
            reinterpret_cast<const unsigned long long*>(args->request),
            reinterpret_cast<const unsigned long long*>(args->answer),
            reinterpret_cast<const uint32_t*>(args->pulse),
            reinterpret_cast<unsigned long long*>(args->expired),
            reinterpret_cast<uint32_t*>(args->violated),
            stream->cuda_stream);
    });
}

KestrelStatus api_moe_ring_raise(KestrelContext* context,
                                 KestrelStream* stream,
                                 const KestrelMoeRingRaiseArgs* args) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        if (args == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->struct_size < sizeof(KestrelMoeRingRaiseArgs)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (args->flags != 0 || args->reserved0 != 0 || args->answer == 0 ||
            args->launch == 0) {
            return KESTREL_ERR_INVALID_ARG;
        }
        return launch_moe_ring_raise(
            reinterpret_cast<unsigned long long*>(args->answer),
            reinterpret_cast<const unsigned long long*>(args->launch),
            args->failed, stream->cuda_stream);
    });
}

KestrelStatus api_moe_ring_poke(KestrelContext* context,
                                KestrelStream* stream) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context_stream(context, stream);
        if (status != KESTREL_OK) {
            return status;
        }
        // Entering the driver is what makes earlier device writes into mapped
        // host memory visible to the host; the query is never waited on.
        cudaError_t error = cudaStreamQuery(stream->cuda_stream);
        if (error != cudaSuccess && error != cudaErrorNotReady) {
            return cuda_to_status(error);
        }
        (void)cudaGetLastError();
        return KESTREL_OK;
    });
}

KestrelStatus api_moe_ring_support(KestrelContext* context,
                                   uint32_t* out_flags) {
    return guarded([&]() -> KestrelStatus {
        KestrelStatus status = validate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        if (out_flags == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        status = activate_context(context);
        if (status != KESTREL_OK) {
            return status;
        }
        int uva = 0;
        cudaError_t error = cudaDeviceGetAttribute(
            &uva, cudaDevAttrUnifiedAddressing, context->device_index);
        if (error != cudaSuccess) {
            (void)cudaGetLastError();
            return cuda_to_status(error);
        }
        *out_flags = uva != 0 ? KESTREL_QWEN4_RING_SUPPORT_MAPPED : 0u;
        return KESTREL_OK;
    });
}

}  // namespace kestrel_nvidia
