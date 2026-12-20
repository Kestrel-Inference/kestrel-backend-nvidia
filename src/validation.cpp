#include "validation.h"

#include "native_quant.h"

#include <cmath>
#include <limits>

namespace kestrel_nvidia {

uint64_t dtype_size_or_zero(uint32_t dtype) {
    switch (dtype) {
        case KESTREL_DTYPE_F32:
        case KESTREL_DTYPE_UINT32:
        case KESTREL_DTYPE_INT32:
            return 4;
        case KESTREL_DTYPE_F16:
        case KESTREL_DTYPE_BF16:
            return 2;
        case KESTREL_DTYPE_UINT8:
            return 1;
        default:
            return 0;
    }
}

bool is_float_dtype(uint32_t dtype) {
    return dtype == KESTREL_DTYPE_F32 || dtype == KESTREL_DTYPE_F16 ||
           dtype == KESTREL_DTYPE_BF16;
}

KestrelStatus require_float_dtype(const ViewRef& view) {
    return is_float_dtype(view.dtype) ? KESTREL_OK : KESTREL_ERR_UNSUPPORTED;
}

KestrelStatus require_dtype(const ViewRef& view, uint32_t dtype) {
    return view.dtype == dtype ? KESTREL_OK : KESTREL_ERR_INVALID_ARG;
}

KestrelStatus checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out = a * b;
    return KESTREL_OK;
}

KestrelStatus to_usize_u64(uint64_t value, uint64_t* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out = value;
    return KESTREL_OK;
}

namespace {

KestrelStatus dense_strides_for(const uint64_t* shape,
                               size_t rank,
                               std::array<uint64_t, kMaxRank>* out) {
    if (rank == 0 || rank > kMaxRank) {
        return KESTREL_ERR_INVALID_ARG;
    }
    out->fill(0);
    uint64_t accumulated = 1;
    for (size_t i = rank; i > 0; --i) {
        (*out)[i - 1] = accumulated;
        KestrelStatus status = checked_mul_u64(accumulated, shape[i - 1], &accumulated);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    return KESTREL_OK;
}

}  // namespace

KestrelStatus parse_view(const KestrelContext* context,
                        const KestrelTensorView& raw,
                        OptionalView* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    out->has_value = false;
    out->view = ViewRef{};
    if (raw.buffer == nullptr) {
        return KESTREL_OK;
    }
    if (raw.struct_size < sizeof(KestrelTensorView)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (raw.quant.struct_size < sizeof(KestrelQuantSchema)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (raw.quant.kind != KESTREL_QUANT_NONE) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    if (raw.flags != KESTREL_TENSOR_FLAG_NONE) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t element_size = dtype_size_or_zero(raw.dtype);
    if (element_size == 0) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const size_t rank = static_cast<size_t>(raw.rank);
    if (rank == 0 || rank > kMaxRank) {
        return KESTREL_ERR_INVALID_ARG;
    }
    std::array<uint64_t, kMaxRank> shape{};
    for (size_t i = 0; i < rank; ++i) {
        shape[i] = raw.shape[i];
    }
    std::array<uint64_t, kMaxRank> expected_strides{};
    KestrelStatus status = dense_strides_for(shape.data(), rank, &expected_strides);
    if (status != KESTREL_OK) {
        return status;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (raw.strides[i] != expected_strides[i]) {
            return KESTREL_ERR_UNSUPPORTED;
        }
    }
    uint64_t numel = 1;
    for (size_t i = 0; i < rank; ++i) {
        status = checked_mul_u64(numel, shape[i], &numel);
        if (status != KESTREL_OK) {
            return status;
        }
    }
    uint64_t byte_size = 0;
    status = checked_mul_u64(numel, element_size, &byte_size);
    if (status != KESTREL_OK) {
        return status;
    }
    status = validate_context_buffer(context, raw.buffer);
    if (status != KESTREL_OK) {
        return status;
    }
    const uint64_t buffer_len = raw.buffer->bytes;
    if (byte_size > std::numeric_limits<uint64_t>::max() - raw.byte_offset) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const uint64_t end = raw.byte_offset + byte_size;
    if (end > buffer_len) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (raw.byte_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return KESTREL_ERR_INVALID_ARG;
    }
    const size_t offset = static_cast<size_t>(raw.byte_offset);
    auto* base = static_cast<uint8_t*>(raw.buffer->device_ptr);
    out->has_value = true;
    out->view.data = base + offset;
    out->view.dtype = raw.dtype;
    out->view.rank = rank;
    out->view.shape = shape;
    out->view.numel = numel;
    return KESTREL_OK;
}

KestrelStatus parse_optional_view(const KestrelContext* context,
                                 const KestrelTensorView& raw,
                                 OptionalView* out) {
    return parse_view(context, raw, out);
}

KestrelStatus parse_required_view(const KestrelContext* context,
                                 const KestrelTensorView& raw,
                                 ViewRef* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    OptionalView optional;
    KestrelStatus status = parse_view(context, raw, &optional);
    if (status != KESTREL_OK) {
        return status;
    }
    if (!optional.has_value) {
        return KESTREL_ERR_INVALID_ARG;
    }
    *out = optional.view;
    return KESTREL_OK;
}

KestrelStatus parse_weight_ref(const KestrelContext* context,
                              KestrelPreparedWeight* weight,
                              WeightRef* out) {
    if (out == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (!validate_magic(weight, kMagicWeight)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    if (weight->context != context) {
        return KESTREL_ERR_INVALID_ARG;
    }
    uint64_t expected = 0;
    KestrelStatus status = checked_mul_u64(weight->rows, weight->cols, &expected);
    if (status != KESTREL_OK) {
        return status;
    }
    const uint32_t kind = weight->kind;
    uint32_t native_elements = 0;
    if (kind == KESTREL_QUANT_NONE) {
        if (expected > 0 && weight->values == nullptr) {
            return KESTREL_ERR_INTERNAL;
        }
    } else if (kind == KESTREL_QUANT_BLOCK_SCALED ||
               kind == KESTREL_QUANT_PER_CHANNEL) {
        if (expected > 0 &&
            (weight->qdata == nullptr || weight->scales == nullptr)) {
            return KESTREL_ERR_INTERNAL;
        }
    } else if (kind == KESTREL_QUANT_NVFP4) {
        uint64_t data_bytes = 0;
        uint64_t scale_bytes = 0;
        if (weight->rows == 0 || weight->cols == 0 ||
            weight->cols % 16u != 0 || weight->group_size != 16u ||
            nvfp4_quant_matrix_bytes(weight->rows, weight->cols, &data_bytes,
                                     &scale_bytes) != KESTREL_OK ||
            data_bytes == 0 || scale_bytes == 0 ||
            weight->qdata == nullptr || weight->scales == nullptr ||
            !std::isfinite(weight->global_scale) ||
            weight->global_scale <= 0.0f) {
            return KESTREL_ERR_INTERNAL;
        }
    } else if (native_quant_block_info(kind, &native_elements, nullptr)) {
        uint64_t native_bytes = 0;
        if (weight->rows == 0 || weight->cols == 0 ||
            weight->group_size != native_elements ||
            native_quant_matrix_bytes(kind, weight->rows, weight->cols,
                                      &native_bytes) != KESTREL_OK ||
            native_bytes == 0 ||
            weight->qdata == nullptr || weight->scales != nullptr) {
            return KESTREL_ERR_INTERNAL;
        }
    } else {
        return KESTREL_ERR_INTERNAL;
    }
    out->values = weight->values;
    out->qdata = static_cast<const uint8_t*>(weight->qdata);
    out->scales = weight->scales;
    out->kind = kind;
    out->group_size = weight->group_size;
    out->rows = weight->rows;
    out->cols = weight->cols;
    out->global_scale = weight->global_scale;
    return KESTREL_OK;
}

bool overlaps(const ViewRef& a, const ViewRef& b) {
    const uint64_t sa = dtype_size_or_zero(a.dtype);
    const uint64_t sb = dtype_size_or_zero(b.dtype);
    if (sa == 0 || sb == 0) {
        return true;
    }
    uint64_t ba = 0;
    uint64_t bb = 0;
    if (checked_mul_u64(a.numel, sa, &ba) != KESTREL_OK ||
        checked_mul_u64(b.numel, sb, &bb) != KESTREL_OK) {
        return true;
    }
    if (ba == 0 || bb == 0) {
        return false;
    }
    const auto start_a = reinterpret_cast<uintptr_t>(a.data);
    const auto start_b = reinterpret_cast<uintptr_t>(b.data);
    if (ba > std::numeric_limits<uintptr_t>::max() - start_a ||
        bb > std::numeric_limits<uintptr_t>::max() - start_b) {
        return true;
    }
    const uintptr_t end_a = start_a + static_cast<uintptr_t>(ba);
    const uintptr_t end_b = start_b + static_cast<uintptr_t>(bb);
    return start_a < end_b && start_b < end_a;
}

KestrelStatus expect_shape(const ViewRef& view,
                          const std::vector<uint64_t>& expected) {
    if (view.rank != expected.size()) {
        return KESTREL_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (view.shape[i] != expected[i]) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    return KESTREL_OK;
}

KestrelStatus expect_weight_shape(const WeightRef& weight,
                                 uint64_t rows,
                                 uint64_t cols) {
    return (weight.rows == rows && weight.cols == cols) ? KESTREL_OK
                                                         : KESTREL_ERR_INVALID_ARG;
}

KestrelStatus expect_weight_shape(const KestrelPreparedWeight* weight,
                                 uint64_t rows,
                                 uint64_t cols) {
    if (!validate_magic(weight, kMagicWeight)) {
        return KESTREL_ERR_INVALID_ARG;
    }
    return (weight->rows == rows && weight->cols == cols) ? KESTREL_OK
                                                          : KESTREL_ERR_INVALID_ARG;
}

}  // namespace kestrel_nvidia
