#ifndef KESTREL_NVIDIA_VALIDATION_H
#define KESTREL_NVIDIA_VALIDATION_H

#include "types.h"

#include <array>
#include <cstdint>
#include <vector>

namespace kestrel_nvidia {

constexpr size_t kMaxRank = KESTREL_MAX_TENSOR_RANK;

struct ViewRef {
    uint8_t* data = nullptr;
    uint32_t dtype = KESTREL_DTYPE_UNKNOWN;
    size_t rank = 0;
    std::array<uint64_t, kMaxRank> shape{};
    uint64_t numel = 0;

    bool present() const { return data != nullptr; }
    const uint64_t* shape_ptr() const { return shape.data(); }
};

struct OptionalView {
    bool has_value = false;
    ViewRef view;
};

struct WeightRef {
    const float* values = nullptr;
    const uint8_t* qdata = nullptr;
    const uint16_t* scales = nullptr;
    uint32_t kind = KESTREL_QUANT_NONE;
    uint32_t group_size = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
    float global_scale = 0.0f;
};

inline WeightDesc weight_desc_from_ref(const WeightRef& ref) {
    WeightDesc desc{};
    desc.values = ref.values;
    desc.qdata = ref.qdata;
    desc.scales = ref.scales;
    desc.kind = ref.kind;
    desc.group_size = ref.group_size;
    desc.global_scale = ref.global_scale;
    return desc;
}

uint64_t dtype_size_or_zero(uint32_t dtype);
bool is_float_dtype(uint32_t dtype);
KestrelStatus require_float_dtype(const ViewRef& view);
KestrelStatus require_dtype(const ViewRef& view, uint32_t dtype);

KestrelStatus parse_view(const KestrelContext* context,
                        const KestrelTensorView& raw,
                        OptionalView* out);
KestrelStatus parse_optional_view(const KestrelContext* context,
                                 const KestrelTensorView& raw,
                                 OptionalView* out);
KestrelStatus parse_required_view(const KestrelContext* context,
                                 const KestrelTensorView& raw,
                                 ViewRef* out);
KestrelStatus parse_weight_ref(const KestrelContext* context,
                              KestrelPreparedWeight* weight,
                              WeightRef* out);

bool overlaps(const ViewRef& a, const ViewRef& b);

KestrelStatus expect_shape(const ViewRef& view,
                          const std::vector<uint64_t>& expected);
KestrelStatus expect_weight_shape(const WeightRef& weight,
                                 uint64_t rows,
                                 uint64_t cols);
KestrelStatus expect_weight_shape(const KestrelPreparedWeight* weight,
                                 uint64_t rows,
                                 uint64_t cols);

template <size_t N>
KestrelStatus expect_shape_n(const ViewRef& view,
                            const std::array<uint64_t, N>& expected) {
    if (view.rank != N) {
        return KESTREL_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < N; ++i) {
        if (view.shape[i] != expected[i]) {
            return KESTREL_ERR_INVALID_ARG;
        }
    }
    return KESTREL_OK;
}

KestrelStatus checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out);
KestrelStatus to_usize_u64(uint64_t value, uint64_t* out);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_VALIDATION_H */
