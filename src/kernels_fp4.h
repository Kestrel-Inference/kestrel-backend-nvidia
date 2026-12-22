#ifndef KESTREL_NVIDIA_KERNELS_FP4_H
#define KESTREL_NVIDIA_KERNELS_FP4_H

#include "types.h"

#include <cstdint>

namespace kestrel_nvidia {

/* Block-scaled NVFP4 (W4A4) prompt prefill kernels for Blackwell consumer
 * GPUs (sm_120a). The MMA path requires CUDA 13.5 / PTX 8.8+ and an
 * architecture-specific compile target such as
 *   -gencode arch=compute_120a,code=sm_120a
 * (build.sh emits this form when KESTREL_NVIDIA_ARCH=sm_120a).
 *
 * Activation layout produced by launch_fp4_quantize_activations:
 *   codes:  uint8_t [rows, cols/2] row-major E2M1 nibbles (low nibble = even
 *           column, high nibble = odd column).
 *   scales: uint8_t [rows, cols/16] row-major UE4M3 group-16 scales.
 *   global: float   [rows] positive per-row effective global scale.
 *   The dequantized activation is codes * scales * global[row].
 *
 * Weight layout is the existing canonical NVFP4 layout in WeightDesc:
 *   qdata: uint8_t [n, k/2] row-major nibbles (logical n rows, k columns).
 *   scales: uint8_t [n, k/16] row-major UE4M3 group scales.
 *   global_scale: scalar effective global weight scale.
 * The weight is multiplied by global_scale in the epilogue; the activation
 * row global scale is applied in the epilogue as well.
 *
 * All block-scaled MMA kernels require k % 128 == 0. Activation code and
 * scale buffers passed to the GEMM kernels must be 16-byte and 8-byte aligned
 * respectively; weight qdata/scales follow the same alignment requirements
 * (canonical NVFP4 sizes satisfy them when the base pointers are aligned).
 * Matrices whose cols are only divisible by 16 can still use the standalone
 * quantizer, but the MMA kernels require k % 128 == 0 (and the mid layout
 * row stride max_intermediate % 128 == 0). */

constexpr uint64_t kFp4GroupSize = 16;

/* True when this build's selected cubin has the architecture-specific
 * block-scaled MMA path for the current device. Must be called on the host
 * before any FP4 launch; graph-capture safe (uses cached device attributes,
 * no synchronization). This lets ops select the existing BF16 path when a
 * multi-arch build runs on sm_86/sm_120 (non-a), where the FP4 kernels are
 * compiled as no-ops. */
inline bool fp4_mma_available() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_value = false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (device == cached_device) {
        return cached_value;
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                               device) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    bool supported = false;
    const char* cursor = kPluginArch;
    while (cursor != nullptr && *cursor != '\0') {
        while (*cursor == ',' || *cursor == ' ' || *cursor == '\t') {
            ++cursor;
        }
        const char* begin = cursor;
        while (*cursor != '\0' && *cursor != ',' && *cursor != ' ' &&
               *cursor != '\t') {
            ++cursor;
        }
        const size_t len = static_cast<size_t>(cursor - begin);
        const bool is_120a =
            (len == 7 && (strncmp(begin, "sm_120a", 7) == 0 ||
                          strncmp(begin, "sm_120f", 7) == 0));
        const bool is_121a =
            (len == 7 && (strncmp(begin, "sm_121a", 7) == 0 ||
                          strncmp(begin, "sm_121f", 7) == 0));
        if ((is_120a && major == 12 && minor == 0) ||
            (is_121a && major == 12 && minor == 1)) {
            supported = true;
            break;
        }
    }
    cached_device = device;
    cached_value = supported;
    return cached_value;
}

inline uint64_t fp4_codes_bytes(uint64_t rows, uint64_t cols) {
    return rows * (cols / 2);
}
inline uint64_t fp4_scales_bytes(uint64_t rows, uint64_t cols) {
    return rows * (cols / 16);
}
inline uint64_t fp4_global_scales_bytes(uint64_t rows) {
    return rows * sizeof(float);
}

/* Quantizes a contiguous row-major matrix [rows, cols] into NVFP4 activation
 * buffers. cols must be positive and divisible by 16. Supports
 * KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16 and KESTREL_DTYPE_F32. Non-finite
 * values are treated as zero. The per-row global scale is deterministic
 * (row_amax / (6 * 256), or 1 for an all-zero row), keeping group scales in
 * the normal UE4M3 range while preserving headroom for smaller groups. */
KestrelStatus launch_fp4_quantize_activations(
    const void* input, uint32_t dtype, void* codes, void* scales,
    float* row_global_scales, uint64_t rows, uint64_t cols,
    cudaStream_t stream);

/* Generic contiguous FP4 GEMM: out[m, n] = sum_k A[m, k] * W[n, k].
 * weight.kind must be KESTREL_QUANT_NVFP4 and k % 128 == 0. out_dtype may be
 * KESTREL_DTYPE_F32, KESTREL_DTYPE_F16 or KESTREL_DTYPE_BF16. No bias /
 * alpha / beta; A global row scale and weight global scale are applied in
 * the epilogue. */
KestrelStatus launch_fp4_gemm(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, WeightDesc weight, void* out,
    uint32_t out_dtype, uint64_t m, uint64_t n, uint64_t k,
    cudaStream_t stream);

/* Fused contiguous gate_up for Qwen4 experts: weight holds gate rows
 * [0, intermediate) and up rows [intermediate, 2*intermediate). Writes
 * mid[m, i] = silu(gate) * up in FP32 for i in [0, intermediate). */
KestrelStatus launch_fp4_gate_up(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, WeightDesc weight, float* mid,
    uint64_t m, uint64_t intermediate, uint64_t k, cudaStream_t stream);

/* Expert-grouped FP4 MoE gate_up. `assignments[begin..end)` are
 * key = token * slots + rank (matching moe_cached_group_scatter_kernel).
 * `offsets` has num_experts + has_shared + 1 entries. a_codes/a_scales/
 * a_row_global_scales describe the hidden chunk quantized as [tokens,
 * hidden_size]; the kernel gathers row key / slots. For each routed group it
 * reads pool slot expert_slots[group] (UINT32_MAX or out-of-range slots are
 * skipped). When has_shared != 0, group num_experts uses shared_gate_up,
 * which must also be canonical NVFP4; pass has_shared = 0 if the shared
 * expert is not NVFP4 and let the caller handle it with the old path.
 * The Qwen4 integration plan keeps shared W4 experts on the existing path
 * (has_shared = 0) and only routes grouped NVFP4 experts through these
 * kernels. Launch functions return KESTREL_ERR_UNSUPPORTED when
 * fp4_mma_available() is false, so callers can fall back safely.
 * Writes mid[key * max_intermediate + channel] = silu(gate) * up. */
KestrelStatus launch_fp4_moe_gate_up_grouped(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_gate_up, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, float* mid, cudaStream_t stream);

/* Expert-grouped FP4 MoE down. a_codes/a_scales/a_row_global_scales describe
 * the mid workspace quantized as [tokens * slots, max_intermediate] rows
 * (row index = key). For routed groups the logical K is intermediate, for the
 * shared group it is shared_intermediate (must be <= max_intermediate).
 * Writes partial[key * hidden_size + d] as FP32, matching the existing
 * moe_cached_down_grouped_* output layout. shared_down must be NVFP4 when
 * has_shared != 0. */
KestrelStatus launch_fp4_moe_down_grouped(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_down, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, float* partial, cudaStream_t stream);

/* Fused-mid variant of launch_fp4_moe_down_grouped that stores per-key
 * partials as IEEE half (__half) instead of float, halving the workspace and
 * combine traffic. The partial buffer must be 2-byte aligned and has the same
 * [tokens * slots, hidden_size] element layout. */
KestrelStatus launch_fp4_moe_down_grouped_half(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_down, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, void* partial, cudaStream_t stream);

/* Hidden-column slice variant of launch_fp4_moe_down_grouped_half. The
 * weight rows [n_begin, n_begin + hidden_size) are read from each expert's
 * down matrix (hidden_size is the slice width, for example hidden/4), and
 * partials are stored with row stride hidden_size at [keys, hidden_size]. */
KestrelStatus launch_fp4_moe_down_grouped_half_slice(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_down, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, void* partial, uint64_t n_begin,
    cudaStream_t stream);

/* Transient scratch layout for one grouped prompt chunk: quantized hidden
 * activations plus quantized mid rows (key = token * slots + rank). Codes are
 * 16-byte aligned and scales/globals are 8-byte aligned. */
struct Fp4MoeScratchLayout {
    uint8_t* hidden_codes;
    uint8_t* hidden_scales;
    float* hidden_globals;
    uint8_t* mid_codes;
    uint8_t* mid_scales;
    float* mid_globals;
};

inline uint64_t fp4_align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

inline uint64_t fp4_moe_scratch_bytes(uint64_t tokens, uint64_t slots,
                                      uint64_t hidden,
                                      uint64_t max_intermediate) {
    const uint64_t hidden_rows = tokens;
    const uint64_t mid_rows = tokens * slots;
    uint64_t offset = 0;
    offset = fp4_align_up(offset, 16) +
             fp4_codes_bytes(hidden_rows, hidden);
    offset = fp4_align_up(offset, 8) +
             fp4_scales_bytes(hidden_rows, hidden);
    offset = fp4_align_up(offset, 8) +
             fp4_global_scales_bytes(hidden_rows);
    offset = fp4_align_up(offset, 16) +
             fp4_codes_bytes(mid_rows, max_intermediate);
    offset = fp4_align_up(offset, 8) +
             fp4_scales_bytes(mid_rows, max_intermediate);
    offset = fp4_align_up(offset, 8) +
             fp4_global_scales_bytes(mid_rows);
    return fp4_align_up(offset, 16);
}

inline Fp4MoeScratchLayout fp4_moe_scratch_layout(
    void* base, uint64_t tokens, uint64_t slots, uint64_t hidden,
    uint64_t max_intermediate) {
    uint8_t* p = static_cast<uint8_t*>(base);
    Fp4MoeScratchLayout layout{};
    uint64_t offset = 0;
    offset = fp4_align_up(offset, 16);
    layout.hidden_codes = p + offset;
    offset += fp4_codes_bytes(tokens, hidden);
    offset = fp4_align_up(offset, 8);
    layout.hidden_scales = p + offset;
    offset += fp4_scales_bytes(tokens, hidden);
    offset = fp4_align_up(offset, 8);
    layout.hidden_globals = reinterpret_cast<float*>(p + offset);
    offset += fp4_global_scales_bytes(tokens);
    offset = fp4_align_up(offset, 16);
    layout.mid_codes = p + offset;
    offset += fp4_codes_bytes(tokens * slots, max_intermediate);
    offset = fp4_align_up(offset, 8);
    layout.mid_scales = p + offset;
    offset += fp4_scales_bytes(tokens * slots, max_intermediate);
    offset = fp4_align_up(offset, 8);
    layout.mid_globals = reinterpret_cast<float*>(p + offset);
    return layout;
}

/* Expert-grouped FP4 MoE gate_up that fuses NVFP4 quantization of the mid
 * activations into the epilogue. Instead of writing FP32 mid rows it writes
 * E2M1 codes plus per-group-moment BF16-free float group maxima (16-column
 * groups). `mid_group_max[key * (max_intermediate / 16) + group]` holds the
 * positive group maximum and `mid_codes` holds packed E2M1 nibbles
 * [key, max_intermediate / 2]. A following finalize pass
 * (launch_fp4_moe_mid_finalize) converts group maxima into the canonical
 * E4M3 scale bytes and per-row global scales consumed by
 * launch_fp4_moe_down_grouped. Routed groups use `intermediate` output
 * columns. When `has_shared != 0`, group `num_experts` uses canonical NVFP4
 * `shared_gate_up` rows [0, shared_intermediate) gate and
 * [shared_intermediate, 2*shared_intermediate) up, with assignment keys
 * token * slots + top_k, and quantizes `shared_intermediate` columns; pass
 * has_shared = 0 if the shared expert is not NVFP4 and let the caller handle
 * it on the W4 path. Shared rows are finalized with shared_intermediate
 * groups by launch_fp4_moe_mid_finalize. */
KestrelStatus launch_fp4_moe_gate_up_grouped_quant(
    const void* a_codes, const void* a_scales,
    const float* a_row_global_scales, ExpertPoolKernelDesc pool,
    const uint32_t* expert_slots, const uint32_t* assignments,
    const uint32_t* offsets, WeightDesc shared_gate_up, int has_shared,
    uint64_t tokens, uint64_t num_experts, uint64_t top_k, uint64_t slots,
    uint64_t intermediate, uint64_t shared_intermediate, uint64_t hidden_size,
    uint64_t max_intermediate, uint8_t* mid_codes, float* mid_group_max,
    cudaStream_t stream);

/* Finalizes fused mid quantization: reads `group_max` [tokens * slots,
 * max_intermediate / 16] and writes `mid_scales` [rows, groups] (UE4M3 bytes)
 * and `mid_globals` [rows]. Routed rows aggregate `max_intermediate / 16`
 * groups. When `has_shared != 0`, rows whose slot rank equals `top_k` are
 * treated as shared-expert rows and aggregate only the first
 * `shared_intermediate / 16` groups; with `has_shared == 0`, rows whose slot
 * rank >= top_k are skipped when `slots != top_k` (legacy behaviour). The
 * global scale formula and E4M3 rounding match
 * launch_fp4_quantize_activations. */
KestrelStatus launch_fp4_moe_mid_finalize(
    const float* group_max, uint8_t* mid_scales, float* mid_globals,
    uint64_t tokens, uint64_t slots, uint64_t top_k,
    uint64_t shared_intermediate, uint64_t max_intermediate, int has_shared,
    cudaStream_t stream);

/* Transient scratch layout for the fused-mid grouped prompt path. The mid
 * buffers are sized for every slot (routed and shared) of each token; codes
 * are 16-byte aligned and scales/globals are 8-byte aligned. */
struct Fp4MoeFusedScratchLayout {
    uint8_t* hidden_codes;
    uint8_t* hidden_scales;
    float* hidden_globals;
    uint8_t* mid_codes;
    uint8_t* mid_scales;
    float* mid_globals;
    float* mid_group_max;
};

inline uint64_t fp4_moe_fused_scratch_bytes(uint64_t tokens, uint64_t slots,
                                            uint64_t hidden,
                                            uint64_t max_intermediate) {
    const uint64_t mid_rows = tokens * slots;
    const uint64_t groups = max_intermediate / kFp4GroupSize;
    uint64_t offset = 0;
    offset = fp4_align_up(offset, 16) +
             fp4_codes_bytes(tokens, hidden);
    offset = fp4_align_up(offset, 8) +
             fp4_scales_bytes(tokens, hidden);
    offset = fp4_align_up(offset, 8) +
             fp4_global_scales_bytes(tokens);
    offset = fp4_align_up(offset, 16) +
             fp4_codes_bytes(mid_rows, max_intermediate);
    offset = fp4_align_up(offset, 8) +
             fp4_scales_bytes(mid_rows, max_intermediate);
    offset = fp4_align_up(offset, 8) +
             fp4_global_scales_bytes(mid_rows);
    offset = fp4_align_up(offset, 16) +
             mid_rows * groups * sizeof(float);
    return fp4_align_up(offset, 16);
}

inline Fp4MoeFusedScratchLayout fp4_moe_fused_scratch_layout(
    void* base, uint64_t tokens, uint64_t slots, uint64_t hidden,
    uint64_t max_intermediate) {
    uint8_t* p = static_cast<uint8_t*>(base);
    Fp4MoeFusedScratchLayout layout{};
    const uint64_t mid_rows = tokens * slots;
    const uint64_t groups = max_intermediate / kFp4GroupSize;
    uint64_t offset = 0;
    offset = fp4_align_up(offset, 16);
    layout.hidden_codes = p + offset;
    offset += fp4_codes_bytes(tokens, hidden);
    offset = fp4_align_up(offset, 8);
    layout.hidden_scales = p + offset;
    offset += fp4_scales_bytes(tokens, hidden);
    offset = fp4_align_up(offset, 8);
    layout.hidden_globals = reinterpret_cast<float*>(p + offset);
    offset += fp4_global_scales_bytes(tokens);
    offset = fp4_align_up(offset, 16);
    layout.mid_codes = p + offset;
    offset += fp4_codes_bytes(mid_rows, max_intermediate);
    offset = fp4_align_up(offset, 8);
    layout.mid_scales = p + offset;
    offset += fp4_scales_bytes(mid_rows, max_intermediate);
    offset = fp4_align_up(offset, 8);
    layout.mid_globals = reinterpret_cast<float*>(p + offset);
    offset += fp4_global_scales_bytes(mid_rows);
    offset = fp4_align_up(offset, 16);
    layout.mid_group_max = reinterpret_cast<float*>(p + offset);
    offset += mid_rows * groups * sizeof(float);
    (void)offset;
    return layout;
}

}  // namespace kestrel_nvidia

#endif  // KESTREL_NVIDIA_KERNELS_FP4_H
