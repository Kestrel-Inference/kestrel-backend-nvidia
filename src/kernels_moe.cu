#include "kernels.h"

#include "kernels_common.cuh"
#include "kernels_fp4.h"
#include "nvfp4_mma.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace kestrel_nvidia {

namespace {

KestrelStatus validate_moe_weight_desc(const WeightDesc& weight,
                                      uint64_t cols) {
    switch (weight.kind) {
        case KESTREL_QUANT_NONE:
            return (cols == 0 || weight.values != nullptr) ? KESTREL_OK
                                                           : KESTREL_ERR_INTERNAL;
        case KESTREL_QUANT_BLOCK_SCALED:
            if ((cols % 32) != 0 || weight.qdata == nullptr ||
                weight.scales == nullptr) {
                return KESTREL_ERR_INTERNAL;
            }
            return KESTREL_OK;
        case KESTREL_QUANT_PER_CHANNEL:
            if (weight.qdata == nullptr || weight.scales == nullptr) {
                return KESTREL_ERR_INTERNAL;
            }
            return KESTREL_OK;
        case KESTREL_QUANT_NVFP4:
            if (cols == 0 || (cols % 16) != 0 || weight.qdata == nullptr ||
                weight.scales == nullptr ||
                !std::isfinite(weight.global_scale) ||
                weight.global_scale <= 0.0f) {
                return KESTREL_ERR_INTERNAL;
            }
            return KESTREL_OK;
        default: {
            uint32_t elements = 0;
            uint32_t bytes = 0;
            if (!native_quant_block_info(weight.kind, &elements, &bytes)) {
                return KESTREL_ERR_INTERNAL;
            }
            if (cols == 0 || (cols % elements) != 0 ||
                weight.qdata == nullptr || weight.scales != nullptr) {
                return KESTREL_ERR_INTERNAL;
            }
            return KESTREL_OK;
        }
    }
}

KestrelStatus validate_moe_pool_desc(const ExpertPoolKernelDesc& pool) {
    const bool zero_slots = pool.max_slots == 0;
    uint32_t block_elements = 0;
    if (native_quant_block_info(pool.quant_kind, &block_elements, nullptr)) {
        return (pool.group_size == block_elements && pool.gate_up_scales == nullptr &&
                pool.down_scales == nullptr)
                   ? KESTREL_OK
                   : KESTREL_ERR_INTERNAL;
    }
    if (pool.quant_kind == KESTREL_QUANT_BLOCK_SCALED) {
        return (pool.group_size == 32 &&
                (zero_slots || (pool.gate_up_scales != nullptr &&
                                pool.down_scales != nullptr)))
                   ? KESTREL_OK
                   : KESTREL_ERR_INTERNAL;
    }
    if (pool.quant_kind == KESTREL_QUANT_PER_CHANNEL) {
        return (pool.group_size == 0 &&
                (zero_slots || (pool.gate_up_scales != nullptr &&
                                pool.down_scales != nullptr)))
                   ? KESTREL_OK
                   : KESTREL_ERR_INTERNAL;
    }
    if (pool.quant_kind == KESTREL_QUANT_NVFP4) {
        if (pool.group_size != 16) {
            return KESTREL_ERR_INTERNAL;
        }
        if (!zero_slots &&
            (pool.gate_up_scales == nullptr ||
             pool.down_scales == nullptr)) {
            return KESTREL_ERR_INTERNAL;
        }
        if (pool.max_slots > 0 &&
            (pool.gate_up_global_scales == nullptr ||
             pool.down_global_scales == nullptr)) {
            return KESTREL_ERR_INTERNAL;
        }
        return KESTREL_OK;
    }
    return KESTREL_ERR_INTERNAL;
}

/* Loads one NVFP4 scale group (16 weights) of `row` and its E4M3 scale.
 * The returned values are unscaled; multiply by `scale` and the tensor-wide
 * `weight.global_scale` in the caller. */
__device__ __forceinline__ void load_nvfp4_group16(const WeightDesc& weight,
                                                   uint64_t row,
                                                   uint64_t group,
                                                   uint64_t cols,
                                                   float q[16],
                                                   float& scale) {
    const uint8_t* codes =
        weight.qdata + row * (cols >> 1) + group * 8;
    uint32_t lo = 0;
    uint32_t hi = 0;
    memcpy(&lo, codes, sizeof(lo));
    memcpy(&hi, codes + 4, sizeof(hi));
    native_e2m1_quad(lo & 0xFFFFu, q);
    native_e2m1_quad(lo >> 16, q + 4);
    native_e2m1_quad(hi & 0xFFFFu, q + 8);
    native_e2m1_quad(hi >> 16, q + 12);
    const uint8_t* scales =
        reinterpret_cast<const uint8_t*>(weight.scales) +
        row * (cols >> 4) + group;
    scale = native_decode_e4m3(*scales);
}

__device__ __forceinline__ void init_e2m1_lut(float* lut, unsigned tid) {
    if (tid < 16u) {
        const unsigned mag_idx = tid & 7u;
        float mag = 0.0f;
        if (mag_idx == 1u) mag = 0.5f;
        else if (mag_idx == 2u) mag = 1.0f;
        else if (mag_idx == 3u) mag = 1.5f;
        else if (mag_idx == 4u) mag = 2.0f;
        else if (mag_idx == 5u) mag = 3.0f;
        else if (mag_idx == 6u) mag = 4.0f;
        else if (mag_idx == 7u) mag = 6.0f;
        lut[tid] = (tid & 8u) != 0 ? -mag : mag;
    }
}

__device__ __forceinline__ void e2m1_quad_dot_lut(uint32_t quad,
                                                  const float* lut,
                                                  const float* xs,
                                                  float scale,
                                                  float acc[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = fmaf(lut[(quad >> (i * 4)) & 0x0Fu] * scale, xs[i], acc[i]);
    }
}

/* Cooperative warp dot for a pair of rows (gate and up) over the same
 * activation vector, loading the activation bytes once per group/chunk. */
template <typename T>
__device__ __forceinline__ void warp_dot_gate_up(
    const WeightDesc& weight,
    uint64_t gate_row,
    uint64_t up_row,
    uint64_t cols,
    const T* __restrict__ x,
    unsigned lane,
    const float* e2m1_lut,
    float* out_gate,
    float* out_up) {
    float gate = 0.0f;
    float up = 0.0f;
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = cols >> 5;
        const uint8_t* gate_bytes =
            weight.qdata + gate_row * (cols >> 1);
        const uint8_t* up_bytes = weight.qdata + up_row * (cols >> 1);
        const uint16_t* gate_scales = weight.scales + gate_row * groups;
        const uint16_t* up_scales = weight.scales + up_row * groups;
        const bool w_aligned =
            ((reinterpret_cast<uintptr_t>(gate_bytes) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(up_bytes) & 15u) == 0);
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        for (uint64_t group = lane; group < groups; group += 32) {
            const uint4 packed_gate =
                load_uint4_safe(gate_bytes + (group << 4), w_aligned);
            const uint4 packed_up =
                load_uint4_safe(up_bytes + (group << 4), w_aligned);
            const float sg = f16_bits_to_f32(gate_scales[group]);
            const float su = f16_bits_to_f32(up_scales[group]);
            float xs[32];
            const uint64_t base_col = group << 5;
            load_x16_values(x + base_col, x_aligned, xs);
            load_x16_values(x + base_col + 16, x_aligned, xs + 16);
            gate += dot_int4_group32(packed_gate, xs) * sg;
            up += dot_int4_group32(packed_up, xs) * su;
        }
    } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* gate_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + gate_row * cols;
        const int8_t* up_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + up_row * cols;
        const float gate_scale = f16_bits_to_f32(weight.scales[gate_row]);
        const float up_scale = f16_bits_to_f32(weight.scales[up_row]);
        const bool w_aligned =
            ((reinterpret_cast<uintptr_t>(gate_data) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(up_data) & 15u) == 0);
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        const uint64_t chunks = cols >> 4;
        for (uint64_t chunk = lane; chunk < chunks; chunk += 32) {
            const uint64_t col = chunk << 4;
            float xf[16];
            float gwf[16];
            float uwf[16];
            load_x16_values(x + col, x_aligned, xf);
            unpack_int8_16(gate_data + col, w_aligned, gwf);
            unpack_int8_16(up_data + col, w_aligned, uwf);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                gate = fmaf(gwf[i], xf[i], gate);
                up = fmaf(uwf[i], xf[i], up);
            }
        }
        for (uint64_t col = (chunks << 4) + lane; col < cols; col += 32) {
            const float xv = to_float(x[col]);
            gate = fmaf(static_cast<float>(gate_data[col]), xv, gate);
            up = fmaf(static_cast<float>(up_data[col]), xv, up);
        }
        gate = warp_reduce_sum(gate) * gate_scale;
        up = warp_reduce_sum(up) * up_scale;
        *out_gate = gate;
        *out_up = up;
        return;
    } else if (weight.kind == KESTREL_QUANT_NVFP4) {
        const uint64_t groups = cols >> 4;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        const uint64_t row_bytes = cols >> 1;
        const uint8_t* gate_codes = weight.qdata + gate_row * row_bytes;
        const uint8_t* up_codes = weight.qdata + up_row * row_bytes;
        const auto* scale_bytes =
            reinterpret_cast<const uint8_t*>(weight.scales);
        const uint8_t* gate_scales = scale_bytes + gate_row * groups;
        const uint8_t* up_scales = scale_bytes + up_row * groups;
        const float global_scale = weight.global_scale;
        float parts_gate[4] = {};
        float parts_up[4] = {};
        for (uint64_t group = lane; group < groups; group += 32) {
            uint32_t glo = 0;
            uint32_t ghi = 0;
            uint32_t ulo = 0;
            uint32_t uhi = 0;
            memcpy(&glo, gate_codes + (group << 3), sizeof(glo));
            memcpy(&ghi, gate_codes + (group << 3) + 4, sizeof(ghi));
            memcpy(&ulo, up_codes + (group << 3), sizeof(ulo));
            memcpy(&uhi, up_codes + (group << 3) + 4, sizeof(uhi));
            const float gs =
                native_decode_e4m3(gate_scales[group]) * global_scale;
            const float us =
                native_decode_e4m3(up_scales[group]) * global_scale;
            float xs[16];
            load_x16_values(x + (group << 4), x_aligned, xs);
            e2m1_quad_dot_lut(glo & 0xFFFFu, e2m1_lut, xs, gs, parts_gate);
            e2m1_quad_dot_lut(glo >> 16, e2m1_lut, xs + 4, gs, parts_gate);
            e2m1_quad_dot_lut(ghi & 0xFFFFu, e2m1_lut, xs + 8, gs, parts_gate);
            e2m1_quad_dot_lut(ghi >> 16, e2m1_lut, xs + 12, gs, parts_gate);
            e2m1_quad_dot_lut(ulo & 0xFFFFu, e2m1_lut, xs, us, parts_up);
            e2m1_quad_dot_lut(ulo >> 16, e2m1_lut, xs + 4, us, parts_up);
            e2m1_quad_dot_lut(uhi & 0xFFFFu, e2m1_lut, xs + 8, us, parts_up);
            e2m1_quad_dot_lut(uhi >> 16, e2m1_lut, xs + 12, us, parts_up);
        }
        gate = (parts_gate[0] + parts_gate[2]) +
               (parts_gate[1] + parts_gate[3]);
        up = (parts_up[0] + parts_up[2]) +
               (parts_up[1] + parts_up[3]);
    } else if (native_device_is_weight_codec(weight.kind)) {
        for (uint64_t col = lane; col < cols; col += 32) {
            const float xv = to_float(x[col]);
            gate = fmaf(native_weight_at(weight, gate_row, col, cols), xv,
                        gate);
            up = fmaf(native_weight_at(weight, up_row, col, cols), xv, up);
        }
    } else {
        const float* gate_row_values = weight.values + gate_row * cols;
        const float* up_row_values = weight.values + up_row * cols;
        for (uint64_t col = lane; col < cols; col += 32) {
            const float xv = to_float(x[col]);
            gate = fmaf(gate_row_values[col], xv, gate);
            up = fmaf(up_row_values[col], xv, up);
        }
    }
    *out_gate = warp_reduce_sum(gate);
    *out_up = warp_reduce_sum(up);
}

__device__ __forceinline__ float half_warp_reduce_sum(float value) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned mask =
        (lane & 16u) != 0 ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(mask, value, offset);
    }
    return value;
}

/* Half-warp (16 lane) dot: two output rows share one warp so small-width
 * quantized down projections keep all lanes busy. */
template <typename XT>
__device__ __forceinline__ float halfwarp_dot_weight_row(
    const WeightDesc& weight,
    uint64_t row,
    uint64_t cols,
    const XT* __restrict__ x,
    unsigned sub_lane) {
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = cols >> 5;
        const uint8_t* row_bytes = weight.qdata + row * (cols >> 1);
        const uint16_t* row_scales = weight.scales + row * groups;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        float sum = 0.0f;
        for (uint64_t group = sub_lane; group < groups; group += 16) {
            const uint4 packed =
                load_uint4_safe(row_bytes + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            float xs[32];
            const uint64_t base_col = group << 5;
            load_x16_values(x + base_col, x_aligned, xs);
            load_x16_values(x + base_col + 16, x_aligned, xs + 16);
            sum += dot_int4_group32(packed, xs) * scale;
        }
        return half_warp_reduce_sum(sum);
    }
    if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + row * cols;
        const float scale = f16_bits_to_f32(weight.scales[row]);
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        const uint64_t chunks = cols >> 4;
        float sum = 0.0f;
        for (uint64_t chunk = sub_lane; chunk < chunks; chunk += 16) {
            const uint64_t col = chunk << 4;
            float wf[16];
            float xf[16];
            unpack_int8_16(row_data + col, w_aligned, wf);
            load_x16_values(x + col, x_aligned, xf);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sum = fmaf(wf[i], xf[i], sum);
            }
        }
        for (uint64_t col = (chunks << 4) + sub_lane; col < cols;
             col += 16) {
            sum = fmaf(static_cast<float>(row_data[col]), to_float(x[col]),
                       sum);
        }
        return half_warp_reduce_sum(sum) * scale;
    }
    if (weight.kind == KESTREL_QUANT_NVFP4) {
        const uint64_t groups = cols >> 4;
        const bool x_aligned =
            (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
        float parts[4] = {};
        for (uint64_t group = sub_lane; group < groups; group += 16) {
            float q[16];
            float scale = 0.0f;
            load_nvfp4_group16(weight, row, group, cols, q, scale);
            float xs[16];
            load_x16_values(x + (group << 4), x_aligned, xs);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                parts[i & 3] = fmaf(
                    (q[i] * scale) * weight.global_scale, xs[i],
                    parts[i & 3]);
            }
        }
        const float sum =
            (parts[0] + parts[2]) + (parts[1] + parts[3]);
        return half_warp_reduce_sum(sum);
    }
    if (native_device_is_weight_codec(weight.kind)) {
        float sum = 0.0f;
        for (uint64_t col = sub_lane; col < cols; col += 16) {
            sum = fmaf(native_weight_at(weight, row, col, cols),
                       to_float(x[col]), sum);
        }
        return half_warp_reduce_sum(sum);
    }
    const float* row_values = weight.values + row * cols;
    float sum = 0.0f;
    for (uint64_t col = sub_lane; col < cols; col += 16) {
        sum = fmaf(row_values[col], to_float(x[col]), sum);
    }
    return half_warp_reduce_sum(sum);
}

template <typename T>
__device__ __forceinline__ float halfwarp_dot_dense_row(
    const float* __restrict__ row,
    uint64_t cols,
    const T* __restrict__ x,
    unsigned sub_lane) {
    float sum = 0.0f;
    for (uint64_t col = sub_lane; col < cols; col += 16) {
        sum = fmaf(row[col], to_float(x[col]), sum);
    }
    return half_warp_reduce_sum(sum);
}

template <typename T>
__global__ void moe_route_kernel(const T* __restrict__ hidden,
                                 const float* __restrict__ router,
                                 float* __restrict__ probs,
                                 uint32_t* __restrict__ selected_idx,
                                 float* __restrict__ selected_prob,
                                 uint64_t tokens,
                                 uint64_t experts,
                                 uint64_t top_k,
                                 uint64_t hidden_size,
                                 int norm_topk) {
    const size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < static_cast<size_t>(tokens); row += grid_stride) {
        const T* x = hidden + row * static_cast<size_t>(hidden_size);
        float* row_probs = probs + row * static_cast<size_t>(experts);
        double max_logit = -INFINITY;
        for (uint64_t expert = 0; expert < experts; ++expert) {
            const float* weight =
                router + static_cast<size_t>(expert * hidden_size);
            double dot = 0.0;
            for (uint64_t h = 0; h < hidden_size; ++h) {
                dot += static_cast<double>(to_float(x[h])) *
                       static_cast<double>(weight[h]);
            }
            const float logit = static_cast<float>(dot);
            row_probs[expert] = logit;
            const double logit_f = static_cast<double>(logit);
            if (logit_f > max_logit) {
                max_logit = logit_f;
            }
        }
        double sum_exp = 0.0;
        for (uint64_t expert = 0; expert < experts; ++expert) {
            sum_exp += exp(static_cast<double>(row_probs[expert]) - max_logit);
        }
        for (uint64_t expert = 0; expert < experts; ++expert) {
            row_probs[expert] = static_cast<float>(
                exp(static_cast<double>(row_probs[expert]) - max_logit) /
                sum_exp);
        }
        uint32_t* row_idx =
            selected_idx + row * static_cast<size_t>(top_k);
        float* row_sel_prob =
            selected_prob + row * static_cast<size_t>(top_k);
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            int64_t best = -1;
            for (uint64_t expert = 0; expert < experts; ++expert) {
                bool already = false;
                for (uint64_t prev = 0; prev < rank; ++prev) {
                    if (row_idx[prev] == static_cast<uint32_t>(expert)) {
                        already = true;
                        break;
                    }
                }
                if (already) {
                    continue;
                }
                if (best < 0) {
                    best = static_cast<int64_t>(expert);
                    continue;
                }
                const float candidate = row_probs[expert];
                const float current = row_probs[best];
                if (candidate > current ||
                    (candidate == current &&
                     static_cast<uint64_t>(best) > expert)) {
                    best = static_cast<int64_t>(expert);
                }
            }
            if (best < 0) {
                best = 0;
            }
            row_idx[rank] = static_cast<uint32_t>(best);
            row_sel_prob[rank] = row_probs[best];
        }
        if (norm_topk != 0) {
            double sum = 0.0;
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                sum += static_cast<double>(row_sel_prob[rank]);
            }
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                row_sel_prob[rank] = static_cast<float>(
                    static_cast<double>(row_sel_prob[rank]) / sum);
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ float warp_dot_dense_row(
    const float* __restrict__ row,
    uint64_t cols,
    const T* __restrict__ x,
    unsigned lane) {
    float sum = 0.0f;
    for (uint64_t col = lane; col < cols; col += 32) {
        sum = fmaf(row[col], to_float(x[col]), sum);
    }
    return warp_reduce_sum(sum);
}

template <typename T>
__device__ __forceinline__ void warp_dot_dense_gate_up(
    const float* __restrict__ gate_row,
    const float* __restrict__ up_row,
    uint64_t cols,
    const T* __restrict__ x,
    unsigned lane,
    float* out_gate,
    float* out_up) {
    float gate = 0.0f;
    float up = 0.0f;
    for (uint64_t col = lane; col < cols; col += 32) {
        const float xv = to_float(x[col]);
        gate = fmaf(gate_row[col], xv, gate);
        up = fmaf(up_row[col], xv, up);
    }
    *out_gate = warp_reduce_sum(gate);
    *out_up = warp_reduce_sum(up);
}

template <typename T>
__global__ void moe_experts_kernel(const T* __restrict__ hidden,
                                   T* __restrict__ out,
                                   const uint64_t* __restrict__ gate_up_ptrs,
                                   const uint64_t* __restrict__ down_ptrs,
                                   const float* __restrict__ shared_gate_up,
                                   const float* __restrict__ shared_down,
                                   const float* __restrict__ shared_gate_weight,
                                   const uint32_t* __restrict__ selected_idx,
                                   const float* __restrict__ selected_prob,
                                   float* __restrict__ mid,
                                   float* __restrict__ acc,
                                   uint64_t tokens,
                                   uint64_t top_k,
                                   uint64_t intermediate,
                                   uint64_t shared_intermediate,
                                   uint64_t hidden_size,
                                   uint64_t max_intermediate) {
    const uint64_t token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = blockDim.x >> 5;
    __shared__ float shared_gate_scale;
    const T* x = hidden + token * hidden_size;
    float* token_mid = mid + token * max_intermediate;
    float* token_acc = acc + token * hidden_size;
    for (uint64_t d = tid; d < hidden_size; d += blockDim.x) {
        token_acc[d] = 0.0f;
    }
    for (uint64_t sel = 0; sel < top_k; ++sel) {
        const size_t sel_offset =
            static_cast<size_t>(token * top_k + sel);
        const uint32_t expert = selected_idx[sel_offset];
        const float probability = selected_prob[sel_offset];
        const float* gate_up = reinterpret_cast<const float*>(
            static_cast<uintptr_t>(gate_up_ptrs[expert]));
        const float* down = reinterpret_cast<const float*>(
            static_cast<uintptr_t>(down_ptrs[expert]));
        for (uint64_t i = warp; i < intermediate; i += warps) {
            const float* gate_row =
                gate_up + static_cast<size_t>(i * hidden_size);
            const float* up_row =
                gate_up +
                static_cast<size_t>((intermediate + i) * hidden_size);
            float gate = 0.0f;
            float up = 0.0f;
            warp_dot_dense_gate_up(gate_row, up_row, hidden_size, x, lane,
                                   &gate, &up);
            if (lane == 0) {
                token_mid[i] = silu_f32(gate) * up;
            }
        }
        __syncthreads();
        const uint64_t row_pairs = (hidden_size + 1) / 2;
        for (uint64_t pair = warp; pair < row_pairs; pair += warps) {
            const uint64_t d = pair * 2 + (lane >> 4);
            if (d < hidden_size) {
                const float* down_row =
                    down + static_cast<size_t>(d * intermediate);
                const float dot = halfwarp_dot_dense_row(
                    down_row, intermediate, token_mid, lane & 15u);
                if ((lane & 15u) == 0) {
                    token_acc[d] += probability * dot;
                }
            }
        }
        __syncthreads();
    }
    if (shared_gate_up != nullptr && shared_down != nullptr) {
        for (uint64_t i = warp; i < shared_intermediate; i += warps) {
            const float* gate_row =
                shared_gate_up + static_cast<size_t>(i * hidden_size);
            const float* up_row =
                shared_gate_up +
                static_cast<size_t>((shared_intermediate + i) * hidden_size);
            float gate = 0.0f;
            float up = 0.0f;
            warp_dot_dense_gate_up(gate_row, up_row, hidden_size, x, lane,
                                   &gate, &up);
            if (lane == 0) {
                token_mid[i] = silu_f32(gate) * up;
            }
        }
        float gate_scale = 1.0f;
        if (shared_gate_weight != nullptr) {
            if (warp == 0) {
                const float dot = warp_dot_dense_row(
                    shared_gate_weight, hidden_size, x, lane);
                if (lane == 0) {
                    shared_gate_scale = sigmoid_f32(dot);
                }
            }
            __syncthreads();
            gate_scale = shared_gate_scale;
        } else {
            __syncthreads();
        }
        const uint64_t shared_pairs = (hidden_size + 1) / 2;
        for (uint64_t pair = warp; pair < shared_pairs; pair += warps) {
            const uint64_t d = pair * 2 + (lane >> 4);
            if (d < hidden_size) {
                const float* down_row =
                    shared_down +
                    static_cast<size_t>(d * shared_intermediate);
                const float dot = halfwarp_dot_dense_row(
                    down_row, shared_intermediate, token_mid, lane & 15u);
                if ((lane & 15u) == 0) {
                    token_acc[d] += dot * gate_scale;
                }
            }
        }
        __syncthreads();
    }
    for (uint64_t d = tid; d < hidden_size; d += blockDim.x) {
        store_float(out + token * hidden_size + d, token_acc[d]);
    }
}

unsigned moe_warp_blocks(uint64_t total) {
    const uint64_t blocks = (total + 3) / 4;
    if (blocks == 0) {
        return 1;
    }
    if (blocks > 65535) {
        return 65535;
    }
    return static_cast<unsigned>(blocks);
}

/* SM-parallel dense-weight MoE path used for small token batches (decode),
 * matching the quantized parallel layout so every expert row is a warp. */
template <typename T>
__global__ void moe_experts_dense_gate_up_kernel(
    const T* __restrict__ hidden,
    const uint64_t* __restrict__ gate_up_ptrs,
    const float* __restrict__ shared_gate_up,
    int has_shared,
    const uint32_t* __restrict__ selected_idx,
    float* __restrict__ mid,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t routed_rows = top_k * intermediate;
    const uint64_t rows_per_token =
        routed_rows + (has_shared != 0 ? shared_intermediate : 0);
    if (rows_per_token == 0) {
        return;
    }
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t total = tokens * rows_per_token;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / rows_per_token;
        const uint64_t rem = work % rows_per_token;
        const T* x = hidden + token * hidden_size;
        uint64_t slot = 0;
        uint64_t row_index = 0;
        uint64_t stride = intermediate;
        const float* gate_up = nullptr;
        if (rem < routed_rows) {
            slot = rem / intermediate;
            row_index = rem % intermediate;
            const uint32_t expert = selected_idx[token * top_k + slot];
            gate_up = reinterpret_cast<const float*>(
                static_cast<uintptr_t>(gate_up_ptrs[expert]));
        } else {
            slot = top_k;
            row_index = rem - routed_rows;
            stride = shared_intermediate;
            gate_up = shared_gate_up;
        }
        const float* gate_row = gate_up + row_index * hidden_size;
        const float* up_row = gate_up + (stride + row_index) * hidden_size;
        float gate = 0.0f;
        float up = 0.0f;
        warp_dot_dense_gate_up(gate_row, up_row, hidden_size, x, lane, &gate,
                               &up);
        if (lane == 0) {
            mid[(token * slots + slot) * max_intermediate + row_index] =
                silu_f32(gate) * up;
        }
    }
}

template <typename T>
__global__ void moe_shared_gate_dense_kernel(
    const T* __restrict__ hidden,
    const float* __restrict__ shared_gate_weight,
    float* __restrict__ shared_scale,
    uint64_t tokens,
    uint64_t hidden_size) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint64_t token =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         token < tokens;
         token += static_cast<uint64_t>(gridDim.x) * warps) {
        const T* x = hidden + token * hidden_size;
        const float dot =
            warp_dot_dense_row(shared_gate_weight, hidden_size, x, lane);
        if (lane == 0) {
            shared_scale[token] = sigmoid_f32(dot);
        }
    }
}

__global__ void moe_experts_dense_down_kernel(
    const uint64_t* __restrict__ down_ptrs,
    const float* __restrict__ shared_down,
    int has_shared,
    const uint32_t* __restrict__ selected_idx,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sub_lane = lane & 15u;
    const unsigned half = lane >> 4;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t row_pairs = (hidden_size + 1) / 2;
    const uint64_t total = tokens * slots * row_pairs;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t pair = work % row_pairs;
        const uint64_t token_slot = work / row_pairs;
        const uint64_t slot = token_slot % slots;
        const uint64_t token = token_slot / slots;
        const float* down = nullptr;
        uint64_t width = intermediate;
        if (slot < top_k) {
            const uint32_t expert = selected_idx[token * top_k + slot];
            down = reinterpret_cast<const float*>(
                static_cast<uintptr_t>(down_ptrs[expert]));
        } else {
            down = shared_down;
            width = shared_intermediate;
        }
        const float* mid_row =
            mid + (token * slots + slot) * max_intermediate;
        const uint64_t d = pair * 2 + half;
        if (d < hidden_size) {
            const float* down_row = down + d * width;
            const float dot =
                halfwarp_dot_dense_row(down_row, width, mid_row, sub_lane);
            if (sub_lane == 0) {
                partial[(token * slots + slot) * hidden_size + d] = dot;
            }
        }
    }
}

template <typename T>
__global__ void moe_route_quant_logits_kernel(const T* __restrict__ hidden,
                                              WeightDesc router,
                                              float* __restrict__ probs,
                                              uint64_t tokens,
                                              uint64_t experts,
                                              uint64_t hidden_size) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = tokens * experts;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / experts;
        const uint64_t expert = work % experts;
        const T* x = hidden + token * hidden_size;
        const float dot =
            warp_dot_weight_row(router, expert, hidden_size, x, lane);
        if (lane == 0) {
            probs[work] = dot;
        }
    }
}

/* One warp per token: lanes cooperate over experts for softmax and each
 * top-k rank (descending score, lower id tie-break), keeping the exact rank
 * ordering of the scalar path. */
__global__ void moe_route_quant_select_kernel(float* __restrict__ probs,
                                              uint32_t* __restrict__ selected_idx,
                                              float* __restrict__ selected_prob,
                                              uint64_t tokens,
                                              uint64_t experts,
                                              uint64_t top_k,
                                              int norm_topk) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint64_t token =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         token < tokens;
         token += static_cast<uint64_t>(gridDim.x) * warps) {
        float* row_probs = probs + token * experts;
        float local_max = -INFINITY;
        for (uint64_t expert = lane; expert < experts; expert += 32) {
            local_max = fmaxf(local_max, row_probs[expert]);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(
                local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
        }
        float local_sum = 0.0f;
        for (uint64_t expert = lane; expert < experts; expert += 32) {
            const float value = expf(row_probs[expert] - local_max);
            row_probs[expert] = value;
            local_sum += value;
        }
        float sum_exp = local_sum;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_exp += __shfl_xor_sync(0xFFFFFFFFu, sum_exp, offset);
        }
        for (uint64_t expert = lane; expert < experts; expert += 32) {
            row_probs[expert] /= sum_exp;
        }
        __syncwarp();
        uint32_t* row_idx = selected_idx + token * top_k;
        float* row_sel_prob = selected_prob + token * top_k;
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            float best_score = -INFINITY;
            int best_id = -1;
            for (uint64_t expert = lane; expert < experts; expert += 32) {
                const float score = row_probs[expert];
                if (score == -INFINITY) {
                    continue;
                }
                if (best_id < 0 || score > best_score ||
                    (score == best_score &&
                     static_cast<uint64_t>(best_id) > expert)) {
                    best_score = score;
                    best_id = static_cast<int>(expert);
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other_score =
                    __shfl_xor_sync(0xFFFFFFFFu, best_score, offset);
                const int other_id =
                    __shfl_xor_sync(0xFFFFFFFFu, best_id, offset);
                if (other_id >= 0 &&
                    (best_id < 0 || other_score > best_score ||
                     (other_score == best_score && other_id < best_id))) {
                    best_score = other_score;
                    best_id = other_id;
                }
            }
            if (best_id < 0) {
                best_id = 0;
            }
            if (lane == 0) {
                row_idx[rank] = static_cast<uint32_t>(best_id);
                row_sel_prob[rank] = row_probs[best_id];
                row_probs[best_id] = -INFINITY;
            }
            __syncwarp();
        }
        if (norm_topk != 0 && lane == 0) {
            float sum = 0.0f;
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                sum += row_sel_prob[rank];
            }
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                row_sel_prob[rank] /= sum;
            }
        }
    }
}

__device__ __forceinline__ uint32_t moe_pack_f16x2(float a, float b) {
    const __half2 value = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&value);
}

__device__ __forceinline__ uint32_t moe_load_shared_f16x2(const __half* ptr) {
    return *reinterpret_cast<const uint32_t*>(ptr);
}

__device__ __forceinline__ void moe_mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Register-resident softmax + top-k selection for up to 256 experts. Each
 * lane keeps its experts in registers, so the k selection passes avoid the
 * global probs read-modify-write used by moe_route_quant_select_kernel.
 * Ordering and tie-break match the scalar/warp reference: descending score,
 * lower expert id first, -INFINITY entries skipped. */
__global__ void moe_route_select_register_kernel(
    const float* __restrict__ probs, uint32_t* __restrict__ selected_idx,
    float* __restrict__ selected_prob, uint64_t tokens, uint64_t experts,
    uint64_t top_k, int norm_topk) {
    constexpr int kRegs = 8;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint64_t token = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         token < tokens;
         token += static_cast<uint64_t>(gridDim.x) * warps) {
        const float* row_probs = probs + token * experts;
        float values[kRegs];
        float local_max = -INFINITY;
#pragma unroll
        for (int j = 0; j < kRegs; ++j) {
            const uint64_t expert = lane + static_cast<unsigned>(j) * 32u;
            const float value =
                expert < experts ? row_probs[expert] : -INFINITY;
            values[j] = value;
            local_max = fmaxf(local_max, value);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(
                local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
        }
        float local_sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kRegs; ++j) {
            const uint64_t expert = lane + static_cast<unsigned>(j) * 32u;
            if (expert < experts) {
                const float value = expf(values[j] - local_max);
                values[j] = value;
                local_sum += value;
            } else {
                values[j] = 0.0f;
            }
        }
        float sum_exp = local_sum;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_exp += __shfl_xor_sync(0xFFFFFFFFu, sum_exp, offset);
        }
#pragma unroll
        for (int j = 0; j < kRegs; ++j) {
            const uint64_t expert = lane + static_cast<unsigned>(j) * 32u;
            values[j] =
                expert < experts ? values[j] / sum_exp : -INFINITY;
        }
        uint32_t* row_idx = selected_idx + token * top_k;
        float* row_sel_prob = selected_prob + token * top_k;
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            float best_score = -INFINITY;
            int best_id = -1;
#pragma unroll
            for (int j = 0; j < kRegs; ++j) {
                const uint64_t expert = lane + static_cast<unsigned>(j) * 32u;
                if (expert >= experts) {
                    continue;
                }
                const float score = values[j];
                if (score == -INFINITY) {
                    continue;
                }
                const int id = static_cast<int>(expert);
                if (best_id < 0 || score > best_score ||
                    (score == best_score && id < best_id)) {
                    best_score = score;
                    best_id = id;
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other_score =
                    __shfl_xor_sync(0xFFFFFFFFu, best_score, offset);
                const int other_id =
                    __shfl_xor_sync(0xFFFFFFFFu, best_id, offset);
                if (other_id >= 0 &&
                    (best_id < 0 || other_score > best_score ||
                     (other_score == best_score && other_id < best_id))) {
                    best_score = other_score;
                    best_id = other_id;
                }
            }
            if (best_id < 0) {
                best_id = 0;
                best_score = 0.0f;
            }
            if (lane == 0u) {
                row_idx[rank] = static_cast<uint32_t>(best_id);
                row_sel_prob[rank] = best_score;
            }
#pragma unroll
            for (int j = 0; j < kRegs; ++j) {
                if (lane + static_cast<unsigned>(j) * 32u ==
                    static_cast<unsigned>(best_id)) {
                    values[j] = -INFINITY;
                }
            }
        }
        if (norm_topk != 0 && lane == 0u) {
            float sum = 0.0f;
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                sum += row_sel_prob[rank];
            }
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                row_sel_prob[rank] /= sum;
            }
        }
    }
}

/* Programmatic dependent launch wait for a secondary kernel that consumes a
 * primary kernel's output through the PDL attribute. Compiles away below
 * SM90 where the host dispatcher never enables PDL. */
__device__ __forceinline__ void moe_route_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t moe_route_warp_max_u32(uint32_t value) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __reduce_max_sync(0xFFFFFFFFu, value);
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other =
            __shfl_xor_sync(0xFFFFFFFFu, value, offset);
        value = other > value ? other : value;
    }
    return value;
#endif
}

__device__ __forceinline__ uint32_t moe_route_warp_min_u32(uint32_t value) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __reduce_min_sync(0xFFFFFFFFu, value);
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other =
            __shfl_xor_sync(0xFFFFFFFFu, value, offset);
        value = other < value ? other : value;
    }
    return value;
#endif
}

/* Register-resident softmax + top-k for up to 256 experts using integer
 * reduction intrinsics for each rank selection, matching the scalar/warp
 * reference ordering, tie-break and FP32 rounding exactly. */
__device__ __forceinline__ void moe_route_select_from_logits_opt(
    const float* __restrict__ logits, uint32_t* __restrict__ row_idx,
    float* __restrict__ row_sel_prob, uint64_t experts, uint64_t top_k,
    int norm_topk, unsigned lane) {
    constexpr int kRegs = 8;
    float values[kRegs];
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < kRegs; ++j) {
        const uint64_t expert = lane + (unsigned)j * 32u;
        const float value = expert < experts ? logits[expert] : -INFINITY;
        values[j] = value;
        local_max = fmaxf(local_max, value);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max,
                          __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
    }
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kRegs; ++j) {
        const uint64_t expert = lane + (unsigned)j * 32u;
        if (expert < experts) {
            const float value = expf(values[j] - local_max);
            values[j] = value;
            local_sum += value;
        } else {
            values[j] = 0.0f;
        }
    }
    float sum_exp = local_sum;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_exp += __shfl_xor_sync(0xFFFFFFFFu, sum_exp, offset);
    }
#pragma unroll
    for (int j = 0; j < kRegs; ++j) {
        const uint64_t expert = lane + (unsigned)j * 32u;
        values[j] = expert < experts ? values[j] / sum_exp : -INFINITY;
    }
    for (uint64_t rank = 0; rank < top_k; ++rank) {
        float best_score = -INFINITY;
        int best_id = -1;
#pragma unroll
        for (int j = 0; j < kRegs; ++j) {
            const uint64_t expert = lane + (unsigned)j * 32u;
            if (expert >= experts) continue;
            const float score = values[j];
            if (score == -INFINITY) continue;
            const int id = static_cast<int>(expert);
            if (best_id < 0 || score > best_score ||
                (score == best_score && id < best_id)) {
                best_score = score;
                best_id = id;
            }
        }
        const uint32_t bits = __float_as_uint(best_score);
        const uint32_t head = (best_id >= 0)
                                  ? ((bits & 0x80000000u) ? ~bits
                                                          : (bits | 0x80000000u))
                                  : 0u;
        const uint32_t top = moe_route_warp_max_u32(head);
        const uint32_t cand = (best_id >= 0 && head == top)
                                  ? static_cast<uint32_t>(best_id)
                                  : 0xFFFFFFFFu;
        const uint32_t win = moe_route_warp_min_u32(cand);
        const int winner =
            (win == 0xFFFFFFFFu) ? 0 : static_cast<int>(win);
        float winner_score = 0.0f;
        if (win != 0xFFFFFFFFu) {
            const uint32_t ordered =
                (top & 0x80000000u) ? (top ^ 0x80000000u) : ~top;
            winner_score = __uint_as_float(ordered);
        }
        if (lane == 0u) {
            row_idx[rank] = static_cast<uint32_t>(winner);
            row_sel_prob[rank] = winner_score;
        }
#pragma unroll
        for (int j = 0; j < kRegs; ++j) {
            if (lane + (unsigned)j * 32u == (unsigned)winner) {
                values[j] = -INFINITY;
            }
        }
    }
    if (norm_topk != 0 && lane == 0u) {
        float sum = 0.0f;
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            sum += row_sel_prob[rank];
        }
        for (uint64_t rank = 0; rank < top_k; ++rank) {
            row_sel_prob[rank] /= sum;
        }
    }
}

template <bool WAIT>
__global__ void moe_route_select_opt_kernel(
    const float* __restrict__ probs, uint32_t* __restrict__ selected_idx,
    float* __restrict__ selected_prob, uint64_t tokens, uint64_t experts,
    uint64_t top_k, int norm_topk) {
    if (WAIT) moe_route_pdl_wait();
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint64_t token = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         token < tokens;
         token += static_cast<uint64_t>(gridDim.x) * warps) {
        moe_route_select_from_logits_opt(
            probs + token * experts, selected_idx + token * top_k,
            selected_prob + token * top_k, experts, top_k, norm_topk, lane);
    }
}

/* Small-token W4 group-32 router logits: each warp computes EPW adjacent
 * experts for the same token and reuses each loaded hidden-value group across
 * them, preserving the exact per-lane accumulation and reduction order of
 * warp_dot_weight_row. */
template <int EPW>
__global__ void moe_route_quant_logits_epw_kernel(
    const __nv_bfloat16* __restrict__ hidden, WeightDesc router,
    float* __restrict__ probs, uint64_t tokens, uint64_t experts,
    uint64_t hidden_size) {
    kestrel_pdl_trigger();
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t groups_per_token = experts / EPW;
    const uint64_t warp_global =
        static_cast<uint64_t>(blockIdx.x) * warps + warp;
    const uint64_t total_warps = tokens * groups_per_token;
    const uint64_t groups = hidden_size >> 5;
    const bool x_aligned =
        (reinterpret_cast<uintptr_t>(hidden) & 15u) == 0;
    for (uint64_t w = warp_global; w < total_warps;
         w += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = w / groups_per_token;
        const uint64_t expert0 = (w % groups_per_token) * EPW;
        const __nv_bfloat16* x = hidden + token * hidden_size;
        float sums[EPW];
#pragma unroll
        for (int e = 0; e < EPW; ++e) sums[e] = 0.0f;
        const uint8_t* rows[EPW];
        const uint16_t* scales[EPW];
        bool aligned[EPW];
#pragma unroll
        for (int e = 0; e < EPW; ++e) {
            rows[e] = router.qdata + (expert0 + e) * (hidden_size >> 1);
            scales[e] = router.scales + (expert0 + e) * groups;
            aligned[e] = (reinterpret_cast<uintptr_t>(rows[e]) & 15u) == 0;
        }
        for (uint64_t group = lane; group < groups; group += 32) {
            const uint64_t base_col = group << 5;
            float xs[32];
            load_x16_values(x + base_col, x_aligned, xs);
            load_x16_values(x + base_col + 16, x_aligned, xs + 16);
#pragma unroll
            for (int e = 0; e < EPW; ++e) {
                const uint4 packed = load_uint4_safe(
                    rows[e] + (group << 4), aligned[e]);
                const float scale = f16_bits_to_f32(scales[e][group]);
                sums[e] += dot_int4_group32(packed, xs) * scale;
            }
        }
#pragma unroll
        for (int e = 0; e < EPW; ++e) {
            const float dot = warp_reduce_sum(sums[e]);
            if (lane == 0u) {
                probs[token * experts + expert0 + e] = dot;
            }
        }
    }
}

/* W4 group-32 router logits via FP16 tensor cores: block tile 64 tokens x
 * 128 experts, K stage 32 with weights dequantized into FP16 shared tiles
 * and BF16 hidden rows converted to FP16. Epilogue writes FP32 logits. */
__global__ __launch_bounds__(256, 2) void moe_route_w4_mma_logits_kernel(
    const __nv_bfloat16* __restrict__ a, WeightDesc weight,
    float* __restrict__ out, uint64_t m, uint64_t n, uint64_t k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int BStride = 40;
    __shared__ __align__(16) __half s_a[BM][BStride];
    __shared__ __align__(16) __half s_w[BN][BStride];
    __shared__ float int4_lut[16];
    const unsigned tid = threadIdx.x;
    if (tid < 16u) {
        int4_lut[tid] =
            static_cast<float>((static_cast<int>(tid) ^ 8) - 8);
    }
    __syncthreads();
    const uint64_t m0 = static_cast<uint64_t>(blockIdx.y) * BM;
    const uint64_t n0 = static_cast<uint64_t>(blockIdx.x) * BN;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned group = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const uint64_t groups = k >> 5;
    const uint64_t row_bytes = k >> 1;
    const bool w_aligned = (reinterpret_cast<uintptr_t>(weight.qdata) & 15u) == 0;
    const bool a_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
    float acc[8][4] = {};
    for (uint64_t k0 = 0; k0 < k; k0 += BK) {
        if (tid < BN) {
            const uint64_t wrow = tid;
            const uint64_t nrow = n0 + wrow;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&s_w[wrow][0]);
            if (nrow < n) {
                const uint8_t* src =
                    weight.qdata + nrow * row_bytes + (k0 >> 1);
                const uint4 packed = load_uint4_safe(src, w_aligned);
                const uint32_t words[4] = {packed.x, packed.y, packed.z,
                                           packed.w};
                const float scale =
                    f16_bits_to_f32(weight.scales[nrow * groups + (k0 >> 5)]);
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    const uint32_t byte =
                        (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
                    const float lo = int4_lut[byte & 0x0Fu] * scale;
                    const float hi = int4_lut[byte >> 4] * scale;
                    dst[p] = moe_pack_f16x2(lo, hi);
                }
            } else {
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    dst[p] = 0u;
                }
            }
        } else if (tid < BN + (BM * BK) / 16) {
            const unsigned idx = tid - BN;
            const unsigned row_local = idx >> 1;
            const unsigned half = idx & 1u;
            const uint64_t row = m0 + row_local;
            uint4* dst = reinterpret_cast<uint4*>(
                &s_a[row_local][half * 16]);
            if (row < m) {
                const __nv_bfloat16* src =
                    a + row * k + k0 + half * 16;
                alignas(16) __nv_bfloat16 tmp[16];
                if (a_aligned) {
                    const uint4* v = reinterpret_cast<const uint4*>(src);
                    const uint4 first = v[0];
                    const uint4 second = v[1];
                    memcpy(tmp, &first, 16);
                    memcpy(tmp + 8, &second, 16);
                } else {
                    memcpy(tmp, src, sizeof(tmp));
                }
                uint32_t* out_words = reinterpret_cast<uint32_t*>(dst);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat16* pair_vals = tmp + j * 2;
                    out_words[j] = moe_pack_f16x2(
                        __bfloat162float(pair_vals[0]),
                        __bfloat162float(pair_vals[1]));
                }
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
#pragma unroll
        for (int ksub = 0; ksub < BK; ksub += 16) {
            const unsigned ar0 = warp_m * 16 + group;
            const unsigned ar1 = ar0 + 8;
            const unsigned ac0 = ksub + 2 * pair;
            const unsigned ac1 = ac0 + 8;
            const uint32_t a0 = moe_load_shared_f16x2(&s_a[ar0][ac0]);
            const uint32_t a1 = moe_load_shared_f16x2(&s_a[ar1][ac0]);
            const uint32_t a2 = moe_load_shared_f16x2(&s_a[ar0][ac1]);
            const uint32_t a3 = moe_load_shared_f16x2(&s_a[ar1][ac1]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned wr = warp_n * 64 + nt * 8 + group;
                const uint32_t b0 =
                    moe_load_shared_f16x2(&s_w[wr][ksub + 2 * pair]);
                const uint32_t b1 =
                    moe_load_shared_f16x2(&s_w[wr][ksub + 2 * pair + 8]);
                moe_mma_f16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    const uint64_t row0 = m0 + warp_m * 16 + group;
    const uint64_t row1 = row0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const uint64_t col0 =
            n0 + warp_n * 64 + nt * 8 + 2 * pair;
        const uint64_t col1 = col0 + 1;
        if (row0 < m) {
            if (col0 < n) out[row0 * n + col0] = acc[nt][0];
            if (col1 < n) out[row0 * n + col1] = acc[nt][1];
        }
        if (row1 < m) {
            if (col0 < n) out[row1 * n + col0] = acc[nt][2];
            if (col1 < n) out[row1 * n + col1] = acc[nt][3];
        }
    }
#endif
}

template <typename T>
__global__ void moe_route_dense_logits_kernel(const T* __restrict__ hidden,
                                              const float* __restrict__ router,
                                              float* __restrict__ probs,
                                              uint64_t tokens,
                                              uint64_t experts,
                                              uint64_t hidden_size) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t total = tokens * experts;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / experts;
        const uint64_t expert = work % experts;
        const T* x = hidden + token * hidden_size;
        const float* w = router + expert * hidden_size;
        float sum = 0.0f;
        for (uint64_t h = lane; h < hidden_size; h += 32) {
            sum = fmaf(w[h], to_float(x[h]), sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            probs[work] = sum;
        }
    }
}

template <typename T>
__global__ void moe_route_quant_kernel(const T* __restrict__ hidden,
                                       WeightDesc router,
                                       float* __restrict__ probs,
                                       uint32_t* __restrict__ selected_idx,
                                       float* __restrict__ selected_prob,
                                       uint64_t tokens,
                                       uint64_t experts,
                                       uint64_t top_k,
                                       uint64_t hidden_size,
                                       int norm_topk) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint64_t token = static_cast<uint64_t>(blockIdx.x) * warps + warp;
         token < tokens;
         token += static_cast<uint64_t>(gridDim.x) * warps) {
        const T* x = hidden + token * hidden_size;
        float* row_probs = probs + token * experts;
        for (uint64_t expert = 0; expert < experts; ++expert) {
            const float dot =
                warp_dot_weight_row(router, expert, hidden_size, x, lane);
            if (lane == 0) {
                row_probs[expert] = dot;
            }
        }
        __syncwarp();
        if (lane == 0) {
            double max_logit = -INFINITY;
            for (uint64_t expert = 0; expert < experts; ++expert) {
                const double logit_f =
                    static_cast<double>(row_probs[expert]);
                if (logit_f > max_logit) {
                    max_logit = logit_f;
                }
            }
            double sum_exp = 0.0;
            for (uint64_t expert = 0; expert < experts; ++expert) {
                sum_exp +=
                    exp(static_cast<double>(row_probs[expert]) - max_logit);
            }
            for (uint64_t expert = 0; expert < experts; ++expert) {
                row_probs[expert] = static_cast<float>(
                    exp(static_cast<double>(row_probs[expert]) - max_logit) /
                    sum_exp);
            }
            uint32_t* row_idx = selected_idx + token * top_k;
            float* row_sel_prob = selected_prob + token * top_k;
            for (uint64_t rank = 0; rank < top_k; ++rank) {
                int64_t best = -1;
                for (uint64_t expert = 0; expert < experts; ++expert) {
                    bool already = false;
                    for (uint64_t prev = 0; prev < rank; ++prev) {
                        if (row_idx[prev] == static_cast<uint32_t>(expert)) {
                            already = true;
                            break;
                        }
                    }
                    if (already) {
                        continue;
                    }
                    if (best < 0) {
                        best = static_cast<int64_t>(expert);
                        continue;
                    }
                    const float candidate = row_probs[expert];
                    const float current = row_probs[best];
                    if (candidate > current ||
                        (candidate == current &&
                         static_cast<uint64_t>(best) > expert)) {
                        best = static_cast<int64_t>(expert);
                    }
                }
                if (best < 0) {
                    best = 0;
                }
                row_idx[rank] = static_cast<uint32_t>(best);
                row_sel_prob[rank] = row_probs[best];
            }
            if (norm_topk != 0) {
                double sum = 0.0;
                for (uint64_t rank = 0; rank < top_k; ++rank) {
                    sum += static_cast<double>(row_sel_prob[rank]);
                }
                for (uint64_t rank = 0; rank < top_k; ++rank) {
                    row_sel_prob[rank] = static_cast<float>(
                        static_cast<double>(row_sel_prob[rank]) / sum);
                }
            }
        }
        __syncwarp();
    }
}

/* SM-parallel quantized MoE path (decode / small token counts).
 * Slots: 0..top_k-1 are routed experts; top_k is the shared expert when
 * has_shared != 0. mid is [tokens, slots, max_intermediate],
 * partial is [tokens, slots, hidden_size]. */
template <typename T>
__global__ void moe_experts_quant_gate_up_kernel(
    const T* __restrict__ hidden,
    const WeightDesc* __restrict__ gate_up_descs,
    WeightDesc shared_gate_up,
    int has_shared,
    const uint32_t* __restrict__ selected_idx,
    float* __restrict__ mid,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t routed_rows = top_k * intermediate;
    const uint64_t rows_per_token =
        routed_rows + (has_shared != 0 ? shared_intermediate : 0);
    if (rows_per_token == 0) {
        return;
    }
    __shared__ float e2m1_lut[16];
    init_e2m1_lut(e2m1_lut, threadIdx.x);
    __syncthreads();
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t total = tokens * rows_per_token;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / rows_per_token;
        const uint64_t rem = work % rows_per_token;
        const T* x = hidden + token * hidden_size;
        uint64_t slot = 0;
        uint64_t row_index = 0;
        uint64_t stride = intermediate;
        WeightDesc desc{};
        if (rem < routed_rows) {
            slot = rem / intermediate;
            row_index = rem % intermediate;
            const uint32_t expert =
                selected_idx[token * top_k + slot];
            desc = gate_up_descs[expert];
        } else {
            slot = top_k;
            row_index = rem - routed_rows;
            stride = shared_intermediate;
            desc = shared_gate_up;
        }
        float gate = 0.0f;
        float up = 0.0f;
        warp_dot_gate_up(desc, row_index, stride + row_index, hidden_size, x,
                         lane, e2m1_lut, &gate, &up);
        if (lane == 0) {
            mid[(token * slots + slot) * max_intermediate + row_index] =
                silu_f32(gate) * up;
        }
    }
}

template <typename T>
__global__ void moe_shared_gate_quant_kernel(
    const T* __restrict__ hidden,
    WeightDesc shared_gate_weight,
    float* __restrict__ shared_scale,
    uint64_t tokens,
    uint64_t hidden_size) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint64_t token =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         token < tokens;
         token += static_cast<uint64_t>(gridDim.x) * warps) {
        const T* x = hidden + token * hidden_size;
        const float dot =
            warp_dot_weight_row(shared_gate_weight, 0, hidden_size, x, lane);
        if (lane == 0) {
            shared_scale[token] = sigmoid_f32(dot);
        }
    }
}

__global__ void moe_experts_quant_down_kernel(
    const WeightDesc* __restrict__ down_descs,
    WeightDesc shared_down,
    int has_shared,
    const uint32_t* __restrict__ selected_idx,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sub_lane = lane & 15u;
    const unsigned half = lane >> 4;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t row_pairs = (hidden_size + 1) / 2;
    const uint64_t per_token = slots * row_pairs;
    const uint64_t total = tokens * per_token;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t pair = work % row_pairs;
        const uint64_t token_slot = work / row_pairs;
        const uint64_t slot = token_slot % slots;
        const uint64_t token = token_slot / slots;
        WeightDesc desc{};
        uint64_t width = intermediate;
        if (slot < top_k) {
            const uint32_t expert =
                selected_idx[token * top_k + slot];
            desc = down_descs[expert];
        } else {
            desc = shared_down;
            width = shared_intermediate;
        }
        const float* mid_row =
            mid + (token * slots + slot) * max_intermediate;
        const uint64_t d = pair * 2 + half;
        if (d < hidden_size) {
            const float dot =
                halfwarp_dot_weight_row(desc, d, width, mid_row, sub_lane);
            if (sub_lane == 0) {
                partial[(token * slots + slot) * hidden_size + d] = dot;
            }
        }
    }
}

template <typename T>
__global__ void moe_experts_quant_reduce_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ selected_prob,
    const float* __restrict__ shared_scale,
    int has_shared,
    int has_shared_gate_weight,
    T* __restrict__ out,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t hidden_size) {
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const size_t total = static_cast<size_t>(tokens * hidden_size);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t token = static_cast<uint64_t>(index) / hidden_size;
        const uint64_t d = static_cast<uint64_t>(index) % hidden_size;
        float acc = 0.0f;
        for (uint64_t sel = 0; sel < top_k; ++sel) {
            const float probability =
                selected_prob[token * top_k + sel];
            acc += probability *
                   partial[(token * slots + sel) * hidden_size + d];
        }
        if (has_shared != 0) {
            float factor = 1.0f;
            if (has_shared_gate_weight != 0) {
                factor = shared_scale[token];
            }
            acc += partial[(token * slots + top_k) * hidden_size + d] *
                   factor;
        }
        store_float(out + index, acc);
    }
}

/* Unpacks 16 contiguous INT4 nibbles (two uint32 words, low nibble first)
 * into floats in the same element order as dot_int4_group32. */
__device__ __forceinline__ void unpack_int4_words16(uint32_t w0,
                                                    uint32_t w1,
                                                    float out[16]) {
    const uint32_t words[2] = {w0, w1};
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const uint32_t word = words[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t byte = (word >> (bi * 8)) & 0xFFu;
            const uint32_t lo = byte & 0x0Fu;
            const uint32_t hi = (byte >> 4) & 0x0Fu;
            out[wi * 8 + bi * 2] = int4_nibble_to_f32(lo);
            out[wi * 8 + bi * 2 + 1] = int4_nibble_to_f32(hi);
        }
    }
}

/* Expert-grouped multi-token variants of the warp/halfwarp dot helpers.
 * Weight groups/chunks are loaded and dequantized once per token tile and
 * applied to TILE activation rows. Accumulation order per output element
 * matches warp_dot_gate_up / halfwarp_dot_weight_row so per-token results
 * stay bitwise consistent with the existing resident kernels. */
template <typename T, int TILE>
__device__ __forceinline__ void warp_dot_gate_up_multi(
    const WeightDesc& weight,
    uint64_t gate_row,
    uint64_t up_row,
    uint64_t cols,
    const T* const x_ptrs[TILE],
    int tile_count,
    unsigned lane,
    float gate_out[TILE],
    float up_out[TILE]) {
    float gate[TILE];
    float up[TILE];
    bool x_aligned[TILE];
#pragma unroll
    for (int t = 0; t < TILE; ++t) {
        gate[t] = 0.0f;
        up[t] = 0.0f;
        x_aligned[t] =
            (reinterpret_cast<uintptr_t>(x_ptrs[t]) & 15u) == 0;
    }
    float end_gate_scale = 1.0f;
    float end_up_scale = 1.0f;
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = cols >> 5;
        const uint8_t* gate_bytes = weight.qdata + gate_row * (cols >> 1);
        const uint8_t* up_bytes = weight.qdata + up_row * (cols >> 1);
        const uint16_t* gate_scales = weight.scales + gate_row * groups;
        const uint16_t* up_scales = weight.scales + up_row * groups;
        const bool w_aligned =
            ((reinterpret_cast<uintptr_t>(gate_bytes) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(up_bytes) & 15u) == 0);
        for (uint64_t group = lane; group < groups; group += 32) {
            const uint4 packed_gate =
                load_uint4_safe(gate_bytes + (group << 4), w_aligned);
            const uint4 packed_up =
                load_uint4_safe(up_bytes + (group << 4), w_aligned);
            const float sg = f16_bits_to_f32(gate_scales[group]);
            const float su = f16_bits_to_f32(up_scales[group]);
            const uint64_t base_col = group << 5;
            float gate_group[TILE];
            float up_group[TILE];
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                gate_group[t] = 0.0f;
                up_group[t] = 0.0f;
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t g0 =
                    (half == 0) ? packed_gate.x : packed_gate.z;
                const uint32_t g1 =
                    (half == 0) ? packed_gate.y : packed_gate.w;
                const uint32_t u0 =
                    (half == 0) ? packed_up.x : packed_up.z;
                const uint32_t u1 =
                    (half == 0) ? packed_up.y : packed_up.w;
                float wg[16];
                float wu[16];
                unpack_int4_words16(g0, g1, wg);
                unpack_int4_words16(u0, u1, wu);
#pragma unroll
                for (int t = 0; t < TILE; ++t) {
                    if (t < tile_count) {
                        float xs[16];
                        load_x16_values(
                            x_ptrs[t] + base_col +
                                static_cast<uint64_t>(half) * 16u,
                            x_aligned[t], xs);
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            gate_group[t] =
                                fmaf(wg[i], xs[i], gate_group[t]);
                            up_group[t] =
                                fmaf(wu[i], xs[i], up_group[t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    gate[t] += gate_group[t] * sg;
                    up[t] += up_group[t] * su;
                }
            }
        }
    } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* gate_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + gate_row * cols;
        const int8_t* up_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + up_row * cols;
        end_gate_scale = f16_bits_to_f32(weight.scales[gate_row]);
        end_up_scale = f16_bits_to_f32(weight.scales[up_row]);
        const bool w_aligned =
            ((reinterpret_cast<uintptr_t>(gate_data) & 15u) == 0) &&
            ((reinterpret_cast<uintptr_t>(up_data) & 15u) == 0);
        const uint64_t chunks = cols >> 4;
        for (uint64_t chunk = lane; chunk < chunks; chunk += 32) {
            const uint64_t col = chunk << 4;
            float gwf[16];
            float uwf[16];
            unpack_int8_16(gate_data + col, w_aligned, gwf);
            unpack_int8_16(up_data + col, w_aligned, uwf);
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    float xf[16];
                    load_x16_values(x_ptrs[t] + col, x_aligned[t], xf);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        gate[t] = fmaf(gwf[i], xf[i], gate[t]);
                        up[t] = fmaf(uwf[i], xf[i], up[t]);
                    }
                }
            }
        }
        for (uint64_t col = (chunks << 4) + lane; col < cols; col += 32) {
            const float gv = static_cast<float>(gate_data[col]);
            const float uv = static_cast<float>(up_data[col]);
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    const float xv = to_float(x_ptrs[t][col]);
                    gate[t] = fmaf(gv, xv, gate[t]);
                    up[t] = fmaf(uv, xv, up[t]);
                }
            }
        }
    } else if (weight.kind == KESTREL_QUANT_NVFP4) {
        const uint64_t groups = cols >> 4;
        for (uint64_t group = lane; group < groups; group += 32) {
            float gq[16];
            float uq[16];
            float gs = 0.0f;
            float us = 0.0f;
            load_nvfp4_group16(weight, gate_row, group, cols, gq, gs);
            load_nvfp4_group16(weight, up_row, group, cols, uq, us);
            float gate_group[TILE];
            float up_group[TILE];
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                gate_group[t] = 0.0f;
                up_group[t] = 0.0f;
            }
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    float xs[16];
                    load_x16_values(x_ptrs[t] + (group << 4), x_aligned[t],
                                    xs);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        gate_group[t] = fmaf(gq[i], xs[i], gate_group[t]);
                        up_group[t] = fmaf(uq[i], xs[i], up_group[t]);
                    }
                }
            }
            const float gate_scale = gs * weight.global_scale;
            const float up_scale = us * weight.global_scale;
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    gate[t] += gate_group[t] * gate_scale;
                    up[t] += up_group[t] * up_scale;
                }
            }
        }
    } else if (native_device_is_weight_codec(weight.kind)) {
        for (uint64_t col = lane; col < cols; col += 32) {
            const float gate_value =
                native_weight_at(weight, gate_row, col, cols);
            const float up_value =
                native_weight_at(weight, up_row, col, cols);
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    const float xv = to_float(x_ptrs[t][col]);
                    gate[t] = fmaf(gate_value, xv, gate[t]);
                    up[t] = fmaf(up_value, xv, up[t]);
                }
            }
        }
    } else {
        const float* gate_values = weight.values + gate_row * cols;
        const float* up_values = weight.values + up_row * cols;
        for (uint64_t col = lane; col < cols; col += 32) {
            const float gv = gate_values[col];
            const float uv = up_values[col];
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    const float xv = to_float(x_ptrs[t][col]);
                    gate[t] = fmaf(gv, xv, gate[t]);
                    up[t] = fmaf(uv, xv, up[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TILE; ++t) {
        gate_out[t] = warp_reduce_sum(gate[t]) * end_gate_scale;
        up_out[t] = warp_reduce_sum(up[t]) * end_up_scale;
    }
}

template <typename XT, int TILE>
__device__ __forceinline__ void halfwarp_dot_weight_row_multi(
    const WeightDesc& weight,
    uint64_t row,
    uint64_t cols,
    const XT* const x_ptrs[TILE],
    int tile_count,
    unsigned sub_lane,
    float out[TILE]) {
    float sum[TILE];
    bool x_aligned[TILE];
#pragma unroll
    for (int t = 0; t < TILE; ++t) {
        sum[t] = 0.0f;
        x_aligned[t] =
            (reinterpret_cast<uintptr_t>(x_ptrs[t]) & 15u) == 0;
    }
    float end_scale = 1.0f;
    if (weight.kind == KESTREL_QUANT_BLOCK_SCALED) {
        const uint64_t groups = cols >> 5;
        const uint8_t* row_bytes = weight.qdata + row * (cols >> 1);
        const uint16_t* row_scales = weight.scales + row * groups;
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_bytes) & 15u) == 0;
        for (uint64_t group = sub_lane; group < groups; group += 16) {
            const uint4 packed =
                load_uint4_safe(row_bytes + (group << 4), w_aligned);
            const float scale = f16_bits_to_f32(row_scales[group]);
            const uint64_t base_col = group << 5;
            float group_sum[TILE];
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                group_sum[t] = 0.0f;
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint32_t w0 = (half == 0) ? packed.x : packed.z;
                const uint32_t w1 = (half == 0) ? packed.y : packed.w;
                float wf[16];
                unpack_int4_words16(w0, w1, wf);
#pragma unroll
                for (int t = 0; t < TILE; ++t) {
                    if (t < tile_count) {
                        float xs[16];
                        load_x16_values(
                            x_ptrs[t] + base_col +
                                static_cast<uint64_t>(half) * 16u,
                            x_aligned[t], xs);
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            group_sum[t] = fmaf(wf[i], xs[i], group_sum[t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    sum[t] += group_sum[t] * scale;
                }
            }
        }
    } else if (weight.kind == KESTREL_QUANT_PER_CHANNEL) {
        const int8_t* row_data =
            reinterpret_cast<const int8_t*>(weight.qdata) + row * cols;
        end_scale = f16_bits_to_f32(weight.scales[row]);
        const bool w_aligned =
            (reinterpret_cast<uintptr_t>(row_data) & 15u) == 0;
        const uint64_t chunks = cols >> 4;
        for (uint64_t chunk = sub_lane; chunk < chunks; chunk += 16) {
            const uint64_t col = chunk << 4;
            float wf[16];
            unpack_int8_16(row_data + col, w_aligned, wf);
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    float xf[16];
                    load_x16_values(x_ptrs[t] + col, x_aligned[t], xf);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        sum[t] = fmaf(wf[i], xf[i], sum[t]);
                    }
                }
            }
        }
        for (uint64_t col = (chunks << 4) + sub_lane; col < cols;
             col += 16) {
            const float wv = static_cast<float>(row_data[col]);
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    sum[t] = fmaf(wv, to_float(x_ptrs[t][col]), sum[t]);
                }
            }
        }
    } else if (weight.kind == KESTREL_QUANT_NVFP4) {
        const uint64_t groups = cols >> 4;
        for (uint64_t group = sub_lane; group < groups; group += 16) {
            float q[16];
            float scale = 0.0f;
            load_nvfp4_group16(weight, row, group, cols, q, scale);
            float group_sum[TILE];
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                group_sum[t] = 0.0f;
            }
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    float xs[16];
                    load_x16_values(x_ptrs[t] + (group << 4), x_aligned[t],
                                    xs);
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        group_sum[t] = fmaf(q[i], xs[i], group_sum[t]);
                    }
                }
            }
            const float weighted = scale * weight.global_scale;
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    sum[t] += group_sum[t] * weighted;
                }
            }
        }
    } else if (native_device_is_weight_codec(weight.kind)) {
        for (uint64_t col = sub_lane; col < cols; col += 16) {
            const float wv = native_weight_at(weight, row, col, cols);
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    sum[t] = fmaf(wv, to_float(x_ptrs[t][col]), sum[t]);
                }
            }
        }
    } else {
        const float* row_values = weight.values + row * cols;
        for (uint64_t col = sub_lane; col < cols; col += 16) {
            const float wv = row_values[col];
#pragma unroll
            for (int t = 0; t < TILE; ++t) {
                if (t < tile_count) {
                    sum[t] = fmaf(wv, to_float(x_ptrs[t][col]), sum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TILE; ++t) {
        out[t] = half_warp_reduce_sum(sum[t]) * end_scale;
    }
}

constexpr int kMoeQuantGroupWarps = 4;
constexpr int kMoeQuantGroupThreads = kMoeQuantGroupWarps * 32;
constexpr int kMoeQuantGroupTile = 4;

__global__ void moe_quant_group_count_kernel(
    const uint32_t* __restrict__ selected_idx,
    uint32_t* __restrict__ counts,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t num_experts,
    int has_shared) {
    const uint64_t routed = tokens * top_k;
    const uint64_t total = routed + (has_shared != 0 ? tokens : 0);
    const uint64_t stride =
        static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        if (index < routed) {
            const uint32_t expert = selected_idx[index];
            if (expert < num_experts) {
                atomicAdd(&counts[expert], 1u);
            }
        } else {
            atomicAdd(&counts[num_experts], 1u);
        }
    }
}

__global__ void moe_quant_group_prefix_kernel(
    const uint32_t* __restrict__ counts,
    uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ offsets,
    uint64_t groups) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    uint32_t total = 0;
    for (uint64_t group = 0; group < groups; ++group) {
        offsets[group] = total;
        cursor[group] = total;
        total += counts[group];
    }
    offsets[groups] = total;
}

__global__ void moe_quant_group_scatter_kernel(
    const uint32_t* __restrict__ selected_idx,
    uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ assignments,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t slots,
    uint64_t num_experts,
    int has_shared) {
    const uint64_t routed = tokens * top_k;
    const uint64_t total = routed + (has_shared != 0 ? tokens : 0);
    const uint64_t stride =
        static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint32_t top_k_u = static_cast<uint32_t>(top_k);
    const uint32_t slots_u = static_cast<uint32_t>(slots);
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        uint32_t group = 0;
        uint32_t key = 0;
        if (index < routed) {
            const uint32_t expert = selected_idx[index];
            if (expert >= num_experts) {
                continue;
            }
            const uint32_t token = static_cast<uint32_t>(index / top_k_u);
            const uint32_t rank =
                static_cast<uint32_t>(index - static_cast<uint64_t>(token) *
                                              top_k_u);
            key = token * slots_u + rank;
            group = expert;
        } else {
            const uint32_t token =
                static_cast<uint32_t>(index - routed);
            key = token * slots_u + top_k_u;
            group = static_cast<uint32_t>(num_experts);
        }
        const uint32_t position = atomicAdd(&cursor[group], 1u);
        assignments[position] = key;
    }
}

template <typename T>
__global__ void moe_experts_quant_gate_up_grouped_kernel(
    const T* __restrict__ hidden,
    const WeightDesc* __restrict__ gate_up_descs,
    WeightDesc shared_gate_up,
    int has_shared,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ mid,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    (void)tokens;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1 : 0);
    const uint64_t max_rows =
        has_shared != 0 && shared_intermediate > intermediate
            ? shared_intermediate
            : intermediate;
    if (max_rows == 0 || groups == 0 || slots == 0) {
        return;
    }
    const uint64_t row_blocks = (max_rows + warps - 1) / warps;
    const uint64_t total_work = groups * row_blocks;
    const uint32_t slots_u = static_cast<uint32_t>(slots);
    for (uint64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const uint64_t group = work / row_blocks;
        const uint64_t row_block = work - group * row_blocks;
        const uint64_t begin = offsets[group];
        const uint64_t count = offsets[group + 1] - begin;
        if (count == 0) {
            continue;
        }
        const uint64_t row_index = row_block * warps + warp;
        WeightDesc desc{};
        uint64_t rows = intermediate;
        uint64_t stride = intermediate;
        if (group < num_experts) {
            desc = gate_up_descs[group];
        } else {
            desc = shared_gate_up;
            rows = shared_intermediate;
            stride = shared_intermediate;
        }
        if (row_index >= rows) {
            continue;
        }
        for (uint64_t tile_start = 0; tile_start < count;
             tile_start += kMoeQuantGroupTile) {
            const uint64_t remaining = count - tile_start;
            const int tile_count =
                remaining < static_cast<uint64_t>(kMoeQuantGroupTile)
                    ? static_cast<int>(remaining)
                    : kMoeQuantGroupTile;
            uint32_t keys[kMoeQuantGroupTile];
            const T* x_ptrs[kMoeQuantGroupTile];
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                keys[t] = 0u;
                x_ptrs[t] = hidden;
            }
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                if (t < tile_count) {
                    const uint32_t key =
                        assignments[begin + tile_start + t];
                    keys[t] = key;
                    const uint32_t token = key / slots_u;
                    x_ptrs[t] =
                        hidden + static_cast<uint64_t>(token) * hidden_size;
                }
            }
            float gate[kMoeQuantGroupTile];
            float up[kMoeQuantGroupTile];
            warp_dot_gate_up_multi<T, kMoeQuantGroupTile>(
                desc, row_index, stride + row_index, hidden_size, x_ptrs,
                tile_count, lane, gate, up);
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                    if (t < tile_count) {
                        mid[static_cast<uint64_t>(keys[t]) * max_intermediate +
                            row_index] = silu_f32(gate[t]) * up[t];
                    }
                }
            }
        }
    }
}

__global__ void moe_experts_quant_down_grouped_kernel(
    const WeightDesc* __restrict__ down_descs,
    WeightDesc shared_down,
    int has_shared,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    (void)tokens;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned sub_lane = lane & 15u;
    const unsigned half = lane >> 4;
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1 : 0);
    if (hidden_size == 0 || groups == 0 || slots == 0) {
        return;
    }
    const uint64_t row_pairs = (hidden_size + 1) / 2;
    const uint64_t row_blocks = (row_pairs + warps - 1) / warps;
    const uint64_t total_work = groups * row_blocks;
    for (uint64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const uint64_t group = work / row_blocks;
        const uint64_t row_block = work - group * row_blocks;
        const uint64_t begin = offsets[group];
        const uint64_t count = offsets[group + 1] - begin;
        if (count == 0) {
            continue;
        }
        const uint64_t pair = row_block * warps + warp;
        if (pair >= row_pairs) {
            continue;
        }
        const uint64_t d = pair * 2 + half;
        const bool valid_row = d < hidden_size;
        const uint64_t compute_row = valid_row ? d : 0;
        WeightDesc desc{};
        uint64_t width = intermediate;
        if (group < num_experts) {
            desc = down_descs[group];
        } else {
            desc = shared_down;
            width = shared_intermediate;
        }
        for (uint64_t tile_start = 0; tile_start < count;
             tile_start += kMoeQuantGroupTile) {
            const uint64_t remaining = count - tile_start;
            const int tile_count =
                remaining < static_cast<uint64_t>(kMoeQuantGroupTile)
                    ? static_cast<int>(remaining)
                    : kMoeQuantGroupTile;
            uint32_t keys[kMoeQuantGroupTile];
            const float* mid_ptrs[kMoeQuantGroupTile];
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                keys[t] = 0u;
                mid_ptrs[t] = mid;
            }
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                if (t < tile_count) {
                    const uint32_t key =
                        assignments[begin + tile_start + t];
                    keys[t] = key;
                    mid_ptrs[t] =
                        mid + static_cast<uint64_t>(key) * max_intermediate;
                }
            }
            float dot[kMoeQuantGroupTile];
            halfwarp_dot_weight_row_multi<float, kMoeQuantGroupTile>(
                desc, compute_row, width, mid_ptrs, tile_count, sub_lane, dot);
            if (valid_row && sub_lane == 0) {
#pragma unroll
                for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                    if (t < tile_count) {
                        partial[static_cast<uint64_t>(keys[t]) * hidden_size +
                                d] = dot[t];
                    }
                }
            }
        }
    }
}

template <typename T>
__global__ void moe_experts_quant_kernel(
    const T* __restrict__ hidden,
    T* __restrict__ out,
    const WeightDesc* __restrict__ gate_up_descs,
    const WeightDesc* __restrict__ down_descs,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    const uint32_t* __restrict__ selected_idx,
    const float* __restrict__ selected_prob,
    float* __restrict__ mid,
    float* __restrict__ acc,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const unsigned warps = blockDim.x >> 5;
    const T* x = hidden + token * hidden_size;
    float* token_mid = mid + token * max_intermediate;
    float* token_acc = acc + token * hidden_size;
    for (uint64_t d = tid; d < hidden_size; d += blockDim.x) {
        token_acc[d] = 0.0f;
    }
    __shared__ float shared_gate_scale;
    __shared__ float e2m1_lut[16];
    if (tid == 0) {
        shared_gate_scale = 1.0f;
    }
    init_e2m1_lut(e2m1_lut, tid);
    __syncthreads();
    for (uint64_t sel = 0; sel < top_k; ++sel) {
        const size_t sel_offset = static_cast<size_t>(token * top_k + sel);
        const uint32_t expert = selected_idx[sel_offset];
        const float probability = selected_prob[sel_offset];
        const WeightDesc gate_up = gate_up_descs[expert];
        for (uint64_t i = warp; i < intermediate; i += warps) {
            float gate = 0.0f;
            float up = 0.0f;
            warp_dot_gate_up(gate_up, i, intermediate + i, hidden_size, x,
                             lane, e2m1_lut, &gate, &up);
            if (lane == 0) {
                token_mid[i] = silu_f32(gate) * up;
            }
        }
        __syncthreads();
        const WeightDesc down = down_descs[expert];
        const uint64_t row_pairs = (hidden_size + 1) / 2;
        for (uint64_t pair = warp; pair < row_pairs; pair += warps) {
            const uint64_t d = pair * 2 + (lane >> 4);
            if (d < hidden_size) {
                const float dot = halfwarp_dot_weight_row(
                    down, d, intermediate, token_mid, lane & 15u);
                if ((lane & 15u) == 0) {
                    token_acc[d] += probability * dot;
                }
            }
        }
        __syncthreads();
    }
    if (has_shared != 0) {
        for (uint64_t i = warp; i < shared_intermediate; i += warps) {
            float gate = 0.0f;
            float up = 0.0f;
            warp_dot_gate_up(shared_gate_up, i, shared_intermediate + i,
                             hidden_size, x, lane, e2m1_lut, &gate, &up);
            if (lane == 0) {
                token_mid[i] = silu_f32(gate) * up;
            }
        }
        if (has_shared_gate_weight != 0 && warp == 0) {
            const float dot = warp_dot_weight_row(shared_gate_weight, 0,
                                                  hidden_size, x, lane);
            if (lane == 0) {
                shared_gate_scale = sigmoid_f32(dot);
            }
        }
        __syncthreads();
        const float gate_scale =
            has_shared_gate_weight != 0 ? shared_gate_scale : 1.0f;
        const uint64_t shared_pairs = (hidden_size + 1) / 2;
        for (uint64_t pair = warp; pair < shared_pairs; pair += warps) {
            const uint64_t d = pair * 2 + (lane >> 4);
            if (d < hidden_size) {
                const float dot = halfwarp_dot_weight_row(
                    shared_down, d, shared_intermediate, token_mid,
                    lane & 15u);
                if ((lane & 15u) == 0) {
                    token_acc[d] += dot * gate_scale;
                }
            }
        }
        __syncthreads();
    }
    for (uint64_t d = tid; d < hidden_size; d += blockDim.x) {
        store_float(out + token * hidden_size + d, token_acc[d]);
    }
}

__device__ __forceinline__ WeightDesc make_pool_weight_desc(
    const ExpertPoolKernelDesc& pool,
    uint32_t slot,
    bool gate_up) {
    WeightDesc desc{};
    desc.values = nullptr;
    desc.kind = pool.quant_kind;
    desc.group_size = pool.group_size;
    desc.global_scale = 1.0f;
    const uint64_t slot_offset = static_cast<uint64_t>(slot);
    const bool native = native_device_is_quant_kind(pool.quant_kind);
    if (gate_up) {
        desc.qdata =
            pool.gate_up_data + slot_offset * pool.gate_up_data_bytes;
        desc.scales = native ? nullptr
                             : reinterpret_cast<const uint16_t*>(
                                   pool.gate_up_scales +
                                   slot_offset * pool.gate_up_scale_bytes);
        if (pool.quant_kind == KESTREL_QUANT_NVFP4) {
            desc.global_scale = pool.gate_up_global_scales[slot_offset];
        }
    } else {
        desc.qdata = pool.down_data + slot_offset * pool.down_data_bytes;
        desc.scales = native ? nullptr
                             : reinterpret_cast<const uint16_t*>(
                                   pool.down_scales +
                                   slot_offset * pool.down_scale_bytes);
        if (pool.quant_kind == KESTREL_QUANT_NVFP4) {
            desc.global_scale = pool.down_global_scales[slot_offset];
        }
    }
    return desc;
}

/* Cached MoE forward: consumes precomputed top-k routing and a per-expert
 * pool slot map. The parallel path splits row work across warps for gate/up,
 * down, and a deterministic ordered reduce, with a per-chunk workspace so
 * expert contributions accumulate in the same order as the sequential
 * reference. Missing slots (UINT32_MAX) and out-of-range experts/slots are
 * skipped and contribute zero. */
__device__ __forceinline__ bool cached_routed_slot(
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    uint64_t token,
    uint64_t rank,
    uint64_t top_k,
    uint64_t num_experts,
    uint32_t max_slots,
    uint32_t* out_slot) {
    const uint32_t expert = selected_idx[token * top_k + rank];
    if (static_cast<uint64_t>(expert) >= num_experts) {
        return false;
    }
    const uint32_t slot = expert_slots[expert];
    if (slot == 0xFFFFFFFFu || slot >= max_slots) {
        return false;
    }
    *out_slot = slot;
    return true;
}

template <typename T>
__global__ void moe_cached_gate_up_kernel(
    const T* __restrict__ hidden,
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    WeightDesc shared_gate_up,
    int has_shared,
    float* __restrict__ mid,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t routed_rows = top_k * intermediate;
    const uint64_t rows_per_token =
        routed_rows + (has_shared != 0 ? shared_intermediate : 0);
    if (rows_per_token == 0) {
        return;
    }
    __shared__ float e2m1_lut[16];
    init_e2m1_lut(e2m1_lut, threadIdx.x);
    __syncthreads();
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t total = tokens * rows_per_token;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t token = work / rows_per_token;
        const uint64_t rem = work % rows_per_token;
        const T* x = hidden + token * hidden_size;
        uint64_t slot = 0;
        uint64_t row_index = 0;
        uint64_t stride = intermediate;
        WeightDesc desc{};
        if (rem < routed_rows) {
            slot = rem / intermediate;
            row_index = rem % intermediate;
            uint32_t pool_slot = 0;
            if (!cached_routed_slot(selected_idx, expert_slots, token, slot,
                                    top_k, num_experts, pool.max_slots,
                                    &pool_slot)) {
                continue;
            }
            desc = make_pool_weight_desc(pool, pool_slot, true);
        } else {
            slot = top_k;
            row_index = rem - routed_rows;
            stride = shared_intermediate;
            desc = shared_gate_up;
        }
        float gate = 0.0f;
        float up = 0.0f;
        warp_dot_gate_up(desc, row_index, stride + row_index, hidden_size, x,
                         lane, e2m1_lut, &gate, &up);
        if (lane == 0) {
            mid[(token * slots + slot) * max_intermediate + row_index] =
                silu_f32(gate) * up;
        }
    }
}

template <typename T>
__global__ void moe_cached_shared_gate_kernel(
    const T* __restrict__ hidden,
    WeightDesc shared_gate_weight,
    float* __restrict__ shared_scale,
    uint64_t tokens,
    uint64_t hidden_size) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    for (uint64_t token =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         token < tokens;
         token += static_cast<uint64_t>(gridDim.x) * warps) {
        const T* x = hidden + token * hidden_size;
        const float dot =
            warp_dot_weight_row(shared_gate_weight, 0, hidden_size, x, lane);
        if (lane == 0) {
            shared_scale[token] = sigmoid_f32(dot);
        }
    }
}

__global__ void moe_cached_down_kernel(
    ExpertPoolKernelDesc pool,
    WeightDesc shared_down,
    int has_shared,
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sub_lane = lane & 15u;
    const unsigned half = lane >> 4;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t row_pairs = (hidden_size + 1) / 2;
    const uint64_t total = tokens * slots * row_pairs;
    for (uint64_t work =
             static_cast<uint64_t>(blockIdx.x) * warps + warp;
         work < total;
         work += static_cast<uint64_t>(gridDim.x) * warps) {
        const uint64_t pair = work % row_pairs;
        const uint64_t token_slot = work / row_pairs;
        const uint64_t slot = token_slot % slots;
        const uint64_t token = token_slot / slots;
        WeightDesc desc{};
        uint64_t width = intermediate;
        if (slot < top_k) {
            uint32_t pool_slot = 0;
            if (!cached_routed_slot(selected_idx, expert_slots, token, slot,
                                    top_k, num_experts, pool.max_slots,
                                    &pool_slot)) {
                continue;
            }
            desc = make_pool_weight_desc(pool, pool_slot, false);
        } else {
            desc = shared_down;
            width = shared_intermediate;
        }
        const float* mid_row =
            mid + (token * slots + slot) * max_intermediate;
        const uint64_t d = pair * 2 + half;
        if (d < hidden_size) {
            const float dot =
                halfwarp_dot_weight_row(desc, d, width, mid_row, sub_lane);
            if (sub_lane == 0) {
                partial[(token * slots + slot) * hidden_size + d] = dot;
            }
        }
    }
}

template <typename T>
__global__ void moe_cached_reduce_kernel(
    const float* __restrict__ partial,
    const uint32_t* __restrict__ selected_idx,
    const float* __restrict__ selected_prob,
    const uint32_t* __restrict__ expert_slots,
    const float* __restrict__ shared_scale,
    int has_shared,
    int has_shared_gate_weight,
    uint64_t num_experts,
    uint32_t max_slots,
    T* __restrict__ out,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t hidden_size,
    uint8_t* __restrict__ missing_mask) {
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    if (missing_mask != nullptr) {
        const uint64_t assignments = tokens * top_k;
        const size_t mask_stride =
            static_cast<size_t>(blockDim.x) * gridDim.x;
        for (size_t a = static_cast<size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
             a < assignments; a += mask_stride) {
            const uint64_t token = static_cast<uint64_t>(a) / top_k;
            const uint64_t sel = static_cast<uint64_t>(a) % top_k;
            uint32_t pool_slot = 0;
            const bool resident = cached_routed_slot(
                selected_idx, expert_slots, token, sel, top_k, num_experts,
                max_slots, &pool_slot);
            missing_mask[a] = resident ? 0u : 1u;
        }
    }
    const size_t total = static_cast<size_t>(tokens * hidden_size);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t token = static_cast<uint64_t>(index) / hidden_size;
        const uint64_t d = static_cast<uint64_t>(index) % hidden_size;
        float acc = 0.0f;
        for (uint64_t sel = 0; sel < top_k; ++sel) {
            uint32_t pool_slot = 0;
            if (!cached_routed_slot(selected_idx, expert_slots, token, sel,
                                    top_k, num_experts, max_slots,
                                    &pool_slot)) {
                continue;
            }
            acc += selected_prob[token * top_k + sel] *
                   partial[(token * slots + sel) * hidden_size + d];
        }
        if (has_shared != 0) {
            float factor = 1.0f;
            if (has_shared_gate_weight != 0) {
                factor = shared_scale[token];
            }
            acc += partial[(token * slots + top_k) * hidden_size + d] *
                   factor;
        }
        store_float(out + index, acc);
    }
}

template <typename T>
__device__ __forceinline__ void moe_store_f32x8(T* dst, const float a[8]) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a[0], a[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a[2], a[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(a[4], a[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(a[6], a[7]);
        uint4 out;
        out.x = bf16x2_pack_bits(b0);
        out.y = bf16x2_pack_bits(b1);
        out.z = bf16x2_pack_bits(b2);
        out.w = bf16x2_pack_bits(b3);
        *reinterpret_cast<uint4*>(dst) = out;
    } else if constexpr (std::is_same_v<T, __half>) {
        const __half2 b0 = __floats2half2_rn(a[0], a[1]);
        const __half2 b1 = __floats2half2_rn(a[2], a[3]);
        const __half2 b2 = __floats2half2_rn(a[4], a[5]);
        const __half2 b3 = __floats2half2_rn(a[6], a[7]);
        uint4 out;
        out.x = half2_pack_bits(b0);
        out.y = half2_pack_bits(b1);
        out.z = half2_pack_bits(b2);
        out.w = half2_pack_bits(b3);
        *reinterpret_cast<uint4*>(dst) = out;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = static_cast<T>(a[i]);
        }
    }
}

template <typename T>
__device__ __forceinline__ void moe_reduce_half_fixed_t(
    const __half* __restrict__ partial, const float* __restrict__ weights,
    uint64_t token, uint64_t hidden, uint64_t out_stride,
    uint64_t out_offset, T* out) {
    constexpr int kSlots = 9;
    float w[kSlots];
#pragma unroll
    for (int i = 0; i < kSlots; ++i) {
        w[i] = weights[i];
    }
    const size_t token_base =
        static_cast<size_t>(token) * kSlots * hidden;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * 8u;
    for (uint64_t base = static_cast<uint64_t>(threadIdx.x) * 8u;
         base < hidden; base += stride) {
        float acc[8] = {};
#pragma unroll
        for (int sel = 0; sel < kSlots; ++sel) {
            if (w[sel] == 0.0f) {
                continue;
            }
            const uint4 raw = *reinterpret_cast<const uint4*>(
                partial + token_base + static_cast<size_t>(sel) * hidden +
                base);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 h2 =
                    *reinterpret_cast<const __half2*>(&words[i]);
                const float2 f = __half22float2(h2);
                acc[i * 2] = fmaf(w[sel], f.x, acc[i * 2]);
                acc[i * 2 + 1] = fmaf(w[sel], f.y, acc[i * 2 + 1]);
            }
        }
        const uint64_t out_index =
            static_cast<uint64_t>(token) * out_stride + out_offset + base;
        moe_store_f32x8(out + out_index, acc);
    }
}

template <typename T>
__global__ void moe_cached_reduce_half_kernel(
    const __half* __restrict__ partial,
    const uint32_t* __restrict__ selected_idx,
    const float* __restrict__ selected_prob,
    const uint32_t* __restrict__ expert_slots,
    const float* __restrict__ shared_scale,
    int has_shared,
    int has_shared_gate_weight,
    uint64_t num_experts,
    uint32_t max_slots,
    T* __restrict__ out,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t hidden_size,
    uint64_t out_stride,
    uint64_t out_offset) {
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    __shared__ float slot_weights[32];
    const uint32_t tid = threadIdx.x;
    const uint32_t threads = blockDim.x;
    const bool cached_weights = slots <= 32;
    for (uint64_t token = blockIdx.x; token < tokens; token += gridDim.x) {
        if (cached_weights) {
            for (uint64_t i = tid; i < slots; i += threads) {
                float weight = 0.0f;
                if (i < top_k) {
                    uint32_t pool_slot = 0;
                    if (cached_routed_slot(
                            selected_idx, expert_slots, token, i, top_k,
                            num_experts, max_slots, &pool_slot)) {
                        weight = selected_prob[token * top_k + i];
                    }
                } else if (has_shared != 0) {
                    weight = has_shared_gate_weight != 0
                                 ? shared_scale[token]
                                 : 1.0f;
                }
                slot_weights[i] = weight;
            }
            __syncthreads();
        }
        if (cached_weights && top_k == 8 && has_shared != 0) {
            moe_reduce_half_fixed_t<T>(partial, slot_weights, token,
                                       hidden_size, out_stride, out_offset,
                                       out);
        } else {
            const uint64_t pairs = hidden_size >> 1;
            for (uint64_t p = tid; p < pairs; p += threads) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                for (uint64_t sel = 0; sel < slots; ++sel) {
                    float weight = 0.0f;
                    if (cached_weights) {
                        weight = slot_weights[sel];
                    } else if (sel < top_k) {
                        uint32_t pool_slot = 0;
                        if (cached_routed_slot(
                                selected_idx, expert_slots, token, sel, top_k,
                                num_experts, max_slots, &pool_slot)) {
                            weight = selected_prob[token * top_k + sel];
                        }
                    } else if (has_shared != 0) {
                        weight = has_shared_gate_weight != 0
                                     ? shared_scale[token]
                                     : 1.0f;
                    }
                    if (weight == 0.0f) {
                        continue;
                    }
                    const size_t offset = static_cast<size_t>(
                        (token * slots + sel) * hidden_size + p * 2u);
                    const __half2 hv =
                        *reinterpret_cast<const __half2*>(partial + offset);
                    const float2 fv = __half22float2(hv);
                    acc0 = fmaf(weight, fv.x, acc0);
                    acc1 = fmaf(weight, fv.y, acc1);
                }
                const size_t out_index = static_cast<size_t>(
                    token * out_stride + out_offset + p * 2u);
                if constexpr (std::is_same_v<T, __nv_bfloat16>) {
                    const __nv_bfloat162 bv =
                        __floats2bfloat162_rn(acc0, acc1);
                    const uint32_t bits = bf16x2_pack_bits(bv);
                    *reinterpret_cast<uint32_t*>(out + out_index) = bits;
                } else if constexpr (std::is_same_v<T, __half>) {
                    const __half2 hv2 = __floats2half2_rn(acc0, acc1);
                    const uint32_t bits = half2_pack_bits(hv2);
                    *reinterpret_cast<uint32_t*>(out + out_index) = bits;
                } else {
                    out[out_index] = static_cast<T>(acc0);
                    out[out_index + 1] = static_cast<T>(acc1);
                }
            }
        }
        if (cached_weights && token + gridDim.x < tokens) {
            __syncthreads();
        }
    }
}

/* Resolves a cached grouped expert's weight descriptor from the pool slot
 * map. Routed groups with a missing/invalid slot return false so the grouped
 * kernels leave their partial entries untouched (matching the non-grouped
 * cached kernels and the host fallback's missing-slot semantics). */
__device__ __forceinline__ bool cached_group_weight_desc(
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    uint64_t group,
    uint64_t num_experts,
    bool gate_up,
    WeightDesc shared_desc,
    WeightDesc* out) {
    if (group < num_experts) {
        const uint32_t slot = expert_slots[group];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return false;
        }
        *out = make_pool_weight_desc(pool, slot, gate_up);
        return true;
    }
    *out = shared_desc;
    return true;
}

__global__ void moe_cached_group_count_kernel(
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    uint32_t* __restrict__ counts,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t num_experts,
    uint32_t max_slots,
    int has_shared) {
    const uint64_t routed = tokens * top_k;
    const uint64_t total = routed + (has_shared != 0 ? tokens : 0);
    const uint64_t stride =
        static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        if (index < routed) {
            const uint32_t expert = selected_idx[index];
            if (expert < num_experts) {
                const uint32_t slot = expert_slots[expert];
                if (slot != 0xFFFFFFFFu && slot < max_slots) {
                    atomicAdd(&counts[expert], 1u);
                }
            }
        } else {
            atomicAdd(&counts[num_experts], 1u);
        }
    }
}

__global__ void moe_cached_group_scatter_kernel(
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ assignments,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t slots,
    uint64_t num_experts,
    uint32_t max_slots,
    int has_shared) {
    const uint64_t routed = tokens * top_k;
    const uint64_t total = routed + (has_shared != 0 ? tokens : 0);
    const uint64_t stride =
        static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint32_t top_k_u = static_cast<uint32_t>(top_k);
    const uint32_t slots_u = static_cast<uint32_t>(slots);
    for (uint64_t index =
             static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        uint32_t group = 0;
        uint32_t key = 0;
        if (index < routed) {
            const uint32_t expert = selected_idx[index];
            if (expert >= num_experts) {
                continue;
            }
            const uint32_t slot = expert_slots[expert];
            if (slot == 0xFFFFFFFFu || slot >= max_slots) {
                continue;
            }
            const uint32_t token = static_cast<uint32_t>(index / top_k_u);
            const uint32_t rank =
                static_cast<uint32_t>(index - static_cast<uint64_t>(token) *
                                              top_k_u);
            key = token * slots_u + rank;
            group = expert;
        } else {
            const uint32_t token = static_cast<uint32_t>(index - routed);
            key = token * slots_u + top_k_u;
            group = static_cast<uint32_t>(num_experts);
        }
        const uint32_t position = atomicAdd(&cursor[group], 1u);
        assignments[position] = key;
    }
}

/* Single-block grouping kernel for the fused FP4 path: builds offsets and
 * assignments from selected_idx in one launch (shared histogram instead of
 * memset + count + prefix + scatter kernel chain). */
__global__ void moe_fused_group_build_kernel(
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ assignments,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t slots,
    uint64_t num_experts,
    uint32_t max_slots,
    int has_shared,
    uint64_t groups) {
    /* Shared layout: hist[groups] followed by cursor[groups]. */
    extern __shared__ uint32_t shared_hist[];
    uint32_t* hist = shared_hist;
    uint32_t* cursor = shared_hist + groups;
    const uint32_t tid = threadIdx.x;
    const uint32_t threads = blockDim.x;
    for (uint64_t g = tid; g < groups; g += threads) {
        hist[g] = 0u;
    }
    __syncthreads();
    const uint64_t routed = tokens * top_k;
    const uint64_t total = routed + (has_shared != 0 ? tokens : 0);
    const uint32_t top_k_u = static_cast<uint32_t>(top_k);
    for (uint64_t index = tid; index < total; index += threads) {
        if (index < routed) {
            const uint32_t expert = selected_idx[index];
            if (expert < num_experts) {
                const uint32_t slot = expert_slots[expert];
                if (slot != 0xFFFFFFFFu && slot < max_slots) {
                    atomicAdd(&hist[expert], 1u);
                }
            }
        } else {
            atomicAdd(&hist[num_experts], 1u);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t running = 0u;
        for (uint64_t g = 0; g < groups; ++g) {
            offsets[g] = running;
            cursor[g] = running;
            running += hist[g];
        }
        offsets[groups] = running;
    }
    __syncthreads();
    for (uint64_t index = tid; index < total; index += threads) {
        uint32_t group = 0u;
        uint32_t key = 0u;
        if (index < routed) {
            const uint32_t expert = selected_idx[index];
            if (expert >= num_experts) {
                continue;
            }
            const uint32_t slot = expert_slots[expert];
            if (slot == 0xFFFFFFFFu || slot >= max_slots) {
                continue;
            }
            const uint32_t token =
                static_cast<uint32_t>(index / top_k_u);
            const uint32_t rank =
                static_cast<uint32_t>(index - static_cast<uint64_t>(token) *
                                                  top_k_u);
            key = token * static_cast<uint32_t>(slots) + rank;
            group = expert;
        } else {
            const uint32_t token = static_cast<uint32_t>(index - routed);
            key = token * static_cast<uint32_t>(slots) + top_k_u;
            group = static_cast<uint32_t>(num_experts);
        }
        const uint32_t position = atomicAdd(&cursor[group], 1u);
        assignments[position] = key;
    }
}

template <typename T>
__global__ void moe_cached_gate_up_grouped_kernel(
    const T* __restrict__ hidden,
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    WeightDesc shared_gate_up,
    int has_shared,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ mid,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1 : 0);
    const uint64_t max_rows =
        has_shared != 0 && shared_intermediate > intermediate
            ? shared_intermediate
            : intermediate;
    if (max_rows == 0 || groups == 0 || slots == 0) {
        return;
    }
    const uint64_t row_blocks = (max_rows + warps - 1) / warps;
    const uint64_t total_work = groups * row_blocks;
    const uint32_t slots_u = static_cast<uint32_t>(slots);
    for (uint64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const uint64_t group = work / row_blocks;
        const uint64_t row_block = work - group * row_blocks;
        const uint64_t begin = offsets[group];
        const uint64_t count = offsets[group + 1] - begin;
        if (count == 0) {
            continue;
        }
        const uint64_t row_index = row_block * warps + warp;
        WeightDesc desc{};
        if (!cached_group_weight_desc(pool, expert_slots, group,
                                      num_experts, true, shared_gate_up,
                                      &desc)) {
            continue;
        }
        uint64_t rows = intermediate;
        uint64_t stride = intermediate;
        if (group >= num_experts) {
            rows = shared_intermediate;
            stride = shared_intermediate;
        }
        if (row_index >= rows) {
            continue;
        }
        for (uint64_t tile_start = 0; tile_start < count;
             tile_start += kMoeQuantGroupTile) {
            const uint64_t remaining = count - tile_start;
            const int tile_count =
                remaining < static_cast<uint64_t>(kMoeQuantGroupTile)
                    ? static_cast<int>(remaining)
                    : kMoeQuantGroupTile;
            uint32_t keys[kMoeQuantGroupTile];
            const T* x_ptrs[kMoeQuantGroupTile];
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                keys[t] = 0u;
                x_ptrs[t] = hidden;
            }
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                if (t < tile_count) {
                    const uint32_t key =
                        assignments[begin + tile_start + t];
                    keys[t] = key;
                    const uint32_t token = key / slots_u;
                    x_ptrs[t] =
                        hidden + static_cast<uint64_t>(token) * hidden_size;
                }
            }
            float gate[kMoeQuantGroupTile];
            float up[kMoeQuantGroupTile];
            warp_dot_gate_up_multi<T, kMoeQuantGroupTile>(
                desc, row_index, stride + row_index, hidden_size, x_ptrs,
                tile_count, lane, gate, up);
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                    if (t < tile_count) {
                        mid[static_cast<uint64_t>(keys[t]) * max_intermediate +
                            row_index] = silu_f32(gate[t]) * up[t];
                    }
                }
            }
        }
    }
}

__global__ void moe_cached_down_grouped_kernel(
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    WeightDesc shared_down,
    int has_shared,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned sub_lane = lane & 15u;
    const unsigned half = lane >> 4;
    const uint64_t groups = num_experts + (has_shared != 0 ? 1 : 0);
    if (hidden_size == 0 || groups == 0) {
        return;
    }
    const uint64_t row_pairs = (hidden_size + 1) / 2;
    const uint64_t row_blocks = (row_pairs + warps - 1) / warps;
    const uint64_t total_work = groups * row_blocks;
    for (uint64_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const uint64_t group = work / row_blocks;
        const uint64_t row_block = work - group * row_blocks;
        const uint64_t begin = offsets[group];
        const uint64_t count = offsets[group + 1] - begin;
        if (count == 0) {
            continue;
        }
        const uint64_t pair = row_block * warps + warp;
        if (pair >= row_pairs) {
            continue;
        }
        const uint64_t d = pair * 2 + half;
        const bool valid_row = d < hidden_size;
        const uint64_t compute_row = valid_row ? d : 0;
        WeightDesc desc{};
        if (!cached_group_weight_desc(pool, expert_slots, group,
                                      num_experts, false, shared_down,
                                      &desc)) {
            continue;
        }
        uint64_t width = intermediate;
        if (group >= num_experts) {
            width = shared_intermediate;
        }
        for (uint64_t tile_start = 0; tile_start < count;
             tile_start += kMoeQuantGroupTile) {
            const uint64_t remaining = count - tile_start;
            const int tile_count =
                remaining < static_cast<uint64_t>(kMoeQuantGroupTile)
                    ? static_cast<int>(remaining)
                    : kMoeQuantGroupTile;
            uint32_t keys[kMoeQuantGroupTile];
            const float* mid_ptrs[kMoeQuantGroupTile];
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                keys[t] = 0u;
                mid_ptrs[t] = mid;
            }
#pragma unroll
            for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                if (t < tile_count) {
                    const uint32_t key =
                        assignments[begin + tile_start + t];
                    keys[t] = key;
                    mid_ptrs[t] =
                        mid + static_cast<uint64_t>(key) * max_intermediate;
                }
            }
            float dot[kMoeQuantGroupTile];
            halfwarp_dot_weight_row_multi<float, kMoeQuantGroupTile>(
                desc, compute_row, width, mid_ptrs, tile_count, sub_lane, dot);
            if (valid_row && sub_lane == 0) {
#pragma unroll
                for (int t = 0; t < kMoeQuantGroupTile; ++t) {
                    if (t < tile_count) {
                        partial[static_cast<uint64_t>(keys[t]) * hidden_size +
                                d] = dot[t];
                    }
                }
            }
        }
    }
}

/* Routed-expert NVFP4 prefill kernels using BF16 MMA. Each block owns one
 * expert and 16 output channels and iterates the expert's assignment list in
 * tiles of 16 token rows. Weight fragments are unpacked with the same layout
 * as nvfp4_mma so each fragment serves every token row in the tile. */
constexpr int kMoeMmaTiles = 2;
constexpr int kMoeMmaTokenRows = kMoeMmaTiles * 8;

__device__ __forceinline__ uint2 pack_bf16x4(float a, float b, float c,
                                             float d) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
    return make_uint2(bf16x2_pack_bits(lo), bf16x2_pack_bits(hi));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float d[4], uint2 low,
                                                  uint2 high, uint2 x) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(low.x), "r"(high.x), "r"(low.y), "r"(high.y), "r"(x.x),
          "r"(x.y));
}

__global__ void moe_cached_gate_up_grouped_nvfp4_mma(
    const __nv_bfloat16* __restrict__ hidden,
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ mid,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
#if __CUDA_ARCH__ >= 800
    const uint64_t expert = blockIdx.x;
    const uint64_t channel_base = static_cast<uint64_t>(blockIdx.y) * 16;
    if (expert >= num_experts || slots == 0 || intermediate % 16 != 0) {
        return;
    }
    const uint32_t slot = expert_slots[expert];
    if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
        return;
    }
    const uint64_t begin = offsets[expert];
    const uint64_t end = offsets[expert + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const WeightDesc weight = make_pool_weight_desc(pool, slot, true);
    const auto* codes = reinterpret_cast<const uint2*>(weight.qdata);
    const auto* scales = reinterpret_cast<const uint8_t*>(weight.scales);
    const uint64_t k = hidden_size;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row_lane = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const uint64_t row_gate = channel_base;
    const uint64_t row_up = intermediate + channel_base;
    __shared__ uint32_t tile_keys[kMoeMmaTokenRows];
    __shared__ float scratch_g[kMoeMmaTiles][8][4][32];
    __shared__ float scratch_u[kMoeMmaTiles][8][4][32];
    for (uint64_t tile_base = 0; tile_base < count;
         tile_base += kMoeMmaTokenRows) {
        const uint64_t remaining = count - tile_base;
        const int tile_count =
            remaining < static_cast<uint64_t>(kMoeMmaTokenRows)
                ? static_cast<int>(remaining)
                : kMoeMmaTokenRows;
        if (threadIdx.x < kMoeMmaTokenRows) {
            tile_keys[threadIdx.x] =
                static_cast<int>(threadIdx.x) < tile_count
                    ? assignments[begin + tile_base + threadIdx.x]
                    : 0u;
        }
        __syncthreads();
        float dg[kMoeMmaTiles][4] = {};
        float du[kMoeMmaTiles][4] = {};
        for (uint64_t col = warp * 64 + pair * 16; col < k; col += 512) {
            const uint64_t index_g = ((row_gate + row_lane) * k + col) >> 4;
            const uint64_t index_u = ((row_up + row_lane) * k + col) >> 4;
            const uint64_t half_k = k >> 1;
            const uint2 q0g = codes[index_g];
            const uint2 q1g = codes[index_g + half_k];
            const uint2 q0u = codes[index_u];
            const uint2 q1u = codes[index_u + half_k];
            const float sg0 = native_decode_e4m3(scales[index_g]);
            const float sg1 = native_decode_e4m3(scales[index_g + half_k]);
            const float su0 = native_decode_e4m3(scales[index_u]);
            const float su1 = native_decode_e4m3(scales[index_u + half_k]);
            uint2 act[kMoeMmaTiles][4];
#pragma unroll
            for (int t = 0; t < kMoeMmaTiles; ++t) {
                const unsigned pos =
                    static_cast<unsigned>(t * 8) + row_lane;
                const uint32_t key = tile_keys[pos];
                const uint64_t token = static_cast<uint64_t>(key) / slots;
                const auto* ptr = reinterpret_cast<const uint4*>(
                    hidden + token * k + col);
                const uint4 first = ptr[0];
                const uint4 last = ptr[1];
                act[t][0] = make_uint2(first.x, first.y);
                act[t][1] = make_uint2(first.z, first.w);
                act[t][2] = make_uint2(last.x, last.y);
                act[t][3] = make_uint2(last.z, last.w);
            }
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                const unsigned shift = (slice & 1) * 16;
                const uint32_t gx0 = slice < 2 ? q0g.x : q0g.y;
                const uint32_t gx1 = slice < 2 ? q1g.x : q1g.y;
                const uint32_t ux0 = slice < 2 ? q0u.x : q0u.y;
                const uint32_t ux1 = slice < 2 ? q1u.x : q1u.y;
                const uint2 low_g = nvfp4_fragment(gx0 >> shift, sg0);
                const uint2 high_g = nvfp4_fragment(gx1 >> shift, sg1);
                const uint2 low_u = nvfp4_fragment(ux0 >> shift, su0);
                const uint2 high_u = nvfp4_fragment(ux1 >> shift, su1);
#pragma unroll
                for (int t = 0; t < kMoeMmaTiles; ++t) {
                    mma_bf16_m16n8k16(dg[t], low_g, high_g, act[t][slice]);
                    mma_bf16_m16n8k16(du[t], low_u, high_u, act[t][slice]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kMoeMmaTiles; ++t) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scratch_g[t][warp][j][lane] = dg[t][j];
                scratch_u[t][warp][j][lane] = du[t][j];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned fragment = warp; fragment < kMoeMmaTiles * 4;
             fragment += 8) {
            const unsigned t = fragment / 4;
            const unsigned j = fragment % 4;
            const unsigned pos = t * 8 + pair * 2 + (j & 1);
            if (static_cast<int>(pos) < tile_count) {
                const uint32_t key = tile_keys[pos];
                const uint64_t channel =
                    channel_base + row_lane + (j >= 2 ? 8 : 0);
                float gate = 0.0f;
                float up = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    gate += scratch_g[t][2 * i][j][lane] +
                            scratch_g[t][2 * i + 1][j][lane];
                    up += scratch_u[t][2 * i][j][lane] +
                          scratch_u[t][2 * i + 1][j][lane];
                }
                gate *= weight.global_scale;
                up *= weight.global_scale;
                mid[static_cast<uint64_t>(key) * max_intermediate + channel] =
                    silu_f32(gate) * up;
            }
        }
        __syncthreads();
    }
#endif
}

__global__ void moe_cached_down_grouped_nvfp4_mma(
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t num_experts,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
#if __CUDA_ARCH__ >= 800
    const uint64_t expert = blockIdx.x;
    const uint64_t channel_base = static_cast<uint64_t>(blockIdx.y) * 16;
    if (expert >= num_experts || slots == 0 || hidden_size % 16 != 0) {
        return;
    }
    const uint32_t slot = expert_slots[expert];
    if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
        return;
    }
    const uint64_t begin = offsets[expert];
    const uint64_t end = offsets[expert + 1];
    if (end <= begin) {
        return;
    }
    const uint64_t count = end - begin;
    const WeightDesc weight = make_pool_weight_desc(pool, slot, false);
    const auto* codes = reinterpret_cast<const uint2*>(weight.qdata);
    const auto* scales = reinterpret_cast<const uint8_t*>(weight.scales);
    const uint64_t k = intermediate;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row_lane = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    __shared__ uint32_t tile_keys[kMoeMmaTokenRows];
    __shared__ float scratch[kMoeMmaTiles][8][4][32];
    for (uint64_t tile_base = 0; tile_base < count;
         tile_base += kMoeMmaTokenRows) {
        const uint64_t remaining = count - tile_base;
        const int tile_count =
            remaining < static_cast<uint64_t>(kMoeMmaTokenRows)
                ? static_cast<int>(remaining)
                : kMoeMmaTokenRows;
        if (threadIdx.x < kMoeMmaTokenRows) {
            tile_keys[threadIdx.x] =
                static_cast<int>(threadIdx.x) < tile_count
                    ? assignments[begin + tile_base + threadIdx.x]
                    : 0u;
        }
        __syncthreads();
        float d[kMoeMmaTiles][4] = {};
        for (uint64_t col = warp * 64 + pair * 16; col < k; col += 512) {
            const uint64_t index = ((channel_base + row_lane) * k + col) >> 4;
            const uint64_t half_k = k >> 1;
            const uint2 q0 = codes[index];
            const uint2 q1 = codes[index + half_k];
            const float s0 = native_decode_e4m3(scales[index]);
            const float s1 = native_decode_e4m3(scales[index + half_k]);
            uint2 act[kMoeMmaTiles][4];
#pragma unroll
            for (int t = 0; t < kMoeMmaTiles; ++t) {
                const unsigned pos =
                    static_cast<unsigned>(t * 8) + row_lane;
                const uint32_t key = tile_keys[pos];
                const auto* src = mid +
                                  static_cast<uint64_t>(key) * max_intermediate +
                                  col;
                const float4 v0 = *reinterpret_cast<const float4*>(src);
                const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
                const float4 v2 = *reinterpret_cast<const float4*>(src + 8);
                const float4 v3 = *reinterpret_cast<const float4*>(src + 12);
                act[t][0] = pack_bf16x4(v0.x, v0.y, v0.z, v0.w);
                act[t][1] = pack_bf16x4(v1.x, v1.y, v1.z, v1.w);
                act[t][2] = pack_bf16x4(v2.x, v2.y, v2.z, v2.w);
                act[t][3] = pack_bf16x4(v3.x, v3.y, v3.z, v3.w);
            }
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                const unsigned shift = (slice & 1) * 16;
                const uint32_t x0 = slice < 2 ? q0.x : q0.y;
                const uint32_t x1 = slice < 2 ? q1.x : q1.y;
                const uint2 low = nvfp4_fragment(x0 >> shift, s0);
                const uint2 high = nvfp4_fragment(x1 >> shift, s1);
#pragma unroll
                for (int t = 0; t < kMoeMmaTiles; ++t) {
                    mma_bf16_m16n8k16(d[t], low, high, act[t][slice]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kMoeMmaTiles; ++t) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scratch[t][warp][j][lane] = d[t][j];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned fragment = warp; fragment < kMoeMmaTiles * 4;
             fragment += 8) {
            const unsigned t = fragment / 4;
            const unsigned j = fragment % 4;
            const unsigned pos = t * 8 + pair * 2 + (j & 1);
            if (static_cast<int>(pos) < tile_count) {
                const uint32_t key = tile_keys[pos];
                const uint64_t channel =
                    channel_base + row_lane + (j >= 2 ? 8 : 0);
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum += scratch[t][2 * i][j][lane] +
                           scratch[t][2 * i + 1][j][lane];
                }
                partial[static_cast<uint64_t>(key) * hidden_size + channel] =
                    sum * weight.global_scale;
            }
        }
        __syncthreads();
    }
#endif
}


/* ---------------------------------------------------------------------------
 * High-throughput grouped/small-batch BF16 MMA MoE kernels.
 *
 * The weight matrix is staged in registers and reused across a token tile
 * (up to kTokenTiles*8 assignments) and kChannelGroups*16 output channels.
 * NVFP4 groups (16 weights) and BLOCK_SCALED INT4 groups (32 weights) decode
 * into the same BF16 MMA fragment layout (K permuted identically in both
 * operands). Epilogue reductions run in shared memory per 8-token tile.
 * ------------------------------------------------------------------------- */
constexpr int kMoeMmaPrefillChannelGroups = 1;
constexpr int kMoeMmaPrefillTokenTiles = 4;
constexpr int kMoeMmaDownChannelGroups = 4;
constexpr int kMoeMmaDownTokenTiles = 4;
constexpr int kMoeMmaSmallTokenTiles = 1;
constexpr int kMoeMmaSmallChannelGroups = 1;
constexpr int kMoeMmaSmallDownChannelGroups = 4;
constexpr uint64_t kMoeSmallBatchMaxTokens = 16;
constexpr int kMoeSmallMaxAssignments = 128;

__device__ __forceinline__ float moe_fast_silu_f32(float value) {
    return value / (1.0f + __expf(-value));
}

__device__ __forceinline__ float moe_fast_sigmoid_f32(float value) {
    return 1.0f / (1.0f + __expf(-value));
}

__device__ __forceinline__ uint2 moe_int4_bf16_fragment(uint32_t packed,
                                                        float scale) {
    const uint32_t n0 = packed & 0xFu;
    const uint32_t n1 = (packed >> 4) & 0xFu;
    const uint32_t n2 = (packed >> 8) & 0xFu;
    const uint32_t n3 = (packed >> 12) & 0xFu;
    const float q0 = static_cast<float>(static_cast<int>(n0 ^ 8u) - 8) * scale;
    const float q1 = static_cast<float>(static_cast<int>(n1 ^ 8u) - 8) * scale;
    const float q2 = static_cast<float>(static_cast<int>(n2 ^ 8u) - 8) * scale;
    const float q3 = static_cast<float>(static_cast<int>(n3 ^ 8u) - 8) * scale;
    const __nv_bfloat162 lo = __floats2bfloat162_rn(q0, q1);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(q2, q3);
    return make_uint2(bf16x2_pack_bits(lo), bf16x2_pack_bits(hi));
}

template <bool kNvfp4>
__device__ __forceinline__ void moe_load_weight_row16(const WeightDesc& w,
                                                      uint64_t row,
                                                      uint64_t cols,
                                                      uint64_t col,
                                                      uint2* out_codes,
                                                      float* out_scale) {
    const uint8_t* ptr =
        w.qdata + row * (cols >> 1) + (col >> 1);
    *out_codes = *reinterpret_cast<const uint2*>(ptr);
    if constexpr (kNvfp4) {
        const auto* scales = reinterpret_cast<const uint8_t*>(w.scales);
        *out_scale =
            native_decode_e4m3(scales[row * (cols >> 4) + (col >> 4)]);
    } else {
        *out_scale = f16_bits_to_f32(
            w.scales[row * (cols >> 5) + (col >> 5)]);
    }
}

struct MoeFragPair {
    uint2 hi;
    uint2 lo;
};

__device__ __forceinline__ uint2 bf16x2_pair_bits(float a, float b,
                                                  uint2* out_lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    if (out_lo != nullptr) {
        const __nv_bfloat16 ha = __low2bfloat16(h);
        const __nv_bfloat16 hb = __high2bfloat16(h);
        const __nv_bfloat162 l =
            __floats2bfloat162_rn(a - __bfloat162float(ha),
                                  b - __bfloat162float(hb));
        *out_lo = make_uint2(bf16x2_pack_bits(l), 0u);
    }
    return make_uint2(bf16x2_pack_bits(h), 0u);
}

__device__ __forceinline__ uint2 moe_nvfp4_fragment_fast(uint32_t packed,
                                                          float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint32_t h0 = 0u, h1 = 0u;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0; cvt.rn.bf16x2.e2m1x2 %1, b1; }"
        : "=r"(h0), "=r"(h1)
        : "r"(packed));
    const __nv_bfloat162 hs = __float2bfloat162_rn(scale);
    const __nv_bfloat162 p0 =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), hs);
    const __nv_bfloat162 p1 =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), hs);
    return make_uint2(bf16x2_pack_bits(p0), bf16x2_pack_bits(p1));
#else
    return nvfp4_fragment(packed, scale);
#endif
}

__device__ __forceinline__ uint32_t moe_e4m3_to_bf16x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint32_t out = 0u;
    const uint32_t packed = static_cast<uint32_t>(byte) |
                            (static_cast<uint32_t>(byte) << 8);
    asm("{ .reg .b16 h; cvt.u16.u32 h, %1; cvt.rn.bf16x2.e4m3x2 %0, h; }"
        : "=r"(out)
        : "r"(packed));
    return out;
#else
    const __nv_bfloat162 b = __float2bfloat162_rn(
        native_decode_e4m3(byte));
    return bf16x2_pack_bits(b);
#endif
}

__device__ __forceinline__ uint2 moe_nvfp4_fragment_bf(
    uint32_t packed, uint32_t scale_bf16x2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint32_t h0 = 0u, h1 = 0u;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0; cvt.rn.bf16x2.e2m1x2 %1, b1; }"
        : "=r"(h0), "=r"(h1)
        : "r"(packed));
    const __nv_bfloat162 hs =
        *reinterpret_cast<const __nv_bfloat162*>(&scale_bf16x2);
    const __nv_bfloat162 p0 =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), hs);
    const __nv_bfloat162 p1 =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), hs);
    return make_uint2(bf16x2_pack_bits(p0), bf16x2_pack_bits(p1));
#else
    const __nv_bfloat162 sb =
        *reinterpret_cast<const __nv_bfloat162*>(&scale_bf16x2);
    return moe_nvfp4_fragment_fast(packed,
                                   __bfloat162float(__low2bfloat16(sb)));
#endif
}

template <bool kNvfp4>
__device__ __forceinline__ void moe_load_weight_row16_bf(
    const WeightDesc& w,
    uint64_t row,
    uint64_t cols,
    uint64_t col,
    uint2* out_codes,
    uint32_t* out_scale_bf,
    float* out_scale) {
    const uint8_t* ptr = w.qdata + row * (cols >> 1) + (col >> 1);
    *out_codes = *reinterpret_cast<const uint2*>(ptr);
    if constexpr (kNvfp4) {
        const auto* scales = reinterpret_cast<const uint8_t*>(w.scales);
        *out_scale_bf = moe_e4m3_to_bf16x2(
            scales[row * (cols >> 4) + (col >> 4)]);
    } else {
        *out_scale =
            f16_bits_to_f32(w.scales[row * (cols >> 5) + (col >> 5)]);
    }
}

template <bool kNvfp4>
__device__ __forceinline__ MoeFragPair moe_weight_fragment_split(uint32_t packed,
                                                                 float scale) {
    if constexpr (kNvfp4) {
        return {moe_nvfp4_fragment_fast(packed, scale), make_uint2(0u, 0u)};
    } else {
        const uint32_t n0 = packed & 0xFu;
        const uint32_t n1 = (packed >> 4) & 0xFu;
        const uint32_t n2 = (packed >> 8) & 0xFu;
        const uint32_t n3 = (packed >> 12) & 0xFu;
        const float q0 = static_cast<float>(static_cast<int>(n0 ^ 8u) - 8) * scale;
        const float q1 = static_cast<float>(static_cast<int>(n1 ^ 8u) - 8) * scale;
        const float q2 = static_cast<float>(static_cast<int>(n2 ^ 8u) - 8) * scale;
        const float q3 = static_cast<float>(static_cast<int>(n3 ^ 8u) - 8) * scale;
        uint2 lo0 = make_uint2(0u, 0u), lo1 = make_uint2(0u, 0u);
        const uint2 hi0 = bf16x2_pair_bits(q0, q1, &lo0);
        const uint2 hi1 = bf16x2_pair_bits(q2, q3, &lo1);
        return {make_uint2(hi0.x, hi1.x), make_uint2(lo0.x, lo1.x)};
    }
}

__device__ __forceinline__ void moe_mid_bf16_split(const float* ptr,
                                                   uint2* out_hi,
                                                   uint2* out_lo) {
    const float4 v = *reinterpret_cast<const float4*>(ptr);
    uint2 lo0 = make_uint2(0u, 0u), lo1 = make_uint2(0u, 0u);
    const uint2 hi0 = bf16x2_pair_bits(v.x, v.y, &lo0);
    const uint2 hi1 = bf16x2_pair_bits(v.z, v.w, &lo1);
    *out_hi = make_uint2(hi0.x, hi1.x);
    *out_lo = make_uint2(lo0.x, lo1.x);
}

/* The small-batch MoE path stores each mid element as a packed pair of the
 * high and low BF16 parts of its FP32 value, letting the down kernel skip the
 * per-block FP32 split conversion repeated across every output channel tile. */
__device__ __forceinline__ void moe_mid_bf16_packed_split(const float* ptr,
                                                          uint2* out_hi,
                                                          uint2* out_lo) {
    const uint4 packed = *reinterpret_cast<const uint4*>(ptr);
    *out_hi = make_uint2(__byte_perm(packed.x, packed.y, 0x5410),
                         __byte_perm(packed.z, packed.w, 0x5410));
    *out_lo = make_uint2(__byte_perm(packed.x, packed.y, 0x7632),
                         __byte_perm(packed.z, packed.w, 0x7632));
}

__device__ __forceinline__ uint2 moe_nvfp4_fragment_bf_raw(
    uint32_t packed, uint32_t scale_bf16x2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint32_t h0 = 0u, h1 = 0u;
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0; cvt.rn.bf16x2.e2m1x2 %1, b1; }"
        : "=r"(h0), "=r"(h1)
        : "r"(packed));
    const __nv_bfloat162 hs =
        *reinterpret_cast<const __nv_bfloat162*>(&scale_bf16x2);
    const __nv_bfloat162 p0 =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), hs);
    const __nv_bfloat162 p1 =
        __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), hs);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&p0),
                      *reinterpret_cast<const uint32_t*>(&p1));
#else
    return moe_nvfp4_fragment_bf(packed, scale_bf16x2);
#endif
}

template <bool kNvfp4, int kChannelGroups, int kTokenTiles, bool kSkipInvalid,
          bool kTokenIndexedMid = false>
__device__ __forceinline__ void moe_gate_up_mma_compute(
    const __nv_bfloat16* __restrict__ hidden,
    const WeightDesc& weight,
    uint64_t rows,
    uint64_t k,
    uint64_t channel_base,
    const uint32_t* __restrict__ keys,
    uint64_t count,
    uint64_t slots,
    float* __restrict__ mid,
    uint64_t max_intermediate,
    uint32_t* tile_keys,
    uint32_t* tile_tokens,
    float* scratch_g,
    float* scratch_u) {
#if __CUDA_ARCH__ >= 800
    constexpr int kTileRows = kTokenTiles * 8;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row_lane = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const float out_scale = kNvfp4 ? weight.global_scale : 1.0f;
    for (uint64_t tile_base = 0; tile_base < count;
         tile_base += kTileRows) {
        const uint64_t remaining = count - tile_base;
        const int tile_count =
            remaining < static_cast<uint64_t>(kTileRows)
                ? static_cast<int>(remaining)
                : kTileRows;
        const int active_tiles = (tile_count + 7) >> 3;
        if (threadIdx.x < kTileRows) {
            uint32_t key = 0u;
            uint32_t token = 0u;
            if (static_cast<int>(threadIdx.x) < tile_count) {
                key = keys[tile_base + threadIdx.x];
                token = static_cast<uint32_t>(
                    static_cast<uint64_t>(key) / slots);
            }
            tile_keys[threadIdx.x] = key;
            tile_tokens[threadIdx.x] = token;
        }
        __syncthreads();
        float dg[kChannelGroups][kTokenTiles][4] = {};
        float du[kChannelGroups][kTokenTiles][4] = {};
        const __nv_bfloat16* xbase[kTokenTiles];
        [[maybe_unused]] bool valid_col[kTokenTiles];
#pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            xbase[t] =
                hidden + static_cast<uint64_t>(tile_tokens[t * 8 + row_lane]) *
                             k;
            if constexpr (kSkipInvalid && kTokenTiles > 1) {
                valid_col[t] =
                    (static_cast<int>(t * 8 + row_lane) < tile_count);
            }
        }
        for (uint64_t col = warp * 64 + pair * 16; col < k; col += 512) {
            uint2 qg0[kChannelGroups], qg1[kChannelGroups];
            uint2 qu0[kChannelGroups], qu1[kChannelGroups];
            float sg0[kChannelGroups], sg1[kChannelGroups];
            float su0[kChannelGroups], su1[kChannelGroups];
            uint32_t sg0b[kChannelGroups], sg1b[kChannelGroups];
            uint32_t su0b[kChannelGroups], su1b[kChannelGroups];
#pragma unroll
            for (int c = 0; c < kChannelGroups; ++c) {
                const uint64_t rbase = channel_base + c * 16 + row_lane;
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rbase, k, col, &qg0[c], &sg0b[c], &sg0[c]);
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rbase + 8, k, col, &qg1[c], &sg1b[c], &sg1[c]);
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rows + rbase, k, col, &qu0[c], &su0b[c], &su0[c]);
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rows + rbase + 8, k, col, &qu1[c], &su1b[c],
                    &su1[c]);
            }
            uint2 act_cache[4];
            if constexpr (kSkipInvalid && kTokenTiles == 1) {
                // One token tile: the eight rows are always fully covered, so
                // invalid lanes (tile_tokens == 0) safely load token zero's row
                // and their MMA columns are discarded by the epilogue.
                const uint4* ap =
                    reinterpret_cast<const uint4*>(xbase[0] + col);
                const uint4 first = ap[0];
                const uint4 last = ap[1];
                act_cache[0] = make_uint2(first.x, first.y);
                act_cache[1] = make_uint2(first.z, first.w);
                act_cache[2] = make_uint2(last.x, last.y);
                act_cache[3] = make_uint2(last.z, last.w);
            }
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                const unsigned shift = (slice & 1) * 16;
                const bool upper = slice >= 2;
                MoeFragPair lgf[kChannelGroups], hgf[kChannelGroups];
                MoeFragPair luf[kChannelGroups], huf[kChannelGroups];
#pragma unroll
                for (int c = 0; c < kChannelGroups; ++c) {
                    const uint32_t gx0 =
                        (upper ? qg0[c].y : qg0[c].x) >> shift;
                    const uint32_t gx1 =
                        (upper ? qg1[c].y : qg1[c].x) >> shift;
                    const uint32_t ux0 =
                        (upper ? qu0[c].y : qu0[c].x) >> shift;
                    const uint32_t ux1 =
                        (upper ? qu1[c].y : qu1[c].x) >> shift;
                    if constexpr (kNvfp4) {
                        lgf[c] = {moe_nvfp4_fragment_bf(gx0 & 0xFFFFu, sg0b[c]),
                                  make_uint2(0u, 0u)};
                        hgf[c] = {moe_nvfp4_fragment_bf(gx1 & 0xFFFFu, sg1b[c]),
                                  make_uint2(0u, 0u)};
                        luf[c] = {moe_nvfp4_fragment_bf(ux0 & 0xFFFFu, su0b[c]),
                                  make_uint2(0u, 0u)};
                        huf[c] = {moe_nvfp4_fragment_bf(ux1 & 0xFFFFu, su1b[c]),
                                  make_uint2(0u, 0u)};
                    } else {
                        lgf[c] = moe_weight_fragment_split<kNvfp4>(gx0 & 0xFFFFu, sg0[c]);
                        hgf[c] = moe_weight_fragment_split<kNvfp4>(gx1 & 0xFFFFu, sg1[c]);
                        luf[c] = moe_weight_fragment_split<kNvfp4>(ux0 & 0xFFFFu, su0[c]);
                        huf[c] = moe_weight_fragment_split<kNvfp4>(ux1 & 0xFFFFu, su1[c]);
                    }
                }
                const uint64_t act_col =
                    col + static_cast<uint64_t>(slice) * 4;
#pragma unroll
                for (int t = 0; t < kTokenTiles; ++t) {
                    if (t < active_tiles) {
                        uint2 act;
                        if constexpr (kSkipInvalid && kTokenTiles == 1) {
                            act = act_cache[slice];
                        } else if constexpr (kSkipInvalid) {
                            act = make_uint2(0u, 0u);
                            if (valid_col[t]) {
                                act = *reinterpret_cast<const uint2*>(
                                    xbase[t] + act_col);
                            }
                        } else {
                            act = *reinterpret_cast<const uint2*>(
                                xbase[t] + act_col);
                        }
#pragma unroll
                        for (int c = 0; c < kChannelGroups; ++c) {
                            mma_bf16_m16n8k16(dg[c][t], lgf[c].hi, hgf[c].hi, act);
                            mma_bf16_m16n8k16(du[c][t], luf[c].hi, huf[c].hi, act);
                            if constexpr (!kNvfp4) {
                                mma_bf16_m16n8k16(dg[c][t], lgf[c].lo, hgf[c].lo, act);
                                mma_bf16_m16n8k16(du[c][t], luf[c].lo, huf[c].lo, act);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < active_tiles) {
#pragma unroll
                for (int c = 0; c < kChannelGroups; ++c) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        scratch_g[warp * 128 + j * 32 + lane] = dg[c][t][j];
                        scratch_u[warp * 128 + j * 32 + lane] = du[c][t][j];
                    }
                    __syncthreads();
                    if (warp < 4) {
                        const unsigned j = warp;
                        const unsigned pos = t * 8 + pair * 2 + (j & 1);
                        if (pos < static_cast<unsigned>(tile_count)) {
                            const uint32_t key = tile_keys[pos];
                            const uint32_t token = tile_tokens[pos];
                            const uint64_t row_index =
                                kTokenIndexedMid
                                    ? static_cast<uint64_t>(token)
                                    : static_cast<uint64_t>(key);
                            const uint64_t channel =
                                channel_base + c * 16 + row_lane +
                                (j >= 2 ? 8 : 0);
                            float gate = 0.0f;
                            float up = 0.0f;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                gate += scratch_g[(2 * i) * 128 + j * 32 + lane] +
                                        scratch_g[(2 * i + 1) * 128 + j * 32 + lane];
                                up += scratch_u[(2 * i) * 128 + j * 32 + lane] +
                                      scratch_u[(2 * i + 1) * 128 + j * 32 + lane];
                            }
                            gate *= out_scale;
                            up *= out_scale;
                            const float value = moe_fast_silu_f32(gate) * up;
                            if constexpr (kSkipInvalid) {
                                const __nv_bfloat16 hi =
                                    __float2bfloat16_rn(value);
                                const __nv_bfloat16 lo = __float2bfloat16_rn(
                                    value - __bfloat162float(hi));
                                const uint32_t packed =
                                    static_cast<uint32_t>(
                                        __bfloat16_as_ushort(hi)) |
                                    (static_cast<uint32_t>(
                                         __bfloat16_as_ushort(lo))
                                     << 16);
                                reinterpret_cast<uint32_t*>(
                                    mid)[row_index * max_intermediate +
                                         channel] = packed;
                            } else {
                                mid[row_index * max_intermediate +
                                    channel] = value;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
#endif
}

template <bool kNvfp4, int kChannelGroups, int kTokenTiles, bool kSkipInvalid,
          bool kTokenIndexedMid = false>
__device__ __forceinline__ void moe_down_mma_compute(
    const WeightDesc& weight,
    uint64_t rows,
    uint64_t k,
    uint64_t channel_base,
    const uint32_t* __restrict__ keys,
    uint64_t count,
    uint64_t slots,
    const float* __restrict__ mid,
    uint64_t max_intermediate,
    float* __restrict__ partial,
    uint64_t hidden_size,
    uint32_t* tile_keys,
    uint32_t* tile_tokens,
    float* scratch) {
#if __CUDA_ARCH__ >= 800
    constexpr int kTileRows = kTokenTiles * 8;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row_lane = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const float out_scale = kNvfp4 ? weight.global_scale : 1.0f;
    for (uint64_t tile_base = 0; tile_base < count;
         tile_base += kTileRows) {
        const uint64_t remaining = count - tile_base;
        const int tile_count =
            remaining < static_cast<uint64_t>(kTileRows)
                ? static_cast<int>(remaining)
                : kTileRows;
        const int active_tiles = (tile_count + 7) >> 3;
        if (threadIdx.x < kTileRows) {
            uint32_t key = 0u;
            uint32_t token = 0u;
            if (static_cast<int>(threadIdx.x) < tile_count) {
                key = keys[tile_base + threadIdx.x];
                token = static_cast<uint32_t>(
                    static_cast<uint64_t>(key) / slots);
            }
            tile_keys[threadIdx.x] = key;
            tile_tokens[threadIdx.x] = token;
        }
        __syncthreads();
        float d[kChannelGroups][kTokenTiles][4] = {};
        const float* mbase[kTokenTiles];
        [[maybe_unused]] bool valid_col[kTokenTiles];
#pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            const uint32_t key = tile_keys[t * 8 + row_lane];
            const uint32_t token = tile_tokens[t * 8 + row_lane];
            const uint64_t row_index =
                kTokenIndexedMid ? static_cast<uint64_t>(token)
                                 : static_cast<uint64_t>(key);
            mbase[t] = mid + row_index * max_intermediate;
            if constexpr (kSkipInvalid) {
                valid_col[t] =
                    (static_cast<int>(t * 8 + row_lane) < tile_count);
            }
        }
        (void)rows;
        for (uint64_t col = warp * 64 + pair * 16; col < k; col += 512) {
            uint2 q0[kChannelGroups], q1[kChannelGroups];
            float s0[kChannelGroups], s1[kChannelGroups];
            uint32_t s0b[kChannelGroups], s1b[kChannelGroups];
#pragma unroll
            for (int c = 0; c < kChannelGroups; ++c) {
                const uint64_t rbase = channel_base + c * 16 + row_lane;
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rbase, k, col, &q0[c], &s0b[c], &s0[c]);
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rbase + 8, k, col, &q1[c], &s1b[c], &s1[c]);
            }
#pragma unroll 1
            for (int slice = 0; slice < 4; ++slice) {
                const unsigned shift = (slice & 1) * 16;
                const bool upper = slice >= 2;
                MoeFragPair lf[kChannelGroups], hf[kChannelGroups];
#pragma unroll
                for (int c = 0; c < kChannelGroups; ++c) {
                    const uint32_t x0 = (upper ? q0[c].y : q0[c].x) >> shift;
                    const uint32_t x1 = (upper ? q1[c].y : q1[c].x) >> shift;
                    if constexpr (kNvfp4) {
                        if constexpr (kSkipInvalid) {
                            lf[c] = {moe_nvfp4_fragment_bf_raw(
                                         x0 & 0xFFFFu, s0b[c]),
                                     make_uint2(0u, 0u)};
                            hf[c] = {moe_nvfp4_fragment_bf_raw(
                                         x1 & 0xFFFFu, s1b[c]),
                                     make_uint2(0u, 0u)};
                        } else {
                            lf[c] = {moe_nvfp4_fragment_bf(x0 & 0xFFFFu, s0b[c]),
                                     make_uint2(0u, 0u)};
                            hf[c] = {moe_nvfp4_fragment_bf(x1 & 0xFFFFu, s1b[c]),
                                     make_uint2(0u, 0u)};
                        }
                    } else {
                        lf[c] = moe_weight_fragment_split<kNvfp4>(x0 & 0xFFFFu, s0[c]);
                        hf[c] = moe_weight_fragment_split<kNvfp4>(x1 & 0xFFFFu, s1[c]);
                    }
                }
                const uint64_t act_col =
                    col + static_cast<uint64_t>(slice) * 4;
#pragma unroll
                for (int t = 0; t < kTokenTiles; ++t) {
                    if (t < active_tiles) {
                        uint2 act_hi, act_lo;
                        if constexpr (kSkipInvalid) {
                            moe_mid_bf16_packed_split(mbase[t] + act_col,
                                                      &act_hi, &act_lo);
                        } else {
                            moe_mid_bf16_split(mbase[t] + act_col, &act_hi,
                                               &act_lo);
                        }
#pragma unroll
                        for (int c = 0; c < kChannelGroups; ++c) {
                            mma_bf16_m16n8k16(d[c][t], lf[c].hi, hf[c].hi, act_hi);
                            mma_bf16_m16n8k16(d[c][t], lf[c].hi, hf[c].hi, act_lo);
                            if constexpr (!kNvfp4) {
                                mma_bf16_m16n8k16(d[c][t], lf[c].lo, hf[c].lo, act_hi);
                                mma_bf16_m16n8k16(d[c][t], lf[c].lo, hf[c].lo, act_lo);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kTokenTiles; ++t) {
            if (t < active_tiles) {
#pragma unroll
                for (int c = 0; c < kChannelGroups; ++c) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        scratch[warp * 128 + j * 32 + lane] = d[c][t][j];
                    }
                    __syncthreads();
                    if (warp < 4) {
                        const unsigned j = warp;
                        const unsigned pos = t * 8 + pair * 2 + (j & 1);
                        if (pos < static_cast<unsigned>(tile_count)) {
                            const uint32_t key = tile_keys[pos];
                            const uint64_t channel =
                                channel_base + c * 16 + row_lane +
                                (j >= 2 ? 8 : 0);
                            float sum = 0.0f;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                sum += scratch[(2 * i) * 128 + j * 32 + lane] +
                                       scratch[(2 * i + 1) * 128 + j * 32 + lane];
                            }
                            partial[static_cast<uint64_t>(key) * hidden_size +
                                    channel] = sum * out_scale;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
#endif
}


template <bool kNvfp4, int kChannelGroups, bool kSkipInvalid>
__device__ __forceinline__ void moe_down_mma_small_combined(
    const WeightDesc& weight,
    uint64_t rows,
    uint64_t k,
    uint64_t channel_base,
    const uint32_t* __restrict__ keys,
    uint64_t count,
    uint64_t slots,
    const float* __restrict__ mid,
    uint64_t max_intermediate,
    float* __restrict__ partial,
    uint64_t hidden_size,
    uint32_t* tile_keys,
    uint32_t* tile_tokens,
    float* scratch) {
#if __CUDA_ARCH__ >= 800
    (void)rows;
    constexpr int kTileRows = 8;
    constexpr int kScratchPerC = 8 * 4 * 32;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned row_lane = lane >> 2;
    const unsigned pair = lane & 3u;
    const unsigned warp = threadIdx.x >> 5;
    const float out_scale = kNvfp4 ? weight.global_scale : 1.0f;
    for (uint64_t tile_base = 0; tile_base < count;
         tile_base += kTileRows) {
        const uint64_t remaining = count - tile_base;
        const int tile_count =
            remaining < static_cast<uint64_t>(kTileRows)
                ? static_cast<int>(remaining)
                : kTileRows;
        const int active_tiles = 1;
        if (threadIdx.x < kTileRows) {
            uint32_t key = 0u;
            uint32_t token = 0u;
            if (static_cast<int>(threadIdx.x) < tile_count) {
                key = keys[tile_base + threadIdx.x];
                token = static_cast<uint32_t>(
                    static_cast<uint64_t>(key) / slots);
            }
            tile_keys[threadIdx.x] = key;
            tile_tokens[threadIdx.x] = token;
        }
        __syncthreads();
        float d[kChannelGroups][4] = {};
        const float* mbase =
            mid + static_cast<uint64_t>(tile_keys[row_lane]) * max_intermediate;
        for (uint64_t col = warp * 64 + pair * 16; col < k; col += 512) {
            uint2 q0[kChannelGroups], q1[kChannelGroups];
            float s0[kChannelGroups], s1[kChannelGroups];
            uint32_t s0b[kChannelGroups], s1b[kChannelGroups];
#pragma unroll
            for (int c = 0; c < kChannelGroups; ++c) {
                const uint64_t rbase = channel_base + c * 16 + row_lane;
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rbase, k, col, &q0[c], &s0b[c], &s0[c]);
                moe_load_weight_row16_bf<kNvfp4>(
                    weight, rbase + 8, k, col, &q1[c], &s1b[c], &s1[c]);
            }
#pragma unroll 1
            for (int slice = 0; slice < 4; ++slice) {
                const unsigned shift = (slice & 1) * 16;
                const bool upper = slice >= 2;
                uint2 lf[kChannelGroups], hf[kChannelGroups];
#pragma unroll
                for (int c = 0; c < kChannelGroups; ++c) {
                    const uint32_t x0 = (upper ? q0[c].y : q0[c].x) >> shift;
                    const uint32_t x1 = (upper ? q1[c].y : q1[c].x) >> shift;
                    if constexpr (kNvfp4) {
                        lf[c] = moe_nvfp4_fragment_bf_raw(x0 & 0xFFFFu, s0b[c]);
                        hf[c] = moe_nvfp4_fragment_bf_raw(x1 & 0xFFFFu, s1b[c]);
                    } else {
                        lf[c] = moe_weight_fragment_split<kNvfp4>(x0 & 0xFFFFu, s0[c]).hi;
                        hf[c] = moe_weight_fragment_split<kNvfp4>(x1 & 0xFFFFu, s1[c]).hi;
                    }
                }
                const uint64_t act_col =
                    col + static_cast<uint64_t>(slice) * 4;
                uint2 act_hi;
                uint2 act_lo;
                moe_mid_bf16_packed_split(mbase + act_col, &act_hi, &act_lo);
#pragma unroll
                for (int c = 0; c < kChannelGroups; ++c) {
                    mma_bf16_m16n8k16(d[c], lf[c], hf[c], act_hi);
                    mma_bf16_m16n8k16(d[c], lf[c], hf[c], act_lo);
                    if constexpr (!kNvfp4) {
                        const MoeFragPair lfp = moe_weight_fragment_split<kNvfp4>(
                            ((upper ? q0[c].y : q0[c].x) >> shift) & 0xFFFFu, s0[c]);
                        const MoeFragPair hfp = moe_weight_fragment_split<kNvfp4>(
                            ((upper ? q1[c].y : q1[c].x) >> shift) & 0xFFFFu, s1[c]);
                        mma_bf16_m16n8k16(d[c], lfp.lo, hfp.lo, act_hi);
                        mma_bf16_m16n8k16(d[c], lfp.lo, hfp.lo, act_lo);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kChannelGroups; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scratch[c * kScratchPerC + warp * 128 + j * 32 + lane] = d[c][j];
            }
        }
        __syncthreads();
        if (warp < 4) {
            const unsigned j = warp;
            const unsigned pos = pair * 2 + (j & 1);
            if (pos < static_cast<unsigned>(tile_count)) {
                const uint32_t key = tile_keys[pos];
#pragma unroll
                for (int c = 0; c < kChannelGroups; ++c) {
                    const uint64_t channel =
                        channel_base + c * 16 + row_lane + (j >= 2 ? 8 : 0);
                    float sum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sum += scratch[c * kScratchPerC + (2 * i) * 128 +
                                       j * 32 + lane] +
                               scratch[c * kScratchPerC + (2 * i + 1) * 128 +
                                       j * 32 + lane];
                    }
                    partial[static_cast<uint64_t>(key) * hidden_size + channel] =
                        sum * out_scale;
                }
            }
        }
        __syncthreads();
    }
#endif
}

template <bool kNvfp4, int kChannelGroups, int kTokenTiles>
__global__ __launch_bounds__(256, 2) void moe_cached_gate_up_grouped_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ mid,
    uint64_t num_experts,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t group_idx = blockIdx.x;
    const uint64_t channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    if (group_idx >= num_experts || slots == 0 ||
        channel_base + 16 * kChannelGroups > intermediate) {
        return;
    }
    const uint32_t slot = expert_slots[group_idx];
    if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
        return;
    }
    const uint64_t begin = offsets[group_idx];
    const uint64_t count = offsets[group_idx + 1] - begin;
    if (count == 0) {
        return;
    }
    const WeightDesc weight = make_pool_weight_desc(pool, slot, true);
    __shared__ uint32_t tile_keys[kTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kTokenTiles * 8];
    __shared__ float scratch_g[8 * 4 * 32];
    __shared__ float scratch_u[8 * 4 * 32];
    moe_gate_up_mma_compute<kNvfp4, kChannelGroups, kTokenTiles, false>(
        hidden, weight, intermediate, hidden_size, channel_base,
        assignments + begin, count, slots, mid, max_intermediate,
        tile_keys, tile_tokens, scratch_g, scratch_u);
}

template <bool kNvfp4, int kChannelGroups, int kTokenTiles>
__global__ __launch_bounds__(256, 2) void moe_cached_shared_gate_up_grouped_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    WeightDesc shared_gate_up,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ mid,
    uint64_t slots,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    if (slots == 0 ||
        channel_base + 16 * kChannelGroups > shared_intermediate) {
        return;
    }
    const uint64_t begin = offsets[0];
    const uint64_t count = offsets[1] - begin;
    if (count == 0) {
        return;
    }
    __shared__ uint32_t tile_keys[kTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kTokenTiles * 8];
    __shared__ float scratch_g[8 * 4 * 32];
    __shared__ float scratch_u[8 * 4 * 32];
    moe_gate_up_mma_compute<kNvfp4, kChannelGroups, kTokenTiles, false>(
        hidden, shared_gate_up, shared_intermediate, hidden_size,
        channel_base, assignments + begin, count, slots, mid,
        max_intermediate, tile_keys, tile_tokens, scratch_g, scratch_u);
}

template <bool kNvfp4, int kChannelGroups, int kTokenTiles>
__global__ __launch_bounds__(256, 2) void moe_cached_down_grouped_mma_kernel(
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ expert_slots,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t num_experts,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t group_idx = blockIdx.x;
    const uint64_t channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    if (group_idx >= num_experts || slots == 0 ||
        channel_base + 16 * kChannelGroups > hidden_size ||
        intermediate % 64 != 0) {
        return;
    }
    const uint32_t slot = expert_slots[group_idx];
    if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
        return;
    }
    const uint64_t begin = offsets[group_idx];
    const uint64_t count = offsets[group_idx + 1] - begin;
    if (count == 0) {
        return;
    }
    const WeightDesc weight = make_pool_weight_desc(pool, slot, false);
    __shared__ uint32_t tile_keys[kTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kTokenTiles * 8];
    __shared__ float scratch[8 * 4 * 32];
    moe_down_mma_compute<kNvfp4, kChannelGroups, kTokenTiles, false>(
        weight, hidden_size, intermediate, channel_base,
        assignments + begin, count, slots, mid, max_intermediate, partial,
        hidden_size, tile_keys, tile_tokens, scratch);
}

template <bool kNvfp4, int kChannelGroups>
__global__ __launch_bounds__(256, 2) void moe_cached_shared_down_grouped_mma_kernel(
    WeightDesc shared_down,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t slots,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    if (slots == 0 ||
        channel_base + 16 * kChannelGroups > hidden_size ||
        shared_intermediate % 64 != 0) {
        return;
    }
    const uint64_t begin = offsets[0];
    const uint64_t count = offsets[1] - begin;
    if (count == 0) {
        return;
    }
    __shared__ uint32_t tile_keys[kMoeMmaPrefillTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kMoeMmaPrefillTokenTiles * 8];
    __shared__ float scratch[8 * 4 * 32];
    moe_down_mma_compute<kNvfp4, kChannelGroups, kMoeMmaPrefillTokenTiles, false>(
        shared_down, hidden_size, shared_intermediate, channel_base,
        assignments + begin, count, slots, mid, max_intermediate, partial,
        hidden_size, tile_keys, tile_tokens, scratch);
}

/* Fast shared-expert helpers for the fused path: launch_gemm_quantized
 * computes the W4 gate_up projection into the chunk's output buffer (safe
 * scratch until the final reduce), this kernel applies silu(gate)*up into a
 * BF16 shared-mid buffer, and the down GEMM output is scattered into the
 * slot-strided partial rows consumed by the shared reduce slot. */
__global__ void moe_shared_gate_up_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ mid, uint64_t tokens,
    uint64_t intermediate) {
    const size_t total = static_cast<size_t>(tokens * intermediate);
    const size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t token = static_cast<uint64_t>(index) / intermediate;
        const uint64_t i = static_cast<uint64_t>(index) -
                           token * intermediate;
        const __nv_bfloat16* row = gate_up + token * (2 * intermediate);
        const float gate = __bfloat162float(row[i]);
        const float up = __bfloat162float(row[intermediate + i]);
        mid[token * intermediate + i] =
            __float2bfloat16_rn(moe_fast_silu_f32(gate) * up);
    }
}

__global__ void moe_shared_down_scatter_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ partial,
    uint64_t tokens, uint64_t slots, uint64_t top_k, uint64_t hidden) {
    const size_t quads = static_cast<size_t>((tokens * hidden) / 4);
    const size_t stride =
        static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < quads; index += stride) {
        const size_t base = index * 4;
        const uint64_t token = static_cast<uint64_t>(base) / hidden;
        const uint64_t col = static_cast<uint64_t>(base) -
                             token * hidden;
        const uint2 packed =
            *reinterpret_cast<const uint2*>(src + base);
        const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&packed);
        float4 out;
        out.x = __bfloat162float(vals[0]);
        out.y = __bfloat162float(vals[1]);
        out.z = __bfloat162float(vals[2]);
        out.w = __bfloat162float(vals[3]);
        *reinterpret_cast<float4*>(
            partial + (token * slots + top_k) * hidden + col) = out;
    }
}

/* Token-indexed shared-expert variants used by the fused-mid FP4 path: the
 * shared expert keeps its own compact [tokens, max_intermediate] FP32 mid
 * buffer instead of the slot-strided routed layout. */
template <bool kNvfp4, int kChannelGroups, int kTokenTiles>
__global__ __launch_bounds__(256, 2) void moe_cached_shared_gate_up_mid_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    WeightDesc shared_gate_up,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    float* __restrict__ mid,
    uint64_t slots,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    if (slots == 0 ||
        channel_base + 16 * kChannelGroups > shared_intermediate) {
        return;
    }
    const uint64_t begin = offsets[0];
    const uint64_t count = offsets[1] - begin;
    if (count == 0) {
        return;
    }
    __shared__ uint32_t tile_keys[kTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kTokenTiles * 8];
    __shared__ float scratch_g[8 * 4 * 32];
    __shared__ float scratch_u[8 * 4 * 32];
    moe_gate_up_mma_compute<kNvfp4, kChannelGroups, kTokenTiles, false, true>(
        hidden, shared_gate_up, shared_intermediate, hidden_size,
        channel_base, assignments + begin, count, slots, mid,
        max_intermediate, tile_keys, tile_tokens, scratch_g, scratch_u);
}

template <bool kNvfp4, int kChannelGroups>
__global__ __launch_bounds__(256, 2) void moe_cached_shared_down_mid_kernel(
    WeightDesc shared_down,
    const uint32_t* __restrict__ assignments,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t slots,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    if (slots == 0 ||
        channel_base + 16 * kChannelGroups > hidden_size ||
        shared_intermediate % 64 != 0) {
        return;
    }
    const uint64_t begin = offsets[0];
    const uint64_t count = offsets[1] - begin;
    if (count == 0) {
        return;
    }
    __shared__ uint32_t tile_keys[kMoeMmaPrefillTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kMoeMmaPrefillTokenTiles * 8];
    __shared__ float scratch[8 * 4 * 32];
    moe_down_mma_compute<kNvfp4, kChannelGroups, kMoeMmaPrefillTokenTiles,
                         false, true>(
        shared_down, hidden_size, shared_intermediate, channel_base,
        assignments + begin, count, slots, mid, max_intermediate, partial,
        hidden_size, tile_keys, tile_tokens, scratch);
}

/* Small-batch (decode/verify) grouped-by-expert MMA kernels. Grid.x lists
 * flattened routing assignments plus an optional shared-expert slot. The
 * first assignment for each expert owns all tokens selecting it. */
template <bool kRoutedNvfp4, bool kSharedNvfp4, int kChannelGroups>
__global__ __launch_bounds__(256, 3) void moe_cached_small_gate_up_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    WeightDesc shared_gate_up,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    float* __restrict__ mid,
    float* __restrict__ shared_scale,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t num_experts,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t flat = blockIdx.x;
    const uint64_t routed_assignments = tokens * top_k;
    const bool shared_group = flat >= routed_assignments;
    const uint64_t channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    const uint64_t rows = shared_group ? shared_intermediate : intermediate;
    if (channel_base + 16 * kChannelGroups > rows || slots == 0) {
        return;
    }
    uint32_t slot = 0u;
    if (shared_group) {
        if (has_shared == 0 || flat != routed_assignments) {
            return;
        }
    } else {
        if (flat >= routed_assignments) {
            return;
        }
        const uint32_t expert = selected_idx[flat];
        if (expert >= num_experts) {
            return;
        }
        slot = expert_slots[expert];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
    }
    __shared__ uint32_t local_keys[kMoeSmallMaxAssignments];
    __shared__ uint32_t local_count;
    __shared__ uint32_t owner_flat;
    __shared__ uint32_t tile_keys[kMoeMmaSmallTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kMoeMmaSmallTokenTiles * 8];
    __shared__ float scratch_g[8 * 4 * 32];
    __shared__ float scratch_u[8 * 4 * 32];
    if (threadIdx.x == 0) {
        local_count = 0;
        owner_flat = 0xFFFFFFFFu;
    }
    __syncthreads();
    if (shared_group) {
        if (threadIdx.x < tokens) {
            const uint32_t pos = atomicAdd(&local_count, 1u);
            if (pos < kMoeSmallMaxAssignments) {
                local_keys[pos] =
                    static_cast<uint32_t>(threadIdx.x * slots + top_k);
            }
        }
        __syncthreads();
    } else {
        const uint64_t total = tokens * top_k;
        if (threadIdx.x < total) {
            const uint32_t expert = selected_idx[flat];
            if (selected_idx[threadIdx.x] == expert) {
                atomicMin(&owner_flat, threadIdx.x);
                const uint32_t pos = atomicAdd(&local_count, 1u);
                if (pos < kMoeSmallMaxAssignments) {
                    const uint32_t token = static_cast<uint32_t>(
                        static_cast<uint64_t>(threadIdx.x) / top_k);
                    const uint32_t rank = static_cast<uint32_t>(
                        static_cast<uint64_t>(threadIdx.x) -
                        static_cast<uint64_t>(token) * top_k);
                    local_keys[pos] = token * static_cast<uint32_t>(slots) +
                                      rank;
                }
            }
        }
        __syncthreads();
        if (owner_flat != static_cast<uint32_t>(flat)) {
            return;
        }
    }
    const uint64_t count = local_count < kMoeSmallMaxAssignments
                               ? local_count
                               : kMoeSmallMaxAssignments;
    if (count == 0) {
        return;
    }
    if (shared_group) {
        moe_gate_up_mma_compute<kSharedNvfp4, kChannelGroups, kMoeMmaSmallTokenTiles, true>(
            hidden, shared_gate_up, rows, hidden_size, channel_base,
            local_keys, count, slots, mid, max_intermediate, tile_keys,
            tile_tokens, scratch_g, scratch_u);
        if (blockIdx.y == 0 && has_shared_gate_weight != 0) {
            const unsigned lane = threadIdx.x & 31u;
            const unsigned warp = threadIdx.x >> 5;
            for (uint64_t token = warp; token < tokens; token += 8) {
                const __nv_bfloat16* x = hidden + token * hidden_size;
                const float dot = warp_dot_weight_row(
                    shared_gate_weight, 0, hidden_size, x, lane);
                if (lane == 0) {
                    shared_scale[token] = moe_fast_sigmoid_f32(dot);
                }
            }
        }
    } else {
        const WeightDesc weight =
            make_pool_weight_desc(pool, slot, true);
        moe_gate_up_mma_compute<kRoutedNvfp4, kChannelGroups, kMoeMmaSmallTokenTiles, true>(
            hidden, weight, rows, hidden_size, channel_base, local_keys,
            count, slots, mid, max_intermediate, tile_keys, tile_tokens,
            scratch_g, scratch_u);
    }
}

template <bool kRoutedNvfp4, bool kSharedNvfp4, int kChannelGroups>
__global__ __launch_bounds__(256, 3) void moe_cached_small_down_mma_kernel(
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    WeightDesc shared_down,
    int has_shared,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t num_experts,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t flat = blockIdx.x;
    const uint64_t routed_assignments = tokens * top_k;
    const bool shared_group = flat >= routed_assignments;
    const uint64_t hidden_channel_base =
        static_cast<uint64_t>(blockIdx.y) * (16 * kChannelGroups);
    if (hidden_channel_base + 16 * kChannelGroups > hidden_size ||
        slots == 0) {
        return;
    }
    uint32_t slot = 0u;
    if (shared_group) {
        if (has_shared == 0 || flat != routed_assignments ||
            shared_intermediate % 64 != 0) {
            return;
        }
    } else {
        if (flat >= routed_assignments || intermediate % 64 != 0) {
            return;
        }
        const uint32_t expert = selected_idx[flat];
        if (expert >= num_experts) {
            return;
        }
        slot = expert_slots[expert];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            return;
        }
    }
    __shared__ uint32_t local_keys[kMoeSmallMaxAssignments];
    __shared__ uint32_t local_count;
    __shared__ uint32_t owner_flat;
    __shared__ uint32_t tile_keys[kMoeMmaSmallTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kMoeMmaSmallTokenTiles * 8];
    __shared__ float scratch[4 * 8 * 4 * 32];
    if (threadIdx.x == 0) {
        local_count = 0;
        owner_flat = 0xFFFFFFFFu;
    }
    __syncthreads();
    if (shared_group) {
        if (threadIdx.x < tokens) {
            const uint32_t pos = atomicAdd(&local_count, 1u);
            if (pos < kMoeSmallMaxAssignments) {
                local_keys[pos] =
                    static_cast<uint32_t>(threadIdx.x * slots + top_k);
            }
        }
        __syncthreads();
    } else {
        const uint64_t total = tokens * top_k;
        if (threadIdx.x < total) {
            const uint32_t expert = selected_idx[flat];
            if (selected_idx[threadIdx.x] == expert) {
                atomicMin(&owner_flat, threadIdx.x);
                const uint32_t pos = atomicAdd(&local_count, 1u);
                if (pos < kMoeSmallMaxAssignments) {
                    const uint32_t token = static_cast<uint32_t>(
                        static_cast<uint64_t>(threadIdx.x) / top_k);
                    const uint32_t rank = static_cast<uint32_t>(
                        static_cast<uint64_t>(threadIdx.x) -
                        static_cast<uint64_t>(token) * top_k);
                    local_keys[pos] = token * static_cast<uint32_t>(slots) +
                                      rank;
                }
            }
        }
        __syncthreads();
        if (owner_flat != static_cast<uint32_t>(flat)) {
            return;
        }
    }
    const uint64_t count = local_count < kMoeSmallMaxAssignments
                               ? local_count
                               : kMoeSmallMaxAssignments;
    if (count == 0) {
        return;
    }
    if (shared_group) {
        moe_down_mma_small_combined<kSharedNvfp4, kChannelGroups, true>(
            shared_down, hidden_size, shared_intermediate,
            hidden_channel_base, local_keys, count, slots, mid,
            max_intermediate, partial, hidden_size, tile_keys, tile_tokens,
            scratch);
    } else {
        const WeightDesc weight =
            make_pool_weight_desc(pool, slot, false);
        moe_down_mma_small_combined<kRoutedNvfp4, kChannelGroups, true>(
            weight, hidden_size, intermediate, hidden_channel_base,
            local_keys, count, slots, mid, max_intermediate, partial,
            hidden_size, tile_keys, tile_tokens, scratch);
    }
}

template <typename T>
KestrelStatus launch_moe_cached_typed(
    const T* hidden,
    T* out,
    const uint32_t* selected_idx,
    const float* selected_prob,
    const uint32_t* expert_slots,
    const ExpertPoolKernelDesc& pool,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate,
    uint64_t chunk_tokens,
    float* mid,
    float* partial,
    float* shared_scale,
    uint32_t* group_meta,
    void* fp4_scratch,
    int fp4_fused_mid,
    uint8_t* missing_mask,
    cudaStream_t stream) {
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t rows_per_token =
        top_k * intermediate +
        (has_shared != 0 ? shared_intermediate : 0);
    const uint64_t groups = num_experts + (has_shared != 0 ? 1 : 0);
    const bool grouped = group_meta != nullptr && tokens > 1;
    uint32_t* counts = nullptr;
    uint32_t* cursor = nullptr;
    uint32_t* offsets = nullptr;
    uint32_t* assignments = nullptr;
    if (grouped) {
        counts = group_meta;
        cursor = counts + groups;
        offsets = cursor + groups;
        assignments = offsets + groups + 1;
    }
    for (uint64_t base = 0; base < tokens; base += chunk_tokens) {
        const uint64_t remaining = tokens - base;
        const uint64_t count =
            remaining < chunk_tokens ? remaining : chunk_tokens;
        const T* hidden_chunk = hidden + base * hidden_size;
        T* out_chunk = out + base * hidden_size;
        const uint32_t* idx_chunk = selected_idx + base * top_k;
        const float* prob_chunk = selected_prob + base * top_k;
        KestrelStatus status = KESTREL_OK;
        if (grouped) {
            const size_t group_shared_bytes =
                2u * static_cast<size_t>(groups) * sizeof(uint32_t);
            if (fp4_fused_mid != 0 &&
                group_shared_bytes <= kDefaultDynamicSharedBytes) {
                moe_fused_group_build_kernel
                    <<<1, 512, group_shared_bytes, stream>>>(
                        idx_chunk, expert_slots, offsets, assignments, count,
                        top_k, slots, num_experts, pool.max_slots, has_shared,
                        groups);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
            } else {
            cudaError_t clear_error = cudaMemsetAsync(
                counts, 0, static_cast<size_t>(groups) * sizeof(uint32_t),
                stream);
            if (clear_error != cudaSuccess) {
                return cuda_to_status(clear_error);
            }
            const uint64_t routed_assignments = count * top_k;
            const uint64_t total_assignments =
                routed_assignments + (has_shared != 0 ? count : 0);
            const unsigned group_blocks =
                grid_stride_blocks(static_cast<size_t>(total_assignments));
            moe_cached_group_count_kernel<<<group_blocks, 256, 0, stream>>>(
                idx_chunk, expert_slots, counts, count, top_k, num_experts,
                pool.max_slots, has_shared);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            moe_quant_group_prefix_kernel<<<1, 1, 0, stream>>>(
                counts, cursor, offsets, groups);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            moe_cached_group_scatter_kernel<<<group_blocks, 256, 0, stream>>>(
                idx_chunk, expert_slots, cursor, assignments, count, top_k,
                slots, num_experts, pool.max_slots, has_shared);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            }
        }
        if (grouped && has_shared != 0 && has_shared_gate_weight != 0) {
            const unsigned scale_blocks = moe_warp_blocks(count);
            moe_cached_shared_gate_kernel<T>
                <<<scale_blocks, 128, 0, stream>>>(
                    hidden_chunk, shared_gate_weight, shared_scale, count,
                    hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        if (grouped) {
            const uint64_t max_rows =
                has_shared != 0 && shared_intermediate > intermediate
                    ? shared_intermediate
                    : intermediate;
            const bool pool_nvfp4 = pool.quant_kind == KESTREL_QUANT_NVFP4;
            const bool pool_block =
                pool.quant_kind == KESTREL_QUANT_BLOCK_SCALED;
            const bool shared_gate_ok =
                has_shared == 0 ||
                shared_gate_up.kind == KESTREL_QUANT_NVFP4 ||
                shared_gate_up.kind == KESTREL_QUANT_BLOCK_SCALED;
            const bool shared_down_ok =
                has_shared == 0 ||
                shared_down.kind == KESTREL_QUANT_NVFP4 ||
                shared_down.kind == KESTREL_QUANT_BLOCK_SCALED;
            const bool shared_nvfp4 =
                has_shared != 0 &&
                shared_gate_up.kind == KESTREL_QUANT_NVFP4;
            constexpr uint64_t kGateCG =
                static_cast<uint64_t>(kMoeMmaPrefillChannelGroups);
            constexpr uint64_t kDownCG =
                static_cast<uint64_t>(kMoeMmaDownChannelGroups);
            const bool use_mma =
                std::is_same_v<T, __nv_bfloat16> && nvfp4_mma_build() &&
                (pool_nvfp4 || pool_block) && shared_gate_ok &&
                shared_down_ok && hidden_size % 64 == 0 &&
                intermediate % 64 == 0 &&
                intermediate % (16 * kGateCG) == 0 &&
                hidden_size % (16 * kDownCG) == 0 &&
                num_experts <= 65535u &&
                intermediate / (16 * kGateCG) <= 65535u &&
                hidden_size / (16 * kDownCG) <= 65535u &&
                (has_shared == 0 ||
                 (shared_gate_up.kind == shared_down.kind &&
                  shared_intermediate % 64 == 0 &&
                  shared_intermediate % (16 * kGateCG) == 0 &&
                  shared_intermediate / (16 * kGateCG) <= 65535u));
            const uint64_t warps = kMoeQuantGroupWarps;
            const uint64_t row_blocks = (max_rows + warps - 1) / warps;
            const uint64_t row_pairs = (hidden_size + 1) / 2;
            const uint64_t down_row_blocks = (row_pairs + warps - 1) / warps;
            const bool fused_mid_path =
                fp4_fused_mid != 0 && use_mma && pool_nvfp4 &&
                fp4_scratch != nullptr && fp4_mma_available() &&
                hidden_size % 128 == 0 && intermediate % 128 == 0 &&
                max_intermediate % 128 == 0 &&
                intermediate == max_intermediate &&
                (!shared_nvfp4 || shared_intermediate % 128 == 0);
            if (fp4_fused_mid != 0 && !fused_mid_path) {
                return KESTREL_ERR_INTERNAL;
            }
            const bool fused_shared_fp4 = fused_mid_path && shared_nvfp4;
            const bool fast_shared =
                fused_mid_path && has_shared != 0 &&
                shared_gate_up.kind == KESTREL_QUANT_BLOCK_SCALED &&
                shared_down.kind == shared_gate_up.kind &&
                shared_intermediate == intermediate &&
                intermediate == max_intermediate &&
                (2 * shared_intermediate) <= hidden_size &&
                (hidden_size % 64) == 0 && (shared_intermediate % 64) == 0 &&
                (reinterpret_cast<uintptr_t>(hidden_chunk) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(out_chunk) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(shared_gate_up.qdata) & 15u) == 0 &&
                (reinterpret_cast<uintptr_t>(shared_down.qdata) & 15u) == 0;
            const bool use_fp4 =
                !fused_mid_path && fp4_fused_mid == 0 && use_mma &&
                pool_nvfp4 && fp4_scratch != nullptr &&
                count > 128 && fp4_mma_available() &&
                hidden_size % 128 == 0 && intermediate % 128 == 0 &&
                max_intermediate % 128 == 0 &&
                intermediate == max_intermediate;
            if (use_mma) {
                const auto* hidden_bf16 =
                    reinterpret_cast<const __nv_bfloat16*>(hidden_chunk);
                auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_chunk);
                const dim3 gate_grid(
                    static_cast<unsigned>(num_experts),
                    static_cast<unsigned>(intermediate / (16 * kGateCG)));
                const dim3 down_grid(
                    static_cast<unsigned>(num_experts),
                    static_cast<unsigned>(hidden_size / (16 * kDownCG)));
                Fp4MoeScratchLayout fp4{};
                Fp4MoeFusedScratchLayout fused_fp4{};
                if (fused_mid_path) {
                    fused_fp4 = fp4_moe_fused_scratch_layout(
                        fp4_scratch, count, slots, hidden_size,
                        max_intermediate);
                    status = launch_fp4_quantize_activations(
                        hidden_bf16, KESTREL_DTYPE_BF16,
                        fused_fp4.hidden_codes, fused_fp4.hidden_scales,
                        fused_fp4.hidden_globals, count, hidden_size, stream);
                    if (status != KESTREL_OK) {
                        return status;
                    }
                    status = launch_fp4_moe_gate_up_grouped_quant(
                        fused_fp4.hidden_codes, fused_fp4.hidden_scales,
                        fused_fp4.hidden_globals, pool, expert_slots,
                        assignments, offsets,
                        fused_shared_fp4 ? shared_gate_up : WeightDesc{},
                        fused_shared_fp4 ? 1 : 0, count, num_experts, top_k,
                        slots, intermediate, shared_intermediate, hidden_size,
                        max_intermediate, fused_fp4.mid_codes,
                        fused_fp4.mid_group_max, stream);
                    if (status != KESTREL_OK) {
                        return status;
                    }
                    status = launch_fp4_moe_mid_finalize(
                        fused_fp4.mid_group_max, fused_fp4.mid_scales,
                        fused_fp4.mid_globals, count, slots, top_k,
                        shared_intermediate, max_intermediate,
                        fused_shared_fp4 ? 1 : 0, stream);
                    if (status != KESTREL_OK) {
                        return status;
                    }
                } else if (use_fp4) {
                    fp4 = fp4_moe_scratch_layout(
                        fp4_scratch, count, slots, hidden_size,
                        max_intermediate);
                    status = launch_fp4_quantize_activations(
                        hidden_bf16, KESTREL_DTYPE_BF16, fp4.hidden_codes,
                        fp4.hidden_scales, fp4.hidden_globals, count,
                        hidden_size, stream);
                    if (status != KESTREL_OK) {
                        return status;
                    }
                    status = launch_fp4_moe_gate_up_grouped(
                        fp4.hidden_codes, fp4.hidden_scales,
                        fp4.hidden_globals, pool, expert_slots, assignments,
                        offsets, WeightDesc{}, 0, count, num_experts, top_k,
                        slots, intermediate, shared_intermediate, hidden_size,
                        max_intermediate, mid, stream);
                    if (status != KESTREL_OK) {
                        return status;
                    }
                } else {
                    if (pool_nvfp4) {
                        moe_cached_gate_up_grouped_mma_kernel<
                            true, kMoeMmaPrefillChannelGroups,
                            kMoeMmaPrefillTokenTiles>
                            <<<gate_grid, 256, 0, stream>>>(
                                hidden_bf16, pool, expert_slots, assignments,
                                offsets, mid, num_experts, slots, intermediate,
                                hidden_size, max_intermediate);
                    } else {
                        moe_cached_gate_up_grouped_mma_kernel<
                            false, kMoeMmaPrefillChannelGroups,
                            kMoeMmaPrefillTokenTiles>
                            <<<gate_grid, 256, 0, stream>>>(
                                hidden_bf16, pool, expert_slots, assignments,
                                offsets, mid, num_experts, slots, intermediate,
                                hidden_size, max_intermediate);
                    }
                    status = check_kernel_launch();
                    if (status != KESTREL_OK) {
                        return status;
                    }
                }
                if (has_shared != 0) {
                    const dim3 shared_gate_grid(
                        1u, static_cast<unsigned>(
                                shared_intermediate / (16 * kGateCG)));
                    if (fast_shared) {
                        status = launch_gemm_quantized(
                            shared_gate_up, hidden_bf16, out_bf16, nullptr,
                            0, KESTREL_DTYPE_BF16, count,
                            2 * shared_intermediate, hidden_size, 1.0f, 0.0f,
                            stream);
                        if (status != KESTREL_OK) {
                            return status;
                        }
                        const size_t silu_total =
                            static_cast<size_t>(count * shared_intermediate);
                        unsigned silu_blocks = static_cast<unsigned>(
                            (silu_total + 255u) / 256u);
                        if (silu_blocks > 65535u) silu_blocks = 65535u;
                        if (silu_blocks == 0u) silu_blocks = 1u;
                        moe_shared_gate_up_silu_bf16_kernel
                            <<<silu_blocks, 256, 0, stream>>>(
                                out_bf16,
                                reinterpret_cast<__nv_bfloat16*>(mid), count,
                                shared_intermediate);
                        status = check_kernel_launch();
                        if (status != KESTREL_OK) {
                            return status;
                        }
                    } else if (fused_mid_path) {
                        /* NVFP4 shared rows were fused into the grouped FP4
                         * gate_up kernel above. */
                        if (!shared_nvfp4) {
                            moe_cached_shared_gate_up_mid_kernel<
                                false, kMoeMmaPrefillChannelGroups,
                                kMoeMmaPrefillTokenTiles>
                                <<<shared_gate_grid, 256, 0, stream>>>(
                                    hidden_bf16, shared_gate_up, assignments,
                                    offsets + num_experts, mid, slots,
                                    shared_intermediate, hidden_size,
                                    max_intermediate);
                        }
                    } else if (shared_nvfp4) {
                        moe_cached_shared_gate_up_grouped_mma_kernel<
                            true, kMoeMmaPrefillChannelGroups,
                            kMoeMmaPrefillTokenTiles>
                            <<<shared_gate_grid, 256, 0, stream>>>(
                                hidden_bf16, shared_gate_up, assignments,
                                offsets + num_experts, mid, slots,
                                shared_intermediate, hidden_size,
                                max_intermediate);
                    } else {
                        moe_cached_shared_gate_up_grouped_mma_kernel<
                            false, kMoeMmaPrefillChannelGroups,
                            kMoeMmaPrefillTokenTiles>
                            <<<shared_gate_grid, 256, 0, stream>>>(
                                hidden_bf16, shared_gate_up, assignments,
                                offsets + num_experts, mid, slots,
                                shared_intermediate, hidden_size,
                                max_intermediate);
                    }
                    status = check_kernel_launch();
                    if (status != KESTREL_OK) {
                        return status;
                    }
                }
                if (fused_mid_path) {
                    const uint64_t hidden_segments =
                        moe_fused_hidden_segments(hidden_size);
                    const uint64_t segment_hidden =
                        hidden_size / hidden_segments;
                    unsigned token_blocks = static_cast<unsigned>(
                        count > 65535u ? 65535u : count);
                    if (token_blocks == 0u) {
                        token_blocks = 1u;
                    }
                    for (uint64_t seg = 0; seg < hidden_segments; ++seg) {
                        const uint64_t n_begin = seg * segment_hidden;
                        status = launch_fp4_moe_down_grouped_half_slice(
                            fused_fp4.mid_codes, fused_fp4.mid_scales,
                            fused_fp4.mid_globals, pool, expert_slots,
                            assignments, offsets,
                            fused_shared_fp4 ? shared_down : WeightDesc{},
                            fused_shared_fp4 ? 1 : 0, count, num_experts,
                            top_k, slots, intermediate, shared_intermediate,
                            segment_hidden, max_intermediate,
                            static_cast<void*>(partial), n_begin, stream);
                        if (status != KESTREL_OK) {
                            return status;
                        }
                        uint64_t reduce_threads =
                            (segment_hidden + 7u) / 8u;
                        reduce_threads =
                            ((reduce_threads + 31u) / 32u) * 32u;
                        if (reduce_threads < 32u) {
                            reduce_threads = 32u;
                        }
                        if (reduce_threads > 256u) {
                            reduce_threads = 256u;
                        }
                        moe_cached_reduce_half_kernel<T>
                            <<<token_blocks,
                               static_cast<unsigned>(reduce_threads), 0,
                               stream>>>(
                                reinterpret_cast<const __half*>(partial),
                                idx_chunk, prob_chunk, expert_slots,
                                shared_scale, has_shared,
                                has_shared_gate_weight, num_experts,
                                pool.max_slots, out_chunk, count, top_k,
                                segment_hidden, hidden_size, n_begin);
                        status = check_kernel_launch();
                        if (status != KESTREL_OK) {
                            return status;
                        }
                    }
                } else if (use_fp4) {
                    status = launch_fp4_quantize_activations(
                        mid, KESTREL_DTYPE_F32, fp4.mid_codes,
                        fp4.mid_scales, fp4.mid_globals, count * slots,
                        max_intermediate, stream);
                    if (status != KESTREL_OK) {
                        return status;
                    }
                    status = launch_fp4_moe_down_grouped(
                        fp4.mid_codes, fp4.mid_scales, fp4.mid_globals, pool,
                        expert_slots, assignments, offsets, WeightDesc{}, 0,
                        count, num_experts, top_k, slots, intermediate,
                        shared_intermediate, hidden_size, max_intermediate,
                        partial, stream);
                    if (status != KESTREL_OK) {
                        return status;
                    }
                } else {
                    if (pool_nvfp4) {
                        moe_cached_down_grouped_mma_kernel<
                            true, kMoeMmaDownChannelGroups,
                            kMoeMmaDownTokenTiles>
                            <<<down_grid, 256, 0, stream>>>(
                                pool, expert_slots, assignments, offsets, mid,
                                partial, num_experts, slots, intermediate,
                                hidden_size, max_intermediate);
                    } else {
                        moe_cached_down_grouped_mma_kernel<
                            false, kMoeMmaDownChannelGroups,
                            kMoeMmaDownTokenTiles>
                            <<<down_grid, 256, 0, stream>>>(
                                pool, expert_slots, assignments, offsets, mid,
                                partial, num_experts, slots, intermediate,
                                hidden_size, max_intermediate);
                    }
                    status = check_kernel_launch();
                    if (status != KESTREL_OK) {
                        return status;
                    }
                }
                if (has_shared != 0) {
                    const dim3 shared_down_grid(
                        1u, static_cast<unsigned>(
                                hidden_size / (16 * kDownCG)));
                    if (fast_shared) {
                        status = launch_gemm_quantized(
                            shared_down,
                            reinterpret_cast<const __nv_bfloat16*>(mid),
                            out_bf16, nullptr, 0, KESTREL_DTYPE_BF16, count,
                            hidden_size, shared_intermediate, 1.0f, 0.0f,
                            stream);
                        if (status != KESTREL_OK) {
                            return status;
                        }
                        const size_t quads =
                            static_cast<size_t>((count * hidden_size) / 4);
                        unsigned scatter_blocks = static_cast<unsigned>(
                            (quads + 255u) / 256u);
                        if (scatter_blocks > 65535u) scatter_blocks = 65535u;
                        if (scatter_blocks == 0u) scatter_blocks = 1u;
                        moe_shared_down_scatter_bf16_kernel
                            <<<scatter_blocks, 256, 0, stream>>>(
                                out_bf16, partial, count, slots, top_k,
                                hidden_size);
                        status = check_kernel_launch();
                        if (status != KESTREL_OK) {
                            return status;
                        }
                    } else if (fused_mid_path) {
                        /* NVFP4 shared rows were fused into the grouped FP4
                         * down kernel above. */
                        if (!shared_nvfp4) {
                            moe_cached_shared_down_mid_kernel<
                                false, kMoeMmaDownChannelGroups>
                                <<<shared_down_grid, 256, 0, stream>>>(
                                    shared_down, assignments,
                                    offsets + num_experts, mid, partial, slots,
                                    shared_intermediate, hidden_size,
                                    max_intermediate);
                        }
                    } else if (shared_nvfp4) {
                        moe_cached_shared_down_grouped_mma_kernel<
                            true, kMoeMmaDownChannelGroups>
                            <<<shared_down_grid, 256, 0, stream>>>(
                                shared_down, assignments, offsets + num_experts,
                                mid, partial, slots, shared_intermediate,
                                hidden_size, max_intermediate);
                    } else {
                        moe_cached_shared_down_grouped_mma_kernel<
                            false, kMoeMmaDownChannelGroups>
                            <<<shared_down_grid, 256, 0, stream>>>(
                                shared_down, assignments, offsets + num_experts,
                                mid, partial, slots, shared_intermediate,
                                hidden_size, max_intermediate);
                    }
                    status = check_kernel_launch();
                    if (status != KESTREL_OK) {
                        return status;
                    }
                }
            } else if (max_rows > 0) {
                const uint64_t total_work = groups * row_blocks;
                const unsigned gate_blocks =
                    total_work > 65535u ? 65535u
                                        : static_cast<unsigned>(total_work);
                moe_cached_gate_up_grouped_kernel<T>
                    <<<gate_blocks, kMoeQuantGroupThreads, 0, stream>>>(
                        hidden_chunk, pool, expert_slots, shared_gate_up,
                        has_shared, assignments, offsets, mid, num_experts,
                        top_k, intermediate, shared_intermediate, hidden_size,
                        max_intermediate);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                const uint64_t down_work = groups * down_row_blocks;
                const unsigned down_blocks =
                    down_work > 65535u ? 65535u
                                       : static_cast<unsigned>(down_work);
                moe_cached_down_grouped_kernel
                    <<<down_blocks, kMoeQuantGroupThreads, 0, stream>>>(
                        pool, expert_slots, shared_down, has_shared,
                        assignments, offsets, mid, partial, num_experts,
                        top_k, intermediate, shared_intermediate, hidden_size,
                        max_intermediate);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
            }
        } else {
            const bool pool_nvfp4 = pool.quant_kind == KESTREL_QUANT_NVFP4;
            const bool pool_block =
                pool.quant_kind == KESTREL_QUANT_BLOCK_SCALED;
            const bool shared_gate_ok =
                has_shared == 0 ||
                shared_gate_up.kind == KESTREL_QUANT_NVFP4 ||
                shared_gate_up.kind == KESTREL_QUANT_BLOCK_SCALED;
            const bool shared_down_ok =
                has_shared == 0 ||
                shared_down.kind == KESTREL_QUANT_NVFP4 ||
                shared_down.kind == KESTREL_QUANT_BLOCK_SCALED;
            const bool shared_nvfp4 =
                has_shared != 0 &&
                shared_gate_up.kind == KESTREL_QUANT_NVFP4;
            constexpr uint64_t kSmallCG =
                static_cast<uint64_t>(kMoeMmaSmallChannelGroups);
            const uint64_t channel_rows =
                has_shared != 0 && shared_intermediate > intermediate
                    ? shared_intermediate
                    : intermediate;
            const bool use_small_mma =
                std::is_same_v<T, __nv_bfloat16> && nvfp4_mma_build() &&
                count <= kMoeSmallBatchMaxTokens && top_k <= 8 &&
                (pool_nvfp4 || pool_block) && shared_gate_ok &&
                shared_down_ok && hidden_size % 64 == 0 &&
                intermediate % 64 == 0 &&
                intermediate % (16 * kSmallCG) == 0 &&
                hidden_size % (16 * kSmallCG) == 0 &&
                channel_rows % (16 * kSmallCG) == 0 &&
                channel_rows / (16 * kSmallCG) <= 65535u &&
                hidden_size / (16 * kSmallCG) <= 65535u &&
                hidden_size % (16 * kMoeMmaSmallDownChannelGroups) == 0 &&
                hidden_size / (16 * kMoeMmaSmallDownChannelGroups) <= 65535u &&
                (has_shared == 0 ||
                 (shared_gate_up.kind == shared_down.kind &&
                  shared_intermediate % 64 == 0 &&
                  shared_intermediate % (16 * kSmallCG) == 0));
            if (use_small_mma) {
                const auto* hidden_bf16 =
                    reinterpret_cast<const __nv_bfloat16*>(hidden_chunk);
                const unsigned routed_slots =
                    static_cast<unsigned>(count * top_k);
                const unsigned gate_x =
                    routed_slots + (has_shared != 0 ? 1u : 0u);
                const dim3 gate_grid(
                    gate_x, static_cast<unsigned>(channel_rows / (16 * kSmallCG)));
                if (pool_nvfp4 && shared_nvfp4) {
                    moe_cached_small_gate_up_mma_kernel<
                        true, true, kMoeMmaSmallChannelGroups>
                        <<<gate_grid, 256, 0, stream>>>(
                            hidden_bf16, pool, idx_chunk, expert_slots,
                            shared_gate_up, shared_gate_weight, has_shared,
                            has_shared_gate_weight, mid, shared_scale, count,
                            top_k, num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                } else if (pool_nvfp4) {
                    moe_cached_small_gate_up_mma_kernel<
                        true, false, kMoeMmaSmallChannelGroups>
                        <<<gate_grid, 256, 0, stream>>>(
                            hidden_bf16, pool, idx_chunk, expert_slots,
                            shared_gate_up, shared_gate_weight, has_shared,
                            has_shared_gate_weight, mid, shared_scale, count,
                            top_k, num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                } else if (shared_nvfp4) {
                    moe_cached_small_gate_up_mma_kernel<
                        false, true, kMoeMmaSmallChannelGroups>
                        <<<gate_grid, 256, 0, stream>>>(
                            hidden_bf16, pool, idx_chunk, expert_slots,
                            shared_gate_up, shared_gate_weight, has_shared,
                            has_shared_gate_weight, mid, shared_scale, count,
                            top_k, num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                } else {
                    moe_cached_small_gate_up_mma_kernel<
                        false, false, kMoeMmaSmallChannelGroups>
                        <<<gate_grid, 256, 0, stream>>>(
                            hidden_bf16, pool, idx_chunk, expert_slots,
                            shared_gate_up, shared_gate_weight, has_shared,
                            has_shared_gate_weight, mid, shared_scale, count,
                            top_k, num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                }
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                const dim3 down_grid(
                    gate_x,
                    static_cast<unsigned>(hidden_size / (16 * kMoeMmaSmallDownChannelGroups)));
                if (pool_nvfp4 && shared_nvfp4) {
                    moe_cached_small_down_mma_kernel<
                        true, true, kMoeMmaSmallDownChannelGroups>
                        <<<down_grid, 256, 0, stream>>>(
                            pool, idx_chunk, expert_slots, shared_down,
                            has_shared, mid, partial, count, top_k,
                            num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                } else if (pool_nvfp4) {
                    moe_cached_small_down_mma_kernel<
                        true, false, kMoeMmaSmallDownChannelGroups>
                        <<<down_grid, 256, 0, stream>>>(
                            pool, idx_chunk, expert_slots, shared_down,
                            has_shared, mid, partial, count, top_k,
                            num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                } else if (shared_nvfp4) {
                    moe_cached_small_down_mma_kernel<
                        false, true, kMoeMmaSmallDownChannelGroups>
                        <<<down_grid, 256, 0, stream>>>(
                            pool, idx_chunk, expert_slots, shared_down,
                            has_shared, mid, partial, count, top_k,
                            num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                } else {
                    moe_cached_small_down_mma_kernel<
                        false, false, kMoeMmaSmallDownChannelGroups>
                        <<<down_grid, 256, 0, stream>>>(
                            pool, idx_chunk, expert_slots, shared_down,
                            has_shared, mid, partial, count, top_k,
                            num_experts, slots, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                }
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
            } else {
                if (has_shared != 0 && has_shared_gate_weight != 0) {
                    const unsigned scale_blocks = moe_warp_blocks(count);
                    moe_cached_shared_gate_kernel<T>
                        <<<scale_blocks, 128, 0, stream>>>(
                            hidden_chunk, shared_gate_weight, shared_scale,
                            count, hidden_size);
                    status = check_kernel_launch();
                    if (status != KESTREL_OK) {
                        return status;
                    }
                }
                if (rows_per_token > 0) {
                    const unsigned gate_blocks =
                        moe_warp_blocks(count * rows_per_token);
                    moe_cached_gate_up_kernel<T><<<gate_blocks, 128, 0, stream>>>(
                        hidden_chunk, pool, idx_chunk, expert_slots,
                        shared_gate_up, has_shared, mid, count, num_experts,
                        top_k, intermediate, shared_intermediate, hidden_size,
                        max_intermediate);
                    status = check_kernel_launch();
                    if (status != KESTREL_OK) {
                        return status;
                    }
                }
                const unsigned down_blocks =
                    moe_warp_blocks(count * slots * ((hidden_size + 1) / 2));
                moe_cached_down_kernel<<<down_blocks, 128, 0, stream>>>(
                    pool, shared_down, has_shared, idx_chunk, expert_slots,
                    mid, partial, count, num_experts, top_k, intermediate,
                    shared_intermediate, hidden_size, max_intermediate);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
            }
        }
        if (fp4_fused_mid == 0) {
            const unsigned reduce_blocks = grid_stride_blocks(
                static_cast<size_t>(count * hidden_size));
            moe_cached_reduce_kernel<T><<<reduce_blocks, 256, 0, stream>>>(
                partial, idx_chunk, prob_chunk, expert_slots, shared_scale,
                has_shared, has_shared_gate_weight, num_experts, pool.max_slots,
                out_chunk, count, top_k, hidden_size,
                missing_mask == nullptr ? nullptr
                                        : missing_mask + base * top_k);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
    }
    return KESTREL_OK;
}

template <typename T>
KestrelStatus launch_moe_forward_dense_typed(
    const void* hidden,
    void* out,
    const float* router,
    const uint64_t* gate_up_ptrs,
    const uint64_t* down_ptrs,
    const float* shared_gate_up,
    const float* shared_down,
    const float* shared_gate_weight,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    int norm_topk,
    float* probs,
    uint32_t* selected_idx,
    float* selected_prob,
    float* mid,
    float* acc,
    float* partial,
    float* shared_scale,
    cudaStream_t stream) {
    const unsigned route_blocks = moe_warp_blocks(tokens * num_experts);
    const unsigned select_blocks = moe_warp_blocks(tokens);
    moe_route_dense_logits_kernel<T><<<route_blocks, 128, 0, stream>>>(
        static_cast<const T*>(hidden), router, probs, tokens, num_experts,
        hidden_size);
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
        probs, selected_idx, selected_prob, tokens, num_experts, top_k,
        norm_topk);
    status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    const int has_shared =
        (shared_gate_up != nullptr && shared_down != nullptr) ? 1 : 0;
    const int has_shared_gate_weight =
        (has_shared != 0 && shared_gate_weight != nullptr) ? 1 : 0;
    const uint64_t max_intermediate =
        has_shared != 0 && shared_intermediate > intermediate
            ? shared_intermediate
            : intermediate;
    const bool parallel =
        tokens <= kMoeQuantParallelMaxTokens && partial != nullptr &&
        (has_shared_gate_weight == 0 || shared_scale != nullptr);
    if (parallel) {
        if (has_shared_gate_weight != 0) {
            const unsigned scale_blocks = moe_warp_blocks(tokens);
            moe_shared_gate_dense_kernel<T><<<scale_blocks, 128, 0, stream>>>(
                static_cast<const T*>(hidden), shared_gate_weight,
                shared_scale, tokens, hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
        const uint64_t rows_per_token =
            top_k * intermediate +
            (has_shared != 0 ? shared_intermediate : 0);
        if (rows_per_token > 0) {
            const unsigned gate_blocks =
                moe_warp_blocks(tokens * rows_per_token);
            moe_experts_dense_gate_up_kernel<T>
                <<<gate_blocks, 128, 0, stream>>>(
                    static_cast<const T*>(hidden), gate_up_ptrs,
                    shared_gate_up, has_shared, selected_idx, mid, tokens,
                    top_k, intermediate, shared_intermediate, hidden_size,
                    max_intermediate);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            const unsigned down_blocks =
                moe_warp_blocks(tokens * slots * ((hidden_size + 1) / 2));
            moe_experts_dense_down_kernel<<<down_blocks, 128, 0, stream>>>(
                down_ptrs, shared_down, has_shared, selected_idx, mid,
                partial, tokens, top_k, intermediate, shared_intermediate,
                hidden_size, max_intermediate);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            const unsigned reduce_blocks = grid_stride_blocks(
                static_cast<size_t>(tokens * hidden_size));
            moe_experts_quant_reduce_kernel<T>
                <<<reduce_blocks, 256, 0, stream>>>(
                    partial, selected_prob, shared_scale, has_shared,
                    has_shared_gate_weight, static_cast<T*>(out), tokens,
                    top_k, hidden_size);
            return check_kernel_launch();
        }
        return KESTREL_OK;
    }
    const unsigned expert_blocks =
        tokens > 65535 ? 65535u : static_cast<unsigned>(tokens);
    moe_experts_kernel<T><<<expert_blocks, 256, 0, stream>>>(
        static_cast<const T*>(hidden), static_cast<T*>(out), gate_up_ptrs,
        down_ptrs, shared_gate_up, shared_down, shared_gate_weight,
        selected_idx, selected_prob, mid, acc, tokens, top_k, intermediate,
        shared_intermediate, hidden_size, max_intermediate);
    return check_kernel_launch();
}

template <typename T>
KestrelStatus launch_moe_quant_grouped_typed(
    const T* hidden,
    T* out,
    const WeightDesc* gate_up_descs,
    const WeightDesc* down_descs,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    const uint32_t* selected_idx,
    const float* selected_prob,
    float* mid,
    float* partial,
    float* shared_scale,
    uint32_t* group_meta,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate,
    uint64_t group_chunk_tokens,
    cudaStream_t stream) {
    const uint64_t groups = num_experts + (has_shared != 0 ? 1 : 0);
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    uint32_t* counts = group_meta;
    uint32_t* cursor = counts + groups;
    uint32_t* offsets = cursor + groups;
    uint32_t* assignments = offsets + groups + 1;
    const uint64_t max_rows =
        has_shared != 0 && shared_intermediate > intermediate
            ? shared_intermediate
            : intermediate;
    for (uint64_t base = 0; base < tokens; base += group_chunk_tokens) {
        const uint64_t remaining = tokens - base;
        const uint64_t count =
            remaining < group_chunk_tokens ? remaining : group_chunk_tokens;
        const T* hidden_chunk = hidden + base * hidden_size;
        T* out_chunk = out + base * hidden_size;
        const uint32_t* idx_chunk = selected_idx + base * top_k;
        const float* prob_chunk = selected_prob + base * top_k;
        cudaError_t clear_error = cudaMemsetAsync(
            counts, 0, static_cast<size_t>(groups) * sizeof(uint32_t), stream);
        if (clear_error != cudaSuccess) {
            return cuda_to_status(clear_error);
        }
        const uint64_t routed_assignments = count * top_k;
        const uint64_t total_assignments =
            routed_assignments + (has_shared != 0 ? count : 0);
        const unsigned group_blocks =
            grid_stride_blocks(static_cast<size_t>(total_assignments));
        moe_quant_group_count_kernel<<<group_blocks, 256, 0, stream>>>(
            idx_chunk, counts, count, top_k, num_experts, has_shared);
        KestrelStatus status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        moe_quant_group_prefix_kernel<<<1, 1, 0, stream>>>(
            counts, cursor, offsets, groups);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        moe_quant_group_scatter_kernel<<<group_blocks, 256, 0, stream>>>(
            idx_chunk, cursor, assignments, count, top_k, slots, num_experts,
            has_shared);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
        }
        if (has_shared != 0 && has_shared_gate_weight != 0) {
            const unsigned scale_blocks = moe_warp_blocks(count);
            moe_shared_gate_quant_kernel<T><<<scale_blocks, 128, 0, stream>>>(
                hidden_chunk, shared_gate_weight, shared_scale, count,
                hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        if (max_rows > 0) {
            const uint64_t warps =
                static_cast<uint64_t>(kMoeQuantGroupWarps);
            const uint64_t row_blocks = (max_rows + warps - 1) / warps;
            const uint64_t total_work = groups * row_blocks;
            const unsigned gate_blocks =
                total_work > 65535u ? 65535u
                                    : static_cast<unsigned>(total_work);
            moe_experts_quant_gate_up_grouped_kernel<T>
                <<<gate_blocks, kMoeQuantGroupThreads, 0, stream>>>(
                    hidden_chunk, gate_up_descs, shared_gate_up, has_shared,
                    assignments, offsets, mid, count, num_experts, top_k,
                    intermediate, shared_intermediate, hidden_size,
                    max_intermediate);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            const uint64_t row_pairs = (hidden_size + 1) / 2;
            const uint64_t down_row_blocks =
                (row_pairs + warps - 1) / warps;
            const uint64_t down_work = groups * down_row_blocks;
            const unsigned down_blocks =
                down_work > 65535u ? 65535u
                                   : static_cast<unsigned>(down_work);
            moe_experts_quant_down_grouped_kernel
                <<<down_blocks, kMoeQuantGroupThreads, 0, stream>>>(
                    down_descs, shared_down, has_shared, assignments, offsets,
                    mid, partial, count, num_experts, top_k, intermediate,
                    shared_intermediate, hidden_size, max_intermediate);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            const unsigned reduce_blocks = grid_stride_blocks(
                static_cast<size_t>(count * hidden_size));
            moe_experts_quant_reduce_kernel<T>
                <<<reduce_blocks, 256, 0, stream>>>(
                    partial, prob_chunk, shared_scale, has_shared,
                    has_shared_gate_weight, out_chunk, count, top_k,
                    hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
    }
    return KESTREL_OK;
}

}  // namespace

KestrelStatus launch_moe_forward(const void* hidden,
                                void* out,
                                const float* router,
                                const uint64_t* gate_up_ptrs,
                                const uint64_t* down_ptrs,
                                const float* shared_gate_up,
                                const float* shared_down,
                                const float* shared_gate_weight,
                                uint32_t dtype,
                                uint64_t tokens,
                                uint64_t num_experts,
                                uint64_t top_k,
                                uint64_t intermediate,
                                uint64_t shared_intermediate,
                                uint64_t hidden_size,
                                int norm_topk,
                                float* probs,
                                uint32_t* selected_idx,
                                float* selected_prob,
                                float* mid,
                                float* acc,
                                float* partial,
                                float* shared_scale,
                                cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (probs == nullptr || selected_idx == nullptr ||
        selected_prob == nullptr || mid == nullptr || acc == nullptr ||
        gate_up_ptrs == nullptr || down_ptrs == nullptr ||
        router == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_moe_forward_dense_typed<float>(
                hidden, out, router, gate_up_ptrs, down_ptrs, shared_gate_up,
                shared_down, shared_gate_weight, tokens, num_experts, top_k,
                intermediate, shared_intermediate, hidden_size, norm_topk,
                probs, selected_idx, selected_prob, mid, acc, partial,
                shared_scale, stream);
        case KESTREL_DTYPE_F16:
            return launch_moe_forward_dense_typed<__half>(
                hidden, out, router, gate_up_ptrs, down_ptrs, shared_gate_up,
                shared_down, shared_gate_weight, tokens, num_experts, top_k,
                intermediate, shared_intermediate, hidden_size, norm_topk,
                probs, selected_idx, selected_prob, mid, acc, partial,
                shared_scale, stream);
        case KESTREL_DTYPE_BF16:
            return launch_moe_forward_dense_typed<__nv_bfloat16>(
                hidden, out, router, gate_up_ptrs, down_ptrs, shared_gate_up,
                shared_down, shared_gate_weight, tokens, num_experts, top_k,
                intermediate, shared_intermediate, hidden_size, norm_topk,
                probs, selected_idx, selected_prob, mid, acc, partial,
                shared_scale, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_moe_forward_quant(
    const void* hidden,
    void* out,
    WeightDesc router_weight,
    const WeightDesc* gate_up_descs,
    const WeightDesc* down_descs,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    int norm_topk,
    float* probs,
    uint32_t* selected_idx,
    float* selected_prob,
    float* mid,
    float* acc,
    float* partial,
    float* shared_scale,
    uint64_t group_chunk_tokens,
    uint32_t* group_meta,
    cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    const bool parallel = tokens <= kMoeQuantParallelMaxTokens;
    const bool grouped =
        !parallel && group_chunk_tokens > 0 && group_meta != nullptr;
    if (probs == nullptr || selected_idx == nullptr ||
        selected_prob == nullptr || mid == nullptr ||
        gate_up_descs == nullptr || down_descs == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    if (!grouped && acc == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    KestrelStatus weight_status =
        validate_moe_weight_desc(router_weight, hidden_size);
    if (weight_status != KESTREL_OK) {
        return weight_status;
    }
    if (has_shared != 0) {
        weight_status = validate_moe_weight_desc(shared_gate_up, hidden_size);
        if (weight_status != KESTREL_OK) return weight_status;
        weight_status =
            validate_moe_weight_desc(shared_down, shared_intermediate);
        if (weight_status != KESTREL_OK) return weight_status;
        if (has_shared_gate_weight != 0) {
            weight_status =
                validate_moe_weight_desc(shared_gate_weight, hidden_size);
            if (weight_status != KESTREL_OK) return weight_status;
        }
    }
    const uint64_t max_intermediate =
        has_shared != 0 && shared_intermediate > intermediate
            ? shared_intermediate
            : intermediate;
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    if ((parallel || grouped) &&
        (partial == nullptr ||
         (has_shared != 0 && has_shared_gate_weight != 0 &&
          shared_scale == nullptr))) {
        return KESTREL_ERR_INTERNAL;
    }
    const unsigned route_blocks =
        moe_warp_blocks(tokens * num_experts);
    const unsigned select_blocks = moe_warp_blocks(tokens);
    KestrelStatus status = KESTREL_OK;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            moe_route_quant_logits_kernel<float>
                <<<route_blocks, 128, 0, stream>>>(
                    static_cast<const float*>(hidden), router_weight, probs,
                    tokens, num_experts, hidden_size);
            break;
        case KESTREL_DTYPE_F16:
            moe_route_quant_logits_kernel<__half>
                <<<route_blocks, 128, 0, stream>>>(
                    static_cast<const __half*>(hidden), router_weight, probs,
                    tokens, num_experts, hidden_size);
            break;
        case KESTREL_DTYPE_BF16:
            moe_route_quant_logits_kernel<__nv_bfloat16>
                <<<route_blocks, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(hidden), router_weight,
                    probs, tokens, num_experts, hidden_size);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
        probs, selected_idx, selected_prob, tokens, num_experts, top_k,
        norm_topk);
    status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    if (grouped) {
        switch (dtype) {
            case KESTREL_DTYPE_F32:
                return launch_moe_quant_grouped_typed<float>(
                    static_cast<const float*>(hidden),
                    static_cast<float*>(out), gate_up_descs, down_descs,
                    shared_gate_up, shared_down, shared_gate_weight,
                    has_shared, has_shared_gate_weight, selected_idx,
                    selected_prob, mid, partial, shared_scale, group_meta,
                    tokens, num_experts, top_k, intermediate,
                    shared_intermediate, hidden_size, max_intermediate,
                    group_chunk_tokens, stream);
            case KESTREL_DTYPE_F16:
                return launch_moe_quant_grouped_typed<__half>(
                    static_cast<const __half*>(hidden),
                    static_cast<__half*>(out), gate_up_descs, down_descs,
                    shared_gate_up, shared_down, shared_gate_weight,
                    has_shared, has_shared_gate_weight, selected_idx,
                    selected_prob, mid, partial, shared_scale, group_meta,
                    tokens, num_experts, top_k, intermediate,
                    shared_intermediate, hidden_size, max_intermediate,
                    group_chunk_tokens, stream);
            case KESTREL_DTYPE_BF16:
                return launch_moe_quant_grouped_typed<__nv_bfloat16>(
                    static_cast<const __nv_bfloat16*>(hidden),
                    static_cast<__nv_bfloat16*>(out), gate_up_descs,
                    down_descs, shared_gate_up, shared_down,
                    shared_gate_weight, has_shared, has_shared_gate_weight,
                    selected_idx, selected_prob, mid, partial, shared_scale,
                    group_meta, tokens, num_experts, top_k, intermediate,
                    shared_intermediate, hidden_size, max_intermediate,
                    group_chunk_tokens, stream);
            default:
                return KESTREL_ERR_UNSUPPORTED;
        }
    }
    if (parallel) {
        if (has_shared != 0 && has_shared_gate_weight != 0) {
            const unsigned scale_blocks = moe_warp_blocks(tokens);
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    moe_shared_gate_quant_kernel<float>
                        <<<scale_blocks, 128, 0, stream>>>(
                            static_cast<const float*>(hidden),
                            shared_gate_weight, shared_scale, tokens,
                            hidden_size);
                    break;
                case KESTREL_DTYPE_F16:
                    moe_shared_gate_quant_kernel<__half>
                        <<<scale_blocks, 128, 0, stream>>>(
                            static_cast<const __half*>(hidden),
                            shared_gate_weight, shared_scale, tokens,
                            hidden_size);
                    break;
                case KESTREL_DTYPE_BF16:
                    moe_shared_gate_quant_kernel<__nv_bfloat16>
                        <<<scale_blocks, 128, 0, stream>>>(
                            static_cast<const __nv_bfloat16*>(hidden),
                            shared_gate_weight, shared_scale, tokens,
                            hidden_size);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        const uint64_t rows_per_token =
            top_k * intermediate +
            (has_shared != 0 ? shared_intermediate : 0);
        if (rows_per_token > 0) {
            const unsigned gate_up_blocks =
                moe_warp_blocks(tokens * rows_per_token);
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    moe_experts_quant_gate_up_kernel<float>
                        <<<gate_up_blocks, 128, 0, stream>>>(
                            static_cast<const float*>(hidden), gate_up_descs,
                            shared_gate_up, has_shared, selected_idx, mid,
                            tokens, top_k, intermediate, shared_intermediate,
                            hidden_size, max_intermediate);
                    break;
                case KESTREL_DTYPE_F16:
                    moe_experts_quant_gate_up_kernel<__half>
                        <<<gate_up_blocks, 128, 0, stream>>>(
                            static_cast<const __half*>(hidden), gate_up_descs,
                            shared_gate_up, has_shared, selected_idx, mid,
                            tokens, top_k, intermediate, shared_intermediate,
                            hidden_size, max_intermediate);
                    break;
                case KESTREL_DTYPE_BF16:
                    moe_experts_quant_gate_up_kernel<__nv_bfloat16>
                        <<<gate_up_blocks, 128, 0, stream>>>(
                            static_cast<const __nv_bfloat16*>(hidden),
                            gate_up_descs, shared_gate_up, has_shared,
                            selected_idx, mid, tokens, top_k, intermediate,
                            shared_intermediate, hidden_size,
                            max_intermediate);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            const unsigned down_blocks =
                moe_warp_blocks(tokens * slots * ((hidden_size + 1) / 2));
            moe_experts_quant_down_kernel<<<down_blocks, 128, 0, stream>>>(
                down_descs, shared_down, has_shared, selected_idx, mid,
                partial, tokens, top_k, intermediate, shared_intermediate,
                hidden_size, max_intermediate);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            const unsigned reduce_blocks = grid_stride_blocks(
                static_cast<size_t>(tokens * hidden_size));
            switch (dtype) {
                case KESTREL_DTYPE_F32:
                    moe_experts_quant_reduce_kernel<float>
                        <<<reduce_blocks, 256, 0, stream>>>(
                            partial, selected_prob, shared_scale, has_shared,
                            has_shared_gate_weight, static_cast<float*>(out),
                            tokens, top_k, hidden_size);
                    break;
                case KESTREL_DTYPE_F16:
                    moe_experts_quant_reduce_kernel<__half>
                        <<<reduce_blocks, 256, 0, stream>>>(
                            partial, selected_prob, shared_scale, has_shared,
                            has_shared_gate_weight, static_cast<__half*>(out),
                            tokens, top_k, hidden_size);
                    break;
                case KESTREL_DTYPE_BF16:
                    moe_experts_quant_reduce_kernel<__nv_bfloat16>
                        <<<reduce_blocks, 256, 0, stream>>>(
                            partial, selected_prob, shared_scale, has_shared,
                            has_shared_gate_weight,
                            static_cast<__nv_bfloat16*>(out), tokens, top_k,
                            hidden_size);
                    break;
                default:
                    return KESTREL_ERR_UNSUPPORTED;
            }
            return check_kernel_launch();
        }
    }
    const unsigned expert_blocks =
        tokens > 65535 ? 65535u : static_cast<unsigned>(tokens);
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            moe_experts_quant_kernel<float><<<expert_blocks, 256, 0, stream>>>(
                static_cast<const float*>(hidden), static_cast<float*>(out),
                gate_up_descs, down_descs, shared_gate_up, shared_down,
                shared_gate_weight, has_shared, has_shared_gate_weight,
                selected_idx, selected_prob, mid, acc, tokens, top_k,
                intermediate, shared_intermediate, hidden_size,
                max_intermediate);
            break;
        case KESTREL_DTYPE_F16:
            moe_experts_quant_kernel<__half><<<expert_blocks, 256, 0, stream>>>(
                static_cast<const __half*>(hidden), static_cast<__half*>(out),
                gate_up_descs, down_descs, shared_gate_up, shared_down,
                shared_gate_weight, has_shared, has_shared_gate_weight,
                selected_idx, selected_prob, mid, acc, tokens, top_k,
                intermediate, shared_intermediate, hidden_size,
                max_intermediate);
            break;
        case KESTREL_DTYPE_BF16:
            moe_experts_quant_kernel<__nv_bfloat16>
                <<<expert_blocks, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(hidden),
                    static_cast<__nv_bfloat16*>(out), gate_up_descs,
                    down_descs, shared_gate_up, shared_down,
                    shared_gate_weight, has_shared, has_shared_gate_weight,
                    selected_idx, selected_prob, mid, acc, tokens, top_k,
                    intermediate, shared_intermediate, hidden_size,
                    max_intermediate);
            break;
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
    return check_kernel_launch();
}

namespace {
/* Small-expert-count decode select: the register-resident variant avoids the
 * global probabilities read/modify/write and matches the warp reference
 * ordering/tie-break and FP32 rounding exactly. */
constexpr bool moe_route_pdl_available() {
#if defined(__CUDA_ARCH_LIST__) && defined(CUDART_VERSION) && \
    (CUDART_VERSION >= 12000)
    for (int arch : {__CUDA_ARCH_LIST__}) {
        if (arch < 900) {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

KestrelStatus launch_moe_route_small_opt(const void* hidden,
                                         WeightDesc router,
                                         uint32_t* selected_idx,
                                         float* selected_prob,
                                         float* probs,
                                         uint64_t tokens,
                                         uint64_t num_experts,
                                         uint64_t top_k,
                                         uint64_t hidden_size,
                                         int norm_topk,
                                         unsigned select_blocks,
                                         cudaStream_t stream) {
    const bool epw4 = tokens > 4;
    const uint64_t total_warps =
        tokens * (num_experts / (epw4 ? 4u : 2u));
    const unsigned route_blocks =
        static_cast<unsigned>((total_warps + 3u) / 4u);
    if (epw4) {
        moe_route_quant_logits_epw_kernel<4>
            <<<route_blocks, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(hidden), router, probs,
                tokens, num_experts, hidden_size);
    } else {
        moe_route_quant_logits_epw_kernel<2>
            <<<route_blocks, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(hidden), router, probs,
                tokens, num_experts, hidden_size);
    }
    KestrelStatus status = check_kernel_launch();
    if (status != KESTREL_OK) {
        return status;
    }
    bool use_pdl = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (moe_route_pdl_available()) {
        use_pdl = true;
    }
#endif
    if (use_pdl) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(select_blocks);
        config.blockDim = dim3(128);
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        config.attrs = &attribute;
        config.numAttrs = 1;
        cudaError_t error = cudaLaunchKernelEx(
            &config, moe_route_select_opt_kernel<true>, probs, selected_idx,
            selected_prob, tokens, num_experts, top_k, norm_topk);
        return cuda_to_status(error);
#endif
    }
    moe_route_select_opt_kernel<false><<<select_blocks, 128, 0, stream>>>(
        probs, selected_idx, selected_prob, tokens, num_experts, top_k,
        norm_topk);
    return check_kernel_launch();
}

void launch_moe_route_select(float* probs,
                             uint32_t* selected_idx,
                             float* selected_prob,
                             uint64_t tokens,
                             uint64_t num_experts,
                             uint64_t top_k,
                             int norm_topk,
                             unsigned select_blocks,
                             cudaStream_t stream) {
    if (num_experts <= 256 && top_k <= 16) {
        moe_route_select_register_kernel<<<select_blocks, 128, 0, stream>>>(
            probs, selected_idx, selected_prob, tokens, num_experts, top_k,
            norm_topk);
        return;
    }
    moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
        probs, selected_idx, selected_prob, tokens, num_experts, top_k,
        norm_topk);
}
}  // namespace

KestrelStatus launch_moe_route(const void* hidden,
                              WeightDesc router_weight,
                              uint32_t* selected_idx,
                              float* selected_prob,
                              float* probs,
                              uint32_t dtype,
                              uint64_t tokens,
                              uint64_t num_experts,
                              uint64_t top_k,
                              uint64_t hidden_size,
                              int norm_topk,
                              cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (hidden == nullptr || selected_idx == nullptr ||
        selected_prob == nullptr || probs == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    KestrelStatus weight_status =
        validate_moe_weight_desc(router_weight, hidden_size);
    if (weight_status != KESTREL_OK) {
        return KESTREL_ERR_INTERNAL;
    }
    const bool dense = router_weight.kind == KESTREL_QUANT_NONE;
    const bool fast_w4_route =
        dtype == KESTREL_DTYPE_BF16 && !dense &&
        router_weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
        tokens >= 64 && num_experts >= 32 && num_experts <= 256 &&
        top_k <= 16 && (hidden_size % 32) == 0 && nvfp4_mma_build();
    const bool small_w4_route =
        dtype == KESTREL_DTYPE_BF16 && !dense &&
        router_weight.kind == KESTREL_QUANT_BLOCK_SCALED &&
        tokens >= 1 && tokens <= 16 && (num_experts % 4) == 0 &&
        num_experts >= 4 && num_experts <= 256 && top_k <= 16 &&
        (hidden_size % 32) == 0 && hidden_size >= 32;
    const unsigned route_blocks = moe_warp_blocks(tokens * num_experts);
    const unsigned quant_route_blocks = route_blocks;
    const unsigned select_blocks = moe_warp_blocks(tokens);
    KestrelStatus status = KESTREL_OK;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            if (dense) {
                moe_route_dense_logits_kernel<float>
                    <<<route_blocks, 128, 0, stream>>>(
                        static_cast<const float*>(hidden),
                        router_weight.values, probs, tokens, num_experts,
                        hidden_size);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                launch_moe_route_select(probs, selected_idx, selected_prob, tokens,
                                    num_experts, top_k, norm_topk,
                                    select_blocks, stream);
                return check_kernel_launch();
            }
            moe_route_quant_logits_kernel<float>
                <<<quant_route_blocks, 128, 0, stream>>>(
                    static_cast<const float*>(hidden), router_weight, probs,
                    tokens, num_experts, hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            launch_moe_route_select(probs, selected_idx, selected_prob, tokens,
                                    num_experts, top_k, norm_topk,
                                    select_blocks, stream);
            return check_kernel_launch();
        case KESTREL_DTYPE_F16:
            if (dense) {
                moe_route_dense_logits_kernel<__half>
                    <<<route_blocks, 128, 0, stream>>>(
                        static_cast<const __half*>(hidden),
                        router_weight.values, probs, tokens, num_experts,
                        hidden_size);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                launch_moe_route_select(probs, selected_idx, selected_prob, tokens,
                                    num_experts, top_k, norm_topk,
                                    select_blocks, stream);
                return check_kernel_launch();
            }
            moe_route_quant_logits_kernel<__half>
                <<<quant_route_blocks, 128, 0, stream>>>(
                    static_cast<const __half*>(hidden), router_weight, probs,
                    tokens, num_experts, hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            launch_moe_route_select(probs, selected_idx, selected_prob, tokens,
                                    num_experts, top_k, norm_topk,
                                    select_blocks, stream);
            return check_kernel_launch();
        case KESTREL_DTYPE_BF16:
            if (dense) {
                moe_route_dense_logits_kernel<__nv_bfloat16>
                    <<<route_blocks, 128, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(hidden),
                        router_weight.values, probs, tokens, num_experts,
                        hidden_size);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                launch_moe_route_select(probs, selected_idx, selected_prob, tokens,
                                    num_experts, top_k, norm_topk,
                                    select_blocks, stream);
                return check_kernel_launch();
            }
            if (fast_w4_route) {
                const dim3 route_grid(
                    static_cast<unsigned>((num_experts + 127u) / 128u),
                    static_cast<unsigned>((tokens + 63u) / 64u));
                moe_route_w4_mma_logits_kernel<<<route_grid, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(hidden), router_weight,
                    probs, tokens, num_experts, hidden_size);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                moe_route_select_register_kernel<<<select_blocks, 128, 0,
                                                   stream>>>(
                    probs, selected_idx, selected_prob, tokens, num_experts,
                    top_k, norm_topk);
                return check_kernel_launch();
            }
            if (small_w4_route) {
                return launch_moe_route_small_opt(
                    hidden, router_weight, selected_idx, selected_prob, probs,
                    tokens, num_experts, top_k, hidden_size, norm_topk,
                    select_blocks, stream);
            }
            moe_route_quant_logits_kernel<__nv_bfloat16>
                <<<quant_route_blocks, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(hidden), router_weight,
                    probs, tokens, num_experts, hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            launch_moe_route_select(probs, selected_idx, selected_prob, tokens,
                                    num_experts, top_k, norm_topk,
                                    select_blocks, stream);
            return check_kernel_launch();
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

KestrelStatus launch_moe_forward_cached(
    const void* hidden,
    void* out,
    const uint32_t* selected_idx,
    const float* selected_prob,
    const uint32_t* expert_slots,
    ExpertPoolKernelDesc pool,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate,
    uint64_t blocks,
    float* mid,
    float* acc,
    uint32_t* group_meta,
    void* fp4_scratch,
    int fp4_fused_mid,
    uint8_t* missing_mask,
    cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (hidden == nullptr || out == nullptr || selected_idx == nullptr ||
        selected_prob == nullptr || expert_slots == nullptr ||
        mid == nullptr || acc == nullptr || blocks == 0) {
        return KESTREL_ERR_INTERNAL;
    }
    const uint64_t chunk_tokens = blocks < tokens ? blocks : tokens;
    KestrelStatus pool_status = validate_moe_pool_desc(pool);
    if (pool_status != KESTREL_OK) {
        return pool_status;
    }
    if (has_shared != 0) {
        pool_status = validate_moe_weight_desc(shared_gate_up, hidden_size);
        if (pool_status != KESTREL_OK) return pool_status;
        pool_status =
            validate_moe_weight_desc(shared_down, shared_intermediate);
        if (pool_status != KESTREL_OK) return pool_status;
        if (has_shared_gate_weight != 0) {
            pool_status =
                validate_moe_weight_desc(shared_gate_weight, hidden_size);
            if (pool_status != KESTREL_OK) return pool_status;
        }
    }
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    uint64_t partial_cells = chunk_tokens * slots * hidden_size;
    if (fp4_fused_mid != 0) {
        const uint64_t hidden_segments =
            moe_fused_hidden_segments(hidden_size);
        partial_cells =
            chunk_tokens * slots * (hidden_size / hidden_segments);
    }
    const bool has_shared_scale =
        has_shared != 0 && has_shared_gate_weight != 0;
    float* partial = acc;
    float* shared_scale = nullptr;
    if (!(group_meta != nullptr && !has_shared_scale)) {
        if (fp4_fused_mid != 0) {
            shared_scale = reinterpret_cast<float*>(
                reinterpret_cast<uint16_t*>(acc) + partial_cells);
        } else {
            shared_scale = acc + partial_cells;
        }
    }
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_moe_cached_typed<float>(
                static_cast<const float*>(hidden), static_cast<float*>(out),
                selected_idx, selected_prob, expert_slots, pool,
                shared_gate_up, shared_down, shared_gate_weight, has_shared,
                has_shared_gate_weight, tokens, num_experts, top_k,
                intermediate, shared_intermediate, hidden_size,
                max_intermediate, chunk_tokens, mid, partial, shared_scale,
                group_meta, fp4_scratch, fp4_fused_mid, missing_mask, stream);
        case KESTREL_DTYPE_F16:
            return launch_moe_cached_typed<__half>(
                static_cast<const __half*>(hidden),
                static_cast<__half*>(out), selected_idx, selected_prob,
                expert_slots, pool, shared_gate_up, shared_down,
                shared_gate_weight, has_shared, has_shared_gate_weight,
                tokens, num_experts, top_k, intermediate,
                shared_intermediate, hidden_size, max_intermediate,
                chunk_tokens, mid, partial, shared_scale, group_meta,
                fp4_scratch, fp4_fused_mid, missing_mask, stream);
        case KESTREL_DTYPE_BF16:
            return launch_moe_cached_typed<__nv_bfloat16>(
                static_cast<const __nv_bfloat16*>(hidden),
                static_cast<__nv_bfloat16*>(out), selected_idx,
                selected_prob, expert_slots, pool, shared_gate_up,
                shared_down, shared_gate_weight, has_shared,
                has_shared_gate_weight, tokens, num_experts, top_k,
                intermediate, shared_intermediate, hidden_size,
                max_intermediate, chunk_tokens, mid, partial, shared_scale,
                group_meta, fp4_scratch, fp4_fused_mid, missing_mask, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

/* Tail kernels for a cached decode forward: recompute only routed assignments
 * that were missing at the time of the first forward (missing_mask[flat] != 0)
 * using the updated expert_slots table, writing their mid/partial rows so the
 * existing combine can be re-run over the unchanged resident partials. */
template <bool kRoutedNvfp4, int kChannelGroups>
__global__ __launch_bounds__(256, 3) void moe_cached_missing_gate_up_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    const uint8_t* __restrict__ missing_mask,
    float* __restrict__ mid,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t num_experts,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t total = tokens * top_k;
    if (total == 0 || slots == 0) {
        return;
    }
    constexpr uint64_t kTileRows = 16 * kChannelGroups;
    const uint64_t channel_tiles =
        (intermediate + kTileRows - 1) / kTileRows;
    const uint64_t total_tiles = total * channel_tiles;
    __shared__ uint32_t local_key;
    __shared__ uint32_t tile_keys[kMoeMmaSmallTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kMoeMmaSmallTokenTiles * 8];
    __shared__ float scratch_g[8 * 4 * 32];
    __shared__ float scratch_u[8 * 4 * 32];
    for (uint64_t logical = blockIdx.x; logical < total_tiles;
         logical += gridDim.x) {
        const uint64_t flat = logical / channel_tiles;
        if (missing_mask[flat] == 0) {
            continue;
        }
        const uint64_t channel_base =
            (logical - flat * channel_tiles) * kTileRows;
        if (channel_base + kTileRows > intermediate) {
            continue;
        }
        const uint32_t expert = selected_idx[flat];
        if (expert >= num_experts) {
            continue;
        }
        const uint32_t slot = expert_slots[expert];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            continue;
        }
        const WeightDesc weight = make_pool_weight_desc(pool, slot, true);
        const uint64_t token = flat / top_k;
        const uint64_t rank = flat - token * top_k;
        if (threadIdx.x == 0) {
            local_key = static_cast<uint32_t>(token * slots + rank);
        }
        __syncthreads();
        moe_gate_up_mma_compute<kRoutedNvfp4, kChannelGroups,
                                kMoeMmaSmallTokenTiles, true>(
            hidden, weight, intermediate, hidden_size, channel_base,
            &local_key, 1, slots, mid, max_intermediate, tile_keys,
            tile_tokens, scratch_g, scratch_u);
    }
}

template <bool kRoutedNvfp4, int kChannelGroups>
__global__ __launch_bounds__(256, 3) void moe_cached_missing_down_mma_kernel(
    ExpertPoolKernelDesc pool,
    const uint32_t* __restrict__ selected_idx,
    const uint32_t* __restrict__ expert_slots,
    const uint8_t* __restrict__ missing_mask,
    const float* __restrict__ mid,
    float* __restrict__ partial,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t num_experts,
    uint64_t slots,
    uint64_t intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate) {
    const uint64_t total = tokens * top_k;
    if (total == 0 || slots == 0 || intermediate % 64 != 0) {
        return;
    }
    constexpr uint64_t kTileRows = 16 * kChannelGroups;
    const uint64_t hidden_tiles =
        (hidden_size + kTileRows - 1) / kTileRows;
    const uint64_t total_tiles = total * hidden_tiles;
    __shared__ uint32_t local_key;
    __shared__ uint32_t tile_keys[kMoeMmaSmallTokenTiles * 8];
    __shared__ uint32_t tile_tokens[kMoeMmaSmallTokenTiles * 8];
    __shared__ float scratch[8 * 4 * 32];
    for (uint64_t logical = blockIdx.x; logical < total_tiles;
         logical += gridDim.x) {
        const uint64_t flat = logical / hidden_tiles;
        if (missing_mask[flat] == 0) {
            continue;
        }
        const uint64_t hidden_channel_base =
            (logical - flat * hidden_tiles) * kTileRows;
        if (hidden_channel_base + kTileRows > hidden_size) {
            continue;
        }
        const uint32_t expert = selected_idx[flat];
        if (expert >= num_experts) {
            continue;
        }
        const uint32_t slot = expert_slots[expert];
        if (slot == 0xFFFFFFFFu || slot >= pool.max_slots) {
            continue;
        }
        const WeightDesc weight = make_pool_weight_desc(pool, slot, false);
        const uint64_t token = flat / top_k;
        const uint64_t rank = flat - token * top_k;
        if (threadIdx.x == 0) {
            local_key = static_cast<uint32_t>(token * slots + rank);
        }
        __syncthreads();
        moe_down_mma_compute<kRoutedNvfp4, kChannelGroups,
                             kMoeMmaSmallTokenTiles, true>(
            weight, hidden_size, intermediate, hidden_channel_base,
            &local_key, 1, slots, mid, max_intermediate, partial,
            hidden_size, tile_keys, tile_tokens, scratch);
    }
}

/* Resume-specific combine: tokens whose first-forward assignments were all
 * resident already hold their final output, so only tokens with at least one
 * missing assignment need their partials combined again. */
template <typename T>
__global__ void moe_cached_resume_reduce_kernel(
    const float* __restrict__ partial,
    const uint32_t* __restrict__ selected_idx,
    const float* __restrict__ selected_prob,
    const uint32_t* __restrict__ expert_slots,
    const float* __restrict__ shared_scale,
    int has_shared,
    int has_shared_gate_weight,
    uint64_t num_experts,
    uint32_t max_slots,
    T* __restrict__ out,
    uint64_t tokens,
    uint64_t top_k,
    uint64_t hidden_size,
    const uint8_t* __restrict__ missing_mask) {
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    __shared__ uint8_t token_has_missing[kMoeQuantParallelMaxTokens];
    for (uint64_t token = threadIdx.x; token < tokens;
         token += blockDim.x) {
        uint8_t has_missing = 0;
        for (uint64_t sel = 0; sel < top_k; ++sel) {
            has_missing = static_cast<uint8_t>(
                has_missing | missing_mask[token * top_k + sel]);
        }
        token_has_missing[token] = has_missing;
    }
    __syncthreads();
    const size_t total = static_cast<size_t>(tokens * hidden_size);
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t index =
             static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const uint64_t token = static_cast<uint64_t>(index) / hidden_size;
        if (token_has_missing[token] == 0) {
            continue;
        }
        const uint64_t d = static_cast<uint64_t>(index) % hidden_size;
        float acc = 0.0f;
        for (uint64_t sel = 0; sel < top_k; ++sel) {
            uint32_t pool_slot = 0;
            if (!cached_routed_slot(selected_idx, expert_slots, token, sel,
                                    top_k, num_experts, max_slots,
                                    &pool_slot)) {
                continue;
            }
            acc += selected_prob[token * top_k + sel] *
                   partial[(token * slots + sel) * hidden_size + d];
        }
        if (has_shared != 0) {
            float factor = 1.0f;
            if (has_shared_gate_weight != 0) {
                factor = shared_scale[token];
            }
            acc += partial[(token * slots + top_k) * hidden_size + d] *
                   factor;
        }
        store_float(out + index, acc);
    }
}

KestrelStatus launch_moe_forward_resume(
    const void* hidden,
    void* out,
    const uint32_t* selected_idx,
    const float* selected_prob,
    const uint32_t* expert_slots,
    ExpertPoolKernelDesc pool,
    WeightDesc shared_gate_up,
    WeightDesc shared_down,
    WeightDesc shared_gate_weight,
    int has_shared,
    int has_shared_gate_weight,
    uint32_t dtype,
    uint64_t tokens,
    uint64_t num_experts,
    uint64_t top_k,
    uint64_t intermediate,
    uint64_t shared_intermediate,
    uint64_t hidden_size,
    uint64_t max_intermediate,
    float* mid,
    float* acc,
    const uint8_t* missing_mask,
    cudaStream_t stream) {
    if (tokens == 0) {
        return KESTREL_OK;
    }
    if (hidden == nullptr || out == nullptr || selected_idx == nullptr ||
        selected_prob == nullptr || expert_slots == nullptr ||
        mid == nullptr || acc == nullptr || missing_mask == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    KestrelStatus status = validate_moe_pool_desc(pool);
    if (status != KESTREL_OK) {
        return status;
    }
    if (has_shared != 0) {
        status = validate_moe_weight_desc(shared_gate_up, hidden_size);
        if (status != KESTREL_OK) return status;
        status = validate_moe_weight_desc(shared_down, shared_intermediate);
        if (status != KESTREL_OK) return status;
        if (has_shared_gate_weight != 0) {
            status = validate_moe_weight_desc(shared_gate_weight, hidden_size);
            if (status != KESTREL_OK) return status;
        }
    }
    const bool pool_nvfp4 = pool.quant_kind == KESTREL_QUANT_NVFP4;
    const bool pool_block = pool.quant_kind == KESTREL_QUANT_BLOCK_SCALED;
    const bool shared_gate_ok =
        has_shared == 0 ||
        shared_gate_up.kind == KESTREL_QUANT_NVFP4 ||
        shared_gate_up.kind == KESTREL_QUANT_BLOCK_SCALED;
    const bool shared_down_ok =
        has_shared == 0 ||
        shared_down.kind == KESTREL_QUANT_NVFP4 ||
        shared_down.kind == KESTREL_QUANT_BLOCK_SCALED;
    constexpr uint64_t kSmallCG =
        static_cast<uint64_t>(kMoeMmaSmallChannelGroups);
    const uint64_t channel_rows =
        has_shared != 0 && shared_intermediate > intermediate
            ? shared_intermediate
            : intermediate;
    const bool use_small_mma =
        dtype == KESTREL_DTYPE_BF16 && nvfp4_mma_build() &&
        tokens <= kMoeSmallBatchMaxTokens && top_k <= 8 &&
        (pool_nvfp4 || pool_block) && shared_gate_ok && shared_down_ok &&
        hidden_size % 64 == 0 && intermediate % 64 == 0 &&
        intermediate % (16 * kSmallCG) == 0 &&
        hidden_size % (16 * kSmallCG) == 0 &&
        channel_rows % (16 * kSmallCG) == 0 &&
        channel_rows / (16 * kSmallCG) <= 65535u &&
        hidden_size / (16 * kSmallCG) <= 65535u &&
        hidden_size % (16 * kMoeMmaSmallDownChannelGroups) == 0 &&
        hidden_size / (16 * kMoeMmaSmallDownChannelGroups) <= 65535u &&
        (has_shared == 0 ||
         (shared_gate_up.kind == shared_down.kind &&
          shared_intermediate % 64 == 0 &&
          shared_intermediate % (16 * kSmallCG) == 0));
    if (!use_small_mma) {
        return KESTREL_ERR_UNSUPPORTED;
    }
    const uint64_t slots = top_k + (has_shared != 0 ? 1 : 0);
    const uint64_t partial_cells = tokens * slots * hidden_size;
    float* partial = acc;
    float* shared_scale = acc + partial_cells;
    const auto* hidden_bf16 =
        reinterpret_cast<const __nv_bfloat16*>(hidden);
    auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out);
    const uint64_t routed_slots = tokens * top_k;
    const auto resume_blocks = [](uint64_t logical_tiles) -> unsigned {
        uint64_t limit = current_device_sm_count();
        if (limit == 0) {
            limit = 16;
        }
        limit *= 8;
        const uint64_t blocks = logical_tiles < limit ? logical_tiles : limit;
        return static_cast<unsigned>(blocks == 0 ? 1 : blocks);
    };
    const uint64_t gate_tiles =
        routed_slots * ((channel_rows + 16 * kSmallCG - 1) /
                        (16 * kSmallCG));
    const uint64_t down_tiles =
        routed_slots * ((hidden_size + 16 * kMoeMmaSmallDownChannelGroups - 1) /
                        (16 * kMoeMmaSmallDownChannelGroups));
    const unsigned gate_blocks = resume_blocks(gate_tiles);
    const unsigned down_blocks = resume_blocks(down_tiles);
    if (pool_nvfp4) {
        moe_cached_missing_gate_up_mma_kernel<true, kMoeMmaSmallChannelGroups>
            <<<gate_blocks, 256, 0, stream>>>(
                hidden_bf16, pool, selected_idx, expert_slots, missing_mask,
                mid, tokens, top_k, num_experts, slots, intermediate,
                hidden_size, max_intermediate);
        status = check_kernel_launch();
        if (status != KESTREL_OK) return status;
        moe_cached_missing_down_mma_kernel<true,
                                          kMoeMmaSmallDownChannelGroups>
            <<<down_blocks, 256, 0, stream>>>(
                pool, selected_idx, expert_slots, missing_mask, mid, partial,
                tokens, top_k, num_experts, slots, intermediate, hidden_size,
                max_intermediate);
    } else {
        moe_cached_missing_gate_up_mma_kernel<false,
                                              kMoeMmaSmallChannelGroups>
            <<<gate_blocks, 256, 0, stream>>>(
                hidden_bf16, pool, selected_idx, expert_slots, missing_mask,
                mid, tokens, top_k, num_experts, slots, intermediate,
                hidden_size, max_intermediate);
        status = check_kernel_launch();
        if (status != KESTREL_OK) return status;
        moe_cached_missing_down_mma_kernel<false,
                                          kMoeMmaSmallDownChannelGroups>
            <<<down_blocks, 256, 0, stream>>>(
                pool, selected_idx, expert_slots, missing_mask, mid, partial,
                tokens, top_k, num_experts, slots, intermediate, hidden_size,
                max_intermediate);
    }
    status = check_kernel_launch();
    if (status != KESTREL_OK) return status;
    const unsigned reduce_blocks =
        grid_stride_blocks(static_cast<size_t>(tokens * hidden_size));
    moe_cached_resume_reduce_kernel<__nv_bfloat16>
        <<<reduce_blocks, 256, 0, stream>>>(
            partial, selected_idx, selected_prob, expert_slots, shared_scale,
            has_shared, has_shared_gate_weight, num_experts, pool.max_slots,
            out_bf16, tokens, top_k, hidden_size, missing_mask);
    return check_kernel_launch();
}

bool moe_fused_fp4_available() {
    return nvfp4_mma_build() && fp4_mma_available();
}

}  // namespace kestrel_nvidia
