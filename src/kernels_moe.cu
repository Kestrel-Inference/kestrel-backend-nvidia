#include "kernels.h"

#include "kernels_common.cuh"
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
    const __nv_bfloat162_raw l = lo;
    const __nv_bfloat162_raw h = hi;
    return make_uint2(
        l.x | (static_cast<unsigned>(l.y) << 16),
        h.x | (static_cast<unsigned>(h.y) << 16));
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
        if (has_shared != 0 && has_shared_gate_weight != 0) {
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
            const bool use_mma =
                std::is_same_v<T, __nv_bfloat16> &&
                pool.quant_kind == KESTREL_QUANT_NVFP4 &&
                nvfp4_mma_build() && intermediate >= 512 &&
                hidden_size >= 512 && intermediate % 64 == 0 &&
                hidden_size % 64 == 0 && intermediate % 16 == 0 &&
                hidden_size % 16 == 0 && num_experts <= 65535u &&
                intermediate / 16 <= 65535u &&
                hidden_size / 16 <= 65535u;
            const uint64_t warps = kMoeQuantGroupWarps;
            const uint64_t row_blocks = (max_rows + warps - 1) / warps;
            const uint64_t row_pairs = (hidden_size + 1) / 2;
            const uint64_t down_row_blocks = (row_pairs + warps - 1) / warps;
            if (use_mma) {
                const auto* hidden_bf16 =
                    reinterpret_cast<const __nv_bfloat16*>(hidden_chunk);
                const dim3 gate_grid(
                    static_cast<unsigned>(num_experts),
                    static_cast<unsigned>(intermediate / 16));
                moe_cached_gate_up_grouped_nvfp4_mma
                    <<<gate_grid, 256, 0, stream>>>(
                        hidden_bf16, pool, expert_slots, assignments, offsets,
                        mid, num_experts, top_k, slots, intermediate,
                        hidden_size, max_intermediate);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                const dim3 down_grid(
                    static_cast<unsigned>(num_experts),
                    static_cast<unsigned>(hidden_size / 16));
                moe_cached_down_grouped_nvfp4_mma
                    <<<down_grid, 256, 0, stream>>>(
                        pool, expert_slots, assignments, offsets, mid, partial,
                        num_experts, slots, intermediate, hidden_size,
                        max_intermediate);
                status = check_kernel_launch();
                if (status != KESTREL_OK) {
                    return status;
                }
                if (has_shared != 0) {
                    const uint64_t shared_work = row_blocks;
                    const unsigned shared_gate_blocks =
                        shared_work > 65535u ? 65535u
                                             : static_cast<unsigned>(shared_work);
                    moe_cached_gate_up_grouped_kernel<T>
                        <<<shared_gate_blocks, kMoeQuantGroupThreads, 0,
                           stream>>>(
                            hidden_chunk, pool, expert_slots, shared_gate_up,
                            has_shared, assignments, offsets + num_experts, mid,
                            0, top_k, intermediate, shared_intermediate,
                            hidden_size, max_intermediate);
                    status = check_kernel_launch();
                    if (status != KESTREL_OK) {
                        return status;
                    }
                    const unsigned shared_down_blocks =
                        down_row_blocks > 65535u
                            ? 65535u
                            : static_cast<unsigned>(down_row_blocks);
                    moe_cached_down_grouped_kernel
                        <<<shared_down_blocks, kMoeQuantGroupThreads, 0,
                           stream>>>(
                            pool, expert_slots, shared_down, has_shared,
                            assignments, offsets + num_experts, mid, partial, 0,
                            top_k, intermediate, shared_intermediate,
                            hidden_size, max_intermediate);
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
                pool, shared_down, has_shared, idx_chunk, expert_slots, mid,
                partial, count, num_experts, top_k, intermediate,
                shared_intermediate, hidden_size, max_intermediate);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
        }
        const unsigned reduce_blocks = grid_stride_blocks(
            static_cast<size_t>(count * hidden_size));
        moe_cached_reduce_kernel<T><<<reduce_blocks, 256, 0, stream>>>(
            partial, idx_chunk, prob_chunk, expert_slots, shared_scale,
            has_shared, has_shared_gate_weight, num_experts, pool.max_slots,
            out_chunk, count, top_k, hidden_size);
        status = check_kernel_launch();
        if (status != KESTREL_OK) {
            return status;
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
                moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
                    probs, selected_idx, selected_prob, tokens, num_experts,
                    top_k, norm_topk);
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
            moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
                probs, selected_idx, selected_prob, tokens, num_experts, top_k,
                norm_topk);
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
                moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
                    probs, selected_idx, selected_prob, tokens, num_experts,
                    top_k, norm_topk);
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
            moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
                probs, selected_idx, selected_prob, tokens, num_experts, top_k,
                norm_topk);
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
                moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
                    probs, selected_idx, selected_prob, tokens, num_experts,
                    top_k, norm_topk);
                return check_kernel_launch();
            }
            moe_route_quant_logits_kernel<__nv_bfloat16>
                <<<quant_route_blocks, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(hidden), router_weight,
                    probs, tokens, num_experts, hidden_size);
            status = check_kernel_launch();
            if (status != KESTREL_OK) {
                return status;
            }
            moe_route_quant_select_kernel<<<select_blocks, 128, 0, stream>>>(
                probs, selected_idx, selected_prob, tokens, num_experts, top_k,
                norm_topk);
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
    const uint64_t partial_cells = chunk_tokens * slots * hidden_size;
    const bool has_shared_scale =
        has_shared != 0 && has_shared_gate_weight != 0;
    float* partial = acc;
    float* shared_scale =
        (group_meta != nullptr && !has_shared_scale)
            ? nullptr
            : acc + partial_cells;
    switch (dtype) {
        case KESTREL_DTYPE_F32:
            return launch_moe_cached_typed<float>(
                static_cast<const float*>(hidden), static_cast<float*>(out),
                selected_idx, selected_prob, expert_slots, pool,
                shared_gate_up, shared_down, shared_gate_weight, has_shared,
                has_shared_gate_weight, tokens, num_experts, top_k,
                intermediate, shared_intermediate, hidden_size,
                max_intermediate, chunk_tokens, mid, partial, shared_scale,
                group_meta, stream);
        case KESTREL_DTYPE_F16:
            return launch_moe_cached_typed<__half>(
                static_cast<const __half*>(hidden),
                static_cast<__half*>(out), selected_idx, selected_prob,
                expert_slots, pool, shared_gate_up, shared_down,
                shared_gate_weight, has_shared, has_shared_gate_weight,
                tokens, num_experts, top_k, intermediate,
                shared_intermediate, hidden_size, max_intermediate,
                chunk_tokens, mid, partial, shared_scale, group_meta, stream);
        case KESTREL_DTYPE_BF16:
            return launch_moe_cached_typed<__nv_bfloat16>(
                static_cast<const __nv_bfloat16*>(hidden),
                static_cast<__nv_bfloat16*>(out), selected_idx,
                selected_prob, expert_slots, pool, shared_gate_up,
                shared_down, shared_gate_weight, has_shared,
                has_shared_gate_weight, tokens, num_experts, top_k,
                intermediate, shared_intermediate, hidden_size,
                max_intermediate, chunk_tokens, mid, partial, shared_scale,
                group_meta, stream);
        default:
            return KESTREL_ERR_UNSUPPORTED;
    }
}

}  // namespace kestrel_nvidia
